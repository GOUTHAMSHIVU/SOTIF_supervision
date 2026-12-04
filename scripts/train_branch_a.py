"""
train_branch_a.py
-----------------
Three-phase training entry point for Branch A — Disentangled VAE.

Phases
------
  --phase 1  : Clean-only reconstruction + KL. GRL off. (~25 epochs)
  --phase 2  : Clean + corruptions, GRL active, weather supervision. (~40 epochs)
  --phase cal: Calibration — no gradient updates; compute P-95 thresholds
               and write them back to configs/branch_a.yaml.

Usage
-----
  # Phase 1 (from scratch)
  python scripts/train_branch_a.py --config configs/branch_a.yaml --phase 1

  # Phase 2 (resume from best Phase 1 checkpoint)
  python scripts/train_branch_a.py --config configs/branch_a.yaml --phase 2 \
      --resume D:/SOTIF_supervision_workspace/checkpoints/branch_a/phase1_best.pt

  # Calibration (after Phase 2)
  python scripts/train_branch_a.py --config configs/branch_a.yaml --phase cal \
      --resume D:/SOTIF_supervision_workspace/checkpoints/branch_a/phase2_best.pt
"""

import argparse
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.tracking.mlflow_tracker import MLflowTracker
from src.data.a2d2_dataset import A2D2Dataset, build_dataloader
from src.models.branch_a_disentangled_vae import DisentangledVAE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_cfg_paths(cfg: dict) -> dict:
    """
    Substitute {base_workspace} in all string values using either:
      1. SOTIF_WORKSPACE env var  (set this on Colab / any non-Windows host)
      2. cfg['base_workspace']    (the Windows default from the YAML)

    Additionally, SOTIF_H5_PATH env var overrides data.h5_path — useful
    when the HDF5 is copied to a local SSD on Colab (/content/...).

    This means the YAML never needs editing between environments.
    """
    workspace = os.environ.get(
        "SOTIF_WORKSPACE",
        cfg.get("base_workspace", ""),
    )

    def _walk(v):
        if isinstance(v, str):
            return v.replace("{base_workspace}", workspace)
        if isinstance(v, dict):
            return {k: _walk(vv) for k, vv in v.items()}
        if isinstance(v, list):
            return [_walk(i) for i in v]
        return v

    cfg = _walk(cfg)

    # Per-path overrides
    h5_override = os.environ.get("SOTIF_H5_PATH")
    if h5_override:
        cfg["data"]["h5_path"] = h5_override

    # MLflow URI override — use this on Colab to redirect to local SSD
    # e.g. SOTIF_MLFLOW_URI=sqlite:////content/mlflow.db
    mlflow_override = os.environ.get("SOTIF_MLFLOW_URI")
    if mlflow_override:
        cfg["experiment"]["mlflow_tracking_uri"] = mlflow_override

    return cfg


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return _resolve_cfg_paths(cfg)


def save_checkpoint(
    model: DisentangledVAE,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    phase: int,
    loss: float,
    cfg: dict,
    tag: str = "",
    scheduler=None,
    best_val_loss: float = float("inf"),
    es_no_improve: int = 0,
) -> Path:
    ckpt_dir = Path(cfg["checkpoints"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    name = f"phase{phase}_epoch{epoch:03d}"
    if tag:
        name += f"_{tag}"
    path = ckpt_dir / f"{name}.pt"

    payload = {
        "epoch":          epoch,
        "phase":          phase,
        "loss":           loss,
        "best_val_loss":  best_val_loss,
        "es_no_improve":  es_no_improve,
        "model":          model.state_dict(),
        "optimizer":      optimizer.state_dict(),
        "config":         cfg,
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()

    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str,
    model: DisentangledVAE,
    optimizer: torch.optim.Optimizer = None,
) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    print(f"[CKPT] Loaded: {path}  (phase={ckpt.get('phase')}, epoch={ckpt.get('epoch')})")
    return ckpt


def rotate_checkpoints(ckpt_dir: Path, phase: int, keep_last: int = 3) -> None:
    """Keep only the last `keep_last` checkpoints for the given phase."""
    ckpts = sorted(ckpt_dir.glob(f"phase{phase}_epoch*.pt"))
    # Exclude "best" checkpoint
    ckpts = [p for p in ckpts if "best" not in p.name]
    for old in ckpts[:-keep_last]:
        old.unlink(missing_ok=True)


def compute_disc_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: DisentangledVAE,
    loader,
    device: torch.device,
    tc: dict,
    phase: int,
) -> dict:
    model.eval()
    totals = defaultdict(float)
    n_batches = 0

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        x_hat, mu_c, lv_c, mu_w, lv_w, disc_logits, wx_logits = model(features)
        losses = model.compute_loss(
            features, x_hat, mu_c, lv_c, mu_w, lv_w, disc_logits, wx_logits, labels,
            beta_c=tc["beta_c"], beta_w=tc["beta_w"],
            gamma=tc.get("gamma", 0.0),
            lambda_grl=model.grl.lambda_,
        )
        for k, v in losses.items():
            totals[f"val/{k.split('/')[-1]}"] += v.item()
        n_batches += 1

    model.train()
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Phase 1 — reconstruction only
# ---------------------------------------------------------------------------

def run_phase1(cfg: dict, resume: str = None) -> Path:
    tc = cfg["training"]["phase1"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1] Device: {device}")

    model = DisentangledVAE.from_config(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tc["epochs"]
    )

    start_epoch = 0
    if resume:
        ckpt = load_checkpoint(resume, model, optimizer)
        start_epoch = ckpt.get("epoch", 0)

    # Data
    _preload = os.environ.get("SOTIF_PRELOAD_RAM", "0") == "1"
    train_ds = A2D2Dataset.from_config(cfg, split="train", phase=1, preload_to_ram=_preload)
    cal_ds = A2D2Dataset.from_config(cfg, split="calibration", phase=1)
    _nw = int(os.environ.get("SOTIF_NUM_WORKERS", 0))
    train_loader = build_dataloader(train_ds, batch_size=tc["batch_size"], shuffle=True, num_workers=_nw)
    val_loader = build_dataloader(cal_ds, batch_size=tc["batch_size"], shuffle=False, num_workers=_nw)
    print(f"[Phase 1] Train: {train_ds}  (num_workers={_nw})")
    print(f"[Phase 1] Val  : {cal_ds}")

    print("[Phase 1] Initializing MLflow tracker...", flush=True)
    tracker = MLflowTracker(
        experiment_name=cfg["experiment"]["name"],
        tracking_uri=cfg["experiment"]["mlflow_tracking_uri"],
        run_name=f"phase1_betaw{tc['beta_w']}_betac{tc['beta_c']}",
    )
    print("[Phase 1] MLflow ready. Starting training loop...", flush=True)

    best_val_loss = float("inf")
    best_ckpt_path = None
    ckpt_dir = Path(cfg["checkpoints"]["dir"])
    keep_last = cfg["checkpoints"].get("keep_last_n", 3)
    # Progress: print every this many samples
    _log_every = 500
    import time as _time

    with tracker:
        # Log hyperparams once
        tracker.log_params({
            "phase": 1,
            "epochs": tc["epochs"],
            "lr": tc["lr"],
            "batch_size": tc["batch_size"],
            "beta_c": tc["beta_c"],
            "beta_w": tc["beta_w"],
            "z_content_dim": cfg["model"]["z_content_dim"],
            "z_weather_dim": cfg["model"]["z_weather_dim"],
            "train_sequences": cfg["data"]["splits"]["train"]["sequences"],
            "n_train_frames": len(train_ds),
        })

        model.train()
        for epoch in range(start_epoch, tc["epochs"]):
            epoch_losses = defaultdict(float)
            n_batches = 0
            samples_seen = 0
            next_log = _log_every
            _epoch_t0 = _time.time()
            print(f"[P1] Epoch {epoch+1}/{tc['epochs']} starting...", flush=True)

            for features, labels in train_loader:
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()
                x_hat, mu_c, lv_c, mu_w, lv_w, disc_logits, wx_logits = model(features)

                losses = model.compute_loss(
                    features, x_hat, mu_c, lv_c, mu_w, lv_w,
                    disc_logits, wx_logits, labels,
                    beta_c=tc["beta_c"], beta_w=tc["beta_w"],
                    gamma=0.0,  # off in Phase 1
                    lambda_grl=0.0,
                )
                losses["loss/total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                for k, v in losses.items():
                    epoch_losses[k] += v.item()
                n_batches += 1
                samples_seen += features.size(0)

                if samples_seen >= next_log:
                    elapsed = _time.time() - _epoch_t0
                    pct = samples_seen / len(train_ds)
                    eta = (elapsed / pct) * (1 - pct) if pct > 0 else 0
                    print(
                        f"  [{samples_seen:>5}/{len(train_ds)}]  "
                        f"loss={losses['loss/total'].item():.5f}  "
                        f"recon={losses['loss/recon_mse'].item():.5f}  "
                        f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                        flush=True,
                    )
                    next_log += _log_every

            scheduler.step()

            # Average over batches
            avg_losses = {k: v / n_batches for k, v in epoch_losses.items()}

            # Validation
            if (epoch + 1) % tc["val_every_n_epochs"] == 0:
                val_metrics = validate(model, val_loader, device, tc, phase=1)
                avg_losses.update(val_metrics)
                val_loss = val_metrics.get("val/total", float("inf"))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_ckpt_path = save_checkpoint(
                        model, optimizer, epoch + 1, 1, val_loss, cfg, tag="best"
                    )
                    print(f"  [BEST] Epoch {epoch+1}  val_loss={val_loss:.5f}  → {best_ckpt_path.name}", flush=True)

            # Periodic checkpoint
            if (epoch + 1) % tc["save_every_n_epochs"] == 0:
                save_checkpoint(model, optimizer, epoch + 1, 1, avg_losses["loss/total"], cfg)
                rotate_checkpoints(ckpt_dir, phase=1, keep_last=keep_last)

            tracker.log_metrics(avg_losses, step=epoch + 1)
            print(
                f"[P1] Epoch {epoch+1:3d}/{tc['epochs']}  "
                f"recon={avg_losses['loss/recon_mse']:.5f}  "
                f"kl_c={avg_losses['loss/kl_content']:.5f}  "
                f"kl_w={avg_losses['loss/kl_weather']:.5f}  "
                f"total={avg_losses['loss/total']:.5f}",
                flush=True,
            )

        tracker.log_artifact(str(best_ckpt_path))
        tracker.log_artifact("configs/branch_a.yaml")

    print(f"\n[Phase 1 DONE] Best checkpoint: {best_ckpt_path}")
    return best_ckpt_path


# ---------------------------------------------------------------------------
# Phase 2 — corruptions + GRL
# ---------------------------------------------------------------------------

def run_phase2(cfg: dict, resume: str) -> Path:
    tc = cfg["training"]["phase2"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2] Device: {device}")

    model = DisentangledVAE.from_config(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tc["epochs"]
    )

    # Detect whether we are starting Phase 2 from a Phase 1 checkpoint
    # (weights only, fresh optimizer) or resuming a mid-run Phase 2 checkpoint
    # (full state restore including optimizer, scheduler, early-stop counter).
    _ckpt_meta = torch.load(resume, map_location="cpu")
    _ckpt_phase = _ckpt_meta.get("phase", 1)
    del _ckpt_meta

    if _ckpt_phase == 1:
        # Phase 1 → Phase 2 initialisation: load weights only.
        # Phase 1 cosine scheduler decays LR to ~0 by epoch 25; inheriting that
        # dead optimizer would freeze all Phase 2 updates. Fresh optimizer at lr=2e-4.
        print(f"[Phase 2] Starting fresh from Phase 1 checkpoint: {resume}", flush=True)
        load_checkpoint(resume, model)
        start_epoch = 0
    else:
        # Phase 2 → Phase 2 mid-run resume: restore full training state.
        print(f"[Phase 2] Resuming Phase 2 from checkpoint: {resume}", flush=True)
        ckpt = load_checkpoint(resume, model, optimizer)
        start_epoch = ckpt.get("epoch", 0)
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
            print(f"  Scheduler state restored (last_epoch={scheduler.last_epoch})", flush=True)

    # Data — Phase 2 includes all 4 variants
    _preload = os.environ.get("SOTIF_PRELOAD_RAM", "0") == "1"
    train_ds = A2D2Dataset.from_config(cfg, split="train", phase=2, preload_to_ram=_preload)
    cal_ds = A2D2Dataset.from_config(cfg, split="calibration", phase=1)
    _nw = int(os.environ.get("SOTIF_NUM_WORKERS", 0))
    train_loader = build_dataloader(train_ds, batch_size=tc["batch_size"], shuffle=True, num_workers=_nw)
    val_loader = build_dataloader(cal_ds, batch_size=tc["batch_size"], shuffle=False, num_workers=_nw)
    print(f"[Phase 2] Train: {train_ds}  (num_workers={_nw})")
    print(f"[Phase 2] Val  : {cal_ds}")

    tracker = MLflowTracker(
        experiment_name=cfg["experiment"]["name"],
        tracking_uri=cfg["experiment"]["mlflow_tracking_uri"],
        run_name=f"phase2_gamma{tc['gamma']}_lammax{tc['lambda_grl_max']}",
    )

    # Restore early-stopping state and best val loss from checkpoint if resuming
    _resumed_ckpt = torch.load(resume, map_location="cpu") if resume and _ckpt_phase == 2 else {}
    best_val_loss = _resumed_ckpt.get("best_val_loss", float("inf"))
    best_ckpt_path = None
    ckpt_dir = Path(cfg["checkpoints"]["dir"])
    keep_last = cfg["checkpoints"].get("keep_last_n", 3)
    # Early stopping — counts consecutive val checks with no improvement
    _es_patience = tc.get("early_stopping_patience", None)
    _es_no_improve = _resumed_ckpt.get("es_no_improve", 0)
    if _es_no_improve > 0:
        print(f"[Phase 2] Restored early-stop counter: {_es_no_improve}/{_es_patience}", flush=True)

    with tracker:
        tracker.log_params({
            "phase": 2,
            "resume_from": resume,
            "epochs": tc["epochs"],
            "lr": tc["lr"],
            "batch_size": tc["batch_size"],
            "beta_c": tc["beta_c"],
            "beta_w": tc["beta_w"],
            "gamma": tc["gamma"],
            "lambda_grl_max": tc["lambda_grl_max"],
            "n_train_frames": len(train_ds),
            "early_stopping_patience": _es_patience,
        })

        _log_every = 500
        import time as _time

        model.train()
        for epoch in range(start_epoch, tc["epochs"]):
            # Update GRL lambda (Ganin schedule)
            lam = DisentangledVAE.ganin_lambda(epoch, tc["epochs"], tc["lambda_grl_max"])
            model.set_grl_lambda(lam)

            epoch_losses = defaultdict(float)
            disc_accs = []
            n_batches = 0
            samples_seen = 0
            next_log = _log_every
            _epoch_t0 = _time.time()
            print(f"[P2] Epoch {epoch+1}/{tc['epochs']} starting...  grl_lam={lam:.3f}", flush=True)

            for features, labels in train_loader:
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()
                x_hat, mu_c, lv_c, mu_w, lv_w, disc_logits, wx_logits = model(features)

                losses = model.compute_loss(
                    features, x_hat, mu_c, lv_c, mu_w, lv_w,
                    disc_logits, wx_logits, labels,
                    beta_c=tc["beta_c"], beta_w=tc["beta_w"],
                    gamma=tc["gamma"],
                    lambda_grl=lam,
                )
                losses["loss/total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                for k, v in losses.items():
                    epoch_losses[k] += v.item()
                disc_accs.append(compute_disc_accuracy(disc_logits.detach(), labels))
                n_batches += 1
                samples_seen += features.size(0)

                if samples_seen >= next_log:
                    elapsed = _time.time() - _epoch_t0
                    pct = samples_seen / len(train_ds)
                    eta = (elapsed / pct) * (1 - pct) if pct > 0 else 0
                    print(
                        f"  [{samples_seen:>6}/{len(train_ds)}]  "
                        f"loss={losses['loss/total'].item():.5f}  "
                        f"recon={losses['loss/recon_mse'].item():.5f}  "
                        f"disc_acc={compute_disc_accuracy(disc_logits.detach(), labels):.3f}  "
                        f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                        flush=True,
                    )
                    next_log += _log_every

            scheduler.step()

            avg_losses = {k: v / n_batches for k, v in epoch_losses.items()}
            avg_losses["disc/accuracy"] = float(np.mean(disc_accs))
            avg_losses["grl/lambda"] = lam
            # Log unweighted KL values for interpretability across beta changes
            avg_losses["diag/kl_weather_raw"] = avg_losses["loss/kl_weather"] / tc["beta_w"]
            avg_losses["diag/kl_content_raw"] = avg_losses["loss/kl_content"] / tc["beta_c"]
            avg_losses["diag/weather_ce_raw"] = avg_losses.get("loss/weather_ce", 0.0) / max(tc["gamma"], 1e-8)

            if (epoch + 1) % tc["val_every_n_epochs"] == 0:
                val_metrics = validate(model, val_loader, device, tc, phase=2)
                avg_losses.update(val_metrics)
                val_loss = val_metrics.get("val/total", float("inf"))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _es_no_improve = 0
                    best_ckpt_path = save_checkpoint(
                        model, optimizer, epoch + 1, 2, val_loss, cfg, tag="best",
                        scheduler=scheduler, best_val_loss=best_val_loss, es_no_improve=0,
                    )
                    print(f"  [BEST] Epoch {epoch+1}  val_loss={val_loss:.5f}  → {best_ckpt_path.name}", flush=True)
                else:
                    _es_no_improve += 1
                    print(
                        f"  [ES]   No improvement for {_es_no_improve}/{_es_patience or '∞'} val checks"
                        f"  (best={best_val_loss:.5f}  now={val_loss:.5f})",
                        flush=True,
                    )
                    if _es_patience is not None and _es_no_improve >= _es_patience:
                        print(
                            f"\n[P2] Early stopping triggered at epoch {epoch+1}  "
                            f"(no val improvement for {_es_patience} consecutive checks = "
                            f"{_es_patience * tc['val_every_n_epochs']} epochs).",
                            flush=True,
                        )
                        tracker.log_metrics({"early_stop_epoch": epoch + 1}, step=epoch + 1)
                        break

            if (epoch + 1) % tc["save_every_n_epochs"] == 0:
                save_checkpoint(
                    model, optimizer, epoch + 1, 2, avg_losses["loss/total"], cfg,
                    scheduler=scheduler, best_val_loss=best_val_loss, es_no_improve=_es_no_improve,
                )
                rotate_checkpoints(ckpt_dir, phase=2, keep_last=keep_last)

            tracker.log_metrics(avg_losses, step=epoch + 1)
            print(
                f"[P2] Epoch {epoch+1:3d}/{tc['epochs']}  "
                f"recon={avg_losses['loss/recon_mse']:.5f}  "
                f"disc_acc={avg_losses['disc/accuracy']:.3f}  "
                f"grl_lam={lam:.3f}  "
                f"total={avg_losses['loss/total']:.5f}  "
                f"kl_w={avg_losses['diag/kl_weather_raw']:.3f}  "
                f"kl_c={avg_losses['diag/kl_content_raw']:.3f}  ",
                flush=True,
            )

        tracker.log_artifact(str(best_ckpt_path))

    print(f"\n[Phase 2 DONE] Best checkpoint: {best_ckpt_path}")
    return best_ckpt_path


# ---------------------------------------------------------------------------
# Phase 3 — Calibration (compute P-95 thresholds)
# ---------------------------------------------------------------------------

def run_calibration(cfg: dict, resume: str, config_path: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Calibration] Device: {device}")

    model = DisentangledVAE.from_config(cfg).to(device)
    load_checkpoint(resume, model)
    model.eval()

    cal_ds = A2D2Dataset.from_config(cfg, split="calibration", phase=1)
    _nw = int(os.environ.get("SOTIF_NUM_WORKERS", 0))
    cal_loader = build_dataloader(
        cal_ds, batch_size=256, shuffle=False, num_workers=_nw
    )
    print(f"[Calibration] Dataset: {cal_ds}")

    all_dkl_c = []
    all_dkl_w = []

    with torch.no_grad():
        for features, _ in cal_loader:
            features = features.to(device, non_blocking=True)
            dkl_c, dkl_w = model.compute_dkl_scores(features)
            all_dkl_c.extend(dkl_c.cpu().numpy().tolist())
            all_dkl_w.extend(dkl_w.cpu().numpy().tolist())

    pct = cfg["calibration"]["percentile"]
    tau_c = float(np.percentile(all_dkl_c, pct))
    tau_w = float(np.percentile(all_dkl_w, pct))

    print(f"\n[Calibration] n_frames       : {len(all_dkl_c)}")
    print(f"[Calibration] P-{pct} DKL(z_c): {tau_c:.4f}  → tau_c (domain OOD threshold)")
    print(f"[Calibration] P-{pct} DKL(z_w): {tau_w:.4f}  → tau_w (weather OOD threshold)")

    # Write thresholds back to YAML
    with open(config_path) as f:
        raw = f.read()
    raw = raw.replace("threshold_tau_c: null", f"threshold_tau_c: {tau_c:.6f}")
    raw = raw.replace("threshold_tau_w: null", f"threshold_tau_w: {tau_w:.6f}")
    with open(config_path, "w") as f:
        f.write(raw)
    print(f"[Calibration] Thresholds written to {config_path}")

    # Also save to a JSON for the inference / supervisory layer
    out = {
        "tau_c": tau_c,
        "tau_w": tau_w,
        "percentile": pct,
        "n_cal_frames": len(all_dkl_c),
        "cal_sequence": cfg["data"]["splits"]["calibration"]["sequences"],
    }
    out_path = Path(cfg["checkpoints"]["dir"]) / "calibration_thresholds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Calibration] JSON saved: {out_path}")

    # Log to MLflow
    tracker = MLflowTracker(
        experiment_name=cfg["experiment"]["name"],
        tracking_uri=cfg["experiment"]["mlflow_tracking_uri"],
        run_name="calibration",
    )
    with tracker:
        tracker.log_params({
            "cal_percentile": pct,
            "threshold_tau_c": tau_c,
            "threshold_tau_w": tau_w,
            "n_cal_frames": len(all_dkl_c),
        })
        tracker.log_artifact(str(out_path))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Branch A — Disentangled VAE training (3-phase)"
    )
    parser.add_argument(
        "--config", default="configs/branch_a.yaml",
        help="Path to branch_a.yaml config file"
    )
    parser.add_argument(
        "--phase", required=True, choices=["1", "2", "cal"],
        help="Training phase: 1 (clean), 2 (corruptions+GRL), cal (calibrate)"
    )
    parser.add_argument(
        "--resume", default=None,
        help="Path to checkpoint .pt to resume from"
    )
    parser.add_argument(
        "--max-epochs", type=int, default=None,
        help="Override epochs from config (useful for dry runs, e.g. --max-epochs 2)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Dry-run override: cap epochs for quick end-to-end check
    if args.max_epochs is not None:
        cfg["training"]["phase1"]["epochs"] = min(
            args.max_epochs, cfg["training"]["phase1"]["epochs"]
        )
        cfg["training"]["phase2"]["epochs"] = min(
            args.max_epochs, cfg["training"]["phase2"]["epochs"]
        )
        # Also adjust val/save frequency so something actually fires
        for phase in ("phase1", "phase2"):
            cfg["training"][phase]["val_every_n_epochs"] = 1
            cfg["training"][phase]["save_every_n_epochs"] = args.max_epochs
        print(f"[DRY RUN] Capped to {args.max_epochs} epoch(s) per phase")

    if args.phase == "1":
        run_phase1(cfg, resume=args.resume)

    elif args.phase == "2":
        if args.resume is None:
            # Try to find best Phase 1 checkpoint automatically
            ckpt_dir = Path(cfg["checkpoints"]["dir"])
            candidates = sorted(ckpt_dir.glob("phase1_*best*.pt"))
            if candidates:
                args.resume = str(candidates[-1])
                print(f"[Auto-resume] Found Phase 1 checkpoint: {args.resume}")
            else:
                raise ValueError(
                    "Phase 2 requires a Phase 1 checkpoint. "
                    "Pass --resume path/to/phase1_best.pt"
                )
        run_phase2(cfg, resume=args.resume)

    elif args.phase == "cal":
        if args.resume is None:
            ckpt_dir = Path(cfg["checkpoints"]["dir"])
            candidates = sorted(ckpt_dir.glob("phase2_*best*.pt"))
            if candidates:
                args.resume = str(candidates[-1])
                print(f"[Auto-resume] Found Phase 2 checkpoint: {args.resume}")
            else:
                raise ValueError(
                    "Calibration requires a Phase 2 checkpoint. "
                    "Pass --resume path/to/phase2_best.pt"
                )
        run_calibration(cfg, resume=args.resume, config_path=args.config)


if __name__ == "__main__":
    main()
