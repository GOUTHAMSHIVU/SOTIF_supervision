"""Stage 13 — Evaluate person monitor on the held-out test / val split.

What this script does
---------------------
1. Loads fitted PersonDistribution (Stage 11).
2. Loads calibrated threshold (Stage 12).
3. Runs YOLO + monitor on images/val (or images/test if labels exist).
4. Matches predictions to GT and computes the full metric suite:
     AUROC, AUPRC, AP, FPR@95%, FPR@90%, precision, recall, F1, accuracy,
     TP/FP/TN/FN, mean scores per class, separation ratio.
5. Saves metrics JSON, per-prediction CSV/JSONL, and a simple PR-ROC plot.

Usage
-----
    python scripts/13_evaluate_monitor.py
    python scripts/13_evaluate_monitor.py --split val --max-images 1000
    python scripts/13_evaluate_monitor.py --split test --threshold-mode roc
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf

from src.models.backbone import ResNet50FeatureExtractor
from src.models.perception_yolo import YOLOPerception
from src.monitor.distribution import PersonDistribution
from src.monitor.calibrator import load_calibration
from src.monitor.metrics import compute_metrics
from src.monitor.evaluator import evaluate_split, save_records
from src.common.tracking.factory import get_tracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate person monitor on BDD100K")
    p.add_argument("--config",          default="configs/bdd100k_monitor.yaml")
    p.add_argument("--split",           default="test", choices=["val", "test"],
                   help="Dataset split to evaluate on (default: test)")
    p.add_argument("--threshold-mode",  default="percentile",
                   choices=["percentile", "roc"],
                   help="Which calibrated threshold to use")
    p.add_argument("--max-images",      type=int, default=0)
    p.add_argument("--device",          default="auto")
    p.add_argument("--no-plot",         action="store_true",
                   help="Skip ROC/PR curve plots")
    return p.parse_args()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def main() -> None:
    args = parse_args()

    base_cfg_path    = PROJECT_ROOT / "configs" / "base.yaml"
    monitor_cfg_path = PROJECT_ROOT / args.config

    if base_cfg_path.exists():
        cfg = OmegaConf.merge(
            OmegaConf.load(str(base_cfg_path)),
            OmegaConf.load(str(monitor_cfg_path)),
        )
    else:
        cfg = OmegaConf.load(str(monitor_cfg_path))
    OmegaConf.resolve(cfg)

    device = _resolve_device(args.device)

    # For A2D2, images_test/labels_test may not exist in config — fall back to
    # images_val/labels_val (same root dir; split_file_test controls the sequences).
    def _cfg_get(node, key, fallback):
        try:
            v = getattr(node, key)
            return v if v else fallback
        except Exception:
            return fallback

    if args.split == "val":
        images_dir = cfg.data.images_val
        labels_dir = cfg.data.labels_val
    else:  # "test"
        images_dir = _cfg_get(cfg.data, "images_test", cfg.data.images_val)
        labels_dir = _cfg_get(cfg.data, "labels_test", cfg.data.labels_val)
    labels_dir = labels_dir or None   # empty string → None

    print("=" * 70)
    print(f"STAGE 13: EVALUATE PERSON MONITOR  [{args.split.upper()} split]")
    print("=" * 70)
    print(f"  Images dir      : {images_dir}")
    print(f"  Labels dir      : {labels_dir or '(none — skip GT matching)'}")
    print(f"  Distribution    : {cfg.outputs.distribution_npz}")
    print(f"  Calibration     : {cfg.outputs.calibration_npz}")
    print(f"  Threshold mode  : {args.threshold_mode}")
    print(f"  Device          : {device}")

    # ------------------------------------------------------------------
    # Load distribution
    dist_path = Path(cfg.outputs.distribution_npz)
    if not dist_path.exists():
        raise FileNotFoundError(f"Distribution not found: {dist_path}. Run Stage 11.")
    distribution = PersonDistribution.load(dist_path)

    # ------------------------------------------------------------------
    # Load calibration
    cal_path = Path(cfg.outputs.calibration_npz)
    if not cal_path.exists():
        raise FileNotFoundError(f"Calibration not found: {cal_path}. Run Stage 12.")
    cal = load_calibration(cal_path)
    threshold = (cal.threshold_roc if args.threshold_mode == "roc"
                 else cal.threshold_percentile)
    logger.info("Using threshold = %.4f (%s)", threshold, args.threshold_mode)

    # ------------------------------------------------------------------
    # Load backbone
    feature_layer = str(cfg.monitor.get("feature_layer", "gap"))
    backbone = ResNet50FeatureExtractor(
        pretrained=True, feature_layer=feature_layer
    ).to(device)
    backbone.eval()
    logger.info("Backbone feature layer : %s  (%d-d)", feature_layer, backbone.feature_dim)

    # ------------------------------------------------------------------
    # Build YOLO
    yolo_device = args.device
    if yolo_device == "auto":
        yolo_device = "0" if torch.cuda.is_available() else "cpu"

    yolo = YOLOPerception(
        weights=cfg.yolo.weights,
        conf_threshold=cfg.yolo.conf_threshold,
        iou_threshold=cfg.yolo.iou_threshold,
        imgsz=cfg.yolo.imgsz,
        device=yolo_device,
    )

    # For A2D2 (3-split design): use split_file_test for the final evaluation.
    # "val" mode falls back to split_file_val for backward compatibility.
    # For BDD100K: split_file is ignored by BDD100KSplit.
    _fmt = str(cfg.get("dataset_format", "bdd100k")).lower().strip()
    _split_file = None
    if _fmt == "a2d2":
        try:
            _sf_key = "split_file_test" if args.split == "test" else "split_file_val"
            _v = str(getattr(cfg.data, _sf_key, "")).strip()
            if _v and _v.lower() not in ("none", "null", ""):
                _split_file = _v
        except Exception:
            pass
        logger.info("A2D2 evaluation split file (%s): %s",
                    args.split, _split_file or "NONE — using all sequences (check config)")

    # ------------------------------------------------------------------
    # Evaluate
    metrics, records = evaluate_split(
        images_dir=images_dir,
        labels_dir=labels_dir,
        distribution=distribution,
        backbone=backbone,
        yolo=yolo,
        person_class_id=cfg.monitor.person_class_id,
        yolo_person_class_id=cfg.monitor.yolo_person_class_id,
        iou_threshold=cfg.monitor.iou_match_threshold,
        threshold=threshold,
        crop_size=cfg.features.crop_size,
        min_crop_px=cfg.features.min_crop_px,
        batch_size=cfg.features.batch_size,
        device=device,
        max_images=args.max_images,
        dataset_format=_fmt,
        split_file=_split_file,
    )

    # ------------------------------------------------------------------
    # Save artefacts
    eval_dir = Path(cfg.outputs.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{args.split}_{args.threshold_mode}"
    metrics_path = eval_dir / f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    save_records(records, eval_dir, stem=stem)

    # ------------------------------------------------------------------
    # Optional plots (requires matplotlib)
    if not args.no_plot and records and metrics.get("auroc") is not None:
        _plot_curves(records, eval_dir, stem)

    # ------------------------------------------------------------------
    # Tracking
    tracker = get_tracker(
        enabled=cfg.mlflow.enabled,
        experiment_name=cfg.mlflow.experiment_name,
        run_name=f"13_evaluate_monitor_{args.split}",
    )
    float_metrics = {k: float(v) for k, v in metrics.items()
                     if isinstance(v, (int, float)) and not np.isnan(float(v if v is not None else float("nan")))}
    with tracker:
        tracker.log_params({
            "stage": "13_evaluate_monitor",
            "split": args.split,
            "threshold_mode": args.threshold_mode,
            "threshold": threshold,
        })
        tracker.log_metrics(float_metrics)
        tracker.log_artifact(str(metrics_path), "metrics")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"EVALUATION RESULTS  [{args.split.upper()}]")
    print("=" * 70)
    _print_report(metrics, threshold, args.threshold_mode)
    print(f"\n  Metrics JSON : {metrics_path}")
    print(f"  Records dir  : {eval_dir}")


def _print_report(m: dict, threshold: float, mode: str) -> None:
    rows = [
        ("threshold",         f"{threshold:.4f}  ({mode})"),
        ("n_total",           m.get("n_total")),
        ("n_correct_preds",   m.get("n_negative")),
        ("n_incorrect_preds", m.get("n_positive")),
        ("---", ""),
        ("AUROC",             f"{m.get('auroc', float('nan')):.4f}"),
        ("AUPRC",             f"{m.get('auprc', float('nan')):.4f}"),
        ("Average Precision", f"{m.get('average_precision', float('nan')):.4f}"),
        ("FPR @ 95% TPR",     f"{m.get('fpr_at_95_tpr', float('nan')):.4f}"),
        ("FPR @ 90% TPR",     f"{m.get('fpr_at_90_tpr', float('nan')):.4f}"),
        ("---", ""),
        ("Precision",         f"{m.get('precision_at_threshold', float('nan')):.4f}"),
        ("Recall / TPR",      f"{m.get('recall_at_threshold', float('nan')):.4f}"),
        ("F1",                f"{m.get('f1_at_threshold', float('nan')):.4f}"),
        ("Accuracy",          f"{m.get('accuracy_at_threshold', float('nan')):.4f}"),
        ("TP / FP / TN / FN", f"{m.get('tp')} / {m.get('fp')} / {m.get('tn')} / {m.get('fn')}"),
        ("---", ""),
        ("Mean score (incorrect)", f"{m.get('mean_score_incorrect', float('nan')):.4f}"),
        ("Mean score (correct)",   f"{m.get('mean_score_correct',   float('nan')):.4f}"),
        ("Separation ratio",       f"{m.get('separation_ratio',     float('nan')):.3f}"),
    ]
    for label, val in rows:
        if label == "---":
            print("  " + "-" * 50)
        else:
            print(f"  {label:<30}: {val}")


def _plot_curves(records: list, out_dir: Path, stem: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping plots.")
        return

    scores = np.array([r["mahalanobis"] for r in records])
    y_true = np.array([r["y_true"]      for r in records], dtype=np.int32)

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return

    order  = np.argsort(-scores)
    y_sort = y_true[order]
    n_pos  = int(y_true.sum())
    n_neg  = len(y_true) - n_pos

    tp  = np.cumsum(y_sort)
    fp  = np.cumsum(1 - y_sort)
    tpr = tp / max(n_pos, 1)
    fpr = fp / max(n_neg, 1)
    pre = tp / np.maximum(tp + fp, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    auroc_approx = float(np.trapz(tpr, fpr))
    ax1.plot(fpr, tpr, lw=1.5, label=f"AUROC ≈ {auroc_approx:.3f}")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve — Person Monitor")
    ax1.legend()
    ax1.grid(alpha=0.3)

    rec = tp / max(n_pos, 1)
    ax2.plot(rec, pre, lw=1.5)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve — Person Monitor")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / f"{stem}_curves.png"
    fig.savefig(str(plot_path), dpi=120)
    plt.close(fig)
    logger.info("Saved curves to %s", plot_path)


if __name__ == "__main__":
    main()
