"""Stage 12 — Calibrate person monitor threshold on the BDD100K validation split.

What this script does
---------------------
1. Loads the fitted PersonDistribution from Stage 11.
2. Runs YOLO on images/val.
3. Keeps only person-class predictions.
4. Matches each prediction to GT boxes (class_id 3) using IoU.
5. Labels each prediction:
     correct_person   → Mahalanobis distance should be low  (y=0)
     wrong_class / fp → Mahalanobis distance should be high (y=1)
6. Calibrates two thresholds:
     threshold_percentile — P-th percentile of correct-person scores
     threshold_roc        — threshold at target TPR on ROC curve
7. Saves calibration result + validation metrics to outputs.calibration_npz.

Usage
-----
    python scripts/12_calibrate_monitor.py
    python scripts/12_calibrate_monitor.py --max-images 2000
"""

from __future__ import annotations

import argparse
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
from src.monitor.calibrator import calibrate, save_calibration
from src.monitor.metrics import compute_metrics
from src.monitor.evaluator import evaluate_split, save_records
from src.common.tracking.factory import get_tracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate person monitor threshold on val set")
    p.add_argument("--config",     default="configs/bdd100k_monitor.yaml")
    p.add_argument("--max-images", type=int, default=0, help="0 = all val images")
    p.add_argument("--device",     default="auto")
    return p.parse_args()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def main() -> None:
    args = parse_args()

    base_cfg_path = PROJECT_ROOT / "configs" / "base.yaml"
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

    print("=" * 70)
    print("STAGE 12: CALIBRATE PERSON MONITOR")
    print("=" * 70)
    print(f"  Distribution : {cfg.outputs.distribution_npz}")
    print(f"  Val images   : {cfg.data.images_val}")
    print(f"  Val labels   : {cfg.data.labels_val}")
    print(f"  Output       : {cfg.outputs.calibration_npz}")
    print(f"  Device       : {device}")

    # ------------------------------------------------------------------
    # Load distribution
    dist_path = Path(cfg.outputs.distribution_npz)
    if not dist_path.exists():
        raise FileNotFoundError(
            f"Distribution not found: {dist_path}\nRun Stage 11 first."
        )
    distribution = PersonDistribution.load(dist_path)
    logger.info("Loaded distribution: %s", distribution.summary())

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

    # ------------------------------------------------------------------
    # Run evaluation on val to collect scores + labels
    # For A2D2 (3-split design): use split_file_cal → calibration sequences only.
    # For BDD100K: split_file is not used — BDD100KSplit ignores it.
    _fmt = str(cfg.get("dataset_format", "bdd100k")).lower().strip()
    _split_file_cal = None
    if _fmt == "a2d2":
        try:
            _v = str(cfg.data.split_file_cal).strip()
            if _v and _v.lower() not in ("none", "null", ""):
                _split_file_cal = _v
        except Exception:
            pass
        logger.info("A2D2 calibration split file: %s",
                    _split_file_cal or "NONE — using all sequences (check config)")

    _, records = evaluate_split(
        images_dir=cfg.data.images_val,
        labels_dir=cfg.data.labels_val,
        distribution=distribution,
        backbone=backbone,
        yolo=yolo,
        person_class_id=cfg.monitor.person_class_id,
        yolo_person_class_id=cfg.monitor.yolo_person_class_id,
        iou_threshold=cfg.monitor.iou_match_threshold,
        threshold=None,   # no threshold yet
        crop_size=cfg.features.crop_size,
        min_crop_px=cfg.features.min_crop_px,
        batch_size=cfg.features.batch_size,
        device=device,
        max_images=args.max_images,
        dataset_format=_fmt,
        split_file=_split_file_cal,
    )

    if not records:
        raise RuntimeError(
            "No person predictions found in validation split. "
            "Check YOLO weights and val data paths."
        )

    scores   = np.array([r["mahalanobis"] for r in records])
    y_true   = np.array([r["y_true"]      for r in records], dtype=np.int32)

    correct_scores   = scores[y_true == 0]
    incorrect_scores = scores[y_true == 1]

    logger.info("Val correct person preds   : %d", len(correct_scores))
    logger.info("Val incorrect person preds : %d", len(incorrect_scores))

    # ------------------------------------------------------------------
    # Calibrate
    cal = calibrate(
        correct_scores=correct_scores,
        incorrect_scores=incorrect_scores,
        percentile=float(cfg.monitor.calibration.percentile),
        target_tpr=float(cfg.monitor.calibration.target_tpr),
    )

    # ------------------------------------------------------------------
    # Re-compute metrics at both thresholds so we know the trade-offs
    metrics_pct = compute_metrics(y_true, scores, threshold=cal.threshold_percentile)
    metrics_roc = compute_metrics(y_true, scores, threshold=cal.threshold_roc)

    # ------------------------------------------------------------------
    # Save calibration
    cal_path = Path(cfg.outputs.calibration_npz)
    save_calibration(cal, cal_path)
    logger.info("Saved calibration to %s", cal_path)

    # Save evaluation records for offline analysis
    eval_dir = Path(cfg.outputs.evaluation_dir)
    save_records(records, eval_dir, stem="val_calibration")

    # ------------------------------------------------------------------
    # Tracking
    tracker = get_tracker(
        enabled=cfg.mlflow.enabled,
        experiment_name=cfg.mlflow.experiment_name,
        run_name="12_calibrate_monitor",
    )
    with tracker:
        tracker.log_params({
            "stage": "12_calibrate_monitor",
            "iou_threshold": cfg.monitor.iou_match_threshold,
            "percentile": cfg.monitor.calibration.percentile,
            "target_tpr": cfg.monitor.calibration.target_tpr,
            "n_val_correct": cal.n_correct,
            "n_val_incorrect": cal.n_incorrect,
        })
        tracker.log_metrics({
            "threshold_percentile": cal.threshold_percentile,
            "threshold_roc": cal.threshold_roc,
            "score_ratio": cal.score_ratio,
            "auroc_val": metrics_pct.get("auroc", float("nan")),
            "fpr95_val": metrics_pct.get("fpr_at_95_tpr", float("nan")),
            "f1_pct": metrics_pct.get("f1_at_threshold", float("nan")),
            "f1_roc": metrics_roc.get("f1_at_threshold", float("nan")),
        })
        tracker.log_artifact(str(cal_path), "calibration")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)
    print(f"  n_correct_val   : {cal.n_correct}")
    print(f"  n_incorrect_val : {cal.n_incorrect}")
    print(f"  score_ratio     : {cal.score_ratio:.3f}  (>1 = monitor is informative)")
    print(f"\n  Correct person score distribution:")
    print(f"    mean ± std : {cal.correct_mean:.4f} ± {cal.correct_std:.4f}")
    print(f"    p50 / p95 / p99: {cal.correct_p50:.4f} / {cal.correct_p95:.4f} / {cal.correct_p99:.4f}")
    print(f"\n  Threshold (percentile-{cfg.monitor.calibration.percentile}): {cal.threshold_percentile:.4f}")
    print(f"  Threshold (ROC @{cfg.monitor.calibration.target_tpr} TPR)   : {cal.threshold_roc:.4f}")
    print(f"\n  Val metrics @ percentile threshold:")
    _print_metrics(metrics_pct)
    print(f"\n  Val metrics @ ROC threshold:")
    _print_metrics(metrics_roc)
    print(f"\n  Saved: {cal_path}")


def _print_metrics(m: dict) -> None:
    for k in ("auroc", "auprc", "fpr_at_95_tpr", "fpr_at_90_tpr",
              "precision_at_threshold", "recall_at_threshold",
              "f1_at_threshold", "accuracy_at_threshold",
              "tp", "fp", "tn", "fn"):
        v = m.get(k)
        if v is not None:
            print(f"    {k:<35}: {v}")


if __name__ == "__main__":
    main()
