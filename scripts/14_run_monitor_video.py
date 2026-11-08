"""Stage 14 — Run person SOTIF monitor on an arbitrary video or image folder.

What this script does
---------------------
1. Loads fitted PersonDistribution + calibrated threshold.
2. Processes every frame: YOLO → keep person predictions → crop → ResNet-50 → score.
3. Flags detections whose Mahalanobis distance exceeds the threshold.
4. Writes:
     - annotated output video (optional)
     - frame-level CSV + detection-level CSV / JSONL
     - run_metadata.json
5. If the source is from BDD100K (labels available via --labels-dir), also
   computes the full evaluation metric suite.

Usage
-----
    python scripts/14_run_monitor_video.py --source path/to/video.mp4
    python scripts/14_run_monitor_video.py --source path/to/images_dir --save-video
    python scripts/14_run_monitor_video.py --source ... --labels-dir path/to/labels
    python scripts/14_run_monitor_video.py --source ... --threshold-mode roc
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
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
from src.monitor.runner import PersonMonitorRunner, save_run_results

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run person monitor on video/images")
    p.add_argument("--source",       required=True,
                   help="Video file or directory of images")
    p.add_argument("--config",       default="configs/bdd100k_monitor.yaml")
    p.add_argument("--output-dir",   default="",
                   help="Output directory (default: outputs.video_output_dir from config)")
    p.add_argument("--labels-dir",   default="",
                   help="Optional GT label directory (YOLO format) for metric computation")
    p.add_argument("--threshold-mode", default="percentile",
                   choices=["percentile", "roc"])
    p.add_argument("--max-frames",   type=int, default=0)
    p.add_argument("--save-video",   action="store_true",
                   help="Write annotated output video")
    p.add_argument("--show",         action="store_true",
                   help="Display frames interactively (requires display)")
    p.add_argument("--device",       default="auto")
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
    source = Path(args.source).expanduser()

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg.outputs.video_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem if source.is_file() else source.name

    print("=" * 70)
    print("STAGE 14: PERSON MONITOR — LIVE INFERENCE")
    print("=" * 70)
    print(f"  Source          : {source}")
    print(f"  Output dir      : {out_dir}")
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

    # ------------------------------------------------------------------
    # Load backbone — use feature_layer from config so A2D2/BDD100K both work correctly
    feature_layer = str(cfg.monitor.get("feature_layer", "gap"))
    backbone = ResNet50FeatureExtractor(pretrained=True, feature_layer=feature_layer).to(device)
    backbone.eval()
    logger.info("Backbone feature layer: %s  (%d-d)", feature_layer, backbone.feature_dim)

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
    # Build runner
    runner = PersonMonitorRunner(
        backbone=backbone,
        yolo=yolo,
        distribution=distribution,
        calibration=cal,
        use_roc_threshold=(args.threshold_mode == "roc"),
        person_class_id=cfg.monitor.yolo_person_class_id,  # COCO 0=person (not A2D2 GT class 2)
        crop_size=cfg.features.crop_size,
        min_crop_px=cfg.features.min_crop_px,
        batch_size=cfg.features.batch_size,
        device=device,
    )

    threshold = runner.threshold
    print(f"  Threshold       : {threshold:.4f}")

    # ------------------------------------------------------------------
    # Optional video writer setup
    video_writer = None
    if args.save_video:
        video_path = out_dir / f"{stem}_annotated.mp4"
        # We open the writer lazily on the first frame (need dimensions)

    # ------------------------------------------------------------------
    # Process frames
    frame_records = []
    n_flagged_total = 0

    for frame_record in runner.process_source(source, max_frames=args.max_frames):
        frame_records.append(frame_record)
        n_flagged_total += frame_record.n_flagged

        if (args.save_video or args.show) and source.is_file() and source.suffix.lower() in _VIDEO_EXT:
            # For annotated video we need raw frames; re-read via cv2 is expensive.
            # This branch is left as a post-processing step below.
            pass

        if frame_record.frame_idx % 100 == 0:
            logger.info(
                "Frame %d: %d person preds, %d flagged",
                frame_record.frame_idx,
                frame_record.n_person_predictions,
                frame_record.n_flagged,
            )

    # ------------------------------------------------------------------
    # Save run results
    save_run_results(frame_records, out_dir, stem=stem)

    # Metadata
    metadata = {
        "source": str(source),
        "n_frames": len(frame_records),
        "n_person_predictions": sum(f.n_person_predictions for f in frame_records),
        "n_flagged": n_flagged_total,
        "flag_rate": (n_flagged_total / max(1, sum(f.n_person_predictions for f in frame_records))),
        "threshold": threshold,
        "threshold_mode": args.threshold_mode,
        "distribution_path": str(dist_path),
        "calibration_path": str(cal_path),
    }
    meta_path = out_dir / f"{stem}_run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))

    # ------------------------------------------------------------------
    # Optional annotated video (re-render)
    if args.save_video:
        _render_annotated_video(
            source=source,
            frame_records=frame_records,
            out_dir=out_dir,
            stem=stem,
            threshold=threshold,
            max_frames=args.max_frames,
        )

    # ------------------------------------------------------------------
    # Optional metric evaluation against GT labels
    if args.labels_dir:
        _compute_evaluation_metrics(
            source=source,
            labels_dir=args.labels_dir,
            frame_records=frame_records,
            cfg=cfg,
            distribution=distribution,
            backbone=backbone,
            yolo=yolo,
            threshold=threshold,
            device=device,
            out_dir=out_dir,
            stem=stem,
        )

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("RUN COMPLETE")
    print("=" * 70)
    print(f"  Frames processed       : {len(frame_records)}")
    print(f"  Person predictions     : {metadata['n_person_predictions']}")
    print(f"  Flagged (suspect)      : {n_flagged_total}")
    print(f"  Flag rate              : {metadata['flag_rate']:.3f}")
    print(f"\n  Output dir : {out_dir}")
    print(f"  Metadata   : {meta_path}")


# ------------------------------------------------------------------
# Helper: annotated video renderer
# ------------------------------------------------------------------

def _render_annotated_video(
    source: Path,
    frame_records,
    out_dir: Path,
    stem: str,
    threshold: float,
    max_frames: int,
) -> None:
    if not (source.is_file() and source.suffix.lower() in _VIDEO_EXT):
        logger.warning("Annotated video only supported for video files; skipping.")
        return

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        logger.warning("Could not re-open video for annotation: %s", source)
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = out_dir / f"{stem}_annotated.mp4"
    writer   = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    record_map = {r.frame_idx: r for r in frame_records}

    # Colour palette for non-person YOLO classes (class_id → BGR)
    _CLASS_COLOURS = {}
    def _class_colour(class_id: int):
        if class_id not in _CLASS_COLOURS:
            import random
            rng = random.Random(class_id * 7919)
            _CLASS_COLOURS[class_id] = (rng.randint(80,220), rng.randint(80,220), rng.randint(80,220))
        return _CLASS_COLOURS[class_id]

    frame_idx = 0
    while True:
        if max_frames and frame_idx >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break

        rec = record_map.get(frame_idx)
        if rec:
            # ── 1. Draw non-person YOLO detections (thin, muted colour) ──────
            for od in rec.other_detections:
                col = _class_colour(od.class_id)
                cv2.rectangle(frame,
                              (int(od.x1), int(od.y1)),
                              (int(od.x2), int(od.y2)), col, 1)
                lbl = f"{od.class_name} {od.conf:.2f}"
                cv2.putText(frame, lbl,
                            (int(od.x1), max(14, int(od.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

            # ── 2. Draw person detections with monitor score ──────────────────
            for det in rec.detections:
                if det.flagged:
                    box_col  = (0, 0, 220)      # red  → ALERT
                    txt_col  = (0, 0, 255)
                    status   = "ALERT"
                else:
                    box_col  = (0, 180, 0)      # green → OK
                    txt_col  = (0, 220, 0)
                    status   = "OK"

                # Thicker box for persons
                cv2.rectangle(frame,
                              (int(det.x1), int(det.y1)),
                              (int(det.x2), int(det.y2)), box_col, 2)

                # Top label: class + confidence
                top_lbl = f"Person {det.yolo_conf:.2f}"
                cv2.putText(frame, top_lbl,
                            (int(det.x1), max(14, int(det.y1) - 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA)

                # Bottom label: monitor score + status
                bot_lbl = f"DM={det.mahalanobis:.2f} | {status}"
                cv2.putText(frame, bot_lbl,
                            (int(det.x1), max(14, int(det.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA)

            # ── 3. HUD bar at top ─────────────────────────────────────────────
            hud = (f"Frame {frame_idx}  |  "
                   f"persons={rec.n_person_predictions}  "
                   f"flagged={rec.n_flagged}  |  "
                   f"threshold={threshold:.2f}")
            cv2.rectangle(frame, (0, 0), (width, 28), (15, 15, 15), -1)
            cv2.putText(frame, hud, (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1, cv2.LINE_AA)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    logger.info("Annotated video saved to %s", out_path)


# ------------------------------------------------------------------
# Helper: evaluation against GT
# ------------------------------------------------------------------

def _compute_evaluation_metrics(
    source, labels_dir, frame_records, cfg, distribution,
    backbone, yolo, threshold, device, out_dir, stem,
) -> None:
    logger.info("Computing evaluation metrics against GT labels in %s", labels_dir)
    try:
        from src.monitor.evaluator import evaluate_split, save_records
        from src.monitor.metrics import compute_metrics
        import json

        images_dir = source if source.is_dir() else source.parent
        metrics, records = evaluate_split(
            images_dir=str(images_dir),
            labels_dir=str(labels_dir),
            distribution=distribution,
            backbone=backbone,
            yolo=yolo,
            person_class_id=cfg.monitor.person_class_id,
            iou_threshold=cfg.monitor.iou_match_threshold,
            threshold=threshold,
            crop_size=cfg.features.crop_size,
            min_crop_px=cfg.features.min_crop_px,
            batch_size=cfg.features.batch_size,
            device=device,
        )
        metrics_path = out_dir / f"{stem}_eval_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
        save_records(records, out_dir, stem=f"{stem}_eval")
        logger.info("Evaluation metrics saved to %s", metrics_path)
        print(f"\n  GT evaluation metrics: {metrics_path}")
        for k in ("auroc", "f1_at_threshold", "fpr_at_95_tpr"):
            v = metrics.get(k)
            if v is not None:
                print(f"    {k}: {v:.4f}")
    except Exception as exc:
        logger.error("Could not compute GT metrics: %s", exc)


if __name__ == "__main__":
    main()
