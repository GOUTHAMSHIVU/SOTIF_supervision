"""
run_supervisor.py
-----------------
SOTIF dual-branch supervisor — inference entry point.

Processes a video or image folder frame-by-frame through:
  Branch A : DisentangledVAE scene monitor  → ODD status + weather class
  Branch B : YOLO + Mahalanobis person monitor → per-detection anomaly flags

Outputs per run:
  supervisor_<stem>.jsonl     — one JSON record per frame (full spec schema)
  supervisor_<stem>_config.json — model paths, thresholds, CLI settings
  evaluated_<stem>.mp4        — annotated video (if --save-video)

Usage
-----
  python scripts/run_supervisor.py \\
      --source  path/to/video.mp4 \\
      --branch-a-ckpt   checkpoints/branch_a/phase2_best.pt \\
      --branch-a-cal    checkpoints/branch_a/calibration_thresholds.json \\
      --branch-a-config configs/branch_a.yaml \\
      --branch-b-dist   models/person_distribution.npz \\
      --branch-b-cal    models/person_calibration.npz \\
      --yolo-weights    yolo11n.pt \\
      --output-dir      outputs/supervisor \\
      --save-video

  # Quick dry-run (first 50 frames only)
  python scripts/run_supervisor.py ... --max-frames 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import ResNet50FeatureExtractor
from src.models.perception_yolo import YOLOPerception
from src.monitor.distribution import PersonDistribution
from src.monitor.calibrator import load_calibration
from src.monitor.runner import PersonMonitorRunner
from src.suprevisor.branch_a_monitor import BranchAMonitor
from src.suprevisor.supervisor import Supervisor


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VIDEO_EXT  = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
_IMAGE_EXT  = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

_ODD_COLOR  = {
    "IN_ODD":      (0,   200,   0),   # green
    "OUTSIDE_ODD": (0,    60, 220),   # orange-red (BGR)
    "UNKNOWN":     (160, 160, 160),   # grey
}
_ENV_COLOR  = {
    "GOOD":     (0, 200,   0),
    "NOT_GOOD": (0,  60, 220),
    "UNKNOWN":  (160, 160, 160),
}
_FLAG_COLOR   = (0,   0, 220)   # red  (BGR) — flagged detection
_NORMAL_COLOR = (0, 200,   0)   # green      — normal detection
_HUD_BG       = (20,  20,  20)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SOTIF dual-branch supervisor inference"
    )
    p.add_argument("--source",          required=True,
                   help="Input video file or image folder")
    p.add_argument("--branch-a-ckpt",   required=True,
                   help="Path to DisentangledVAE checkpoint (.pt)")
    p.add_argument("--branch-a-cal",    required=True,
                   help="Path to calibration_thresholds.json")
    p.add_argument("--branch-a-config", default="configs/branch_a.yaml",
                   help="Path to branch_a.yaml config (default: configs/branch_a.yaml)")
    p.add_argument("--branch-b-dist",   required=True,
                   help="Path to person_distribution.npz")
    p.add_argument("--branch-b-cal",    required=True,
                   help="Path to person calibration .npz (CalibrationResult)")
    p.add_argument("--yolo-weights",    default="yolo11n.pt",
                   help="YOLO checkpoint (default: yolo11n.pt)")
    p.add_argument("--yolo-conf",       type=float, default=0.25)
    p.add_argument("--yolo-iou",        type=float, default=0.45)
    p.add_argument("--yolo-imgsz",      type=int,   default=640)
    p.add_argument("--person-class-id", type=int,   default=0,
                   help="YOLO class ID for person (COCO=0, BDD100K=3, default=0)")
    p.add_argument("--use-roc-threshold", action="store_true",
                   help="Use ROC-based Branch B threshold instead of percentile")
    p.add_argument("--output-dir",      default="outputs/supervisor")
    p.add_argument("--save-video",      action="store_true")
    p.add_argument("--max-frames",      type=int, default=0,
                   help="Stop after N frames (0 = all)")
    p.add_argument("--device",          default="auto",
                   help="cuda | cpu | auto")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------

def _put_text_shadowed(
    img: np.ndarray,
    text: str,
    org: tuple,
    font_scale: float = 0.45,
    thickness: int = 1,
    color: tuple = (255, 255, 255),
) -> None:
    """Draw text with a dark shadow for readability on any background."""
    cv2.putText(img, text, (org[0]+1, org[1]+1),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness+1,
                cv2.LINE_AA)
    cv2.putText(img, text, org,
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness,
                cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    record: dict,
) -> np.ndarray:
    """
    Draw the full supervisor overlay on a copy of *frame*.

    Layout
    ------
    Line 1 (HUD bar): Frame NNN | ODD: <status> | Weather: <env_status> (<class>)
    Line 2 (HUD bar): Branch B | persons=N | flagged=N | threshold=XX.XX
    Per-person bbox : Person | YOLO: 0.NN | B: XX.XX [ | FLAG ]
    """
    out = frame.copy()
    h, w = out.shape[:2]

    ba   = record["branch_a"]
    bb   = record["branch_b"]
    fid  = record["frame_id"]
    ts   = record["timestamp"]

    odd_status  = ba.get("odd_status", "UNKNOWN")
    env_status  = ba.get("environment_status", "UNKNOWN")
    wx_class    = ba.get("weather_class", "UNKNOWN")
    dkl_c       = ba.get("content_anomaly_score")
    dkl_w       = ba.get("weather_score")

    persons_det = bb.get("persons_detected", 0)
    persons_flg = bb.get("persons_flagged",  0)
    b_thr       = bb.get("threshold", 0.0)

    # ── HUD background (two lines, 36px each) ────────────────────────────────
    hud_h = 72
    cv2.rectangle(out, (0, 0), (w, hud_h), _HUD_BG, -1)

    # Line 1
    odd_col = _ODD_COLOR.get(odd_status, _ODD_COLOR["UNKNOWN"])
    env_col = _ENV_COLOR.get(env_status, _ENV_COLOR["UNKNOWN"])

    dkl_c_str = f"{dkl_c:.2f}" if dkl_c is not None else "N/A"
    dkl_w_str = f"{dkl_w:.2f}" if dkl_w is not None else "N/A"

    line1_parts = [
        (f"Frame {fid}  |  t={ts:.1f}s", (255, 255, 255)),
        (f"  ODD: ", (200, 200, 200)),
        (f"{odd_status}", odd_col),
        (f"  (DKL_c={dkl_c_str})", (180, 180, 180)),
        (f"  |  Weather: ", (200, 200, 200)),
        (f"{env_status} ({wx_class})", env_col),
        (f"  DKL_w={dkl_w_str}", (180, 180, 180)),
    ]

    x_cursor = 8
    y1 = 22
    for text, color in line1_parts:
        cv2.putText(out, text, (x_cursor, y1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x_cursor += tw

    # Line 2
    line2 = (
        f"Branch B  |  persons={persons_det}  |  flagged={persons_flg}"
        f"  |  threshold={b_thr:.2f}"
    )
    cv2.putText(out, line2, (8, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Per-person bounding boxes ─────────────────────────────────────────────
    for obj in bb.get("objects", []):
        x1, y1_b, x2, y2_b = obj["bbox"]
        flagged   = bool(obj["branch_b_flagged"])
        yolo_conf = float(obj["yolo_confidence"])
        b_score   = float(obj["branch_b_score"])

        color = _FLAG_COLOR if flagged else _NORMAL_COLOR
        cv2.rectangle(out, (x1, y1_b), (x2, y2_b), color, 2)

        label = f"Person | YOLO:{yolo_conf:.2f} | B:{b_score:.2f}"
        if flagged:
            label += " | FLAG"

        # Place label above box, clamp to image bounds
        label_y = max(hud_h + 14, y1_b - 6)
        label_y = min(label_y, h - 4)

        # Small background pill for readability
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx1 = max(0, x1)
        lx2 = min(w, x1 + lw + 6)
        ly1 = max(0, label_y - lh - 2)
        ly2 = label_y + 2
        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), (20, 20, 20), -1)
        _put_text_shadowed(out, label, (lx1 + 3, label_y), 0.42, 1, color)

    return out


# ---------------------------------------------------------------------------
# Frame source iterator
# ---------------------------------------------------------------------------

def _natural_key(s: str):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def iter_frames(source: Path):
    """Yield (frame_bgr, frame_idx, timestamp_ms, fps, total_frames)."""
    if source.is_dir():
        paths = sorted(
            [p for p in source.iterdir() if p.suffix.lower() in _IMAGE_EXT],
            key=lambda p: _natural_key(p.name),
        )
        fps = 10.0
        for idx, img_path in enumerate(paths):
            frame = cv2.imread(str(img_path))
            if frame is not None:
                yield frame, idx, idx * 1000.0 / fps, fps, len(paths)
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source}")
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx   = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                yield frame, idx, ts, fps, total
                idx += 1
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ── Device ───────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ── Resolve paths ─────────────────────────────────────────────────────────
    source    = Path(args.source).expanduser()
    out_dir   = Path(args.output_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem if source.is_file() else source.name

    # ── Branch A ─────────────────────────────────────────────────────────────
    branch_a_monitor = BranchAMonitor(
        checkpoint_path  = args.branch_a_ckpt,
        calibration_path = args.branch_a_cal,
        config_path      = args.branch_a_config,
        device           = device,
    )

    # ── Branch B ─────────────────────────────────────────────────────────────
    yolo_device = "0" if (device.type == "cuda") else "cpu"

    backbone_b = ResNet50FeatureExtractor(
        pretrained=True, feature_layer="layer3_2x2"
    ).to(device)
    backbone_b.eval()

    yolo = YOLOPerception(
        weights       = args.yolo_weights,
        conf_threshold= args.yolo_conf,
        iou_threshold = args.yolo_iou,
        imgsz         = args.yolo_imgsz,
        device        = yolo_device,
    )

    distribution = PersonDistribution.load(args.branch_b_dist)
    calibration  = load_calibration(args.branch_b_cal)
    b_threshold  = (calibration.threshold_roc
                    if args.use_roc_threshold
                    else calibration.threshold_percentile)

    runner = PersonMonitorRunner(
        backbone         = backbone_b,
        yolo             = yolo,
        distribution     = distribution,
        calibration      = calibration,
        use_roc_threshold= args.use_roc_threshold,
        person_class_id  = args.person_class_id,
        device           = device,
    )

    print(f"[BranchB] distribution  : {args.branch_b_dist}")
    print(f"[BranchB] threshold     : {b_threshold:.4f}  (roc={args.use_roc_threshold})")
    print(f"[BranchB] person_class_id={args.person_class_id}")

    # ── Supervisor ────────────────────────────────────────────────────────────
    supervisor = Supervisor()

    # ── Output files ─────────────────────────────────────────────────────────
    jsonl_path  = out_dir / f"supervisor_{stem}.jsonl"
    config_path = out_dir / f"supervisor_{stem}_config.json"
    video_path  = out_dir / f"evaluated_{stem}.mp4"

    video_writer = None

    # ── Run config ────────────────────────────────────────────────────────────
    run_config = {
        "source":            str(source),
        "branch_a_ckpt":     str(args.branch_a_ckpt),
        "branch_a_cal":      str(args.branch_a_cal),
        "branch_a_config":   str(args.branch_a_config),
        "branch_a_tau_c":    branch_a_monitor.tau_c,
        "branch_a_tau_w":    branch_a_monitor.tau_w,
        "branch_b_dist":     str(args.branch_b_dist),
        "branch_b_cal":      str(args.branch_b_cal),
        "branch_b_threshold":b_threshold,
        "branch_b_use_roc":  args.use_roc_threshold,
        "yolo_weights":      args.yolo_weights,
        "yolo_conf":         args.yolo_conf,
        "yolo_iou":          args.yolo_iou,
        "yolo_imgsz":        args.yolo_imgsz,
        "person_class_id":   args.person_class_id,
        "device":            str(device),
        "output_dir":        str(out_dir),
    }
    config_path.write_text(json.dumps(run_config, indent=2))

    # ── Main loop ─────────────────────────────────────────────────────────────
    frame_count   = 0
    ood_count     = 0
    not_good_count= 0
    b_flag_count  = 0

    print(f"\n[Supervisor] Starting inference on: {source}")
    print(f"[Supervisor] Output dir: {out_dir}\n")

    with open(jsonl_path, "w", encoding="utf-8") as jsonl_fh:
        for frame_bgr, frame_idx, ts_ms, fps, total in iter_frames(source):
            if args.max_frames and frame_idx >= args.max_frames:
                break

            # Branch A
            branch_a_result = branch_a_monitor.score(frame_bgr)

            # Branch B
            frame_record = runner.process_frame(
                frame_bgr, frame_idx=frame_idx, timestamp_ms=ts_ms
            )

            # Combine
            record = supervisor.combine(branch_a_result, frame_record, b_threshold)

            # Write JSONL
            jsonl_fh.write(json.dumps(record, default=str) + "\n")

            # Annotate video
            if args.save_video:
                annotated = draw_overlay(frame_bgr, record)
                if video_writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(
                        str(video_path), fourcc, fps, (w, h)
                    )
                video_writer.write(annotated)

            # Running stats
            frame_count += 1
            if branch_a_result.get("odd_status") == "OUTSIDE_ODD":
                ood_count += 1
            if branch_a_result.get("environment_status") == "NOT_GOOD":
                not_good_count += 1
            b_flag_count += frame_record.n_flagged

            if frame_count % 50 == 0:
                pct = (frame_count / total * 100) if total else 0
                print(
                    f"  [{frame_count}/{total or '?'}  {pct:.1f}%]  "
                    f"OOD={ood_count}  NOT_GOOD={not_good_count}  "
                    f"B_flags={b_flag_count}"
                )

    if video_writer is not None:
        video_writer.release()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  SOTIF SUPERVISOR — RUN COMPLETE")
    print("=" * 65)
    print(f"  Frames processed  : {frame_count}")
    print(f"  OUTSIDE_ODD frames: {ood_count}  ({100*ood_count/max(frame_count,1):.1f}%)")
    print(f"  NOT_GOOD weather  : {not_good_count}  ({100*not_good_count/max(frame_count,1):.1f}%)")
    print(f"  Branch B flags    : {b_flag_count} detections across all frames")
    print(f"  JSONL             : {jsonl_path}")
    print(f"  Run config        : {config_path}")
    if args.save_video:
        print(f"  Annotated video   : {video_path}")
    print("=" * 65)
    print("Note: OUTSIDE_ODD and NOT_GOOD are monitor outputs, not")
    print("validated SOTIF hazard decisions.")
    print("=" * 65)


if __name__ == "__main__":
    main()
