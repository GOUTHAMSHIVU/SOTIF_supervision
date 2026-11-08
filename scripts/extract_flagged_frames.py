"""Extract and save specific flagged frames from a video or image-dir source.

Reads the detections CSV produced by Stage 14 and saves each flagged frame
as a JPEG with the bounding box and monitor score drawn on it.

Usage
-----
    python scripts\extract_flagged_frames.py ^
        --source  D:\...\20180925_101535\camera\cam_front_center ^
        --csv     D:\...\a2d2_monitor\video_runs\cam_front_center_detections.csv ^
        --out-dir D:\...\a2d2_monitor\video_runs\flagged_frames
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source",  required=True,
                   help="Same source used in Stage 14 (image dir or video file)")
    p.add_argument("--csv",     required=True,
                   help="Path to *_detections.csv produced by Stage 14")
    p.add_argument("--out-dir", default="",
                   help="Output directory (default: flagged_frames/ next to CSV)")
    p.add_argument("--only-flagged", action="store_true", default=True,
                   help="Save only rows where flagged=True (default: True)")
    return p.parse_args()


def load_flagged(csv_path: Path, only_flagged: bool):
    """Return list of dicts for rows to save."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            flagged = str(row.get("flagged", "")).strip().upper() in ("TRUE", "1", "YES")
            if only_flagged and not flagged:
                continue
            rows.append({
                "frame_idx":   int(float(row["frame_idx"])),
                "x1": int(float(row["x1"])),
                "y1": int(float(row["y1"])),
                "x2": int(float(row["x2"])),
                "y2": int(float(row["y2"])),
                "yolo_conf":   float(row["yolo_conf"]),
                "mahalanobis": float(row["mahalanobis"]),
                "flagged":     flagged,
            })
    return rows


def draw_box(frame, det: dict, threshold: float = None):
    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
    col = (0, 0, 220) if det["flagged"] else (0, 180, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    cv2.putText(frame, f"Person {det['yolo_conf']:.2f}",
                (x1, max(14, y1 - 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    status = "ALERT" if det["flagged"] else "OK"
    cv2.putText(frame, f"DM={det['mahalanobis']:.2f} | {status}",
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    source  = Path(args.source)
    csv_path = Path(args.csv)

    out_dir = Path(args.out_dir) if args.out_dir else csv_path.parent / "flagged_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_flagged(csv_path, args.only_flagged)
    if not rows:
        print("No flagged rows found in CSV.")
        sys.exit(0)

    # Build frame_idx → list of detections mapping
    frame_map: dict[int, list] = {}
    for r in rows:
        frame_map.setdefault(r["frame_idx"], []).append(r)

    needed_frames = sorted(frame_map.keys())
    print(f"Saving {len(needed_frames)} frames → {out_dir}")

    # ── Image directory source ────────────────────────────────────────────────
    if source.is_dir():
        img_paths = sorted(
            p for p in source.iterdir() if p.suffix.lower() in _IMAGE_EXT
        )
        for frame_idx in needed_frames:
            if frame_idx >= len(img_paths):
                print(f"  [WARN] frame_idx {frame_idx} out of range ({len(img_paths)} images)")
                continue
            frame = cv2.imread(str(img_paths[frame_idx]))
            if frame is None:
                print(f"  [WARN] Could not read {img_paths[frame_idx]}")
                continue
            for det in frame_map[frame_idx]:
                draw_box(frame, det)
            out_name = f"frame_{frame_idx:05d}_DM{frame_map[frame_idx][0]['mahalanobis']:.2f}.jpg"
            cv2.imwrite(str(out_dir / out_name), frame)
            print(f"  Saved frame {frame_idx:5d} → {out_name}")

    # ── Video file source ─────────────────────────────────────────────────────
    elif source.is_file() and source.suffix.lower() in _VIDEO_EXT:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            print(f"Cannot open video: {source}")
            sys.exit(1)
        needed_set = set(needed_frames)
        frame_idx = 0
        saved = 0
        while saved < len(needed_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in needed_set:
                for det in frame_map[frame_idx]:
                    draw_box(frame, det)
                out_name = f"frame_{frame_idx:05d}_DM{frame_map[frame_idx][0]['mahalanobis']:.2f}.jpg"
                cv2.imwrite(str(out_dir / out_name), frame)
                print(f"  Saved frame {frame_idx:5d} → {out_name}")
                saved += 1
            frame_idx += 1
        cap.release()

    else:
        print(f"Unsupported source: {source}")
        sys.exit(1)

    print(f"\nDone. {len(needed_frames)} frames saved to {out_dir}")


if __name__ == "__main__":
    main()
