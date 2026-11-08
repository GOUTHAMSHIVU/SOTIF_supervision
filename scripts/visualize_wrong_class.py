"""Visualize wrong_class monitor failures for analysis.

For each YOLO prediction labelled 'wrong_class' (YOLO said 'person' but GT
says something else), this script produces a side-by-side image showing:
  - LEFT  : full frame with YOLO person box (red) + matched GT box (green)
  - RIGHT : the person crop that was passed through ResNet / Mahalanobis

Annotations on the image:
  - YOLO: person  conf=X.XX
  - GT:   <class_name>  IoU=X.XX
  - Mahalanobis: XX.X   Flagged: yes/no

Output
------
  <output_dir>/wrong_class_viz/   — one PNG per failure case
  <output_dir>/wrong_class_summary.xlsx  — Excel with image paths + all scores

Usage
-----
    python scripts/visualize_wrong_class.py
    python scripts/visualize_wrong_class.py --max 50 --records path/to/records.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf
from src.bdd100k.dataset import _parse_label_file

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# BDD100K 9-class YOLO label ordering (confirmed by visual inspection)
# 0=car  1=truck  2=bus  3=person  4=rider
# 5=motorcycle  6=bicycle  7=traffic_light  8=traffic_sign
BDD_CLASSES = [
    "car", "truck", "bus", "person", "rider",
    "motorcycle", "bicycle", "traffic_light", "traffic_sign",
]


def iou(b1x1, b1y1, b1x2, b1y2, b2x1, b2y1, b2x2, b2y2) -> float:
    ix1 = max(b1x1, b2x1)
    iy1 = max(b1y1, b2y1)
    ix2 = min(b1x2, b2x2)
    iy2 = min(b1y2, b2y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a1 = (b1x2 - b1x1) * (b1y2 - b1y1)
    a2 = (b2x2 - b2x1) * (b2y2 - b2y1)
    return inter / (a1 + a2 - inter + 1e-6)


def draw_text_with_bg(img, text, pos, font_scale=0.55, thickness=1,
                      fg=(255, 255, 255), bg=(0, 0, 0)):
    """Draw text with a filled background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x, y - th - baseline - 2), (x + tw + 4, y + baseline), bg, -1)
    cv2.putText(img, text, (x + 2, y), font, font_scale, fg, thickness, cv2.LINE_AA)


def make_visualization(frame_bgr, record, gt_boxes, crop_size=224) -> np.ndarray:
    """Build a side-by-side visualization panel for one wrong_class case."""
    H, W = frame_bgr.shape[:2]

    # YOLO box (from records CSV, pixel coords)
    yx1, yy1, yx2, yy2 = int(record.x1), int(record.y1), int(record.x2), int(record.y2)

    # Find the best-matching GT box (highest IoU with YOLO box)
    best_gt = None
    best_iou = 0.0
    for gt in gt_boxes:
        v = iou(yx1, yy1, yx2, yy2, int(gt.x1), int(gt.y1), int(gt.x2), int(gt.y2))
        if v > best_iou:
            best_iou = v
            best_gt = gt

    gt_class_name = "unknown"
    if best_gt is not None and best_gt.class_id < len(BDD_CLASSES):
        gt_class_name = BDD_CLASSES[best_gt.class_id]

    # ------------------------------------------------------------------
    # LEFT panel: full frame with boxes
    panel_h = 360
    scale = panel_h / H
    panel_w = int(W * scale)
    left = cv2.resize(frame_bgr, (panel_w, panel_h))

    # YOLO box — red
    lx1, ly1 = int(yx1 * scale), int(yy1 * scale)
    lx2, ly2 = int(yx2 * scale), int(yy2 * scale)
    cv2.rectangle(left, (lx1, ly1), (lx2, ly2), (0, 0, 220), 2)

    # GT box — green (if found)
    if best_gt is not None:
        gx1, gy1 = int(best_gt.x1 * scale), int(best_gt.y1 * scale)
        gx2, gy2 = int(best_gt.x2 * scale), int(best_gt.y2 * scale)
        cv2.rectangle(left, (gx1, gy1), (gx2, gy2), (0, 200, 0), 2)

    # Annotation text on the frame
    flagged_str = "YES" if record.flagged else "no"
    draw_text_with_bg(left, f"YOLO: person  conf={record.yolo_conf:.2f}",
                      (lx1, max(ly1 - 6, 12)), bg=(0, 0, 180))
    if best_gt is not None:
        draw_text_with_bg(left, f"GT: {gt_class_name}  IoU={best_iou:.2f}",
                          (lx1, max(ly1 - 22, 28)), bg=(0, 140, 0))

    draw_text_with_bg(left,
                      f"Mahal={record.mahalanobis:.1f}  flagged={flagged_str}",
                      (4, panel_h - 8), bg=(60, 60, 60))

    # ------------------------------------------------------------------
    # RIGHT panel: crop
    pad = 4
    cx1 = max(0, yx1 - pad)
    cy1 = max(0, yy1 - pad)
    cx2 = min(W - 1, yx2 + pad)
    cy2 = min(H - 1, yy2 + pad)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    crop_resized = cv2.resize(crop, (crop_size, crop_size))

    # Add text on crop
    draw_text_with_bg(crop_resized, "YOLO crop", (4, 16), bg=(50, 50, 50))
    draw_text_with_bg(crop_resized, f"GT: {gt_class_name}", (4, 36), bg=(0, 140, 0))
    draw_text_with_bg(crop_resized, f"M={record.mahalanobis:.1f}", (4, crop_size - 8),
                      bg=(60, 60, 60))

    # Resize crop panel to match left panel height
    crop_panel = cv2.resize(crop_resized, (int(crop_size * panel_h / crop_size), panel_h))

    # Divider
    divider = np.full((panel_h, 4, 3), 80, dtype=np.uint8)
    panel = np.hstack([left, divider, crop_panel])
    return panel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",   default="configs/bdd100k_monitor.yaml")
    p.add_argument("--records",  default="",
                   help="Path to val_percentile_records.csv (auto-resolved if empty)")
    p.add_argument("--max",      type=int, default=0,
                   help="Max cases to visualize (0 = all wrong_class)")
    p.add_argument("--sort",     default="mahalanobis",
                   choices=["mahalanobis", "yolo_conf", "iou"],
                   help="Sort cases by this column (ascending = monitor most confused first)")
    return p.parse_args()


def main():
    args = parse_args()

    cfg_path = PROJECT_ROOT / args.config
    cfg = OmegaConf.load(str(cfg_path))
    OmegaConf.resolve(cfg)

    # Resolve records path
    if args.records:
        records_csv = Path(args.records)
    else:
        records_csv = Path(cfg.outputs.evaluation_dir) / "val_percentile_records.csv"

    if not records_csv.exists():
        raise FileNotFoundError(f"Records CSV not found: {records_csv}\nRun Stage 13 first.")

    images_val = Path(cfg.data.images_val)
    labels_val = Path(cfg.data.labels_val)
    out_dir    = Path(cfg.outputs.evaluation_dir) / "wrong_class_viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("WRONG CLASS FAILURE VISUALIZATION")
    print("=" * 70)
    print(f"  Records  : {records_csv}")
    print(f"  Images   : {images_val}")
    print(f"  Output   : {out_dir}")

    # Load records and filter to wrong_class
    df = pd.read_csv(records_csv)
    wc = df[df["match_label"] == "wrong_class"].copy()
    print(f"\n  Total records      : {len(df)}")
    print(f"  Wrong-class cases  : {len(wc)}")

    # Sort — ascending mahalanobis = cases where monitor is MOST WRONG (low score = not flagged)
    wc = wc.sort_values(args.sort, ascending=True).reset_index(drop=True)

    if args.max and len(wc) > args.max:
        wc = wc.head(args.max)
        print(f"  Limiting to        : {args.max} cases (sorted by {args.sort} asc)")

    print(f"\nGenerating {len(wc)} visualization images ...")

    saved_paths = []
    for idx, row in wc.iterrows():
        img_name = row["image"]
        img_path = images_val / img_name
        if not img_path.exists():
            logger.warning("Image not found: %s", img_path)
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        H, W = frame.shape[:2]

        # Load GT boxes for this image
        stem = Path(img_name).stem
        label_path = labels_val / f"{stem}.txt"
        gt_boxes = _parse_label_file(label_path, W, H)

        panel = make_visualization(frame, row, gt_boxes)

        # Filename encodes rank + confidence + mahalanobis for easy sorting in Explorer
        out_fname = (f"{idx:04d}_conf{row.yolo_conf:.2f}"
                     f"_maha{row.mahalanobis:.0f}"
                     f"_{stem}.jpg")
        out_path = out_dir / out_fname
        cv2.imwrite(str(out_path), panel, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved_paths.append(str(out_path))

        if (len(saved_paths)) % 25 == 0:
            logger.info("  Saved %d / %d ...", len(saved_paths), len(wc))

    print(f"\n  Saved {len(saved_paths)} images to: {out_dir}")

    # ------------------------------------------------------------------
    # Excel summary — clickable file paths
    wc_out = wc.copy()
    wc_out.insert(0, "viz_path", saved_paths[:len(wc_out)])
    wc_out.insert(0, "rank", range(1, len(wc_out) + 1))

    excel_path = Path(cfg.outputs.evaluation_dir) / "wrong_class_summary.xlsx"
    with pd.ExcelWriter(str(excel_path), engine="openpyxl") as writer:
        wc_out.to_excel(writer, sheet_name="wrong_class", index=False)

        # Also add a summary stats sheet
        stats = pd.DataFrame({
            "metric": ["count", "mean_conf", "mean_mahal", "flagged_count", "flagged_pct"],
            "value": [
                len(wc),
                round(wc["yolo_conf"].mean(), 4),
                round(wc["mahalanobis"].mean(), 2),
                int(wc["flagged"].sum()),
                round(100 * wc["flagged"].mean(), 1),
            ]
        })
        stats.to_excel(writer, sheet_name="summary_stats", index=False)

    print(f"  Excel summary      : {excel_path}")
    print()
    print("HOW TO READ THE IMAGES")
    print("  Red box  = YOLO person prediction")
    print("  Green box = GT ground-truth label at that location")
    print("  Sorted by Mahalanobis ascending = lowest-scoring wrong_class first")
    print("  (these are the cases the monitor is MOST WRONG about — low Mahal,")
    print("   low conf, still not flagged)")
    print()

    # Print a quick stats summary to console
    print("WRONG CLASS STATS:")
    print(f"  Mean YOLO confidence  : {wc['yolo_conf'].mean():.3f}")
    print(f"  Mean Mahalanobis      : {wc['mahalanobis'].mean():.2f}")
    print(f"  Flagged by monitor    : {int(wc['flagged'].sum())} / {len(wc)}"
          f"  ({100*wc['flagged'].mean():.1f}%)")
    print(f"  Mahal < 70 (in-dist)  : {int((wc['mahalanobis'] < 70).sum())}"
          f"  — these look like genuine persons to the monitor")
    print(f"  Mahal > 90            : {int((wc['mahalanobis'] > 90).sum())}"
          f"  — these the monitor could potentially flag")


if __name__ == "__main__":
    main()
