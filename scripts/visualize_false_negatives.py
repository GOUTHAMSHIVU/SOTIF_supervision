"""Visualize false negative cases — YOLO + monitor output + GT side by side.

For each image that contains at least one false negative (monitor missed a
wrong YOLO person prediction), produces a three-panel image:

  LEFT   : GT ground-truth boxes  (green=person, other colours=other classes)
  MIDDLE : YOLO detections with monitor score overlaid on every person box
             GREEN  box = correct person prediction (y_true=0, TP or TN)
             RED    box = incorrect prediction the monitor MISSED (FN)
             ORANGE box = incorrect prediction the monitor CAUGHT  (TP)
             GREY   box = non-person YOLO detections (context only)
  RIGHT  : crop panel — one crop per FN in this image, with score + label

Usage
-----
    python scripts/visualize_false_negatives.py
    python scripts/visualize_false_negatives.py --max-images 50
    python scripts/visualize_false_negatives.py --match-label wrong_class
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

# BDD100K 9-class label mapping (confirmed by visual inspection)
BDD_CLASSES = ["car", "truck", "bus", "person", "rider",
               "motorcycle", "bicycle", "traffic_light", "traffic_sign"]

# COCO class names for YOLO output
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush",
]

FONT  = cv2.FONT_HERSHEY_SIMPLEX
GREEN  = (30,  180,  30)   # correct person
RED    = (0,    0,  210)   # FN — missed error
ORANGE = (0,  140,  255)   # TP — caught error
GREY   = (160, 160, 160)   # non-person YOLO
GT_PERSON_COLOR = (0, 200, 0)
GT_OTHER_COLOR  = (120, 120, 120)


def _text_box(img, text, x, y, color, font_scale=0.42, thickness=1):
    (tw, th), bl = cv2.getTextSize(text, FONT, font_scale, thickness)
    cv2.rectangle(img, (x, y - th - bl - 1), (x + tw + 3, y + bl), color, -1)
    cv2.putText(img, text, (x + 1, y), FONT, font_scale, (255,255,255), thickness, cv2.LINE_AA)


def draw_gt_panel(frame, label_path, H, W, panel_h):
    scale  = panel_h / H
    panel  = cv2.resize(frame, (int(W * scale), panel_h))
    ph, pw = panel.shape[:2]

    gt_boxes = _parse_label_file(label_path, W, H)
    person_class_id = 3  # BDD100K person = class 3

    for box in gt_boxes:
        x1 = int(box.x1 * scale); y1 = int(box.y1 * scale)
        x2 = int(box.x2 * scale); y2 = int(box.y2 * scale)
        cname = BDD_CLASSES[box.class_id] if box.class_id < len(BDD_CLASSES) else f"cls{box.class_id}"
        color = GT_PERSON_COLOR if box.class_id == person_class_id else GT_OTHER_COLOR
        lw = 2 if box.class_id == person_class_id else 1
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, lw)
        _text_box(panel, f"[{box.class_id}]{cname}", x1, max(y1 - 2, 12), color)

    n_person = sum(1 for b in gt_boxes if b.class_id == person_class_id)
    cv2.putText(panel, f"GT  ({n_person} persons)", (5, 20),
                FONT, 0.55, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"GT  ({n_person} persons)", (5, 20),
                FONT, 0.55, GT_PERSON_COLOR, 1, cv2.LINE_AA)
    return panel


def draw_monitor_panel(frame, image_records, H, W, panel_h, threshold):
    """Draw YOLO person predictions with monitor scores overlaid."""
    scale  = panel_h / H
    panel  = cv2.resize(frame, (int(W * scale), panel_h))

    fn_count = 0
    tp_count = 0

    for _, rec in image_records.iterrows():
        x1 = int(rec["x1"] * scale); y1 = int(rec["y1"] * scale)
        x2 = int(rec["x2"] * scale); y2 = int(rec["y2"] * scale)
        maha   = rec["mahalanobis"]
        conf   = rec["yolo_conf"]
        y_true = int(rec["y_true"])
        flagged= bool(rec["flagged"])
        mlabel = rec["match_label"]

        if y_true == 0:
            # Correct person prediction
            color = GREEN
            tag   = f"OK conf={conf:.2f} M={maha:.0f}"
            lw    = 2
        elif y_true == 1 and not flagged:
            # FALSE NEGATIVE — missed by monitor
            color = RED
            tag   = f"MISSED! {mlabel} conf={conf:.2f} M={maha:.0f}"
            lw    = 3
            fn_count += 1
        else:
            # TRUE POSITIVE — monitor caught it
            color = ORANGE
            tag   = f"CAUGHT {mlabel} conf={conf:.2f} M={maha:.0f}"
            lw    = 2
            tp_count += 1

        cv2.rectangle(panel, (x1, y1), (x2, y2), color, lw)
        _text_box(panel, tag, x1, max(y1 - 2, 12), color)

        # Mahalanobis bar (visual indicator — longer = higher score)
        bar_max = 120.0
        bar_w   = int(min(maha / bar_max, 1.0) * (x2 - x1))
        bar_col = RED if maha > threshold else GREEN
        cv2.rectangle(panel, (x1, y2 + 1), (x1 + bar_w, y2 + 5), bar_col, -1)

    # Legend
    legend_y = panel_h - 70
    for (label, color) in [
        ("GREEN = correct person", GREEN),
        ("RED   = MISSED (FN)", RED),
        ("ORANGE= CAUGHT (TP)", ORANGE),
    ]:
        cv2.putText(panel, label, (5, legend_y), FONT, 0.38,
                    (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(panel, label, (5, legend_y), FONT, 0.38,
                    color, 1, cv2.LINE_AA)
        legend_y += 16

    cv2.putText(panel, f"Monitor panel  FN={fn_count} TP={tp_count}"
                       f"  thresh={threshold:.0f}", (5, 20),
                FONT, 0.50, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Monitor panel  FN={fn_count} TP={tp_count}"
                       f"  thresh={threshold:.0f}", (5, 20),
                FONT, 0.50, RED, 1, cv2.LINE_AA)
    return panel


def draw_crop_panel(frame, fn_records, H, W, panel_h, threshold, crop_size=96):
    """Stack FN crops vertically with score annotations."""
    crops = []
    for _, rec in fn_records.iterrows():
        x1 = max(0, int(rec["x1"]) - 4)
        y1 = max(0, int(rec["y1"]) - 4)
        x2 = min(W - 1, int(rec["x2"]) + 4)
        y2 = min(H - 1, int(rec["y2"]) + 4)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        crop = cv2.resize(crop, (crop_size, crop_size))

        maha  = rec["mahalanobis"]
        conf  = rec["yolo_conf"]
        label = rec["match_label"]

        # border colour = how far below threshold
        gap   = threshold - maha   # positive = below threshold
        if gap > 20:
            border_col = (0, 0, 180)    # dark red = very far below — hardest miss
        elif gap > 0:
            border_col = (0, 100, 255)  # orange-red = just below threshold
        else:
            border_col = (0, 200, 255)  # yellow = actually above, shouldn't be FN (rounding)

        cv2.rectangle(crop, (0, 0), (crop_size-1, crop_size-1), border_col, 3)
        _text_box(crop, label[:4], 2, 14, (0, 0, 150), font_scale=0.35)
        _text_box(crop, f"M={maha:.0f}", 2, 30, border_col, font_scale=0.35)
        _text_box(crop, f"c={conf:.2f}", 2, 46, (60, 60, 60), font_scale=0.35)
        crops.append(crop)

    if not crops:
        return np.zeros((panel_h, crop_size, 3), dtype=np.uint8)

    # Stack vertically, clamp to panel_h
    max_crops = panel_h // (crop_size + 4)
    crops = crops[:max_crops]
    spacer = np.full((4, crop_size, 3), 40, dtype=np.uint8)
    stacked = np.vstack([c for pair in zip(crops, [spacer]*len(crops)) for c in pair][:-1])

    # Pad to panel_h
    if stacked.shape[0] < panel_h:
        pad = np.zeros((panel_h - stacked.shape[0], crop_size, 3), dtype=np.uint8)
        stacked = np.vstack([stacked, pad])
    else:
        stacked = stacked[:panel_h]

    return stacked


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",       default="configs/bdd100k_monitor.yaml")
    p.add_argument("--records",      default="",
                   help="Path to val_percentile_records.csv")
    p.add_argument("--max-images",   type=int, default=0,
                   help="Max images to visualize (0=all)")
    p.add_argument("--match-label",  default="",
                   choices=["", "wrong_class", "false_positive"],
                   help="Filter FN to specific match_label (default: both)")
    p.add_argument("--sort",         default="fn_count",
                   choices=["fn_count", "wrong_class_count"],
                   help="Sort images by this (wrong_class_count = SOTIF-critical first)")
    return p.parse_args()


def main():
    args = parse_args()

    cfg = OmegaConf.load(str(PROJECT_ROOT / args.config))
    OmegaConf.resolve(cfg)

    records_csv = Path(args.records) if args.records else \
        Path(cfg.outputs.evaluation_dir) / "val_percentile_records.csv"
    if not records_csv.exists():
        raise FileNotFoundError(f"Records not found: {records_csv}. Run Stage 13 first.")

    images_val = Path(cfg.data.images_val)
    labels_val = Path(cfg.data.labels_val)
    out_dir    = Path(cfg.outputs.evaluation_dir) / "false_negative_viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(records_csv)
    df["flagged"] = df["flagged"].astype(float).fillna(0).astype(bool)

    # Threshold from p95 of correct scores
    threshold = df.loc[df["y_true"] == 0, "mahalanobis"].quantile(0.95)

    # Get false negatives
    fn_mask = (df["y_true"] == 1) & (~df["flagged"])
    if args.match_label:
        fn_mask = fn_mask & (df["match_label"] == args.match_label)

    fn_df   = df[fn_mask]
    all_df  = df  # keep all records per image (to show correct detections too)

    print("=" * 70)
    print("FALSE NEGATIVE VISUALIZATION")
    print("=" * 70)
    print(f"  Total FN               : {len(fn_df)}")
    print(f"  FN wrong_class         : {int((fn_df['match_label']=='wrong_class').sum())}")
    print(f"  FN false_positive      : {int((fn_df['match_label']=='false_positive').sum())}")
    print(f"  Unique images with FN  : {fn_df['image'].nunique()}")
    print(f"  Threshold              : {threshold:.2f}")
    print(f"  Output dir             : {out_dir}")

    # Group by image, sort by worst first
    fn_by_image = (fn_df.groupby("image")
                   .agg(fn_count=("y_true", "count"),
                        wrong_class_count=("match_label",
                            lambda x: (x=="wrong_class").sum()))
                   .sort_values(args.sort, ascending=False)
                   .reset_index())

    images_to_viz = fn_by_image["image"].tolist()
    if args.max_images:
        images_to_viz = images_to_viz[:args.max_images]

    print(f"\nGenerating {len(images_to_viz)} images "
          f"(sorted by {args.sort} desc — worst first) ...")

    saved = []
    for idx, img_name in enumerate(images_to_viz):
        img_path = images_val / img_name
        if not img_path.exists():
            logger.warning("Not found: %s", img_path)
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        H, W = frame.shape[:2]

        label_path = labels_val / f"{Path(img_name).stem}.txt"

        # Records for this image — ALL predictions (to show context)
        img_records    = all_df[all_df["image"] == img_name]
        img_fn_records = fn_df[fn_df["image"] == img_name]

        fn_count = len(img_fn_records)
        wc_count = int((img_fn_records["match_label"] == "wrong_class").sum())

        panel_h = 400

        left   = draw_gt_panel(frame, label_path, H, W, panel_h)
        middle = draw_monitor_panel(frame, img_records, H, W, panel_h, threshold)
        right  = draw_crop_panel(frame, img_fn_records, H, W, panel_h, threshold)

        div = np.full((panel_h, 5, 3), 50, dtype=np.uint8)
        combined = np.hstack([left, div, middle, div, right])

        # Header bar
        header = np.zeros((36, combined.shape[1], 3), dtype=np.uint8)
        rank_info = fn_by_image.loc[fn_by_image["image"]==img_name].iloc[0]
        hdr_text  = (f"Rank {idx+1}  |  {img_name}  |  "
                     f"FN={fn_count}  wrong_class={wc_count}  "
                     f"(RED=missed  ORANGE=caught  GREEN=correct)")
        cv2.putText(header, hdr_text, (6, 24), FONT, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
        combined = np.vstack([header, combined])

        fname = (f"{idx+1:04d}_fn{fn_count}_wc{wc_count}"
                 f"_{Path(img_name).stem}.jpg")
        out_path = out_dir / fname
        cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(str(out_path))

        if len(saved) % 20 == 0:
            logger.info("  Saved %d / %d ...", len(saved), len(images_to_viz))

    print(f"\nSaved {len(saved)} images → {out_dir}")
    print("\nFile naming: rank_fn<count>_wc<wrong_class_count>_<imagename>.jpg")
    print("  wc = wrong_class FN count — files with wc>0 are SOTIF-critical")
    print("\nColour guide in monitor panel (middle):")
    print("  GREEN  = correct person detection  — monitor correctly ignored")
    print("  RED    = YOLO error the monitor MISSED  ← false negative")
    print("  ORANGE = YOLO error the monitor CAUGHT  ← true positive")
    print("  Score bar below each box = Mahalanobis (longer = higher = more anomalous)")
    print("\nCrop panel (right) shows only the FN crops:")
    print("  Dark red border  = M very far below threshold (monitor most wrong)")
    print("  Orange border    = M just below threshold (near-miss)")


if __name__ == "__main__":
    main()
