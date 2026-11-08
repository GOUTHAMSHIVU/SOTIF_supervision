"""Diagnostic: visualize GT labels vs YOLO detections side by side for one image.

Shows exactly what class_id and class_name each system assigns to each box.
Use this to verify the BDD100K label class mapping before running the pipeline.

Usage
-----
    python scripts/visualize_gt_vs_yolo.py --image path/to/image.jpg
    python scripts/visualize_gt_vs_yolo.py --image path/to/image.jpg --label path/to/label.txt
    python scripts/visualize_gt_vs_yolo.py --image path/to/image.jpg --conf 0.25

If --label is not given, the script looks for a .txt file next to the image
in the BDD100K labels/val directory from the config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf

# -----------------------------------------------------------------------
# BDD100K 9-class label ordering  (VERIFIED from label file inspection)
# -----------------------------------------------------------------------
BDD_CLASSES = [
    "truck",        # 0
    "rider",        # 1
    "car",          # 2
    "pedestrian",   # 3
    "bus",          # 4
    "motorcycle",   # 5
    "bicycle",      # 6
    "traffic_light",# 7
    "traffic_sign", # 8
]

# COCO class names (YOLO11n / YOLOv8 trained on COCO-80)
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]

# Colour palette — one colour per class for GT boxes
GT_COLORS = [
    (0,   200,   0),   # 0 pedestrian  — green
    (0,   180, 180),   # 1 rider       — cyan
    (200, 200,   0),   # 2 car         — yellow
    (200, 100,   0),   # 3 truck       — orange
    (180,   0, 180),   # 4 bus         — magenta
    (100, 100, 200),   # 5 motorcycle  — blue-ish
    (0,   100, 200),   # 6 bicycle     — blue
    (200,  50,  50),   # 7 traffic_light — red-ish
    (150, 150, 150),   # 8 traffic_sign  — grey
]

YOLO_COLOR  = (0, 0, 220)     # red  — all YOLO boxes
FONT        = cv2.FONT_HERSHEY_SIMPLEX


def draw_box(img, x1, y1, x2, y2, label, color, font_scale=0.45, thickness=2):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    (tw, th), baseline = cv2.getTextSize(label, FONT, font_scale, 1)
    # Background for text
    by = max(y1 - 2, th + 4)
    cv2.rectangle(img, (x1, by - th - baseline - 2), (x1 + tw + 4, by + baseline), color, -1)
    cv2.putText(img, label, (x1 + 2, by), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def load_gt_boxes(label_path: Path, img_w: int, img_h: int):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = int((cx - bw / 2) * img_w)
        y1 = int((cy - bh / 2) * img_h)
        x2 = int((cx + bw / 2) * img_w)
        y2 = int((cy + bh / 2) * img_h)
        boxes.append((cid, x1, y1, x2, y2))
    return boxes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image",  required=True, help="Path to image file")
    p.add_argument("--label",  default="",    help="Path to GT .txt label (auto-resolved if empty)")
    p.add_argument("--config", default="configs/bdd100k_monitor.yaml")
    p.add_argument("--conf",   type=float, default=0.25, help="YOLO confidence threshold")
    p.add_argument("--output", default="",   help="Save output image to this path (default: show window)")
    p.add_argument("--gt-only",  action="store_true", help="Only draw GT, skip YOLO inference")
    p.add_argument("--yolo-only", action="store_true", help="Only draw YOLO, skip GT")
    return p.parse_args()


def main():
    args = parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"[ERROR] Image not found: {img_path}")
        sys.exit(1)

    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"[ERROR] Could not read image: {img_path}")
        sys.exit(1)

    H, W = frame.shape[:2]
    print(f"Image: {img_path.name}  ({W}×{H})")

    # Load config to find labels_val directory
    cfg_path = PROJECT_ROOT / args.config
    cfg = OmegaConf.load(str(cfg_path))
    OmegaConf.resolve(cfg)

    # Resolve label path
    if args.label:
        label_path = Path(args.label)
    else:
        label_path = Path(cfg.data.labels_val) / f"{img_path.stem}.txt"
        if not label_path.exists():
            # Try train labels
            label_path = Path(cfg.data.labels_train) / f"{img_path.stem}.txt"

    # -----------------------------------------------------------------------
    # Panel 1 — GT labels
    # -----------------------------------------------------------------------
    gt_panel = frame.copy()

    if not args.yolo_only:
        gt_boxes = load_gt_boxes(label_path, W, H)
        print(f"\nGT label file: {label_path}")
        print(f"GT boxes      : {len(gt_boxes)}")

        class_counts = {}
        for cid, x1, y1, x2, y2 in gt_boxes:
            cname = BDD_CLASSES[cid] if cid < len(BDD_CLASSES) else f"cls{cid}"
            class_counts[cname] = class_counts.get(cname, 0) + 1
            color = GT_COLORS[cid] if cid < len(GT_COLORS) else (200, 200, 200)
            label = f"[{cid}]{cname}"
            draw_box(gt_panel, x1, y1, x2, y2, label, color)

        print("GT class breakdown:")
        for cname, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"  {cname:<15}: {cnt}")

        # Legend bottom-left
        for i, (cid, cnt) in enumerate(
            sorted(class_counts.items(), key=lambda x: -x[1])
        ):
            # find cid from name
            pass
        cv2.putText(gt_panel, "GT LABELS (BDD100K)", (6, 22),
                    FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(gt_panel, "GT LABELS (BDD100K)", (6, 22),
                    FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(gt_panel, "GT LABELS (skipped)", (6, 22),
                    FONT, 0.6, (150, 150, 150), 1, cv2.LINE_AA)

    # -----------------------------------------------------------------------
    # Panel 2 — YOLO detections
    # -----------------------------------------------------------------------
    yolo_panel = frame.copy()

    if not args.gt_only:
        import torch
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.models.perception_yolo import YOLOPerception

        yolo_device = "0" if torch.cuda.is_available() else "cpu"
        yolo = YOLOPerception(
            weights=cfg.yolo.weights,
            conf_threshold=args.conf,
            iou_threshold=cfg.yolo.iou_threshold,
            imgsz=cfg.yolo.imgsz,
            device=yolo_device,
        )

        detections = yolo.predict(frame)
        print(f"\nYOLO detections: {len(detections)}  (conf≥{args.conf})")

        yolo_counts = {}
        for det in detections:
            cid   = det.class_id
            cname = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"cls{cid}"
            yolo_counts[cname] = yolo_counts.get(cname, 0) + 1
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            # Highlight person detections (COCO id=0) in red, others in grey
            color = YOLO_COLOR if cid == 0 else (160, 160, 160)
            label = f"[{cid}]{cname} {det.confidence:.2f}"
            draw_box(yolo_panel, x1, y1, x2, y2, label, color)

        print("YOLO class breakdown:")
        for cname, cnt in sorted(yolo_counts.items(), key=lambda x: -x[1]):
            print(f"  {cname:<15}: {cnt}")

        cv2.putText(yolo_panel, "YOLO DETECTIONS (COCO)", (6, 22),
                    FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(yolo_panel, "YOLO DETECTIONS (COCO)", (6, 22),
                    FONT, 0.6, (0, 0, 220), 1, cv2.LINE_AA)
    else:
        cv2.putText(yolo_panel, "YOLO (skipped)", (6, 22),
                    FONT, 0.6, (150, 150, 150), 1, cv2.LINE_AA)

    # -----------------------------------------------------------------------
    # Combine side by side
    # -----------------------------------------------------------------------
    divider = np.full((H, 6, 3), 60, dtype=np.uint8)
    combined = np.hstack([gt_panel, divider, yolo_panel])

    # Header bar
    header = np.zeros((38, combined.shape[1], 3), dtype=np.uint8)
    left_txt  = f"LEFT: GT labels  ({label_path.name})"
    right_txt = f"RIGHT: YOLO detections  (conf≥{args.conf})"
    cv2.putText(header, left_txt,  (8,  26), FONT, 0.55, (0, 220, 0),  1, cv2.LINE_AA)
    cv2.putText(header, right_txt, (W + 12, 26), FONT, 0.55, (0, 0, 220), 1, cv2.LINE_AA)
    combined = np.vstack([header, combined])

    # -----------------------------------------------------------------------
    # Save or show
    # -----------------------------------------------------------------------
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(cfg.outputs.evaluation_dir) / f"gt_vs_yolo_{img_path.stem}.jpg"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nSaved: {out_path}")

    # Also try to show in window (works if display available)
    try:
        cv2.imshow("GT (left) vs YOLO (right) — press any key to close", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        pass


if __name__ == "__main__":
    main()
