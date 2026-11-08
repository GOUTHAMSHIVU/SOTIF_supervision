"""Evaluation pipeline for the person SOTIF monitor.

Given a dataset split (images + labels), a YOLO model, a trained
PersonDistribution, and a calibration threshold, this module:

  1. Runs YOLO on each image.
  2. Keeps person-predicted boxes.
  3. Matches each predicted box to GT boxes using IoU.
  4. Extracts crops and computes Mahalanobis scores.
  5. Assembles (y_true, scores) arrays.
  6. Computes and returns the full metric suite.

All heavy dependencies (YOLO, ResNet-50, torch) are injected — the
evaluator itself holds no model state.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.bdd100k.dataset import filter_by_class
from src.bdd100k.crop_extractor import build_transform, extract_crops, batch_to_tensor
from src.monitor.distribution import PersonDistribution
from src.monitor.iou_matcher import MatchLabel, match_predictions
from src.monitor.metrics import compute_metrics

logger = logging.getLogger(__name__)


def evaluate_split(
    *,
    images_dir: str | Path,
    labels_dir: Optional[str | Path],
    distribution: PersonDistribution,
    backbone,               # ResNet50FeatureExtractor (torch.nn.Module, frozen)
    yolo,                   # YOLOPerception instance
    person_class_id: int = 3,       # GT label ID for person (BDD100K=3, A2D2=2)
    yolo_person_class_id: int = 0,  # YOLO/COCO class ID for person (COCO: 0=person)
    iou_threshold: float = 0.50,
    threshold: Optional[float] = None,
    crop_size: int = 224,
    min_crop_px: int = 16,
    batch_size: int = 64,
    device: torch.device | None = None,
    max_images: int = 0,    # 0 = all
    dataset_format: str = "bdd100k",   # "bdd100k" or "a2d2"
    split_file: Optional[str | Path] = None,  # A2D2 only: path to split .txt file
) -> Tuple[dict, List[dict]]:
    """Run evaluation on one split.

    Returns
    -------
    metrics : dict of all computed metrics
    records : list of per-prediction dicts for detailed analysis / CSV export
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = build_transform(
        crop_size=crop_size,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )

    fmt = dataset_format.lower().strip()
    if fmt == "a2d2":
        from src.a2d2.dataset import A2D2Split
        # images_dir / labels_dir are treated as ROOT dirs for A2D2;
        # split_file restricts to specific sequences (pass val.txt for stages 12/13).
        split = A2D2Split(
            images_root=images_dir,
            labels_root=labels_dir,
            split_file=split_file if split_file else None,
        )
    else:  # bdd100k (default)
        from src.bdd100k.dataset import BDD100KSplit
        split = BDD100KSplit(images_dir, labels_dir)
    logger.info("Evaluating %d images from %s  [format=%s]",
                len(split), images_dir, fmt)

    all_scores: List[float] = []
    all_labels: List[int] = []
    records: List[dict] = []

    total = 0
    for img_record in split:
        if max_images and total >= max_images:
            break

        frame_bgr = cv2.imread(str(img_record.image_path))
        if frame_bgr is None:
            logger.warning("Could not read %s, skipping.", img_record.image_path)
            continue
        total += 1

        # Run YOLO and keep person predictions only.
        # IMPORTANT: yolo_person_class_id uses YOLO/COCO class space (person=0),
        # which is different from person_class_id used for GT BDD100K labels (person=3).
        detections = yolo.predict(frame_bgr)
        person_preds = [d for d in detections if d.class_id == yolo_person_class_id]

        if not person_preds:
            continue

        # GT boxes for this image (all classes, for matching)
        gt_boxes = img_record.boxes  # may be empty if no labels_dir

        # Match predictions → GT
        matches = match_predictions(
            pred_boxes=person_preds,
            gt_boxes=gt_boxes,
            person_class_id=person_class_id,
            iou_threshold=iou_threshold,
        )

        # Extract crops for matched predictions
        crops = extract_crops(
            image_bgr=frame_bgr,
            boxes=person_preds,
            transform=transform,
            min_crop_px=min_crop_px,
            source_path=img_record.image_path,
        )

        if not crops:
            continue

        # Feature extraction in batches
        features = _extract_features_batched(crops, backbone, device, batch_size)

        # Score each crop
        scores = distribution.score(features)

        # match_by_pred_idx: look up the MatchResult for a given pred_idx
        match_by_pred_idx = {m.pred_idx: m for m in matches}

        for crop, score in zip(crops, scores):
            match = match_by_pred_idx.get(crop.source_idx)
            if match is None:
                continue  # crop's source box had no match record (shouldn't happen)
            y = 1 if match.label != MatchLabel.CORRECT_PERSON else 0
            all_scores.append(float(score))
            all_labels.append(y)
            records.append({
                "image": str(img_record.image_path.name),
                "x1": crop.x1, "y1": crop.y1, "x2": crop.x2, "y2": crop.y2,
                "yolo_conf": float(person_preds[match.pred_idx].confidence),
                "match_label": match.label.value,
                "iou": match.iou,
                "mahalanobis": float(score),
                "y_true": y,
                "flagged": int(float(score) > threshold) if threshold is not None else None,
            })

    y_true  = np.array(all_labels,  dtype=np.int32)
    scores_ = np.array(all_scores,  dtype=np.float64)

    metrics = compute_metrics(y_true, scores_, threshold=threshold)
    metrics["n_images_processed"] = total

    logger.info(
        "Evaluation complete: %d images, %d person predictions "
        "(correct=%d, incorrect=%d)",
        total, len(all_labels),
        int(np.sum(y_true == 0)), int(np.sum(y_true == 1)),
    )

    return metrics, records


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _extract_features_batched(
    crops, backbone, device: torch.device, batch_size: int
) -> np.ndarray:
    """Extract ResNet-50 features for a list of Crop objects in mini-batches."""
    all_features: List[np.ndarray] = []
    for start in range(0, len(crops), batch_size):
        chunk = crops[start: start + batch_size]
        batch = batch_to_tensor(chunk).to(device)
        if batch.numel() == 0:
            continue
        with torch.inference_mode():
            feats = backbone(batch)         # (B, 2048)
        all_features.append(feats.cpu().numpy())

    return np.vstack(all_features) if all_features else np.empty((0, backbone.feature_dim if hasattr(backbone, "feature_dim") else 2048))


def save_records(records: List[dict], output_dir: str | Path, stem: str = "eval") -> None:
    """Save per-prediction records to CSV and JSONL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pandas as pd
        pd.DataFrame(records).to_csv(output_dir / f"{stem}_records.csv", index=False)
    except ImportError:
        pass

    with open(output_dir / f"{stem}_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
