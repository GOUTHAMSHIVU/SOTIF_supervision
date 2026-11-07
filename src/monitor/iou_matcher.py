"""IoU-based box matching for evaluation.

Given a list of predicted boxes and a list of ground-truth boxes, assigns
each prediction one of three evaluation labels:

  CORRECT_PERSON   — prediction matches a GT person box (IoU >= threshold)
  WRONG_CLASS      — prediction matches a GT box of a different class
  FALSE_POSITIVE   — no GT box matched at all

This is the only module that needs to know about class IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional

import numpy as np


class MatchLabel(str, Enum):
    CORRECT_PERSON = "correct_person"    # IoU >= thr with a GT person box
    WRONG_CLASS    = "wrong_class"       # IoU >= thr with a GT non-person box
    FALSE_POSITIVE = "false_positive"    # no GT box matched


@dataclass
class MatchResult:
    pred_idx: int
    label: MatchLabel
    matched_gt_idx: Optional[int]   # None for FALSE_POSITIVE
    iou: float                       # 0.0 for FALSE_POSITIVE


def _box_to_array(box) -> np.ndarray:
    """Accept an object with x1/y1/x2/y2 attrs or a 4-element sequence."""
    if hasattr(box, "x1"):
        return np.array([box.x1, box.y1, box.x2, box.y2], dtype=np.float64)
    return np.asarray(box, dtype=np.float64)


def compute_iou_matrix(pred_boxes, gt_boxes) -> np.ndarray:
    """Return an (N_pred, N_gt) matrix of IoU values.

    Accepts any objects with .x1/.y1/.x2/.y2 attributes or 4-element sequences.
    """
    if not pred_boxes or not gt_boxes:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)

    preds = np.stack([_box_to_array(b) for b in pred_boxes])   # (N, 4)
    gts   = np.stack([_box_to_array(b) for b in gt_boxes])     # (M, 4)

    # Broadcast intersection
    inter_x1 = np.maximum(preds[:, None, 0], gts[None, :, 0])  # (N, M)
    inter_y1 = np.maximum(preds[:, None, 1], gts[None, :, 1])
    inter_x2 = np.minimum(preds[:, None, 2], gts[None, :, 2])
    inter_y2 = np.minimum(preds[:, None, 3], gts[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h                               # (N, M)

    pred_area = (preds[:, 2] - preds[:, 0]) * (preds[:, 3] - preds[:, 1])  # (N,)
    gt_area   = (gts[:, 2]   - gts[:, 0])   * (gts[:, 3]   - gts[:, 1])    # (M,)

    union = pred_area[:, None] + gt_area[None, :] - inter_area
    iou = np.where(union > 0, inter_area / union, 0.0)
    return iou


def match_predictions(
    pred_boxes,               # list of objects with x1/y1/x2/y2/class_id
    gt_boxes,                 # list of objects with x1/y1/x2/y2/class_id
    person_class_id: int,
    iou_threshold: float = 0.5,
) -> List[MatchResult]:
    """Greedily match each prediction to the best-IoU ground-truth box.

    Each GT box can be matched at most once (greedy, by prediction order).
    The assignment is not globally optimal, but is standard for per-image
    detection evaluation.
    """
    if not pred_boxes:
        return []
    if not gt_boxes:
        return [
            MatchResult(pred_idx=i, label=MatchLabel.FALSE_POSITIVE,
                        matched_gt_idx=None, iou=0.0)
            for i in range(len(pred_boxes))
        ]

    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)  # (N_pred, N_gt)
    matched_gt: set = set()
    results: List[MatchResult] = []

    for pred_idx in range(len(pred_boxes)):
        row = iou_mat[pred_idx].copy()
        # Mask already-claimed GT boxes
        for used in matched_gt:
            row[used] = -1.0

        best_gt_idx = int(np.argmax(row))
        best_iou = float(row[best_gt_idx])

        if best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            gt_cls = gt_boxes[best_gt_idx].class_id
            label = (MatchLabel.CORRECT_PERSON if gt_cls == person_class_id
                     else MatchLabel.WRONG_CLASS)
            results.append(MatchResult(
                pred_idx=pred_idx,
                label=label,
                matched_gt_idx=best_gt_idx,
                iou=best_iou,
            ))
        else:
            results.append(MatchResult(
                pred_idx=pred_idx,
                label=MatchLabel.FALSE_POSITIVE,
                matched_gt_idx=None,
                iou=max(best_iou, 0.0),
            ))

    return results
