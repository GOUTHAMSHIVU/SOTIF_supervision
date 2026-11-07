"""All evaluation metrics for the person SOTIF monitor.

Convention
----------
y_true : 1 = incorrect person prediction (monitor should flag it)
         0 = correct  person prediction
scores : Mahalanobis distance (higher → more anomalous → monitor flags it)
threshold : monitor flags when score > threshold

Metrics returned
----------------
auroc          — area under ROC curve
auprc          — area under precision-recall curve (positive = incorrect)
average_precision — sklearn AP summary scalar
fpr_at_95_tpr  — FPR when TPR = 0.95  (standard OOD benchmark)
fpr_at_90_tpr  — FPR when TPR = 0.90
tpr_at_threshold   — TPR at the calibrated threshold
fpr_at_threshold   — FPR at the calibrated threshold
precision_at_threshold
recall_at_threshold
f1_at_threshold
accuracy_at_threshold
tp, fp, tn, fn      — confusion matrix at threshold
n_positive, n_negative — class counts
mean_score_incorrect, mean_score_correct
std_score_incorrect,  std_score_correct
separation_ratio     — mean_score_incorrect / mean_score_correct
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float] = None,
) -> dict:
    """Compute the full metric suite.

    Parameters
    ----------
    y_true    : (N,) binary array; 1 = incorrect prediction
    scores    : (N,) Mahalanobis distances
    threshold : decision boundary; if None, only threshold-free metrics are computed
    """
    y_true  = np.asarray(y_true,  dtype=np.int32).ravel()
    scores  = np.asarray(scores,  dtype=np.float64).ravel()

    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    n_total = len(y_true)

    result: dict = {
        "n_total": n_total,
        "n_positive": n_pos,      # incorrect predictions (monitor target)
        "n_negative": n_neg,      # correct predictions
    }

    # Separation statistics
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    result["mean_score_incorrect"] = float(np.mean(pos_scores)) if n_pos > 0 else float("nan")
    result["std_score_incorrect"]  = float(np.std(pos_scores))  if n_pos > 0 else float("nan")
    result["mean_score_correct"]   = float(np.mean(neg_scores)) if n_neg > 0 else float("nan")
    result["std_score_correct"]    = float(np.std(neg_scores))  if n_neg > 0 else float("nan")
    result["separation_ratio"]     = (
        result["mean_score_incorrect"] / result["mean_score_correct"]
        if (n_pos > 0 and n_neg > 0 and result["mean_score_correct"] > 0)
        else float("nan")
    )

    # Ranking-based metrics (require both classes present)
    if n_pos > 0 and n_neg > 0:
        result["auroc"]             = float(_auroc(y_true, scores))
        result["auprc"]             = float(_auprc(y_true, scores))
        result["average_precision"] = float(_average_precision(y_true, scores))
        result["fpr_at_95_tpr"]     = float(_fpr_at_tpr(y_true, scores, 0.95))
        result["fpr_at_90_tpr"]     = float(_fpr_at_tpr(y_true, scores, 0.90))
    else:
        for k in ("auroc", "auprc", "average_precision", "fpr_at_95_tpr", "fpr_at_90_tpr"):
            result[k] = float("nan")

    # Threshold-dependent metrics
    if threshold is not None:
        result["threshold"] = float(threshold)
        pred = (scores > threshold).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tn = int(np.sum((pred == 0) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        result.update({
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "tpr_at_threshold": tp / max(1, tp + fn),
            "fpr_at_threshold": fp / max(1, fp + tn),
            "precision_at_threshold": tp / max(1, tp + fp),
            "recall_at_threshold": tp / max(1, tp + fn),
            "accuracy_at_threshold": (tp + tn) / max(1, n_total),
        })
        p = result["precision_at_threshold"]
        r = result["recall_at_threshold"]
        result["f1_at_threshold"] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    return result


# ------------------------------------------------------------------
# Internal helpers (no external dependencies beyond numpy)
# ------------------------------------------------------------------

def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Trapezoid-rule AUROC without sklearn."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / max(n_pos, 1)
    fpr = fp / max(n_neg, 1)
    # Prepend origin
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    return float(np.trapz(tpr, fpr))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under precision-recall curve (trapz)."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall    = tp / max(n_pos, 1)
    # Add endpoints
    precision = np.concatenate([[1.0], precision, [0.0]])
    recall    = np.concatenate([[0.0], recall,    [1.0]])
    return float(np.trapz(precision, recall))


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Interpolated average precision (step-function area under PR curve)."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall    = tp / max(n_pos, 1)
    # Sum of precision * recall-delta for each positive
    ap = 0.0
    prev_recall = 0.0
    for i in range(len(y_sorted)):
        if y_sorted[i] == 1:
            ap += precision[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return float(ap)


def _fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float) -> float:
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / max(n_pos, 1)
    fpr = fp / max(n_neg, 1)
    # Find first index where tpr >= target_tpr
    idx = np.searchsorted(tpr, target_tpr)
    if idx >= len(fpr):
        idx = len(fpr) - 1
    return float(fpr[idx])
