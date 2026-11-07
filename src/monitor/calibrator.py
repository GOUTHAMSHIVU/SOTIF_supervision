"""Threshold calibration for the person monitor.

Two complementary strategies:
  1. Percentile-based: set threshold at the P-th percentile of
     correct-person Mahalanobis scores on the validation set.
     This bounds the false-alarm rate on correct detections.
  2. ROC-based: find the threshold that achieves a target TPR on
     the validation set (requires both correct and incorrect scores).

Both strategies produce a CalibrationResult that is serialised so the
same threshold is used at inference time without re-fitting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class CalibrationResult:
    threshold_percentile: float          # percentile-based threshold
    threshold_roc: float                 # ROC-based threshold at target_tpr
    percentile: float                    # the percentile used
    target_tpr: float                    # the TPR target used

    # Statistics on validation correct-person scores
    correct_mean: float
    correct_std: float
    correct_p50: float
    correct_p95: float
    correct_p99: float
    n_correct: int

    # Statistics on validation incorrect-person scores (may be 0 if none found)
    incorrect_mean: float
    incorrect_std: float
    incorrect_p50: float
    n_incorrect: int

    # Separation metric: how well the two distributions are separated
    # (mean of incorrect / mean of correct; > 1 means monitor is informative)
    score_ratio: float


def calibrate(
    correct_scores: np.ndarray,
    incorrect_scores: np.ndarray,
    percentile: float = 95.0,
    target_tpr: float = 0.95,
) -> CalibrationResult:
    """Compute both calibration thresholds from validation-split scores.

    Parameters
    ----------
    correct_scores   : Mahalanobis distances for CORRECT person predictions
    incorrect_scores : Mahalanobis distances for INCORRECT person predictions
                       (wrong-class or false-positive); may be empty
    percentile       : P-th percentile of correct scores → threshold_percentile
    target_tpr       : desired TPR for ROC-based threshold
    """
    correct_scores   = np.asarray(correct_scores,   dtype=np.float64).ravel()
    incorrect_scores = np.asarray(incorrect_scores, dtype=np.float64).ravel()

    if len(correct_scores) == 0:
        raise ValueError("correct_scores must not be empty")

    # ---- percentile threshold ----
    thr_pct = float(np.percentile(correct_scores, percentile))

    # ---- ROC-based threshold ----
    thr_roc = _roc_threshold_at_tpr(correct_scores, incorrect_scores, target_tpr)

    n_inc = len(incorrect_scores)
    inc_mean = float(np.mean(incorrect_scores)) if n_inc > 0 else float("nan")
    inc_std  = float(np.std(incorrect_scores))  if n_inc > 0 else float("nan")
    inc_p50  = float(np.percentile(incorrect_scores, 50)) if n_inc > 0 else float("nan")

    cor_mean = float(np.mean(correct_scores))
    ratio = (inc_mean / cor_mean) if (n_inc > 0 and cor_mean > 0) else float("nan")

    return CalibrationResult(
        threshold_percentile=thr_pct,
        threshold_roc=thr_roc,
        percentile=percentile,
        target_tpr=target_tpr,
        correct_mean=cor_mean,
        correct_std=float(np.std(correct_scores)),
        correct_p50=float(np.percentile(correct_scores, 50)),
        correct_p95=float(np.percentile(correct_scores, 95)),
        correct_p99=float(np.percentile(correct_scores, 99)),
        n_correct=len(correct_scores),
        incorrect_mean=inc_mean,
        incorrect_std=inc_std,
        incorrect_p50=inc_p50,
        n_incorrect=n_inc,
        score_ratio=ratio,
    )


def _roc_threshold_at_tpr(
    correct_scores: np.ndarray,
    incorrect_scores: np.ndarray,
    target_tpr: float,
) -> float:
    """Find threshold s.t. TPR >= target_tpr on val (incorrect labelled as 1)."""
    if len(incorrect_scores) == 0:
        # No negative examples; fall back to 99th percentile of correct scores.
        return float(np.percentile(correct_scores, 99))

    # Convention: incorrect (wrong prediction) = positive class (1)
    #             correct  (right  prediction) = negative class (0)
    # The monitor flags when score > threshold.
    # TPR = fraction of incorrect predictions correctly flagged.
    all_scores = np.concatenate([correct_scores, incorrect_scores])
    y_true     = np.concatenate([np.zeros(len(correct_scores)),
                                  np.ones(len(incorrect_scores))])

    # Sort thresholds descending
    order = np.argsort(-all_scores)
    sorted_scores = all_scores[order]
    sorted_labels = y_true[order]

    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    tpr = tp / max(1, len(incorrect_scores))

    # Find smallest threshold where TPR >= target_tpr
    idx = np.searchsorted(tpr, target_tpr)
    if idx >= len(sorted_scores):
        idx = len(sorted_scores) - 1
    return float(sorted_scores[idx])


# ------------------------------------------------------------------
# Serialisation
# ------------------------------------------------------------------

def save_calibration(result: CalibrationResult, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    d = asdict(result)
    np.savez(str(path), **{k: np.array(v) for k, v in d.items()})


def load_calibration(path: str | Path) -> CalibrationResult:
    data = np.load(str(path))
    return CalibrationResult(**{k: float(data[k]) for k in data.files})
