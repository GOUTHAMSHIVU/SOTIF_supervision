"""Person feature distribution.

Fits a multivariate Gaussian on ResNet-50 feature vectors extracted from
ground-truth person crops.  Scoring uses Mahalanobis distance; higher
distance means the crop is less consistent with the learned person
distribution.

The distribution is serialised to / from a single .npz file so it can be
loaded at inference time without any training code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class PersonDistribution:
    """Multivariate Gaussian distribution over ResNet-50 person features.

    Usage
    -----
    Fitting::

        dist = PersonDistribution(regularization=1e-4)
        dist.fit(features_matrix)     # (N, 2048) float64
        dist.save("person_dist.npz")

    Scoring::

        dist = PersonDistribution.load("person_dist.npz")
        scores = dist.score(features_matrix)   # (N,) Mahalanobis distances
    """

    def __init__(self, regularization: float = 1e-4) -> None:
        self.regularization = regularization
        self.mean: Optional[np.ndarray] = None          # (D,)
        self.covariance: Optional[np.ndarray] = None    # (D, D)
        self.precision: Optional[np.ndarray] = None     # (D, D) — inverse covariance
        self.n_samples: int = 0
        self.feature_dim: int = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, features: np.ndarray) -> "PersonDistribution":
        """Fit from a (N, D) float array of person feature vectors."""
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError(f"Expected 2-D features array, got shape {features.shape}")
        if features.shape[0] < 2:
            raise ValueError("Need at least 2 samples to fit a distribution")

        self.n_samples, self.feature_dim = features.shape
        self.mean = np.mean(features, axis=0)
        cov = np.cov(features, rowvar=False)
        cov_reg = cov + np.eye(self.feature_dim) * self.regularization
        self.covariance = cov_reg
        self.precision = np.linalg.pinv(cov_reg)
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return Mahalanobis distance for each row in *features*.

        Returns a (N,) array.  Larger = further from the person distribution.
        """
        self._require_fitted()
        features = np.asarray(features, dtype=np.float64)
        single = features.ndim == 1
        if single:
            features = features[np.newaxis, :]
        delta = features - self.mean          # (N, D)
        # dm_i = sqrt( delta_i^T  Sigma^{-1}  delta_i )
        left = delta @ self.precision          # (N, D)
        sq = np.sum(left * delta, axis=1)      # (N,)
        distances = np.sqrt(np.maximum(sq, 0.0))
        return distances[0] if single else distances

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(path),
            mean=self.mean,
            covariance=self.covariance,
            precision=self.precision,
            n_samples=np.array(self.n_samples),
            feature_dim=np.array(self.feature_dim),
            regularization=np.array(self.regularization),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PersonDistribution":
        data = np.load(str(path))
        dist = cls(regularization=float(data["regularization"]))
        dist.mean = data["mean"]
        dist.covariance = data["covariance"]
        dist.precision = data["precision"]
        dist.n_samples = int(data["n_samples"])
        dist.feature_dim = int(data["feature_dim"])
        return dist

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if self.mean is None:
            raise RuntimeError("Distribution has not been fitted yet. Call fit() first.")

    def summary(self) -> dict:
        self._require_fitted()
        return {
            "n_samples": self.n_samples,
            "feature_dim": self.feature_dim,
            "regularization": self.regularization,
            "mean_norm": float(np.linalg.norm(self.mean)),
            "mean_abs_mean": float(np.mean(np.abs(self.mean))),
        }
