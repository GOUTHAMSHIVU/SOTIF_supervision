"""Person feature distribution with optional PCA dimensionality reduction.

Fits a multivariate Gaussian on ResNet-50 feature vectors extracted from
ground-truth person crops.  Scoring uses Mahalanobis distance; higher
distance means the crop is less consistent with the learned person
distribution.

PCA support
-----------
When ``pca_components`` is set, PCA is fitted on the raw features (using
numpy SVD — no sklearn dependency) and the Gaussian is fitted in the
reduced subspace.  This is essential for small datasets where the number
of crops is insufficient to estimate a full-rank covariance matrix in the
original feature space.

Rule of thumb:
    overdetermination_ratio = n_train_crops / pca_components
    Need ratio > 10 for a stable covariance matrix.

Backward compatibility
----------------------
Existing BDD100K .npz files have no PCA arrays → they load and work as
before (pca_components=None, full-dimensional Mahalanobis).

The distribution is serialised to / from a single .npz file so it can be
loaded at inference time without any training code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class PersonDistribution:
    """Multivariate Gaussian (optionally PCA-reduced) over ResNet-50 features.

    Usage
    -----
    Fitting (no PCA — BDD100K)::

        dist = PersonDistribution(regularization=1e-4)
        dist.fit(features_matrix)          # (N, 2048) float64
        dist.save("person_dist.npz")

    Fitting (with PCA — A2D2 / small datasets)::

        dist = PersonDistribution(regularization=1e-4, pca_components=128)
        dist.fit(features_matrix)          # (N, D) float64;  D >> 128
        dist.save("person_dist.npz")

    Scoring (identical API in both cases)::

        dist = PersonDistribution.load("person_dist.npz")
        scores = dist.score(features_matrix)   # (N,) Mahalanobis distances
    """

    def __init__(
        self,
        regularization: float = 1e-4,
        pca_components: Optional[int] = None,
    ) -> None:
        self.regularization  = regularization
        self.pca_components  = pca_components   # None = no PCA

        # Gaussian parameters (fitted in PCA-reduced or raw space)
        self.mean: Optional[np.ndarray]      = None   # (K,) or (D,)
        self.covariance: Optional[np.ndarray] = None  # (K, K) or (D, D)
        self.precision: Optional[np.ndarray]  = None  # inverse of covariance

        # PCA parameters (only set when pca_components is not None)
        self.pca_mean_: Optional[np.ndarray]        = None   # (D,) centering vector
        self.pca_components_: Optional[np.ndarray]  = None   # (K, D) projection matrix

        self.n_samples: int   = 0
        self.feature_dim: int = 0      # reduced dim K (or raw D if no PCA)
        self.raw_feature_dim: int = 0  # original feature dim D

    # ── Fitting ──────────────────────────────────────────────────────────────

    def fit(self, features: np.ndarray) -> "PersonDistribution":
        """Fit from a (N, D) float array of person feature vectors."""
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError(f"Expected 2-D features array, got shape {features.shape}")
        if features.shape[0] < 2:
            raise ValueError("Need at least 2 samples to fit a distribution")

        N, D = features.shape
        self.n_samples       = N
        self.raw_feature_dim = D

        if self.pca_components is not None:
            k = min(self.pca_components, N - 1, D)
            if k != self.pca_components:
                import warnings
                warnings.warn(
                    f"pca_components={self.pca_components} clamped to {k} "
                    f"(limited by n_samples={N} and feature_dim={D})"
                )

            # Centre
            self.pca_mean_ = features.mean(axis=0)
            X_c = features - self.pca_mean_

            # Thin SVD — (N, D) → U (N,N), S (min(N,D),), Vt (min(N,D), D)
            # We only need the top-k right singular vectors (rows of Vt).
            # Use the economy SVD on the smaller side for speed.
            if N < D:
                # Gram matrix approach: cheaper when N << D
                C = X_c @ X_c.T           # (N, N)
                eigvals, eigvecs = np.linalg.eigh(C)
                # eigh returns ascending order → reverse
                idx = np.argsort(eigvals)[::-1]
                eigvecs = eigvecs[:, idx[:k]]       # (N, k)
                eigvals = eigvals[idx[:k]]
                # Right singular vectors: Vt rows = (X_c.T @ eigvecs) / sigma
                sigma = np.sqrt(np.maximum(eigvals, 1e-12))
                Vt_k = (X_c.T @ eigvecs / sigma).T  # (k, D)
            else:
                _, _, Vt = np.linalg.svd(X_c, full_matrices=False)
                Vt_k = Vt[:k]  # (k, D)

            self.pca_components_ = Vt_k       # (k, D)
            features_reduced     = X_c @ Vt_k.T   # (N, k)
            self.feature_dim     = k
        else:
            features_reduced = features
            self.feature_dim = D

        # Fit Gaussian in (possibly reduced) space
        self.mean = np.mean(features_reduced, axis=0)
        cov       = np.cov(features_reduced, rowvar=False)
        if cov.ndim == 0:          # scalar case (k=1)
            cov = np.array([[float(cov)]])
        cov_reg          = cov + np.eye(self.feature_dim) * self.regularization
        self.covariance  = cov_reg
        self.precision   = np.linalg.pinv(cov_reg)
        return self

    # ── Scoring ──────────────────────────────────────────────────────────────

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return Mahalanobis distance for each row in *features*.

        If PCA was used at fit time, the same projection is applied here
        automatically.

        Returns a (N,) array.  Larger = further from the person distribution.
        """
        self._require_fitted()
        features = np.asarray(features, dtype=np.float64)
        single = features.ndim == 1
        if single:
            features = features[np.newaxis, :]

        if self.pca_components_ is not None:
            features = (features - self.pca_mean_) @ self.pca_components_.T

        delta = features - self.mean          # (N, K)
        left  = delta @ self.precision        # (N, K)
        sq    = np.sum(left * delta, axis=1)  # (N,)
        distances = np.sqrt(np.maximum(sq, 0.0))
        return distances[0] if single else distances

    # ── Serialisation ────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(
            mean           = self.mean,
            covariance     = self.covariance,
            precision      = self.precision,
            n_samples      = np.array(self.n_samples),
            feature_dim    = np.array(self.feature_dim),
            raw_feature_dim= np.array(self.raw_feature_dim),
            regularization = np.array(self.regularization),
        )
        if self.pca_components_ is not None:
            arrays["pca_components_"] = self.pca_components_
            arrays["pca_mean_"]       = self.pca_mean_
            arrays["pca_k"]           = np.array(self.feature_dim)
        np.savez(str(path), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "PersonDistribution":
        data = np.load(str(path))
        regularization = float(data["regularization"])

        # Detect whether PCA was used
        pca_k = int(data["pca_k"]) if "pca_k" in data else None

        dist = cls(regularization=regularization, pca_components=pca_k)
        dist.mean            = data["mean"]
        dist.covariance      = data["covariance"]
        dist.precision       = data["precision"]
        dist.n_samples       = int(data["n_samples"])
        dist.feature_dim     = int(data["feature_dim"])
        dist.raw_feature_dim = int(data.get("raw_feature_dim",
                                            data["feature_dim"]))

        if pca_k is not None:
            dist.pca_components_ = data["pca_components_"]
            dist.pca_mean_       = data["pca_mean_"]

        return dist

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _require_fitted(self) -> None:
        if self.mean is None:
            raise RuntimeError(
                "Distribution has not been fitted yet. Call fit() first."
            )

    def summary(self) -> dict:
        self._require_fitted()
        d = {
            "n_samples":       self.n_samples,
            "raw_feature_dim": self.raw_feature_dim,
            "feature_dim (fit space)": self.feature_dim,
            "pca_components":  self.pca_components if self.pca_components else "none",
            "regularization":  self.regularization,
            "overdetermination_ratio": round(self.n_samples / max(self.feature_dim, 1), 1),
            "mean_norm":       float(np.linalg.norm(self.mean)),
        }
        return d
