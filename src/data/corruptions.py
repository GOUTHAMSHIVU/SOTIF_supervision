"""
corruptions.py
--------------
Wrapper functions for Hendrycks & Dietterich (ICLR 2019) benchmark corruptions,
using the `imagecorruptions` library.

Each function:
  - Accepts a numpy uint8 array in HWC format (H x W x 3), values 0-255
  - Applies the corruption at the specified severity (1-5, default 3)
  - Returns a numpy uint8 array in the same HWC format

IMPORTANT — pipeline order:
  Load PIL → numpy uint8 (HWC 0-255) → apply corruption here → PIL → normalize

The corruptions MUST be applied to raw 0-255 pixel values BEFORE ImageNet
normalization. Applying them after normalization produces garbage outputs.

Install dependency:
    pip install imagecorruptions

Reference:
    Hendrycks & Dietterich (2019) "Benchmarking Neural Network Robustness to
    Common Corruptions and Perturbations". ICLR 2019.
    https://github.com/bethgelab/imagecorruptions
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Lazy import — imagecorruptions is only required when a function is called,
# so the rest of the codebase can import this module without the dependency.
# ---------------------------------------------------------------------------
_imagecorruptions = None


def _get_ic():
    global _imagecorruptions
    if _imagecorruptions is None:
        try:
            import imagecorruptions as ic
            _imagecorruptions = ic
        except ImportError as e:
            raise ImportError(
                "The 'imagecorruptions' package is required for corruption functions.\n"
                "Install it with:  pip install imagecorruptions\n"
                f"Original error: {e}"
            ) from e
    return _imagecorruptions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_rain(img_np: np.ndarray, severity: int = 3) -> np.ndarray:
    """
    Apply rain/water spatter corruption (Hendrycks & Dietterich, severity 1-5).

    Uses the 'spatter' corruption which simulates water drops and rain streaks
    on the camera lens. The imagecorruptions library has no corruption named
    'rain' — 'spatter' is the closest analog in the standard benchmark set.

    Parameters
    ----------
    img_np   : uint8 numpy array, shape (H, W, 3), values 0-255
    severity : corruption severity level 1 (mild) to 5 (severe), default 3

    Returns
    -------
    uint8 numpy array of same shape (H, W, 3), values 0-255
    """
    _validate_input(img_np, severity)
    ic = _get_ic()
    corrupted = ic.corrupt(img_np, corruption_name="spatter", severity=severity)
    return _ensure_uint8(corrupted)


def apply_snow(img_np: np.ndarray, severity: int = 3) -> np.ndarray:
    """
    Apply snow corruption (Hendrycks & Dietterich, severity 1-5).

    Parameters
    ----------
    img_np   : uint8 numpy array, shape (H, W, 3), values 0-255
    severity : corruption severity level 1 (mild) to 5 (severe), default 3

    Returns
    -------
    uint8 numpy array of same shape (H, W, 3), values 0-255
    """
    _validate_input(img_np, severity)
    ic = _get_ic()
    corrupted = ic.corrupt(img_np, corruption_name="snow", severity=severity)
    return _ensure_uint8(corrupted)


def apply_fog(img_np: np.ndarray, severity: int = 3) -> np.ndarray:
    """
    Apply fog corruption (atmospheric scattering model, severity 1-5).

    Parameters
    ----------
    img_np   : uint8 numpy array, shape (H, W, 3), values 0-255
    severity : corruption severity level 1 (mild) to 5 (severe), default 3

    Returns
    -------
    uint8 numpy array of same shape (H, W, 3), values 0-255
    """
    _validate_input(img_np, severity)
    ic = _get_ic()
    corrupted = ic.corrupt(img_np, corruption_name="fog", severity=severity)
    return _ensure_uint8(corrupted)


# ---------------------------------------------------------------------------
# Convenience: map variant name → function
# ---------------------------------------------------------------------------
CORRUPTION_FNS: dict[str, callable | None] = {
    "clean": None,          # None = no corruption applied
    "rain":  apply_rain,
    "snow":  apply_snow,
    "fog":   apply_fog,
}

VARIANTS = list(CORRUPTION_FNS.keys())   # ["clean", "rain", "snow", "fog"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_input(img_np: np.ndarray, severity: int) -> None:
    if not isinstance(img_np, np.ndarray):
        raise TypeError(f"img_np must be a numpy array, got {type(img_np)}")
    if img_np.dtype != np.uint8:
        raise TypeError(
            f"img_np must be uint8 (0-255), got dtype={img_np.dtype}. "
            "Convert with: img_np = img_np.astype(np.uint8)"
        )
    if img_np.ndim != 3 or img_np.shape[2] != 3:
        raise ValueError(
            f"img_np must be HWC with 3 channels, got shape={img_np.shape}"
        )
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1-5, got {severity}")


def _ensure_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip and cast to uint8 — imagecorruptions usually returns uint8 already."""
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr, 0, 255).astype(np.uint8)
