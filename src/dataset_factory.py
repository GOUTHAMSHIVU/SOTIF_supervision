"""Dataset factory — returns the correct split object for any supported dataset.

Usage
-----
    from src.dataset_factory import get_split

    train_split = get_split(cfg, "train")
    val_split   = get_split(cfg, "val")

The factory reads ``cfg.dataset_format`` (default ``"bdd100k"``) and constructs
the right split class.  All split objects expose the same interface:

    len(split)          — number of images
    iter(split)         — yields ImageRecord(image_path, image_width, image_height, boxes)
    split.paths()       — list of Path objects

Supported formats
-----------------
bdd100k   — YOLO normalised .txt labels  (src.bdd100k.dataset.BDD100KSplit)
a2d2      — JSON label3D files           (src.a2d2.dataset.A2D2Split)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import logging
from omegaconf import DictConfig

_log = logging.getLogger(__name__)


def get_split(cfg: DictConfig, split: str = "train"):
    """Construct and return the dataset split object for *split* ('train'|'val').

    Parameters
    ----------
    cfg   : resolved OmegaConf config (must have cfg.data.images_train etc.)
    split : 'train' or 'val'

    Returns
    -------
    A split object that implements __len__, __iter__, and paths().
    """
    fmt = str(cfg.get("dataset_format", "bdd100k")).lower().strip()

    def _get(node, key, default=None):
        """OmegaConf-safe attribute getter that resolves interpolations."""
        try:
            val = getattr(node, key, None)
            if val is None:
                return default
            val = str(val).strip()
            if val.lower() in ("none", "null", ""):
                return default
            return val
        except Exception:
            return default

    if split == "train":
        images_dir = cfg.data.images_train
        labels_dir = _get(cfg.data, "labels_train")
        split_file = _get(cfg.data, "split_file_train")
    elif split == "val":
        # "val" is kept for BDD100K backward compatibility
        images_dir = cfg.data.images_val
        labels_dir = _get(cfg.data, "labels_val")
        split_file = _get(cfg.data, "split_file_val")
    elif split == "cal":
        # Calibration split — A2D2 three-split design
        images_dir = cfg.data.images_val   # same root as val
        labels_dir = _get(cfg.data, "labels_val")
        split_file = _get(cfg.data, "split_file_cal")
    elif split == "test":
        # Final held-out test split — A2D2 three-split design
        images_dir = _get(cfg.data, "images_test") or cfg.data.images_val
        labels_dir = _get(cfg.data, "labels_test") or _get(cfg.data, "labels_val")
        split_file = _get(cfg.data, "split_file_test")
    else:
        raise ValueError(f"split must be 'train', 'val', 'cal', or 'test', got {split!r}")

    if fmt == "bdd100k":
        from src.bdd100k.dataset import BDD100KSplit
        return BDD100KSplit(images_dir, labels_dir)

    elif fmt == "a2d2":
        from src.a2d2.dataset import A2D2Split
        max_occ   = float(cfg.data.get("max_occlusion",  3.0))
        max_trunc = float(cfg.data.get("max_truncation", 3.0))
        # For A2D2, images_dir/labels_dir are the ROOT directories;
        # A2D2Split handles the per-sequence subdir structure internally.
        _log.info(
            "A2D2Split  split=%s  split_file=%s",
            split, split_file if split_file else "NONE (all sequences)"
        )
        return A2D2Split(
            images_root=images_dir,
            labels_root=labels_dir,
            split_file=split_file,
            max_occlusion=max_occ,
            max_truncation=max_trunc,
        )

    else:
        raise ValueError(
            f"Unknown dataset_format {fmt!r}. "
            f"Supported: 'bdd100k', 'a2d2'."
        )
