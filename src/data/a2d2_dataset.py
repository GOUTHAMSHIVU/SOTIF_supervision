"""
a2d2_dataset.py
---------------
PyTorch Dataset for Branch A training, reading pre-extracted ResNet-50
layer1+2 features (512 x 28 x 28, float16) from the HDF5 produced by
scripts/01b_extract_branch_a_features.py.

Supports two modes controlled by the `variants` argument:
  Phase 1 — variants=["clean"]
      Returns (feature_tensor, weather_label=0) for clean frames only.
  Phase 2 — variants=["clean","rain","snow","fog"]
      Returns (feature_tensor, weather_label) where label ∈ {0,1,2,3}.
      All variants are pooled; each sample carries its weather label.

HDF5 structure expected:
    h5_path/
      seq_id/
        clean/
          features   float16 (N, 512, 28, 28)
          frame_ids  str     (N,)
        rain/  ...
        snow/  ...
        fog/   ...

Usage
-----
    from src.data.a2d2_dataset import A2D2Dataset, build_dataloaders_from_config
    import yaml

    with open("configs/branch_a.yaml") as f:
        cfg = yaml.safe_load(f)

    # Phase 1
    train_ds = A2D2Dataset.from_config(cfg, split="train", phase=1)
    # Phase 2
    train_ds = A2D2Dataset.from_config(cfg, split="train", phase=2)

Multi-worker DataLoader note:
    HDF5 files are opened lazily per worker (not in __init__) to avoid
    fork-safety issues. Set num_workers >= 2 for best throughput.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class A2D2Dataset(Dataset):
    """
    Parameters
    ----------
    h5_path   : path to branch_a_features.h5
    sequences : list of sequence IDs to include (e.g. ["20180925_101535", ...])
    variants  : list of variant group names to include; each must be one of
                ["clean", "rain", "snow", "fog"]
    variant_labels : dict mapping variant name → integer label
                     default: {"clean":0, "rain":1, "snow":2, "fog":3}
    """

    _DEFAULT_LABELS = {"clean": 0, "rain": 1, "snow": 2, "fog": 3}

    def __init__(
        self,
        h5_path: str,
        sequences: List[str],
        variants: List[str],
        variant_labels: Optional[dict] = None,
    ):
        self.h5_path = str(h5_path)
        self.sequences = sequences
        self.variants = variants
        self.variant_labels = variant_labels or self._DEFAULT_LABELS

        # Validate
        for v in variants:
            if v not in self.variant_labels:
                raise ValueError(
                    f"Unknown variant '{v}'. "
                    f"Valid: {list(self.variant_labels.keys())}"
                )

        # Build flat index: list of (seq_id, variant, frame_idx) tuples
        # This is done by reading frame counts from HDF5 (not the actual data)
        self._index: List[tuple] = []
        self._build_index()

        # HDF5 file handle — opened lazily in each worker process
        self._h5: Optional[h5py.File] = None

    def _build_index(self) -> None:
        """Read frame counts from HDF5 and build (seq, variant, idx) index."""
        with h5py.File(self.h5_path, "r") as f:
            for seq_id in self.sequences:
                if seq_id not in f:
                    raise KeyError(
                        f"Sequence '{seq_id}' not found in {self.h5_path}. "
                        "Re-run feature extraction or check sequence ID."
                    )
                for variant in self.variants:
                    if variant not in f[seq_id]:
                        raise KeyError(
                            f"Variant '{variant}' not found for sequence "
                            f"'{seq_id}'. "
                            "Re-run feature extraction with this variant."
                        )
                    n_frames = f[seq_id][variant]["features"].shape[0]
                    for i in range(n_frames):
                        self._index.append((seq_id, variant, i))

    def _open_h5(self) -> None:
        """Open HDF5 file lazily — called once per worker process."""
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        """
        Returns
        -------
        feature : float32 tensor of shape (512, 28, 28)
        label   : int tensor, weather label (0=clean, 1=rain, 2=snow, 3=fog)
        """
        self._open_h5()
        seq_id, variant, frame_idx = self._index[idx]

        # Read single frame — HDF5 returns numpy float16
        feat_np = self._h5[seq_id][variant]["features"][frame_idx]  # (512, 28, 28)

        feature = torch.from_numpy(feat_np.astype(np.float32))
        label = torch.tensor(self.variant_labels[variant], dtype=torch.long)
        return feature, label

    def __repr__(self) -> str:
        return (
            f"A2D2Dataset("
            f"sequences={len(self.sequences)}, "
            f"variants={self.variants}, "
            f"total_frames={len(self._index)})"
        )

    # -----------------------------------------------------------------------
    # Factory — build from config dict
    # -----------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        split: str,
        phase: int = 1,
    ) -> "A2D2Dataset":
        """
        Build a dataset from the branch_a.yaml config dict.

        Parameters
        ----------
        cfg   : parsed YAML dict (yaml.safe_load of configs/branch_a.yaml)
        split : one of "train", "calibration", "weather_ood_test",
                "domain_ood_test", "combined_ood_test"
        phase : 1 or 2 (only matters for split="train")
                Phase 1 → clean only
                Phase 2 → clean + rain + snow + fog
        """
        data_cfg = cfg["data"]
        split_cfg = data_cfg["splits"][split]
        sequences = split_cfg["sequences"]
        variant_labels = data_cfg.get("variant_labels", cls._DEFAULT_LABELS)

        # Determine variants for this split + phase
        if split == "train":
            if phase == 1:
                variants = split_cfg.get("variants_phase1", ["clean"])
            else:
                variants = split_cfg.get("variants_phase2",
                                         ["clean", "rain", "snow", "fog"])
        else:
            variants = split_cfg.get("variants", ["clean"])

        return cls(
            h5_path=data_cfg["h5_path"],
            sequences=sequences,
            variants=variants,
            variant_labels=variant_labels,
        )


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_dataloader(
    dataset: A2D2Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Build a DataLoader for the given dataset.

    num_workers=4 is the default for local Windows/Linux training.
    Windows uses spawn (not fork) so h5py is safe with multiple workers.
    Set num_workers=0 on Colab or any environment with h5py fork issues
    by patching on Drive or passing SOTIF_NUM_WORKERS=0 env var.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )


def build_dataloaders_from_config(
    cfg: dict,
    phase: int,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """
    Build all DataLoaders needed for a training phase from the config.

    Returns a dict with keys: "train", "calibration", "weather_ood_test",
    "domain_ood_test", "combined_ood_test"
    """
    tc = cfg["training"][f"phase{phase}"]
    batch_size = tc["batch_size"]

    loaders = {}
    split_map = {
        "train":             (True,  True),   # (shuffle, build)
        "calibration":       (False, True),
        "weather_ood_test":  (False, True),
        "domain_ood_test":   (False, True),
        "combined_ood_test": (False, True),
    }

    for split, (shuffle, _) in split_map.items():
        ds = A2D2Dataset.from_config(cfg, split=split, phase=phase)
        loaders[split] = build_dataloader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
        )
        print(f"[DataLoader] {split:20s}: {ds}")

    return loaders
