"""Generate train/val split files for A2D2.

A2D2 has no official train/val split. This script splits by drive sequence
(one sequence = one YYYYMMDD_HHMMSS subdirectory under images_root) so that
ALL frames from a given drive go into the same split — no data leakage.

Output
------
  {images_root}/splits/train.txt  — sequence IDs, one per line
  {images_root}/splits/val.txt

Each line is just a sequence ID, e.g. "20180807_145028".

Usage
-----
    python scripts/a2d2_make_splits.py
    python scripts/a2d2_make_splits.py --val-ratio 0.25 --seed 42
    python scripts/a2d2_make_splits.py --config configs/a2d2_monitor.yaml
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf

_SEQ_RE = re.compile(r"^\d{8}_\d{6}$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",    default="configs/a2d2_monitor.yaml")
    p.add_argument("--val-ratio", type=float, default=0.20,
                   help="Fraction of sequences to reserve for validation (default 0.20)")
    p.add_argument("--seed",      type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = OmegaConf.load(str(PROJECT_ROOT / args.config))
    OmegaConf.resolve(cfg)

    images_root = Path(cfg.data.images_root)
    splits_dir  = images_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Discover sequences: subdirs matching YYYYMMDD_HHMMSS that contain
    # the expected camera directory.
    seq_ids = sorted(
        d.name for d in images_root.iterdir()
        if d.is_dir() and _SEQ_RE.match(d.name)
        and (d / "camera" / "cam_front_center").is_dir()
    )

    if not seq_ids:
        print(f"[ERROR] No A2D2 sequences (YYYYMMDD_HHMMSS dirs) found under:")
        print(f"        {images_root}")
        print("  Expected layout: {images_root}/{seq_id}/camera/cam_front_center/*.jpg")
        sys.exit(1)

    n_val = max(1, int(len(seq_ids) * args.val_ratio))

    rng = random.Random(args.seed)
    shuffled = list(seq_ids)
    rng.shuffle(shuffled)

    val_seqs   = sorted(shuffled[:n_val])
    train_seqs = sorted(shuffled[n_val:])

    # Count frames per sequence for reporting
    SUFFIXES = {".jpg", ".jpeg", ".png"}
    def count_frames(seq_list):
        total = 0
        for s in seq_list:
            cam = images_root / s / "camera" / "cam_front_center"
            total += sum(1 for p in cam.iterdir() if p.suffix.lower() in SUFFIXES)
        return total

    (splits_dir / "train.txt").write_text("\n".join(train_seqs) + "\n")
    (splits_dir / "val.txt").write_text("\n".join(val_seqs) + "\n")

    n_train_frames = count_frames(train_seqs)
    n_val_frames   = count_frames(val_seqs)

    print("=" * 60)
    print("A2D2 SPLIT GENERATION")
    print("=" * 60)
    print(f"  Images root      : {images_root}")
    print(f"  Total sequences  : {len(seq_ids)}")
    print(f"  Train sequences  : {len(train_seqs)}  ({n_train_frames} frames)")
    print(f"  Val   sequences  : {len(val_seqs)}   ({n_val_frames} frames)")
    print(f"  Saved to         : {splits_dir}/")
    print()
    print("Train sequences:", train_seqs)
    print("Val   sequences:", val_seqs)


if __name__ == "__main__":
    main()
