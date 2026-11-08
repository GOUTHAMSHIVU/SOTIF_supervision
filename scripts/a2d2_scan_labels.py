"""Fast A2D2 label scanner — count pedestrian boxes per sequence.

Reads ALL label3D JSON files (no images, no GPU, no ResNet).
Reports per-sequence pedestrian counts so you can make an informed
train/val split decision before running the full pipeline.

Optionally rewrites the split files to balance pedestrian coverage
between train and val.

Usage
-----
    python scripts\a2d2_scan_labels.py
    python scripts\a2d2_scan_labels.py --val-ratio 0.20
    python scripts\a2d2_scan_labels.py --val-ratio 0.20 --write-splits
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf

_SEQ_RE = re.compile(r"^\d{8}_\d{6}$")
PERSON_CLASS = "Pedestrian"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",      default="configs/a2d2_monitor.yaml")
    p.add_argument("--cal-ratio",   type=float, default=0.20,
                   help="Fraction of pedestrian boxes to put in calibration split (default 0.20)")
    p.add_argument("--test-ratio",  type=float, default=0.20,
                   help="Fraction of pedestrian boxes to put in test split (default 0.20)")
    p.add_argument("--write-splits", action="store_true",
                   help="Overwrite splits/train.txt, splits/cal.txt, splits/test.txt after scanning")
    p.add_argument("--max-occ",     type=float, default=2.0,
                   help="Skip boxes with occlusion above this (default 2.0, same as pipeline)")
    p.add_argument("--max-trunc",   type=float, default=2.0,
                   help="Skip boxes with truncation above this (default 2.0)")
    return p.parse_args()


def scan_sequence(seq_dir_labels: Path, max_occ: float, max_trunc: float):
    """Count pedestrian boxes in all JSON labels for one sequence.

    Returns (n_frames, n_ped_boxes, n_frames_with_ped)
    """
    label_dir = seq_dir_labels / "label3D" / "cam_front_center"
    if not label_dir.is_dir():
        return 0, 0, 0

    jsons = sorted(label_dir.glob("*.json"))
    n_frames = len(jsons)
    n_ped = 0
    n_frames_with_ped = 0

    for jf in jsons:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        frame_ped = 0
        for key, entry in data.items():
            if not key.startswith("box_"):
                continue
            if str(entry.get("class", "")).strip() != PERSON_CLASS:
                continue
            occ   = float(entry.get("occlusion",  0.0))
            trunc = float(entry.get("truncation", 0.0))
            if occ > max_occ or trunc > max_trunc:
                continue
            frame_ped += 1
        n_ped += frame_ped
        if frame_ped > 0:
            n_frames_with_ped += 1

    return n_frames, n_ped, n_frames_with_ped


def greedy_three_way_split(
    seq_stats: list[dict],
    cal_ratio: float,
    test_ratio: float,
) -> tuple[list, list, list]:
    """Assign sequences to cal/test/train greedily, balanced by pedestrian count.

    Fills cal first, then test, then the remainder goes to train.
    Sorts sequences by pedestrian count descending to spread coverage evenly.

    Returns (train_seqs, cal_seqs, test_seqs)
    """
    total_ped = sum(s["n_ped"] for s in seq_stats)
    target_cal_ped  = total_ped * cal_ratio
    target_test_ped = total_ped * test_ratio

    sorted_seqs = sorted(seq_stats, key=lambda s: s["n_ped"], reverse=True)

    cal, test, train = [], [], []
    cal_ped = test_ped = 0

    for s in sorted_seqs:
        if cal_ped < target_cal_ped:
            cal.append(s["seq_id"])
            cal_ped += s["n_ped"]
        elif test_ped < target_test_ped:
            test.append(s["seq_id"])
            test_ped += s["n_ped"]
        else:
            train.append(s["seq_id"])

    return sorted(train), sorted(cal), sorted(test)


def main():
    args = parse_args()
    cfg = OmegaConf.load(str(PROJECT_ROOT / args.config))
    OmegaConf.resolve(cfg)

    images_root = Path(cfg.data.images_root)
    labels_root = Path(cfg.data.labels_root)
    splits_dir  = images_root / "splits"

    # Discover all sequences
    all_seqs = sorted(
        d.name for d in images_root.iterdir()
        if d.is_dir() and _SEQ_RE.match(d.name)
        and (d / "camera" / "cam_front_center").is_dir()
    )

    if not all_seqs:
        print(f"[ERROR] No sequences found under {images_root}")
        sys.exit(1)

    print(f"Scanning {len(all_seqs)} sequences under:")
    print(f"  Labels root: {labels_root}")
    print(f"  max_occlusion={args.max_occ}  max_truncation={args.max_trunc}")
    print()

    # Scan
    seq_stats = []
    total_frames = total_ped = total_frames_with_ped = 0

    for i, seq_id in enumerate(all_seqs, 1):
        seq_label_dir = labels_root / seq_id
        n_frames, n_ped, n_with_ped = scan_sequence(
            seq_label_dir, args.max_occ, args.max_trunc
        )
        seq_stats.append({
            "seq_id":       seq_id,
            "n_frames":     n_frames,
            "n_ped":        n_ped,
            "n_with_ped":   n_with_ped,
            "ped_per_frame": round(n_ped / max(n_frames, 1), 2),
        })
        total_frames        += n_frames
        total_ped           += n_ped
        total_frames_with_ped += n_with_ped

        # Live progress
        print(f"  [{i:2d}/{len(all_seqs)}] {seq_id}  "
              f"frames={n_frames:5d}  pedestrians={n_ped:5d}  "
              f"frames_with_ped={n_with_ped:5d}  "
              f"({100*n_with_ped/max(n_frames,1):.0f}%)")

    # ── Summary ──────────────────────────────────────────────────────────────
    print()
    print("=" * 75)
    print("A2D2 PEDESTRIAN SCAN SUMMARY")
    print("=" * 75)
    print(f"  Total sequences              : {len(all_seqs)}")
    print(f"  Total frames                 : {total_frames:,}")
    print(f"  Total pedestrian GT boxes    : {total_ped:,}  "
          f"(after occ≤{args.max_occ}/trunc≤{args.max_trunc} filter)")
    print(f"  Frames containing ≥1 person  : {total_frames_with_ped:,}  "
          f"({100*total_frames_with_ped/max(total_frames,1):.1f}%)")
    print(f"  Mean pedestrians/frame       : {total_ped/max(total_frames,1):.2f}")

    print()
    print("FEATURE DIMENSION CONTEXT:")
    feature_dim = int(cfg.monitor.get("feature_dim", 2048))
    pca_k       = cfg.monitor.get("pca_components", None)
    fit_dim     = int(pca_k) if pca_k and str(pca_k).lower() not in ("none","null","0") else feature_dim
    # Stage 11 uses ALL sequences for distribution fitting (no sequence withheld)
    approx_train_ped = total_ped
    ratio = approx_train_ped / max(fit_dim, 1)
    print(f"  Feature dim (raw)            : {feature_dim}")
    print(f"  Fit space dim (PCA/raw)      : {fit_dim}"
          f"{'  ← PCA' if fit_dim != feature_dim else ''}")
    print(f"  Total pedestrian crops       : {total_ped:,}  (Stage 11 uses all)")
    print(f"  Overdetermination ratio      : {ratio:.1f}x  (need >10x)")
    if ratio < 10:
        print("  ⚠  MARGINAL — consider reducing pca_components.")
    else:
        print("  ✓  SUFFICIENT for stable Gaussian fit.")

    # ── Proposed 3-way split by pedestrian count ─────────────────────────────
    train_seqs, cal_seqs, test_seqs = greedy_three_way_split(
        seq_stats, args.cal_ratio, args.test_ratio
    )

    def _ped(seqs):  return sum(s["n_ped"]    for s in seq_stats if s["seq_id"] in seqs)
    def _fr(seqs):   return sum(s["n_frames"] for s in seq_stats if s["seq_id"] in seqs)

    train_ped, cal_ped, test_ped   = _ped(train_seqs), _ped(cal_seqs), _ped(test_seqs)
    train_fr,  cal_fr,  test_fr    = _fr(train_seqs),  _fr(cal_seqs),  _fr(test_seqs)

    print()
    print(f"PROPOSED 3-WAY SPLIT  "
          f"(cal={args.cal_ratio:.0%}, test={args.test_ratio:.0%}, "
          f"train=remainder — all by pedestrian count):")
    print(f"  Train  {len(train_seqs):2d} seqs  {train_fr:6,} frames  "
          f"{train_ped:5,} pedestrians  ({100*train_ped/max(total_ped,1):.1f}%)")
    print(f"  Cal    {len(cal_seqs):2d} seqs  {cal_fr:6,} frames  "
          f"{cal_ped:5,} pedestrians  ({100*cal_ped/max(total_ped,1):.1f}%)")
    print(f"  Test   {len(test_seqs):2d} seqs  {test_fr:6,} frames  "
          f"{test_ped:5,} pedestrians  ({100*test_ped/max(total_ped,1):.1f}%)")
    print()
    print("  Train sequences:", train_seqs)
    print("  Cal   sequences:", cal_seqs)
    print("  Test  sequences:", test_seqs)

    if args.write_splits:
        splits_dir.mkdir(parents=True, exist_ok=True)
        (splits_dir / "train.txt").write_text("\n".join(train_seqs) + "\n")
        (splits_dir / "cal.txt").write_text("\n".join(cal_seqs)   + "\n")
        (splits_dir / "test.txt").write_text("\n".join(test_seqs)  + "\n")
        print(f"\n  ✓ Split files written to {splits_dir}/")
        print(f"     train.txt  ({len(train_seqs)} sequences)")
        print(f"     cal.txt    ({len(cal_seqs)} sequences)")
        print(f"     test.txt   ({len(test_seqs)} sequences)")
    else:
        print()
        print("  To write these splits, re-run with  --write-splits")


if __name__ == "__main__":
    main()
