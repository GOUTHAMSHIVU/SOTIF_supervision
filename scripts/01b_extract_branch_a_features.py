"""
01b_extract_branch_a_features.py
---------------------------------
Extract ResNet-50 layer1+2 spatial feature maps (512 x 28 x 28) from A2D2
front-camera frames for 4 variants: clean, rain, snow, fog.

Features are written to a sequence-grouped HDF5 file with one sub-group per
corruption variant per sequence.

Output HDF5 layout
------------------
branch_a_features.h5
├── 20180925_101535/
│   ├── clean/
│   │   ├── features      float16  (N, 512, 28, 28)
│   │   └── frame_ids     str      (N,)   — original .png filename (no path)
│   ├── rain/
│   │   ├── features      float16  (N, 512, 28, 28)
│   │   └── frame_ids     str      (N,)
│   ├── snow/
│   │   ├── features      float16  (N, 512, 28, 28)
│   │   └── frame_ids     str      (N,)
│   └── fog/
│       ├── features      float16  (N, 512, 28, 28)
│       └── frame_ids     str      (N,)
├── 20180925_112730/
│   ├── clean/ ...
│   ...

The train / calibration / domain_ood / weather_ood split is NOT baked in here.
The dataset class filters by sequence ID at training time via configs/branch_a.yaml.

Corruption pipeline order
--------------------------
  Load PIL → numpy uint8 (HWC 0-255) → apply corruption → PIL
  → Resize 224x224 → ToTensor → ImageNet normalize → ResNet

The corruption MUST run on raw 0-255 values before normalization.

Usage
-----
# All 23 sequences, 1 fps, all 4 variants
python scripts/01b_extract_branch_a_features.py \\
    --data_dir /path/to/A2D2/camera_lidar_semantic \\
    --output   /path/to/branch_a_features.h5 \\
    --fps 1

# Google Colab (after Drive mount + repo clone)
python scripts/01b_extract_branch_a_features.py \\
    --data_dir /content/drive/MyDrive/A2D2/camera_lidar_semantic \\
    --output   /content/drive/MyDrive/SOTIF/features/branch_a_features.h5 \\
    --fps 1

# Clean variant only (skip corruptions — fast first pass)
python scripts/01b_extract_branch_a_features.py ... --variants clean

# Dry run — first 20 frames of first 2 sequences, all variants
python scripts/01b_extract_branch_a_features.py ... --dry_run --dry_limit 20

# Resume is ON by default — skips any seq/variant pair already in .h5
# To re-extract everything from scratch:
python scripts/01b_extract_branch_a_features.py ... --no_resume
"""

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.backbone import ResNet50FeatureExtractor
from src.data.corruptions import CORRUPTION_FNS, VARIANTS

# ---------------------------------------------------------------------------
# A2D2 camera directory name patterns (front-centre camera)
# ---------------------------------------------------------------------------
FRONT_CAM_PATTERNS = [
    "cam_front_center",
    "frontcenter",
    "front_center",
]

# Post-corruption transform: resize + normalize only (no ToTensor on its own
# because we convert the corrupted numpy array back to PIL first)
_POST_CORRUPT_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def find_sequences(data_dir: Path) -> dict[str, list[Path]]:
    """
    Walk data_dir and return a dict mapping sequence_id → sorted list of
    front-camera .png paths.

    A2D2 layout:
        data_dir/
          20180925_101535/
            camera/
              cam_front_center/
                *.png

    sequence_id is the recording timestamp directory name.
    """
    sequences: dict[str, list[Path]] = {}

    for seq_dir in sorted(data_dir.iterdir()):
        if not seq_dir.is_dir():
            continue
        if not re.fullmatch(r"\d{8}_\d{6}", seq_dir.name):
            continue

        seq_id = seq_dir.name
        frames: list[Path] = []

        for cam_name in FRONT_CAM_PATTERNS:
            cam_dir = seq_dir / "camera" / cam_name
            if cam_dir.is_dir():
                frames = sorted(cam_dir.glob("*.png"))
                break

        if not frames:
            frames = sorted(seq_dir.rglob("*.png"))

        if frames:
            sequences[seq_id] = frames
        else:
            print(f"  [WARN] No .png frames found for sequence: {seq_id}")

    return sequences


def sample_frames(frame_paths: list[Path], fps: float,
                  source_fps: float = 25.0) -> list[Path]:
    """
    Sub-sample frame_paths to approximately `fps` frames per second.

    NOTE: A2D2 camera_lidar_semantic sequences store pre-selected frames
    (not raw continuous video). Pass fps >= source_fps (e.g. --fps 25) to
    return all stored frames without subsampling. fps <= 0 also returns all.
    """
    if fps <= 0 or fps >= source_fps:
        return frame_paths
    step = max(1, round(source_fps / fps))
    return frame_paths[::step]


# ---------------------------------------------------------------------------
# Single-variant feature extraction
# ---------------------------------------------------------------------------

def extract_variant(
    model: ResNet50FeatureExtractor,
    frame_paths: list[Path],
    device: torch.device,
    batch_size: int,
    corruption_fn: Optional[Callable] = None,
    variant_name: str = "clean",
) -> tuple[np.ndarray, list[str]]:
    """
    Extract features for one corruption variant.

    Parameters
    ----------
    model         : frozen ResNet-50 backbone
    frame_paths   : sampled frame paths for this sequence
    device        : CUDA or CPU
    batch_size    : images per GPU batch
    corruption_fn : function(numpy uint8 HWC) → numpy uint8 HWC, or None for clean
    variant_name  : string label used in progress bar

    Returns
    -------
    features  : float16 numpy array of shape (N, 512, 28, 28)
    frame_ids : list of N .png filenames (no directory path)
    """
    all_features: list[np.ndarray] = []
    all_ids: list[str] = []

    n_batches = (len(frame_paths) + batch_size - 1) // batch_size
    pbar = tqdm(range(0, len(frame_paths), batch_size),
                total=n_batches,
                desc=f"    {variant_name}",
                unit="batch",
                leave=False)

    for i in pbar:
        batch_paths = frame_paths[i : i + batch_size]
        imgs = []

        for p in batch_paths:
            # 1. Load as PIL
            pil_img = Image.open(p).convert("RGB")

            # 2. Apply corruption (if any) on raw uint8 pixels
            if corruption_fn is not None:
                img_np = np.array(pil_img, dtype=np.uint8)   # HWC 0-255
                img_np = corruption_fn(img_np)                 # still HWC 0-255
                pil_img = Image.fromarray(img_np)

            # 3. Resize + normalize (after corruption)
            imgs.append(_POST_CORRUPT_TRANSFORM(pil_img))

        batch = torch.stack(imgs).to(device, non_blocking=True)

        with torch.no_grad():
            feats = model(batch)   # (B, 512, 28, 28)

        all_features.append(feats.cpu().to(torch.float16).numpy())
        all_ids.extend([p.name for p in batch_paths])

    return np.concatenate(all_features, axis=0), all_ids


# ---------------------------------------------------------------------------
# Main extraction loop
# ---------------------------------------------------------------------------

def run_extraction(
    data_dir: str,
    output_h5: str,
    fps: float = 1.0,
    batch_size: int = 32,
    variants: list[str] = None,
    dry_run: bool = False,
    dry_limit: int = 50,
    resume: bool = True,
    severity: int = 3,
) -> None:
    """
    Extract Branch A features for all sequences and all requested variants.

    Parameters
    ----------
    data_dir   : path to A2D2 camera_lidar_semantic root
    output_h5  : path to write branch_a_features.h5
    fps        : frames per second to sample (default 1.0)
    batch_size : GPU batch size (reduce if OOM)
    variants   : list of variant names to extract; default = all 4
    dry_run    : if True, only process dry_limit frames per sequence
    resume     : if True, skip seq/variant pairs already in .h5
    severity   : corruption severity 1-5 (default 3, Hendrycks recommended)
    """
    if variants is None:
        variants = VARIANTS   # ["clean", "rain", "snow", "fog"]

    # Validate variant names
    for v in variants:
        if v not in CORRUPTION_FNS:
            raise ValueError(f"Unknown variant '{v}'. Valid: {list(CORRUPTION_FNS)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device        : {device}")
    print(f"[INFO] Sample rate   : {fps} fps")
    print(f"[INFO] Variants      : {variants}")
    print(f"[INFO] Severity      : {severity} (corruptions only)")
    print(f"[INFO] Output        : {output_h5}")

    model = ResNet50FeatureExtractor(pretrained=True, feature_layer="layer1_2").to(device)
    model.eval()

    sequences = find_sequences(Path(data_dir))
    if not sequences:
        raise RuntimeError(
            f"No A2D2 sequences found under {data_dir}.\n"
            "Expected subdirectories named like 20180925_101535."
        )
    print(f"[INFO] Found {len(sequences)} sequences\n")

    out_path = Path(output_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict = {}

    with h5py.File(output_h5, "a") as h5f:

        for seq_id, all_frames in sequences.items():
            sampled = sample_frames(all_frames, fps=fps)
            if dry_run:
                sampled = sampled[:dry_limit]

            if not sampled:
                print(f"  [WARN] {seq_id} — no frames after sampling, skipping")
                continue

            print(f"[{seq_id}]  {len(all_frames)} total → {len(sampled)} sampled @ {fps} fps")
            manifest[seq_id] = {}

            seq_grp = h5f.require_group(seq_id)   # creates group if missing

            for variant in variants:
                # --- Resume: skip this variant if already written ---
                if resume and variant in seq_grp:
                    n_written = seq_grp[variant]["features"].shape[0]
                    print(f"  [SKIP] {variant:5s} — already in .h5 ({n_written} frames)")
                    manifest[seq_id][variant] = {"frames": n_written, "status": "skipped"}
                    continue

                corruption_fn = CORRUPTION_FNS[variant]

                # Bind severity if this is a corruption variant
                bound_fn = None
                if corruption_fn is not None:
                    bound_fn = lambda img, fn=corruption_fn: fn(img, severity=severity)

                features, frame_ids = extract_variant(
                    model, sampled, device, batch_size,
                    corruption_fn=bound_fn,
                    variant_name=variant,
                )
                # features: (N, 512, 28, 28) float16

                var_grp = seq_grp.require_group(variant)
                var_grp.create_dataset(
                    "features",
                    data=features,
                    compression="gzip",
                    compression_opts=4,
                )
                var_grp.create_dataset(
                    "frame_ids",
                    data=np.array(frame_ids, dtype=h5py.string_dtype(encoding="utf-8")),
                )
                h5f.flush()   # flush after each variant to protect progress

                size_mb = features.nbytes / (1024 ** 2)
                print(f"  [OK]   {variant:5s} — {features.shape}  "
                      f"{size_mb:.1f} MB uncompressed (float16)")
                manifest[seq_id][variant] = {
                    "frames": len(frame_ids),
                    "status": "written",
                    "shape": list(features.shape),
                }

            print()   # blank line between sequences

    # --- Summary ---
    total_frames_clean = sum(
        v.get("clean", {}).get("frames", 0)
        for v in manifest.values()
        if isinstance(v, dict)
    )
    file_size_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"[DONE] ~{total_frames_clean} clean frames across {len(manifest)} sequences")
    print(f"[DONE] HDF5 on disk: {file_size_mb:.1f} MB  →  {output_h5}")

    # JSON manifest alongside .h5
    manifest["_meta"] = {
        "fps": fps,
        "severity": severity,
        "variants": variants,
        "feature_shape": "N x 512 x 28 x 28",
        "dtype": "float16",
        "backbone": "resnet50_layer1_2",
        "total_clean_frames": total_frames_clean,
        "sequences": len(manifest) - 1,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[DONE] Manifest written: {manifest_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Extract Branch A ResNet-50 layer1+2 features from A2D2 "
                    "(clean + rain + snow + fog variants)"
    )
    parser.add_argument("--data_dir",   required=True,
                        help="Root of A2D2 dataset (contains sequence timestamp dirs)")
    parser.add_argument("--output",     required=True,
                        help="Path to write branch_a_features.h5")
    parser.add_argument("--fps",        type=float, default=25.0,
                        help="Sample rate in frames per second. "
                             "A2D2 stores pre-selected frames, NOT raw 25fps video "
                             "— use default (25.0) to keep ALL stored frames. "
                             "Set lower (e.g. 1.0) only if you deliberately want to "
                             "subsample further.")
    parser.add_argument("--batch_size", type=int,   default=32,
                        help="GPU batch size for ResNet inference (default 32)")
    parser.add_argument("--variants",   nargs="+",  default=None,
                        choices=VARIANTS,
                        help="Variants to extract (default: all 4). "
                             "E.g. --variants clean rain")
    parser.add_argument("--severity",   type=int,   default=3,
                        help="Hendrycks corruption severity 1-5 (default 3)")
    parser.add_argument("--dry_run",    action="store_true",
                        help="Process only --dry_limit frames per sequence")
    parser.add_argument("--dry_limit",  type=int,   default=20,
                        help="Frames per sequence in dry-run mode (default 20)")
    parser.add_argument("--no_resume",  action="store_true",
                        help="Re-extract even if seq/variant already in .h5")

    args = parser.parse_args()

    run_extraction(
        data_dir   = args.data_dir,
        output_h5  = args.output,
        fps        = args.fps,
        batch_size = args.batch_size,
        variants   = args.variants,
        dry_run    = args.dry_run,
        dry_limit  = args.dry_limit,
        resume     = not args.no_resume,
        severity   = args.severity,
    )


if __name__ == "__main__":
    main()
