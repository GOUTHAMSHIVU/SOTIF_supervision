"""Stage 11 — Fit person feature distribution from BDD100K training split.

What this script does
---------------------
1. Iterates over images/train + labels/train.
2. For each image, extracts ground-truth person bounding boxes (class_id = 3).
3. Crops each GT person box and resizes to 224x224.
4. Passes crops through frozen ResNet-50 to get 2048-d feature vectors.
5. Fits a multivariate Gaussian (mean + regularised precision matrix).
6. Saves the distribution to outputs.distribution_npz.

Usage
-----
    python scripts/11_fit_person_distribution.py
    python scripts/11_fit_person_distribution.py --max-images 5000
    python scripts/11_fit_person_distribution.py --config configs/bdd100k_monitor.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf

from src.models.backbone import ResNet50FeatureExtractor
from src.bdd100k.dataset import filter_by_class
from src.bdd100k.crop_extractor import build_transform, extract_crops, batch_to_tensor
from src.monitor.distribution import PersonDistribution
from src.dataset_factory import get_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit person feature distribution")
    p.add_argument("--config", default="configs/bdd100k_monitor.yaml",
                   help="Path to bdd100k_monitor.yaml config file")
    p.add_argument("--max-images", type=int, default=0,
                   help="Limit number of training images (0 = all)")
    p.add_argument("--device", default="auto",
                   help="Compute device: auto | cpu | cuda | 0")
    p.add_argument("--count-only", action="store_true",
                   help="Count person crops in the dataset without extracting features. "
                        "No GPU required. Useful before committing to a full run.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    base_cfg_path = PROJECT_ROOT / "configs" / "base.yaml"
    monitor_cfg_path = PROJECT_ROOT / args.config

    if not base_cfg_path.exists():
        logger.warning("base.yaml not found, using monitor config only.")
        cfg = OmegaConf.load(str(monitor_cfg_path))
    else:
        cfg = OmegaConf.merge(
            OmegaConf.load(str(base_cfg_path)),
            OmegaConf.load(str(monitor_cfg_path)),
        )
    OmegaConf.resolve(cfg)

    device_str = args.device
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    person_class_id: int   = cfg.monitor.person_class_id
    min_crop_px:     int   = cfg.features.min_crop_px
    batch_size:      int   = cfg.features.batch_size
    crop_size:       int   = cfg.features.crop_size
    regularization: float  = cfg.monitor.covariance_regularization
    feature_dim:     int   = int(cfg.monitor.get("feature_dim", 2048))
    pca_components: int | None = (
        int(cfg.monitor.pca_components)
        if cfg.monitor.get("pca_components", None) not in (None, 0, "none", "None", "null")
        else None
    )

    output_path = Path(cfg.outputs.distribution_npz)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    print("=" * 70)
    print("STAGE 11: FIT PERSON FEATURE DISTRIBUTION")
    print("=" * 70)
    print(f"  Images dir  : {cfg.data.images_train}")
    print(f"  Labels dir  : {cfg.data.labels_train}")
    print(f"  Output      : {output_path}")
    print(f"  Device      : {device}")
    print(f"  Max images  : {args.max_images or 'all'}")
    print(f"  PCA components : {pca_components if pca_components else 'none (full-dim)'}")

    # ------------------------------------------------------------------
    # COUNT-ONLY MODE: fast scan with no GPU, no feature extraction
    if args.count_only:
        print("\n  [--count-only] Scanning labels — no feature extraction.\n")
        split_co = get_split(cfg, "train")
        n_images_with_person = 0
        n_boxes_total = 0
        n_boxes_filtered = 0   # boxes that would survive min_crop_px filter
        n_images_scanned = 0

        for img_record in split_co:
            if args.max_images and n_images_scanned >= args.max_images:
                break
            person_boxes = filter_by_class(img_record.boxes, person_class_id)
            if person_boxes:
                n_images_with_person += 1
                n_boxes_total += len(person_boxes)
                # Estimate surviving crops: check box area against min_crop_px
                # Box coords are in pixel space from dataset.py
                for b in person_boxes:
                    w = abs(b.x2 - b.x1)
                    h = abs(b.y2 - b.y1)
                    if w >= min_crop_px and h >= min_crop_px:
                        n_boxes_filtered += 1
            n_images_scanned += 1
            if n_images_scanned % 5000 == 0:
                logger.info("  Scanned %d images ...", n_images_scanned)

        print("=" * 70)
        print("COUNT-ONLY RESULTS")
        print("=" * 70)
        print(f"  Images scanned                : {n_images_scanned}")
        print(f"  Images with >=1 person box    : {n_images_with_person}")
        print(f"  Total GT person boxes         : {n_boxes_total}")
        print(f"  Boxes surviving min_crop_px   : {n_boxes_filtered}  "
              f"(min_crop_px={min_crop_px})")
        fit_dim = pca_components if pca_components else feature_dim
        ratio   = n_boxes_filtered / max(fit_dim, 1)
        print(f"\n  → Expected crops for full run : ~{n_boxes_filtered}")
        print(f"  → Raw feature dim             : {feature_dim}")
        print(f"  → Fit space dim (PCA / raw)   : {fit_dim}"
              f"  {'← PCA reduced' if pca_components else '← no PCA'}")
        print(f"  → Overdetermination ratio     : {ratio:.1f}x  (need >10x)")
        if ratio < 2:
            print("  ✗  INSUFFICIENT — far fewer crops than fit dimensions.")
            if not pca_components:
                print("     Add  pca_components: 128  to monitor section of config.")
        elif ratio < 10:
            print("  ⚠  MARGINAL — covariance may be ill-conditioned.")
            if not pca_components:
                print("     Add  pca_components: 128  to monitor section of config.")
            else:
                print(f"     Consider reducing pca_components to {n_boxes_filtered // 15}.")
        else:
            print("  ✓  SUFFICIENT for stable Gaussian fit.")
        return

    # ------------------------------------------------------------------
    # Load backbone
    feature_layer = str(cfg.monitor.get("feature_layer", "gap"))
    feature_dim   = int(cfg.monitor.get("feature_dim",   2048))
    backbone = ResNet50FeatureExtractor(
        pretrained=True, feature_layer=feature_layer
    ).to(device)
    backbone.eval()
    logger.info("Backbone feature layer : %s  (%d-d)", feature_layer, feature_dim)

    transform = build_transform(
        crop_size=crop_size,
        mean=tuple(cfg.features.normalize_mean),
        std=tuple(cfg.features.normalize_std),
    )

    split = get_split(cfg, "train")
    logger.info("Training split: %d images  [format=%s]",
                len(split), cfg.get("dataset_format", "bdd100k"))

    all_features: list[np.ndarray] = []
    n_crops_total = 0
    n_images_processed = 0
    ckpt_path = output_path.parent / "stage11_checkpoint.npy"
    t_start = time.time()

    for img_record in split:
        if args.max_images and n_images_processed >= args.max_images:
            break

        frame_bgr = cv2.imread(str(img_record.image_path))
        if frame_bgr is None:
            continue

        person_boxes = filter_by_class(img_record.boxes, person_class_id)
        if not person_boxes:
            n_images_processed += 1
            continue

        crops = extract_crops(
            frame_bgr, person_boxes, transform,
            min_crop_px=min_crop_px,
            source_path=img_record.image_path,
        )
        if not crops:
            n_images_processed += 1
            continue

        # Feature extraction in mini-batches
        for start in range(0, len(crops), batch_size):
            chunk = crops[start: start + batch_size]
            batch = batch_to_tensor(chunk).to(device)
            with torch.inference_mode():
                feats = backbone(batch)        # (B, 2048)
            all_features.append(feats.cpu().numpy())

        n_crops_total += len(crops)
        n_images_processed += 1

        if n_images_processed % 500 == 0:
            elapsed = time.time() - t_start
            rate = n_images_processed / elapsed
            logger.info(
                "  Processed %d images | %d crops | %.1f img/s | elapsed %.1fm",
                n_images_processed, n_crops_total, rate, elapsed / 60,
            )

        # Save checkpoint every 5000 images so a crash doesn't lose everything
        if n_images_processed % 5000 == 0 and all_features:
            np.save(str(ckpt_path), np.vstack(all_features))
            logger.info("  ✓ Checkpoint saved (%d crops) → %s", n_crops_total, ckpt_path)

    if not all_features:
        raise RuntimeError(
            "No person crops found. Check images_train and labels_train paths."
        )

    features_matrix = np.vstack(all_features)   # (N, 2048)
    logger.info("Total person crops collected: %d", len(features_matrix))

    # ------------------------------------------------------------------
    # Fit distribution
    dist = PersonDistribution(
        regularization=regularization,
        pca_components=pca_components,
    )
    dist.fit(features_matrix)
    dist.save(output_path)

    summary = dist.summary()
    summary["n_images_processed"] = n_images_processed
    summary["n_crops"] = n_crops_total
    summary["total_time_min"] = round((time.time() - t_start) / 60, 2)

    # Clean up checkpoint now that distribution is saved successfully
    if ckpt_path.exists():
        ckpt_path.unlink()
        logger.info("  Checkpoint removed (distribution saved successfully).")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k:<30}: {v}")
    print(f"\n  Saved to: {output_path}")


if __name__ == "__main__":
    main()
