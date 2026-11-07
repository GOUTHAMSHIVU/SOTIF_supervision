"""Crop extraction utilities.

Extracts sub-image crops from an image given a list of bounding boxes,
applies the ResNet-50 preprocessing transform, and returns tensors ready
for feature extraction.

Keeps pixel I/O and tensor preparation separate from model inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T


@dataclass
class Crop:
    """One bounding-box crop with its source geometry."""
    tensor: torch.Tensor        # (3, H, W) normalised float
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    source_idx: int = 0         # index into the original boxes list
    source_path: Optional[Path] = None


def build_transform(crop_size: int = 224,
                    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
                    std: Tuple[float, ...] = (0.229, 0.224, 0.225)) -> T.Compose:
    return T.Compose([
        T.ToPILImage(),
        T.Resize((crop_size, crop_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])


def extract_crops(
    image_bgr: np.ndarray,
    boxes: list,          # list of Box or Detection objects (need x1,y1,x2,y2,class_id)
    transform: T.Compose,
    min_crop_px: int = 16,
    source_path: Optional[Path] = None,
) -> List[Crop]:
    """Extract and transform crops from *image_bgr* at each bounding box.

    Boxes smaller than *min_crop_px* on either side are silently discarded.
    """
    h, w = image_bgr.shape[:2]
    crops: List[Crop] = []

    for box_idx, box in enumerate(boxes):
        x1 = max(0, int(round(box.x1)))
        y1 = max(0, int(round(box.y1)))
        x2 = min(w, int(round(box.x2)))
        y2 = min(h, int(round(box.y2)))

        if (x2 - x1) < min_crop_px or (y2 - y1) < min_crop_px:
            continue

        crop_bgr = image_bgr[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        try:
            tensor = transform(crop_rgb)
        except Exception:
            continue

        crops.append(Crop(
            tensor=tensor,
            x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
            class_id=int(box.class_id),
            source_idx=box_idx,
            source_path=source_path,
        ))

    return crops


def batch_to_tensor(crops: List[Crop]) -> torch.Tensor:
    """Stack crop tensors into a single (N, 3, H, W) batch tensor."""
    if not crops:
        return torch.empty(0)
    return torch.stack([c.tensor for c in crops], dim=0)
