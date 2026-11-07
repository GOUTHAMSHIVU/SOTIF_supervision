"""BDD100K split loader.

Parses YOLO-format label files (class_id cx cy w h, normalised) and
returns per-image records as lightweight dataclasses.  No pixels are
loaded here — that is the crop extractor's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np


@dataclass
class Box:
    class_id: int
    x1: float  # pixel coords, absolute
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class ImageRecord:
    image_path: Path
    image_width: int
    image_height: int
    boxes: List[Box] = field(default_factory=list)


def _parse_label_file(label_path: Path, img_w: int, img_h: int) -> List[Box]:
    """Convert a YOLO normalised label file to absolute-pixel Box list."""
    boxes: List[Box] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h
        boxes.append(Box(class_id=cls, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


class BDD100KSplit:
    """Lazy iterator over one BDD100K split.

    Parameters
    ----------
    images_dir : path to images/train (or val/test)
    labels_dir : path to labels/train (or val), may be None for label-free splits
    image_suffixes : accepted image extensions
    """

    _SUFFIXES = {".jpg", ".jpeg", ".png"}

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: Optional[str | Path] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir) if labels_dir else None

        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        self._paths: List[Path] = sorted(
            p for p in self.images_dir.iterdir()
            if p.suffix.lower() in self._SUFFIXES
        )

    def __len__(self) -> int:
        return len(self._paths)

    def _label_path(self, image_path: Path) -> Optional[Path]:
        if self.labels_dir is None:
            return None
        return self.labels_dir / (image_path.stem + ".txt")

    def __iter__(self) -> Iterator[ImageRecord]:
        import cv2  # local import to keep module lightweight when unused
        for img_path in self._paths:
            shape = _read_image_shape(img_path)
            if shape is None:
                continue
            h, w = shape
            lp = self._label_path(img_path)
            boxes = _parse_label_file(lp, w, h) if lp is not None else []
            yield ImageRecord(image_path=img_path, image_width=w, image_height=h, boxes=boxes)

    def paths(self) -> List[Path]:
        return list(self._paths)


def _read_image_shape(path: Path):
    """Return (h, w) without loading the full pixel array when possible."""
    try:
        from PIL import Image as _PILImage
        with _PILImage.open(path) as im:
            w, h = im.size
        return h, w
    except Exception:
        try:
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                return None
            return img.shape[:2]
        except Exception:
            return None


def filter_by_class(boxes: List[Box], class_id: int) -> List[Box]:
    return [b for b in boxes if b.class_id == class_id]
