"""A2D2 dataset adapter for the SOTIF person monitor pipeline.

Parses A2D2 label3D JSON files and returns the same Box / ImageRecord
dataclasses used by the BDD100K adapter, so the rest of the pipeline
needs no changes.

Actual directory layout on disk
--------------------------------
Images:
  {images_root}/{seq_id}/camera/cam_front_center/*.jpg

Labels:
  {labels_root}/{seq_id}/label3D/cam_front_center/*.json

Where seq_id looks like "20180807_145028".

Filename convention inside each sequence directory:
  Image : 20180807145028_camera_frontcenter_000000091.jpg
  Label : 20180807145028_label3D_frontcenter_000000091.json
  (note: seq_id has an underscore "20180807_145028" but filenames
   have no underscore in the timestamp "20180807145028")

A2D2 label format (JSON)
------------------------
Each frame has one JSON.  Every bounding box is:
    "class"      : string class name, e.g. "Pedestrian"
    "2d_bbox"    : [x1, y1, x2, y2]  absolute pixels, may be negative
    "occlusion"  : float  0=fully visible … 3=almost fully occluded
    "truncation" : float  0=not truncated  … 2=heavily truncated

A2D2 class map  (person_class_id = 2 in config)
------------------------------------------------
0  Car
1  Truck
2  Pedestrian    ← person
3  Cyclist
4  Motorcycle
5  VanSUV
6  Utility Vehicle
7  Bus
8  Trailer
9  Emergency Vehicle
10 Animal
11 Other  (catch-all)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterator, List, Optional

from src.bdd100k.dataset import Box, ImageRecord, _read_image_shape

logger = logging.getLogger(__name__)

# ── Class mapping ────────────────────────────────────────────────────────────
A2D2_CLASSES: List[str] = [
    "Car",                # 0
    "Truck",              # 1
    "Pedestrian",         # 2  ← person / pedestrian
    "Cyclist",            # 3
    "Motorcycle",         # 4
    "VanSUV",             # 5
    "Utility Vehicle",    # 6
    "Bus",                # 7
    "Trailer",            # 8
    "Emergency Vehicle",  # 9
    "Animal",             # 10
    "Other",              # 11  catch-all
]

_CLASS_INDEX: dict[str, int] = {c.lower().strip(): i for i, c in enumerate(A2D2_CLASSES)}

_CLASS_ALIASES: dict[str, str] = {
    "pedestrian":         "Pedestrian",
    "van":                "VanSUV",
    "van suv":            "VanSUV",
    "utility vehicle":    "Utility Vehicle",
    "emergency vehicle":  "Emergency Vehicle",
    "small vehicles":     "Car",
    "large vehicles":     "Truck",
    "bicyclist":          "Cyclist",
    "bicyclist (small)":  "Cyclist",
}

# Regex for a sequence directory name: YYYYMMDD_HHMMSS
_SEQ_RE = re.compile(r"^\d{8}_\d{6}$")


def _class_name_to_id(raw: str) -> int:
    key = raw.lower().strip()
    if key in _CLASS_INDEX:
        return _CLASS_INDEX[key]
    mapped = _CLASS_ALIASES.get(key)
    if mapped is not None:
        return _CLASS_INDEX[mapped.lower().strip()]
    for cls_key, idx in _CLASS_INDEX.items():
        if key.startswith(cls_key) or cls_key.startswith(key):
            return idx
    logger.debug("Unknown A2D2 class %r → mapped to Other (11)", raw)
    return 11


def _parse_a2d2_label(
    label_path: Path,
    img_w: int,
    img_h: int,
    max_occlusion: float = 3.0,
    max_truncation: float = 3.0,
) -> List[Box]:
    """Parse one A2D2 JSON label file → list of Box objects."""
    if not label_path.exists():
        return []
    try:
        data = json.loads(label_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", label_path, exc)
        return []

    boxes: List[Box] = []
    for key, entry in data.items():
        if not key.startswith("box_"):
            continue
        occ   = float(entry.get("occlusion",  0.0))
        trunc = float(entry.get("truncation", 0.0))
        if occ > max_occlusion or trunc > max_truncation:
            continue

        raw_class = str(entry.get("class", ""))
        class_id  = _class_name_to_id(raw_class)

        bbox = entry.get("2d_bbox")
        if bbox is None or len(bbox) < 4:
            continue

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        # Clamp off-screen coords to image bounds
        x1 = max(0.0, min(x1, img_w - 1))
        y1 = max(0.0, min(y1, img_h - 1))
        x2 = max(0.0, min(x2, img_w - 1))
        y2 = max(0.0, min(y2, img_h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append(Box(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


def _find_label_for_image(image_path: Path, labels_root: Path, seq_id: str) -> Path:
    """Derive the JSON label path for an A2D2 image.

    Image is at:  {images_root}/{seq_id}/camera/cam_front_center/{img_stem}.jpg
    Label is at:  {labels_root}/{seq_id}/label3D/cam_front_center/{lbl_stem}.json

    The filename transforms by replacing '_camera_' with '_label3D_' in the stem.
    """
    stem     = image_path.stem                         # e.g. 20180807145028_camera_frontcenter_000000091
    lbl_stem = stem.replace("_camera_", "_label3D_")  # 20180807145028_label3D_frontcenter_000000091
    return labels_root / seq_id / "label3D" / "cam_front_center" / f"{lbl_stem}.json"


def _discover_sequences(root: Path) -> List[str]:
    """Return sorted list of sequence IDs (YYYYMMDD_HHMMSS dirs) under root."""
    return sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and _SEQ_RE.match(d.name)
    )


class A2D2Split:
    """Lazy iterator over one A2D2 split.

    Parameters
    ----------
    images_root  : top-level dir containing sequence subdirs
                   e.g. D:/...a2d2/
                   Images live at: {images_root}/{seq_id}/camera/cam_front_center/
    labels_root  : top-level dir for label JSONs
                   e.g. D:/...a2d2/a2d2_labels_front/
                   Labels live at: {labels_root}/{seq_id}/label3D/cam_front_center/
    split_file   : optional .txt listing sequence IDs (one per line) to include.
                   If None, all sequences found under images_root are used.
    max_occlusion / max_truncation : annotation quality filters.
    """

    _SUFFIXES = {".jpg", ".jpeg", ".png"}

    def __init__(
        self,
        images_root: str | Path,
        labels_root: Optional[str | Path] = None,
        split_file: Optional[str | Path] = None,
        max_occlusion: float = 3.0,
        max_truncation: float = 3.0,
    ) -> None:
        self.images_root    = Path(images_root)
        self.labels_root    = Path(labels_root) if labels_root else None
        self.max_occlusion  = max_occlusion
        self.max_truncation = max_truncation

        if not self.images_root.is_dir():
            raise FileNotFoundError(
                f"A2D2 images root not found: {self.images_root}"
            )

        # Determine which sequences to include
        if split_file is not None:
            sf = Path(split_file)
            if not sf.exists():
                raise FileNotFoundError(f"Split file not found: {sf}")
            seq_ids = [l.strip() for l in sf.read_text().splitlines()
                       if l.strip() and not l.startswith("#")]
        else:
            seq_ids = _discover_sequences(self.images_root)

        if not seq_ids:
            raise RuntimeError(
                f"No A2D2 sequences found under {self.images_root}. "
                f"Expected subdirectories matching YYYYMMDD_HHMMSS."
            )

        # Collect all image paths across all sequences
        self._paths: List[Path] = []
        self._seq_by_path: dict[Path, str] = {}   # image_path → seq_id
        for seq_id in seq_ids:
            cam_dir = self.images_root / seq_id / "camera" / "cam_front_center"
            if not cam_dir.is_dir():
                logger.warning("Camera dir not found for sequence %s: %s", seq_id, cam_dir)
                continue
            for p in sorted(cam_dir.iterdir()):
                if p.suffix.lower() in self._SUFFIXES:
                    self._paths.append(p)
                    self._seq_by_path[p] = seq_id

        logger.info(
            "A2D2Split: %d sequences → %d images", len(seq_ids), len(self._paths)
        )

    def __len__(self) -> int:
        return len(self._paths)

    def __iter__(self) -> Iterator[ImageRecord]:
        for img_path in self._paths:
            shape = _read_image_shape(img_path)
            if shape is None:
                continue
            h, w = shape
            boxes: List[Box] = []
            if self.labels_root is not None:
                seq_id    = self._seq_by_path[img_path]
                lbl_path  = _find_label_for_image(img_path, self.labels_root, seq_id)
                boxes     = _parse_a2d2_label(
                    lbl_path, w, h,
                    max_occlusion=self.max_occlusion,
                    max_truncation=self.max_truncation,
                )
            yield ImageRecord(image_path=img_path, image_width=w, image_height=h, boxes=boxes)

    def paths(self) -> List[Path]:
        return list(self._paths)

    def sequence_ids(self) -> List[str]:
        """Return the unique sequence IDs present in this split."""
        seen: dict[str, bool] = {}
        for p in self._paths:
            seen[self._seq_by_path[p]] = True
        return list(seen.keys())


def filter_by_class(boxes: List[Box], class_id: int) -> List[Box]:
    return [b for b in boxes if b.class_id == class_id]
