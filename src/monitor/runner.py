"""Live person monitor runner (video / image folder).

Wraps YOLO + ResNet-50 + PersonDistribution into a single object that
processes frames and emits per-frame / per-detection records.  The runner
carries no training logic — it only uses a pre-fitted distribution and a
pre-calibrated threshold.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.bdd100k.crop_extractor import build_transform, extract_crops, batch_to_tensor
from src.monitor.distribution import PersonDistribution
from src.monitor.calibrator import CalibrationResult

logger = logging.getLogger(__name__)

_VIDEO_EXT  = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
_IMAGE_EXT  = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class PersonDetectionRecord:
    """A YOLO person prediction with its monitor score."""
    frame_idx: int
    timestamp_ms: float
    x1: float
    y1: float
    x2: float
    y2: float
    yolo_conf: float
    mahalanobis: float
    flagged: bool          # True → monitor suspects wrong detection

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OtherDetectionRecord:
    """A non-person YOLO detection (monitor is not applied)."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    conf: float


@dataclass
class FrameRecord:
    frame_idx: int
    timestamp_ms: float
    n_person_predictions: int
    n_flagged: int
    detections: List[PersonDetectionRecord] = field(default_factory=list)
    # All non-person YOLO detections — drawn on video but not scored by monitor
    other_detections: List[OtherDetectionRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class PersonMonitorRunner:
    """Stateless-ish inference wrapper for the person SOTIF monitor.

    Parameters
    ----------
    backbone         : frozen ResNet50FeatureExtractor
    yolo             : YOLOPerception instance
    distribution     : fitted PersonDistribution
    calibration      : CalibrationResult (provides threshold)
    use_roc_threshold: if True use threshold_roc, else threshold_percentile
    person_class_id  : YOLO class id for person (default 3 for BDD100K)
    crop_size        : resize all crops to this before feature extraction
    min_crop_px      : discard crops smaller than this
    device           : torch device
    """

    def __init__(
        self,
        backbone,
        yolo,
        distribution: PersonDistribution,
        calibration: CalibrationResult,
        use_roc_threshold: bool = False,
        person_class_id: int = 3,
        crop_size: int = 224,
        min_crop_px: int = 16,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
    ) -> None:
        self.backbone    = backbone
        self.yolo        = yolo
        self.distribution = distribution
        self.threshold   = (calibration.threshold_roc if use_roc_threshold
                            else calibration.threshold_percentile)
        self.person_class_id = person_class_id
        self.min_crop_px = min_crop_px
        self.batch_size  = batch_size
        self.device      = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform   = build_transform(crop_size=crop_size)

    # ------------------------------------------------------------------
    # Main entry points
    # ------------------------------------------------------------------

    def process_frame(self, frame_bgr: np.ndarray,
                      frame_idx: int = 0,
                      timestamp_ms: float = 0.0) -> FrameRecord:
        """Process one BGR frame and return a FrameRecord.

        ALL YOLO detections are stored:
          - person predictions → scored by monitor → PersonDetectionRecord
          - non-person predictions → stored as OtherDetectionRecord (no scoring)
        """
        all_detections = self.yolo.predict(frame_bgr)
        person_preds = [d for d in all_detections if d.class_id == self.person_class_id]
        other_preds  = [d for d in all_detections if d.class_id != self.person_class_id]

        # ── Score person predictions ──────────────────────────────────────────
        det_records: List[PersonDetectionRecord] = []
        if person_preds:
            crops = extract_crops(
                frame_bgr, person_preds, self.transform,
                min_crop_px=self.min_crop_px,
            )
            if crops:
                features = self._extract_features(crops)
                scores   = self.distribution.score(features)
                for crop, score in zip(crops, scores):
                    pred = person_preds[crop.source_idx]
                    det_records.append(PersonDetectionRecord(
                        frame_idx=frame_idx,
                        timestamp_ms=timestamp_ms,
                        x1=crop.x1, y1=crop.y1, x2=crop.x2, y2=crop.y2,
                        yolo_conf=float(pred.confidence),
                        mahalanobis=float(score),
                        flagged=bool(float(score) > self.threshold),
                    ))

        # ── Store other detections (no monitor applied) ───────────────────────
        other_records: List[OtherDetectionRecord] = [
            OtherDetectionRecord(
                x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                class_id=d.class_id,
                class_name=d.class_name,
                conf=float(d.confidence),
            )
            for d in other_preds
        ]

        return FrameRecord(
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            n_person_predictions=len(person_preds),
            n_flagged=sum(d.flagged for d in det_records),
            detections=det_records,
            other_detections=other_records,
        )

    def process_source(self, source: str | Path,
                       max_frames: int = 0) -> Iterator[FrameRecord]:
        """Yield FrameRecord for every frame in a video or image folder."""
        source = Path(source)
        if source.is_dir():
            yield from self._process_image_dir(source, max_frames)
        elif source.is_file() and source.suffix.lower() in _VIDEO_EXT:
            yield from self._process_video(source, max_frames)
        else:
            raise ValueError(f"Unsupported source: {source}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_features(self, crops) -> np.ndarray:
        all_feats: List[np.ndarray] = []
        for start in range(0, len(crops), self.batch_size):
            chunk = crops[start: start + self.batch_size]
            batch = batch_to_tensor(chunk).to(self.device)
            with torch.inference_mode():
                feats = self.backbone(batch)
            all_feats.append(feats.cpu().numpy())
        return np.vstack(all_feats) if all_feats else np.empty((0, 2048))

    def _process_video(self, video_path: Path, max_frames: int) -> Iterator[FrameRecord]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        try:
            while True:
                if max_frames and frame_idx >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                yield self.process_frame(frame, frame_idx, ts)
                frame_idx += 1
        finally:
            cap.release()

    def _process_image_dir(self, directory: Path, max_frames: int) -> Iterator[FrameRecord]:
        paths = sorted(
            p for p in directory.iterdir()
            if p.suffix.lower() in _IMAGE_EXT
        )
        for frame_idx, img_path in enumerate(paths):
            if max_frames and frame_idx >= max_frames:
                break
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            ts = float(frame_idx * 100.0)   # 10 fps assumed for images
            yield self.process_frame(frame, frame_idx, ts)


def save_run_results(
    frame_records: List[FrameRecord],
    output_dir: str | Path,
    stem: str = "run",
) -> None:
    """Persist frame-level and detection-level CSVs + JSONL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_rows = []
    det_rows   = []
    for fr in frame_records:
        frame_rows.append({
            "frame_idx": fr.frame_idx,
            "timestamp_ms": fr.timestamp_ms,
            "n_person_predictions": fr.n_person_predictions,
            "n_flagged": fr.n_flagged,
            "flag_rate": (fr.n_flagged / fr.n_person_predictions
                          if fr.n_person_predictions > 0 else 0.0),
        })
        det_rows.extend(d.to_dict() for d in fr.detections)

    jsonl_path = output_dir / f"{stem}_detections.jsonl"
    with open(jsonl_path, "w") as fh:
        for row in det_rows:
            fh.write(json.dumps(row, default=str) + "\n")

    try:
        import pandas as pd
        pd.DataFrame(frame_rows).to_csv(output_dir / f"{stem}_frames.csv", index=False)
        pd.DataFrame(det_rows).to_csv(output_dir / f"{stem}_detections.csv", index=False)
        logger.info("Saved CSVs to %s", output_dir)
    except ImportError:
        logger.warning("pandas not available; only JSONL written.")
