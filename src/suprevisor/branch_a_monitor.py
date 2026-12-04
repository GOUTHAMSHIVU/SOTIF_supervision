"""
branch_a_monitor.py
-------------------
Branch A scene-level monitor for the SOTIF supervisor.

Wraps DisentangledVAE inference to produce two independent outputs per frame:

  ODD / Domain status
    content_anomaly_score  = DKL(z_content)
    content_anomaly_flag   = score > tau_c  (calibrated P-95 threshold)
    odd_status             = OUTSIDE_ODD | IN_ODD
      - OUTSIDE_ODD when content_anomaly_flag is True (learned proxy for ODD
        violation; a rule-based ODD engine is deferred to future work)
      - UNKNOWN when inference fails

  Weather / Environmental status
    weather_class      = CLEAR | RAIN | SNOW | FOG   (argmax of C_w(z_w))
    weather_score      = DKL(z_weather)
    environment_status = GOOD | NOT_GOOD
      - GOOD    → CLEAR
      - NOT_GOOD → RAIN | SNOW | FOG
      - UNKNOWN when inference fails

Calibrated thresholds (tau_c, tau_w) are loaded from calibration_thresholds.json
written by  scripts/train_branch_a.py --phase cal.

The same image transform used during feature extraction
(01b_extract_branch_a_features.py) is applied here:
    Resize 224×224 → ToTensor → ImageNet normalize
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import yaml

from src.models.backbone import ResNet50FeatureExtractor
from src.models.branch_a_disentangled_vae import DisentangledVAE


# ---------------------------------------------------------------------------
# Constants — must match configs/branch_a.yaml variant_labels
# ---------------------------------------------------------------------------

_WEATHER_IDX_TO_CLASS = {0: "CLEAR", 1: "RAIN", 2: "SNOW", 3: "FOG"}

_WEATHER_TO_ENV = {
    "CLEAR": "GOOD",
    "RAIN":  "NOT_GOOD",
    "SNOW":  "NOT_GOOD",
    "FOG":   "NOT_GOOD",
}

# Same transform as 01b_extract_branch_a_features.py _POST_CORRUPT_TRANSFORM
_FRAME_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# BranchAMonitor
# ---------------------------------------------------------------------------

class BranchAMonitor:
    """
    Scene-level ODD and weather monitor using the trained DisentangledVAE.

    Parameters
    ----------
    checkpoint_path  : path to phase2_best.pt (or phase1_best.pt)
    calibration_path : path to calibration_thresholds.json
    config_path      : path to configs/branch_a.yaml  (model architecture)
    device           : torch device; defaults to CUDA if available
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibration_path: str | Path,
        config_path: str | Path,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ── Load model architecture from YAML ────────────────────────────────
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        # ── Build VAE and load checkpoint ────────────────────────────────────
        self.model = DisentangledVAE.from_config(self.cfg).to(self.device)
        ckpt = torch.load(
            str(checkpoint_path), map_location=self.device, weights_only=False
        )
        # checkpoint saved by train_branch_a.py has key "model"
        state_dict = ckpt.get("model", ckpt)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        # ── Frozen ResNet-50 layer1+2 feature extractor ──────────────────────
        # Returns (B, 512, 28, 28) — same as training HDF5 features
        self.backbone = ResNet50FeatureExtractor(
            pretrained=True, feature_layer="layer1_2"
        ).to(self.device)
        self.backbone.eval()

        # ── Calibration thresholds ────────────────────────────────────────────
        with open(calibration_path) as f:
            cal = json.load(f)
        self.tau_c: float = float(cal["tau_c"])
        self.tau_w: float = float(cal["tau_w"])

        print(f"[BranchA] checkpoint : {checkpoint_path}")
        print(f"[BranchA] calibration: {calibration_path}")
        print(f"[BranchA] tau_c={self.tau_c:.4f}  tau_w={self.tau_w:.4f}  device={self.device}")

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def score(self, frame_bgr: np.ndarray) -> dict:
        """
        Score one frame.

        Parameters
        ----------
        frame_bgr : (H, W, 3) uint8 BGR numpy array (OpenCV format)

        Returns
        -------
        dict with all Branch A fields per the supervisor spec.
        On any failure, returns UNKNOWN for all fields with valid=False.

        Fields
        ------
        odd_status              : "IN_ODD" | "OUTSIDE_ODD" | "UNKNOWN"
        content_anomaly_score   : float — DKL(z_content), None on error
        content_threshold       : float — tau_c
        content_anomaly_flag    : bool  — score > tau_c,  None on error
        weather_class           : "CLEAR"|"RAIN"|"SNOW"|"FOG"|"UNKNOWN"
        weather_score           : float — DKL(z_weather), None on error
        weather_threshold       : float — tau_w
        weather_confidence      : float — softmax prob of predicted class
        environment_status      : "GOOD" | "NOT_GOOD" | "UNKNOWN"
        valid                   : bool
        error                   : str (only present on failure)
        """
        try:
            # BGR → RGB → transform → (1, 3, 224, 224)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            tensor = _FRAME_TRANSFORM(frame_rgb).unsqueeze(0).to(self.device)

            # ResNet layer1+2 → (1, 512, 28, 28)
            features = self.backbone(tensor)

            # VAE forward (eval mode → deterministic, uses mu directly)
            _, mu_c, logvar_c, mu_w, logvar_w, _, weather_logits = self.model(features)

            # Per-sample DKL (sum over latent dims for a single sample)
            dkl_c = float(
                -0.5 * torch.sum(1 + logvar_c - mu_c.pow(2) - logvar_c.exp()).item()
            )
            dkl_w = float(
                -0.5 * torch.sum(1 + logvar_w - mu_w.pow(2) - logvar_w.exp()).item()
            )

            # Weather class from z_w classifier
            weather_probs = torch.softmax(weather_logits, dim=1).squeeze(0).cpu().numpy()
            weather_idx   = int(np.argmax(weather_probs))
            weather_class = _WEATHER_IDX_TO_CLASS.get(weather_idx, "UNKNOWN")
            weather_conf  = float(weather_probs[weather_idx])

            # Threshold comparisons
            content_flag = bool(dkl_c > self.tau_c)
            odd_status   = "OUTSIDE_ODD" if content_flag else "IN_ODD"
            env_status   = _WEATHER_TO_ENV.get(weather_class, "UNKNOWN")

            return {
                "odd_status":             odd_status,
                "content_anomaly_score":  round(dkl_c, 4),
                "content_threshold":      round(self.tau_c, 4),
                "content_anomaly_flag":   content_flag,
                "weather_class":          weather_class,
                "weather_score":          round(dkl_w, 4),
                "weather_threshold":      round(self.tau_w, 4),
                "weather_confidence":     round(weather_conf, 4),
                "environment_status":     env_status,
                "valid":                  True,
            }

        except Exception as exc:
            return {
                "odd_status":             "UNKNOWN",
                "content_anomaly_score":  None,
                "content_threshold":      self.tau_c,
                "content_anomaly_flag":   None,
                "weather_class":          "UNKNOWN",
                "weather_score":          None,
                "weather_threshold":      self.tau_w,
                "weather_confidence":     None,
                "environment_status":     "UNKNOWN",
                "valid":                  False,
                "error":                  str(exc),
            }
