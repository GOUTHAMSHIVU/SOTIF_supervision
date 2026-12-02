"""
branch_a_disentangled_vae.py
-----------------------------
Disentangled dual-branch β-VAE with Gradient Reversal Layer (GRL) for
SOTIF perception reliability monitoring.

Architecture
------------
Input: ResNet-50 layers 1+2 spatial features  (B, 512, 28, 28)

Content branch (weather-invariant):
  Conv 512→256 s2 → Conv 256→128 s2 → Flatten → FC → μ_c / logvar_c (24-d)

Weather branch (weather-sensitive):
  SpatialAttention(28×28) + SE channel attention → same conv path
  → μ_w / logvar_w (8-d)

Shared decoder:
  concat(z_c, z_w) [32-d] → FC → Reshape (128,7,7)
  → ConvTranspose 128→256 s2 → ConvTranspose 256→512 s2 → x̂ (512,28,28)

GRL + Discriminator:
  z_c → GRL(λ) → FC(24→128→64→4) → weather logits
  Discriminator trains to predict weather; GRL reverses gradient to z_c encoder,
  forcing z_c to be maximally uninformative about weather.

Loss (Phase 2):
  L = MSE(x, x̂)
    + β_c * KL(z_c)
    + β_w * KL(z_w)
    + γ  * CE(classifier(z_w), weather_label)   ← z_w learns weather
    - λ  * CE(disc(GRL(z_c)), weather_label)    ← z_c unlearns weather

References:
  Higgins et al. (2017) β-VAE
  Ganin et al. (2016) Domain-Adversarial Training (GRL)
  Hu et al. (2018) Squeeze-and-Excitation Networks
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Gradient Reversal Layer
# ---------------------------------------------------------------------------

class _GradientReversalFn(torch.autograd.Function):
    """Identity in forward; multiply gradient by -lambda in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Wraps _GradientReversalFn as a module so lambda_ can be updated externally.
    Set self.lambda_ = current_grl_lambda before each forward pass.
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_)


# ---------------------------------------------------------------------------
# Spatial + Channel Attention (Weather Branch only)
# ---------------------------------------------------------------------------

class SpatialAttention(nn.Module):
    """
    Lightweight spatial attention: learns a 28×28 attention map over the input.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        attn = torch.sigmoid(self.conv(x))   # (B, 1, H, W)
        return x * attn


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation channel attention (Hu et al. 2018).
    reduction_ratio=16 is the standard setting.
    """

    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(channels // reduction_ratio, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1)
        return x * scale


# ---------------------------------------------------------------------------
# Encoder block (shared structure, used by both branches)
# ---------------------------------------------------------------------------

class _EncoderConvBlock(nn.Module):
    """
    Two strided convolutions: (B, 512, 28, 28) → (B, 128, 7, 7) → flatten
    """

    def __init__(
        self,
        in_channels: int = 512,
        hidden_channels: Tuple[int, int] = (256, 128),
    ):
        super().__init__()
        h1, h2 = hidden_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, h1, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(h1),
            nn.ReLU(inplace=True),
            nn.Conv2d(h1, h2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(h2),
            nn.ReLU(inplace=True),
        )
        # Output spatial size: 28 / 2 / 2 = 7
        self.out_channels = h2
        self.out_spatial = 7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (B, h2, 7, 7)


class _EncoderFC(nn.Module):
    """Flatten → FC → μ and logvar projections."""

    def __init__(
        self,
        in_dim: int,          # h2 * 7 * 7
        hidden_fc_dim: int,
        latent_dim: int,
    ):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_fc_dim),
            nn.ReLU(inplace=True),
        )
        self.mu_proj = nn.Linear(hidden_fc_dim, latent_dim)
        self.logvar_proj = nn.Linear(hidden_fc_dim, latent_dim)

    def forward(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(x_flat)
        return self.mu_proj(h), self.logvar_proj(h)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Reconstruct (B, 512, 28, 28) from concat(z_c, z_w).

    FC → Reshape (B, h2, 7, 7)
    → ConvTranspose h2→h1 s2 → ConvTranspose h1→out_channels s2
    """

    def __init__(
        self,
        latent_total_dim: int,   # z_content_dim + z_weather_dim
        hidden_channels: Tuple[int, int] = (256, 128),
        out_channels: int = 512,
    ):
        super().__init__()
        h1, h2 = hidden_channels   # h2 is the bottleneck
        spatial = 7

        self.fc = nn.Sequential(
            nn.Linear(latent_total_dim, h2 * spatial * spatial),
            nn.ReLU(inplace=True),
        )
        self.h2 = h2
        self.spatial = spatial

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(h2, h1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(h1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(h1, out_channels, kernel_size=4, stride=2, padding=1),
            # No activation: output is a feature map, not pixel values
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)                                     # (B, h2*7*7)
        h = h.view(h.size(0), self.h2, self.spatial, self.spatial)  # (B, h2, 7, 7)
        return self.deconv(h)                              # (B, 512, 28, 28)


# ---------------------------------------------------------------------------
# Discriminator (for GRL adversarial training)
# ---------------------------------------------------------------------------

class WeatherDiscriminator(nn.Module):
    """
    Predicts weather class from z_content.
    Connected via GRL so the content encoder is pushed to fool it.
    """

    def __init__(self, z_content_dim: int, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_content_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    def forward(self, z_c: torch.Tensor) -> torch.Tensor:
        return self.net(z_c)   # (B, n_classes)


# ---------------------------------------------------------------------------
# Weather Classifier (on z_weather — teaches z_w to encode weather)
# ---------------------------------------------------------------------------

class WeatherClassifier(nn.Module):
    """
    Direct weather classifier on z_weather. Provides the γ·CE loss
    that explicitly teaches the weather branch to encode weather information.
    """

    def __init__(self, z_weather_dim: int, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_weather_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, n_classes),
        )

    def forward(self, z_w: torch.Tensor) -> torch.Tensor:
        return self.net(z_w)   # (B, n_classes)


# ---------------------------------------------------------------------------
# Full Disentangled VAE
# ---------------------------------------------------------------------------

class DisentangledVAE(nn.Module):
    """
    Disentangled dual-branch β-VAE with GRL for weather vs. domain OOD detection.

    Parameters
    ----------
    z_content_dim   : dimensionality of content latent (default 24)
    z_weather_dim   : dimensionality of weather latent (default 8)
    n_weather_classes : number of corruption types including clean (default 4)
    hidden_channels : (h1, h2) for encoder/decoder conv blocks
    hidden_fc_dim   : FC bottleneck dim inside each encoder branch
    """

    def __init__(
        self,
        z_content_dim: int = 24,
        z_weather_dim: int = 8,
        n_weather_classes: int = 4,
        hidden_channels: Tuple[int, int] = (256, 128),
        hidden_fc_dim: int = 256,
    ):
        super().__init__()
        self.z_content_dim = z_content_dim
        self.z_weather_dim = z_weather_dim
        h1, h2 = hidden_channels
        flat_dim = h2 * 7 * 7   # 128 * 7 * 7 = 6272

        # --- Content Branch ---
        self.content_conv = _EncoderConvBlock(512, hidden_channels)
        self.content_fc = _EncoderFC(flat_dim, hidden_fc_dim, z_content_dim)

        # --- Weather Branch ---
        self.spatial_attn = SpatialAttention(512)
        self.se_attn = SqueezeExcitation(512)
        self.weather_conv = _EncoderConvBlock(512, hidden_channels)
        self.weather_fc = _EncoderFC(flat_dim, hidden_fc_dim, z_weather_dim)

        # --- Decoder ---
        self.decoder = Decoder(
            latent_total_dim=z_content_dim + z_weather_dim,
            hidden_channels=hidden_channels,
            out_channels=512,
        )

        # --- GRL + Discriminator ---
        self.grl = GradientReversalLayer(lambda_=0.0)
        self.discriminator = WeatherDiscriminator(z_content_dim, n_weather_classes)

        # --- Weather Classifier on z_w ---
        self.weather_classifier = WeatherClassifier(z_weather_dim, n_weather_classes)

    # -----------------------------------------------------------------------
    # Reparameterization
    # -----------------------------------------------------------------------

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu  # deterministic at eval/inference
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # -----------------------------------------------------------------------
    # Encode
    # -----------------------------------------------------------------------

    def encode(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, 512, 28, 28) input feature map

        Returns
        -------
        mu_c, logvar_c : content latent parameters   (B, z_content_dim)
        mu_w, logvar_w : weather latent parameters   (B, z_weather_dim)
        """
        # Content branch
        h_c = self.content_conv(x)                       # (B, 128, 7, 7)
        h_c_flat = h_c.flatten(start_dim=1)              # (B, 6272)
        mu_c, logvar_c = self.content_fc(h_c_flat)

        # Weather branch — with spatial + SE attention
        x_w = self.spatial_attn(x)                       # (B, 512, 28, 28)
        x_w = self.se_attn(x_w)                          # (B, 512, 28, 28)
        h_w = self.weather_conv(x_w)                     # (B, 128, 7, 7)
        h_w_flat = h_w.flatten(start_dim=1)              # (B, 6272)
        mu_w, logvar_w = self.weather_fc(h_w_flat)

        return mu_c, logvar_c, mu_w, logvar_w

    # -----------------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, 512, 28, 28)

        Returns
        -------
        x_hat      : reconstruction (B, 512, 28, 28)
        mu_c, logvar_c : content latent parameters
        mu_w, logvar_w : weather latent parameters
        disc_logits    : discriminator output on z_c via GRL (B, n_classes)
        weather_logits : weather classifier output on z_w     (B, n_classes)
        """
        mu_c, logvar_c, mu_w, logvar_w = self.encode(x)

        z_c = self.reparameterize(mu_c, logvar_c)
        z_w = self.reparameterize(mu_w, logvar_w)

        # Decode
        z = torch.cat([z_c, z_w], dim=1)   # (B, z_content_dim + z_weather_dim)
        x_hat = self.decoder(z)

        # Adversarial (GRL) — discriminator on z_c
        z_c_rev = self.grl(z_c)
        disc_logits = self.discriminator(z_c_rev)

        # Weather classification on z_w
        weather_logits = self.weather_classifier(z_w)

        return x_hat, mu_c, logvar_c, mu_w, logvar_w, disc_logits, weather_logits

    # -----------------------------------------------------------------------
    # Loss computation
    # -----------------------------------------------------------------------

    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """KL divergence of q(z|x) || N(0,I), mean-reduced over batch."""
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def compute_loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        mu_c: torch.Tensor,
        logvar_c: torch.Tensor,
        mu_w: torch.Tensor,
        logvar_w: torch.Tensor,
        disc_logits: torch.Tensor,
        weather_logits: torch.Tensor,
        weather_labels: torch.Tensor,
        beta_c: float,
        beta_w: float,
        gamma: float,
        lambda_grl: float,   # used for logging only; GRL handles gradient scaling
    ) -> dict:
        """
        Compute all loss components and return as a dict for logging.

        Parameters
        ----------
        weather_labels : (B,) integer labels (0=clean, 1=rain, 2=snow, 3=fog)
        """
        loss_recon = F.mse_loss(x_hat, x, reduction="mean")
        loss_kl_c = self.kl_divergence(mu_c, logvar_c)
        loss_kl_w = self.kl_divergence(mu_w, logvar_w)

        # Weather CE on z_w: teach weather branch to predict weather
        loss_weather_cls = F.cross_entropy(weather_logits, weather_labels)

        # Adversarial CE on z_c (via GRL): push z_c away from predicting weather
        # Note: GRL has already reversed the gradient in forward(); the loss
        # coefficient here is kept at 1.0 — the reversal strength is lambda_ in GRL.
        loss_disc = F.cross_entropy(disc_logits, weather_labels)

        total = (
            loss_recon
            + beta_c * loss_kl_c
            + beta_w * loss_kl_w
            + gamma * loss_weather_cls
            + loss_disc   # adversarial (gradient already reversed by GRL)
        )

        return {
            "loss/total":        total,
            "loss/recon_mse":    loss_recon,
            "loss/kl_content":   loss_kl_c,
            "loss/kl_weather":   loss_kl_w,
            "loss/weather_cls":  loss_weather_cls,
            "loss/disc_ce":      loss_disc,
        }

    # -----------------------------------------------------------------------
    # OOD scoring at inference (Phase 3 / deployment)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def compute_dkl_scores(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-sample KL divergence scores for OOD detection.

        Returns
        -------
        dkl_content : (B,) KL divergence of z_content — high = domain OOD
        dkl_weather : (B,) KL divergence of z_weather — high = weather OOD
        """
        self.eval()
        mu_c, logvar_c, mu_w, logvar_w = self.encode(x)

        # Per-sample KL (sum over latent dims, not mean)
        dkl_c = -0.5 * torch.sum(1 + logvar_c - mu_c.pow(2) - logvar_c.exp(), dim=1)
        dkl_w = -0.5 * torch.sum(1 + logvar_w - mu_w.pow(2) - logvar_w.exp(), dim=1)

        return dkl_c, dkl_w

    # -----------------------------------------------------------------------
    # Factory — build from config dict
    # -----------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict) -> "DisentangledVAE":
        m = cfg["model"]
        return cls(
            z_content_dim=m["z_content_dim"],
            z_weather_dim=m["z_weather_dim"],
            n_weather_classes=m["n_weather_classes"],
            hidden_channels=tuple(m["hidden_channels"]),
            hidden_fc_dim=m["hidden_fc_dim"],
        )

    # -----------------------------------------------------------------------
    # GRL lambda update (call each epoch in Phase 2)
    # -----------------------------------------------------------------------

    def set_grl_lambda(self, lambda_: float) -> None:
        """Update the GRL reversal strength. Called each epoch in Phase 2."""
        self.grl.lambda_ = lambda_

    @staticmethod
    def ganin_lambda(epoch: int, total_epochs: int, lambda_max: float = 1.0) -> float:
        """
        Ganin et al. (2016) GRL lambda schedule.
        Ramps from ~0 → lambda_max over total_epochs.
        p = epoch / total_epochs, lambda = lambda_max * 2/(1+exp(-10*p)) - 1
        """
        p = epoch / max(total_epochs, 1)
        return lambda_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)
