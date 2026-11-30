# src/models/backbone.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

# Supported feature extraction modes and their output dimensions.
# "gap"         : all layers → global average pool → 2048-d  (original, GAP baseline)
# "layer3_2x2"  : stop at layer3 → 2×2 spatial pool → 4096-d (preserves spatial structure)
# "layer3_gap"  : stop at layer3 → global average pool → 1024-d
_LAYER_DIMS = {
    "gap":        2048,
    "layer3_2x2": 4096,
    "layer3_gap": 1024,
    "layer1_2":   None,   # returns (B, 512, 28, 28) spatial map — Branch A input
}


class ResNet50FeatureExtractor(nn.Module):
    """Frozen ResNet-50 feature extractor with configurable extraction point.

    Parameters
    ----------
    pretrained : bool
        Use ImageNet-pretrained weights (default True).
    feature_layer : str
        Where to extract features from.  One of:
          ``"gap"``        — full network, global average pool → 2048-d  (default)
          ``"layer3_2x2"`` — stop at layer3, 2×2 spatial pool → 4096-d
          ``"layer3_gap"`` — stop at layer3, global average pool → 1024-d

    Rationale for ``layer3_2x2``
    ------------------------------
    ``"gap"`` collapses all spatial information into a single vector by
    averaging activations across the entire feature map.  This works well for
    scene-level domain shift (Branch A VAE) but destroys the spatial layout
    that distinguishes a person silhouette from a motorcycle or car hood crop.

    GAP baseline result (AUROC=0.541) documented this failure: in 2048-d
    GAP space, correct person crops and wrong-class detections (motorcycles,
    cars, poles) are nearly indistinguishable.

    ``"layer3_2x2"`` retains a 2×2 spatial grid over the 14×14×1024 layer3
    output for 224×224 crops, giving 4096-d features that encode *where*
    specific textures appear in the crop — sufficient to separate
    head/torso/legs patterns from non-person structures.
    """

    def __init__(self, pretrained: bool = True, feature_layer: str = "gap"):
        super().__init__()
        if feature_layer not in _LAYER_DIMS:
            raise ValueError(
                f"Unknown feature_layer '{feature_layer}'. "
                f"Choose from: {list(_LAYER_DIMS)}"
            )
        self.feature_layer = feature_layer
        self._feature_dim  = _LAYER_DIMS[feature_layer]

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base_model = resnet50(weights=weights)

        self.conv1   = base_model.conv1
        self.bn1     = base_model.bn1
        self.relu    = base_model.relu
        self.maxpool = base_model.maxpool
        self.layer1  = base_model.layer1
        self.layer2  = base_model.layer2
        self.layer3  = base_model.layer3
        self.layer4  = base_model.layer4
        self.avgpool = base_model.avgpool

        # Freeze all backbone parameters
        for param in self.parameters():
            param.requires_grad = False

        self.eval()

    @property
    def feature_dim(self) -> int:
        """Output feature dimensionality for the chosen extraction mode.
        Returns None for 'layer1_2' since the output is a 4-D spatial tensor."""
        return self._feature_dim

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.  Returns (B, feature_dim) tensor."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)   # (B, 512, 28, 28) for 224×224 input

        if self.feature_layer == "layer1_2":
            # Return full spatial map — used as Branch A VAE input
            return x          # shape: (B, 512, 28, 28)

        x = self.layer3(x)   # (B, 1024, 14, 14) for 224×224 input

        if self.feature_layer == "layer3_2x2":
            # 2×2 spatial pool → (B, 1024, 2, 2) → flatten → (B, 4096)
            x = F.adaptive_avg_pool2d(x, (2, 2))
            return torch.flatten(x, 1)

        if self.feature_layer == "layer3_gap":
            # Global pool → (B, 1024)
            x = F.adaptive_avg_pool2d(x, (1, 1))
            return torch.flatten(x, 1)

        # Default: "gap" — continue through layer4 + avgpool → (B, 2048)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)
