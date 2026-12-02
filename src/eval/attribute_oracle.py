"""Multi-head ResNet18 attribute oracle for evaluating object color, shape, and material."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES


class AttributeOracle(nn.Module):
    """ResNet18 multi-head classifier for 64x64 CLEVR object crops."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.color_head = nn.Linear(feat_dim, len(COLORS))
        self.shape_head = nn.Linear(feat_dim, len(SHAPES))
        self.material_head = nn.Linear(feat_dim, len(MATERIALS))

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        normed = (x - self.mean) / self.std
        feats = self.backbone(normed)
        return {
            "color": self.color_head(feats),
            "shape": self.shape_head(feats),
            "material": self.material_head(feats),
        }

    def compute_loss(
        self,
        x: torch.Tensor,
        labels: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = self.forward(x)
        ce_color = F.cross_entropy(logits["color"], labels["color"])
        ce_shape = F.cross_entropy(logits["shape"], labels["shape"])
        ce_material = F.cross_entropy(logits["material"], labels["material"])
        loss = (ce_color + ce_shape + ce_material) / 3.0
        metrics = {
            "loss": float(loss.item()),
            "color_loss": float(ce_color.item()),
            "shape_loss": float(ce_shape.item()),
            "material_loss": float(ce_material.item()),
        }
        return loss, metrics


def load_oracle(checkpoint_path: str | Path, device: torch.device) -> AttributeOracle:
    """Load a trained AttributeOracle checkpoint onto the target device."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    oracle = AttributeOracle(pretrained=False).to(device)
    oracle.load_state_dict(ckpt["model_state_dict"])
    oracle.eval()
    return oracle
