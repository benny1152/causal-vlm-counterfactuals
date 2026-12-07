"""Dual-branch ResNet18 attribute oracle (RGB for color, grayscale for shape/material)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES


def _make_backbone(pretrained: bool) -> tuple[nn.Module, int]:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    backbone = resnet18(weights=weights)
    feat_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, feat_dim


class AttributeOracle(nn.Module):
    """Dual-branch ResNet18: RGB branch for color, grayscale branch for shape/material."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.color_backbone, feat_dim = _make_backbone(pretrained)
        self.geo_backbone, _ = _make_backbone(pretrained)

        self.color_head = nn.Linear(feat_dim, len(COLORS))
        self.shape_head = nn.Linear(feat_dim, len(SHAPES))
        self.material_head = nn.Linear(feat_dim, len(MATERIALS))

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _to_grayscale_3ch(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        return gray.repeat(1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb_norm = (x - self.mean) / self.std
        gray_norm = (self._to_grayscale_3ch(x) - self.mean) / self.std

        color_feats = self.color_backbone(rgb_norm)
        geo_feats = self.geo_backbone(gray_norm)
        return {
            "color": self.color_head(color_feats),
            "shape": self.shape_head(geo_feats),
            "material": self.material_head(geo_feats),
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
    """Load a trained dual-branch AttributeOracle checkpoint onto the target device."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    oracle = AttributeOracle(pretrained=False).to(device)
    oracle.load_state_dict(ckpt["model_state_dict"])
    oracle.eval()
    return oracle
