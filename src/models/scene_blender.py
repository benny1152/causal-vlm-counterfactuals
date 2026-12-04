"""Lightweight U-Net for seamless local blending of edited object crops."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.object_vae import sobel_edge_l1


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(),
    )


def mask_to_bboxes(mask: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) bounding boxes from a (B, 1, H, W) binary mask."""
    active = mask[:, 0] > 0.5
    active_x = active.any(dim=1).cpu().numpy()
    active_y = active.any(dim=2).cpu().numpy()

    bboxes = []
    for b in range(mask.shape[0]):
        xs = np.flatnonzero(active_x[b])
        ys = np.flatnonzero(active_y[b])
        if xs.size == 0 or ys.size == 0:
            bboxes.append((0, 0, 1, 1))
            continue
        bboxes.append((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    return bboxes


def paste_crop_into_scene(
    scene: torch.Tensor,
    crop: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Paste (B, 3, 64, 64) object crops into (B, 3, H, W) scenes at mask bboxes."""
    out = scene.clone()
    bboxes = mask_to_bboxes(mask)
    for b, (x1, y1, x2, y2) in enumerate(bboxes):
        h = max(1, y2 - y1)
        w = max(1, x2 - x1)
        resized = F.interpolate(
            crop[b : b + 1],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        out[b, :, y1:y2, x1:x2] = resized[0]
    return out


def make_jittered_composite(
    scene: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Create self-supervised training input by jittering the GT object crop."""
    pasted = scene.clone()
    bboxes = mask_to_bboxes(mask)
    batch_size, _, height, width = scene.shape
    gains = torch.empty((batch_size, 3, 1, 1), device=scene.device).uniform_(0.85, 1.15)
    biases = torch.empty((batch_size, 3, 1, 1), device=scene.device).uniform_(-0.08, 0.08)

    for b, (x1, y1, x2, y2) in enumerate(bboxes):
        crop = scene[b : b + 1, :, y1:y2, x1:x2]
        scale = random.uniform(0.90, 1.10)
        ch = max(4, int(round((y2 - y1) * scale)))
        cw = max(4, int(round((x2 - x1) * scale)))
        jittered = F.interpolate(crop, size=(ch, cw), mode="bilinear", align_corners=False)
        jittered = torch.clamp(jittered * gains[b : b + 1] + biases[b : b + 1], 0.0, 1.0)

        dx = random.randint(-3, 3)
        dy = random.randint(-3, 3)
        nx1 = max(0, min(width - 1, x1 + dx))
        ny1 = max(0, min(height - 1, y1 + dy))
        nx2 = max(nx1 + 1, min(width, nx1 + cw))
        ny2 = max(ny1 + 1, min(height, ny1 + ch))

        resized_fit = F.interpolate(
            jittered,
            size=(ny2 - ny1, nx2 - nx1),
            mode="bilinear",
            align_corners=False,
        )
        pasted[b, :, ny1:ny2, nx1:nx2] = resized_fit[0]
    return pasted


class SceneCompositorUNet(nn.Module):
    """4-channel U-Net predicting a residual blend restricted to a dilated mask."""

    def __init__(self, base_channels: int = 32, dilation_kernel: int = 25) -> None:
        super().__init__()
        self.dilation_kernel = dilation_kernel
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )

        self.enc1 = _conv_block(4, c1)
        self.enc2 = _conv_block(c1, c2)
        self.enc3 = _conv_block(c2, c3)
        self.bottleneck = _conv_block(c3, c4)

        self.up3 = _conv_block(c4 + c3, c3)
        self.up2 = _conv_block(c3 + c2, c2)
        self.up1 = _conv_block(c2 + c1, c1)

        self.head = nn.Conv2d(c1, 3, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def dilate_mask(self, mask: torch.Tensor) -> torch.Tensor:
        pad = self.dilation_kernel // 2
        return F.max_pool2d(mask, kernel_size=self.dilation_kernel, stride=1, padding=pad)

    def forward(
        self,
        pasted_scene: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([pasted_scene, mask], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.up3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.up2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.up1(torch.cat([d1, e1], dim=1))

        residual = self.head(d1)
        dilated_mask = self.dilate_mask(mask)
        composited = torch.clamp(pasted_scene + residual * dilated_mask, 0.0, 1.0)
        return composited, dilated_mask

    def compute_loss(
        self,
        pasted_scene: torch.Tensor,
        mask: torch.Tensor,
        target_scene: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        composited, dilated_mask = self.forward(pasted_scene, mask)
        diff = torch.abs(composited - target_scene) * dilated_mask
        denom = dilated_mask.sum() * 3.0 + 1e-6
        l1_loss = diff.sum() / denom
        edge_l1 = sobel_edge_l1(composited, target_scene, dilated_mask)
        total_loss = l1_loss + 0.25 * edge_l1
        return total_loss, {"l1": float(l1_loss.item()), "edge_l1": float(edge_l1.item())}
