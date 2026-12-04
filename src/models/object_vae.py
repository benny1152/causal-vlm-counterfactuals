"""Convolutional beta-VAE for 64x64 object crops with linear attribute heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES


def sobel_edge_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute depthwise Sobel gradient L1 loss, optionally restricted to mask."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    gx_pred = F.conv2d(pred, kx, padding=1, groups=3)
    gy_pred = F.conv2d(pred, ky, padding=1, groups=3)
    gx_tgt = F.conv2d(target, kx, padding=1, groups=3)
    gy_tgt = F.conv2d(target, ky, padding=1, groups=3)
    diff = (gx_pred - gx_tgt).abs() + (gy_pred - gy_tgt).abs()

    if mask is not None:
        return (diff * mask).sum() / (mask.sum() * 3.0 + 1e-6)
    return diff.mean()


class ObjectSlotBVAE(nn.Module):
    """Beta-VAE with auxiliary linear classification heads on latent mu."""

    def __init__(self, latent_dim: int = 32, beta: float = 4.0) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        self.color_head = nn.Linear(latent_dim, len(COLORS))
        self.shape_head = nn.Linear(latent_dim, len(SHAPES))
        self.material_head = nn.Linear(latent_dim, len(MATERIALS))

    def encode_params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_params(x)
        return mu

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 256, 4, 4)
        return self.decoder(h)

    def classify_latents(self, mu: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "color": self.color_head(mu),
            "shape": self.shape_head(mu),
            "material": self.material_head(mu),
        }

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        mu, logvar = self.encode_params(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        logits = self.classify_latents(mu)
        return recon, mu, logvar, logits

    def compute_loss(
        self,
        x: torch.Tensor,
        labels: dict[str, torch.Tensor],
        aux_weight: float = 0.2,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        recon, mu, logvar, logits = self.forward(x)

        edge_l1 = sobel_edge_l1(recon, x)
        recon_loss = F.l1_loss(recon, x) + 0.5 * F.mse_loss(recon, x) + 0.25 * edge_l1
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_per_dim.sum(dim=1).mean() / x[0].numel()

        ce_color = F.cross_entropy(logits["color"], labels["color"])
        ce_shape = F.cross_entropy(logits["shape"], labels["shape"])
        ce_material = F.cross_entropy(logits["material"], labels["material"])
        aux_loss = (ce_color + ce_shape + ce_material) / 3.0

        total_loss = recon_loss + self.beta * kl_loss + aux_weight * aux_loss
        metrics = {
            "loss": float(total_loss.item()),
            "recon": float(recon_loss.item()),
            "kl": float(kl_loss.item()),
            "aux": float(aux_loss.item()),
        }
        return total_loss, metrics
