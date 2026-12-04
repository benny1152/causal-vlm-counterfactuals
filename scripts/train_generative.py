"""Train ObjectSlotBVAE and SceneCompositorUNet on CLEVR-CoGenT trainA."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.clevr_dataset import ObjectCropDataset
from src.models.object_vae import ObjectSlotBVAE
from src.models.scene_blender import (
    SceneCompositorUNet,
    make_jittered_composite,
    paste_crop_into_scene,
)
from src.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train generative VAE and scene blender.")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=Path("data/processed/trainA_index.json"),
        help="Path to trainA preprocessed index JSON.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count for both models (defaults: 15 VAE, 10 blender).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Optional cap on number of object samples for quick runs.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save recon_grid.png.",
    )
    parser.add_argument(
        "--skip-vae",
        action="store_true",
        help="Load existing checkpoints/object_vae.pt instead of retraining the VAE.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume VAE and blender training from existing checkpoints if present.",
    )
    parser.add_argument(
        "--no-aux-heads",
        action="store_true",
        help="Disable auxiliary attribute heads (aux_weight=0.0) for unsupervised beta-VAE.",
    )
    return parser.parse_args()


def train_vae(
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    checkpoint_path: Path,
    resume: bool = False,
    aux_weight: float = 0.2,
) -> ObjectSlotBVAE:
    model = ObjectSlotBVAE(latent_dim=32, beta=4.0).to(device)
    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[VAE] Resumed from {checkpoint_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        for crops, _, _, labels in tqdm(loader, desc=f"VAE Epoch {epoch}/{epochs}"):
            crops = crops.to(device)
            batch_labels = {k: v.to(device) for k, v in labels.items()}
            optimizer.zero_grad()
            loss, metrics = model.compute_loss(crops, batch_labels, aux_weight=aux_weight)
            loss.backward()
            optimizer.step()
            total_loss += metrics["loss"]
            total_recon += metrics["recon"]

        n_batches = max(1, len(loader))
        print(
            f"[VAE] Epoch {epoch}/{epochs} | "
            f"loss={total_loss / n_batches:.4f} recon={total_recon / n_batches:.4f}"
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "latent_dim": model.latent_dim,
                "beta": model.beta,
            },
            checkpoint_path,
        )
    return model


def train_blender(
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    checkpoint_path: Path,
    resume: bool = False,
) -> SceneCompositorUNet:
    model = SceneCompositorUNet(base_channels=32, dilation_kernel=25).to(device)
    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Blender] Resumed from {checkpoint_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total_l1 = 0.0
        for _, contexts, masks, _ in tqdm(loader, desc=f"Blender Epoch {epoch}/{epochs}"):
            contexts = contexts.to(device)
            masks = masks.to(device)
            pasted = make_jittered_composite(contexts, masks)

            optimizer.zero_grad()
            loss, metrics = model.compute_loss(pasted, masks, contexts)
            loss.backward()
            optimizer.step()
            total_l1 += metrics["l1"]

        n_batches = max(1, len(loader))
        avg_l1 = total_l1 / n_batches
        print(f"[Blender] Epoch {epoch}/{epochs} | l1={avg_l1:.4f}")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "base_channels": 32,
                "dilation_kernel": model.dilation_kernel,
                "epoch": epoch,
                "l1": avg_l1,
            },
            checkpoint_path,
        )
    return model


def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return (arr * 255.0).astype(np.uint8)


@torch.no_grad()
def save_recon_grid(
    vae: ObjectSlotBVAE,
    blender: SceneCompositorUNet,
    dataset: ObjectCropDataset | Subset,
    device: torch.device,
    output_path: Path,
    num_samples: int = 4,
) -> None:
    vae.eval()
    blender.eval()
    count = min(num_samples, len(dataset))
    fig, axes = plt.subplots(count, 4, figsize=(12, 3 * count))
    if count == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original Scene", "Original Crop", "VAE Recon Crop", "Composited Scene"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11)

    for row in range(count):
        crop, context, mask, _ = dataset[row]
        crop_b = crop.unsqueeze(0).to(device)
        context_b = context.unsqueeze(0).to(device)
        mask_b = mask.unsqueeze(0).to(device)

        mu = vae.encode(crop_b)
        recon_crop = vae.decode(mu)
        pasted = paste_crop_into_scene(context_b, recon_crop, mask_b)
        composited, _ = blender(pasted, mask_b)

        orig_crop_vis = Image.fromarray(_to_uint8(crop)).resize(
            (224, 224),
            Image.Resampling.NEAREST,
        )
        recon_crop_vis = Image.fromarray(_to_uint8(recon_crop[0])).resize(
            (224, 224),
            Image.Resampling.NEAREST,
        )

        panels = [
            _to_uint8(context),
            np.asarray(orig_crop_vis),
            np.asarray(recon_crop_vis),
            _to_uint8(composited[0]),
        ]
        for col, panel in enumerate(panels):
            axes[row, col].imshow(panel)
            axes[row, col].axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    dataset: ObjectCropDataset | Subset = ObjectCropDataset(args.index_path)
    if args.subset is not None:
        dataset = Subset(dataset, range(min(args.subset, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    vae_epochs = args.epochs if args.epochs is not None else 15
    blender_epochs = args.epochs if args.epochs is not None else 10

    vae_ckpt_path = args.checkpoint_dir / "object_vae.pt"
    if args.skip_vae:
        ckpt = torch.load(vae_ckpt_path, map_location=device, weights_only=True)
        vae = ObjectSlotBVAE(
            latent_dim=ckpt.get("latent_dim", 32),
            beta=ckpt.get("beta", 4.0),
        ).to(device)
        vae.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded VAE checkpoint from {vae_ckpt_path}")
    else:
        vae = train_vae(
            loader,
            device,
            vae_epochs,
            args.lr,
            vae_ckpt_path,
            resume=args.resume,
            aux_weight=0.0 if args.no_aux_heads else 0.2,
        )
    blender = train_blender(
        loader,
        device,
        blender_epochs,
        args.lr,
        args.checkpoint_dir / "scene_blender.pt",
        resume=args.resume,
    )
    save_recon_grid(
        vae,
        blender,
        dataset,
        device,
        args.output_dir / "recon_grid.png",
    )


if __name__ == "__main__":
    main()
