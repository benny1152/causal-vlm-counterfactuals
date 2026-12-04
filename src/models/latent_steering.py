"""Latent space steering (naive vs. causal whitened/orthogonalized) for counterfactual edits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import functional as TF

from src.data.clevr_dataset import (
    COLOR_TO_ID,
    COLORS,
    MATERIAL_TO_ID,
    MATERIALS,
    SHAPE_TO_ID,
    SHAPES,
    ObjectCropDataset,
)
from src.models.object_vae import ObjectSlotBVAE
from src.models.scene_blender import SceneCompositorUNet, paste_crop_into_scene

ATTR_CLASSES = {
    "color": COLORS,
    "shape": SHAPES,
    "material": MATERIALS,
}
ATTR_TO_ID = {
    "color": COLOR_TO_ID,
    "shape": SHAPE_TO_ID,
    "material": MATERIAL_TO_ID,
}


@torch.no_grad()
def extract_latents_and_labels(
    vae: ObjectSlotBVAE,
    index_path: str | Path,
    device: torch.device,
    batch_size: int = 256,
    max_samples: int | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Encode object crops from index_path into latent mu matrix Z and label arrays."""
    dataset: ObjectCropDataset | Subset = ObjectCropDataset(index_path)
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    vae.eval()

    latents: list[np.ndarray] = []
    labels: dict[str, list[np.ndarray]] = {attr: [] for attr in ATTR_CLASSES}

    for crops, _, _, batch_labels in loader:
        mu = vae.encode(crops.to(device)).cpu().numpy()
        latents.append(mu)
        for attr in ATTR_CLASSES:
            labels[attr].append(batch_labels[attr].numpy())

    z_mat = np.concatenate(latents, axis=0).astype(np.float64)
    label_arrays = {attr: np.concatenate(vals, axis=0) for attr, vals in labels.items()}
    return z_mat, label_arrays


def fit_steering_vectors(
    z_mat: np.ndarray,
    labels: dict[str, np.ndarray],
    ridge: float = 1e-3,
    target_quantile: float = 0.95,
) -> tuple[
    dict[str, dict[str, list[torch.Tensor]]],
    dict[str, dict[str, list[float]]],
]:
    """Compute naive and causal (whitened + Gram-Schmidt) steering vectors per attribute."""
    n_samples, latent_dim = z_mat.shape
    z_mean = z_mat.mean(axis=0)
    z_centered = z_mat - z_mean
    cov_z = np.cov(z_centered, rowvar=False) + ridge * np.eye(latent_dim)
    inv_cov_z = np.linalg.inv(cov_z)

    naive_dirs: dict[str, list[torch.Tensor]] = {}
    whiten_raw: dict[str, list[np.ndarray]] = {}
    target_coords: dict[str, dict[str, list[float]]] = {"naive": {}, "causal": {}}

    for attr, classes in ATTR_CLASSES.items():
        naive_dirs[attr] = []
        whiten_raw[attr] = []
        target_coords["naive"][attr] = []
        y_attr = labels[attr]

        for cls_idx in range(len(classes)):
            pos_mask = y_attr == cls_idx
            neg_mask = ~pos_mask

            if pos_mask.any() and neg_mask.any():
                d_naive = z_mat[pos_mask].mean(axis=0) - z_mat[neg_mask].mean(axis=0)
            else:
                d_naive = np.zeros(latent_dim, dtype=np.float64)
            u_naive = d_naive / (np.linalg.norm(d_naive) + 1e-8)
            naive_dirs[attr].append(torch.tensor(u_naive, dtype=torch.float32))
            coord_naive = (
                float(np.quantile(z_mat[pos_mask] @ u_naive, target_quantile))
                if pos_mask.any()
                else 0.0
            )
            target_coords["naive"][attr].append(coord_naive)

            y_bin = pos_mask.astype(np.float64)
            y_centered = y_bin - y_bin.mean()
            cov_zy = (z_centered.T @ y_centered) / max(1, n_samples - 1)
            w_whiten = inv_cov_z @ cov_zy
            whiten_raw[attr].append(w_whiten)

    causal_dirs: dict[str, list[torch.Tensor]] = {}
    for attr, classes in ATTR_CLASSES.items():
        other_vecs = [
            vec
            for other_attr, vecs in whiten_raw.items()
            if other_attr != attr
            for vec in vecs
        ]
        basis_mat = np.column_stack(other_vecs)
        u_svd, s_vals, _ = np.linalg.svd(basis_mat, full_matrices=False)
        keep = s_vals > (1e-6 * s_vals[0] if s_vals.size > 0 else 0.0)
        q_other = u_svd[:, keep]

        causal_dirs[attr] = []
        target_coords["causal"][attr] = []
        y_attr = labels[attr]
        for cls_idx in range(len(classes)):
            pos_mask = y_attr == cls_idx
            w_raw = whiten_raw[attr][cls_idx]
            w_orth = w_raw - q_other @ (q_other.T @ w_raw)
            u_causal = w_orth / (np.linalg.norm(w_orth) + 1e-8)
            causal_dirs[attr].append(torch.tensor(u_causal, dtype=torch.float32))
            coord_causal = (
                float(np.quantile(z_mat[pos_mask] @ u_causal, target_quantile))
                if pos_mask.any()
                else 0.0
            )
            target_coords["causal"][attr].append(coord_causal)

    return {"naive": naive_dirs, "causal": causal_dirs}, target_coords


class LatentSteerer:
    """Applies naive or causal latent steering and blends counterfactuals into scenes."""

    def __init__(
        self,
        vae: ObjectSlotBVAE,
        blender: SceneCompositorUNet,
        directions: dict[str, dict[str, list[torch.Tensor]]],
        target_coords: dict[str, dict[str, list[float]]],
        device: torch.device,
    ) -> None:
        self.vae = vae.to(device).eval()
        self.blender = blender.to(device).eval()
        self.directions = {
            mode: {
                attr: [v.to(device) for v in vecs]
                for attr, vecs in attr_map.items()
            }
            for mode, attr_map in directions.items()
        }
        self.target_coords = target_coords
        self.device = device

    @classmethod
    def from_checkpoints(
        cls,
        vae_ckpt: str | Path,
        blender_ckpt: str | Path,
        train_index_path: str | Path | None = None,
        steering_ckpt: str | Path | None = None,
        device: torch.device | None = None,
        max_fit_samples: int | None = None,
    ) -> LatentSteerer:
        if device is None:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        v_ckpt = torch.load(vae_ckpt, map_location=device, weights_only=True)
        vae = ObjectSlotBVAE(
            latent_dim=v_ckpt.get("latent_dim", 32),
            beta=v_ckpt.get("beta", 4.0),
        ).to(device)
        vae.load_state_dict(v_ckpt["model_state_dict"])

        b_ckpt = torch.load(blender_ckpt, map_location=device, weights_only=True)
        blender = SceneCompositorUNet(
            base_channels=b_ckpt.get("base_channels", 32),
            dilation_kernel=b_ckpt.get("dilation_kernel", 25),
        ).to(device)
        blender.load_state_dict(b_ckpt["model_state_dict"])

        if steering_ckpt is not None and Path(steering_ckpt).exists():
            s_ckpt = torch.load(steering_ckpt, map_location="cpu", weights_only=True)
            directions = s_ckpt["directions"]
            target_coords = s_ckpt["target_coords"]
        else:
            if train_index_path is None:
                raise ValueError("train_index_path is required when steering_ckpt is missing.")
            z_mat, labels = extract_latents_and_labels(
                vae,
                train_index_path,
                device,
                max_samples=max_fit_samples,
            )
            directions, target_coords = fit_steering_vectors(z_mat, labels)
            if steering_ckpt is not None:
                Path(steering_ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"directions": directions, "target_coords": target_coords},
                    steering_ckpt,
                )

        return cls(vae, blender, directions, target_coords, device)

    @torch.no_grad()
    def generate_counterfactual_trajectory(
        self,
        scene_img: Image.Image | torch.Tensor,
        bbox: tuple[int, int, int, int] | list[int],
        mask: torch.Tensor | None,
        target_attr: str,
        target_class: str | int,
        mode: str = "causal",
        alphas: np.ndarray | list[float] | None = None,
        step_scale: float = 2.5,
    ) -> dict[str, object]:
        """Steer an object crop along naive or causal directions across alpha values."""
        if alphas is None:
            alphas = np.linspace(0.0, 1.0, 9)

        if isinstance(scene_img, Image.Image):
            scene_pil = scene_img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            scene_t = TF.to_tensor(scene_pil).unsqueeze(0).to(self.device)
        else:
            scene_t = scene_img.to(self.device)
            if scene_t.dim() == 3:
                scene_t = scene_t.unsqueeze(0)
            scene_pil = TF.to_pil_image(scene_t[0].cpu().clamp(0.0, 1.0))

        x1, y1, x2, y2 = [int(v) for v in bbox]
        if mask is None:
            mask_t = torch.zeros((1, 1, 224, 224), dtype=torch.float32, device=self.device)
            mask_t[:, :, y1:y2, x1:x2] = 1.0
        else:
            mask_t = mask.to(self.device)
            if mask_t.dim() == 3:
                mask_t = mask_t.unsqueeze(0)

        crop_pil = scene_pil.crop((x1, y1, x2, y2)).resize((64, 64), Image.Resampling.BICUBIC)
        crop_t = TF.to_tensor(crop_pil).unsqueeze(0).to(self.device)
        z_orig = self.vae.encode(crop_t)[0]

        cls_id = (
            ATTR_TO_ID[target_attr][target_class]
            if isinstance(target_class, str)
            else int(target_class)
        )
        u = self.directions[mode][target_attr][cls_id]
        target_coord = self.target_coords[mode][target_attr][cls_id]
        delta = step_scale * (target_coord - torch.dot(z_orig, u))

        alpha_list = [float(a) for a in alphas]
        z_batch = torch.stack([z_orig + a * delta * u for a in alpha_list], dim=0)
        crops_batch = self.vae.decode(z_batch)

        scenes_rep = scene_t.repeat(len(alpha_list), 1, 1, 1)
        masks_rep = mask_t.repeat(len(alpha_list), 1, 1, 1)
        pasted_batch = paste_crop_into_scene(scenes_rep, crops_batch, masks_rep)
        composited_batch, _ = self.blender(pasted_batch, masks_rep)

        return {
            "alphas": alpha_list,
            "latents": z_batch.cpu(),
            "crops": crops_batch.cpu(),
            "scenes": composited_batch.cpu(),
        }
