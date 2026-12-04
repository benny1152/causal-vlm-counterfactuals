"""Image-space 2D object editing: shadow-aware Telea inpainting, multi-object compositing, and insertion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.data.clevr_dataset import COLOR_TO_ID, MATERIAL_TO_ID, SHAPE_TO_ID
from src.models.latent_steering import extract_latents_and_labels
from src.models.object_vae import ObjectSlotBVAE
from src.models.scene_blender import SceneCompositorUNet, paste_crop_into_scene


def _to_rgb_pil(scene_img: Image.Image | torch.Tensor) -> Image.Image:
    if isinstance(scene_img, Image.Image):
        return scene_img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    t = scene_img[0] if scene_img.dim() == 4 else scene_img
    return TF.to_pil_image(t.detach().cpu().clamp(0.0, 1.0))


def _to_crop_tensor(crop: Image.Image | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(crop, Image.Image):
        pil_64 = crop.convert("RGB").resize((64, 64), Image.Resampling.BICUBIC)
        return TF.to_tensor(pil_64).unsqueeze(0).to(device)
    t = crop.to(device)
    return t.unsqueeze(0) if t.dim() == 3 else t


def build_shadow_inpaint_mask(
    bboxes: list[list[int] | tuple[int, int, int, int]],
    size: int = 224,
) -> np.ndarray:
    """Build an asymmetric inpaint mask covering objects and their cast ground shadows."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for bbox in bboxes:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        mx1 = max(0, x1 - 14)
        my1 = max(0, y1 - 6)
        mx2 = min(size, x2 + 16)
        my2 = min(size, y2 + 16)
        mask[my1:my2, mx1:mx2] = 255

        cx = (x1 + x2) // 2
        rx = max(10, int((x2 - x1) * 0.75))
        ry = max(6, int((y2 - y1) * 0.30))
        cy = min(size - 1, y2 + 4)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    kernel = np.ones((7, 7), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


@torch.no_grad()
def move_object(
    scene_img: Image.Image | torch.Tensor,
    bbox: list[int] | tuple[int, int, int, int],
    edited_crop: Image.Image | torch.Tensor,
    dx: int,
    dy: int,
    blender: SceneCompositorUNet,
    device: torch.device | None = None,
) -> tuple[Image.Image, list[int]]:
    """Inpaint original object + cast shadow via Telea, paste edited_crop at shifted bbox, and blend."""
    target_dev = device if device is not None else next(blender.parameters()).device
    scene_pil = _to_rgb_pil(scene_img)
    rgb_np = np.asarray(scene_pil, dtype=np.uint8)

    x1, y1, x2, y2 = [int(v) for v in bbox]
    inpaint_mask = build_shadow_inpaint_mask([[x1, y1, x2, y2]])
    inpainted_np = cv2.inpaint(rgb_np, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    w = max(2, x2 - x1)
    h = max(2, y2 - y1)
    nx1 = max(0, min(224 - w, x1 + int(dx)))
    ny1 = max(0, min(224 - h, y1 + int(dy)))
    nx2 = min(224, nx1 + w)
    ny2 = min(224, ny1 + h)
    new_bbox = [nx1, ny1, nx2, ny2]

    crop_t = _to_crop_tensor(edited_crop, target_dev)
    scene_t = TF.to_tensor(Image.fromarray(inpainted_np)).unsqueeze(0).to(target_dev)
    new_mask = torch.zeros((1, 1, 224, 224), dtype=torch.float32, device=target_dev)
    new_mask[:, :, ny1:ny2, nx1:nx2] = 1.0

    pasted = paste_crop_into_scene(scene_t, crop_t, new_mask)
    blender.eval()
    composited, _ = blender(pasted, new_mask)
    out_pil = TF.to_pil_image(composited[0].cpu().clamp(0.0, 1.0))
    return out_pil, new_bbox


@torch.no_grad()
def composite_scene_graph(
    base_img: Image.Image,
    objects: list[dict],
    blender: SceneCompositorUNet,
    device: torch.device,
) -> Image.Image:
    """Render a persistent multi-object scene graph with shadow inpainting and depth layering."""
    rgb_np = np.asarray(_to_rgb_pil(base_img), dtype=np.uint8)

    moved_orig_bboxes = [
        obj["orig_bbox"]
        for obj in objects
        if not obj.get("is_inserted", False)
        and (obj.get("dx", 0) != 0 or obj.get("dy", 0) != 0)
    ]
    if moved_orig_bboxes:
        inpaint_mask = build_shadow_inpaint_mask(moved_orig_bboxes)
        rgb_np = cv2.inpaint(rgb_np, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    active_objs = [
        obj
        for obj in objects
        if obj.get("modified", False) or obj.get("is_inserted", False)
    ]
    active_objs.sort(key=lambda o: o["cur_bbox"][3])

    blender.eval()
    for obj in active_objs:
        crop_t = _to_crop_tensor(obj["crop_t"], device)
        bbox = [int(v) for v in obj["cur_bbox"]]
        scene_t = TF.to_tensor(Image.fromarray(rgb_np)).unsqueeze(0).to(device)
        mask_t = torch.zeros((1, 1, 224, 224), dtype=torch.float32, device=device)
        x1, y1, x2, y2 = bbox
        mask_t[:, :, y1:y2, x1:x2] = 1.0

        pasted = paste_crop_into_scene(scene_t, crop_t, mask_t)
        composited, _ = blender(pasted, mask_t)
        rgb_np = np.asarray(TF.to_pil_image(composited[0].cpu().clamp(0.0, 1.0)), dtype=np.uint8)

    return Image.fromarray(rgb_np)


def estimate_clevr_bbox_size(click_y: float) -> tuple[int, int]:
    """Estimate (width, height) in 224x224 space linearly from vertical click_y."""
    t = max(0.0, min(1.0, (float(click_y) - 40.0) / (224.0 - 40.0)))
    width = int(round(20.0 + t * 34.0))
    height = int(round(width * 1.35))
    return max(16, width), max(20, height)


def build_combo_prototypes(
    vae: ObjectSlotBVAE,
    index_paths: list[Path],
    device: torch.device,
    max_per_split: int = 10000,
) -> dict[tuple[int, int, int], torch.Tensor]:
    """Compute mean latent prototypes for each (color, shape, material) combination."""
    z_parts, c_parts, s_parts, m_parts = [], [], [], []
    for path in index_paths:
        if not path.exists():
            continue
        z_mat, lbls = extract_latents_and_labels(vae, path, device, max_samples=max_per_split)
        z_parts.append(z_mat)
        c_parts.append(lbls["color"])
        s_parts.append(lbls["shape"])
        m_parts.append(lbls["material"])

    z_all = np.concatenate(z_parts, axis=0)
    c_all = np.concatenate(c_parts, axis=0)
    s_all = np.concatenate(s_parts, axis=0)
    m_all = np.concatenate(m_parts, axis=0)

    prototypes: dict[tuple[int, int, int], torch.Tensor] = {}
    global_mean = z_all.mean(axis=0)
    for c_id in range(len(COLOR_TO_ID)):
        for s_id in range(len(SHAPE_TO_ID)):
            for m_id in range(len(MATERIAL_TO_ID)):
                mask = (c_all == c_id) & (s_all == s_id) & (m_all == m_id)
                if mask.any():
                    proto = z_all[mask].mean(axis=0)
                else:
                    proto = (
                        z_all[c_all == c_id].mean(axis=0)
                        + z_all[s_all == s_id].mean(axis=0)
                        + z_all[m_all == m_id].mean(axis=0)
                        - 2.0 * global_mean
                    )
                prototypes[(c_id, s_id, m_id)] = torch.tensor(proto, dtype=torch.float32)
    return prototypes


@torch.no_grad()
def insert_object(
    scene_img: Image.Image | torch.Tensor,
    click_x: int | float,
    click_y: int | float,
    color: str | int,
    shape: str | int,
    material: str | int,
    vae: ObjectSlotBVAE,
    blender: SceneCompositorUNet,
    prototypes: dict[tuple[int, int, int], torch.Tensor],
    device: torch.device | None = None,
) -> tuple[Image.Image, list[int], torch.Tensor]:
    """Decode a (color, shape, material) prototype, size by click_y, paste, and blend."""
    target_dev = device if device is not None else next(vae.parameters()).device
    c_id = COLOR_TO_ID[color] if isinstance(color, str) else int(color)
    s_id = SHAPE_TO_ID[shape] if isinstance(shape, str) else int(shape)
    m_id = MATERIAL_TO_ID[material] if isinstance(material, str) else int(material)

    z_proto = prototypes[(c_id, s_id, m_id)].to(target_dev).unsqueeze(0)
    vae.eval()
    crop_t = vae.decode(z_proto)

    box_w, box_h = estimate_clevr_bbox_size(click_y)
    cx, cy = int(round(click_x)), int(round(click_y))
    x1 = max(0, min(224 - box_w, cx - box_w // 2))
    y1 = max(0, min(224 - box_h, cy - box_h // 2))
    x2 = min(224, x1 + box_w)
    y2 = min(224, y1 + box_h)

    scene_pil = _to_rgb_pil(scene_img)
    scene_t = TF.to_tensor(scene_pil).unsqueeze(0).to(target_dev)
    mask_t = torch.zeros((1, 1, 224, 224), dtype=torch.float32, device=target_dev)
    mask_t[:, :, y1:y2, x1:x2] = 1.0

    pasted = paste_crop_into_scene(scene_t, crop_t, mask_t)
    blender.eval()
    composited, _ = blender(pasted, mask_t)
    out_pil = TF.to_pil_image(composited[0].cpu().clamp(0.0, 1.0))
    return out_pil, [x1, y1, x2, y2], crop_t[0].cpu()
