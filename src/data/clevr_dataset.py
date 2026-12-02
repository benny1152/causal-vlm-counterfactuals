"""PyTorch Dataset for CLEVR-CoGenT object crops and masked scene contexts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

COLORS = (
    "blue",
    "brown",
    "cyan",
    "gray",
    "green",
    "purple",
    "red",
    "yellow",
)
SHAPES = ("cube", "cylinder", "sphere")
MATERIALS = ("metal", "rubber")

COLOR_TO_ID = {name: idx for idx, name in enumerate(COLORS)}
SHAPE_TO_ID = {name: idx for idx, name in enumerate(SHAPES)}
MATERIAL_TO_ID = {name: idx for idx, name in enumerate(MATERIALS)}


class ObjectCropDataset(Dataset):
    """Dataset returning 64x64 object crops, 224x224 context, mask, and labels."""

    def __init__(
        self,
        index_path: str | Path,
        processed_dir: str | Path | None = None,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else self.index_path.parent
        )
        self.transform = transform

        with open(self.index_path, "r") as f:
            scenes = json.load(f)

        self.samples: list[dict] = []
        for scene in scenes:
            image_path = scene["image_path"]
            for obj in scene["objects"]:
                self.samples.append(
                    {
                        "image_path": image_path,
                        "bbox": obj["bbox"],
                        "color": obj["color"],
                        "shape": obj["shape"],
                        "material": obj["material"],
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
        sample = self.samples[idx]
        img_path = self.processed_dir / sample["image_path"]
        with Image.open(img_path) as img:
            context_img = img.convert("RGB")

        x1, y1, x2, y2 = sample["bbox"]
        crop_img = context_img.crop((x1, y1, x2, y2)).resize(
            (64, 64),
            Image.Resampling.BICUBIC,
        )

        to_tensor = self.transform if self.transform is not None else TF.to_tensor
        crop_64x64 = to_tensor(crop_img)
        context_224x224 = to_tensor(context_img)

        binary_mask_224x224 = torch.zeros((1, 224, 224), dtype=torch.float32)
        binary_mask_224x224[:, y1:y2, x1:x2] = 1.0

        labels_dict = {
            "color": COLOR_TO_ID[sample["color"]],
            "shape": SHAPE_TO_ID[sample["shape"]],
            "material": MATERIAL_TO_ID[sample["material"]],
        }
        return crop_64x64, context_224x224, binary_mask_224x224, labels_dict
