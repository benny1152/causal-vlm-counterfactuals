"""Sanity-check script saving a 4x4 grid of 224x224 scenes with bboxes and 64x64 crops."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES, ObjectCropDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify ObjectCropDataset crops and masks.")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=Path("data/processed/trainA_index.json"),
        help="Path to preprocessed split index JSON.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Root directory for processed images (defaults to index parent).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crop_check.png"),
        help="Output path for the 4x4 verification grid.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample selection.",
    )
    return parser.parse_args()


def tensor_to_uint8(tensor) -> np.ndarray:
    arr = tensor.permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return (arr * 255.0).astype(np.uint8)


def main() -> None:
    args = parse_args()
    dataset = ObjectCropDataset(args.index_path, args.processed_dir)
    if len(dataset) == 0:
        raise ValueError(f"No samples found in {args.index_path}")

    rng = random.Random(args.seed)
    count = min(16, len(dataset))
    indices = rng.sample(range(len(dataset)), count)

    fig, axes = plt.subplots(4, 4, figsize=(16, 10))
    for cell_idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if cell_idx >= count:
            continue

        crop_t, context_t, mask_t, labels = dataset[indices[cell_idx]]
        context_np = tensor_to_uint8(context_t)
        crop_pil = Image.fromarray(tensor_to_uint8(crop_t)).resize(
            (224, 224),
            Image.Resampling.NEAREST,
        )
        combined = np.concatenate([context_np, np.asarray(crop_pil)], axis=1)
        ax.imshow(combined)

        ys, xs = np.where(mask_t[0].numpy() > 0.5)
        if len(xs) > 0 and len(ys) > 0:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1 + 1,
                y2 - y1 + 1,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)

        color = COLORS[labels["color"]]
        shape = SHAPES[labels["shape"]]
        material = MATERIALS[labels["material"]]
        ax.set_title(f"{color} {shape} ({material})", fontsize=10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
