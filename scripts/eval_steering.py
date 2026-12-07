"""Evaluate naive vs. causal latent steering on Condition A cubes using AttributeOracle v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.data.clevr_dataset import COLOR_TO_ID, COLORS, SHAPES, ObjectCropDataset
from src.eval.attribute_oracle import load_oracle
from src.models.latent_steering import LatentSteerer
from src.utils import get_device

TARGET_COLORS = ("red", "cyan")
COND_A_CUBE_COLORS = ("gray", "blue", "brown", "yellow")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark naive vs. causal latent steering.")
    parser.add_argument(
        "--train-index",
        type=Path,
        default=Path("data/processed/trainA_index.json"),
        help="Path to trainA index JSON for fitting steering vectors.",
    )
    parser.add_argument(
        "--eval-index",
        type=Path,
        default=Path("data/processed/valA_index.json"),
        help="Path to valA index JSON for Condition A cube evaluation.",
    )
    parser.add_argument(
        "--vae-ckpt",
        type=Path,
        default=Path("checkpoints/object_vae.pt"),
        help="Path to trained ObjectSlotBVAE checkpoint.",
    )
    parser.add_argument(
        "--blender-ckpt",
        type=Path,
        default=Path("checkpoints/scene_blender.pt"),
        help="Path to trained SceneCompositorUNet checkpoint.",
    )
    parser.add_argument(
        "--oracle-ckpt",
        type=Path,
        default=Path("checkpoints/attribute_oracle_v2.pt"),
        help="Path to trained dual-branch AttributeOracle v2 checkpoint.",
    )
    parser.add_argument(
        "--steering-ckpt",
        type=Path,
        default=Path("checkpoints/steering_directions.pt"),
        help="Optional cache path for fitted steering directions.",
    )
    parser.add_argument(
        "--num-objects",
        type=int,
        default=200,
        help="Number of Condition A cubes to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for steering_benchmark_v2.json and naive_vs_causal_cubes.png.",
    )
    return parser.parse_args()


def select_cond_a_cubes(dataset: ObjectCropDataset, num_objects: int) -> list[int]:
    cube_indices = [
        idx
        for idx, sample in enumerate(dataset.samples)
        if sample["shape"] == "cube" and sample["color"] in COND_A_CUBE_COLORS
    ]
    if len(cube_indices) >= num_objects:
        return cube_indices[:num_objects]
    return cube_indices


def plot_comparison(results: dict, output_path: Path) -> None:
    alphas = results["alphas"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for mode, color_style in (("naive", "#d95f02"), ("causal", "#1b9e77")):
        flip_curve = results[mode]["flip_accuracy_by_alpha"]
        leak_curve = results[mode]["shape_leakage_by_alpha"]
        axes[0].plot(alphas, flip_curve, marker="o", label=mode, color=color_style, linewidth=2)
        axes[1].plot(alphas, leak_curve, marker="s", label=mode, color=color_style, linewidth=2)

    axes[0].set_title("Target Attribute Flip Accuracy (Color)")
    axes[0].set_xlabel("Steering Strength (alpha)")
    axes[0].set_ylabel("Flip Accuracy")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Grayscale Oracle Shape Leakage (Cube Flip)")
    axes[1].set_xlabel("Steering Strength (alpha)")
    axes[1].set_ylabel("Shape Change Rate")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cube_strip(visual_rows: list[dict], output_path: Path) -> None:
    """Save 5 cubes side-by-side under naive vs. causal at alpha=0.0, 0.5, 1.0."""
    n_rows = len(visual_rows)
    fig, axes = plt.subplots(n_rows, 6, figsize=(15, 2.7 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Naive a=0.0",
        "Naive a=0.5",
        "Naive a=1.0",
        "Causal a=0.0",
        "Causal a=0.5",
        "Causal a=1.0",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")

    for r, row in enumerate(visual_rows):
        tiles = row["naive_tiles"] + row["causal_tiles"]
        labels = row["naive_labels"] + row["causal_labels"]
        for c, (tile, lbl) in enumerate(zip(tiles, labels)):
            axes[r, c].imshow(tile)
            axes[r, c].set_xlabel(lbl, fontsize=8)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(
            f"{row['orig_color']} cube\n-> {row['target_color']}",
            fontsize=9,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device()

    steerer = LatentSteerer.from_checkpoints(
        vae_ckpt=args.vae_ckpt,
        blender_ckpt=args.blender_ckpt,
        train_index_path=args.train_index,
        steering_ckpt=args.steering_ckpt,
        device=device,
    )
    oracle = load_oracle(args.oracle_ckpt, device)
    dataset = ObjectCropDataset(args.eval_index)
    selected = select_cond_a_cubes(dataset, args.num_objects)

    alphas = np.linspace(0.0, 1.0, 9)
    n_alphas = len(alphas)
    stats = {
        mode: {
            "flip_hits": np.zeros(n_alphas, dtype=np.int64),
            "shape_leaks": np.zeros(n_alphas, dtype=np.int64),
            "material_leaks": np.zeros(n_alphas, dtype=np.int64),
        }
        for mode in ("naive", "causal")
    }
    visual_rows: list[dict] = []
    vis_indices = (0, 4, 8)

    for i, obj_idx in enumerate(tqdm(selected, desc="Evaluating Condition A cubes")):
        _, context_t, mask_t, labels = dataset[obj_idx]
        sample = dataset.samples[obj_idx]
        bbox = sample["bbox"]
        target_color = TARGET_COLORS[i % len(TARGET_COLORS)]
        target_color_id = COLOR_TO_ID[target_color]
        orig_shape_id = labels["shape"]
        orig_material_id = labels["material"]

        row_vis: dict[str, object] = {
            "orig_color": sample["color"],
            "target_color": target_color,
        }

        for mode in ("naive", "causal"):
            traj = steerer.generate_counterfactual_trajectory(
                scene_img=context_t,
                bbox=bbox,
                mask=mask_t,
                target_attr="color",
                target_class=target_color,
                mode=mode,
                alphas=alphas,
            )
            preds = oracle(traj["crops"].to(device))
            pred_color = preds["color"].argmax(dim=1).cpu().numpy()
            pred_shape = preds["shape"].argmax(dim=1).cpu().numpy()
            pred_material = preds["material"].argmax(dim=1).cpu().numpy()

            stats[mode]["flip_hits"] += (pred_color == target_color_id).astype(np.int64)
            stats[mode]["shape_leaks"] += (pred_shape != orig_shape_id).astype(np.int64)
            stats[mode]["material_leaks"] += (pred_material != orig_material_id).astype(np.int64)

            if i < 5:
                tiles = [
                    traj["crops"][k].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
                    for k in vis_indices
                ]
                tile_labels = [
                    f"{COLORS[pred_color[k]]} {SHAPES[pred_shape[k]]}"
                    for k in vis_indices
                ]
                row_vis[f"{mode}_tiles"] = tiles
                row_vis[f"{mode}_labels"] = tile_labels

        if i < 5:
            visual_rows.append(row_vis)

    n_total = max(1, len(selected))
    results: dict[str, object] = {
        "eval_split": str(args.eval_index),
        "oracle_ckpt": str(args.oracle_ckpt),
        "num_objects": len(selected),
        "target_colors": list(TARGET_COLORS),
        "alphas": [float(a) for a in alphas],
    }
    for mode in ("naive", "causal"):
        flip_acc = (stats[mode]["flip_hits"] / n_total).tolist()
        shape_leak = (stats[mode]["shape_leaks"] / n_total).tolist()
        mat_leak = (stats[mode]["material_leaks"] / n_total).tolist()
        results[mode] = {
            "flip_accuracy_by_alpha": flip_acc,
            "shape_leakage_by_alpha": shape_leak,
            "material_leakage_by_alpha": mat_leak,
            "final_flip_accuracy": flip_acc[-1],
            "final_shape_leakage": shape_leak[-1],
            "final_material_leakage": mat_leak[-1],
        }
        print(
            f"[{mode}] alpha=1.0 | flip_acc={flip_acc[-1]:.3f} | "
            f"shape_leak={shape_leak[-1]:.3f} | material_leak={mat_leak[-1]:.3f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "steering_benchmark_v2.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    comp_path = args.output_dir / "steering_comparison.png"
    plot_comparison(results, comp_path)
    strip_path = args.output_dir / "naive_vs_causal_cubes.png"
    plot_cube_strip(visual_rows, strip_path)
    print(f"Saved {json_path}, {comp_path}, and {strip_path}")


if __name__ == "__main__":
    main()
