"""Evaluate naive vs. causal latent steering on valB objects using AttributeOracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.data.clevr_dataset import COLOR_TO_ID, ObjectCropDataset
from src.eval.attribute_oracle import load_oracle
from src.models.latent_steering import LatentSteerer

TARGET_COLORS = ("red", "cyan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark naive vs. causal latent steering.")
    parser.add_argument(
        "--train-index",
        type=Path,
        default=Path("data/processed/trainA_index.json"),
        help="Path to trainA index JSON for fitting steering vectors.",
    )
    parser.add_argument(
        "--valb-index",
        type=Path,
        default=Path("data/processed/valB_index.json"),
        help="Path to valB index JSON for counterfactual evaluation.",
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
        default=Path("checkpoints/attribute_oracle.pt"),
        help="Path to trained AttributeOracle checkpoint.",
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
        help="Number of valB objects to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for steering_benchmark.json and steering_comparison.png.",
    )
    return parser.parse_args()


def select_valb_indices(dataset: ObjectCropDataset, num_objects: int) -> list[int]:
    cube_indices = [
        idx
        for idx, sample in enumerate(dataset.samples)
        if sample["shape"] == "cube" and sample["color"] not in TARGET_COLORS
    ]
    if len(cube_indices) >= num_objects:
        return cube_indices[:num_objects]

    other_indices = [
        idx
        for idx, sample in enumerate(dataset.samples)
        if idx not in set(cube_indices) and sample["color"] not in TARGET_COLORS
    ]
    combined = cube_indices + other_indices
    if len(combined) >= num_objects:
        return combined[:num_objects]
    return list(range(min(num_objects, len(dataset))))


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

    axes[1].set_title("Unintended Confounder Leakage (Shape Flip)")
    axes[1].set_xlabel("Steering Strength (alpha)")
    axes[1].set_ylabel("Shape Change Rate")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    steerer = LatentSteerer.from_checkpoints(
        vae_ckpt=args.vae_ckpt,
        blender_ckpt=args.blender_ckpt,
        train_index_path=args.train_index,
        steering_ckpt=args.steering_ckpt,
        device=device,
    )
    oracle = load_oracle(args.oracle_ckpt, device)
    dataset = ObjectCropDataset(args.valb_index)
    selected = select_valb_indices(dataset, args.num_objects)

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

    for i, obj_idx in enumerate(tqdm(selected, desc="Evaluating steering")):
        _, context_t, mask_t, labels = dataset[obj_idx]
        bbox = dataset.samples[obj_idx]["bbox"]
        target_color = TARGET_COLORS[i % len(TARGET_COLORS)]
        target_color_id = COLOR_TO_ID[target_color]
        orig_shape_id = labels["shape"]
        orig_material_id = labels["material"]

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

    n_total = max(1, len(selected))
    results: dict[str, object] = {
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
    json_path = args.output_dir / "steering_benchmark.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    png_path = args.output_dir / "steering_comparison.png"
    plot_comparison(results, png_path)
    print(f"Saved {json_path} and {png_path}")


if __name__ == "__main__":
    main()
