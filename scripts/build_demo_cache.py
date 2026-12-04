"""Pre-compute 25 valB demo cache bundles for instantaneous Gradio UI playback."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.transforms import functional as TF
from tqdm import tqdm

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES
from src.eval.attribute_oracle import load_oracle
from src.eval.boundary_analysis import DEFAULT_MODELS, compute_flip_threshold
from src.eval.vlm_runner import VLMProbe
from src.models.latent_steering import LatentSteerer, extract_latents_and_labels

TARGET_COLORS = ("red", "cyan", "blue", "yellow", "green", "purple")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 25-scene demo cache for Gradio UI.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="MLX VLM model IDs to pre-compute.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--vae-ckpt",
        type=Path,
        default=Path("checkpoints/object_vae.pt"),
    )
    parser.add_argument(
        "--blender-ckpt",
        type=Path,
        default=Path("checkpoints/scene_blender.pt"),
    )
    parser.add_argument(
        "--oracle-ckpt",
        type=Path,
        default=Path("checkpoints/attribute_oracle.pt"),
    )
    parser.add_argument(
        "--steering-ckpt",
        type=Path,
        default=Path("checkpoints/steering_directions.pt"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/demo_cache"),
    )
    parser.add_argument(
        "--num-scenes",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip VLM scoring (useful for fast offline smoke testing).",
    )
    return parser.parse_args()


def select_diverse_demo_cases(
    valb_index_path: Path,
    processed_dir: Path,
    num_scenes: int = 25,
) -> list[dict]:
    """Select diverse, uncluttered valB scenes with large, unambiguous target objects."""
    with open(valb_index_path, "r") as f:
        scenes = json.load(f)

    candidates: list[dict] = []
    for scene in scenes:
        objs = scene["objects"]
        if len(objs) < 2 or len(objs) > 6:
            continue
        present_pairs = [(o["color"], o["shape"]) for o in objs]

        for obj in objs:
            x1, y1, x2, y2 = obj["bbox"]
            area = (x2 - x1) * (y2 - y1)
            if area < 900:
                continue
            for cand_color in TARGET_COLORS:
                if cand_color != obj["color"] and (cand_color, obj["shape"]) not in present_pairs:
                    candidates.append(
                        {
                            "image_path": str(processed_dir / scene["image_path"]),
                            "image_index": scene["image_index"],
                            "objects": objs,
                            "target_object": obj,
                            "target_attr": "color",
                            "target_class": cand_color,
                            "question": (
                                f"Is there a {cand_color} {obj['shape']} in the image? "
                                "Answer yes or no."
                            ),
                            "ground_truth_init": "no",
                            "ground_truth_final": "yes",
                        }
                    )
                    break
            break

    selected: list[dict] = []
    used_shapes_colors: dict[tuple[str, str], int] = {}
    for cand in candidates:
        key = (cand["target_object"]["shape"], cand["target_class"])
        if used_shapes_colors.get(key, 0) < 3:
            selected.append(cand)
            used_shapes_colors[key] = used_shapes_colors.get(key, 0) + 1
        if len(selected) >= num_scenes:
            return selected

    for cand in candidates:
        if cand not in selected:
            selected.append(cand)
        if len(selected) >= num_scenes:
            break
    return selected


def save_strip_png(scenes_tensor: torch.Tensor, output_path: Path) -> None:
    """Save (K, 3, 224, 224) tensor as a single horizontal strip PNG."""
    frames = [
        np.asarray(TF.to_pil_image(scenes_tensor[k].clamp(0.0, 1.0)))
        for k in range(scenes_tensor.shape[0])
    ]
    strip = np.concatenate(frames, axis=1)
    Image.fromarray(strip).save(output_path)


@torch.no_grad()
def score_oracle_trajectory(oracle, crops_tensor: torch.Tensor, device: torch.device) -> dict:
    logits = oracle(crops_tensor.to(device))
    color_probs = F.softmax(logits["color"], dim=1).cpu()
    shape_probs = F.softmax(logits["shape"], dim=1).cpu()
    mat_probs = F.softmax(logits["material"], dim=1).cpu()

    return {
        "color": [COLORS[i] for i in color_probs.argmax(dim=1).tolist()],
        "shape": [SHAPES[i] for i in shape_probs.argmax(dim=1).tolist()],
        "material": [MATERIALS[i] for i in mat_probs.argmax(dim=1).tolist()],
        "color_conf": [round(float(v), 4) for v in color_probs.max(dim=1).values.tolist()],
        "shape_conf": [round(float(v), 4) for v in shape_probs.max(dim=1).values.tolist()],
    }


def main() -> None:
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    steerer = LatentSteerer.from_checkpoints(
        vae_ckpt=args.vae_ckpt,
        blender_ckpt=args.blender_ckpt,
        train_index_path=args.processed_dir / "trainA_index.json",
        steering_ckpt=args.steering_ckpt,
        device=device,
    )
    oracle = load_oracle(args.oracle_ckpt, device)

    z_train, _ = extract_latents_and_labels(
        steerer.vae,
        args.processed_dir / "trainA_index.json",
        device,
        max_samples=10000,
    )
    pca = PCA(n_components=2)
    pca.fit(z_train)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with open(args.cache_dir / "pca_basis.json", "w") as f:
        json.dump(
            {
                "mean": pca.mean_.tolist(),
                "components": pca.components_.tolist(),
            },
            f,
        )

    cases = select_diverse_demo_cases(
        args.processed_dir / "valB_index.json",
        args.processed_dir,
        num_scenes=args.num_scenes,
    )
    alphas = np.linspace(0.0, 1.0, 9)

    bundles: list[tuple[Path, dict, dict[str, torch.Tensor]]] = []
    for idx, case in enumerate(tqdm(cases, desc="Generating demo trajectories")):
        scene_dir = args.cache_dir / f"scene_{idx:02d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(case["image_path"]) as img:
            orig_pil = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        orig_pil.save(scene_dir / "original.png")

        pca_2d: dict[str, list[list[float]]] = {}
        oracle_preds: dict[str, dict] = {}
        strips: dict[str, torch.Tensor] = {}

        for mode in ("naive", "causal"):
            traj = steerer.generate_counterfactual_trajectory(
                scene_img=orig_pil,
                bbox=case["target_object"]["bbox"],
                mask=None,
                target_attr=case["target_attr"],
                target_class=case["target_class"],
                mode=mode,
                alphas=alphas,
            )
            save_strip_png(traj["scenes"], scene_dir / f"{mode}_strip.png")
            strips[mode] = traj["scenes"]
            coords = pca.transform(traj["latents"].numpy())
            pca_2d[mode] = [[round(float(x), 4), round(float(y), 4)] for x, y in coords]
            oracle_preds[mode] = score_oracle_trajectory(oracle, traj["crops"], device)

        meta = {
            "scene_id": f"scene_{idx:02d}",
            "image_index": case["image_index"],
            "objects": case["objects"],
            "target_object": case["target_object"],
            "target_attr": case["target_attr"],
            "target_class": case["target_class"],
            "question": case["question"],
            "ground_truth_init": case["ground_truth_init"],
            "ground_truth_final": case["ground_truth_final"],
            "alphas": [float(a) for a in alphas],
            "pca_2d": pca_2d,
            "oracle_preds": oracle_preds,
            "vlm_curves": {},
        }
        bundles.append((scene_dir, meta, strips))

    if not args.skip_vlm:
        for model_id in args.models:
            print(f"\n=== Pre-computing VLM curves: {model_id} ===")
            probe = VLMProbe(model_id)
            for scene_dir, meta, strips in tqdm(bundles, desc=model_id.split("/")[-1]):
                model_entry: dict[str, dict] = {}
                for mode in ("naive", "causal"):
                    p_yes_list: list[float] = []
                    p_no_list: list[float] = []
                    answers: list[str] = []
                    for step_idx in range(len(meta["alphas"])):
                        frame_pil = TF.to_pil_image(strips[mode][step_idx].clamp(0.0, 1.0))
                        p_yes, p_no, answer = probe.score_binary_question(
                            frame_pil,
                            meta["question"],
                        )
                        p_yes_list.append(round(p_yes, 4))
                        p_no_list.append(round(p_no, 4))
                        answers.append(answer)

                    model_entry[mode] = {
                        "p_yes": p_yes_list,
                        "p_no": p_no_list,
                        "answers": answers,
                        "flip_alpha": compute_flip_threshold(meta["alphas"], p_yes_list),
                    }
                meta["vlm_curves"][model_id] = model_entry

            del probe
            gc.collect()
            mx.clear_cache()

    for scene_dir, meta, _ in bundles:
        with open(scene_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    print(f"Saved {len(bundles)} demo bundles to {args.cache_dir}")


if __name__ == "__main__":
    main()
