"""Pre-compute 10 rich showcase demo bundles (multi-object, multi-color) for Gradio UI."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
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
from src.utils import get_device

COND_A_CUBE_COLORS = ("gray", "blue", "brown", "yellow")
CUBE_TARGET_COLORS = ("red", "cyan")
GENERAL_TARGET_COLORS = ("red", "cyan", "green", "yellow", "blue", "purple")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 10-scene multi-object/multi-color demo cache.")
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
        default=Path("checkpoints/attribute_oracle_v2.pt"),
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
        "--num-vala-scenes",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--num-valb-scenes",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--max-objects-per-scene",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--colors-per-object",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip VLM scoring for fast offline testing.",
    )
    return parser.parse_args()


def _pick_target_colors(obj: dict, present_pairs: list[tuple[str, str]], count: int) -> list[str]:
    pool = CUBE_TARGET_COLORS if (obj["shape"] == "cube" and obj["color"] in COND_A_CUBE_COLORS) else GENERAL_TARGET_COLORS
    chosen: list[str] = []
    for cand in pool:
        if cand != obj["color"] and (cand, obj["shape"]) not in present_pairs:
            chosen.append(cand)
        if len(chosen) >= count:
            return chosen
    for cand in GENERAL_TARGET_COLORS:
        if cand != obj["color"] and cand not in chosen:
            chosen.append(cand)
        if len(chosen) >= count:
            break
    return chosen


def select_showcase_scenes(
    index_path: Path,
    processed_dir: Path,
    split: str,
    num_scenes: int,
    max_objects: int,
    colors_per_object: int,
) -> list[dict]:
    """Select uncluttered scenes with multiple large, unambiguous editable objects."""
    with open(index_path, "r") as f:
        scenes = json.load(f)

    selected: list[dict] = []
    for scene in scenes:
        objs = scene["objects"]
        if len(objs) < 2 or len(objs) > 6:
            continue
        present_pairs = [(o["color"], o["shape"]) for o in objs]

        ranked_indices: list[int] = []
        for idx, obj in enumerate(objs):
            x1, y1, x2, y2 = obj["bbox"]
            if (x2 - x1) * (y2 - y1) < 900:
                continue
            ranked_indices.append(idx)

        if split == "valA":
            ranked_indices.sort(
                key=lambda i: (
                    0 if (objs[i]["shape"] == "cube" and objs[i]["color"] in COND_A_CUBE_COLORS) else 1,
                    -((objs[i]["bbox"][2] - objs[i]["bbox"][0]) * (objs[i]["bbox"][3] - objs[i]["bbox"][1])),
                )
            )
            if not ranked_indices or objs[ranked_indices[0]]["shape"] != "cube":
                continue
        else:
            ranked_indices.sort(
                key=lambda i: -((objs[i]["bbox"][2] - objs[i]["bbox"][0]) * (objs[i]["bbox"][3] - objs[i]["bbox"][1]))
            )

        edit_specs: list[tuple[int, list[str]]] = []
        for idx in ranked_indices[:max_objects]:
            t_colors = _pick_target_colors(objs[idx], present_pairs, colors_per_object)
            if t_colors:
                edit_specs.append((idx, t_colors))

        if not edit_specs:
            continue

        selected.append(
            {
                "split": split,
                "image_path": str(processed_dir / scene["image_path"]),
                "image_index": scene["image_index"],
                "objects": objs,
                "edit_specs": edit_specs,
            }
        )
        if len(selected) >= num_scenes:
            break
    return selected


def save_strip_png(scenes_tensor: torch.Tensor, output_path: Path) -> None:
    frames = [
        np.asarray(TF.to_pil_image(scenes_tensor[k].clamp(0.0, 1.0)))
        for k in range(scenes_tensor.shape[0])
    ]
    Image.fromarray(np.concatenate(frames, axis=1)).save(output_path)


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
        "color_probs": [[round(float(p), 4) for p in row] for row in color_probs.tolist()],
        "shape_probs": [[round(float(p), 4) for p in row] for row in shape_probs.tolist()],
    }


def main() -> None:
    args = parse_args()
    device = get_device()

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

    if args.cache_dir.exists():
        for old_dir in args.cache_dir.glob("scene_*"):
            shutil.rmtree(old_dir)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with open(args.cache_dir / "pca_basis.json", "w") as f:
        json.dump(
            {"mean": pca.mean_.tolist(), "components": pca.components_.tolist()},
            f,
        )

    cases = select_showcase_scenes(
        args.processed_dir / "valA_index.json",
        args.processed_dir,
        "valA",
        args.num_vala_scenes,
        args.max_objects_per_scene,
        args.colors_per_object,
    ) + select_showcase_scenes(
        args.processed_dir / "valB_index.json",
        args.processed_dir,
        "valB",
        args.num_valb_scenes,
        args.max_objects_per_scene,
        args.colors_per_object,
    )
    alphas = np.linspace(0.0, 1.0, 9)

    scene_records: list[tuple[Path, dict]] = []
    vlm_jobs: list[tuple[dict, dict[str, torch.Tensor]]] = []

    for s_idx, case in enumerate(tqdm(cases, desc="Generating showcase trajectories")):
        scene_dir = args.cache_dir / f"scene_{s_idx:02d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(case["image_path"]) as img:
            orig_pil = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        orig_pil.save(scene_dir / "original.png")

        default_obj_idx, default_colors = case["edit_specs"][0]
        cached_edits: dict[str, dict[str, dict]] = {}

        for obj_idx, target_colors in case["edit_specs"]:
            obj = case["objects"][obj_idx]
            obj_key = str(obj_idx)
            cached_edits[obj_key] = {}

            for target_color in target_colors:
                pca_2d: dict[str, list[list[float]]] = {}
                oracle_preds: dict[str, dict] = {}
                strips: dict[str, torch.Tensor] = {}

                for mode in ("naive", "causal"):
                    traj = steerer.generate_counterfactual_trajectory(
                        scene_img=orig_pil,
                        bbox=obj["bbox"],
                        mask=None,
                        target_attr="color",
                        target_class=target_color,
                        mode=mode,
                        alphas=alphas,
                    )
                    strip_name = f"obj{obj_idx}_{target_color}_{mode}.png"
                    save_strip_png(traj["scenes"], scene_dir / strip_name)
                    strips[mode] = traj["scenes"]
                    coords = pca.transform(traj["latents"].numpy())
                    pca_2d[mode] = [[round(float(x), 4), round(float(y), 4)] for x, y in coords]
                    oracle_preds[mode] = score_oracle_trajectory(oracle, traj["crops"], device)

                entry = {
                    "target_color": target_color,
                    "question": f"Is there a {target_color} {obj['shape']} in the image? Answer yes or no.",
                    "ground_truth_init": "no",
                    "ground_truth_final": "yes",
                    "alphas": [float(a) for a in alphas],
                    "naive_strip": f"obj{obj_idx}_{target_color}_naive.png",
                    "causal_strip": f"obj{obj_idx}_{target_color}_causal.png",
                    "pca_2d": pca_2d,
                    "oracle_preds": oracle_preds,
                    "vlm_curves": {},
                }
                cached_edits[obj_key][target_color] = entry
                vlm_jobs.append((entry, strips))

        meta = {
            "scene_id": f"scene_{s_idx:02d}",
            "split": case["split"],
            "image_index": case["image_index"],
            "objects": case["objects"],
            "default_obj_idx": default_obj_idx,
            "default_target_color": default_colors[0],
            "target_object": case["objects"][default_obj_idx],
            "target_class": default_colors[0],
            "cached_edits": cached_edits,
        }
        scene_records.append((scene_dir, meta))

    if not args.skip_vlm:
        for model_id in args.models:
            print(f"\n=== Pre-computing VLM curves ({len(vlm_jobs)} trajectories): {model_id} ===")
            probe = VLMProbe(model_id)
            for entry, strips in tqdm(vlm_jobs, desc=model_id.split("/")[-1]):
                model_entry: dict[str, dict] = {}
                for mode in ("naive", "causal"):
                    p_yes_list, p_no_list, answers = [], [], []
                    for step_idx in range(len(entry["alphas"])):
                        frame_pil = TF.to_pil_image(strips[mode][step_idx].clamp(0.0, 1.0))
                        p_yes, p_no, answer = probe.score_binary_question(frame_pil, entry["question"])
                        p_yes_list.append(round(p_yes, 4))
                        p_no_list.append(round(p_no, 4))
                        answers.append(answer)
                    model_entry[mode] = {
                        "p_yes": p_yes_list,
                        "p_no": p_no_list,
                        "answers": answers,
                        "flip_alpha": compute_flip_threshold(entry["alphas"], p_yes_list),
                    }
                entry["vlm_curves"][model_id] = model_entry

            del probe
            gc.collect()
            mx.clear_cache()

    for scene_dir, meta in scene_records:
        with open(scene_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    print(f"Saved {len(scene_records)} showcase scenes ({len(vlm_jobs)} trajectories) to {args.cache_dir}")


if __name__ == "__main__":
    main()
