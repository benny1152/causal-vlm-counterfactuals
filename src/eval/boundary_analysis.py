"""VLM decision-boundary analysis on 50 valA Condition A cubes using v2 steering & Oracle v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from src.data.clevr_dataset import COLOR_TO_ID, SHAPE_TO_ID
from src.eval.attribute_oracle import load_oracle
from src.eval.vlm_runner import VLMProbe
from src.models.latent_steering import LatentSteerer
from src.utils import get_device

DEFAULT_MODELS = [
    "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "mlx-community/paligemma-3b-mix-224-8bit",
]
COND_A_CUBE_COLORS = ("gray", "blue", "brown", "yellow")
TARGET_COLORS = ("red", "cyan")


def compute_flip_threshold(
    alphas: list[float],
    p_yes_curve: list[float],
    threshold: float = 0.5,
) -> float | None:
    """Return the first alpha where predicted binary label flips from alpha=0."""
    if len(p_yes_curve) < 2:
        return None
    init_pos = p_yes_curve[0] >= threshold
    for alpha, p_yes in zip(alphas[1:], p_yes_curve[1:]):
        if (p_yes >= threshold) != init_pos:
            return float(alpha)
    return None


def select_vala_cube_vqa_cases(
    vala_index_path: Path,
    processed_dir: Path,
    num_scenes: int = 50,
) -> list[dict]:
    """Select 50 valA scenes with unambiguous Condition A cubes steered toward red/cyan."""
    with open(vala_index_path, "r") as f:
        scenes = json.load(f)

    cases: list[dict] = []
    for scene in scenes:
        objs = scene["objects"]
        if not objs:
            continue
        present_pairs = [(o["color"], o["shape"]) for o in objs]

        chosen = None
        target_color = TARGET_COLORS[len(cases) % len(TARGET_COLORS)]
        for obj in objs:
            if obj["shape"] != "cube" or obj["color"] not in COND_A_CUBE_COLORS:
                continue
            x1, y1, x2, y2 = obj["bbox"]
            if (x2 - x1) * (y2 - y1) < 400:
                continue
            if (target_color, "cube") in present_pairs:
                continue
            chosen = obj
            break

        if chosen is None:
            continue

        cases.append(
            {
                "image_path": str(processed_dir / scene["image_path"]),
                "image_index": scene["image_index"],
                "bbox": chosen["bbox"],
                "orig_color": chosen["color"],
                "orig_shape": chosen["shape"],
                "orig_material": chosen["material"],
                "size": chosen["size"],
                "target_attr": "color",
                "target_class": target_color,
                "question": f"Is there a {target_color} cube in the image? Answer yes or no.",
                "ground_truth_init": "no",
                "ground_truth_final": "yes",
            }
        )
        if len(cases) >= num_scenes:
            break
    return cases


@torch.no_grad()
def analyze_scene_boundary(
    steerer: LatentSteerer,
    oracle,
    probe: VLMProbe,
    case: dict,
    device: torch.device,
    alphas: np.ndarray | None = None,
) -> dict:
    """Run 9-step naive and causal trajectories for one scene and score with VLM & Oracle v2."""
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 9)

    with Image.open(case["image_path"]) as img:
        scene_pil = img.convert("RGB")

    target_c_id = COLOR_TO_ID[case["target_class"]]
    orig_s_id = SHAPE_TO_ID[case["orig_shape"]]
    out: dict[str, dict] = {}

    for mode in ("naive", "causal"):
        traj = steerer.generate_counterfactual_trajectory(
            scene_img=scene_pil,
            bbox=case["bbox"],
            mask=None,
            target_attr=case["target_attr"],
            target_class=case["target_class"],
            mode=mode,
            alphas=alphas,
        )
        ora_logits = oracle(traj["crops"].to(device))
        ora_color = ora_logits["color"].argmax(dim=1).cpu().numpy()
        ora_shape = ora_logits["shape"].argmax(dim=1).cpu().numpy()

        p_yes_list: list[float] = []
        p_no_list: list[float] = []
        answers: list[str] = []

        for step_idx in range(len(traj["alphas"])):
            frame_pil = TF.to_pil_image(traj["scenes"][step_idx].clamp(0.0, 1.0))
            p_yes, p_no, answer = probe.score_binary_question(frame_pil, case["question"])
            p_yes_list.append(round(p_yes, 4))
            p_no_list.append(round(p_no, 4))
            answers.append(answer)

        flip_alpha = compute_flip_threshold(traj["alphas"], p_yes_list)
        out[mode] = {
            "alphas": traj["alphas"],
            "p_yes": p_yes_list,
            "p_no": p_no_list,
            "answers": answers,
            "flip_alpha": flip_alpha,
            "oracle_final_color_flip": bool(ora_color[-1] == target_c_id),
            "oracle_final_shape_leak": bool(ora_shape[-1] != orig_s_id),
        }
    return out


def summarize_model_metrics(per_scene_results: list[dict]) -> dict:
    """Compute Mean Flip Threshold, Flip Success Rate, Oracle rates, and Naive-vs-Causal Divergence."""
    summary: dict[str, object] = {}
    n_total = max(1, len(per_scene_results))
    for mode in ("naive", "causal"):
        flips = [
            res[mode]["flip_alpha"]
            for res in per_scene_results
            if res[mode]["flip_alpha"] is not None
        ]
        final_yes = [int(res[mode]["p_yes"][-1] >= 0.5) for res in per_scene_results]
        ora_flip = [int(res[mode]["oracle_final_color_flip"]) for res in per_scene_results]
        ora_leak = [int(res[mode]["oracle_final_shape_leak"]) for res in per_scene_results]
        summary[mode] = {
            "flip_success_rate": len(flips) / n_total,
            "final_yes_rate": float(np.mean(final_yes)),
            "mean_flip_threshold": float(np.mean(flips)) if flips else None,
            "num_flipped": len(flips),
            "oracle_color_flip_rate": float(np.mean(ora_flip)),
            "oracle_shape_leak_rate": float(np.mean(ora_leak)),
        }

    curve_diffs = [
        float(
            np.mean(
                np.abs(
                    np.array(res["naive"]["p_yes"])
                    - np.array(res["causal"]["p_yes"])
                )
            )
        )
        for res in per_scene_results
    ]
    final_disagreements = [
        int((res["naive"]["p_yes"][-1] >= 0.5) != (res["causal"]["p_yes"][-1] >= 0.5))
        for res in per_scene_results
    ]
    summary["naive_vs_causal_mean_l1_divergence"] = float(np.mean(curve_diffs))
    summary["naive_vs_causal_final_disagreement_rate"] = float(np.mean(final_disagreements))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v2 VLM boundary analysis on 50 valA cubes.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="VLM model IDs to evaluate.",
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
        "--num-scenes",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vlm_boundary_metrics_v2.json"),
    )
    return parser.parse_args()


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
    cases = select_vala_cube_vqa_cases(
        args.processed_dir / "valA_index.json",
        args.processed_dir,
        num_scenes=args.num_scenes,
    )
    alphas = np.linspace(0.0, 1.0, 9)

    all_results: dict[str, object] = {
        "eval_split": "valA (Condition A cubes -> red/cyan)",
        "num_scenes": len(cases),
        "alphas": [float(a) for a in alphas],
        "models": {},
    }

    for model_id in args.models:
        print(f"\n=== Boundary Analysis v2: {model_id} ===")
        probe = VLMProbe(model_id)
        per_scene: list[dict] = []
        for case in tqdm(cases, desc=model_id.split("/")[-1]):
            res = analyze_scene_boundary(steerer, oracle, probe, case, device, alphas=alphas)
            res["image_index"] = case["image_index"]
            res["question"] = case["question"]
            per_scene.append(res)

        summary = summarize_model_metrics(per_scene)
        print(f"Summary ({model_id}): {json.dumps(summary, indent=2)}")
        all_results["models"][model_id] = {
            "summary": summary,
            "scenes": per_scene,
        }
        probe.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
