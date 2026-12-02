"""Smoke test for MLX VLMProbe on 10 valB CLEVR-CoGenT images and binary VQA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from src.eval.vlm_runner import VLMProbe

DEFAULT_MODELS = [
    "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "mlx-community/paligemma-3b-mix-224-8bit",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test MLX VLM models on valB.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="HuggingFace/MLX-community model IDs to benchmark.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory with valB_index.json and resized images.",
    )
    parser.add_argument(
        "--questions-path",
        type=Path,
        default=Path("data/raw/CLEVR_CoGenT_v1.0/questions/CLEVR_valB_questions.json"),
        help="Optional CLEVR valB questions JSON for ground-truth binary VQA.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of valB image-question pairs to evaluate.",
    )
    return parser.parse_args()


def load_valb_samples(
    processed_dir: Path,
    questions_path: Path,
    num_samples: int,
) -> list[tuple[Path, str, str]]:
    with open(processed_dir / "valB_index.json", "r") as f:
        scenes = json.load(f)

    scene_by_idx = {scene["image_index"]: scene for scene in scenes}
    samples: list[tuple[Path, str, str]] = []

    if questions_path.exists():
        with open(questions_path, "r") as f:
            questions = json.load(f)["questions"]
        seen_images: set[int] = set()
        for q in questions:
            img_idx = q["image_index"]
            ans = str(q["answer"]).lower()
            if img_idx in seen_images or img_idx not in scene_by_idx or ans not in ("yes", "no"):
                continue
            seen_images.add(img_idx)
            img_path = processed_dir / scene_by_idx[img_idx]["image_path"]
            samples.append((img_path, q["question"], ans))
            if len(samples) >= num_samples:
                return samples

    for i, scene in enumerate(scenes[:num_samples]):
        objs = scene["objects"]
        target = objs[0]
        if i % 2 == 0:
            color, shape = target["color"], target["shape"]
            gt = "yes"
        else:
            present = {(o["color"], o["shape"]) for o in objs}
            color = "cyan" if ("cyan", target["shape"]) not in present else "purple"
            shape = target["shape"]
            gt = "yes" if (color, shape) in present else "no"
        question = f"Is there a {color} {shape} in the image? Answer yes or no."
        samples.append((processed_dir / scene["image_path"], question, gt))
    return samples


def main() -> None:
    args = parse_args()
    samples = load_valb_samples(args.processed_dir, args.questions_path, args.num_samples)

    for model_id in args.models:
        print(f"\n=== Evaluating {model_id} ===")
        probe = VLMProbe(model_id)
        correct = 0
        total_ms = 0.0

        for idx, (img_path, question, gt) in enumerate(samples):
            with Image.open(img_path) as img:
                pil_img = img.convert("RGB")

            t0 = time.perf_counter()
            p_yes, p_no, answer = probe.score_binary_question(pil_img, question)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += elapsed_ms

            pred = "yes" if p_yes >= p_no else "no"
            correct += int(pred == gt)
            print(
                f"[{idx + 1}/{len(samples)}] {elapsed_ms:6.1f} ms | "
                f"p_yes={p_yes:.3f} p_no={p_no:.3f} | pred={pred} gt={gt} | "
                f"ans={answer!r}"
            )

        avg_ms = total_ms / max(1, len(samples))
        acc = correct / max(1, len(samples))
        print(f"Summary ({model_id}): latency={avg_ms:.1f} ms/image | accuracy={acc:.2%}")


if __name__ == "__main__":
    main()
