"""Interactive Counterfactual Scene Surgery & VLM Robustness Sandbox (Gradio)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from src.data.clevr_dataset import COLORS, MATERIALS, SHAPES

CACHE_DIR = Path("data/demo_cache")
CHECKPOINT_DIR = Path("checkpoints")
VLM_OPTIONS = {
    "Qwen2.5-VL-3B (4-bit)": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "PaliGemma-3B (8-bit)": "mlx-community/paligemma-3b-mix-224-8bit",
}
STEERING_OPTIONS = {
    "Causal / De-confounded": "causal",
    "Naive Linear": "naive",
}

_LIVE_STATE: dict[str, object] = {
    "steerer": None,
    "oracle": None,
    "probes": {},
    "traj_cache": {},
}


def is_live_available() -> bool:
    has_ckpts = (
        (CHECKPOINT_DIR / "object_vae.pt").exists()
        and (CHECKPOINT_DIR / "scene_blender.pt").exists()
        and (CHECKPOINT_DIR / "attribute_oracle.pt").exists()
    )
    has_mlx = importlib.util.find_spec("mlx_vlm") is not None
    return has_ckpts and has_mlx


def load_cache_index() -> tuple[list[str], dict[str, dict], dict | None]:
    if not CACHE_DIR.exists():
        return [], {}, None

    pca_path = CACHE_DIR / "pca_basis.json"
    pca_basis = json.loads(pca_path.read_text()) if pca_path.exists() else None

    labels: list[str] = []
    metas: dict[str, dict] = {}
    for scene_dir in sorted(CACHE_DIR.glob("scene_*")):
        meta_path = scene_dir / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        obj = meta["target_object"]
        label = (
            f"{meta['scene_id']} — {obj['color']} {obj['shape']} "
            f"-> {meta['target_class']}"
        )
        labels.append(label)
        metas[label] = meta
    return labels, metas, pca_basis


SCENE_LABELS, SCENE_METAS, PCA_BASIS = load_cache_index()
LIVE_AVAILABLE = is_live_available()


def _draw_bbox(pil_img: Image.Image, bbox: list[int], color: str = "#00e676") -> Image.Image:
    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
    return vis


def _extract_strip_frame(strip_path: Path, step_idx: int) -> Image.Image:
    with Image.open(strip_path) as strip:
        left = step_idx * 224
        return strip.crop((left, 0, left + 224, 224)).convert("RGB")


def _extract_zoom_crop(scene_pil: Image.Image, bbox: list[int]) -> Image.Image:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    crop = scene_pil.crop((x1, y1, x2, y2)).resize((64, 64), Image.Resampling.BICUBIC)
    return crop.resize((192, 192), Image.Resampling.NEAREST)


def _get_live_models():
    if _LIVE_STATE["steerer"] is None:
        from src.eval.attribute_oracle import load_oracle
        from src.models.latent_steering import LatentSteerer

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        _LIVE_STATE["device"] = device
        _LIVE_STATE["steerer"] = LatentSteerer.from_checkpoints(
            vae_ckpt=CHECKPOINT_DIR / "object_vae.pt",
            blender_ckpt=CHECKPOINT_DIR / "scene_blender.pt",
            train_index_path=Path("data/processed/trainA_index.json"),
            steering_ckpt=CHECKPOINT_DIR / "steering_directions.pt",
            device=device,
        )
        _LIVE_STATE["oracle"] = load_oracle(CHECKPOINT_DIR / "attribute_oracle.pt", device)
    return _LIVE_STATE["steerer"], _LIVE_STATE["oracle"], _LIVE_STATE["device"]


def _get_live_probe(model_id: str):
    probes = _LIVE_STATE["probes"]
    if model_id not in probes:
        from src.eval.vlm_runner import VLMProbe

        probes[model_id] = VLMProbe(model_id)
    return probes[model_id]


@torch.no_grad()
def _compute_live_bundle(
    meta: dict,
    model_id: str,
    target_color: str,
) -> dict:
    cache_key = (meta["scene_id"], model_id, target_color)
    traj_cache = _LIVE_STATE["traj_cache"]
    if cache_key in traj_cache:
        return traj_cache[cache_key]

    from src.eval.boundary_analysis import compute_flip_threshold

    steerer, oracle, device = _get_live_models()
    probe = _get_live_probe(model_id)

    orig_pil = Image.open(CACHE_DIR / meta["scene_id"] / "original.png").convert("RGB")
    bbox = meta["target_object"]["bbox"]
    shape = meta["target_object"]["shape"]
    question = f"Is there a {target_color} {shape} in the image? Answer yes or no."
    alphas = np.linspace(0.0, 1.0, 9)

    pca_mean = np.array(PCA_BASIS["mean"], dtype=np.float64)
    pca_comp = np.array(PCA_BASIS["components"], dtype=np.float64)

    bundle: dict[str, object] = {
        "question": question,
        "alphas": [float(a) for a in alphas],
        "frames": {},
        "pca_2d": {},
        "oracle_preds": {},
        "vlm_curves": {},
    }

    for mode in ("naive", "causal"):
        traj = steerer.generate_counterfactual_trajectory(
            scene_img=orig_pil,
            bbox=bbox,
            mask=None,
            target_attr="color",
            target_class=target_color,
            mode=mode,
            alphas=alphas,
        )
        frames = [
            TF.to_pil_image(traj["scenes"][k].clamp(0.0, 1.0))
            for k in range(len(alphas))
        ]
        bundle["frames"][mode] = frames

        latents_np = traj["latents"].numpy().astype(np.float64)
        coords = (latents_np - pca_mean) @ pca_comp.T
        bundle["pca_2d"][mode] = coords.tolist()

        logits = oracle(traj["crops"].to(device))
        color_p = F.softmax(logits["color"], dim=1).cpu()
        shape_p = F.softmax(logits["shape"], dim=1).cpu()
        mat_p = F.softmax(logits["material"], dim=1).cpu()
        bundle["oracle_preds"][mode] = {
            "color": [COLORS[i] for i in color_p.argmax(dim=1).tolist()],
            "shape": [SHAPES[i] for i in shape_p.argmax(dim=1).tolist()],
            "material": [MATERIALS[i] for i in mat_p.argmax(dim=1).tolist()],
            "color_conf": [float(v) for v in color_p.max(dim=1).values.tolist()],
            "shape_conf": [float(v) for v in shape_p.max(dim=1).values.tolist()],
        }

        p_yes_list, p_no_list = [], []
        for frame in frames:
            py, pn, _ = probe.score_binary_question(frame, question)
            p_yes_list.append(py)
            p_no_list.append(pn)
        bundle["vlm_curves"][mode] = {
            "p_yes": p_yes_list,
            "p_no": p_no_list,
            "flip_alpha": compute_flip_threshold(bundle["alphas"], p_yes_list),
        }

    traj_cache[cache_key] = bundle
    return bundle


def _plot_oracle_bars(
    oracle_step: dict,
    orig_obj: dict,
    target_color: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    labels = [
        f"Color: {oracle_step['color']} (target: {target_color})",
        f"Shape: {oracle_step['shape']} (orig: {orig_obj['shape']})",
    ]
    values = [oracle_step["color_conf"], oracle_step["shape_conf"]]
    colors = [
        "#1b9e77" if oracle_step["color"] == target_color else "#7570b3",
        "#1b9e77" if oracle_step["shape"] == orig_obj["shape"] else "#d95f02",
    ]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Oracle Confidence", fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    for bar, val in zip(bars, values):
        ax.text(min(1.01, val + 0.02), bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    plt.tight_layout()
    return fig


def _plot_vlm_curve(
    alphas: list[float],
    active_curve: dict,
    other_curve: dict,
    active_mode: str,
    alpha_val: float,
    model_label: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    other_mode = "naive" if active_mode == "causal" else "causal"

    ax.plot(alphas, active_curve["p_yes"], marker="o", color="#1b9e77", linewidth=2.2, label=f"P(Yes) [{active_mode}]")
    ax.plot(alphas, active_curve["p_no"], marker="s", linestyle="--", color="#d95f02", linewidth=1.8, label=f"P(No) [{active_mode}]")
    ax.plot(alphas, other_curve["p_yes"], color="#888888", linestyle=":", linewidth=1.4, label=f"P(Yes) [{other_mode}]")

    ax.axhline(0.5, color="#555555", linestyle="-.", linewidth=0.9, alpha=0.6)
    ax.axvline(alpha_val, color="#111111", linewidth=1.8, label=f"Cursor (alpha={alpha_val:.3f})")

    flip_a = active_curve.get("flip_alpha")
    if flip_a is not None:
        ax.axvline(flip_a, color="#e7298a", linestyle="--", linewidth=1.6, label=f"Flip alpha*={flip_a:.3f}")

    ax.set_title(f"VLM Sensitivity Curve — {model_label}", fontsize=10)
    ax.set_xlabel("Counterfactual Strength (alpha)", fontsize=9)
    ax.set_ylabel("Calibrated Probability", fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.01, 0.5))
    plt.tight_layout()
    return fig


def _plot_latent_trajectory(
    pca_2d: dict,
    active_mode: str,
    step_idx: int,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    styles = {
        "causal": ("#1b9e77", "Causal / De-confounded"),
        "naive": ("#d95f02", "Naive Linear"),
    }
    for mode, (color, label) in styles.items():
        pts = np.array(pca_2d[mode], dtype=np.float64)
        lw = 2.5 if mode == active_mode else 1.4
        alpha_line = 0.95 if mode == active_mode else 0.45
        ax.plot(pts[:, 0], pts[:, 1], marker="o", markersize=4, color=color, linewidth=lw, alpha=alpha_line, label=label)
        if mode == active_mode:
            ax.scatter(pts[0, 0], pts[0, 1], s=80, color="#111111", zorder=5, label="z(0) Start")
            ax.scatter(pts[step_idx, 0], pts[step_idx, 1], s=180, marker="*", color="#e7298a", zorder=6, label="z(alpha) Current")

    ax.set_title("2D PCA Latent Space Trajectory z(0) -> z(alpha)", fontsize=10)
    ax.set_xlabel("PC 1", fontsize=9)
    ax.set_ylabel("PC 2", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def on_scene_change(scene_label: str) -> str:
    meta = SCENE_METAS.get(scene_label)
    if meta is None:
        return "red"
    return meta["target_class"]


def render_step(
    run_mode: str,
    scene_label: str,
    vlm_label: str,
    steering_label: str,
    target_color: str,
    alpha_val: float,
):
    if not SCENE_LABELS or scene_label not in SCENE_METAS:
        empty_fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No demo_cache found. Run scripts/build_demo_cache.py", ha="center", va="center")
        ax.axis("off")
        return None, None, None, "No cached scenes found.", empty_fig, empty_fig, empty_fig

    meta = SCENE_METAS[scene_label]
    scene_dir = CACHE_DIR / meta["scene_id"]
    model_id = VLM_OPTIONS[vlm_label]
    mode = STEERING_OPTIONS[steering_label]
    other_mode = "naive" if mode == "causal" else "causal"
    step_idx = max(0, min(8, int(round(alpha_val / 0.125))))

    orig_pil = Image.open(scene_dir / "original.png").convert("RGB")
    bbox = meta["target_object"]["bbox"]
    orig_vis = _draw_bbox(orig_pil, bbox, color="#2979ff")

    note = ""
    if run_mode == "Live Local Mode" and LIVE_AVAILABLE:
        live = _compute_live_bundle(meta, model_id, target_color)
        cf_pil = live["frames"][mode][step_idx]
        alphas = live["alphas"]
        active_curve = live["vlm_curves"][mode]
        other_curve = live["vlm_curves"][other_mode]
        oracle_preds = live["oracle_preds"][mode]
        pca_2d = live["pca_2d"]
        question = live["question"]
    else:
        if run_mode == "Live Local Mode" and not LIVE_AVAILABLE:
            note = " *(Live checkpoints/MLX unavailable; showing Cached Demo Mode.)*"
        if target_color != meta["target_class"]:
            note += f" *(Cached Demo uses pre-computed target `{meta['target_class']}`; switch to Live Local Mode for arbitrary targets.)*"
        cf_pil = _extract_strip_frame(scene_dir / f"{mode}_strip.png", step_idx)
        alphas = meta["alphas"]
        active_curve = meta["vlm_curves"][model_id][mode]
        other_curve = meta["vlm_curves"][model_id][other_mode]
        oracle_preds = meta["oracle_preds"][mode]
        pca_2d = meta["pca_2d"]
        question = meta["question"]

    cf_vis = _draw_bbox(cf_pil, bbox, color="#00e676")
    zoom_crop = _extract_zoom_crop(cf_pil, bbox)

    oracle_step = {
        "color": oracle_preds["color"][step_idx],
        "shape": oracle_preds["shape"][step_idx],
        "material": oracle_preds["material"][step_idx],
        "color_conf": oracle_preds["color_conf"][step_idx],
        "shape_conf": oracle_preds["shape_conf"][step_idx],
    }
    p_yes = active_curve["p_yes"][step_idx]
    p_no = active_curve["p_no"][step_idx]
    vlm_pred = "Yes" if p_yes >= p_no else "No"
    orig_obj = meta["target_object"]
    leak_flag = "SHAPE LEAKED" if oracle_step["shape"] != orig_obj["shape"] else "Shape Preserved"

    status_md = (
        f"**VQA Question:** {question}{note}\n\n"
        f"**VLM (`{vlm_label}`):** **{vlm_pred}** (`P(Yes)={p_yes:.3f}`, `P(No)={p_no:.3f}`) | "
        f"**Oracle (`alpha={alphas[step_idx]:.3f}`):** `{oracle_step['color']} {oracle_step['shape']} ({oracle_step['material']})` — **{leak_flag}**"
    )

    oracle_fig = _plot_oracle_bars(oracle_step, orig_obj, meta["target_class"] if run_mode == "Cached Demo Mode" else target_color)
    vlm_fig = _plot_vlm_curve(alphas, active_curve, other_curve, mode, alphas[step_idx], vlm_label)
    pca_fig = _plot_latent_trajectory(pca_2d, mode, step_idx)

    return orig_vis, cf_vis, zoom_crop, status_md, oracle_fig, vlm_fig, pca_fig


def build_app() -> gr.Blocks:
    default_scene = SCENE_LABELS[0] if SCENE_LABELS else None
    default_color = SCENE_METAS[default_scene]["target_class"] if default_scene else "red"

    with gr.Blocks(title="Causal VLM Counterfactuals") as demo:
        gr.Markdown(
            "# Counterfactual Scene Surgery & VLM Robustness Sandbox\n"
            "Compare **Causal / De-confounded** vs. **Naive Linear** latent interventions on CLEVR-CoGenT `valB` scenes."
        )

        with gr.Row():
            run_mode = gr.Radio(
                choices=["Cached Demo Mode", "Live Local Mode"],
                value="Cached Demo Mode",
                label="Execution Mode",
            )
            scene_dropdown = gr.Dropdown(
                choices=SCENE_LABELS,
                value=default_scene,
                label="valB Scene",
            )
            vlm_dropdown = gr.Dropdown(
                choices=list(VLM_OPTIONS.keys()),
                value="Qwen2.5-VL-3B (4-bit)",
                label="VLM Probe",
            )

        with gr.Row():
            steering_radio = gr.Radio(
                choices=list(STEERING_OPTIONS.keys()),
                value="Causal / De-confounded",
                label="Steering Method",
            )
            target_color_dropdown = gr.Dropdown(
                choices=list(COLORS),
                value=default_color,
                label="Target Color",
            )
            alpha_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                step=0.125,
                value=0.0,
                label="Counterfactual Strength (alpha)",
            )

        status_md = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Row():
                    orig_img = gr.Image(label="Original Scene (224x224)", type="pil")
                    cf_img = gr.Image(label="Counterfactual Scene I(alpha)", type="pil")
                    crop_img = gr.Image(label="Zoomed 64x64 Crop", type="pil")
                oracle_plot = gr.Plot(label="Attribute Oracle Confidence")

            with gr.Column(scale=5):
                vlm_plot = gr.Plot(label="VLM Decision Boundary Curve")
                pca_plot = gr.Plot(label="2D Latent Space Trajectory (PCA)")

        controls = [
            run_mode,
            scene_dropdown,
            vlm_dropdown,
            steering_radio,
            target_color_dropdown,
            alpha_slider,
        ]
        outputs = [
            orig_img,
            cf_img,
            crop_img,
            status_md,
            oracle_plot,
            vlm_plot,
            pca_plot,
        ]

        scene_dropdown.change(
            fn=on_scene_change,
            inputs=[scene_dropdown],
            outputs=[target_color_dropdown],
        ).then(fn=render_step, inputs=controls, outputs=outputs)

        for ctrl in (run_mode, vlm_dropdown, steering_radio, target_color_dropdown, alpha_slider):
            ctrl.change(fn=render_step, inputs=controls, outputs=outputs)

        demo.load(fn=render_step, inputs=controls, outputs=outputs)

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch()
