"""Interactive Counterfactual Scene Surgery & VLM Robustness Sandbox (Gradio v2.2)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

if importlib.util.find_spec("spaces") is not None:
    import spaces

    @spaces.GPU
    def _zerogpu_ready() -> None:
        return None

COLORS = ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow")
SHAPES = ("cube", "cylinder", "sphere")
MATERIALS = ("metal", "rubber")
COLOR_TO_ID = {name: idx for idx, name in enumerate(COLORS)}
SHAPE_TO_ID = {name: idx for idx, name in enumerate(SHAPES)}
MATERIAL_TO_ID = {name: idx for idx, name in enumerate(MATERIALS)}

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
CLICK_MODES = [
    "Select Object",
    "Move Selected Object (Live)",
    "Insert New Object (Live)",
]
VQA_TEMPLATES = [
    "Scene Default",
    "Is there a [color] [shape] in the image?",
    "Is the [color] [shape] left of the [color2] [shape2]?",
]
MANIFOLD_VIEWS = [
    "Color vs. Shape (Confounding)",
    "Shape 2D Plane (Cube / Cylinder / Sphere)",
    "Color 2D Plane (All 8 Colors)",
    "Custom X / Y Axes",
]
AXES_OPTIONS = ["Color", "Shape", "Material"]

CLEVR_HEX = {
    "blue": "#3b82f6",
    "brown": "#92400e",
    "cyan": "#06b6d4",
    "gray": "#94a3b8",
    "green": "#22c55e",
    "purple": "#a855f7",
    "red": "#ef4444",
    "yellow": "#eab308",
}
SHAPE_HEX = {
    "cube": "#38bdf8",
    "cylinder": "#f97316",
    "sphere": "#a855f7",
}

INTRO_MD = """
### What Is This Sandbox?
Standard Vision-Language Model (VLM) benchmarks evaluate models on static images, making it hard to tell whether a VLM genuinely perceives an object's attributes or relies on memorized dataset shortcuts. This sandbox lets you perform **surgical, object-level counterfactual edits** on [CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/) scenes and watch how a VLM's predictions respond in real time.

### Why Does Naive Linear Steering Morph Cubes Into Cylinders?
This behavior is **not** artificially injected—it emerges naturally when an object-level generative model ($\beta$-VAE) is trained on **CLEVR-CoGenT Condition A (`trainA`)**, where color and shape are strictly confounded:
- In `trainA`, **cubes** only appear in `{gray, blue, brown, yellow}`, **cylinders** only appear in `{red, green, purple, cyan}`, and **spheres** appear in all 8 colors.
- **Naive Linear Steering** shifts an object's latent vector along the standard difference of class means ($\mu_{\text{red}} - \mu_{\text{not red}}$). Because `trainA` contains **zero red or cyan cubes**, that direction absorbs cylinder geometry—causing **97.0% of cubes to physically morph into cylinders** when steered toward `red` or `cyan`.
- **Causal / De-confounded Steering** applies covariance whitening ($\Sigma_Z^{-1}\operatorname{Cov}(Z, y)$) followed by Gram-Schmidt orthogonalization against non-target attributes (shape & material), isolating pure color edits (**90.5% color-flip accuracy** with only **16.5% shape leakage**, verified by an unconfounded grayscale ResNet-18 shape oracle).

### How to Use This App
- **Cached Demo Mode (Default here on Hugging Face Spaces):** Instant zero-GPU playback across 10 curated scenes (38 pre-computed trajectories). Click any highlighted object (green = active, cyan = cached), toggle between **Causal** and **Naive** steering, drag the **Counterfactual Strength ($\alpha$)** slider (or click points on the 2D Latent Manifold), and open the bottom accordions to inspect the **VLM Decision Boundary Curve** and **Attribute Oracle** distributions.
- **Live Local Mode (Run locally on Apple Silicon MLX or CUDA):** Unlocks real-time neural rendering and live VLM inference (`Qwen2.5-VL-3B` & `PaliGemma-3B`). Edit color, shape, and material simultaneously; relocate or insert new objects with shadow-aware Telea inpainting; click anywhere on the **2D Latent Manifold** (including **Shape 2D Plane** and **Color 2D Plane**) to invert coordinates into custom object blends; and test custom VQA questions on the fly.
"""

CUSTOM_CSS = """
.hidden-bridge { display: none !important; }
.unified-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 12px 14px;
    background: var(--background-fill-secondary);
    color: var(--body-text-color);
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
}
.kpi-box {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 9px 11px;
    background: var(--background-fill-primary);
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--body-text-color-subdued);
    text-transform: uppercase;
    letter-spacing: 0.03em;
    display: flex;
    align-items: center;
    gap: 5px;
}
.kpi-val {
    margin-top: 5px;
    font-size: 13px;
    color: var(--body-text-color);
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 11px;
    color: #ffffff;
}
.tip {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #334155;
    color: #e2e8f0;
    font-size: 10px;
    font-weight: 700;
    cursor: help;
    text-transform: none;
    letter-spacing: 0;
}
#floating-tip {
    position: fixed;
    display: none;
    max-width: 280px;
    padding: 8px 10px;
    border-radius: 8px;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    font-size: 11.5px;
    font-weight: 400;
    line-height: 1.4;
    z-index: 10000;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.5);
    pointer-events: none;
    white-space: normal;
}
.glossary-bar {
    font-size: 12px;
    color: var(--body-text-color-subdued);
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    padding: 4px 2px;
}
.match-btn {
    align-self: stretch !important;
    min-height: 44px !important;
}
"""

PLOTLY_CLICK_HEAD = """
<script>
(function() {
  const WIDGET_TIPS = {
    "mode-radio": "Cached Demo Mode plays back pre-computed trajectories with zero GPU. Live Local Mode runs the VAE, U-Net blender, and VLM live on your machine.",
    "scene-dd": "Choose a CLEVR-CoGenT scene. 'valA' scenes contain Condition A cubes steered toward out-of-distribution red/cyan colors.",
    "vlm-dd": "Select which Vision-Language Model's next-token Yes/No probabilities are displayed and probed.",
    "steering-radio": "Causal uses covariance whitening + orthogonalization to change only the target attribute. Naive uses raw mean-difference, leaking correlated shapes.",
    "vqa-template-dd": "Pick a structured visual question template or edit the question text directly when running in Live Local Mode.",
    "question-box": "The binary prompt fed to the VLM alongside the counterfactual image. Editable in Live Local Mode.",
    "run-vlm-btn": "Score the current counterfactual canvas against the active VQA question using the live VLM (requires Live Local Mode).",
    "click-mode-radio": "Select Object picks an object on the canvas. Move and Insert work in Live Local Mode using shadow-aware Telea inpainting.",
    "reset-btn": "Restore all objects in the current scene to their original positions, attributes, and alpha=0.0.",
    "canvas-box": "Edited 224x224 scene. Green box = selected object; cyan boxes = other objects with cached trajectories. Click an object to inspect or edit it.",
    "orig-box": "Unmodified ground-truth 224x224 CLEVR-CoGenT scene for direct side-by-side comparison.",
    "crop-box": "Zoomed 64x64 view of the selected object crop decoded from the VAE before full-scene blending.",
    "target-color-dd": "Target color for counterfactual steering. In Cached Demo Mode, choose from the pre-cached target colors shown in the top-left card.",
    "target-shape-dd": "Target geometry (cube, cylinder, sphere) for simultaneous multi-attribute steering in Live Local Mode.",
    "target-mat-dd": "Target surface finish (shiny metal vs. matte rubber) for multi-attribute steering in Live Local Mode.",
    "alpha-slider": "Interpolation strength from 0.0 (original object) to 1.0 (full counterfactual edit). Watch the VLM probability flip as alpha increases.",
    "dx-slider": "Horizontal shift in pixels relative to the object's original position (Live Local Mode).",
    "dy-slider": "Vertical shift in pixels relative to the object's original position (Live Local Mode).",
    "manifold-view-dd": "Choose which 2D projection of the 32D VAE latent space to visualize (Live Local Mode).",
    "manifold-plot": "2D projection of object latents over a KDE density background. Click cached dots to snap alpha, or click anywhere in Live Mode to decode that point.",
    "vlm-accordion": "Expand to see how P(Yes) evolves across alpha=0.0 to 1.0 and compare the Decision Flip Threshold (alpha*) between Causal and Naive steering.",
    "oracle-accordion": "Expand to inspect the unconfounded ResNet-18 Oracle's full probability distribution over Shape (from grayscale) and Top-4 Colors (from RGB)."
  };

  function ensureFloatingTip() {
    let el = document.getElementById("floating-tip");
    if (!el) {
      el = document.createElement("div");
      el.id = "floating-tip";
      document.body.appendChild(el);
    }
    return el;
  }

  function positionTip(tipEl, clientX, clientY) {
    const pad = 12;
    tipEl.style.display = "block";
    const rect = tipEl.getBoundingClientRect();
    let left = clientX + pad;
    let top = clientY + pad;
    if (left + rect.width > window.innerWidth - 8) {
      left = Math.max(8, clientX - rect.width - pad);
    }
    if (top + rect.height > window.innerHeight - 8) {
      top = Math.max(8, clientY - rect.height - pad);
    }
    tipEl.style.left = left + "px";
    tipEl.style.top = top + "px";
  }

  function bindAll() {
    const tipEl = ensureFloatingTip();

    Object.entries(WIDGET_TIPS).forEach(([id, text]) => {
      const root = document.getElementById(id);
      if (!root || root.dataset.tipAttached === "1") return;
      root.dataset.tipAttached = "1";
      const headerTarget =
        root.querySelector("label, .label-wrap, [data-testid='block-label'], button") || root;
      headerTarget.setAttribute("data-tip", text);
    });

    if (!document.body.dataset.globalTipBound) {
      document.body.dataset.globalTipBound = "1";
      document.addEventListener("mousemove", function(e) {
        const target = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
        if (!target) {
          tipEl.style.display = "none";
          return;
        }
        const msg = target.getAttribute("data-tip");
        if (!msg) {
          tipEl.style.display = "none";
          return;
        }
        tipEl.textContent = msg;
        positionTip(tipEl, e.clientX, e.clientY);
      });
      document.addEventListener("mouseleave", function() {
        tipEl.style.display = "none";
      });
    }

    const plotEl = document.querySelector("#manifold-plot .js-plotly-plot");
    if (!plotEl || plotEl.dataset.clickBound === "1") return;
    if (typeof plotEl.on !== "function") return;
    plotEl.dataset.clickBound = "1";
    plotEl.on("plotly_click", function(data) {
      if (!data || !data.points || !data.points.length) return;
      const pt = data.points[0];
      const input = document.querySelector("#manifold-click-box textarea, #manifold-click-box input");
      if (!input) return;
      const payload = JSON.stringify({x: pt.x, y: pt.y, ts: Date.now()});
      const setter = Object.getOwnPropertyDescriptor(
        input.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype,
        "value"
      ).set;
      setter.call(input, payload);
      input.dispatchEvent(new Event("input", {bubbles: true}));
      input.dispatchEvent(new Event("change", {bubbles: true}));
    });
  }

  setInterval(bindAll, 500);
})();
</script>
"""

_LIVE_STATE: dict[str, object] = {
    "steerer": None,
    "oracle": None,
    "projector": None,
    "prototypes": None,
    "probes": {},
}


def is_live_available() -> bool:
    has_ckpts = (
        (CHECKPOINT_DIR / "object_vae.pt").exists()
        and (CHECKPOINT_DIR / "scene_blender.pt").exists()
        and (CHECKPOINT_DIR / "attribute_oracle_v2.pt").exists()
    )
    has_torch = importlib.util.find_spec("torch") is not None
    has_vlm = (
        importlib.util.find_spec("mlx_vlm") is not None
        or importlib.util.find_spec("transformers") is not None
    )
    return has_ckpts and has_torch and has_vlm


def load_cache_index() -> tuple[list[str], dict[str, dict], np.ndarray]:
    if not CACHE_DIR.exists():
        return [], {}, np.zeros((0, 2), dtype=np.float64)

    labels: list[str] = []
    metas: dict[str, dict] = {}
    all_pts: list[list[float]] = []

    for scene_dir in sorted(CACHE_DIR.glob("scene_*")):
        meta_path = scene_dir / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        obj = meta["target_object"]
        split = meta.get("split", "valB")
        n_cached_objs = len(meta.get("cached_edits", {}))
        label = (
            f"{meta['scene_id']} [{split}] — {obj['color']} {obj['shape']} "
            f"({n_cached_objs} cached objs)"
        )
        labels.append(label)
        metas[label] = meta
        for color_map in meta.get("cached_edits", {}).values():
            for entry in color_map.values():
                all_pts.extend(entry["pca_2d"]["causal"])
                all_pts.extend(entry["pca_2d"]["naive"])

    pts_arr = np.asarray(all_pts, dtype=np.float64) if all_pts else np.zeros((0, 2))
    return labels, metas, pts_arr


SCENE_LABELS, SCENE_METAS, CACHED_PCA_POINTS = load_cache_index()
LIVE_AVAILABLE = is_live_available()


def _get_live_bundle():
    if _LIVE_STATE["steerer"] is None:
        from src.eval.attribute_oracle import load_oracle
        from src.models.latent_steering import (
            LatentSteerer,
            SemanticManifoldProjector,
            extract_latents_and_labels,
        )
        from src.models.scene_editor import build_combo_prototypes
        from src.utils import get_device

        device = get_device()
        steerer = LatentSteerer.from_checkpoints(
            vae_ckpt=CHECKPOINT_DIR / "object_vae.pt",
            blender_ckpt=CHECKPOINT_DIR / "scene_blender.pt",
            train_index_path=Path("data/processed/trainA_index.json"),
            steering_ckpt=CHECKPOINT_DIR / "steering_directions.pt",
            device=device,
        )
        oracle = load_oracle(CHECKPOINT_DIR / "attribute_oracle_v2.pt", device)

        z_a, lbl_a = extract_latents_and_labels(
            steerer.vae,
            Path("data/processed/valA_index.json"),
            device,
            max_samples=1000,
        )
        z_b, lbl_b = extract_latents_and_labels(
            steerer.vae,
            Path("data/processed/valB_index.json"),
            device,
            max_samples=1000,
        )
        z_ref = np.concatenate([z_a, z_b], axis=0)
        lbl_ref = {k: np.concatenate([lbl_a[k], lbl_b[k]], axis=0) for k in lbl_a}
        projector = SemanticManifoldProjector(steerer.directions, z_ref, lbl_ref)
        prototypes = build_combo_prototypes(
            steerer.vae,
            [Path("data/processed/valA_index.json"), Path("data/processed/valB_index.json")],
            device,
            max_per_split=1500,
        )
        _LIVE_STATE["device"] = device
        _LIVE_STATE["steerer"] = steerer
        _LIVE_STATE["oracle"] = oracle
        _LIVE_STATE["projector"] = projector
        _LIVE_STATE["prototypes"] = prototypes

    return (
        _LIVE_STATE["steerer"],
        _LIVE_STATE["oracle"],
        _LIVE_STATE["projector"],
        _LIVE_STATE["prototypes"],
        _LIVE_STATE["device"],
    )


def _get_live_probe(model_id: str):
    probes = _LIVE_STATE["probes"]
    if model_id not in probes:
        from src.eval.vlm_runner import VLMProbe

        probes[model_id] = VLMProbe(model_id)
    return probes[model_id]


def _init_scene_graph(meta: dict) -> dict:
    objs = []
    for idx, obj in enumerate(meta["objects"]):
        bbox = [int(v) for v in obj["bbox"]]
        objs.append(
            {
                "id": idx,
                "orig_bbox": list(bbox),
                "cur_bbox": list(bbox),
                "orig_color": obj["color"],
                "orig_shape": obj["shape"],
                "orig_material": obj["material"],
                "cur_color": obj["color"],
                "cur_shape": obj["shape"],
                "cur_material": obj["material"],
                "dx": 0,
                "dy": 0,
                "crop_t": None,
                "latent": None,
                "modified": False,
                "is_inserted": False,
            }
        )
    return {"scene_id": meta["scene_id"], "objects": objs}


def _relative_move_bounds(orig_bbox: list[int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in orig_bbox]
    return -x1, 224 - x2, -y1, 224 - y2


def _get_cached_entry(meta: dict, obj_idx: int, target_color: str) -> tuple[dict, int, str]:
    edits = meta.get("cached_edits", {})
    obj_key = str(obj_idx)
    if obj_key not in edits:
        obj_key = str(meta["default_obj_idx"])
    color_map = edits[obj_key]
    chosen_color = target_color if target_color in color_map else next(iter(color_map.keys()))
    return color_map[chosen_color], int(obj_key), chosen_color


def _extract_strip_frame(strip_path: Path, step_idx: int) -> Image.Image:
    with Image.open(strip_path) as strip:
        left = step_idx * 224
        return strip.crop((left, 0, left + 224, 224)).convert("RGB")


def _zoom_crop(scene_pil: Image.Image, bbox: list[int]) -> Image.Image:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    crop = scene_pil.crop((x1, y1, x2, y2)).resize((64, 64), Image.Resampling.BICUBIC)
    return crop.resize((224, 224), Image.Resampling.NEAREST)


def _draw_canvas_bboxes(
    pil_img: Image.Image,
    graph_objects: list[dict],
    selected_idx: int,
    cached_obj_ids: set[int] | None,
) -> Image.Image:
    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    for idx, obj in enumerate(graph_objects):
        x1, y1, x2, y2 = [int(v) for v in obj["cur_bbox"]]
        if idx == selected_idx:
            draw.rectangle([x1, y1, x2, y2], outline="#10b981", width=2)
        elif cached_obj_ids is not None and idx in cached_obj_ids:
            draw.rectangle([x1, y1, x2, y2], outline="#38bdf8", width=2)
        elif obj.get("is_inserted", False) or obj.get("modified", False):
            draw.rectangle([x1, y1, x2, y2], outline="#f59e0b", width=1)
        else:
            draw.rectangle([x1, y1, x2, y2], outline="#64748b", width=1)
    return vis


def _format_question(
    meta: dict,
    obj: dict,
    template: str,
    target_color: str,
    target_shape: str,
    color2: str,
    shape2: str,
) -> str:
    c1 = meta["default_target_color"] if target_color == "(Keep)" else target_color
    s1 = obj["orig_shape"] if target_shape == "(Keep)" else target_shape
    if template == "Scene Default":
        return f"Is there a {c1} {obj['orig_shape']} in the image? Answer yes or no."
    if template == VQA_TEMPLATES[1]:
        return f"Is there a {c1} {s1} in the image? Answer yes or no."
    return f"Is the {c1} {s1} left of the {color2} {shape2}? Answer yes or no."


def _tip(text: str) -> str:
    safe = text.replace('"', "&quot;")
    return f'<span class="tip" data-tip="{safe}">?</span>'


def _build_unified_card_html(
    obj: dict,
    vlm_label: str,
    p_yes: float,
    p_no: float,
    pred_color: str,
    pred_shape: str,
    pred_mat: str,
    causal_flip: float | None,
    naive_flip: float | None,
    gap: float,
    mode_note: str,
) -> str:
    cx = (obj["cur_bbox"][0] + obj["cur_bbox"][2]) // 2
    cy = (obj["cur_bbox"][1] + obj["cur_bbox"][3]) // 2
    vlm_ans = "YES" if p_yes >= p_no else "NO"
    vlm_bg = "#0d9488" if vlm_ans == "YES" else "#d97706"
    preserved = pred_shape == obj["orig_shape"]
    oracle_bg = "#16a34a" if preserved else "#dc2626"
    oracle_txt = "Preserved" if preserved else "Leaked"
    c_flip = f"{causal_flip:.2f}" if causal_flip is not None else "None"
    n_flip = f"{naive_flip:.2f}" if naive_flip is not None else "None"

    t_obj = _tip("Original attributes vs. current Oracle-verified attributes and (x, y) center of the selected object.")
    t_vlm = _tip("Binary Yes/No probability extracted from the VLM's next-token logits on the current counterfactual image.")
    t_ora = _tip("Dual-branch ResNet-18 Oracle: predicts Color from RGB and Shape/Material strictly from Grayscale. 'Leaked' means the object's physical geometry morphed into a different shape.")
    t_gap = _tip("alpha* is the Decision Flip Threshold (first alpha where VLM flips from No to Yes). Delta-P is |P_causal(Yes) - P_naive(Yes)| at the current alpha.")

    return f"""
    <div class="unified-card">
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Selected Object ({mode_note}) {t_obj}</div>
          <div class="kpi-val">
            <span>{obj['orig_color']} {obj['orig_shape']} → <b>{pred_color} {pred_shape}</b> ({pred_mat})</span>
            <span style="color:var(--body-text-color-subdued);font-size:12px;">Center ({cx}, {cy})</span>
          </div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">VLM Prediction ({vlm_label}) {t_vlm}</div>
          <div class="kpi-val">
            <span class="badge" style="background:{vlm_bg};">{vlm_ans}</span>
            <span>P(Yes)=<b>{p_yes:.3f}</b> | P(No)=<b>{p_no:.3f}</b></span>
          </div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Oracle Verification {t_ora}</div>
          <div class="kpi-val">
            <span class="badge" style="background:{oracle_bg};">{oracle_txt}</span>
            <span><b>{pred_color} {pred_shape}</b> (orig: {obj['orig_shape']})</span>
          </div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Causal vs. Naive Gap {t_gap}</div>
          <div class="kpi-val">
            <span>Causal α*=<b>{c_flip}</b> | Naive α*=<b>{n_flip}</b> | ΔP=<b>{gap:.3f}</b></span>
          </div>
        </div>
      </div>
    </div>
    """


def _build_glossary_html() -> str:
    items = [
        ("Execution Mode", "Cached Demo Mode plays back pre-rendered trajectories on CPU. Live Local Mode runs the VAE, U-Net blender, and VLM live on Apple Silicon or CUDA."),
        ("Steering Method", "Causal applies covariance whitening + Gram-Schmidt orthogonalization to isolate one attribute. Naive uses raw mean-difference, absorbing Condition A's color-shape correlation."),
        ("Strength (α) & α*", "α interpolates from 0.0 (original) to 1.0 (full edit). α* is the Decision Flip Threshold—the first α step where the VLM flips its Yes/No prediction."),
        ("2D Latent Manifold", "Projects 32D object latents onto 2D. Click cached trajectory dots to snap α, or click anywhere in Live Local Mode to invert coordinates and decode that object blend."),
        ("Canvas Click Modes", "Select clicks an object (green = active, cyan = cached). Move & Insert work in Live Local Mode using shadow-aware Telea inpainting."),
        ("Bottom Plots", "Expand the two accordions below the manifold to inspect the full VLM probability curve across α and the unconfounded grayscale/RGB Oracle confidence bars."),
    ]
    spans = "".join(f"<span><b>{name}</b> {_tip(desc)}</span>" for name, desc in items)
    return f'<div class="glossary-bar"><span>Hover for guide:</span> {spans}</div>'


def _plot_vlm_boundary_plotly(
    alphas: list[float],
    causal_curve: dict,
    naive_curve: dict,
    alpha_val: float,
    vlm_label: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=alphas,
            y=causal_curve["p_yes"],
            mode="lines+markers",
            name="Causal P(Yes)",
            line=dict(color="#14b8a6", width=2.8),
            marker=dict(size=7),
            customdata=causal_curve["p_no"],
            hovertemplate="alpha=%{x:.3f}<br>P(Yes)=%{y:.3f}<br>P(No)=%{customdata:.3f}<extra>Causal</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=alphas,
            y=naive_curve["p_yes"],
            mode="lines+markers",
            name="Naive P(Yes)",
            line=dict(color="#f97316", width=2.4, dash="dash"),
            marker=dict(size=7, symbol="square"),
            customdata=naive_curve["p_no"],
            hovertemplate="alpha=%{x:.3f}<br>P(Yes)=%{y:.3f}<br>P(No)=%{customdata:.3f}<extra>Naive</extra>",
        )
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#94a3b8", opacity=0.6)
    fig.add_vline(x=alpha_val, line_color="#e2e8f0", line_width=2)

    if causal_curve.get("flip_alpha") is not None:
        fig.add_vline(
            x=causal_curve["flip_alpha"],
            line_dash="dashdot",
            line_color="#14b8a6",
            annotation_text=f"Causal a*={causal_curve['flip_alpha']:.2f}",
            annotation_position="top left",
        )
    if naive_curve.get("flip_alpha") is not None:
        fig.add_vline(
            x=naive_curve["flip_alpha"],
            line_dash="dashdot",
            line_color="#f97316",
            annotation_text=f"Naive a*={naive_curve['flip_alpha']:.2f}",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title=f"VLM Decision Boundary — {vlm_label}",
        xaxis_title="Counterfactual Strength (alpha)",
        yaxis_title="P(Yes)",
        yaxis=dict(range=[-0.05, 1.05]),
        xaxis=dict(range=[-0.03, 1.03]),
        height=270,
        margin=dict(l=45, r=15, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
    )
    return fig


def _plot_oracle_plotly(color_probs: list[float], shape_probs: list[float]) -> go.Figure:
    top_idx = np.argsort(color_probs)[::-1][:4]
    top_colors = [COLORS[i] for i in top_idx]
    top_vals = [color_probs[i] for i in top_idx]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Shape Distribution (Grayscale)", "Top-4 Color Distribution (RGB)"),
    )
    fig.add_trace(
        go.Bar(
            x=list(SHAPES),
            y=shape_probs,
            name="Shape Probability",
            marker_color="#3b82f6",
            hovertemplate="%{x}: %{y:.3f}<extra>Shape</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=top_colors,
            y=top_vals,
            name="Color Probability",
            marker_color="#14b8a6",
            hovertemplate="%{x}: %{y:.3f}<extra>Color</extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(range=[0.0, 1.05], row=1, col=1)
    fig.update_yaxes(range=[0.0, 1.05], row=1, col=2)
    fig.update_layout(
        height=240,
        margin=dict(l=40, r=15, t=44, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
    )
    return fig


def _build_manifold_plotly(
    bg_coords: np.ndarray,
    bg_labels: dict[str, np.ndarray] | None,
    color_by: str | None,
    causal_pts: np.ndarray,
    naive_pts: np.ndarray,
    current_uv: tuple[float, float],
    x_label: str,
    y_label: str,
    is_cached_mode: bool,
    alphas: list[float],
) -> go.Figure:
    all_pts = np.vstack([bg_coords, causal_pts, naive_pts, np.array([[current_uv[0], current_uv[1]]])])
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    pad_x = 0.22 * (x_max - x_min + 1e-6)
    pad_y = 0.22 * (y_max - y_min + 1e-6)
    xs = np.linspace(x_min - pad_x, x_max + pad_x, 60)
    ys = np.linspace(y_min - pad_y, y_max + pad_y, 60)
    xx, yy = np.meshgrid(xs, ys)

    fig = go.Figure()
    if len(bg_coords) >= 5:
        sub_kde = bg_coords[:: max(1, len(bg_coords) // 1500)]
        kde = gaussian_kde(sub_kde.T)
        density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        fig.add_trace(
            go.Contour(
                x=xs,
                y=ys,
                z=density,
                colorscale="Blues",
                showscale=False,
                opacity=0.38,
                contours=dict(showlines=False),
                hovertemplate=f"{x_label}=%{{x:.2f}}<br>{y_label}=%{{y:.2f}}<extra>Click to invert</extra>",
                name="Density",
            )
        )

        step = max(1, len(bg_coords) // 450)
        sub_c = bg_coords[::step]
        if bg_labels is not None and color_by == "shape":
            sub_s = bg_labels["shape"][::step]
            for s_idx, s_name in enumerate(SHAPES):
                m = sub_s == s_idx
                if m.any():
                    fig.add_trace(
                        go.Scatter(
                            x=sub_c[m, 0],
                            y=sub_c[m, 1],
                            mode="markers",
                            name=s_name.capitalize(),
                            marker=dict(size=5, color=SHAPE_HEX[s_name], opacity=0.55),
                            hovertemplate=f"{s_name}<br>u=%{{x:.2f}}, v=%{{y:.2f}}<extra></extra>",
                        )
                    )
        elif bg_labels is not None and color_by == "color":
            sub_col = bg_labels["color"][::step]
            for c_idx, c_name in enumerate(COLORS):
                m = sub_col == c_idx
                if m.any():
                    fig.add_trace(
                        go.Scatter(
                            x=sub_c[m, 0],
                            y=sub_c[m, 1],
                            mode="markers",
                            name=c_name.capitalize(),
                            marker=dict(size=5, color=CLEVR_HEX[c_name], opacity=0.65),
                            hovertemplate=f"{c_name}<br>u=%{{x:.2f}}, v=%{{y:.2f}}<extra></extra>",
                        )
                    )
        else:
            fig.add_trace(
                go.Scatter(
                    x=sub_c[:, 0],
                    y=sub_c[:, 1],
                    mode="markers",
                    marker=dict(size=4, color="#94a3b8", opacity=0.35),
                    name="Objects",
                    hovertemplate=f"u=%{{x:.2f}}, v=%{{y:.2f}}<extra>Object</extra>",
                )
            )

    ring_line = dict(width=1.5, color="#f8fafc") if is_cached_mode else dict(width=0)
    fig.add_trace(
        go.Scatter(
            x=naive_pts[:, 0],
            y=naive_pts[:, 1],
            mode="lines+markers",
            name="Naive" + (" (Cached)" if is_cached_mode else ""),
            line=dict(color="#f97316", width=2.2, dash="dash"),
            marker=dict(size=7, symbol="square", line=ring_line),
            customdata=alphas,
            hovertemplate="alpha=%{customdata:.2f}<br>u=%{x:.2f}, v=%{y:.2f}<extra>Naive</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=causal_pts[:, 0],
            y=causal_pts[:, 1],
            mode="lines+markers",
            name="Causal" + (" (Cached)" if is_cached_mode else ""),
            line=dict(color="#14b8a6", width=2.8),
            marker=dict(size=8, symbol="circle", line=ring_line),
            customdata=alphas,
            hovertemplate="alpha=%{customdata:.2f}<br>u=%{x:.2f}, v=%{y:.2f}<extra>Causal</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[causal_pts[0, 0]],
            y=[causal_pts[0, 1]],
            mode="markers",
            name="z(0)",
            marker=dict(size=9, color="#f8fafc", line=dict(width=2, color="#0f172a")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_uv[0]],
            y=[current_uv[1]],
            mode="markers",
            name="Current",
            marker=dict(size=15, symbol="star", color="#f43f5e", line=dict(width=1, color="#ffffff")),
        )
    )

    title_suffix = "Click cached dots to snap" if is_cached_mode else "Click anywhere to invert live"
    fig.update_layout(
        title=f"2D Latent Manifold ({title_suffix})",
        xaxis_title=x_label,
        yaxis_title=y_label,
        xaxis=dict(range=[x_min - pad_x, x_max + pad_x]),
        yaxis=dict(range=[y_min - pad_y, y_max + pad_y]),
        height=400,
        margin=dict(l=48, r=15, t=44, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
    )
    return fig


def _score_crop_oracle(oracle, crop_t, device) -> tuple[list[float], list[float], str, str, str]:
    import torch
    import torch.nn.functional as F

    c_in = crop_t.unsqueeze(0).to(device) if crop_t.dim() == 3 else crop_t.to(device)
    with torch.no_grad():
        logits = oracle(c_in)
    c_probs = F.softmax(logits["color"], dim=1)[0].cpu().tolist()
    s_probs = F.softmax(logits["shape"], dim=1)[0].cpu().tolist()
    m_probs = F.softmax(logits["material"], dim=1)[0].cpu().tolist()
    return (
        c_probs,
        s_probs,
        COLORS[int(np.argmax(c_probs))],
        SHAPES[int(np.argmax(s_probs))],
        MATERIALS[int(np.argmax(m_probs))],
    )


def _select_live_basis(
    projector,
    manifold_view: str,
    x_axis_label: str,
    y_axis_label: str,
    tc: str | None,
    ts: str | None,
    tm: str | None,
) -> tuple[np.ndarray, str, str, str | None]:
    if manifold_view == MANIFOLD_VIEWS[1]:
        basis = projector.build_attribute_plane("shape", mode="causal")
        return basis, "Shape Plane PC1", "Shape Plane PC2", "shape"
    if manifold_view == MANIFOLD_VIEWS[2]:
        basis = projector.build_attribute_plane("color", mode="causal")
        return basis, "Color Plane PC1", "Color Plane PC2", "color"
    if manifold_view == MANIFOLD_VIEWS[0]:
        basis = projector.build_basis("color", "shape", x_class=tc, y_class=ts, mode="causal")
        x_t = f"Color ({tc})" if tc else "Color"
        y_t = f"Shape ({ts})" if ts else "Shape"
        return basis, x_t, y_t, "shape"

    x_ax, y_ax = x_axis_label.lower(), y_axis_label.lower()
    x_cls = tc if x_ax == "color" else (ts if x_ax == "shape" else tm)
    y_cls = tc if y_ax == "color" else (ts if y_ax == "shape" else tm)
    basis = projector.build_basis(x_ax, y_ax, x_class=x_cls, y_class=y_cls, mode="causal")
    x_t = f"{x_axis_label} ({x_cls})" if x_cls else x_axis_label
    y_t = f"{y_axis_label} ({y_cls})" if y_cls else y_axis_label
    return basis, x_t, y_t, ("shape" if "shape" in (x_ax, y_ax) else "color")


def render_sandbox(
    run_mode: str,
    scene_label: str,
    vlm_label: str,
    steering_label: str,
    target_color: str,
    target_shape: str,
    target_material: str,
    alpha_val: float,
    dx_val: int,
    dy_val: int,
    manifold_view: str,
    x_axis_label: str,
    y_axis_label: str,
    selected_idx: int,
    question_text: str,
    scene_graph: dict,
    live_state: dict,
):
    meta = SCENE_METAS[scene_label]
    scene_dir = CACHE_DIR / meta["scene_id"]
    model_id = VLM_OPTIONS[vlm_label]
    mode = STEERING_OPTIONS[steering_label]
    step_idx = max(0, min(8, int(round(alpha_val / 0.125))))

    graph = scene_graph if (scene_graph and scene_graph.get("scene_id") == meta["scene_id"]) else _init_scene_graph(meta)
    objects = graph["objects"]
    sel_idx = max(0, min(len(objects) - 1, int(selected_idx)))
    sel_obj = objects[sel_idx]
    orig_pil = Image.open(scene_dir / "original.png").convert("RGB")
    state = dict(live_state or {})

    cached_entry, cached_obj_idx, cached_color = _get_cached_entry(meta, sel_idx, target_color)
    alphas = cached_entry["alphas"]
    causal_curve = cached_entry["vlm_curves"][model_id]["causal"]
    naive_curve = cached_entry["vlm_curves"][model_id]["naive"]
    active_curve = causal_curve if mode == "causal" else naive_curve

    if run_mode == "Live Local Mode" and LIVE_AVAILABLE:
        from src.models.scene_editor import composite_scene_graph

        steerer, oracle, projector, _, device = _get_live_bundle()
        tc = None if target_color == "(Keep)" else target_color
        ts = None if target_shape == "(Keep)" else target_shape
        tm = None if target_material == "(Keep)" else target_material

        if state.get("source") == "manifold" and state.get("z_cur") is not None:
            z_cur = state["z_cur"]
            crop_t = state["crop_t"]
            sel_obj["crop_t"] = crop_t
            sel_obj["latent"] = z_cur
            sel_obj["modified"] = True
        elif state.get("source") == "insert":
            crop_t = sel_obj["crop_t"]
            z_cur = sel_obj["latent"]
        else:
            if not sel_obj["is_inserted"]:
                edit = steerer.generate_multi_attribute_edit(
                    scene_img=orig_pil,
                    bbox=sel_obj["orig_bbox"],
                    mask=None,
                    target_color=tc,
                    target_shape=ts,
                    target_material=tm,
                    mode=mode,
                    alpha=alpha_val,
                )
                crop_t = edit["crop"]
                z_cur = edit["latent"]
                is_edited = alpha_val > 0.0 or dx_val != 0 or dy_val != 0
                if is_edited or sel_obj["modified"]:
                    sel_obj["crop_t"] = crop_t
                    sel_obj["latent"] = z_cur
                    sel_obj["modified"] = is_edited or sel_obj["modified"]
            else:
                crop_t = sel_obj["crop_t"]
                z_cur = sel_obj["latent"]

            sel_obj["dx"] = int(dx_val)
            sel_obj["dy"] = int(dy_val)
            x1, y1, x2, y2 = sel_obj["orig_bbox"]
            w, h = x2 - x1, y2 - y1
            nx1 = max(0, min(224 - w, x1 + int(dx_val)))
            ny1 = max(0, min(224 - h, y1 + int(dy_val)))
            sel_obj["cur_bbox"] = [nx1, ny1, nx1 + w, ny1 + h]

        cf_pil = composite_scene_graph(orig_pil, objects, steerer.blender, device)
        color_probs, shape_probs, pred_color, pred_shape, pred_mat = _score_crop_oracle(oracle, crop_t, device)
        sel_obj["cur_color"] = pred_color
        sel_obj["cur_shape"] = pred_shape
        sel_obj["cur_material"] = pred_mat

        basis, x_title, y_title, color_by = _select_live_basis(
            projector, manifold_view, x_axis_label, y_axis_label, tc, ts, tm
        )
        bg_coords = projector.project(projector.z_ref, basis)

        ref_color = tc or cached_color
        traj_c = steerer.generate_counterfactual_trajectory(
            orig_pil, sel_obj["orig_bbox"], None, "color", ref_color, mode="causal", alphas=alphas
        )
        traj_n = steerer.generate_counterfactual_trajectory(
            orig_pil, sel_obj["orig_bbox"], None, "color", ref_color, mode="naive", alphas=alphas
        )
        c_pts = projector.project(traj_c["latents"], basis)
        n_pts = projector.project(traj_n["latents"], basis)
        cur_uv = (
            tuple(projector.project(z_cur.unsqueeze(0), basis)[0].tolist())
            if z_cur is not None
            else tuple((c_pts if mode == "causal" else n_pts)[step_idx].tolist())
        )
        manifold_fig = _build_manifold_plotly(
            bg_coords,
            projector.labels_ref,
            color_by,
            c_pts,
            n_pts,
            cur_uv,
            x_title,
            y_title,
            is_cached_mode=False,
            alphas=alphas,
        )

        state.update(
            {
                "basis": basis,
                "z0": traj_c["latents"][0],
                "z1_active": (traj_c if mode == "causal" else traj_n)["latents"][-1],
                "cf_pil": cf_pil,
                "source": "sliders",
            }
        )
        cached_obj_ids = None
        mode_note = "Live"
    else:
        sel_idx = cached_obj_idx
        sel_obj = objects[sel_idx]
        strip_key = "causal_strip" if mode == "causal" else "naive_strip"
        cf_pil = _extract_strip_frame(scene_dir / cached_entry[strip_key], step_idx)
        oracle_data = cached_entry["oracle_preds"][mode]
        color_probs = oracle_data["color_probs"][step_idx]
        shape_probs = oracle_data["shape_probs"][step_idx]
        pred_color = oracle_data["color"][step_idx]
        pred_shape = oracle_data["shape"][step_idx]
        pred_mat = oracle_data["material"][step_idx]

        c_pts = np.asarray(cached_entry["pca_2d"]["causal"], dtype=np.float64)
        n_pts = np.asarray(cached_entry["pca_2d"]["naive"], dtype=np.float64)
        cur_pts = c_pts if mode == "causal" else n_pts
        manifold_fig = _build_manifold_plotly(
            CACHED_PCA_POINTS,
            None,
            None,
            c_pts,
            n_pts,
            tuple(cur_pts[step_idx].tolist()),
            "PCA 1",
            "PCA 2",
            is_cached_mode=True,
            alphas=alphas,
        )
        state.update({"cf_pil": cf_pil, "cached_pts": cur_pts.tolist(), "source": "cached"})
        cached_obj_ids = {int(k) for k in meta.get("cached_edits", {}).keys()}
        cached_colors_list = list(meta["cached_edits"][str(sel_idx)].keys())
        mode_note = f"Cached: {', '.join(cached_colors_list)}"

    p_yes = active_curve["p_yes"][step_idx]
    p_no = active_curve["p_no"][step_idx]
    if state.get("vlm_override") is not None and run_mode == "Live Local Mode":
        p_yes, p_no = state["vlm_override"]

    gap = abs(causal_curve["p_yes"][step_idx] - naive_curve["p_yes"][step_idx])
    unified_html = _build_unified_card_html(
        sel_obj,
        vlm_label,
        p_yes,
        p_no,
        pred_color,
        pred_shape,
        pred_mat,
        causal_curve.get("flip_alpha"),
        naive_curve.get("flip_alpha"),
        gap,
        mode_note,
    )

    canvas_vis = _draw_canvas_bboxes(cf_pil, objects, sel_idx, cached_obj_ids)
    orig_vis = _draw_canvas_bboxes(orig_pil, objects, sel_idx, cached_obj_ids)
    crop_vis = _zoom_crop(cf_pil, sel_obj["cur_bbox"])
    vlm_fig = _plot_vlm_boundary_plotly(alphas, causal_curve, naive_curve, alphas[step_idx], vlm_label)
    oracle_fig = _plot_oracle_plotly(color_probs, shape_probs)

    min_dx, max_dx, min_dy, max_dy = _relative_move_bounds(sel_obj["orig_bbox"])
    dx_upd = gr.Slider(minimum=min_dx, maximum=max_dx, value=max(min_dx, min(max_dx, sel_obj["dx"])))
    dy_upd = gr.Slider(minimum=min_dy, maximum=max_dy, value=max(min_dy, min(max_dy, sel_obj["dy"])))

    return (
        unified_html,
        canvas_vis,
        orig_vis,
        crop_vis,
        manifold_fig,
        vlm_fig,
        oracle_fig,
        sel_idx,
        dx_upd,
        dy_upd,
        graph,
        state,
    )


def on_scene_or_reset(scene_label: str, template: str, color2: str, shape2: str):
    meta = SCENE_METAS[scene_label]
    graph = _init_scene_graph(meta)
    def_idx = meta["default_obj_idx"]
    def_color = meta["default_target_color"]
    obj = graph["objects"][def_idx]
    min_dx, max_dx, min_dy, max_dy = _relative_move_bounds(obj["orig_bbox"])
    q = _format_question(meta, obj, template, def_color, "(Keep)", color2, shape2)
    return (
        def_color,
        "(Keep)",
        "(Keep)",
        0.0,
        def_idx,
        gr.Slider(minimum=min_dx, maximum=max_dx, value=0),
        gr.Slider(minimum=min_dy, maximum=max_dy, value=0),
        q,
        graph,
        {},
    )


def on_template_change(
    scene_label: str,
    selected_idx: int,
    template: str,
    target_color: str,
    target_shape: str,
    color2: str,
    shape2: str,
    scene_graph: dict,
):
    is_rel = template == VQA_TEMPLATES[2]
    meta = SCENE_METAS[scene_label]
    graph = scene_graph if (scene_graph and scene_graph.get("scene_id") == meta["scene_id"]) else _init_scene_graph(meta)
    obj = graph["objects"][max(0, min(len(graph["objects"]) - 1, int(selected_idx)))]
    q = _format_question(meta, obj, template, target_color, target_shape, color2, shape2)
    return gr.Dropdown(visible=is_rel), gr.Dropdown(visible=is_rel), q


def on_manifold_view_change(view: str):
    show_custom = view == MANIFOLD_VIEWS[3]
    return gr.Dropdown(visible=show_custom), gr.Dropdown(visible=show_custom)


def on_sync_question(
    scene_label: str,
    selected_idx: int,
    template: str,
    target_color: str,
    target_shape: str,
    color2: str,
    shape2: str,
    scene_graph: dict,
) -> str:
    meta = SCENE_METAS[scene_label]
    graph = scene_graph if (scene_graph and scene_graph.get("scene_id") == meta["scene_id"]) else _init_scene_graph(meta)
    obj = graph["objects"][max(0, min(len(graph["objects"]) - 1, int(selected_idx)))]
    return _format_question(meta, obj, template, target_color, target_shape, color2, shape2)


def on_canvas_click(
    evt: gr.SelectData,
    run_mode: str,
    click_mode: str,
    scene_label: str,
    target_color: str,
    target_shape: str,
    target_material: str,
    selected_idx: int,
    scene_graph: dict,
    live_state: dict,
):
    x, y = int(evt.index[0]), int(evt.index[1])
    meta = SCENE_METAS[scene_label]
    graph = scene_graph if (scene_graph and scene_graph.get("scene_id") == meta["scene_id"]) else _init_scene_graph(meta)
    objects = graph["objects"]
    state = dict(live_state or {})
    state["vlm_override"] = None

    if click_mode == "Select Object" or run_mode != "Live Local Mode" or not LIVE_AVAILABLE:
        candidates = (
            [int(k) for k in meta["cached_edits"].keys()]
            if run_mode == "Cached Demo Mode"
            else list(range(len(objects)))
        )
        best_idx = candidates[0] if candidates else selected_idx
        best_dist = 1e9
        for idx in candidates:
            x1, y1, x2, y2 = objects[idx]["cur_bbox"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                best_idx = idx
                break
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dist = (cx - x) ** 2 + (cy - y) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        sel_obj = objects[best_idx]
        min_dx, max_dx, min_dy, max_dy = _relative_move_bounds(sel_obj["orig_bbox"])
        state["source"] = "sliders"
        return (
            best_idx,
            gr.Slider(minimum=min_dx, maximum=max_dx, value=sel_obj["dx"]),
            gr.Slider(minimum=min_dy, maximum=max_dy, value=sel_obj["dy"]),
            graph,
            state,
        )

    if click_mode == "Move Selected Object (Live)":
        sel_obj = objects[selected_idx]
        ox1, oy1, ox2, oy2 = sel_obj["orig_bbox"]
        ocx, ocy = (ox1 + ox2) // 2, (oy1 + oy2) // 2
        min_dx, max_dx, min_dy, max_dy = _relative_move_bounds(sel_obj["orig_bbox"])
        new_dx = max(min_dx, min(max_dx, x - ocx))
        new_dy = max(min_dy, min(max_dy, y - ocy))
        state["source"] = "sliders"
        return (
            selected_idx,
            gr.Slider(minimum=min_dx, maximum=max_dx, value=new_dx),
            gr.Slider(minimum=min_dy, maximum=max_dy, value=new_dy),
            graph,
            state,
        )

    import torch
    from src.models.scene_editor import estimate_clevr_bbox_size

    steerer, _, _, prototypes, device = _get_live_bundle()
    ins_color = meta["default_target_color"] if target_color == "(Keep)" else target_color
    ins_shape = "cube" if target_shape == "(Keep)" else target_shape
    ins_mat = "rubber" if target_material == "(Keep)" else target_material

    z_proto = prototypes[(COLOR_TO_ID[ins_color], SHAPE_TO_ID[ins_shape], MATERIAL_TO_ID[ins_mat])].to(device)
    with torch.no_grad():
        crop_t = steerer.vae.decode(z_proto.unsqueeze(0))[0].cpu()

    bw, bh = estimate_clevr_bbox_size(y)
    nx1 = max(0, min(224 - bw, x - bw // 2))
    ny1 = max(0, min(224 - bh, y - bh // 2))
    ins_bbox = [nx1, ny1, nx1 + bw, ny1 + bh]
    new_idx = len(objects)
    objects.append(
        {
            "id": new_idx,
            "orig_bbox": list(ins_bbox),
            "cur_bbox": list(ins_bbox),
            "orig_color": ins_color,
            "orig_shape": ins_shape,
            "orig_material": ins_mat,
            "cur_color": ins_color,
            "cur_shape": ins_shape,
            "cur_material": ins_mat,
            "dx": 0,
            "dy": 0,
            "crop_t": crop_t,
            "latent": z_proto.cpu(),
            "modified": True,
            "is_inserted": True,
        }
    )
    min_dx, max_dx, min_dy, max_dy = _relative_move_bounds(ins_bbox)
    state["source"] = "insert"
    return (
        new_idx,
        gr.Slider(minimum=min_dx, maximum=max_dx, value=0),
        gr.Slider(minimum=min_dy, maximum=max_dy, value=0),
        graph,
        state,
    )


def on_manifold_click_bridge(
    payload_str: str,
    run_mode: str,
    alpha_val: float,
    live_state: dict,
):
    state = dict(live_state or {})
    if not payload_str:
        return alpha_val, state

    payload = json.loads(payload_str)
    u, v = float(payload["x"]), float(payload["y"])

    if run_mode == "Cached Demo Mode" or not LIVE_AVAILABLE or "basis" not in state:
        pts = np.asarray(state.get("cached_pts", []), dtype=np.float64)
        if len(pts) == 9:
            dists = (pts[:, 0] - u) ** 2 + (pts[:, 1] - v) ** 2
            best_step = int(np.argmin(dists))
            return round(best_step * 0.125, 3), state
        return alpha_val, state

    import torch

    steerer, _, projector, _, device = _get_live_bundle()
    z0 = state["z0"]
    z_new, crop_t = projector.invert_2d_to_latent(z0, u, v, state["basis"], vae=steerer.vae, device=device)

    z1 = state.get("z1_active")
    new_alpha = alpha_val
    if z1 is not None:
        vec = z1 - z0
        denom = float(torch.dot(vec, vec).item())
        if denom > 1e-6:
            proj_a = float(torch.dot(z_new - z0, vec).item()) / denom
            new_alpha = round(max(0.0, min(1.0, proj_a)) * 8.0) / 8.0

    state["z_cur"] = z_new
    state["crop_t"] = crop_t
    state["source"] = "manifold"
    state["vlm_override"] = None
    return new_alpha, state


def on_run_vlm(
    run_mode: str,
    scene_label: str,
    vlm_label: str,
    question_text: str,
    live_state: dict,
):
    state = dict(live_state or {})
    if run_mode != "Live Local Mode" or not LIVE_AVAILABLE:
        return state

    meta = SCENE_METAS[scene_label]
    frame_pil = state.get("cf_pil") or Image.open(CACHE_DIR / meta["scene_id"] / "original.png").convert("RGB")
    q = question_text.strip() if question_text and question_text.strip() else f"Is there a {meta['default_target_color']} cube in the image? Answer yes or no."
    probe = _get_live_probe(VLM_OPTIONS[vlm_label])
    p_yes, p_no, _ = probe.score_binary_question(frame_pil, q)
    state["vlm_override"] = (p_yes, p_no)
    return state


def build_app() -> gr.Blocks:
    default_scene = SCENE_LABELS[0] if SCENE_LABELS else None
    default_meta = SCENE_METAS[default_scene] if default_scene else None
    default_graph = _init_scene_graph(default_meta) if default_meta else {}
    default_idx = default_meta["default_obj_idx"] if default_meta else 0
    default_color = default_meta["default_target_color"] if default_meta else "red"
    default_obj = default_graph["objects"][default_idx] if default_graph else None
    default_q = (
        _format_question(default_meta, default_obj, "Scene Default", default_color, "(Keep)", "blue", "sphere")
        if default_meta and default_obj
        else ""
    )
    min_dx, max_dx, min_dy, max_dy = (
        _relative_move_bounds(default_obj["orig_bbox"]) if default_obj else (-60, 60, -60, 60)
    )

    with gr.Blocks(title="Causal VLM Counterfactuals v2.2") as demo:
        gr.Markdown("# Counterfactual Scene Surgery & VLM Robustness Sandbox")
        with gr.Accordion("About This Project & How to Use", open=False):
            gr.Markdown(INTRO_MD)

        selected_idx_state = gr.State(value=default_idx)
        scene_graph_state = gr.State(value=default_graph)
        live_state = gr.State(value={})
        manifold_click_box = gr.Textbox(value="", elem_id="manifold-click-box", elem_classes=["hidden-bridge"])

        with gr.Accordion("Experiment Setup (Mode, Scene, VLM, Steering)", open=True):
            with gr.Row(equal_height=True):
                run_mode = gr.Radio(
                    choices=["Cached Demo Mode", "Live Local Mode"],
                    value="Cached Demo Mode",
                    label="Execution Mode",
                    elem_id="mode-radio",
                )
                scene_dropdown = gr.Dropdown(
                    choices=SCENE_LABELS,
                    value=default_scene,
                    label="Showcase Scene",
                    elem_id="scene-dd",
                )
                vlm_dropdown = gr.Dropdown(
                    choices=list(VLM_OPTIONS.keys()),
                    value="Qwen2.5-VL-3B (4-bit)",
                    label="VLM Probe",
                    elem_id="vlm-dd",
                )
                steering_radio = gr.Radio(
                    choices=list(STEERING_OPTIONS.keys()),
                    value="Causal / De-confounded",
                    label="Steering Method",
                    elem_id="steering-radio",
                )

        with gr.Row(equal_height=True):
            vqa_template_dd = gr.Dropdown(
                choices=VQA_TEMPLATES,
                value="Scene Default",
                label="VQA Template",
                scale=2,
                elem_id="vqa-template-dd",
            )
            color2_dd = gr.Dropdown(
                choices=list(COLORS),
                value="blue",
                label="2nd Object Color",
                visible=False,
                scale=1,
            )
            shape2_dd = gr.Dropdown(
                choices=list(SHAPES),
                value="sphere",
                label="2nd Object Shape",
                visible=False,
                scale=1,
            )
            question_tb = gr.Textbox(
                value=default_q,
                label="Active VQA Question (Editable in Live Mode)",
                scale=4,
                elem_id="question-box",
            )
            run_vlm_btn = gr.Button(
                "Run VLM (Live)",
                variant="primary",
                scale=1,
                elem_classes=["match-btn"],
                elem_id="run-vlm-btn",
            )

        unified_card = gr.HTML()
        gr.HTML(_build_glossary_html())

        with gr.Row():
            with gr.Column(scale=6):
                with gr.Row(equal_height=True):
                    click_mode = gr.Radio(
                        choices=CLICK_MODES,
                        value="Select Object",
                        label="Canvas Click Mode",
                        scale=4,
                        elem_id="click-mode-radio",
                    )
                    reset_btn = gr.Button(
                        "Reset Scene",
                        variant="secondary",
                        scale=1,
                        elem_classes=["match-btn"],
                        elem_id="reset-btn",
                    )

                with gr.Row(equal_height=True):
                    canvas_img = gr.Image(
                        label="Counterfactual Scene Canvas",
                        type="pil",
                        interactive=False,
                        height=224,
                        elem_id="canvas-box",
                    )
                    orig_img = gr.Image(
                        label="Original Scene",
                        type="pil",
                        interactive=False,
                        height=224,
                        elem_id="orig-box",
                    )
                    crop_img = gr.Image(
                        label="Zoomed 64x64 Crop",
                        type="pil",
                        interactive=False,
                        height=224,
                        elem_id="crop-box",
                    )

                with gr.Row(equal_height=True):
                    target_color_dd = gr.Dropdown(
                        choices=["(Keep)"] + list(COLORS),
                        value=default_color,
                        label="Target Color",
                        elem_id="target-color-dd",
                    )
                    target_shape_dd = gr.Dropdown(
                        choices=["(Keep)"] + list(SHAPES),
                        value="(Keep)",
                        label="Target Shape (Live)",
                        elem_id="target-shape-dd",
                    )
                    target_mat_dd = gr.Dropdown(
                        choices=["(Keep)"] + list(MATERIALS),
                        value="(Keep)",
                        label="Target Material (Live)",
                        elem_id="target-mat-dd",
                    )

                alpha_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.125,
                    value=0.0,
                    label="Counterfactual Strength (alpha)",
                    elem_id="alpha-slider",
                )
                with gr.Row():
                    dx_slider = gr.Slider(
                        minimum=min_dx,
                        maximum=max_dx,
                        step=2,
                        value=0,
                        label="Delta X (Live — Relative to Canvas)",
                        elem_id="dx-slider",
                    )
                    dy_slider = gr.Slider(
                        minimum=min_dy,
                        maximum=max_dy,
                        step=2,
                        value=0,
                        label="Delta Y (Live — Relative to Canvas)",
                        elem_id="dy-slider",
                    )

            with gr.Column(scale=5):
                with gr.Row(equal_height=True):
                    manifold_view_dd = gr.Dropdown(
                        choices=MANIFOLD_VIEWS,
                        value=MANIFOLD_VIEWS[0],
                        label="Manifold View (Live)",
                        scale=2,
                        elem_id="manifold-view-dd",
                    )
                    x_axis_dd = gr.Dropdown(
                        choices=AXES_OPTIONS,
                        value="Color",
                        label="X-Axis",
                        visible=False,
                        scale=1,
                    )
                    y_axis_dd = gr.Dropdown(
                        choices=AXES_OPTIONS,
                        value="Shape",
                        label="Y-Axis",
                        visible=False,
                        scale=1,
                    )

                manifold_plot = gr.Plot(
                    label="Interactive 2D Latent Manifold (Plotly — Pan, Zoom, & Click)",
                    elem_id="manifold-plot",
                )

                with gr.Accordion("VLM Decision Boundary Curve", open=False, elem_id="vlm-accordion"):
                    vlm_plot = gr.Plot(label="P(Yes) vs. Counterfactual Strength (alpha)")

                with gr.Accordion("Attribute Oracle Confidence Distribution", open=False, elem_id="oracle-accordion"):
                    oracle_plot = gr.Plot(label="Grayscale Shape & RGB Top-4 Color Probabilities")

        render_inputs = [
            run_mode,
            scene_dropdown,
            vlm_dropdown,
            steering_radio,
            target_color_dd,
            target_shape_dd,
            target_mat_dd,
            alpha_slider,
            dx_slider,
            dy_slider,
            manifold_view_dd,
            x_axis_dd,
            y_axis_dd,
            selected_idx_state,
            question_tb,
            scene_graph_state,
            live_state,
        ]
        render_outputs = [
            unified_card,
            canvas_img,
            orig_img,
            crop_img,
            manifold_plot,
            vlm_plot,
            oracle_plot,
            selected_idx_state,
            dx_slider,
            dy_slider,
            scene_graph_state,
            live_state,
        ]
        reset_outputs = [
            target_color_dd,
            target_shape_dd,
            target_mat_dd,
            alpha_slider,
            selected_idx_state,
            dx_slider,
            dy_slider,
            question_tb,
            scene_graph_state,
            live_state,
        ]

        scene_dropdown.change(
            fn=on_scene_or_reset,
            inputs=[scene_dropdown, vqa_template_dd, color2_dd, shape2_dd],
            outputs=reset_outputs,
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        reset_btn.click(
            fn=on_scene_or_reset,
            inputs=[scene_dropdown, vqa_template_dd, color2_dd, shape2_dd],
            outputs=reset_outputs,
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        vqa_template_dd.change(
            fn=on_template_change,
            inputs=[
                scene_dropdown,
                selected_idx_state,
                vqa_template_dd,
                target_color_dd,
                target_shape_dd,
                color2_dd,
                shape2_dd,
                scene_graph_state,
            ],
            outputs=[color2_dd, shape2_dd, question_tb],
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        manifold_view_dd.change(
            fn=on_manifold_view_change,
            inputs=[manifold_view_dd],
            outputs=[x_axis_dd, y_axis_dd],
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        for q_ctrl in (target_color_dd, target_shape_dd, color2_dd, shape2_dd):
            q_ctrl.change(
                fn=on_sync_question,
                inputs=[
                    scene_dropdown,
                    selected_idx_state,
                    vqa_template_dd,
                    target_color_dd,
                    target_shape_dd,
                    color2_dd,
                    shape2_dd,
                    scene_graph_state,
                ],
                outputs=[question_tb],
            ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        for ctrl in (
            run_mode,
            vlm_dropdown,
            steering_radio,
            target_mat_dd,
            x_axis_dd,
            y_axis_dd,
        ):
            ctrl.change(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        for slider_ctrl in (alpha_slider, dx_slider, dy_slider):
            slider_ctrl.input(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        canvas_img.select(
            fn=on_canvas_click,
            inputs=[
                run_mode,
                click_mode,
                scene_dropdown,
                target_color_dd,
                target_shape_dd,
                target_mat_dd,
                selected_idx_state,
                scene_graph_state,
                live_state,
            ],
            outputs=[selected_idx_state, dx_slider, dy_slider, scene_graph_state, live_state],
        ).then(
            fn=on_sync_question,
            inputs=[
                scene_dropdown,
                selected_idx_state,
                vqa_template_dd,
                target_color_dd,
                target_shape_dd,
                color2_dd,
                shape2_dd,
                scene_graph_state,
            ],
            outputs=[question_tb],
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        manifold_click_box.change(
            fn=on_manifold_click_bridge,
            inputs=[manifold_click_box, run_mode, alpha_slider, live_state],
            outputs=[alpha_slider, live_state],
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        run_vlm_btn.click(
            fn=on_run_vlm,
            inputs=[run_mode, scene_dropdown, vlm_dropdown, question_tb, live_state],
            outputs=[live_state],
        ).then(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

        demo.load(fn=render_sandbox, inputs=render_inputs, outputs=render_outputs)

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS, head=PLOTLY_CLICK_HEAD)