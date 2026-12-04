---
title: Causal VLM Counterfactuals
emoji: 🔬
colorFrom: teal
colorTo: slate
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Causal VLM Counterfactuals

<!-- ![Demo Walkthrough](outputs/demo_walkthrough.gif) -->
*Interactive Counterfactual Scene Surgery & VLM Robustness Sandbox — comparing Naive Linear vs. Causal (De-confounded) latent interventions on CLEVR-CoGenT.*

## Overview

Generative models and Vision-Language Models (VLMs) trained under spurious attribute correlations entangle unrelated visual factors. On **CLEVR-CoGenT Condition A (`trainA`)**, cubes appear exclusively in `{gray, blue, brown, yellow}` while spheres appear exclusively in `{red, green, purple, cyan}`.

When you steer a Condition A cube toward `red` or `cyan` using a standard **Naive Linear** direction (`mean(Z[target]) - mean(Z[not target])`), **97.0% of cubes physically morph into cylinders or spheres**. Applying **Causal / De-confounded Steering**—covariance whitening (`inv(Cov(Z)) @ Cov(Z, y)`) followed by SVD/Gram-Schmidt orthogonalization against non-target attribute directions—isolates pure color edits (**90.5% flip accuracy**) while cutting steering-induced shape leakage by **87.0% relative** (from `97.0%` down to `16.5%`, verified by a strictly grayscale ResNet-18 shape oracle).

![Naive vs Causal Cube Steering](outputs/naive_vs_causal_cubes.png)

## Quantitative Benchmarks

### 1. Latent Steering Disentanglement (`valA` Condition A Cubes $\to$ `red` / `cyan`, $N = 200$)
Evaluated via `outputs/steering_benchmark_v2.json` using the dual-branch **Attribute Oracle v2** (RGB branch for color; strictly grayscale branch for shape/material):

| Steering Method | Target Color Flip (`α=1.0`) | Shape Leakage (`α=1.0`) | Steering-Induced Leakage (`Δ` from `α=0.0`) | Material Leakage (`α=1.0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Linear** (`mean_pos - mean_neg`) | `99.5%` | `97.0%` | `+92.5%` | `6.0%` |
| **Causal / De-confounded** (Whitened + Gram-Schmidt) | **`90.5%`** | **`16.5%`** | **`+12.0%` (`-87.0%` rel.)** | **`3.5%`** |

### 2. Dual-Branch Attribute Oracle v2 Accuracy
Balanced 50/50 sampling across `trainA` and 80% of `valB`, evaluated on `valA` and held-out `valB`:

| Evaluation Split | Color Acc (RGB Branch) | Shape Acc (Grayscale Branch) | Material Acc (Grayscale Branch) |
| :--- | :---: | :---: | :---: |
| **Condition A (`valA`)** | `99.88%` | `99.88%` | `99.96%` |
| **Condition B (Held-out `valB`)** | `99.87%` | `99.77%` | `99.95%` |

### 3. VLM Decision Boundary Probing (`valA` Condition A Cubes, $N = 50$)
Evaluated via `outputs/vlm_boundary_metrics_v2.json` on *"Is there a `{red|cyan}` cube in the image? Answer yes or no."* across 9-step trajectories (`α ∈ [0.0, 1.0]`):

| VLM Probe | Method | VLM Flip Rate | Final `P(Yes) ≥ 0.5` | Mean Flip `α*` | Oracle Shape Leak | Naive vs. Causal `ΔP` (L1) | Final Answer Disagreement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-3B** (4-bit) | Naive | `62.0%` | `46.0%` | `0.480` | `96.0%` | `0.241` | `32.0%` |
| **Qwen2.5-VL-3B** (4-bit) | Causal | `48.0%` | `46.0%` | `0.703` | `22.0%` | — | — |
| **PaliGemma-3B** (8-bit) | Naive | `38.0%` | `74.0%` | `0.467` | `96.0%` | `0.109` | `14.0%` |
| **PaliGemma-3B** (8-bit) | Causal | `34.0%` | **`80.0%`** | `0.721` | `22.0%` | — | — |

## Why It Matters for VLAs & World Models

Embodied **Vision-Language-Action (VLA)** policies and latent **World Models** routinely train on correlated real-world demonstrations (e.g., certain tool geometries always appearing in specific colors, textures, or lighting). When deployed out-of-distribution (OOD), shortcut entanglement causes two compounding failure modes:
1. **Imagined-rollout corruption**: Counterfactual rollouts in latent world models accidentally hallucinate geometric changes (turning a graspable cube into a cylinder) when modifying appearance attributes.
2. **Perceptual shortcut fragility**: VLM/VLA backbones disagree on up to **32%** of final object-existence decisions depending on whether a counterfactual preserves geometry or leaks confounders.

De-confounded latent interventions paired with invariant (grayscale) geometric oracles provide a fast, diagnostic microscope for auditing compositional robustness before deploying perception modules onto physical robots.

## Quickstart

### A. Cached Demo Mode (Zero-GPU, Any OS / Hugging Face Spaces)
Runs instantaneously using the 10-scene, 38-trajectory pre-computed cache in `data/demo_cache/` without requiring PyTorch, CUDA, or MLX:

```bash
pip install -r requirements.txt
python app.py
```

### B. Live Local Mode (Apple Silicon MLX or Linux/Windows CUDA)
Enables multi-object persistent scene surgery, shadow-aware Telea inpainting (`Move`/`Insert`), clickable 2D Latent Manifold inversion (`Shape 2D Plane`, `Color 2D Plane`, `Color vs. Shape`), and live custom VQA probing:

```bash
# Install full dependencies (mlx-vlm auto-installs on Apple Silicon; HF transformers + CUDA on Linux/Windows)
uv sync

# 1. Download and preprocess CLEVR-CoGenT (224x224)
python scripts/prepare_clevr_cogent.py

# 2. Train ObjectSlotBVAE, SceneCompositorUNet, and Dual-Branch AttributeOracle v2
python scripts/train_generative.py
python scripts/train_oracle.py

# 3. Run steering & VLM decision-boundary benchmarks
python scripts/eval_steering.py
python -m src.eval.boundary_analysis

# 4. Launch the interactive sandbox in Live Local Mode
python app.py
```
