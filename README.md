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

> **Work in Progress:** The interactive sandbox, codebase, and core benchmark results are mostly complete, though this write-up and documentation are still being refined.

<!-- ![Demo Walkthrough](outputs/demo_walkthrough.gif) -->

*An interactive sandbox for object-level counterfactual scene surgery and Vision-Language Model (VLM) robustness auditing—comparing naive linear latent edits against causal, de-confounded interventions on [CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/).*

---

## Overview

Most Vision-Language Model (VLM) evaluations test models on static datasets, which makes it hard to tell whether a model is genuinely perceiving an object's visual properties or leaning on memorized statistical shortcuts. When generative models and VLMs are trained on data with spurious correlations, unrelated attributes become entangled in their internal representations.

We study this using **[CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/)** (Johnson et al., 2017), a compositional visual reasoning dataset built specifically to test out-of-distribution (OOD) generalization:
- In **Condition A (`trainA` / `valA`)**, **cubes** only appear in `{gray, blue, brown, yellow}`, **cylinders** only appear in `{red, green, purple, cyan}`, and **spheres** can be any color.
- In **Condition B (`valB`)**, the color palettes for cubes and cylinders are swapped.

If you train an object-level generative model on Condition A and try to edit a cube's color to `red` or `cyan` using standard **naive linear steering** (shifting the latent code along the difference of class means), **97.0% of cubes physically morph into cylinders**. By switching to **causal, de-confounded steering**—combining covariance whitening with orthogonalization against non-target attributes—we isolate pure color edits (**90.5% color-flip accuracy**) while cutting steering-induced shape leakage by **87.0% relative** (dropping total shape leakage from `97.0%` down to `16.5%`).

Feeding these continuous counterfactual trajectories into off-the-shelf VLMs ([Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) and [PaliGemma-3B](https://huggingface.co/google/paligemma-3b-mix-224)) lets us pinpoint the exact visual threshold where a model updates its answer—and exposes how heavily VLM predictions shift when spurious geometric cues are removed.

![Naive vs Causal Cube Steering](outputs/naive_vs_causal_cubes.png)

---

## How It Works

Rather than training a large end-to-end diffusion model, this project uses a lightweight, modular pipeline designed to run interactively on a single laptop (Apple Silicon or CUDA):

### 1. Object-Centric Scene Surgery
Editing a whole image with a global autoencoder usually blurs fine details and alters the background. Instead, we operate strictly at the object level:
- **Object-Level $\beta$-VAE**: Using the 3D scene coordinates and depth metadata from CLEVR-CoGenT, we extract `64×64` crops of individual objects and train a compact convolutional $\beta$-VAE (Higgins et al., 2017) with a 32-dimensional latent space and Sobel edge-gradient losses to keep object boundaries sharp.
- **Mask-Gated Blending Network**: After modifying an object's latent vector and decoding the edited crop, a lightweight 4-channel U-Net (Ronneberger et al., 2015) stitches the crop back into the `224×224` scene. Its residual output is strictly gated to a dilated mask around the object, blending lighting and edges while guaranteeing zero pixel changes elsewhere in the image.
- **Relocation & Object Insertion**: In Live Local Mode, moving an object erases both the object and its cast floor shadow using Telea fast-marching inpainting (Telea, 2004) via [OpenCV](https://opencv.org/) before re-compositing it at the new coordinates. New objects can also be inserted by sampling learned `(color, shape, material)` latent prototypes and scaling their bounding box automatically based on vertical scene perspective.

### 2. Naive vs. Causal Latent Steering
Given latent embeddings $Z$ extracted from the confounded Condition A training split, we compare two ways of constructing a steering direction for a target attribute $y$:
- **Naive Linear Steering**: Computes the standard difference of class means, $\mathbf{w}_{\text{naive}} = \mu_{y=c} - \mu_{y \neq c}$. Because red and cyan objects in Condition A are overwhelmingly cylinders, this vector absorbs the color–shape correlation and drags cubes toward the cylinder manifold.
- **Causal / De-confounded Steering**: Inspired by covariance-aware pattern extraction and suppressor-variable analysis in explainable AI (Haufe et al., 2014; Wilming et al., 2023), we compute covariance-whitened directions ($\Sigma_Z^{-1}\operatorname{Cov}(Z, y)$), apply SVD/Gram-Schmidt orthogonalization against non-target attribute subspaces (shape and material), and norm-match the resulting vector to $\mathbf{w}_{\text{naive}}$. This lets us traverse smoothly along pure color without leaking geometry.

### 3. Unconfounded Evaluation (Dual-Branch Attribute Oracle)
A subtle pitfall when evaluating counterfactuals on confounded data is that an automated classifier can fall for the exact same shortcuts as the generative model (e.g., predicting "cylinder" simply because a pixel is red). To prevent this, our evaluation judge splits a [ResNet-18](https://arxiv.org/abs/1512.03385) architecture (He et al., 2016) into two independent branches trained with balanced 50/50 sampling across Condition A and Condition B:
- An **RGB branch** that predicts `color`.
- A strictly **grayscale branch** (luminance only) that predicts `shape` and `material`, making it physically impossible for color shortcuts to contaminate shape evaluation.

### 4. VLM Decision-Boundary Probing
For any edited scene and binary visual question (e.g., *"Is there a red cube in the image? Answer yes or no."*), we sweep the edit strength $\alpha \in [0.0, 1.0]$ in 9 steps and run single-pass forward inference on:
- **[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)** (Bai et al., 2025) — 4-bit quantized via [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) on Apple Silicon ([`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit)), with automatic [Hugging Face Transformers](https://github.com/huggingface/transformers) fallback on CUDA/CPU.
- **[PaliGemma-3B](https://huggingface.co/google/paligemma-3b-mix-224)** (Beyer et al., 2024) — 8-bit quantized via MLX-VLM ([`mlx-community/paligemma-3b-mix-224-8bit`](https://huggingface.co/mlx-community/paligemma-3b-mix-224-8bit)), with Transformers fallback.

At each step, we extract calibrated next-token probabilities $P(\text{Yes})$ and $P(\text{No})$ and record the **Decision Flip Threshold ($\alpha^*$)**—the first point where the VLM's predicted answer changes.

---

## Interactive Sandbox Features

Built with [Gradio](https://www.gradio.app/) and [Plotly](https://plotly.com/python/), the web app (`app.py`) supports two execution modes:
- **Cached Demo Mode (Zero-GPU / Hugging Face Spaces):** Instant playback across 10 curated showcase scenes (38 pre-computed trajectories) with interactive VLM decision-boundary curves, oracle probability distributions, and side-by-side Naive vs. Causal comparisons.
- **Live Local Mode (Apple Silicon MLX or CUDA):** Unlocks full interactive scene surgery—click any object to inspect or edit its color, shape, and material simultaneously; drag or click to relocate/insert objects in 2D space; click directly on the **2D Semantic Latent Manifold** to invert coordinates and decode custom object blends live; and type custom VQA questions to probe the VLMs on the fly.

---

## Quantitative Benchmarks

### 1. Latent Steering Disentanglement (`valA` Condition A Cubes $\to$ `red` / `cyan`, $N = 200$)
Evaluated via `outputs/steering_benchmark_v2.json` using the unconfounded dual-branch **Attribute Oracle v2**:

| Steering Method | Target Color Flip (`α=1.0`) | Shape Leakage (`α=1.0`) | Steering-Induced Leakage (`Δ` from `α=0.0`) | Material Leakage (`α=1.0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Linear** (`mean_pos - mean_neg`) | `99.5%` | `97.0%` | `+92.5%` | `6.0%` |
| **Causal / De-confounded** (Whitened + Gram-Schmidt) | **`90.5%`** | **`16.5%`** | **`+12.0%` (`-87.0%` rel.)** | **`3.5%`** |

*Takeaway:* Naive steering reaches near-100% color flip only by taking an in-distribution shortcut that turns almost every cube into a cylinder (`+92.5 pp` added shape leakage). Causal steering holds the cube geometry intact while still achieving `90.5%` color conversion.

### 2. Dual-Branch Attribute Oracle v2 Accuracy
Trained with balanced 50/50 sampling across `trainA` and 80% of `valB`, then evaluated on `valA` and the remaining held-out `valB` split:

| Evaluation Split | Color Acc (RGB Branch) | Shape Acc (Grayscale Branch) | Material Acc (Grayscale Branch) |
| :--- | :---: | :---: | :---: |
| **Condition A (`valA`)** | `99.88%` | `99.88%` | `99.96%` |
| **Condition B (Held-out `valB`)** | `99.87%` | `99.77%` | `99.95%` |

*Takeaway:* Near-identical `>99.7%` accuracy on both Condition A and OOD Condition B confirms the oracle is free of color–shape shortcut bias.

### 3. VLM Decision-Boundary Probing (`valA` Condition A Cubes, $N = 50$)
Evaluated via `outputs/vlm_boundary_metrics_v2.json` on *"Is there a `{red|cyan}` cube in the image? Answer yes or no."* across 9-step trajectories ($\alpha \in [0.0, 1.0]$):

| VLM Probe | Method | VLM Flip Rate | Final `P(Yes) ≥ 0.5` | Mean Flip `α*` | Oracle Shape Leak | Naive vs. Causal `ΔP` (L1) | Final Answer Disagreement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-3B** (4-bit) | Naive | `62.0%` | `46.0%` | `0.480` | `96.0%` | `0.241` | `32.0%` |
| **Qwen2.5-VL-3B** (4-bit) | Causal | `48.0%` | `46.0%` | `0.703` | `22.0%` | — | — |
| **PaliGemma-3B** (8-bit) | Naive | `38.0%` | `74.0%` | `0.467` | `96.0%` | `0.109` | `14.0%` |
| **PaliGemma-3B** (8-bit) | Causal | `34.0%` | **`80.0%`** | `0.721` | `22.0%` | — | — |

*Takeaway:* When causal steering preserves the cube's geometry (`22%` vs. `96%` shape leak), both VLMs require noticeably stronger visual evidence before updating their predictions (`α*` rises from `0.480` to `0.703` on Qwen2.5-VL-3B, and `0.467` to `0.721` on PaliGemma-3B). On Qwen2.5-VL-3B, naive and causal trajectories lead to opposite final answers on **32.0%** of scenes.

---

## Why It Matters for VLAs & World Models

Embodied **Vision-Language-Action (VLA)** policies and latent **World Models** routinely train on correlated real-world demonstrations—for instance, specific tools or graspable objects always appearing in particular colors, textures, or lighting setups. When deployed out-of-distribution, attribute entanglement creates two compounding risks:
1. **Corrupted imagined rollouts:** Latent world models asked to simulate a visual or lighting change can accidentally hallucinate geometric changes (such as morphing a graspable cube into a cylinder), invalidating downstream planning.
2. **Perceptual shortcut fragility:** VLM perception backbones can flip or withhold object-existence decisions depending on whether a scene matches familiar attribute pairings, disagreeing on up to **32%** of final answers in our controlled tests.

Combining de-confounded latent interventions with invariant (grayscale) geometric oracles offers a fast, interpretable way to audit compositional robustness before deploying perception modules onto physical robots.

---

## Quickstart

### A. Cached Demo Mode (Zero-GPU, Any OS / Hugging Face Spaces)
Runs immediately using the pre-computed cache in `data/demo_cache/` without installing [PyTorch](https://pytorch.org/), CUDA, or MLX:

```bash
pip install -r requirements.txt
python app.py
```

### B. Live Local Mode (Apple Silicon MLX or Linux/Windows CUDA)
Enables live multi-object scene surgery, shadow-aware Telea inpainting (`Move` / `Insert`), clickable 2D latent manifold inversion, and custom VQA probing:

```bash
# Install full dependencies (mlx-vlm auto-installs on Apple Silicon; HF transformers + CUDA on Linux/Windows)
uv sync

# 1. Download and preprocess CLEVR-CoGenT (224x224)
python scripts/prepare_clevr_cogent.py

# 2. Train the object beta-VAE, masked U-Net compositor, and dual-branch Attribute Oracle v2
python scripts/train_generative.py
python scripts/train_oracle.py

# 3. Run steering & VLM decision-boundary benchmarks
python scripts/eval_steering.py
python -m src.eval.boundary_analysis

# 4. Launch the interactive sandbox in Live Local Mode
python app.py
```

---

## References

- **CLEVR & CLEVR-CoGenT:** Johnson, J., Hariharan, B., van der Maaten, L., Fei-Fei, L., Zitnick, C. L., & Girshick, R. (2017). *CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual Reasoning.* CVPR 2017. [[Paper]](https://arxiv.org/abs/1612.06890) [[Project Page]](https://cs.stanford.edu/people/jcjohns/clevr/)
- **Qwen2.5-VL:** Bai, S., et al. (2025). *Qwen2.5-VL Technical Report.* [[Paper]](https://arxiv.org/abs/2502.13923) [[Model]](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- **PaliGemma:** Beyer, L., et al. (2024). *PaliGemma: A versatile 3B VLM for transfer.* [[Paper]](https://arxiv.org/abs/2407.07726) [[Model]](https://huggingface.co/google/paligemma-3b-mix-224)
- **$\beta$-VAE:** Higgins, I., et al. (2017). *$\beta$-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR 2017.
- **U-Net:** Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [[Paper]](https://arxiv.org/abs/1505.04597)
- **ResNet:** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016. [[Paper]](https://arxiv.org/abs/1512.03385)
- **Telea Inpainting:** Telea, A. (2004). *An Image Inpainting Technique Based on the Fast Marching Method.* Journal of Graphics Tools, 9(1), 23–34.
- **Suppressor Variables & Pattern-Based Interpretability:**
  - Haufe, S., et al. (2014). *On the interpretation of weight vectors of linear models in multivariate neuroimaging.* NeuroImage, 87, 96–110.
  - Wilming, R., Kieslich, L., Clark, B., & Haufe, S. (2023). *Theoretical Behavior of XAI Methods in the Presence of Suppressor Variables.* ICML 2023.
- **Tooling:** [PyTorch](https://pytorch.org/), [MLX-VLM](https://github.com/Blaizzy/mlx-vlm), [Hugging Face Transformers](https://github.com/huggingface/transformers), [Gradio](https://www.gradio.app/), [Plotly](https://plotly.com/python/), [OpenCV](https://opencv.org/).