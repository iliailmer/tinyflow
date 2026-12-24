# tinyflow: Flow Matching from Scratch in Tinygrad

[![Tests](https://github.com/iliailmer/tinyflow/actions/workflows/tests.yml/badge.svg)](https://github.com/iliailmer/tinyflow/actions/workflows/tests.yml)
[![Lint](https://github.com/iliailmer/tinyflow/actions/workflows/lint.yml/badge.svg)](https://github.com/iliailmer/tinyflow/actions/workflows/lint.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A modular, from-scratch **Flow Matching** library and research workbench written in [tinygrad](https://github.com/tinygrad/tinygrad) — taking one continuous-time ODE framework ($\frac{dx}{dt} = v_\theta(x_t, t)$) across **images**, **few-step flow maps**, **parallel language models**, **exact CNF log-likelihood**, and **scientific ODE posterior estimation**, trained and profiled on consumer hardware (Apple Silicon).

---

## Showcase

### 1. Image Generation & 1-Step Flow Maps (CIFAR-10 on One Mac)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/cifar10_dit_s.png" alt="DiT-S/2 CIFAR-10 class-conditional samples (FID 9.02)" width="100%" />
      <br />
      <strong>DiT-S/2 (34.2M) · Heun 50 steps · CFG w=2.0</strong><br />
      <sub>FID <strong>9.02</strong> · KID×1000 <strong>2.55</strong> (10k samples, ~17h overnight on M5 Mac)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/cifar10_shortcut_1nfe.png" alt="1-step Shortcut Flow Map CIFAR-10 samples" width="100%" />
      <br />
      <strong>Shortcut Flow Map (34.2M) · 1 NFE (single pass)</strong><br />
      <sub>Warm-started two-time <code>(s, d=t-s)</code> DiT with baked CFG · 1-NFE FID <strong>35.03</strong></sub>
    </td>
  </tr>
</table>

| Model | Params | Recipe | Solver (NFE) | 10k FID ↓ | KID×1000 ↓ |
|---|---:|---|---|---:|---:|
| Baseline `UNet` | 4.8M | 50 ep, linear, uniform | Heun (100) | 59.90 | 47.20 |
| Class-cond `UNet` | 23.5M | 100 ep, logit-normal, CFG | Heun (100) | 16.90 | — |
| ADM `UNet` (`[64,128,192,384]`) | 25.8M | 150 ep, AdaGN, EMA, CFG `w=2.0` | Heun (100) | 9.06 | 2.03 |
| **`DiT-S/2`** (2D RoPE, QK-Norm, SwiGLU, U-ViT skips) | **34.2M** | **150 ep, dropout 0.1, EMA, CFG `w=2.0`** | **Heun (100)** | **9.02** | **2.55** |
| Shortcut Flow Map (warm-started from `DiT-S/2`) | 34.2M | 60 ep, binary self-consistency, baked CFG | FlowMap (**1**) | 35.03 | 18.68 |
| *Reference: real CIFAR-10 test vs. train (10k)* | — | — | — | *3.15* | *0.00* |

---

### 2. Parallel Language Modeling & Bidirectional Infilling (`4,141 tok/s` on Mac)

Continuous Euclidean simplex Flow Language Models (**FLM** & **FMLM**, Lee et al. 2026) with a lossless byte-level BPE tokenizer, exact **Decoding Error Rate (DER)** time reparameterization, and a single compiled `@TinyJit` inference engine (`FlowTextEngine`):

<p align="center">
  <img src="assets/flm_infilling.gif" alt="Bidirectional Flow Language Model infilling crystallization and entropy cliff" width="85%" />
  <br />
  <sub><strong>TextDiT-S (22.6M)</strong> resolving 45 tokens in parallel between a pinned prefix and suffix (blue) as token entropy drops through the DER phase-transition window <code>t ∈ [0.65, 0.82]</code>.</sub>
</p>

- **Base BPE-1024 FLM (`TextDiT-S`, 22.6M, `L=64`):** Trained on TinyStories in **~58 min on M5 Mac** (`6.95 TFLOPS`, `CE 3.67 → 1.35`).
- **4-Step FMLM Distillation:** Exact non-uniform convex simplex semigroup $p_{\text{boot}} = \alpha p_1 + (1-\alpha)p_2$ on a DER dyadic grid with frozen-teacher anchoring — matches/beats the 50-NFE Euler teacher in **4 NFE** (`KL 0.31`).
- **Compiled `@TinyJit` Inference (`tinyflow/engine.py`):** One static-shape kernel handling dynamic NFE, temperature, schedule, and prompt masks without recompiling → **`30.9 ms/block` (`4,141 tok/s`)** on Mac Metal (`L=128, V=2048`, 4-NFE prompt-conditioned Chat FMLM).

---

### 3. Exact CNF Densities & Scientific ODE Posteriors (FMPE)

<p align="center">
  <img src="assets/fmpe_identifiability.png" alt="FMPE discovering exact continuous Lie symmetry in prey-only Lotka-Volterra ODE" width="88%" />
  <br />
  <sub><strong>FMPE on prey-only Lotka-Volterra (~7s training on Mac Metal):</strong> without being told about the hidden scaling symmetry <code>β·y₀ = const</code>, the conditional flow posterior aligns to the exact Lie symmetry direction at <strong>|cos| = 1.0000</strong> (TARP MAE <code>0.0108</code>).</sub>
</p>

- **Exact Continuous Normalizing Flow log-likelihood (`tinyflow/cnf.py`):** Instantaneous change-of-variables ($\log p_1(x) = \log p_0(x_0) - \int_0^1 \nabla \cdot v_t\,dt$) with exact Jacobian trace and Rademacher Hutchinson estimators (`cnf_log_prob`, `bits_per_dim`). On 2D Moons, Minibatch OT lifts path straightness from **55.6% → 98.0%** (BPD `0.980 → 0.928`).
- **ODE Structural Identifiability (`tinyflow/fmpe.py`):** Globally identifiable Lotka-Volterra, continuous Lie-symmetry prey-only Lotka-Volterra (`|cos| = 1.0000`), and discrete 2-fold permutation-symmetric biexponential decay (`0.479 / 0.521` bimodal split).

---

### 4. Interactive Visual Playground & Chat CLI

```bash
# 4-tab interactive web lab: Images (DiT/UNet/Shortcut + x_hat_1), Language (entropy + Top-5),
# 2D Flow Geometry (OT vs Std + exact CNF density), and Scientific FMPE
uv run scripts/playground.py

# Interactive terminal REPL with live parallel token crystallization
uv run scripts/chat.py --nfe 4 --temp 0.70
```

---

## Quick Start

### Python API (Standalone Library)

`tinyflow` exposes a curated top-level API for training and sampling flow models on any NumPy array without Hydra or MLflow:

```python
import numpy as np
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T
import tinyflow as tf

# 1. Wrap any (N, ...) NumPy array (pass cond=... for conditional models)
data = np.random.randn(2048, 2).astype(np.float32) + np.array([2.0, -2.0], dtype=np.float32)
loader = tf.ArrayLoader(data, batch_size=256)

# 2. Train a velocity field with default OptimalTransportPath + UniformTimeSampler
model = tf.MLPNetwork(in_dim=2, hidden_dims=[128, 128, 128])
trainer = tf.Trainer(model, Adam(get_parameters(model), lr=2e-3), ot_pairing=True)
trainer.train(loader, num_epochs=40)

# 3. Sample via ODE integration (Euler, Heun, MidpointSolver, RK4, or FlowMapSolver)
samples = tf.Sampler(model, tf.Heun).sample(T.randn(512, 2), tf.uniform_time_grid(20)).numpy()
```

See standalone runnable examples in [examples/train_2d_flow.py](examples/train_2d_flow.py) (with exact CNF BPD) and [examples/train_custom_image_dit.py](examples/train_custom_image_dit.py) (class-conditional DiT + CFG).

### Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/iliailmer/tinyflow
cd tinyflow
uv sync
```

Core runtime dependencies are minimal (`tinygrad`, `numpy`, `scipy`, `tqdm`, `loguru`), with optional extras in [pyproject.toml](pyproject.toml): `tinyflow[cli]`, `tinyflow[playground]`, `tinyflow[datasets]`, `tinyflow[viz]`, `tinyflow[hub]`, and `tinyflow[all]`.

---

## CLI Workflows (Hydra + MLflow)

### Datasets

```bash
# Fashion MNIST, CIFAR-10, Tiny Shakespeare, TinyStories, TinyStories-Instruct
uv run scripts/download_datasets.py --all
```

### Training

```bash
# 2D Moons (fast smoke test)
uv run scripts/train.py dataset=moons model=neural_network training=moons_default

# CIFAR-10 DiT-S/2 (class-conditional + EMA + cosine warmup)
uv run scripts/train.py dataset=cifar10 model=dit_s training=cifar10_default \
  model.num_classes=10 model.dropout=0.1 dataset.hflip=true \
  training.ema_decay=0.9995 training.grad_clip=1.0 training.num_epochs=150

# Few-step Shortcut Flow Map warm-started from a trained DiT
uv run scripts/train.py dataset=cifar10 model=dit_s training=cifar10_default \
  model.num_classes=10 model.two_time=true training.objective=shortcut \
  training.init_weights=weights/cond150_dit_s.safetensors training.num_epochs=60

# BPE Flow Language Model (TinyStories)
uv run scripts/train.py dataset=tinystories model=text_dit_s \
  training=language_default time_sampler=der training.num_epochs=25

# ODE Parameter Estimation & Structural Identifiability benchmark
BEAM=0 uv run experiments/fmpe_identifiability.py
```

### Generation & FID / KID Evaluation

```bash
# Generate image grids or animated GIFs (always use BEAM=0 for sampling/eval)
BEAM=0 uv run scripts/generate.py dataset=cifar10 model=dit_s \
  generation.model_path=weights/cond150_dit_s.safetensors

# Sample 10k images in tinygrad, then score Inception-v3 FID/KID (clean-fid legacy_tensorflow)
BEAM=0 uv run scripts/fid.py sample --weights weights/cond150_dit_s.safetensors --model dit_s --guidance 2.0 --n 10000 --out outputs/fid/dit_s.npz
uv run --group eval scripts/fid.py score outputs/fid/dit_s.npz

# Per-step & per-layer GPU profiling (TFLOPS, memory traffic, slow kernels)
uv run experiments/profile_step.py --model dit_s --layers
```

### Hydra Config Groups

| Group | Options | Default |
|---|---|---|
| `dataset` | `mnist`, `fashion_mnist`, `cifar10`, `moons`, `tiny_shakespeare`, `tinystories`, `tinystories_instruct` | `mnist` |
| `model` | `unet`, `unet_large`, `unet_large_cond`, `dit_s`, `text_dit_s`, `neural_network` | `unet` |
| `scheduler` | `linear`, `cosine`, `polynomial`, `lvp` | `linear` |
| `solver` | `euler`, `heun`, `midpoint`, `rk4`, `flow_map` | `heun` |
| `time_sampler` | `uniform`, `logit_normal`, `mode_heavy_tail`, `cos`, `der`, `power_law` | `uniform` |
| `lr_scheduler` | `none`, `step`, `cosine`, `cosine_warm_restarts`, `warmup_constant`, `warmup_cosine`, … | `none` |
| `training` | `mnist_default`, `cifar10_default`, `cifar10_improved`, `moons_default`, `language_default` | `mnist_default` |

### MLflow Tracking

Runs log parameters, metrics, loss curves, and sample artifacts to local `mlflow.db` (or a remote server via `MLFLOW_TRACKING_URI`):

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Tinygrad & Apple Silicon Engineering Notes

Building flow models from scratch in `tinygrad` uncovered several concrete hardware/compiler invariants baked into the library (see [AGENTS.md](AGENTS.md) for details):

- **Joint loss + optimizer realization:** `loss.realize(*self.optim.schedule_step())` inside `Trainer._train_step` prevents double forward execution and Metal GPU watchdog hangs.
- **9.4× upsampling backward fix:** `.contiguous().contiguous_backward()` after broadcast/expand ops before `Conv2d` avoids conv-backward over-fusion.
- **Metal channel cliff:** At `BEAM=0`, 256-channel 4×4 convs drop to ~275 GFLOPS while 192 / 384 channels run at ~4 TFLOPS — why our ADM UNet uses `[64, 128, 192, 384]`.
- **Sampling safety:** Sampling, FID evaluation, and numerical checks run with `BEAM=0` to avoid cached `BEAM=2` kernel miscompilations in `SelfAttention`.

---

## Project Structure

```text
tinyflow/
├── __init__.py                # Curated top-level public API
├── nn.py                      # MLPNetwork, ADM UNet, DiT (2D RoPE, QK-Norm, SwiGLU, U-ViT skips)
├── trainer.py                 # @TinyJit Trainer: EMA, grad clip/accum, minibatch OT, bit-exact resume
├── solver.py                  # Euler, Heun, MidpointSolver, RK4, FlowMapSolver, time grids
├── sampler.py                 # Sampler & GuidedVelocity (classifier-free guidance)
├── flow_map.py                # Unified two-time (s, d) ShortcutObjective & MeanFlowObjective
├── language.py                # TextDiT, BPETokenizer, DER schedule, Simplex FLM & FMLM distillation
├── engine.py                  # Compiled @TinyJit FlowTextEngine (4,141 tok/s on Mac Metal)
├── cnf.py                     # Exact & Hutchinson divergence, cnf_log_prob, bits_per_dim
├── fmpe.py                    # ConditionalVelocityMLP, ODE simulators, TARP & identifiability spectrum
├── dataloader.py              # ArrayLoader, BaseDataloader, MNIST, FashionMNIST, CIFAR10, Moons
├── time_sampler.py            # Uniform, LogitNormal, ModeHeavyTail, Cos, PowerLaw
├── path/                      # OptimalTransportPath, AffinePath, Linear/Cosine/Poly/LVP schedulers
└── nn_utils/                  # ResBlock/AdaGN, SelfAttention, DiTBlock/RoPE/SwiGLU, LR schedulers

examples/                      # Standalone library scripts (no Hydra required)
scripts/                       # CLI entry points: train.py, generate.py, fid.py, chat.py, playground.py
experiments/                   # profile_step.py, optuna_search.py, fmpe_identifiability.py, train_2d_gallery.py
configs/                       # Hydra configuration groups
tests/                         # 85 functional unit & integration tests (pytest)
```

---

## Development

```bash
uv run pytest tests/ -v --tb=short --color=yes   # use DEV=CPU if Metal is sandboxed
uv run ruff check tinyflow/ tests/ scripts/ experiments/ examples/
uv run ruff format --check tinyflow/ tests/ scripts/ experiments/ examples/
uv run pyright tinyflow/
```

---

## References

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — Lipman et al., 2022
- [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) — Lipman et al., 2024
- [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748) — Peebles & Xie, 2023
- [One Step Diffusion via Shortcut Models](https://arxiv.org/abs/2410.12557) — Frans et al., 2024
- [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447) — Geng et al., 2025
- [Flow Language Models & Flow Map Language Models](https://arxiv.org/abs/2602.16813) — Lee et al., 2026
- [Flow Matching for Scalable Simulation-Based Inference (FMPE)](https://arxiv.org/abs/2305.17161) — Wildberger et al., 2023
- [Neural Ordinary Differential Equations (CNF)](https://arxiv.org/abs/1806.07366) — Chen et al., 2018

## License

MIT License — see [LICENSE](LICENSE) for details.
