"""
Interactive visual playground v2 for Tinyflow:
  1. Images (CIFAR-10 DiT-S/2, ADM UNet, Shortcut 1-8 NFE) with x_hat_1(t) clean predictions,
     filmstrip, velocity norm / step-delta curves, SLERP morphing, and Pin A/B.
  2. Language (Chat FMLM/FLM, TinyStories BPE, Shakespeare) with entropy waterfall curve and
     clickable per-token Top-5 probability inspector.
  3. 2D Flow Geometry (Moons Std vs OT vs Flow Map, 8-Gaussians, Checkerboard, Spiral) with
     streamlines, path straightness readout, and exact 2D CNF density / BPD via tinyflow.cnf.
  4. Scientific FMPE (ODE Parameter Estimation & Structural Identifiability) with interactive
     true parameters, posterior evolution scrubber, symmetry overlays, PPC, and eigenspectrum.

Usage:
    uv run scripts/playground.py
    uv run scripts/playground.py --port 8080 --no-open
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

# Enforce BEAM=0 before importing tinygrad (AGENTS.md: sampling & numerical safety on Metal)
os.environ.setdefault("BEAM", "0")

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.datasets import make_moons
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

from tinyflow.cnf import bits_per_dim, cnf_log_prob
from tinyflow.fmpe import (
    ODE_SYSTEMS,
    ConditionalVelocity,
    ConditionalVelocityMLP,
    identifiability_spectrum,
)
from tinyflow.language import (
    SimplexVelocity,
    TextDiT,
    der_time_grid,
    load_tokenizer,
    token_entropy,
)
from tinyflow.nn import DiT, MLPNetwork, NeuralNetwork, UNet
from tinyflow.sampler import GuidedVelocity, Sampler
from tinyflow.solver import SOLVERS, FlowMapSolver, Heun, uniform_time_grid
from tinyflow.utils import to_display

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

FMPE_CANONICAL: dict[str, list[float]] = {
    "lotka_volterra": [1.0, 0.6, 0.5, 0.9],
    "lotka_volterra_partial": [1.0, 0.6, 0.5, 0.9, 0.5],
    "biexponential": [0.35, 1.80],
}

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_PATH = Path(__file__).resolve().parent / "playground_ui.html"

_GPU_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# 2D toy distribution sampler (for exact test-set CNF BPD in Playground v2)
# ---------------------------------------------------------------------------


def _sample_2d_eval(name: str, n: int = 256, seed: int = 999) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name == "moons":
        pts, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
        return ((pts - np.array([0.5, 0.25])) * 1.45).astype(np.float32)
    if name == "8gaussians":
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        centers = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * 1.8
        idx = rng.integers(0, 8, size=n)
        return (centers[idx] + rng.normal(0.0, 0.14, size=(n, 2))).astype(np.float32)
    if name == "checkerboard":
        x1 = rng.uniform(-2.0, 2.0, size=n)
        x2_base = rng.uniform(0.0, 1.0, size=n)
        shift = (np.floor(x1) % 2) + rng.choice([-2.0, 0.0], size=n)
        return np.stack([x1, x2_base + shift], axis=-1).astype(np.float32)
    if name == "spiral":
        half = n // 2
        t1 = np.sqrt(rng.uniform(0.0, 1.0, size=half)) * 2.8 * math.pi
        t2 = np.sqrt(rng.uniform(0.0, 1.0, size=n - half)) * 2.8 * math.pi
        arm1 = np.stack([0.22 * t1 * np.cos(t1), 0.22 * t1 * np.sin(t1)], axis=-1)
        arm2 = np.stack([-0.22 * t2 * np.cos(t2), -0.22 * t2 * np.sin(t2)], axis=-1)
        return (np.concatenate([arm1, arm2], axis=0) + rng.normal(0.0, 0.06, size=(n, 2))).astype(
            np.float32
        )
    pts, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
    return pts.astype(np.float32)


# ---------------------------------------------------------------------------
# Checkpoint registry
# ---------------------------------------------------------------------------


def _preset_registry() -> dict[str, dict[str, Any]]:
    fmpe_entries: dict[str, dict[str, Any]] = {}
    fmpe_order = [
        (
            "fmpe_lotka_volterra_partial",
            "lotka_volterra_partial",
            "Lotka-Volterra (Prey-Only) — Continuous Lie Symmetry",
            "Unidentifiable (beta, y0) hyperbola vs sharp identifiable product beta*y0 (TARP MAE 0.011)",
            (1, 4),
        ),
        (
            "fmpe_biexponential",
            "biexponential",
            "Biexponential 2-Compartment — Discrete 2-Fold Symmetry",
            "Locally identifiable bimodal posterior (k1, k2) <-> (k2, k1) (TARP MAE 0.007, 48/52 split)",
            (0, 1),
        ),
        (
            "fmpe_lotka_volterra",
            "lotka_volterra",
            "Lotka-Volterra (Full Obs) — Globally Identifiable",
            "Both prey x(t) and predator y(t) observed: all 4 rates collapse sharply (TARP MAE 0.036)",
            (0, 1),
        ),
    ]
    for model_id, sys_name, label, desc, default_pair in fmpe_order:
        sys_obj = ODE_SYSTEMS[sys_name]()
        fmpe_entries[model_id] = {
            "id": model_id,
            "modality": "fmpe",
            "system": sys_name,
            "name": label,
            "description": desc,
            "checkpoint": str(ROOT_DIR / f"weights/fmpe_{sys_name}.safetensors"),
            "meta_path": str(ROOT_DIR / f"weights/fmpe_{sys_name}_meta.json"),
            "param_names": list(sys_obj.param_names),
            "prior_low": sys_obj.prior_low.tolist(),
            "prior_high": sys_obj.prior_high.tolist(),
            "canonical_theta": FMPE_CANONICAL[sys_name],
            "default_sigma": sys_obj.obs_sigma,
            "default_pair": list(default_pair),
            "identifiability_kind": sys_obj.identifiability_kind,
        }

    return {
        "dit_s_cifar10": {
            "id": "dit_s_cifar10",
            "modality": "image",
            "name": "DiT-S/2 (CIFAR-10, FID 9.02)",
            "description": "34.2M-param class-conditional Diffusion Transformer (150 ep, Heun-50 optimal w=2.0)",
            "checkpoint": str(ROOT_DIR / "weights/cond150_dit_s.safetensors"),
            "value_range": (-1.0, 1.0),
            "default_solver": "heun",
            "default_steps": 25,
            "default_guidance": 2.0,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
            "classes": CIFAR10_CLASSES,
        },
        "adm_unet_cifar10": {
            "id": "adm_unet_cifar10",
            "modality": "image",
            "name": "ADM UNet (CIFAR-10, FID 9.06)",
            "description": "25.8M-param class-conditional AdaGN UNet (150 ep, Heun-50 optimal w=2.0)",
            "checkpoint": str(ROOT_DIR / "weights/cond150_adm_unet.safetensors"),
            "value_range": (-1.0, 1.0),
            "default_solver": "heun",
            "default_steps": 25,
            "default_guidance": 2.0,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
            "classes": CIFAR10_CLASSES,
        },
        "shortcut_dit_cifar10": {
            "id": "shortcut_dit_cifar10",
            "modality": "image",
            "name": "Shortcut Flow Map DiT-S/2 (1–8 NFE)",
            "description": "Two-time DiT-S/2 with baked CFG=2.0 for 1-to-8 step generation via FlowMapSolver",
            "checkpoint": str(ROOT_DIR / "weights/shortcut60_dit_s.safetensors"),
            "value_range": (-1.0, 1.0),
            "default_solver": "flow_map",
            "default_steps": 4,
            "default_guidance": 1.0,
            "solvers": ["flow_map", "euler", "heun"],
            "classes": CIFAR10_CLASSES,
        },
        "chat_fmlm_tinystories_instruct": {
            "id": "chat_fmlm_tinystories_instruct",
            "modality": "text",
            "name": "Chat FMLM (TinyStories-Instruct BPE-2048, 4-NFE)",
            "description": "Distilled prompt-conditioned 4-NFE Chat Flow Map LM (L=128, V=2048, 4,141 tok/s JIT)",
            "checkpoint": str(
                ROOT_DIR / "weights/chat_fmlm_tinystories_instruct_text_dit_s.safetensors"
            ),
            "vocab_path": str(
                ROOT_DIR / "weights/chat_fmlm_tinystories_instruct_text_dit_s_vocab.json"
            ),
            "seq_len": 128,
            "two_time": True,
            "is_chat": True,
            "default_solver": "flow_map",
            "default_steps": 4,
            "default_temperature": 0.70,
            "solvers": ["flow_map", "euler", "heun"],
        },
        "chat_flm_tinystories_instruct": {
            "id": "chat_flm_tinystories_instruct",
            "modality": "text",
            "name": "Chat FLM (TinyStories-Instruct BPE-2048, 40 ep)",
            "description": "Prompt-conditioned Chat Flow Language Model teacher (L=128, V=2048, DER schedule)",
            "checkpoint": str(
                ROOT_DIR / "weights/chat_flm40_tinystories_instruct_text_dit_s.safetensors"
            ),
            "vocab_path": str(
                ROOT_DIR / "weights/chat_flm40_tinystories_instruct_text_dit_s_vocab.json"
            ),
            "seq_len": 128,
            "two_time": False,
            "is_chat": True,
            "default_solver": "euler",
            "default_steps": 30,
            "default_temperature": 0.55,
            "solvers": ["euler", "heun", "midpoint"],
        },
        "fmlm_tinystories_bpe": {
            "id": "fmlm_tinystories_bpe",
            "modality": "text",
            "name": "TextDiT-S FMLM (TinyStories BPE-1024, 1–8 NFE)",
            "description": "Distilled two-time Flow Map Language Model (10 ep from FLM teacher, 1–8 step generation)",
            "checkpoint": str(
                ROOT_DIR / "weights/fmlm10_tinystories_bpe1024_text_dit_s.safetensors"
            ),
            "vocab_path": str(
                ROOT_DIR / "weights/fmlm10_tinystories_bpe1024_text_dit_s_vocab.json"
            ),
            "seq_len": 64,
            "two_time": True,
            "default_solver": "flow_map",
            "default_steps": 4,
            "default_temperature": 0.80,
            "solvers": ["flow_map", "euler", "heun"],
        },
        "flm_tinystories_bpe": {
            "id": "flm_tinystories_bpe",
            "modality": "text",
            "name": "TextDiT-S FLM (TinyStories BPE-1024)",
            "description": "22.6M-param BPE simplex Flow Language Model (25 ep, L=64, V=1024, DER schedule)",
            "checkpoint": str(
                ROOT_DIR / "weights/flm25_tinystories_bpe1024_text_dit_s.safetensors"
            ),
            "vocab_path": str(ROOT_DIR / "weights/flm25_tinystories_bpe1024_text_dit_s_vocab.json"),
            "seq_len": 64,
            "default_solver": "heun",
            "default_steps": 50,
            "default_temperature": 0.55,
            "solvers": ["euler", "heun", "midpoint"],
        },
        "flm_shakespeare": {
            "id": "flm_shakespeare",
            "modality": "text",
            "name": "TextDiT-S FLM (Tiny Shakespeare Char, 300 ep)",
            "description": "21.9M-param char-level simplex Flow Language Model (seq_len=128, V=65, DER schedule)",
            "checkpoint": str(ROOT_DIR / "weights/flm300_shakespeare_text_dit_s.safetensors"),
            "vocab_path": str(ROOT_DIR / "weights/flm300_shakespeare_text_dit_s_vocab.json"),
            "seq_len": 128,
            "default_solver": "euler",
            "default_steps": 50,
            "default_temperature": 0.65,
            "solvers": ["euler", "heun", "midpoint"],
        },
        "moons_ot": {
            "id": "moons_ot",
            "modality": "moons",
            "dataset": "moons",
            "arch": "mlp_gallery",
            "two_time": False,
            "name": "Two Moons — Minibatch OT-FM",
            "description": "Trained with exact minibatch OT pairing: visibly straighter streamlines",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/moons_ot.safetensors"),
            "default_solver": "heun",
            "default_steps": 20,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        "moons_std": {
            "id": "moons_std",
            "modality": "moons",
            "dataset": "moons",
            "arch": "mlp_gallery",
            "two_time": False,
            "name": "Two Moons — Standard Independent FM",
            "description": "Independent noise-data coupling: compare path curvature against Minibatch OT-FM",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/moons_std.safetensors"),
            "default_solver": "heun",
            "default_steps": 20,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        "moons_flow_map": {
            "id": "moons_flow_map",
            "modality": "moons",
            "dataset": "moons",
            "arch": "mlp_gallery",
            "two_time": True,
            "name": "Two Moons — Shortcut Flow Map (1–8 NFE)",
            "description": "Two-time Shortcut flow map jumping from Gaussian noise to Moons in 1–4 steps",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/moons_flow_map.safetensors"),
            "default_solver": "flow_map",
            "default_steps": 4,
            "solvers": ["flow_map", "euler", "heun"],
        },
        "8gaussians_ot": {
            "id": "8gaussians_ot",
            "modality": "moons",
            "dataset": "8gaussians",
            "arch": "mlp_gallery",
            "two_time": False,
            "name": "8-Gaussians Ring — Minibatch OT-FM",
            "description": "8-mode symmetric ring showcasing multimodal density splitting & CNF log-likelihood",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/8gaussians_ot.safetensors"),
            "default_solver": "heun",
            "default_steps": 20,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        "checkerboard_ot": {
            "id": "checkerboard_ot",
            "modality": "moons",
            "dataset": "checkerboard",
            "arch": "mlp_gallery",
            "two_time": False,
            "name": "4×4 Checkerboard — Minibatch OT-FM",
            "description": "Discontinuous piecewise-uniform density with sharp square boundaries",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/checkerboard_ot.safetensors"),
            "default_solver": "heun",
            "default_steps": 25,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        "spiral_ot": {
            "id": "spiral_ot",
            "modality": "moons",
            "dataset": "spiral",
            "arch": "mlp_gallery",
            "two_time": False,
            "name": "2-Arm Spiral — Minibatch OT-FM",
            "description": "Curved 1D manifold embedded in 2D testing non-linear vector field transport",
            "checkpoint": str(ROOT_DIR / "weights/playground_2d/spiral_ot.safetensors"),
            "default_solver": "heun",
            "default_steps": 25,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        "moons_mlp": {
            "id": "moons_mlp",
            "modality": "moons",
            "dataset": "moons",
            "arch": "legacy",
            "two_time": False,
            "name": "Two Moons — Legacy MLP",
            "description": "Original tinyflow 2D moons checkpoint",
            "checkpoint": str(
                ROOT_DIR / "weights/model_moons_neural_network_ts_uniform_linear.safetensors"
            ),
            "default_solver": "euler",
            "default_steps": 20,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
        **fmpe_entries,
    }


def _load_preset(model_id: str) -> tuple[dict[str, Any], Any]:
    registry = _preset_registry()
    if model_id not in registry:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    meta = registry[model_id]
    ckpt = meta["checkpoint"]
    if not os.path.exists(ckpt):
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {ckpt}")
    if model_id in _MODEL_CACHE:
        return meta, _MODEL_CACHE[model_id]

    logger.info(f"Loading model preset {model_id} from {ckpt}...")
    if model_id == "dit_s_cifar10":
        model = DiT(
            in_channels=3,
            image_size=32,
            patch_size=2,
            hidden_dim=384,
            depth=12,
            num_heads=6,
            time_embed_dim=256,
            num_classes=10,
            long_skip=True,
            qk_norm=True,
            zero_init=True,
            two_time=False,
        )
        model.load_weights(ckpt)
        bundle: Any = model
    elif model_id == "shortcut_dit_cifar10":
        model = DiT(
            in_channels=3,
            image_size=32,
            patch_size=2,
            hidden_dim=384,
            depth=12,
            num_heads=6,
            time_embed_dim=256,
            num_classes=10,
            long_skip=True,
            qk_norm=True,
            zero_init=True,
            two_time=True,
        )
        model.load_weights(ckpt)
        bundle = model
    elif model_id == "adm_unet_cifar10":
        model = UNet(
            in_channels=3,
            image_size=32,
            channels=[64, 128, 192, 384],
            blocks_per_level=1,
            attention_resolutions=[16, 8],
            num_heads=4,
            time_embed_dim=96,
            num_classes=10,
            adaptive_norm=True,
            zero_init=True,
        )
        model.load_weights(ckpt)
        bundle = model
    elif meta["modality"] == "text":
        vocab_path = meta["vocab_path"]
        if not os.path.exists(vocab_path):
            raise HTTPException(status_code=404, detail=f"Vocab file not found: {vocab_path}")
        tokenizer = load_tokenizer(vocab_path)
        model = TextDiT(
            vocab_size=tokenizer.vocab_size,
            seq_len=meta["seq_len"],
            hidden_dim=384,
            depth=8,
            num_heads=6,
            time_embed_dim=256,
            qk_norm=True,
            zero_init=True,
            two_time=bool(meta.get("two_time", False)),
        )
        model.load_weights(ckpt)
        bundle = (model, tokenizer)
    elif meta["modality"] == "moons":
        if meta.get("arch") == "mlp_gallery":
            model = MLPNetwork(
                in_dim=2,
                out_dim=2,
                time_embed_dim=64,
                hidden_dims=[128, 128, 128],
                activation="swish",
                two_time=bool(meta.get("two_time", False)),
            )
        else:
            model = NeuralNetwork(in_dim=2, time_embed_dim=64, out_dim=2)
        model.load_weights(ckpt)
        bundle = model
    elif meta["modality"] == "fmpe":
        bundle = ConditionalVelocityMLP.load_bundle(ckpt)
    else:
        raise HTTPException(status_code=400, detail=f"Unhandled preset: {model_id}")

    _MODEL_CACHE[model_id] = bundle
    return meta, bundle


# ---------------------------------------------------------------------------
# Time grids, noise helpers, and image encoding
# ---------------------------------------------------------------------------


def _warped_time_grid(num_steps: int, warp: str) -> list[float]:
    u = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float64)
    if warp == "uniform":
        t = u
    elif warp == "early":
        t = u**1.7
    elif warp == "late":
        t = 1.0 - (1.0 - u) ** 1.7
    elif warp == "cosine":
        t = 0.5 * (1.0 - np.cos(math.pi * u))
    else:
        raise HTTPException(status_code=400, detail=f"Unknown time_warp: {warp}")
    t[0], t[-1] = 0.0, 1.0
    return [float(v) for v in t]


def _slerp_noise(
    shape: tuple[int, ...],
    seed_a: int,
    seed_b: int | None,
    alpha: float,
    noise_scale: float,
) -> np.ndarray:
    z_a = np.random.default_rng(seed_a).standard_normal(shape, dtype=np.float32)
    if seed_b is None or alpha <= 0.0:
        return z_a * float(noise_scale)
    z_b = np.random.default_rng(seed_b).standard_normal(shape, dtype=np.float32)
    if alpha >= 1.0:
        return z_b * float(noise_scale)
    flat_a = z_a.reshape(shape[0], -1)
    flat_b = z_b.reshape(shape[0], -1)
    norm_a = np.linalg.norm(flat_a, axis=1, keepdims=True) + 1e-8
    norm_b = np.linalg.norm(flat_b, axis=1, keepdims=True) + 1e-8
    dot = np.clip(np.sum((flat_a / norm_a) * (flat_b / norm_b), axis=1, keepdims=True), -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    safe = sin_omega > 1e-5
    w_a = np.where(
        safe, np.sin((1.0 - alpha) * omega) / np.where(safe, sin_omega, 1.0), 1.0 - alpha
    )
    w_b = np.where(safe, np.sin(alpha * omega) / np.where(safe, sin_omega, 1.0), alpha)
    blended = (w_a * flat_a + w_b * flat_b).reshape(shape).astype(np.float32)
    return blended * float(noise_scale)


def _array_to_png_data_url(chw: np.ndarray, value_range: tuple[float, float]) -> str:
    disp = to_display(chw, value_range)
    hwc = np.clip(np.rint(disp.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(hwc, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _probs_diagnostics(
    probs: np.ndarray,
    tokenizer: Any,
    prompt_mask: np.ndarray,
    prompt_ids: np.ndarray,
    has_prompt: bool,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, list[list[list[Any]]]]:
    """Extract argmax ids, confidences, mean Shannon entropy (bits), and top-k token breakdown."""
    ids = probs.argmax(axis=-1).astype(np.int32)
    conf = probs.max(axis=-1)
    ent = -np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0)), axis=-1)
    if has_prompt:
        ids[prompt_mask] = prompt_ids[prompt_mask]
        conf[prompt_mask] = 1.0
        free_mask = ~prompt_mask
        mean_ent = float(ent[free_mask].mean()) if free_mask.any() else 0.0
    else:
        mean_ent = float(ent.mean())

    seq_len, vocab_size = probs.shape
    kk = min(k, vocab_size)
    top_idx = np.argpartition(-probs, kk - 1, axis=-1)[:, :kk]
    top_list: list[list[list[Any]]] = []
    for pos in range(seq_len):
        cand = top_idx[pos]
        order = cand[np.argsort(-probs[pos, cand])]
        top_list.append(
            [[tokenizer.decode([int(tid)]), round(float(probs[pos, tid]), 3)] for tid in order]
        )
    return ids, conf, round(mean_ent, 3), top_list


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ImageGenerateRequest(BaseModel):
    model_id: str = "dit_s_cifar10"
    seed: int = 42
    seed_b: int | None = None
    slerp: float = Field(0.0, ge=0.0, le=1.0)
    noise_scale: float = Field(1.0, ge=0.1, le=2.5)
    class_label: int | None = None
    num_samples: int = Field(4, ge=1, le=9)
    guidance_scale: float = Field(2.0, ge=0.0, le=6.0)
    solver: str = "heun"
    num_steps: int = Field(25, ge=1, le=100)
    time_warp: str = "uniform"
    num_snapshots: int = Field(10, ge=2, le=20)
    include_clean_pred: bool = True


class TextGenerateRequest(BaseModel):
    model_id: str = "chat_fmlm_tinystories_instruct"
    seed: int = 42
    noise_scale: float = Field(1.0, ge=0.2, le=2.0)
    solver: str = "flow_map"
    num_steps: int = Field(4, ge=1, le=100)
    temperature: float = Field(0.70, ge=0.15, le=2.0)
    time_schedule: str = "der"
    prefix: str = ""
    suffix: str = ""
    num_snapshots: int = Field(14, ge=2, le=30)


class MoonsSimulateRequest(BaseModel):
    model_id: str = "moons_ot"
    seed: int = 42
    n_samples: int = Field(400, ge=50, le=1000)
    noise_scale: float = Field(1.0, ge=0.2, le=2.5)
    solver: str = "heun"
    num_steps: int = Field(20, ge=1, le=60)
    time_warp: str = "uniform"
    num_snapshots: int = Field(15, ge=2, le=30)
    field_grid: int = Field(15, ge=7, le=23)
    compute_density: bool = True


class FMPEInferRequest(BaseModel):
    model_id: str = "fmpe_lotka_volterra_partial"
    theta_true: list[float] | None = None
    obs_sigma: float | None = Field(None, ge=0.001, le=0.5)
    seed: int = 42
    num_samples: int = Field(600, ge=100, le=2000)
    num_steps: int = Field(30, ge=4, le=80)
    num_snapshots: int = Field(12, ge=2, le=25)
    pair_x: int | None = None
    pair_y: int | None = None


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Tinyflow Visual Playground v2")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not UI_PATH.exists():
        raise HTTPException(status_code=500, detail=f"UI file not found: {UI_PATH}")
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    available = []
    for meta in _preset_registry().values():
        exists = os.path.exists(meta["checkpoint"])
        if meta["modality"] == "text":
            exists = exists and os.path.exists(meta["vocab_path"])
        elif meta["modality"] == "fmpe":
            exists = exists and os.path.exists(meta["meta_path"])
        available.append({**meta, "available": exists})
    return {"models": available}


@app.post("/api/image/generate")
def generate_images(req: ImageGenerateRequest) -> dict[str, Any]:
    if req.solver not in SOLVERS:
        raise HTTPException(status_code=400, detail=f"Unknown solver: {req.solver}")

    with _GPU_LOCK:
        t0 = time.perf_counter()
        meta, model = _load_preset(req.model_id)
        if req.solver == "flow_map" and not getattr(model, "two_time", False):
            raise HTTPException(
                status_code=400,
                detail="flow_map solver requires a two-time model (e.g. shortcut_dit_cifar10)",
            )

        t_grid = _warped_time_grid(req.num_steps, req.time_warp)
        x_0_np = _slerp_noise(
            (req.num_samples, 3, 32, 32),
            seed_a=req.seed,
            seed_b=req.seed_b,
            alpha=req.slerp,
            noise_scale=req.noise_scale,
        )
        x_0 = T(x_0_np).realize()

        if req.class_label is not None and 0 <= req.class_label < 10:
            labels_np = np.full(req.num_samples, req.class_label, dtype=np.int32)
        else:
            labels_np = np.arange(req.num_samples, dtype=np.int32) % 10
        labels = T(labels_np).realize()

        solver_cls = SOLVERS[req.solver]
        sampler = Sampler(model, solver_cls, guidance_scale=req.guidance_scale)
        use_jit = req.num_steps >= 4

        snapshots_raw = sampler.sample_snapshots(
            x_0,
            t_grid,
            num_snapshots=req.num_snapshots,
            labels=labels,
            jit=use_jit,
        )
        # Prepend t=0 initial noise so filmstrip and x_hat_1(0) are visible
        all_snaps = [(0.0, x_0_np)] + snapshots_raw

        value_range = meta["value_range"]
        guided = GuidedVelocity(model, labels, req.guidance_scale)
        is_two_time = bool(getattr(model, "two_time", False))

        snapshots = []
        vel_norms: list[float] = []
        step_deltas: list[float] = []
        prev_arr: np.ndarray | None = None

        with Context(TRAINING=0):
            for t_val, arr in all_snaps:
                imgs = [_array_to_png_data_url(arr[i], value_range) for i in range(req.num_samples)]
                delta = 0.0 if prev_arr is None else float(np.sqrt(np.mean((arr - prev_arr) ** 2)))
                step_deltas.append(round(delta, 4))
                prev_arr = arr

                clean_imgs: list[str] | None = None
                v_norm = 0.0
                if req.include_clean_pred:
                    if t_val >= 1.0 - 1e-6:
                        clean_imgs = imgs
                    else:
                        x_cur = T(arr).realize()
                        t_in = T.full((req.num_samples, 1), float(t_val), dtype="float32").realize()
                        if is_two_time:
                            d_in = T.full(
                                (req.num_samples, 1), float(1.0 - t_val), dtype="float32"
                            ).realize()
                            vel_np = guided(x_cur, t_in, d=d_in).numpy()
                        else:
                            vel_np = guided(x_cur, t_in).numpy()
                        v_norm = float(np.sqrt(np.mean(vel_np**2)))
                        x_hat_1 = arr + (1.0 - float(t_val)) * vel_np
                        clean_imgs = [
                            _array_to_png_data_url(x_hat_1[i], value_range)
                            for i in range(req.num_samples)
                        ]
                vel_norms.append(round(v_norm, 4))

                snapshots.append(
                    {
                        "t": round(float(t_val), 4),
                        "images": imgs,
                        "clean_images": clean_imgs,
                        "std": round(float(arr.std()), 3),
                        "vel_norm": round(v_norm, 4),
                        "step_delta": round(delta, 4),
                    }
                )

        nfe_per_step = {"euler": 1, "flow_map": 1, "heun": 2, "midpoint": 2, "rk4": 4}[req.solver]
        cfg_mult = 2 if req.guidance_scale != 1.0 else 1
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_id": req.model_id,
            "elapsed_ms": elapsed_ms,
            "nfe": req.num_steps * nfe_per_step * cfg_mult,
            "labels": [CIFAR10_CLASSES[int(c)] for c in labels_np],
            "t_grid": [round(v, 4) for v in t_grid],
            "vel_norms": vel_norms,
            "step_deltas": step_deltas,
            "snapshots": snapshots,
        }


@app.post("/api/text/generate")
def generate_text(req: TextGenerateRequest) -> dict[str, Any]:
    if req.solver not in ("euler", "heun", "midpoint", "flow_map"):
        raise HTTPException(status_code=400, detail=f"Unsupported text solver: {req.solver}")

    with _GPU_LOCK:
        t0 = time.perf_counter()
        meta, (model, tokenizer) = _load_preset(req.model_id)
        seq_len = int(meta["seq_len"])
        vocab_size = tokenizer.vocab_size

        prefix_str = req.prefix
        if meta.get("is_chat") and prefix_str and "<|user|>" not in prefix_str:
            prefix_str = f"<|user|>{prefix_str.strip()}<|assistant|>"

        prompt_ids = np.zeros((1, seq_len), dtype=np.int32)
        prompt_mask = np.zeros((1, seq_len), dtype=bool)
        if prefix_str:
            try:
                p_enc = tokenizer.encode(prefix_str)
            except KeyError as e:
                raise HTTPException(
                    status_code=400, detail=f"Character not in vocabulary: {e}"
                ) from e
            p_len = min(len(p_enc), seq_len)
            prompt_ids[0, :p_len] = p_enc[:p_len]
            prompt_mask[0, :p_len] = True
        if req.suffix:
            try:
                s_enc = tokenizer.encode(req.suffix)
            except KeyError as e:
                raise HTTPException(
                    status_code=400, detail=f"Character not in vocabulary: {e}"
                ) from e
            s_len = min(len(s_enc), seq_len)
            prompt_ids[0, seq_len - s_len :] = s_enc[:s_len]
            prompt_mask[0, seq_len - s_len :] = True

        has_prompt = bool(prompt_mask.any())
        clamped_indices = np.flatnonzero(prompt_mask[0]).tolist()

        x_0_np = (
            np.random.default_rng(req.seed).standard_normal((1, seq_len, vocab_size))
            * req.noise_scale
        ).astype(np.float32)
        x_0 = T(x_0_np).realize()

        p_tok = T(prompt_ids).realize() if has_prompt else None
        p_mask = T(prompt_mask).realize() if has_prompt else None

        if req.time_schedule == "der":
            t_grid = der_time_grid(req.num_steps, vocab_size)
        elif req.time_schedule == "uniform":
            t_grid = uniform_time_grid(req.num_steps)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown schedule: {req.time_schedule}")

        snapshots: list[dict[str, Any]] = []
        final_ids = np.zeros((1, seq_len), dtype=np.int32)

        with Context(TRAINING=0):
            if req.solver == "flow_map":
                if not getattr(model, "two_time", False):
                    raise HTTPException(
                        status_code=400,
                        detail="flow_map solver requires a two-time FMLM model",
                    )
                e_prompt = (
                    T(prompt_ids).one_hot(vocab_size).cast("float32").realize()
                    if has_prompt
                    else None
                )
                p_mask_bc = T(prompt_mask).reshape(1, seq_len, 1).realize() if has_prompt else None
                x_cur = x_0
                s0 = T.zeros(1, 1).realize()
                d0 = T.full((1, 1), t_grid[1] - t_grid[0], dtype="float32").realize()
                probs0 = (model(x_cur, s0, d=d0) / req.temperature).softmax(axis=-1).numpy()[0]
                ids0, conf0, ent0, top0 = _probs_diagnostics(
                    probs0, tokenizer, prompt_mask[0], prompt_ids[0], has_prompt
                )
                snapshots.append(
                    {
                        "t": 0.0,
                        "text": tokenizer.decode(ids0),
                        "tokens": [tokenizer.decode([int(tid)]) for tid in ids0],
                        "confidences": [round(float(c), 3) for c in conf0],
                        "mean_entropy": ent0,
                        "top5": top0,
                    }
                )
                for s_val, t_val in zip(t_grid[:-1], t_grid[1:], strict=True):
                    s_t = T.full((1, 1), s_val, dtype="float32").realize()
                    d_t = T.full((1, 1), t_val - s_val, dtype="float32").realize()
                    probs_t = (model(x_cur, s_t, d=d_t) / req.temperature).softmax(axis=-1)
                    if t_val >= 1.0 - 1e-6:
                        x_cur = probs_t
                    else:
                        ratio = (t_val - s_val) / max(1.0 - s_val, 1e-5)
                        x_cur = (1.0 - ratio) * x_cur + ratio * probs_t
                    if p_mask_bc is not None and e_prompt is not None:
                        x_cur = p_mask_bc.where((1.0 - t_val) * x_0 + t_val * e_prompt, x_cur)
                    x_cur = x_cur.realize()
                    probs_np = probs_t.numpy()[0]
                    ids, conf, mean_ent, top5 = _probs_diagnostics(
                        probs_np, tokenizer, prompt_mask[0], prompt_ids[0], has_prompt
                    )
                    final_ids = ids[None, :]
                    snapshots.append(
                        {
                            "t": round(float(t_val), 4),
                            "text": tokenizer.decode(ids),
                            "tokens": [tokenizer.decode([int(tid)]) for tid in ids],
                            "confidences": [round(float(c), 3) for c in conf],
                            "mean_entropy": mean_ent,
                            "top5": top5,
                        }
                    )
                nfe_per_step = 1
            else:
                vel = SimplexVelocity(
                    model,
                    temperature=req.temperature,
                    prompt_tokens=p_tok,
                    prompt_mask=p_mask,
                    x_0=x_0,
                )
                sampler = Sampler(vel, SOLVERS[req.solver])
                snapshots_raw = sampler.sample_snapshots(
                    x_0,
                    t_grid,
                    num_snapshots=req.num_snapshots,
                    jit=req.num_steps >= 4,
                )
                for t_val, arr in snapshots_raw:
                    if t_val >= 1.0 - 1e-6:
                        x1_arr = arr[0]
                        ex = np.exp((x1_arr - x1_arr.max(axis=-1, keepdims=True)) * 4.0)
                        probs = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)
                    else:
                        x_cur = T(arr).realize()
                        t_batch = T(np.array([[t_val]], dtype=np.float32)).realize()
                        probs = (
                            (model(x_cur, t_batch) / req.temperature).softmax(axis=-1).numpy()[0]
                        )
                    ids, conf, mean_ent, top5 = _probs_diagnostics(
                        probs, tokenizer, prompt_mask[0], prompt_ids[0], has_prompt
                    )
                    if t_val >= 1.0 - 1e-6:
                        final_ids = ids[None, :]
                    snapshots.append(
                        {
                            "t": round(float(t_val), 4),
                            "text": tokenizer.decode(ids),
                            "tokens": [tokenizer.decode([int(tid)]) for tid in ids],
                            "confidences": [round(float(c), 3) for c in conf],
                            "mean_entropy": mean_ent,
                            "top5": top5,
                        }
                    )
                nfe_per_step = {"euler": 1, "heun": 2, "midpoint": 2}[req.solver]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        entropy_curve = [[s["t"], s["mean_entropy"]] for s in snapshots]

        return {
            "model_id": req.model_id,
            "elapsed_ms": elapsed_ms,
            "nfe": req.num_steps * nfe_per_step,
            "entropy": round(token_entropy(final_ids), 3),
            "entropy_curve": entropy_curve,
            "t_grid": [round(v, 4) for v in t_grid],
            "clamped_indices": clamped_indices,
            "snapshots": snapshots,
        }


@app.post("/api/moons/simulate")
def simulate_moons(req: MoonsSimulateRequest) -> dict[str, Any]:
    if req.solver not in SOLVERS:
        raise HTTPException(status_code=400, detail=f"Unsupported 2D solver: {req.solver}")

    with _GPU_LOCK:
        t0 = time.perf_counter()
        meta, model = _load_preset(req.model_id)
        is_two_time = bool(getattr(model, "two_time", False))
        if req.solver == "flow_map" and not is_two_time:
            raise HTTPException(
                status_code=400,
                detail="flow_map solver requires a two-time 2D model (e.g. moons_flow_map)",
            )

        t_grid = _warped_time_grid(req.num_steps, req.time_warp)
        x_0_np = (
            np.random.default_rng(req.seed).standard_normal((req.n_samples, 2)) * req.noise_scale
        ).astype(np.float32)
        x_0 = T(x_0_np).realize()

        solver_cls = FlowMapSolver if req.solver == "flow_map" else SOLVERS[req.solver]
        sampler = Sampler(model, solver_cls)
        snapshots_raw = sampler.sample_snapshots(
            x_0, t_grid, num_snapshots=req.num_snapshots, jit=req.num_steps >= 4
        )
        all_snaps = [(0.0, x_0_np)] + snapshots_raw

        # Streamlines & path straightness ratio ||x1 - x0|| / arc_length
        n_stream = min(18, req.n_samples)
        traj = np.stack([pts for _, pts in all_snaps], axis=0)  # (K, N, 2)
        disp = np.linalg.norm(traj[-1] - traj[0], axis=-1)
        arc = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=-1), axis=0)
        straightness = float(np.mean(disp / np.maximum(arc, 1e-6)))
        streamlines = np.round(traj[:, :n_stream, :].transpose(1, 0, 2), 3).tolist()

        # Vector field grid
        axis = np.linspace(-2.8, 2.8, req.field_grid, dtype=np.float32)
        gx, gy = np.meshgrid(axis, axis)
        grid_pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
        grid_t = T(grid_pts).realize()

        snapshots = []
        with Context(TRAINING=0):
            for idx, (t_val, pts) in enumerate(all_snaps):
                t_in = T(np.full((len(grid_pts), 1), float(t_val), dtype=np.float32)).realize()
                if is_two_time:
                    d_step = (
                        float(all_snaps[idx + 1][0] - t_val) if idx + 1 < len(all_snaps) else 0.0
                    )
                    d_in = T(np.full((len(grid_pts), 1), d_step, dtype=np.float32)).realize()
                    vel = model(grid_t, t_in, d=d_in).numpy()
                else:
                    vel = model(grid_t, t_in).numpy()
                snapshots.append(
                    {
                        "t": round(float(t_val), 4),
                        "points": np.round(pts, 3).tolist(),
                        "field": np.round(np.concatenate([grid_pts, vel], axis=-1), 3).tolist(),
                    }
                )

        # Exact 2D CNF density grid + validation BPD (for continuous velocity models)
        density_payload: dict[str, Any] | None = None
        val_bpd: float | None = None
        if req.compute_density and not is_two_time:
            d_size = 28
            d_axis = np.linspace(-2.8, 2.8, d_size, dtype=np.float32)
            dgx, dgy = np.meshgrid(d_axis, d_axis)
            d_pts = np.stack([dgx.reshape(-1), dgy.reshape(-1)], axis=-1)
            cnf_grid = np.linspace(0.0, 1.0, 17, dtype=np.float32)
            log_p_grid, _ = cnf_log_prob(model, T(d_pts), cnf_grid, method="exact_fd")
            p_grid = np.exp(np.clip(log_p_grid, -20.0, 5.0))
            p_norm = p_grid / max(float(p_grid.max()), 1e-8)
            density_payload = {
                "size": d_size,
                "bounds": [-2.8, 2.8],
                "p_norm": np.round(p_norm.reshape(d_size, d_size), 3).tolist(),
            }
            val_pts = _sample_2d_eval(meta.get("dataset", "moons"), n=256, seed=999)
            val_log_p, _ = cnf_log_prob(model, T(val_pts), cnf_grid, method="exact_fd")
            val_bpd = round(float(np.mean(bits_per_dim(val_log_p, num_dims=2))), 3)

        nfe_per_step = {"euler": 1, "flow_map": 1, "heun": 2, "midpoint": 2, "rk4": 4}[req.solver]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_id": req.model_id,
            "elapsed_ms": elapsed_ms,
            "nfe": req.num_steps * nfe_per_step,
            "straightness": round(straightness, 4),
            "val_bpd": val_bpd,
            "t_grid": [round(v, 4) for v in t_grid],
            "streamlines": streamlines,
            "density": density_payload,
            "snapshots": snapshots,
        }


@app.post("/api/fmpe/infer")
def infer_fmpe(req: FMPEInferRequest) -> dict[str, Any]:
    with _GPU_LOCK:
        t0 = time.perf_counter()
        meta, (model, standardizer, _) = _load_preset(req.model_id)
        sys_name = meta["system"]
        obs_sigma = req.obs_sigma if req.obs_sigma is not None else float(meta["default_sigma"])
        system = ODE_SYSTEMS[sys_name](obs_sigma=obs_sigma)

        theta_true = (
            np.asarray(req.theta_true, dtype=np.float64)
            if req.theta_true is not None
            else np.asarray(meta["canonical_theta"], dtype=np.float64)
        )
        if len(theta_true) != system.param_dim:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {system.param_dim} parameters for {sys_name}, got {len(theta_true)}",
            )

        rng = np.random.default_rng(req.seed)
        _, x_obs_arr = system.simulate(1, rng, theta=theta_true[None, :])
        x_obs = x_obs_arr[0]
        true_clean = system.simulate_clean(theta_true[None, :])[0]

        pair_x = req.pair_x if req.pair_x is not None else int(meta["default_pair"][0])
        pair_y = req.pair_y if req.pair_y is not None else int(meta["default_pair"][1])
        if not (0 <= pair_x < system.param_dim and 0 <= pair_y < system.param_dim):
            raise HTTPException(status_code=400, detail="Invalid parameter axis pair")

        x_single = standardizer.encode_x(x_obs.reshape(1, -1))
        x_rep = np.repeat(x_single, req.num_samples, axis=0)
        z0 = rng.standard_normal((req.num_samples, system.param_dim)).astype(np.float32)
        t_grid = np.linspace(0.0, 1.0, req.num_steps + 1, dtype=np.float32)

        with Context(TRAINING=0):
            vel = ConditionalVelocity(model, T(x_rep))
            sampler = Sampler(vel, Heun)
            snaps_raw = sampler.sample_snapshots(
                T(z0).realize(), t_grid, num_snapshots=req.num_snapshots, jit=True
            )

        all_snaps = [(0.0, z0)] + snaps_raw
        snapshots = []
        final_phys = standardizer.decode_theta(all_snaps[-1][1])
        for t_val, arr_std in all_snaps:
            phys = standardizer.decode_theta(arr_std)
            pts_2d = np.stack([phys[:, pair_x], phys[:, pair_y]], axis=-1)
            snapshots.append({"t": round(float(t_val), 4), "points": np.round(pts_2d, 4).tolist()})

        eigvals, eigvecs = identifiability_spectrum(
            final_phys, system.prior_std_log, log_space=True
        )

        # Posterior predictive curves (25 draws, channel 0 = prey x(t) or sum y(t))
        n_ppc = min(25, len(final_phys))
        ppc_raw = system.simulate_clean(final_phys[:n_ppc])
        m = len(system.t_eval)
        ppc_ch0 = np.round(ppc_raw[:, :m], 4).tolist()

        # Analytical symmetry overlay in (pair_x, pair_y) space
        symmetry_curve: list[list[float]] = []
        mirror_point: list[float] | None = None
        if sys_name == "lotka_volterra_partial" and {pair_x, pair_y} == {1, 4}:
            c_true = float(theta_true[1] * theta_true[4])
            lo_x, hi_x = float(system.prior_low[pair_x]), float(system.prior_high[pair_x])
            lo_y, hi_y = float(system.prior_low[pair_y]), float(system.prior_high[pair_y])
            xs_c = np.linspace(lo_x, hi_x, 80)
            ys_c = c_true / xs_c
            mask = (ys_c >= lo_y) & (ys_c <= hi_y)
            symmetry_curve = np.round(np.stack([xs_c[mask], ys_c[mask]], axis=-1), 4).tolist()
        elif sys_name == "biexponential" and {pair_x, pair_y} == {0, 1}:
            mirror_point = [
                round(float(theta_true[pair_y]), 4),
                round(float(theta_true[pair_x]), 4),
            ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model_id": req.model_id,
            "system": sys_name,
            "elapsed_ms": elapsed_ms,
            "param_names": list(system.param_names),
            "pair": [pair_x, pair_y],
            "prior_low": system.prior_low.tolist(),
            "prior_high": system.prior_high.tolist(),
            "theta_true": [round(float(v), 4) for v in theta_true],
            "post_mean": [round(float(v), 4) for v in final_phys.mean(axis=0)],
            "post_std": [round(float(v), 4) for v in final_phys.std(axis=0)],
            "eigvals": [round(float(v), 4) for v in eigvals],
            "top_eigvec": [round(float(v), 3) for v in eigvecs[:, 0]],
            "symmetry_curve": symmetry_curve,
            "mirror_point": mirror_point,
            "ppc": {
                "t_eval": np.round(system.t_eval, 3).tolist(),
                "true_curve": np.round(true_clean[:m], 4).tolist(),
                "noisy_obs": np.round(x_obs[:m], 4).tolist(),
                "curves": ppc_ch0,
            },
            "snapshots": snapshots,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tinyflow Visual Playground v2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    logger.info(f"Starting Tinyflow Visual Playground v2 at {url} (BEAM={os.environ.get('BEAM')})")
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
