"""
Interactive visual playground for Tinyflow (Images, Language FLM, and 2D Flow Geometry).

Runs a local FastAPI server serving a single-page web UI backed by trained Tinygrad checkpoints
at BEAM=0 (safe for Metal sampling) with serialized GPU execution.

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
from tinygrad.tensor import Tensor as T

from tinyflow.language import (
    SimplexVelocity,
    TextDiT,
    der_time_grid,
    load_tokenizer,
    token_entropy,
)
from tinyflow.nn import DiT, NeuralNetwork, UNet
from tinyflow.sampler import Sampler
from tinyflow.solver import SOLVERS, uniform_time_grid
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

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_PATH = Path(__file__).resolve().parent / "playground_ui.html"

_GPU_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Checkpoint registry
# ---------------------------------------------------------------------------


def _preset_registry() -> dict[str, dict[str, Any]]:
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
            "default_temperature": 0.8,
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
        "moons_mlp": {
            "id": "moons_mlp",
            "modality": "moons",
            "name": "MLP Vector Field (2D Moons)",
            "description": "2D flow-matching velocity network for interactive vector-field and ODE geometry inspection",
            "checkpoint": str(
                ROOT_DIR / "weights/model_moons_neural_network_ts_uniform_linear.safetensors"
            ),
            "default_solver": "euler",
            "default_steps": 20,
            "solvers": ["euler", "heun", "midpoint", "rk4"],
        },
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
    elif model_id == "moons_mlp":
        model = NeuralNetwork(in_dim=2, time_embed_dim=64, out_dim=2)
        model.load_weights(ckpt)
        bundle = model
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
    # Per-sample spherical interpolation preserves Gaussian norm cleanly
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


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class ImageGenerateRequest(BaseModel):
    model_id: str = "dit_s_cifar10"
    seed: int = 42
    seed_b: int | None = None
    slerp: float = Field(0.0, ge=0.0, le=1.0)
    noise_scale: float = Field(1.0, ge=0.1, le=2.5)
    class_label: int | None = None  # None -> cycle across classes
    num_samples: int = Field(4, ge=1, le=9)
    guidance_scale: float = Field(2.0, ge=0.0, le=6.0)
    solver: str = "heun"
    num_steps: int = Field(25, ge=1, le=100)
    time_warp: str = "uniform"
    num_snapshots: int = Field(12, ge=2, le=25)


class TextGenerateRequest(BaseModel):
    model_id: str = "flm_tinystories_bpe"
    seed: int = 42
    noise_scale: float = Field(1.0, ge=0.2, le=2.0)
    solver: str = "euler"
    num_steps: int = Field(50, ge=1, le=100)
    temperature: float = Field(0.85, ge=0.15, le=2.0)
    time_schedule: str = "der"
    prefix: str = ""
    suffix: str = ""
    num_snapshots: int = Field(16, ge=2, le=30)


class MoonsSimulateRequest(BaseModel):
    model_id: str = "moons_mlp"
    seed: int = 42
    n_samples: int = Field(400, ge=50, le=1000)
    noise_scale: float = Field(1.0, ge=0.2, le=2.5)
    solver: str = "euler"
    num_steps: int = Field(20, ge=1, le=60)
    time_warp: str = "uniform"
    num_snapshots: int = Field(15, ge=2, le=30)
    field_grid: int = Field(15, ge=7, le=23)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Tinyflow Visual Playground")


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

        value_range = meta["value_range"]
        snapshots = []
        for t_val, arr in snapshots_raw:
            imgs = [_array_to_png_data_url(arr[i], value_range) for i in range(req.num_samples)]
            snapshots.append(
                {
                    "t": round(float(t_val), 4),
                    "images": imgs,
                    "std": round(float(arr.std()), 3),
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

        # Validate & build optional prefix/suffix infilling mask
        prompt_ids = np.zeros((1, seq_len), dtype=np.int32)
        prompt_mask = np.zeros((1, seq_len), dtype=bool)
        if req.prefix:
            try:
                p_enc = tokenizer.encode(req.prefix)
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

        if req.solver == "flow_map":
            if not getattr(model, "two_time", False):
                raise HTTPException(
                    status_code=400,
                    detail="flow_map solver requires a two-time FMLM model (e.g. fmlm_tinystories_bpe)",
                )
            e_prompt = (
                T(prompt_ids).one_hot(vocab_size).cast("float32").realize() if has_prompt else None
            )
            p_mask_bc = T(prompt_mask).reshape(1, seq_len, 1).realize() if has_prompt else None
            x_cur = x_0
            # Initial t=0 prediction
            s0 = T.zeros(1, 1).realize()
            d0 = T.full((1, 1), t_grid[1] - t_grid[0], dtype="float32").realize()
            probs0 = (model(x_cur, s0, d=d0) / req.temperature).softmax(axis=-1).numpy()[0]
            ids0 = probs0.argmax(axis=-1).astype(np.int32)
            conf0 = probs0.max(axis=-1)
            if has_prompt:
                ids0[prompt_mask[0]] = prompt_ids[0, prompt_mask[0]]
                conf0[prompt_mask[0]] = 1.0
            snapshots.append(
                {
                    "t": 0.0,
                    "text": tokenizer.decode(ids0),
                    "tokens": [tokenizer.decode([int(tok_id)]) for tok_id in ids0],
                    "confidences": [round(float(c), 3) for c in conf0],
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
                ids = probs_np.argmax(axis=-1).astype(np.int32)
                conf = probs_np.max(axis=-1)
                if has_prompt:
                    ids[prompt_mask[0]] = prompt_ids[0, prompt_mask[0]]
                    conf[prompt_mask[0]] = 1.0
                final_ids = ids[None, :]
                snapshots.append(
                    {
                        "t": round(float(t_val), 4),
                        "text": tokenizer.decode(ids),
                        "tokens": [tokenizer.decode([int(tok_id)]) for tok_id in ids],
                        "confidences": [round(float(c), 3) for c in conf],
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
                    ids = x1_arr.argmax(axis=-1).astype(np.int32)
                    ex = np.exp((x1_arr - x1_arr.max(axis=-1, keepdims=True)) * 4.0)
                    conf = (ex.max(axis=-1) / ex.sum(axis=-1)).astype(np.float32)
                    final_ids = ids[None, :]
                else:
                    x_cur = T(arr).realize()
                    t_batch = T(np.array([[t_val]], dtype=np.float32)).realize()
                    logits = model(x_cur, t_batch)
                    probs = (logits / req.temperature).softmax(axis=-1).numpy()[0]
                    ids = probs.argmax(axis=-1).astype(np.int32)
                    conf = probs.max(axis=-1)
                    if has_prompt:
                        ids[prompt_mask[0]] = prompt_ids[0, prompt_mask[0]]
                        conf[prompt_mask[0]] = 1.0
                snapshots.append(
                    {
                        "t": round(float(t_val), 4),
                        "text": tokenizer.decode(ids),
                        "tokens": [tokenizer.decode([int(tok_id)]) for tok_id in ids],
                        "confidences": [round(float(c), 3) for c in conf],
                    }
                )
            nfe_per_step = {"euler": 1, "heun": 2, "midpoint": 2}[req.solver]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_id": req.model_id,
            "elapsed_ms": elapsed_ms,
            "nfe": req.num_steps * nfe_per_step,
            "entropy": round(token_entropy(final_ids), 3),
            "t_grid": [round(v, 4) for v in t_grid],
            "clamped_indices": clamped_indices,
            "snapshots": snapshots,
        }


@app.post("/api/moons/simulate")
def simulate_moons(req: MoonsSimulateRequest) -> dict[str, Any]:
    if req.solver not in SOLVERS or req.solver == "flow_map":
        raise HTTPException(status_code=400, detail=f"Unsupported moons solver: {req.solver}")

    with _GPU_LOCK:
        t0 = time.perf_counter()
        _, model = _load_preset(req.model_id)
        t_grid = _warped_time_grid(req.num_steps, req.time_warp)

        x_0_np = (
            np.random.default_rng(req.seed).standard_normal((req.n_samples, 2)) * req.noise_scale
        ).astype(np.float32)
        x_0 = T(x_0_np).realize()

        sampler = Sampler(model, SOLVERS[req.solver])
        snapshots_raw = sampler.sample_snapshots(
            x_0, t_grid, num_snapshots=req.num_snapshots, jit=req.num_steps >= 4
        )

        # Evaluate 2D velocity field on a uniform [-2.8, 2.8]^2 grid at each snapshot time
        axis = np.linspace(-2.8, 2.8, req.field_grid, dtype=np.float32)
        gx, gy = np.meshgrid(axis, axis)
        grid_pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
        grid_t = T(grid_pts).realize()

        snapshots = []
        for t_val, pts in snapshots_raw:
            t_in = T(np.full((len(grid_pts), 1), float(t_val), dtype=np.float32)).realize()
            vel = model(grid_t, t_in).numpy()
            snapshots.append(
                {
                    "t": round(float(t_val), 4),
                    "points": np.round(pts, 3).tolist(),
                    "field": np.round(np.concatenate([grid_pts, vel], axis=-1), 3).tolist(),
                }
            )

        nfe_per_step = {"euler": 1, "heun": 2, "midpoint": 2, "rk4": 4}[req.solver]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_id": req.model_id,
            "elapsed_ms": elapsed_ms,
            "nfe": req.num_steps * nfe_per_step,
            "t_grid": [round(v, 4) for v in t_grid],
            "snapshots": snapshots,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tinyflow Visual Playground")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    logger.info(f"Starting Tinyflow Visual Playground at {url} (BEAM={os.environ.get('BEAM')})")
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
