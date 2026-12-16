"""
Train lightweight 2D flow-matching gallery checkpoints for Visual Playground v2.

Trains 6 fast MLP models (~40k params each) into weights/playground_2d/:
  - moons_std:       Standard FM on Two Moons
  - moons_ot:        Minibatch OT-FM on Two Moons (demonstrates straighter trajectories)
  - moons_flow_map:  Two-time Shortcut Flow Map on Two Moons (1-to-8 NFE generation)
  - 8gaussians_ot:   Minibatch OT-FM on 8-Gaussians ring
  - checkerboard_ot: Minibatch OT-FM on 4x4 Checkerboard
  - spiral_ot:       Minibatch OT-FM on 2-arm Swiss Spiral

Usage:
    BEAM=0 uv run experiments/train_2d_gallery.py
"""

from __future__ import annotations

import math
import os
import time

os.environ["BEAM"] = "0"

import numpy as np
from loguru import logger
from sklearn.datasets import make_moons
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.cnf import bits_per_dim, cnf_log_prob
from tinyflow.dataloader import BaseDataloader
from tinyflow.flow_map import ShortcutObjective
from tinyflow.nn import MLPNetwork
from tinyflow.nn_utils.lr_scheduler import CosineAnnealingLR
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer


def sample_2d_dataset(name: str, n: int, seed: int = 0) -> np.ndarray:
    """Sample n standardized 2D points from a canonical toy distribution."""
    rng = np.random.default_rng(seed)
    if name == "moons":
        pts, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
        pts = (pts - np.array([0.5, 0.25])) * 1.45
        return pts.astype(np.float32)
    if name == "8gaussians":
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        centers = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * 1.8
        idx = rng.integers(0, 8, size=n)
        pts = centers[idx] + rng.normal(0.0, 0.14, size=(n, 2))
        return pts.astype(np.float32)
    if name == "checkerboard":
        x1 = rng.uniform(-2.0, 2.0, size=n)
        x2_base = rng.uniform(0.0, 1.0, size=n)
        shift = (np.floor(x1) % 2) + rng.choice([-2.0, 0.0], size=n)
        x2 = x2_base + shift
        return np.stack([x1, x2], axis=-1).astype(np.float32)
    if name == "spiral":
        half = n // 2
        t1 = np.sqrt(rng.uniform(0.0, 1.0, size=half)) * 2.8 * math.pi
        t2 = np.sqrt(rng.uniform(0.0, 1.0, size=n - half)) * 2.8 * math.pi
        r1 = 0.22 * t1
        r2 = 0.22 * t2
        arm1 = np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], axis=-1)
        arm2 = np.stack([-r2 * np.cos(t2), -r2 * np.sin(t2)], axis=-1)
        pts = np.concatenate([arm1, arm2], axis=0) + rng.normal(0.0, 0.06, size=(n, 2))
        rng.shuffle(pts)
        return pts.astype(np.float32)
    raise ValueError(f"Unknown 2D dataset: {name}")


GALLERY_SPECS: list[dict] = [
    {"id": "moons_std", "dataset": "moons", "ot": False, "flow_map": False},
    {"id": "moons_ot", "dataset": "moons", "ot": True, "flow_map": False},
    {"id": "moons_flow_map", "dataset": "moons", "ot": True, "flow_map": True},
    {"id": "8gaussians_ot", "dataset": "8gaussians", "ot": True, "flow_map": False},
    {"id": "checkerboard_ot", "dataset": "checkerboard", "ot": True, "flow_map": False},
    {"id": "spiral_ot", "dataset": "spiral", "ot": True, "flow_map": False},
]


@logger.catch(reraise=True)
def main() -> None:
    out_dir = "weights/playground_2d"
    os.makedirs(out_dir, exist_ok=True)
    n_train = 8192
    batch_size = 256
    epochs = 90

    for idx, spec in enumerate(GALLERY_SPECS):
        ckpt_path = os.path.join(out_dir, f"{spec['id']}.safetensors")
        if os.path.exists(ckpt_path):
            logger.info(f"[{spec['id']:15s}] Already exists at {ckpt_path}, skipping")
            continue
        seed = 42 + idx * 17
        np.random.seed(seed)
        T.manual_seed(seed)

        data = sample_2d_dataset(spec["dataset"], n_train, seed=seed)
        loader = BaseDataloader(
            images=data,
            labels=np.zeros(n_train, dtype=np.int32),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )
        model = MLPNetwork(
            in_dim=2,
            out_dim=2,
            time_embed_dim=64,
            hidden_dims=[128, 128, 128],
            activation="swish",
            two_time=bool(spec["flow_map"]),
        )
        optim = AdamW(get_parameters(model), lr=2e-3, weight_decay=1e-4)
        total_steps = epochs * len(loader)
        sched = CosineAnnealingLR(optim, t_max=total_steps, eta_min=5e-5, warm=False)
        objective = (
            ShortcutObjective(max_steps=32, bootstrap_fraction=0.25) if spec["flow_map"] else None
        )

        trainer = Trainer(
            model=model,
            optim=optim,
            path=AffinePath(LinearScheduler()),
            time_sampler=UniformTimeSampler(),
            lr_scheduler=sched,
            ot_pairing=bool(spec["ot"]),
            ema_decay=0.99,
            grad_clip=2.0,
            objective=objective,
        )

        t0 = time.perf_counter()
        losses: list[float] = []
        trainer.train(loader, epochs, on_epoch_end=lambda _e, m, acc=losses: acc.append(m["loss"]))
        dt = time.perf_counter() - t0

        ckpt_path = os.path.join(out_dir, f"{spec['id']}.safetensors")
        with trainer.ema_weights():
            model.save_weights(ckpt_path)
            if not spec["flow_map"]:
                val_pts = sample_2d_dataset(spec["dataset"], 512, seed=999 + idx)
                grid = np.linspace(0.0, 1.0, 25, dtype=np.float32)
                log_p, _ = cnf_log_prob(model, T(val_pts), grid, method="exact_fd")
                bpd = float(np.mean(bits_per_dim(log_p, num_dims=2)))
                logger.info(
                    f"[{spec['id']:15s}] {dt:5.1f}s | loss={losses[-1]:.4f} | "
                    f"val log_p={log_p.mean():.3f} | BPD={bpd:.3f}"
                )
            else:
                logger.info(f"[{spec['id']:15s}] {dt:5.1f}s | loss={losses[-1]:.4f} (flow_map)")


if __name__ == "__main__":
    main()
