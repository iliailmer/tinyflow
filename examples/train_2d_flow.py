"""Minimal 2D flow matching example using the tinyflow public API (no Hydra required).

Run:
    DEV=CPU uv run examples/train_2d_flow.py
    BEAM=0 uv run examples/train_2d_flow.py
"""

import numpy as np
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

import tinyflow as tf


def make_ring(n: int = 2048, radius: float = 2.0, noise: float = 0.08) -> np.ndarray:
    angles = np.random.uniform(0, 2 * np.pi, size=n)
    r = radius + np.random.normal(0.0, noise, size=n)
    return np.stack([r * np.cos(angles), r * np.sin(angles)], axis=-1).astype(np.float32)


def main() -> None:
    np.random.seed(0)
    T.manual_seed(0)

    data = make_ring(2048)
    loader = tf.ArrayLoader(data, batch_size=256, shuffle=True)

    model = tf.MLPNetwork(in_dim=2, hidden_dims=[128, 128, 128], time_embed_dim=32)
    trainer = tf.Trainer(model, Adam(get_parameters(model), lr=2e-3), ot_pairing=True)

    history = trainer.train(loader, num_epochs=40)
    print(f"Loss: {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f}")

    samples = tf.Sampler(model, tf.Heun).sample(T.randn(512, 2), tf.uniform_time_grid(20)).numpy()
    radii = np.linalg.norm(samples, axis=-1)
    print(f"Generated radius: mean={radii.mean():.3f} (target 2.000), std={radii.std():.3f}")

    log_p, _ = tf.cnf_log_prob(model, T(data[:128]), tf.uniform_time_grid(20), method="exact")
    print(f"Exact CNF BPD: {float(tf.bits_per_dim(float(log_p.mean()), num_dims=2)):.3f}")


if __name__ == "__main__":
    main()
