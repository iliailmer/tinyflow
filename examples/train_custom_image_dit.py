"""Minimal class-conditional image DiT flow matching example (no Hydra required).

Run:
    DEV=CPU uv run examples/train_image_dit.py
"""

import numpy as np
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

import tinyflow as tf


def make_synthetic_images(n: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Two simple color classes (warm vs cool) in [-1, 1] of shape (N, 3, 16, 16)."""
    labels = np.arange(n, dtype=np.int32) % 2
    imgs = np.zeros((n, 3, 16, 16), dtype=np.float32)
    imgs[labels == 0, 0] = 0.8
    imgs[labels == 0, 2] = -0.8
    imgs[labels == 1, 0] = -0.8
    imgs[labels == 1, 2] = 0.8
    imgs += np.random.normal(0.0, 0.05, size=imgs.shape).astype(np.float32)
    return imgs, labels


def main() -> None:
    np.random.seed(0)
    T.manual_seed(0)

    imgs, labels = make_synthetic_images(256)
    loader = tf.ArrayLoader(imgs, cond=labels, batch_size=32, shuffle=True)

    model = tf.DiT(
        in_channels=3,
        image_size=16,
        patch_size=4,
        hidden_dim=64,
        depth=2,
        num_heads=4,
        num_classes=2,
    )
    trainer = tf.Trainer(
        model,
        AdamW(get_parameters(model), lr=3e-3),
        time_sampler=tf.LogitNormalSampler(),
        ema_decay=0.95,
    )

    history = trainer.train(loader, num_epochs=15)
    print(f"Loss: {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f}")

    with trainer.ema_weights():
        sampler = tf.Sampler(model, tf.Heun, guidance_scale=2.0)
        out = sampler.sample(
            T.randn(4, 3, 16, 16),
            tf.uniform_time_grid(12),
            labels=T([0, 1, 0, 1]),
        ).numpy()
    print("Generated shape:", out.shape, "| class-0 R-B:", float((out[0, 0] - out[0, 2]).mean()))


if __name__ == "__main__":
    main()
