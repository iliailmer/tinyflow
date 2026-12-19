import os
import pickle

import numpy as np
from loguru import logger

from tinyflow.sampler import Sampler


def _save_snapshot_row(snapshots, draw, save_path: str) -> str:
    from matplotlib import pyplot as plt

    _, axes = plt.subplots(
        1, len(snapshots), figsize=(30, 4), sharex=True, sharey=True, squeeze=False
    )
    for ax, (t, x_np) in zip(axes[0], snapshots, strict=True):
        draw(ax, x_np)
        ax.set_title(f"t={t:.2f}")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved {save_path}")
    plt.close()
    return save_path


def visualize_moons(
    x, sampler: Sampler, time_grid, num_plots=10, save_path="outputs/moons_generation.png"
):
    def draw(ax, x_np):
        ax.scatter(x_np[:, 0], x_np[:, 1], s=20, alpha=0.6)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True, alpha=0.3)

    snapshots = sampler.sample_snapshots(x, time_grid, num_plots)
    return _save_snapshot_row(snapshots, draw, save_path)


def to_display(x_np: np.ndarray, value_range: tuple[float, float]) -> np.ndarray:
    """Map images from the training value range to [0, 1] and clip. No rescaling by content."""
    low, high = value_range
    return np.clip((x_np - low) / (high - low), 0, 1)


def visualize_mnist(
    x,
    sampler: Sampler,
    time_grid,
    num_plots=10,
    save_path="outputs/mnist_generation.png",
    value_range=(0.0, 1.0),
):
    def draw(ax, x_np):
        img = to_display(x_np[0].reshape((28, 28)), value_range)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    snapshots = sampler.sample_snapshots(x, time_grid, num_plots)
    return _save_snapshot_row(snapshots, draw, save_path)


def visualize_cifar10(
    x,
    sampler: Sampler,
    time_grid,
    num_plots=10,
    save_path="outputs/cifar10_generation.png",
    value_range=(0.0, 1.0),
):
    """Plot the first sample of x of shape (batch_size, 3, 32, 32) at intermediate times."""

    def draw(ax, x_np):
        ax.imshow(to_display(x_np[0].transpose(1, 2, 0), value_range))
        ax.axis("off")

    snapshots = sampler.sample_snapshots(x, time_grid, num_plots)
    return _save_snapshot_row(snapshots, draw, save_path)


def unpickle(file):
    with open(file, "rb") as fo:
        dct = pickle.load(fo, encoding="bytes")
    return dct
