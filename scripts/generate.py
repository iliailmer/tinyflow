"""
Unified generation entry point (Hydra configuration).

Loads a trained flow-matching model and integrates the learned velocity field
from noise (t=0) to data (t=1). Supports the 2D moons dataset and image
datasets (MNIST, Fashion MNIST, CIFAR-10).

Note: the scheduler/path used during training is not needed here - the model
has already learned the velocity field.

Usage:
    # Image datasets (default config base: MNIST)
    uv run scripts/generate.py generation.model_path=model_mnist_unet_linear.safetensors
    uv run scripts/generate.py dataset=fashion_mnist generation.model_path=model_fashion_mnist_unet_linear.safetensors
    uv run scripts/generate.py dataset=cifar10 generation.model_path=model_cifar10_unet_linear.safetensors

    # Animated GIF
    uv run scripts/generate.py generation.model_path=model.safetensors --animated

    # Override grid size and steps
    uv run scripts/generate.py generation.model_path=model.safetensors generation.grid_size=3 generation.num_steps=50

    # Moons dataset - switch the base config with --config-name
    uv run scripts/generate.py --config-name=generate_moons_config generation.model_path=model_moons_neural_network_linear.safetensors
    uv run scripts/generate.py --config-name=generate_moons_config generation.model_path=model.safetensors --animated
"""

import os
import sys

import hydra
import matplotlib.pyplot as plt
import numpy as np
from _common import create_model, create_sampler, get_solver_cls, get_value_range, seed_everything
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tinygrad.tensor import Tensor as T
from tqdm import tqdm

from tinyflow.language import (
    TextDiT,
    load_tokenizer,
    sample_text,
    sample_text_flow_map,
    token_entropy,
)
from tinyflow.solver import uniform_time_grid
from tinyflow.utils import to_display

plt.style.use("ggplot")


# --------------------------------------------------------------------------
# Image datasets (MNIST, Fashion MNIST, CIFAR-10)
# --------------------------------------------------------------------------


def get_dataset_config(cfg: DictConfig):
    """Get dataset configuration."""
    dataset_type = cfg.dataset.get("type", cfg.dataset.name)

    if dataset_type in ["mnist", "fashion_mnist"]:
        return {
            "shape": (1, 28, 28),
            "is_color": False,
            "cmap": "gray",
        }
    elif dataset_type == "cifar10":
        return {
            "shape": (3, 32, 32),
            "is_color": True,
            "cmap": None,
        }
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def _image_labels(cfg: DictConfig, model, batch_size: int) -> T | None:
    if not getattr(model, "num_classes", 0):
        return None
    class_label = cfg.generation.get("class_label")
    if class_label is not None:
        return T(np.full(batch_size, int(class_label), dtype=np.int32))
    return None


def generate_image_grid(cfg: DictConfig, model, sampler, dataset_config):
    """Generate a static grid of samples."""
    grid_size = cfg.generation.grid_size
    num_steps = cfg.generation.num_steps
    dataset_name = cfg.dataset.get("type", cfg.dataset.name)

    print(f"Generating {grid_size}x{grid_size} grid ({grid_size * grid_size} samples)...")

    batch_size = grid_size * grid_size
    shape = (batch_size,) + dataset_config["shape"]
    x = sampler.sample(
        T.randn(*shape),
        uniform_time_grid(num_steps),
        labels=_image_labels(cfg, model, batch_size),
    )

    x_np = to_display(x.numpy(), get_value_range(cfg))

    # Plot grid
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    if grid_size == 1:
        axes = np.array([[axes]])
    elif len(axes.shape) == 1:
        axes = axes.reshape(-1, 1)

    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            ax = axes[i, j]

            if dataset_config["is_color"]:
                img = x_np[idx].transpose(1, 2, 0)
                ax.imshow(img)
            else:
                img = x_np[idx, 0]
                ax.imshow(img, cmap=dataset_config["cmap"], vmin=0, vmax=1)

            ax.axis("off")

    plt.tight_layout()

    # Save
    os.makedirs(cfg.generation.output_dir, exist_ok=True)
    output_file = os.path.join(
        cfg.generation.output_dir, f"generated_{dataset_name}_{grid_size}x{grid_size}.png"
    )
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_file}")

    if cfg.generation.get("show_plot", False):
        plt.show()
    else:
        plt.close()


def generate_image_animation(cfg: DictConfig, model, sampler, dataset_config):
    """Generate an animated GIF of the generation process."""
    grid_size = cfg.generation.grid_size
    num_steps = cfg.generation.num_steps
    num_frames = cfg.generation.num_frames
    fps = cfg.generation.fps
    dataset_name = cfg.dataset.get("type", cfg.dataset.name)

    print(f"Generating {grid_size}x{grid_size} animated grid with {num_frames} frames...")

    batch_size = grid_size * grid_size
    shape = (batch_size,) + dataset_config["shape"]
    snapshots = sampler.sample_snapshots(
        T.randn(*shape),
        uniform_time_grid(num_steps),
        num_frames,
        labels=_image_labels(cfg, model, batch_size),
    )
    frames = []
    value_range = get_value_range(cfg)
    for t, x_t in snapshots:
        x_normalized = to_display(x_t, value_range)

        fig, axes = plt.subplots(grid_size, grid_size, figsize=(8, 8))
        fig.suptitle(f"t = {t:.2f}", fontsize=16, y=0.98)

        if grid_size == 1:
            axes = np.array([[axes]])
        elif len(axes.shape) == 1:
            axes = axes.reshape(-1, 1)

        for row in range(grid_size):
            for col in range(grid_size):
                idx = row * grid_size + col
                ax = axes[row, col]

                if dataset_config["is_color"]:
                    ax.imshow(x_normalized[idx].transpose(1, 2, 0))
                else:
                    ax.imshow(x_normalized[idx, 0], cmap=dataset_config["cmap"], vmin=0, vmax=1)

                ax.axis("off")

        plt.tight_layout()

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(Image.fromarray(frame))
        plt.close(fig)

    # Save as GIF
    os.makedirs(cfg.generation.output_dir, exist_ok=True)
    output_file = os.path.join(
        cfg.generation.output_dir,
        f"generation_{dataset_name}_{grid_size}x{grid_size}.gif",
    )

    # Add final frame multiple times to pause at the end
    frames.extend([frames[-1]] * fps)

    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // fps,
        loop=0,
    )

    print(f"Animation saved to {output_file}")
    print(f"  Frames: {len(frames)}")
    print(f"  FPS: {fps}")
    print(f"  Duration: {len(frames) / fps:.1f} seconds")


def run_image_generation(cfg: DictConfig, animated: bool):
    """Load an image-dataset model and generate a grid or animation."""
    model_path = cfg.generation.model_path
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"\nLoading model from {model_path}...")
    model = create_model(cfg)
    model.load_weights(model_path)

    # Note: Scheduler/path not needed at generation time - the model has already
    # learned the velocity field during training
    dataset_config = get_dataset_config(cfg)
    sampler = create_sampler(cfg, model, guidance_scale=cfg.generation.get("guidance_scale", 1.0))

    if animated:
        generate_image_animation(cfg, model, sampler, dataset_config)
    else:
        generate_image_grid(cfg, model, sampler, dataset_config)


# --------------------------------------------------------------------------
# Moons (2D toy dataset)
# --------------------------------------------------------------------------


def generate_moons_grid(cfg: DictConfig, sampler):
    """Generate static visualization with multiple time snapshots."""
    n_samples = cfg.generation.n_samples
    num_steps = cfg.generation.num_steps
    num_plots = cfg.generation.num_plots

    print(f"Generating {n_samples} samples with {num_plots} snapshots...")

    snapshots = sampler.sample_snapshots(
        T.randn(n_samples, 2), uniform_time_grid(num_steps), num_plots
    )

    _, ax = plt.subplots(
        1, len(snapshots), figsize=(30, 4), sharex=True, sharey=True, squeeze=False
    )
    for i, (t, x_np) in enumerate(snapshots):
        ax[0, i].scatter(x_np[:, 0], x_np[:, 1], s=20, alpha=0.6)
        ax[0, i].set_title(f"t={t:.2f}")
        ax[0, i].set_xlim(-3, 3)
        ax[0, i].set_ylim(-3, 3)
        ax[0, i].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    os.makedirs(cfg.generation.output_dir, exist_ok=True)
    output_file = os.path.join(cfg.generation.output_dir, "moons_generation.png")
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_file}")

    if cfg.generation.get("show_plot", False):
        plt.show()
    else:
        plt.close()


def generate_moons_animation(cfg: DictConfig, sampler):
    """Generate an animated GIF of the generation process."""
    n_samples = cfg.generation.n_samples
    num_steps = cfg.generation.num_steps
    num_plots = cfg.generation.num_plots
    fps = cfg.generation.fps

    print(f"Generating {n_samples} samples with {num_plots} frames...")

    snapshots = sampler.sample_snapshots(
        T.randn(n_samples, 2), uniform_time_grid(num_steps), num_plots
    )

    # Create frames
    frames = []
    for t, x_np in tqdm(snapshots, desc="Creating frames"):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(x_np[:, 0], x_np[:, 1], s=20, alpha=0.6)
        ax.set_title(f"t = {t:.2f}", fontsize=16)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

        # Convert plot to image
        fig.canvas.draw()
        # Use buffer_rgba() for compatibility across backends
        buf = fig.canvas.buffer_rgba()
        frame = np.asarray(buf)
        # Convert RGBA to RGB
        frame = frame[:, :, :3]
        frames.append(Image.fromarray(frame))
        plt.close(fig)

    # Save as GIF
    os.makedirs(cfg.generation.output_dir, exist_ok=True)
    output_file = os.path.join(cfg.generation.output_dir, "moons_generation.gif")

    # Add final frame multiple times to pause at the end
    frames.extend([frames[-1]] * fps)

    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // fps,
        loop=0,
    )

    print(f"Animation saved to {output_file}")
    print(f"  Frames: {len(frames)}")
    print(f"  FPS: {fps}")
    print(f"  Duration: {len(frames) / fps:.1f} seconds")


def run_moons_generation(cfg: DictConfig, animated: bool):
    """Load a moons model and generate a static plot or animation."""
    model_path = cfg.generation.model_path
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"\nLoading model from {model_path}...")
    model = create_model(cfg)
    model.load_weights(model_path)

    # Note: Scheduler/path not needed at generation time - the model has already
    # learned the velocity field during training
    sampler = create_sampler(cfg, model)

    if animated:
        generate_moons_animation(cfg, sampler)
    else:
        generate_moons_grid(cfg, sampler)


# --------------------------------------------------------------------------
# Text datasets (Continuous Simplex Flow Matching / FLM)
# --------------------------------------------------------------------------


def _resolve_vocab_path(cfg: DictConfig, model_path: str) -> str:
    if explicit := cfg.generation.get("vocab_path"):
        return str(explicit)
    stem, _ = os.path.splitext(model_path)
    return f"{stem}_vocab.json"


def run_text_generation(cfg: DictConfig):
    """Load a TextDiT checkpoint and generate unconditional or prefix/suffix-infilled text."""
    model_path = cfg.generation.model_path
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    vocab_path = _resolve_vocab_path(cfg, model_path)
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(
            f"Vocab file not found: {vocab_path} (set generation.vocab_path=...)"
        )

    tokenizer = load_tokenizer(vocab_path)
    seq_len = int(cfg.dataset.get("seq_len", 128))
    print(
        f"\nLoading TextDiT from {model_path} (vocab={tokenizer.vocab_size}, seq_len={seq_len})..."
    )
    model = create_model(cfg, vocab_size=tokenizer.vocab_size, seq_len=seq_len)
    assert isinstance(model, TextDiT)
    model.load_weights(model_path)

    num_samples = int(cfg.generation.get("num_samples", 4))
    num_steps = int(cfg.generation.get("num_steps", 50))
    temperature = float(cfg.generation.get("temperature", 0.85))
    time_schedule = str(cfg.generation.get("time_schedule", "der"))
    prefix = cfg.generation.get("prefix")
    suffix = cfg.generation.get("suffix")

    prompt_ids = None
    prompt_mask = None
    if prefix or suffix:
        ids = np.zeros((num_samples, seq_len), dtype=np.int32)
        mask = np.zeros((num_samples, seq_len), dtype=bool)
        if prefix:
            p_enc = tokenizer.encode(str(prefix).replace("\\n", "\n"))
            ids[:, : len(p_enc)] = p_enc
            mask[:, : len(p_enc)] = True
        if suffix:
            s_enc = tokenizer.encode(str(suffix).replace("\\n", "\n"))
            ids[:, seq_len - len(s_enc) :] = s_enc
            mask[:, seq_len - len(s_enc) :] = True
        prompt_ids, prompt_mask = ids, mask

    if getattr(model, "two_time", False) and cfg.solver.type == "flow_map":
        texts, token_ids = sample_text_flow_map(
            model,
            tokenizer,
            num_samples=num_samples,
            seq_len=seq_len,
            num_steps=num_steps,
            temperature=temperature,
            time_schedule=time_schedule,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
        )
    else:
        texts, token_ids = sample_text(
            model,
            tokenizer,
            num_samples=num_samples,
            seq_len=seq_len,
            num_steps=num_steps,
            solver_cls=get_solver_cls(cfg),
            temperature=temperature,
            time_schedule=time_schedule,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
        )
    ent = token_entropy(token_ids)

    os.makedirs(cfg.generation.output_dir, exist_ok=True)
    out_path = os.path.join(cfg.generation.output_dir, "generated_text.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            f"# steps={num_steps} temperature={temperature} schedule={time_schedule} "
            f"entropy={ent:.3f} bits/char\n"
        )
        for i, text in enumerate(texts):
            header = f"\n--- Sample {i + 1} ---\n"
            f.write(header + text + "\n")
            print(header + text)
    print(f"\nSaved to {out_path} (entropy={ent:.3f} bits/char)")


def main_impl(cfg: DictConfig):
    """Resolve config, then dispatch to the moons, text, or image generation path."""
    animated = cfg.generation.get("animated", False)

    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    print(f"\nAnimated: {animated}")

    seed_everything(cfg)

    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    if dataset_type == "moons":
        run_moons_generation(cfg, animated)
    elif dataset_type == "text":
        run_text_generation(cfg)
    else:
        run_image_generation(cfg, animated)


@hydra.main(version_base=None, config_path="../configs", config_name="generate_config")
@logger.catch(reraise=True)
def main(cfg: DictConfig):
    """Hydra entry point. Use --config-name=generate_moons_config for the moons dataset."""
    main_impl(cfg)


if __name__ == "__main__":
    # Check for --animated flag and remove it before Hydra processes args
    animated = "--animated" in sys.argv
    if animated:
        sys.argv.remove("--animated")

    # Pass animated flag through config override
    if animated:
        sys.argv.append("generation.animated=true")

    main()
