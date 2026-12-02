"""
Unified training entry point (Hydra configuration + MLflow tracking).

Supports the 2D moons toy dataset (MLP) and image datasets - MNIST, Fashion
MNIST, CIFAR-10 (UNet) - selected via `dataset=...` / `model=...` overrides.

Usage:
    # Moons dataset (fast, for testing)
    uv run scripts/train.py dataset=moons model=neural_network training=moons_default scheduler=linear

    # MNIST training with default config
    uv run scripts/train.py

    # Fashion MNIST / CIFAR-10
    uv run scripts/train.py dataset=fashion_mnist
    uv run scripts/train.py dataset=cifar10 model=unet

    # Override specific parameters
    uv run scripts/train.py scheduler=cosine optimizer.lr=0.01

    # Compare multiple schedulers (multirun)
    uv run scripts/train.py -m scheduler=linear,cosine,polynomial

    # Use a pre-configured experiment
    uv run scripts/train.py +experiment=quick_test
"""

import os

import hydra
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from _common import (
    create_lr_scheduler,
    create_model,
    create_scheduler,
    create_solver,
    create_time_sampler,
    get_value_range,
    seed_everything,
)
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from sklearn.datasets import make_moons
from tinygrad.helpers import TRAINING
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters, get_state_dict, safe_save
from tinygrad.tensor import Tensor as T
from tqdm.auto import tqdm

from tinyflow.dataloader import CIFAR10Loader, FashionMNISTLoader, MNISTLoader
from tinyflow.losses import mse
from tinyflow.nn import GuidedVelocity
from tinyflow.path import AffinePath
from tinyflow.solver import uniform_time_grid
from tinyflow.trainer import CIFAR10Trainer, MNISTTrainer
from tinyflow.utils import visualize_moons

plt.style.use("ggplot")


def flatten_config(cfg: DictConfig) -> dict:
    """Flatten a nested config to dotted keys, for example {"optimizer.lr": 0.001}."""
    flat = {}

    def walk(node, prefix):
        for key, value in node.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(value, f"{name}.")
            else:
                flat[name] = value

    walk(OmegaConf.to_container(cfg, resolve=True), "")
    return flat


def create_dataloader(cfg: DictConfig):
    """Create dataloader from config (image datasets only)."""
    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    batch_size = cfg.dataset.get("batch_size", 32)
    flatten = cfg.dataset.get("flatten", False)
    shuffle = cfg.dataset.get("shuffle", True)
    value_range = get_value_range(cfg)

    if dataset_type == "mnist":
        return MNISTLoader(
            flatten=flatten, batch_size=batch_size, shuffle=shuffle, value_range=value_range
        )
    elif dataset_type == "fashion_mnist":
        path = cfg.dataset.get("path", "dataset/fashion_mnist")
        train = cfg.dataset.get("train", True)
        return FashionMNISTLoader(
            path=path,
            flatten=flatten,
            batch_size=batch_size,
            shuffle=shuffle,
            train=train,
            value_range=value_range,
        )
    elif dataset_type == "cifar10":
        path = cfg.dataset.get("path", "dataset/cifar10/cifar-10-batches-py")
        normalize = cfg.dataset.get("normalize", True)
        train = cfg.dataset.get("train", True)
        return CIFAR10Loader(
            path=path,
            batch_size=batch_size,
            shuffle=shuffle,
            train=train,
            normalize=normalize,
            value_range=value_range,
            hflip=cfg.dataset.get("hflip", False),
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def create_trainer(
    cfg: DictConfig, model, time_sampler, dataloader, optim, path, lr_scheduler=None
):
    """Create trainer from config (image datasets only)."""
    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    num_epochs = cfg.training.num_epochs
    log_interval = cfg.training.log_interval
    gradient_accumulation_steps = cfg.training.get("gradient_accumulation_steps", 1)

    if dataset_type in ["mnist", "fashion_mnist"]:
        trainer_cls = MNISTTrainer
    elif dataset_type == "cifar10":
        trainer_cls = CIFAR10Trainer
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    return trainer_cls(
        model=model,
        dataloader=dataloader,
        optim=optim,
        loss_fn=mse,
        path=path,
        num_epochs=num_epochs,
        log_interval=log_interval,
        lr_scheduler=lr_scheduler,
        time_sampler=time_sampler,
        gradient_accumulation_steps=gradient_accumulation_steps,
        ema_decay=cfg.training.get("ema_decay"),
        grad_clip=cfg.training.get("grad_clip"),
        ot_pairing=cfg.training.get("ot_pairing", False),
        label_dropout=cfg.training.get("label_dropout", 0.1),
    )


def generate_model_name(cfg: DictConfig) -> str:
    """Generate model name from config."""
    dataset = cfg.dataset.get("type", cfg.dataset.name)
    model_type = cfg.model.name
    scheduler = cfg.scheduler.type.replace("Scheduler", "").lower()
    time_sampler = cfg.time_sampler.type.lower()
    low, high = get_value_range(cfg)
    value_range = "" if (low, high) == (0.0, 1.0) else f"_vr{low:g}_{high:g}"
    return f"model_{dataset}_{model_type}_ts_{time_sampler}_{scheduler}{value_range}.safetensors"


def train_moons(cfg: DictConfig, model_name: str):
    """Training loop for the 2D moons toy dataset."""
    model = create_model(cfg)
    scheduler = create_scheduler(cfg)
    path = AffinePath(scheduler=scheduler)

    optim = Adam(get_parameters(model), lr=cfg.optimizer.lr)
    lr_scheduler = create_lr_scheduler(cfg, optim, cfg.training.num_epochs)

    time_sampler = create_time_sampler(cfg)
    loss_fn = mse
    losses = []

    pbar = tqdm(range(cfg.training.num_epochs))
    TRAINING.value = 1
    for iter_idx in pbar:
        x, _ = make_moons(n_samples=cfg.dataset.n_samples, noise=cfg.dataset.noise)
        x_1 = T(x.astype("float32"))  # pyright: ignore
        t = time_sampler.sample(x_1.shape[0], 1)  # T.rand(x_1.shape[0], 1) * 0.99  # clamping
        x_0 = T.randn(*x_1.shape)
        x_t, dx_t = path.sample(x_1=x_1, t=t, x_0=x_0)
        out = model(x_t, t=t)  # pyright: ignore

        optim.zero_grad()
        loss = loss_fn(out, dx_t)
        loss.backward()
        loss_val = loss.item()
        losses.append(loss_val)

        if iter_idx % cfg.training.log_interval == 0:
            desc = f"Loss: {loss_val:.4e}"
            metrics = {"loss": loss_val}
            if lr_scheduler is not None:
                metrics["learning_rate"] = lr_scheduler.get_lr()
                desc += f" | LR: {lr_scheduler.get_lr():.6f}"
            mlflow.log_metrics(metrics, step=iter_idx)
            pbar.set_description_str(desc)

        optim.step()

        if lr_scheduler is not None:
            lr_scheduler.step(iter_idx)

    if cfg.training.get("save_model", True):
        safe_save(get_state_dict(model), model_name)
        logger.info(f"✓ Model saved to: {model_name}")

    output_dir = cfg.get("output_dir", "outputs")
    if cfg.training.get("log_artifacts", True):
        os.makedirs(output_dir, exist_ok=True)

        fig = plt.figure(figsize=(10, 4))
        plt.plot(losses)
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Training Loss Over Time")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "loss_curve.png"))
        mlflow.log_figure(fig, "loss_curve.png")
        plt.close(fig)

    if cfg.training.get("generate_samples", True):
        num_samples = cfg.training.get("n_samples", 100)
        x = T.randn(num_samples, 2)
        time_grid = uniform_time_grid(round(1 / cfg.training.step_size))

        solver = create_solver(cfg, model)
        image_path = visualize_moons(
            x,
            solver=solver,
            time_grid=time_grid,
            num_plots=cfg.training.get("num_plots", 10),
            save_path=os.path.join(output_dir, "moons_generation.png"),
        )
        mlflow.log_artifact(image_path, "generated_images")


def _with_suffix(path: str, suffix: str) -> str:
    stem, ext = os.path.splitext(path)
    return f"{stem}{suffix}{ext}"


def train_images(cfg: DictConfig, model_name: str):
    """Training loop for image datasets (MNIST, Fashion MNIST, CIFAR-10)."""
    model = create_model(cfg)
    scheduler = create_scheduler(cfg)
    path = AffinePath(scheduler=scheduler)

    optim = Adam(get_parameters(model), lr=cfg.optimizer.lr)
    dataloader = create_dataloader(cfg)
    accumulation = cfg.training.get("gradient_accumulation_steps", 1)
    total_steps = cfg.training.num_epochs * len(dataloader) // accumulation
    lr_scheduler = create_lr_scheduler(cfg, optim, total_steps)

    time_sampler = create_time_sampler(cfg)
    trainer = create_trainer(cfg, model, time_sampler, dataloader, optim, path, lr_scheduler)

    checkpoint_every = cfg.training.get("checkpoint_every")
    state_path = _with_suffix(model_name, "_state")
    start_epoch = trainer.load_state(cfg.training.resume) if cfg.training.get("resume") else 0

    def save_checkpoint(epoch_idx: int):
        epoch = epoch_idx + 1
        if checkpoint_every and epoch % checkpoint_every == 0:
            trainer.save_weights(_with_suffix(model_name, f"_ep{epoch:03d}"))
            trainer.save_state(state_path, epoch)

    model = trainer.train(on_epoch_end=save_checkpoint, start_epoch=start_epoch)
    if cfg.training.get("save_model", True):
        trainer.save_weights(model_name)
    if cfg.training.num_epochs > start_epoch and (
        (checkpoint_every and cfg.training.num_epochs % checkpoint_every != 0)
        or cfg.training.get("save_state", False)
    ):
        trainer.save_state(state_path, cfg.training.num_epochs)

    if cfg.training.get("log_artifacts", True):
        trainer.plot_loss(cfg.get("output_dir", "outputs"))

    with trainer.ema_weights():
        if cfg.training.get("generate_samples", True):
            rhs = model
            if getattr(model, "num_classes", 0):
                n = cfg.training.get("n_samples", 1)
                labels = T(np.arange(n) % model.num_classes)
                rhs = GuidedVelocity(model, labels, cfg.training.get("guidance_scale", 1.0))
            solver = create_solver(cfg, rhs)
            trainer.predict(cfg, solver)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
@logger.catch(reraise=True)
def main(cfg: DictConfig):
    """Hydra entry point; dispatches on dataset type."""
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    seed_everything(cfg)

    model_name = cfg.get("model_name", generate_model_name(cfg))
    model_name = f"weights/{model_name}"
    os.makedirs("weights", exist_ok=True)
    logger.info(f"\nModel will be saved as: {model_name}")

    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name=dataset_type):
        mlflow.log_params(flatten_config(cfg))
        mlflow.log_param("model_path", model_name)
        mlflow.set_tags(
            {
                "dataset": dataset_type,
                "model": cfg.model.type,
                "scheduler": cfg.scheduler.type,
                "solver": cfg.solver.type,
                "time_sampler": cfg.time_sampler.type,
            }
        )
        if dataset_type == "moons":
            train_moons(cfg, model_name)
        else:
            train_images(cfg, model_name)


if __name__ == "__main__":
    main()
