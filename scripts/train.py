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
from _common import (
    IMAGE_SHAPES,
    create_flow_map_objective,
    create_lr_scheduler,
    create_model,
    create_sampler,
    create_scheduler,
    create_time_sampler,
    get_solver_cls,
    get_value_range,
    seed_everything,
)
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.dataloader import CIFAR10Loader, FashionMNISTLoader, MNISTLoader, MoonsLoader
from tinyflow.engine import FlowTextEngine
from tinyflow.language import (
    ChatInstructLoader,
    SimplexFlowMapObjective,
    SimplexFlowObjective,
    TextDiT,
    TextLoader,
    sample_text,
    sample_text_flow_map,
    token_entropy,
)
from tinyflow.losses import mse
from tinyflow.path import AffinePath
from tinyflow.solver import uniform_time_grid
from tinyflow.trainer import Trainer
from tinyflow.utils import visualize_cifar10, visualize_mnist, visualize_moons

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
    """Create dataloader from config."""
    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    if dataset_type == "moons":
        return MoonsLoader(n_samples=cfg.dataset.n_samples, noise=cfg.dataset.noise)
    if dataset_type == "text":
        return TextLoader(
            path=cfg.dataset.get("path", "dataset/tiny_shakespeare/input.txt"),
            seq_len=cfg.dataset.get("seq_len", 128),
            batch_size=cfg.dataset.get("batch_size", 64),
            shuffle=cfg.dataset.get("shuffle", True),
            train=cfg.dataset.get("train", True),
            val_split=cfg.dataset.get("val_split", 0.1),
            tokenizer_type=cfg.dataset.get("tokenizer", "char"),
            vocab_size=int(cfg.dataset.get("vocab_size", 512)),
        )
    if dataset_type == "chat":
        return ChatInstructLoader(
            path=cfg.dataset.get("path", "dataset/tinystories_instruct/input.txt"),
            seq_len=cfg.dataset.get("seq_len", 128),
            batch_size=cfg.dataset.get("batch_size", 48),
            shuffle=cfg.dataset.get("shuffle", True),
            train=cfg.dataset.get("train", True),
            val_split=cfg.dataset.get("val_split", 0.05),
            vocab_size=int(cfg.dataset.get("vocab_size", 2048)),
        )

    batch_size = cfg.dataset.get("batch_size", 32)
    flatten = cfg.dataset.get("flatten", False)
    shuffle = cfg.dataset.get("shuffle", True)
    value_range = get_value_range(cfg)

    if dataset_type == "mnist":
        return MNISTLoader(
            flatten=flatten, batch_size=batch_size, shuffle=shuffle, value_range=value_range
        )
    if dataset_type == "fashion_mnist":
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
    if dataset_type == "cifar10":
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
    raise ValueError(f"Unknown dataset type: {dataset_type}")


def create_trainer(
    cfg: DictConfig, model, time_sampler, optim, path, lr_scheduler=None, *, dataloader=None
) -> Trainer:
    """Create Trainer from config."""
    sample_prior = None
    if isinstance(dataloader, (TextLoader, ChatInstructLoader)):
        vocab_size = dataloader.vocab_size
        if cfg.training.get("flow_map") in ("fmlm", "shortcut"):
            if not getattr(model, "two_time", False):
                raise ValueError("FMLM distillation requires model.two_time=true")
            teacher = None
            teacher_path = cfg.training.get("teacher_weights") or cfg.training.get("init_weights")
            if teacher_path and cfg.training.get("frozen_teacher", True):
                logger.info(f"Loading frozen FLM teacher from: {teacher_path}")
                teacher = TextDiT(
                    vocab_size=vocab_size,
                    seq_len=dataloader.seq_len,
                    hidden_dim=cfg.model.hidden_dim,
                    depth=cfg.model.depth,
                    num_heads=cfg.model.num_heads,
                    mlp_dim=cfg.model.get("mlp_dim", None),
                    time_embed_dim=cfg.model.get("time_embed_dim", 256),
                    dropout=0.0,
                    qk_norm=cfg.model.get("qk_norm", True),
                    zero_init=cfg.model.get("zero_init", True),
                    two_time=False,
                )
                teacher.load_weights(str(teacher_path))
            objective = SimplexFlowMapObjective(
                vocab_size=vocab_size,
                max_steps=int(cfg.training.get("flow_map_max_steps", 32)),
                bootstrap_fraction=float(cfg.training.get("flow_map_bootstrap", 0.5)),
                teacher=teacher,
                teacher_temperature=float(cfg.training.get("teacher_temperature", 1.0)),
                time_schedule=str(cfg.training.get("time_schedule", "der")),
            )
        else:
            objective = SimplexFlowObjective(vocab_size)
        sample_prior = lambda shape: T.randn(*shape, vocab_size)  # noqa: E731
    else:
        objective = create_flow_map_objective(cfg)
        if objective is not None and not getattr(model, "two_time", False):
            raise ValueError("training.flow_map requires a model with model.two_time=true")
    return Trainer(
        model=model,
        optim=optim,
        path=path,
        time_sampler=time_sampler,
        loss_fn=mse,
        lr_scheduler=lr_scheduler,
        gradient_accumulation_steps=cfg.training.get("gradient_accumulation_steps", 1),
        ema_decay=cfg.training.get("ema_decay"),
        grad_clip=cfg.training.get("grad_clip"),
        ot_pairing=cfg.training.get("ot_pairing", False),
        label_dropout=cfg.training.get("label_dropout", 0.1),
        sample_prior=sample_prior,
        objective=objective,
    )


def generate_model_name(cfg: DictConfig) -> str:
    """Generate model name from config."""
    dataset = cfg.dataset.name
    model_type = cfg.model.name
    scheduler = cfg.scheduler.type.replace("Scheduler", "").lower()
    time_sampler = cfg.time_sampler.type.lower()
    low, high = get_value_range(cfg)
    value_range = "" if (low, high) == (0.0, 1.0) else f"_vr{low:g}_{high:g}"
    return f"model_{dataset}_{model_type}_ts_{time_sampler}_{scheduler}{value_range}.safetensors"


def _with_suffix(path: str, suffix: str) -> str:
    stem, ext = os.path.splitext(path)
    return f"{stem}{suffix}{ext}"


def plot_loss(losses: list[float], output_dir: str) -> None:
    """Save the training loss curve and log it to MLflow."""
    fig = plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss Over Time")
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    mlflow.log_figure(fig, "loss_curve.png")
    plt.close(fig)


def generate_samples(cfg: DictConfig, dataset_type: str, model, *, dataloader=None) -> None:
    """Generate post-training samples, save to output_dir, and log to MLflow."""
    output_dir = cfg.get("output_dir", "outputs")
    num_steps = round(1 / cfg.training.step_size)
    if dataset_type in ("text", "chat"):
        assert isinstance(model, TextDiT) and isinstance(
            dataloader, (TextLoader, ChatInstructLoader)
        )
        n = cfg.training.get("n_samples", 4)
        temperature = float(cfg.training.get("temperature", 0.85))
        time_schedule = str(cfg.training.get("time_schedule", "der"))
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, "samples.txt")
        if dataset_type == "chat":
            engine = FlowTextEngine(model, dataloader.tokenizer, use_jit=False)
            prompts = [
                "Write a story: A brave little frog finds a shiny key in the forest.",
                "Write a story: Lily and her dog Max build a tall snow castle in the park.",
                "Write a story using happy, star, boat: Tom sails a paper boat on a pond at night.",
            ]
            steps_list = (1, 2, 4, 8) if getattr(model, "two_time", False) else (num_steps,)
            with open(out_path, "w", encoding="utf-8") as f:
                for steps in steps_list:
                    f.write(f"=== Chat {steps}-NFE | temperature={temperature} ===\n")
                    for p in prompts:
                        p_ids = engine.format_prompt(p)
                        res = engine.generate_block(
                            prefix_ids=p_ids,
                            num_steps=steps,
                            temperature=temperature,
                            time_schedule=time_schedule,
                        )
                        f.write(f"\nUser: {p}\nAssistant: {res.text}\n")
                    f.write("\n")
            logger.info(f"Saved chat samples to {out_path}")
            mlflow.log_artifact(out_path, "generated_text")
            return
        if getattr(model, "two_time", False) and cfg.training.get("flow_map") in (
            "fmlm",
            "shortcut",
        ):
            with open(out_path, "w", encoding="utf-8") as f:
                for nfe in (1, 2, 4, 8):
                    texts, token_ids = sample_text_flow_map(
                        model,
                        dataloader.tokenizer,
                        num_samples=n,
                        num_steps=nfe,
                        temperature=temperature,
                        time_schedule=time_schedule,
                    )
                    ent = token_entropy(token_ids)
                    mlflow.log_metric(f"gen_token_entropy_nfe{nfe}", ent)
                    f.write(
                        f"=== FMLM {nfe}-NFE | temperature={temperature} | entropy={ent:.3f} bits/tok ===\n"
                    )
                    for i, text in enumerate(texts):
                        f.write(f"\n--- Sample {i + 1} ---\n{text}\n")
                    f.write("\n")
            logger.info(f"Saved FMLM 1/2/4/8-NFE text samples to {out_path}")
            mlflow.log_artifact(out_path, "generated_text")
            return

        texts, token_ids = sample_text(
            model,
            dataloader.tokenizer,
            num_samples=n,
            num_steps=num_steps,
            solver_cls=get_solver_cls(cfg),
            temperature=temperature,
            time_schedule=time_schedule,
        )
        ent = token_entropy(token_ids)
        mlflow.log_metric("gen_token_entropy", ent)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# steps={num_steps} temperature={temperature} entropy={ent:.3f} bits/tok\n")
            for i, text in enumerate(texts):
                f.write(f"\n--- Sample {i + 1} ---\n{text}\n")
        logger.info(f"Saved text samples to {out_path} (entropy={ent:.3f} bits/tok)")
        mlflow.log_artifact(out_path, "generated_text")
        return

    time_grid = uniform_time_grid(num_steps)
    num_plots = cfg.training.get("num_plots", 10)
    sampler = create_sampler(cfg, model, guidance_scale=cfg.training.get("guidance_scale", 1.0))

    if dataset_type == "moons":
        n = cfg.training.get("n_samples", 100)
        image_path = visualize_moons(
            T.randn(n, 2),
            sampler=sampler,
            time_grid=time_grid,
            num_plots=num_plots,
            save_path=os.path.join(output_dir, "moons_generation.png"),
        )
    else:
        n = cfg.training.get("n_samples", 1)
        channels, size = IMAGE_SHAPES[dataset_type]
        visualize = visualize_cifar10 if dataset_type == "cifar10" else visualize_mnist
        out_name = "cifar10_generation.png" if dataset_type == "cifar10" else "mnist_generation.png"
        image_path = visualize(
            T.randn(n, channels, size, size),
            sampler=sampler,
            time_grid=time_grid,
            num_plots=num_plots,
            save_path=os.path.join(output_dir, out_name),
            value_range=get_value_range(cfg),
        )
    mlflow.log_artifact(image_path, "generated_images")


def run_training(cfg: DictConfig, dataset_type: str, model_name: str) -> None:
    """Unified training flow for 2D moons, image, and text datasets."""
    dataloader = create_dataloader(cfg)
    if isinstance(dataloader, (TextLoader, ChatInstructLoader)):
        model = create_model(cfg, vocab_size=dataloader.vocab_size, seq_len=dataloader.seq_len)
    else:
        model = create_model(cfg)
    if init_weights := cfg.training.get("init_weights"):
        logger.info(f"Warm-starting weights from: {init_weights}")
        model.load_weights(init_weights, strict=False)
    scheduler = create_scheduler(cfg)
    path = AffinePath(scheduler=scheduler)

    optim = Adam(get_parameters(model), lr=cfg.optimizer.lr)
    accumulation = cfg.training.get("gradient_accumulation_steps", 1)
    num_epochs = cfg.training.num_epochs
    total_steps = num_epochs * len(dataloader) // accumulation
    lr_scheduler = create_lr_scheduler(cfg, optim, total_steps)

    vocab_size = (
        dataloader.vocab_size if isinstance(dataloader, (TextLoader, ChatInstructLoader)) else None
    )
    time_sampler = create_time_sampler(cfg, vocab_size=vocab_size)
    trainer = create_trainer(
        cfg, model, time_sampler, optim, path, lr_scheduler, dataloader=dataloader
    )

    checkpoint_every = cfg.training.get("checkpoint_every")
    log_interval = cfg.training.get("log_interval", 1)
    state_path = _with_suffix(model_name, "_state")
    start_epoch = trainer.load_state(cfg.training.resume) if cfg.training.get("resume") else 0
    throttle_logs = len(dataloader) == 1

    def on_epoch_end(epoch_idx: int, metrics: dict[str, float]) -> None:
        epoch = epoch_idx + 1
        if not throttle_logs or epoch_idx % log_interval == 0 or epoch == num_epochs:
            mlflow.log_metrics(metrics, step=epoch_idx)
            if not throttle_logs:
                logger.info(f"Epoch {epoch}/{num_epochs} | Loss: {metrics['loss']:.4f}")
        if checkpoint_every and epoch % checkpoint_every == 0:
            trainer.save_weights(_with_suffix(model_name, f"_ep{epoch:03d}"))
            trainer.save_state(state_path, epoch)

    trainer.train(
        dataloader,
        num_epochs,
        start_epoch=start_epoch,
        on_epoch_end=on_epoch_end,
        progress=True,
    )

    if cfg.training.get("save_model", True):
        trainer.save_weights(model_name)
        if isinstance(dataloader, (TextLoader, ChatInstructLoader)):
            vocab_path = _with_suffix(model_name, "_vocab").replace(".safetensors", ".json")
            dataloader.tokenizer.save(vocab_path)
    if num_epochs > start_epoch and (
        (checkpoint_every and num_epochs % checkpoint_every != 0)
        or cfg.training.get("save_state", False)
    ):
        trainer.save_state(state_path, num_epochs)

    if cfg.training.get("log_artifacts", True):
        plot_loss(trainer.losses, cfg.get("output_dir", "outputs"))

    with trainer.ema_weights():
        if cfg.training.get("generate_samples", True):
            generate_samples(cfg, dataset_type, model, dataloader=dataloader)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
@logger.catch(reraise=True)
def main(cfg: DictConfig):
    """Hydra entry point; runs the unified flow-matching training loop."""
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
        run_training(cfg, dataset_type, model_name)


if __name__ == "__main__":
    main()
