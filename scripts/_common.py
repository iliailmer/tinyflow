"""Shared Hydra config helpers used by scripts/train.py and scripts/generate.py."""

import numpy as np
from omegaconf import DictConfig
from tinygrad.tensor import Tensor as T

from tinyflow.nn import NeuralNetwork, UNet
from tinyflow.nn_utils.lr_scheduler import (
    CosineAnnealingLR,
    NullLRScheduler,
    StepLRScheduler,
    WarmupScheduler,
)
from tinyflow.path.scheduler import (
    CosineScheduler,
    LinearScheduler,
    LinearVarPresScheduler,
    PolynomialScheduler,
)
from tinyflow.solver import DDIM, RK4, Euler, Heun, MidpointSolver
from tinyflow.time_sampler import (
    BaseTimeSampler,
    CosSampler,
    LogitNormalSampler,
    ModeHeavyTailSampler,
    UniformTimeSampler,
)
from tinyflow.utils import preprocess_time

IMAGE_SHAPES = {"mnist": (1, 28), "fashion_mnist": (1, 28), "cifar10": (3, 32)}


def create_model(cfg: DictConfig):
    """Create model from config."""
    model_type = cfg.model.type
    if model_type == "neural_network":
        return NeuralNetwork(
            in_dim=cfg.model.input_dim,
            time_embed_dim=cfg.model.time_embed_dim,
            out_dim=cfg.model.output_dim,
        )

    dataset_type = cfg.dataset.get("type", cfg.dataset.name)
    if model_type == "unet" and dataset_type in IMAGE_SHAPES:
        in_channels, image_size = IMAGE_SHAPES[dataset_type]
        return UNet(
            in_channels=in_channels,
            image_size=image_size,
            channels=list(cfg.model.channels),
            blocks_per_level=cfg.model.blocks_per_level,
            attention_resolutions=list(cfg.model.attention_resolutions),
            num_heads=cfg.model.get("num_heads", 4),
            time_embed_dim=cfg.model.time_embed_dim,
            dropout=cfg.model.get("dropout", 0.0),
            num_classes=cfg.model.get("num_classes", 0),
            adaptive_norm=cfg.model.get("adaptive_norm", True),
            zero_init=cfg.model.get("zero_init", True),
        )

    raise ValueError(f"Unknown model type: {model_type} with dataset type: {dataset_type}")


def create_time_sampler(cfg: DictConfig) -> BaseTimeSampler:
    """Create training time sampler from config."""
    sampler_type = cfg.time_sampler.type
    if sampler_type == "uniform":
        return UniformTimeSampler(cfg.time_sampler.low, cfg.time_sampler.high)
    if sampler_type == "logit_normal":
        return LogitNormalSampler(cfg.time_sampler.mean, cfg.time_sampler.stddev)
    if sampler_type == "mode_heavy_tail":
        return ModeHeavyTailSampler(cfg.time_sampler.scale)
    if sampler_type == "cos":
        return CosSampler()
    raise ValueError(f"Unknown time sampler: {sampler_type}")


def seed_everything(cfg: DictConfig):
    """Seed tinygrad and NumPy (dataloader shuffling, make_moons) from cfg.seed."""
    seed = cfg.get("seed")
    if seed is not None:
        T.manual_seed(seed)
        np.random.seed(seed)


def get_value_range(cfg: DictConfig) -> tuple[float, float]:
    """Range of the image values in training, from dataset.value_range. Default (0, 1)."""
    low, high = cfg.dataset.get("value_range", [0.0, 1.0])
    return float(low), float(high)


def create_scheduler(cfg: DictConfig):
    """Create flow-matching path scheduler from config."""
    scheduler_type = cfg.scheduler.type
    if scheduler_type == "LinearScheduler":
        return LinearScheduler()
    if scheduler_type == "CosineScheduler":
        return CosineScheduler()
    if scheduler_type == "LinearVarPresScheduler":
        return LinearVarPresScheduler()
    if scheduler_type == "PolynomialScheduler":
        degree = cfg.scheduler.get("degree", 2)
        return PolynomialScheduler(degree)
    raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def _cosine_scheduler(sched_cfg: DictConfig, optimizer, steps: int | None) -> CosineAnnealingLR:
    """t_max: null makes the cosine last `steps` optimizer steps."""
    t_max = sched_cfg.get("t_max", 5000)
    if t_max is None:
        if steps is None:
            raise ValueError("lr_scheduler t_max: null needs the number of training steps")
        t_max = steps
    return CosineAnnealingLR(
        optimizer,
        t_max=t_max,
        eta_min=sched_cfg.get("eta_min", 0.0),
        warm=sched_cfg.get("warm", False),
    )


def create_lr_scheduler(cfg: DictConfig, optimizer, total_steps: int | None = None):
    """Create learning rate scheduler from config. total_steps is the number of optimizer steps."""
    if not cfg.get("lr_scheduler"):
        return None

    scheduler_type = cfg.lr_scheduler.type

    # Create base scheduler
    if scheduler_type == "NullLRScheduler":
        return None
    elif scheduler_type == "StepLRScheduler":
        base_scheduler = StepLRScheduler(
            optimizer,
            step_size=cfg.lr_scheduler.get("step_size", 1000),
            gamma=cfg.lr_scheduler.get("gamma", 0.1),
        )
    elif scheduler_type == "CosineAnnealingLR":
        base_scheduler = _cosine_scheduler(cfg.lr_scheduler, optimizer, total_steps)
    elif scheduler_type == "WarmupScheduler":
        # Create nested base scheduler
        base_cfg = cfg.lr_scheduler.base_scheduler
        warmup_steps = cfg.lr_scheduler.get("warmup_steps", 500)
        if base_cfg.type == "StepLRScheduler":
            nested_scheduler = StepLRScheduler(
                optimizer,
                step_size=base_cfg.get("step_size", 1000),
                gamma=base_cfg.get("gamma", 0.1),
            )
        elif base_cfg.type == "CosineAnnealingLR":
            steps_after_warmup = None if total_steps is None else total_steps - warmup_steps
            nested_scheduler = _cosine_scheduler(base_cfg, optimizer, steps_after_warmup)
        elif base_cfg.type == "NullLRScheduler":
            nested_scheduler = NullLRScheduler(optimizer)
        else:
            raise ValueError(f"Unknown base scheduler type: {base_cfg.type}")

        return WarmupScheduler(
            optimizer,
            base_scheduler=nested_scheduler,
            warmup_steps=warmup_steps,
            warmup_start_lr=cfg.lr_scheduler.get("warmup_start_lr", 0.0),
        )
    else:
        raise ValueError(f"Unknown LR scheduler type: {scheduler_type}")

    return base_scheduler


def create_solver(cfg: DictConfig, model):
    """Create ODE solver from config."""
    solver_type = cfg.solver.type
    if solver_type == "euler":
        return Euler(model, preprocess_hook=preprocess_time)
    if solver_type == "heun":
        return Heun(model, preprocess_hook=preprocess_time)
    if solver_type == "midpoint":
        return MidpointSolver(model, preprocess_hook=preprocess_time)
    if solver_type == "rk4":
        return RK4(model, preprocess_hook=preprocess_time)
    if solver_type == "ddim":
        eta = cfg.solver.get("eta", 0.0)
        return DDIM(model, preprocess_hook=preprocess_time, eta=eta)
    raise ValueError(f"Unknown solver type: {solver_type}")
