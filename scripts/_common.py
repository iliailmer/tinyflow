"""Shared Hydra config helpers used by scripts/train.py and scripts/generate.py."""

import numpy as np
from omegaconf import DictConfig
from tinygrad.tensor import Tensor as T

from tinyflow.flow_map import FlowMapObjective, MeanFlowObjective, ShortcutObjective
from tinyflow.language import DERTimeSampler, TextDiT
from tinyflow.nn import DiT, NeuralNetwork, UNet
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
from tinyflow.sampler import Sampler
from tinyflow.solver import SOLVERS, ODESolver
from tinyflow.time_sampler import (
    BaseTimeSampler,
    CosSampler,
    LogitNormalSampler,
    ModeHeavyTailSampler,
    PowerLawTimeSampler,
    UniformTimeSampler,
)

IMAGE_SHAPES = {"mnist": (1, 28), "fashion_mnist": (1, 28), "cifar10": (3, 32)}


def create_model(cfg: DictConfig, *, vocab_size: int | None = None, seq_len: int | None = None):
    """Create model from config."""
    model_type = cfg.model.type
    if model_type == "neural_network":
        return NeuralNetwork(
            in_dim=cfg.model.input_dim,
            time_embed_dim=cfg.model.time_embed_dim,
            out_dim=cfg.model.output_dim,
            two_time=cfg.model.get("two_time", False),
        )
    if model_type == "text_dit":
        v_size = vocab_size or cfg.model.get("vocab_size")
        if not v_size:
            raise ValueError(
                "text_dit requires vocab_size (from TextLoader or cfg.model.vocab_size)"
            )
        s_len = seq_len or cfg.dataset.get("seq_len", 128)
        return TextDiT(
            vocab_size=int(v_size),
            seq_len=int(s_len),
            hidden_dim=cfg.model.hidden_dim,
            depth=cfg.model.depth,
            num_heads=cfg.model.num_heads,
            mlp_dim=cfg.model.get("mlp_dim", None),
            time_embed_dim=cfg.model.get("time_embed_dim", 256),
            dropout=cfg.model.get("dropout", 0.0),
            qk_norm=cfg.model.get("qk_norm", True),
            zero_init=cfg.model.get("zero_init", True),
            two_time=cfg.model.get("two_time", False),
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
    if model_type == "dit" and dataset_type in IMAGE_SHAPES:
        in_channels, image_size = IMAGE_SHAPES[dataset_type]
        return DiT(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=cfg.model.get("patch_size", 2),
            hidden_dim=cfg.model.hidden_dim,
            depth=cfg.model.depth,
            num_heads=cfg.model.num_heads,
            mlp_dim=cfg.model.get("mlp_dim", None),
            time_embed_dim=cfg.model.get("time_embed_dim", 256),
            dropout=cfg.model.get("dropout", 0.0),
            num_classes=cfg.model.get("num_classes", 0),
            long_skip=cfg.model.get("long_skip", True),
            qk_norm=cfg.model.get("qk_norm", True),
            zero_init=cfg.model.get("zero_init", True),
            two_time=cfg.model.get("two_time", False),
        )

    raise ValueError(f"Unknown model type: {model_type} with dataset type: {dataset_type}")


def create_time_sampler(cfg: DictConfig, *, vocab_size: int | None = None) -> BaseTimeSampler:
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
    if sampler_type == "power_law":
        return PowerLawTimeSampler(cfg.time_sampler.alpha)
    if sampler_type == "der":
        v_size = vocab_size or cfg.time_sampler.get("vocab_size")
        if not v_size:
            raise ValueError("DER time sampler requires vocab_size (from TextLoader or config)")
        return DERTimeSampler(int(v_size))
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


def get_solver_cls(cfg: DictConfig) -> type[ODESolver]:
    """Return the ODE solver class from config."""
    solver_type = cfg.solver.type
    if solver_type not in SOLVERS:
        raise ValueError(f"Unknown solver type: {solver_type}")
    return SOLVERS[solver_type]


def create_solver(cfg: DictConfig, model) -> ODESolver:
    """Create ODE solver from config."""
    return get_solver_cls(cfg)(model)


def create_sampler(cfg: DictConfig, model, *, guidance_scale: float = 1.0) -> Sampler:
    """Create high-level Sampler from config."""
    return Sampler(model, get_solver_cls(cfg), guidance_scale=guidance_scale)


def create_flow_map_objective(cfg: DictConfig) -> FlowMapObjective | None:
    """Create Shortcut or MeanFlow objective when training.flow_map is set."""
    kind = cfg.training.get("flow_map")
    if not kind:
        return None
    bootstrap = float(cfg.training.get("flow_map_bootstrap", 0.25))
    cfg_scale = float(cfg.training.get("flow_map_cfg_scale", 1.0))
    if kind == "shortcut":
        return ShortcutObjective(
            max_steps=int(cfg.training.get("flow_map_max_steps", 128)),
            bootstrap_fraction=bootstrap,
            cfg_scale=cfg_scale,
        )
    if kind == "meanflow":
        return MeanFlowObjective(
            bootstrap_fraction=bootstrap,
            jvp_eps=float(cfg.training.get("flow_map_jvp_eps", 1e-3)),
            adaptive_p=float(cfg.training.get("flow_map_adaptive_p", 1.0)),
            cfg_scale=cfg_scale,
        )
    raise ValueError(f"Unknown flow_map objective: {kind!r} (expected 'shortcut' or 'meanflow')")
