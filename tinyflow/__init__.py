"""tinyflow: modular flow matching in tinygrad."""

from importlib.metadata import PackageNotFoundError, version

from tinyflow.cnf import bits_per_dim, cnf_log_prob
from tinyflow.dataloader import ArrayLoader, BaseDataloader
from tinyflow.engine import FlowTextEngine, GenerationResult
from tinyflow.flow_map import FlowMapObjective, MeanFlowObjective, ShortcutObjective
from tinyflow.fmpe import ConditionalVelocity, ConditionalVelocityMLP
from tinyflow.language import (
    BPETokenizer,
    CharTokenizer,
    ChatInstructLoader,
    DERTimeSampler,
    SimplexFlowMapObjective,
    SimplexFlowObjective,
    SimplexVelocity,
    TextDiT,
    TextLoader,
    der_time_grid,
    load_tokenizer,
)
from tinyflow.losses import mse
from tinyflow.nn import BaseNeuralNetwork, DiT, MLPNetwork, UNet
from tinyflow.path import (
    AffinePath,
    BaseScheduler,
    CosineScheduler,
    LinearScheduler,
    LinearVarPresScheduler,
    OptimalTransportPath,
    Path,
    PolynomialScheduler,
    Sample,
)
from tinyflow.sampler import GuidedVelocity, Sampler
from tinyflow.solver import (
    RK4,
    Euler,
    FlowMapSolver,
    Heun,
    MidpointSolver,
    ODESolver,
    power_time_grid,
    uniform_time_grid,
)
from tinyflow.time_sampler import (
    BaseTimeSampler,
    CosSampler,
    LogitNormalSampler,
    ModeHeavyTailSampler,
    PowerLawTimeSampler,
    UniformTimeSampler,
)
from tinyflow.trainer import Trainer

try:
    __version__ = version("tinyflow")
except PackageNotFoundError:
    __version__ = "0.3.0"

__all__ = [
    "__version__",
    # Paths & schedulers
    "Sample",
    "Path",
    "OptimalTransportPath",
    "AffinePath",
    "BaseScheduler",
    "LinearScheduler",
    "CosineScheduler",
    "PolynomialScheduler",
    "LinearVarPresScheduler",
    # Time samplers
    "BaseTimeSampler",
    "UniformTimeSampler",
    "LogitNormalSampler",
    "ModeHeavyTailSampler",
    "CosSampler",
    "PowerLawTimeSampler",
    "DERTimeSampler",
    # Models
    "BaseNeuralNetwork",
    "MLPNetwork",
    "UNet",
    "DiT",
    "TextDiT",
    "ConditionalVelocityMLP",
    # Objectives & losses
    "mse",
    "FlowMapObjective",
    "ShortcutObjective",
    "MeanFlowObjective",
    "SimplexFlowObjective",
    "SimplexFlowMapObjective",
    # Training & data
    "Trainer",
    "ArrayLoader",
    "BaseDataloader",
    "TextLoader",
    "ChatInstructLoader",
    "CharTokenizer",
    "BPETokenizer",
    "load_tokenizer",
    # Solvers, sampling, likelihood & inference
    "ODESolver",
    "Euler",
    "MidpointSolver",
    "Heun",
    "RK4",
    "FlowMapSolver",
    "uniform_time_grid",
    "power_time_grid",
    "der_time_grid",
    "GuidedVelocity",
    "SimplexVelocity",
    "ConditionalVelocity",
    "Sampler",
    "FlowTextEngine",
    "GenerationResult",
    "cnf_log_prob",
    "bits_per_dim",
]
