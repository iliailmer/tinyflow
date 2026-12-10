"""Continuous flow matching for language over one-hot simplex representations (FLM, Lee et al. 2026)."""

import json
import math
import os
from collections.abc import Callable, Iterator
from functools import lru_cache

import numpy as np
from tinygrad import nn
from tinygrad.tensor import Tensor as T

from tinyflow.flow_map import FlowMapObjective
from tinyflow.nn import BaseNeuralNetwork
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding
from tinyflow.nn_utils.transformer import (
    AdaLNFinalLayer,
    DiTBlock,
    _fence,
    _linear_2d,
    rope_freqs_1d,
    zero_init_linear,
)
from tinyflow.path import Path
from tinyflow.sampler import Sampler
from tinyflow.solver import Euler, ODESolver, uniform_time_grid
from tinyflow.time_sampler import BaseTimeSampler

_ERF_VEC = np.vectorize(math.erf)


@lru_cache(maxsize=32)
def _der_lookup_table(vocab_size: int, num_grid: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute the Decoding Error Rate (DER) reparameterization curve tau(t) for a vocabulary size V
    (FLM, Lee et al. 2026, arXiv:2602.16813):
        P_e(t) = P(argmax((1 - t) x_0 + t e_y) != y)
        tau(t) = (P_e(0) - P_e(t)) / P_e(0)

    Evaluates 1 - P_e(t) = E_{Z~N(0,1)}[Phi(Z + t / (1 - t))^{V - 1}] via 64-node Gauss-Hermite
    quadrature in log-space for numerical stability at arbitrary vocab sizes.
    """
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2 for DER schedule, got {vocab_size}")
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    z = math.sqrt(2.0) * nodes
    w = weights / math.sqrt(math.pi)

    t_grid = np.linspace(0.0, 1.0, num_grid, dtype=np.float64)
    p_correct = np.empty_like(t_grid)
    p_correct[0] = 1.0 / vocab_size
    p_correct[-1] = 1.0

    s = t_grid[1:-1] / (1.0 - t_grid[1:-1])
    phi = 0.5 * (1.0 + _ERF_VEC((z[None, :] + s[:, None]) / math.sqrt(2.0)))
    p_correct[1:-1] = np.exp((vocab_size - 1) * np.log(np.clip(phi, 1e-300, 1.0))) @ w

    pe0 = 1.0 - 1.0 / vocab_size
    tau = np.clip((pe0 - (1.0 - p_correct)) / pe0, 0.0, 1.0)
    tau[0], tau[-1] = 0.0, 1.0
    return tau, t_grid


def der_tau_to_t(tau: np.ndarray, vocab_size: int) -> np.ndarray:
    """Invert FLM's Decoding Error Rate schedule: map uniform tau in [0, 1] -> t in [0, 1]."""
    tau_table, t_table = _der_lookup_table(vocab_size)
    return np.interp(np.asarray(tau, dtype=np.float64), tau_table, t_table).astype(np.float32)


def der_time_grid(num_steps: int, vocab_size: int) -> list[float]:
    """ODE time grid with uniform spacing in Decoding Error Rate tau in [0, 1]."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    taus = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float64)
    ts = der_tau_to_t(taus, vocab_size)
    ts[0], ts[-1] = 0.0, 1.0
    return [float(v) for v in ts]


class DERTimeSampler(BaseTimeSampler):
    """Samples t in [0, 1] uniformly in Decoding Error Rate tau ~ U(0, 1) (Lee et al. 2026)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        _der_lookup_table(vocab_size)  # validate & warm cache eagerly

    def sample(self, *shape) -> T:
        tau = np.random.uniform(0.0, 1.0, size=shape)
        return T(der_tau_to_t(tau, self.vocab_size))


class CharTokenizer:
    """Deterministic character-level tokenizer with JSON serialization."""

    def __init__(self, chars: list[str]):
        if not chars:
            raise ValueError("Vocabulary must be non-empty")
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[ch] for ch in text], dtype=np.int32)

    def decode(self, ids: np.ndarray | list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["chars"])


class TextLoader:
    """
    Sequence dataloader yielding (tokens, None) batches of shape (batch_size, seq_len).

    Uses a random epoch offset in [0, seq_len) when shuffle=True so chunk boundaries vary
    across epochs without duplicating corpus storage.
    """

    def __init__(
        self,
        path: str = "dataset/tiny_shakespeare/input.txt",
        seq_len: int = 128,
        batch_size: int = 64,
        shuffle: bool = True,
        train: bool = True,
        val_split: float = 0.1,
        tokenizer: CharTokenizer | None = None,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        with open(path, encoding="utf-8") as f:
            text = f.read()

        self.tokenizer = tokenizer or CharTokenizer.from_text(text)
        all_ids = self.tokenizer.encode(text)
        split = int(len(all_ids) * (1.0 - val_split))
        self.tokens = all_ids[:split] if train else all_ids[split:]
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.num_seqs = (
            (len(self.tokens) - seq_len) // seq_len if shuffle else len(self.tokens) // seq_len
        )
        if self.num_seqs < batch_size:
            raise ValueError(
                f"Not enough tokens ({len(self.tokens)}) for batch_size={batch_size} x seq_len={seq_len}"
            )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def __len__(self) -> int:
        return self.num_seqs // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, None]]:
        offset = int(np.random.randint(0, self.seq_len)) if self.shuffle else 0
        usable = self.num_seqs * self.seq_len
        seqs = self.tokens[offset : offset + usable].reshape(self.num_seqs, self.seq_len)
        indices = np.random.permutation(self.num_seqs) if self.shuffle else np.arange(self.num_seqs)
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield seqs[batch_idx], None


class TextDiT(BaseNeuralNetwork):
    """
    Bidirectional Diffusion / Flow Transformer for continuous one-hot language modeling.

    Reuses DiTBlock (AdaLN-Zero, QK-Norm, SwiGLU) and 1D RoPE from tinyflow.nn_utils.transformer.
    Takes continuous simplex states x_t of shape (B, L, V) and predicts clean token logits (B, L, V).
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int = 128,
        hidden_dim: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        mlp_dim: int | None = None,
        time_embed_dim: int = 256,
        dropout: float = 0.0,
        qk_norm: bool = True,
        zero_init: bool = True,
        two_time: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        head_dim = hidden_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"1D RoPE requires even head_dim, got {head_dim}")

        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.two_time = two_time

        self.in_proj = nn.Linear(vocab_size, hidden_dim)
        self.pos_embed = T.randn(1, seq_len, hidden_dim) * 0.02
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = [
            nn.Linear(time_embed_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        ]
        if two_time:
            self.step_embed = SinusoidalTimeEmbedding(time_embed_dim)
            self.step_mlp = [
                nn.Linear(time_embed_dim, hidden_dim),
                zero_init_linear(nn.Linear(hidden_dim, hidden_dim)),
            ]

        self.blocks = [
            DiTBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                qk_norm=qk_norm,
                zero_init=zero_init,
            )
            for _ in range(depth)
        ]
        self.final_layer = AdaLNFinalLayer(hidden_dim, vocab_size, zero_init=zero_init)

    def __call__(self, x: T, t: T, d: T | None = None) -> T:
        """
        Args:
            x: Continuous simplex states, shape (B, L, vocab_size)
            t: Time, shape (B, 1)
            d: Optional step/interval size (t_end - t_start), shape (B, 1)

        Returns:
            Clean token logits, shape (B, L, vocab_size)
        """
        c = self.time_mlp[1](self.time_mlp[0](self.time_embed(t)).swish())
        if self.two_time:
            d_in = T.zeros_like(t) if d is None else d
            c = c + self.step_mlp[1](self.step_mlp[0](self.step_embed(d_in)).swish())

        seq_len = int(x.shape[1])
        if seq_len > self.seq_len:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds TextDiT max seq_len ({self.seq_len})"
            )
        h = _fence(_linear_2d(self.in_proj, x) + self.pos_embed[:, :seq_len, :])
        rope = rope_freqs_1d(seq_len, self.head_dim)
        for block in self.blocks:
            h = block(h, c, rope)
        return self.final_layer(h, c)


class SimplexFlowObjective(FlowMapObjective):
    """
    Continuous Euclidean flow matching over one-hot token vectors with cross-entropy loss (FLM).

    Trainer passes integer token IDs x of shape (B, L) and Gaussian prior x_0 of shape (B, L, V).
    Interpolates x_t = (1 - t) * x_0 + t * one_hot(x) and minimizes token cross-entropy.
    """

    def __init__(self, vocab_size: int):
        super().__init__(bootstrap_fraction=1.0, cfg_scale=1.0)
        self.vocab_size = vocab_size

    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        t = time_sampler.sample(batch_size, 1).realize()
        d = T.zeros(batch_size, 1).contiguous().realize()
        return t, d

    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        x_1 = x.one_hot(self.vocab_size).cast("float32")
        x_t, _ = path.sample(x_1=x_1, t=t, x_0=x_0)
        logits = model(x_t, t, d=d) if getattr(model, "two_time", False) else model(x_t, t)  # pyright: ignore
        return logits.reshape(-1, self.vocab_size).sparse_categorical_crossentropy(x.reshape(-1))


class SimplexVelocity(BaseNeuralNetwork):
    """
    Converts a logit-predicting TextDiT denoiser into an ODE velocity field on R^{L x V}:
        v(x_t, t) = (softmax(logits / temperature) - x_t) / max(1 - t, eps)

    Optional prompt_tokens + prompt_mask clamp fixed token positions along their exact linear
    path e_prompt - x_0 for prefix completion or arbitrary bidirectional infilling.
    """

    def __init__(
        self,
        model: TextDiT,
        *,
        temperature: float = 1.0,
        eps: float = 1e-4,
        prompt_tokens: T | None = None,
        prompt_mask: T | None = None,
        x_0: T | None = None,
    ):
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.model = model
        self.temperature = temperature
        self.eps = eps
        self.prompt_mask = (
            prompt_mask.cast("bool").reshape(*prompt_mask.shape, 1).clone().realize()
            if prompt_mask is not None
            else None
        )
        if prompt_tokens is not None and prompt_mask is not None:
            if x_0 is None:
                raise ValueError("x_0 is required when prompt_tokens/prompt_mask are provided")
            e_prompt = prompt_tokens.one_hot(model.vocab_size).cast("float32")
            self.prompt_vel: T | None = (e_prompt - x_0).contiguous().realize()
        else:
            self.prompt_vel = None

    def __call__(self, x: T, t: T) -> T:
        logits = self.model(x, t)
        probs = (logits / self.temperature).softmax(axis=-1)
        denom = (1.0 - t.reshape(-1, 1, 1)).maximum(self.eps)
        vel = (probs - x) / denom
        if self.prompt_mask is not None and self.prompt_vel is not None:
            return self.prompt_mask.where(self.prompt_vel, vel)
        return vel


def sample_text(
    model: TextDiT,
    tokenizer: CharTokenizer,
    num_samples: int = 4,
    *,
    seq_len: int | None = None,
    num_steps: int = 50,
    solver_cls: type[ODESolver] = Euler,
    temperature: float = 0.85,
    time_schedule: str = "der",
    prompt_ids: np.ndarray | None = None,
    prompt_mask: np.ndarray | None = None,
    jit: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Generate text sequences from Gaussian noise via continuous simplex flow ODE integration."""
    length = seq_len or model.seq_len
    x_0 = T.randn(num_samples, length, model.vocab_size).realize()

    p_tok = T(np.asarray(prompt_ids, dtype=np.int32)).realize() if prompt_ids is not None else None
    p_mask = T(np.asarray(prompt_mask, dtype=bool)).realize() if prompt_mask is not None else None

    vel = SimplexVelocity(
        model,
        temperature=temperature,
        prompt_tokens=p_tok,
        prompt_mask=p_mask,
        x_0=x_0,
    )
    if time_schedule == "der":
        t_grid = der_time_grid(num_steps, model.vocab_size)
    elif time_schedule == "uniform":
        t_grid = uniform_time_grid(num_steps)
    else:
        raise ValueError(f"Unknown time_schedule {time_schedule!r} (expected 'der' or 'uniform')")
    x_1 = Sampler(vel, solver_cls).sample(x_0, t_grid, jit=jit)
    token_ids = x_1.argmax(axis=-1).numpy().astype(np.int32)
    texts = [tokenizer.decode(row) for row in token_ids]
    return texts, token_ids


def token_entropy(token_ids: np.ndarray) -> float:
    """Empirical unigram Shannon entropy in bits/token across generated sequences."""
    flat = token_ids.reshape(-1)
    _, counts = np.unique(flat, return_counts=True)
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs + 1e-12)).sum())
