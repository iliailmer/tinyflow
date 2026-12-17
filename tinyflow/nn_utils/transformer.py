"""Reusable Transformer building blocks (RoPE, QK-Norm, SwiGLU, AdaLN-Zero) for DiT and language."""

import math

import numpy as np
from tinygrad import nn
from tinygrad.device import Device
from tinygrad.tensor import Tensor

_ROPE_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def zero_init_linear(linear: nn.Linear) -> nn.Linear:
    """Zero-initialize a Linear layer's weight and bias in place."""
    linear.weight = Tensor.zeros(*linear.weight.shape).contiguous()
    if linear.bias is not None:
        linear.bias = Tensor.zeros(*linear.bias.shape).contiguous()
    return linear


def _linear_2d(layer: nn.Linear, x: Tensor) -> Tensor:
    """Apply nn.Linear on flattened 2D (B*N, D) layout for faster Metal GEMM tiling."""
    orig = x.shape[:-1]
    return layer(x.reshape(-1, int(x.shape[-1]))).reshape(*orig, -1)


def _fence(x: Tensor) -> Tensor:
    """Break forward/backward fusion across matmul boundaries to prevent tinygrad over-fusion."""
    return x.contiguous().contiguous_backward()


def _freqs_1d_np(length: int, dim: int, base: float) -> np.ndarray:
    """Return angles of shape (length, dim // 2) in float32."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}")
    half = dim // 2
    inv_freq = np.exp(-math.log(base) * np.arange(half, dtype=np.float32) / half)
    pos = np.arange(length, dtype=np.float32)
    return np.outer(pos, inv_freq)


def rope_freqs_1d(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Cached realized 1D RoPE (cos, sin) tables of shape (1, 1, seq_len, head_dim // 2)."""
    key = ("1d", Device.DEFAULT, seq_len, head_dim, base)
    if key not in _ROPE_CACHE:
        angles = _freqs_1d_np(seq_len, head_dim, base)[None, None, :, :]
        cos = Tensor(np.cos(angles).astype(np.float32)).realize()
        sin = Tensor(np.sin(angles).astype(np.float32)).realize()
        _ROPE_CACHE[key] = (cos, sin)
    return _ROPE_CACHE[key]


def rope_freqs_2d(
    grid_h: int, grid_w: int, head_dim: int, base: float = 10000.0
) -> tuple[Tensor, Tensor]:
    """
    Cached realized 2D RoPE (cos, sin) tables of shape (1, 1, grid_h * grid_w, head_dim // 2).

    First half of head_dim encodes row position (y); second half encodes column position (x).
    """
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    key = ("2d", Device.DEFAULT, grid_h, grid_w, head_dim, base)
    if key not in _ROPE_CACHE:
        half_dim = head_dim // 2
        angles_y = _freqs_1d_np(grid_h, half_dim, base)  # (gh, head_dim // 4)
        angles_x = _freqs_1d_np(grid_w, half_dim, base)  # (gw, head_dim // 4)
        gy = np.repeat(angles_y[:, None, :], grid_w, axis=1)  # (gh, gw, head_dim // 4)
        gx = np.repeat(angles_x[None, :, :], grid_h, axis=0)  # (gh, gw, head_dim // 4)
        angles = np.concatenate([gy, gx], axis=-1).reshape(1, 1, grid_h * grid_w, half_dim)
        cos = Tensor(np.cos(angles).astype(np.float32)).realize()
        sin = Tensor(np.sin(angles).astype(np.float32)).realize()
        _ROPE_CACHE[key] = (cos, sin)
    return _ROPE_CACHE[key]


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings to x of shape (B, H, N, D)."""
    x_pair = x.reshape(*x.shape[:-1], -1, 2)
    x0, x1 = x_pair[..., 0], x_pair[..., 1]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return Tensor.stack(out0, out1, dim=-1).reshape(*x.shape)


def default_swiglu_dim(dim: int) -> int:
    """Standard 8/3 * dim rounded up to a multiple of 64 (matches 4x GELU MLP param count)."""
    raw = int(dim * 8 / 3)
    return ((raw + 63) // 64) * 64


class SwiGLU:
    """Gated feed-forward block: w3(dropout(silu(w1(x)) * w2(x)))."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0):
        self.dim = dim
        self.hidden_dim = hidden_dim or default_swiglu_dim(dim)
        self.dropout = dropout
        self.w1 = nn.Linear(dim, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, self.hidden_dim, bias=False)
        self.w3 = nn.Linear(self.hidden_dim, dim, bias=False)

    def __call__(self, x: Tensor) -> Tensor:
        gate = _fence(_linear_2d(self.w1, x))
        up = _fence(_linear_2d(self.w2, x))
        act = _fence((gate.swish() * up).dropout(self.dropout))
        return _linear_2d(self.w3, act)


class DiTBlock:
    """
    Transformer block conditioned via AdaLN-Zero (Peebles & Xie, 2023) with QK-Norm, RoPE, SwiGLU.

    Args:
        dim: Token embedding dimension
        num_heads: Attention head count
        mlp_dim: Hidden dimension of the SwiGLU MLP (defaults to ~8/3 * dim rounded to 64)
        dropout: Dropout probability on attention weights, attention output, and MLP
        qk_norm: Apply RMSNorm to Q and K heads before RoPE (SD3 / Flux stability)
        zero_init: Zero-initialize the AdaLN modulation so the block starts as identity
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        qk_norm: bool = True,
        zero_init: bool = True,
    ):
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.mlp = SwiGLU(dim, hidden_dim=mlp_dim, dropout=dropout)

        self.adaLN_modulation = nn.Linear(dim, 6 * dim)
        if zero_init:
            zero_init_linear(self.adaLN_modulation)

    def _attention(self, x: Tensor, rope: tuple[Tensor, Tensor] | None) -> Tensor:
        B, N, D = x.shape
        q = (
            _fence(_linear_2d(self.wq, x))
            .reshape(B, N, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            _fence(_linear_2d(self.wk, x))
            .reshape(B, N, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            _fence(_linear_2d(self.wv, x))
            .reshape(B, N, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q = _fence(apply_rope(q, cos, sin))
            k = _fence(apply_rope(k, cos, sin))
        out = q.scaled_dot_product_attention(k, v, dropout_p=self.dropout)
        out = _fence(out.transpose(1, 2).reshape(B, N, D))
        return _linear_2d(self.proj, out).dropout(self.dropout)

    def __call__(self, x: Tensor, c: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c.swish()).contiguous().unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = _fence(self.norm1(x) * (1 + scale_msa) + shift_msa)
        x = x + gate_msa * self._attention(h1, rope)
        h2 = _fence(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
        x = x + gate_mlp * self.mlp(h2).dropout(self.dropout)
        return x


class AdaLNFinalLayer:
    """Final AdaLN-Zero normalization and linear projection head for DiT / language flow models."""

    def __init__(self, dim: int, out_dim: int, zero_init: bool = True):
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.adaLN_modulation = nn.Linear(dim, 2 * dim)
        self.linear = nn.Linear(dim, out_dim)
        if zero_init:
            zero_init_linear(self.adaLN_modulation)
            zero_init_linear(self.linear)

    def __call__(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c.swish()).unsqueeze(1).chunk(2, dim=-1)
        return _linear_2d(self.linear, _fence(self.norm(x) * (1 + scale) + shift))
