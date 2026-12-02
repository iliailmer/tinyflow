from tinygrad import nn
from tinygrad.tensor import Tensor


def num_groups_for(channels: int, max_groups: int = 32) -> int:
    """Largest GroupNorm group count <= max_groups that divides channels."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def zero_init_conv(conv: nn.Conv2d) -> nn.Conv2d:
    """Zero-initialize a Conv2d layer's weight and bias in place."""
    conv.weight = Tensor.zeros(*conv.weight.shape)
    if conv.bias is not None:
        conv.bias = Tensor.zeros(*conv.bias.shape)
    return conv


class ResBlock:
    """
    Pre-activation 2-conv residual block (ADM / DDPM style).

    GN -> Swish -> Conv1 -> GN (+ AdaGN scale/shift) -> Swish -> Dropout -> Conv2 + skip.
    Because AdaGN sits between conv1 and conv2, conv2 spatially integrates the conditioned
    features; zero-initializing conv2 keeps deep stacks at identity at step 0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int | None = None,
        dropout: float = 0.0,
        adaptive_norm: bool = True,
        zero_init: bool = True,
        max_groups: int = 32,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.adaptive_norm = adaptive_norm
        self.dropout = dropout

        self.norm1 = nn.GroupNorm(num_groups_for(in_channels, max_groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups_for(out_channels, max_groups), out_channels)
        proj_dim = 2 * out_channels if adaptive_norm else out_channels
        self.time_proj = nn.Linear(time_dim, proj_dim) if time_dim else None
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        if zero_init:
            zero_init_conv(self.conv2)
        self.skip_proj = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def __call__(self, x: Tensor, t_emb: Tensor | None = None) -> Tensor:
        h = self.conv1(self.norm1(x).swish())
        h = self.norm2(h)
        if self.time_proj is not None:
            assert t_emb is not None, "this block was built with time_dim and needs t_emb"
            emb = self.time_proj(t_emb.swish()).reshape(h.shape[0], -1, 1, 1)
            if self.adaptive_norm:
                scale, shift = emb.chunk(2, dim=1)
                h = h * (1 + scale) + shift
            else:
                h = h + emb
        h = self.conv2(h.swish().dropout(self.dropout))
        skip = self.skip_proj(x) if self.skip_proj is not None else x
        return h + skip


class Downsample:
    """Learnable 2x spatial downsampling via strided 3x3 convolution."""

    def __init__(self, channels: int):
        self.in_channels = channels
        self.out_channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample:
    """Nearest-neighbor spatial upsampling followed by a 3x3 convolution (no checkerboard artifacts)."""

    def __init__(self, channels: int):
        self.in_channels = channels
        self.out_channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def __call__(self, x: Tensor, size: tuple[int, int] | None = None) -> Tensor:
        B, C, H, W = x.shape
        target = (int(H) * 2, int(W) * 2) if size is None else size
        if target == (int(H) * 2, int(W) * 2):
            # contiguous_backward prevents conv2d backward from fusing with expand's 2x2 sum-reduce
            x = (
                x.reshape(B, C, H, 1, W, 1)
                .expand(B, C, H, 2, W, 2)
                .reshape(B, C, H * 2, W * 2)
                .contiguous()
                .contiguous_backward()
            )
        else:
            x = x.interpolate(target, mode="nearest").contiguous().contiguous_backward()
        return self.conv(x)
