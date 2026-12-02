from collections.abc import Sequence

from loguru import logger
from tinygrad import nn
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save
from tinygrad.tensor import Tensor

from tinyflow.nn_utils.attention import SelfAttention
from tinyflow.nn_utils.conv import (
    Downsample,
    ResBlock,
    Upsample,
    num_groups_for,
    zero_init_conv,
)
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding, TimeEmbedding


class BaseNeuralNetwork:
    def __call__(self, x: Tensor, t: Tensor) -> Tensor:  # pyright: ignore
        raise NotImplementedError("Subclasses must implement __call__")

    def save_weights(self, path: str) -> None:
        """Save model parameters to a safetensors file."""
        safe_save(get_state_dict(self), path)
        logger.info(f"Model weights saved to: {path}")

    def load_weights(self, path: str, strict: bool = True):
        """Load model parameters from a safetensors file."""
        return load_state_dict(self, safe_load(path), strict=strict)


class MLPNetwork(BaseNeuralNetwork):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        time_embed_dim: int,
        hidden_dims: list[int] | None = None,
        activation: str = "elu",
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128, 64]

        self.activation = activation
        self.time_embed = TimeEmbedding(time_embed_dim)
        prev_dim = in_dim + time_embed_dim
        for i, hidden_dim in enumerate(hidden_dims):
            setattr(self, f"layer{i}", nn.Linear(prev_dim, hidden_dim))
            prev_dim = hidden_dim

        setattr(self, f"layer{len(hidden_dims)}", nn.Linear(prev_dim, out_dim))

        self.num_layers = len(hidden_dims) + 1

    def _apply_activation(self, x: Tensor) -> Tensor:
        """Apply the configured activation function."""
        if self.activation == "elu":
            return x.elu()
        if self.activation == "swish":
            return x.swish()
        if self.activation == "relu":
            return x.relu()
        logger.warning("Unknown activation function, defaulting to Swish")
        return x.swish()

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input state tensor, shape (batch_size, in_dim)
            t: Time tensor, shape (batch_size, 1)

        Returns:
            Predicted velocity, shape (batch_size, out_dim)
        """
        # Concatenate time with input
        t = self.time_embed(t)
        x = x.cat(t, dim=-1)

        # Forward through hidden layers with activation
        for i in range(self.num_layers - 1):
            layer = getattr(self, f"layer{i}")
            x = self._apply_activation(layer(x))

        # Final layer without activation
        final_layer = getattr(self, f"layer{self.num_layers - 1}")
        return final_layer(x)


class UNet(BaseNeuralNetwork):
    """
    ADM / DDPM-style U-Net velocity model for square images.

    Uses pre-activation 2-conv ResBlocks with AdaGN between conv1 and conv2, zero-initialized
    residual outputs and output head, strided-conv downsampling, nearest-upsample + 3x3 conv
    upsampling, per-block skip connections, and self-attention in encoder, bottleneck, and decoder.

    Args:
        in_channels: Number of image channels
        out_channels: Number of output channels, in_channels if None
        image_size: Height and width of the input images
        channels: Channel widths at each resolution level (halved between consecutive levels)
        blocks_per_level: ResBlocks per encoder level (decoder uses blocks_per_level + 1)
        attention_resolutions: Spatial sizes that get self-attention in encoder and decoder
            (the bottleneck always includes self-attention)
        num_heads: Attention heads
        time_embed_dim: Dimension of the sinusoidal time embedding (MLP maps it to 4x)
        dropout: Dropout probability in every ResBlock, in training only
        num_classes: With num_classes > 0 the model also takes a class label y. Label
            num_classes means "no class" and gives the unconditional velocity.
        adaptive_norm: Condition ResBlocks via scale and shift after norm2 (AdaGN) instead of shift
        zero_init: Zero-initialize residual conv2, attention output proj, and final output conv
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int | None = None,
        image_size: int = 28,
        channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_level: int = 1,
        attention_resolutions: Sequence[int] = (),
        num_heads: int = 4,
        time_embed_dim: int = 64,
        dropout: float = 0.0,
        num_classes: int = 0,
        adaptive_norm: bool = True,
        zero_init: bool = True,
    ):
        super().__init__()
        time_dim = 4 * time_embed_dim
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = [nn.Linear(time_embed_dim, time_dim), nn.Linear(time_dim, time_dim)]
        self.num_classes = num_classes
        if num_classes:
            self.class_embed = nn.Embedding(num_classes + 1, time_dim)

        block_args = {
            "time_dim": time_dim,
            "dropout": dropout,
            "adaptive_norm": adaptive_norm,
            "zero_init": zero_init,
        }

        def maybe_attn(c: int, size: int) -> list:
            if size not in attention_resolutions:
                return []
            return [
                SelfAttention(
                    c, num_heads=num_heads, num_groups=num_groups_for(c), zero_init=zero_init
                )
            ]

        self.in_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)
        c_prev = channels[0]
        skip_channels = [c_prev]

        self.encoder: list[list[list]] = []
        self.downsamples: list[Downsample] = []
        level_sizes: list[int] = []
        size = image_size
        for level, c in enumerate(channels):
            level_sizes.append(size)
            stages = []
            for _ in range(blocks_per_level):
                stages.append([ResBlock(c_prev, c, **block_args), *maybe_attn(c, size)])
                c_prev = c
                skip_channels.append(c_prev)
            self.encoder.append(stages)
            if level < len(channels) - 1:
                self.downsamples.append(Downsample(c_prev))
                skip_channels.append(c_prev)
                size //= 2

        self.bottleneck = [
            ResBlock(c_prev, c_prev, **block_args),
            SelfAttention(
                c_prev, num_heads=num_heads, num_groups=num_groups_for(c_prev), zero_init=zero_init
            ),
            ResBlock(c_prev, c_prev, **block_args),
        ]

        self.decoder: list[list[list]] = []
        self.upsamples: list[Upsample] = []
        for level, (c, dec_size) in enumerate(
            zip(reversed(channels), reversed(level_sizes), strict=True)
        ):
            stages = []
            for _ in range(blocks_per_level + 1):
                skip_c = skip_channels.pop()
                stages.append(
                    [ResBlock(c_prev + skip_c, c, **block_args), *maybe_attn(c, dec_size)]
                )
                c_prev = c
            self.decoder.append(stages)
            if level < len(channels) - 1:
                self.upsamples.append(Upsample(c_prev))

        assert not skip_channels
        self.out_norm = nn.GroupNorm(num_groups_for(c_prev), c_prev)
        self.out_conv = nn.Conv2d(c_prev, out_channels or in_channels, kernel_size=3, padding=1)
        if zero_init:
            zero_init_conv(self.out_conv)

    def __call__(self, x: Tensor, t: Tensor, y: Tensor | None = None) -> Tensor:
        """
        Args:
            x: Images, shape (batch_size, in_channels, image_size, image_size)
            t: Time, shape (batch_size, 1)
            y: Class labels, shape (batch_size,); None means "no class"

        Returns:
            Predicted velocity, same shape as x with out_channels channels
        """
        t_emb = self.time_mlp[1](self.time_mlp[0](self.time_embed(t)).swish())
        if self.num_classes:
            if y is None:
                y = Tensor.full((x.shape[0],), self.num_classes, dtype="int32")
            t_emb = t_emb + self.class_embed(y)

        h = self.in_conv(x)
        skips: list[Tensor] = [h]

        for level, stages in enumerate(self.encoder):
            for stage in stages:
                for block in stage:
                    h = block(h) if isinstance(block, SelfAttention) else block(h, t_emb)
                skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
                skips.append(h)

        for block in self.bottleneck:
            h = block(h) if isinstance(block, SelfAttention) else block(h, t_emb)

        for level, stages in enumerate(self.decoder):
            for stage in stages:
                h = h.cat(skips.pop(), dim=1)
                for block in stage:
                    h = block(h) if isinstance(block, SelfAttention) else block(h, t_emb)
            if level < len(self.upsamples):
                target_size = (int(skips[-1].shape[2]), int(skips[-1].shape[3]))
                h = self.upsamples[level](h, target_size)

        return self.out_conv(self.out_norm(h).swish())


class GuidedVelocity(BaseNeuralNetwork):
    """
    Classifier-free guidance for a class-conditional UNet, as an ODE right-hand side.

    v = v_none + scale * (v_y - v_none). scale = 1 is the plain conditional model, and
    scale = 0 the unconditional one (both run a single forward pass). For other scales,
    both velocities come from one model call on a batch of twice the size.
    """

    def __init__(self, model: UNet, y: Tensor, scale: float):
        if not model.num_classes:
            raise ValueError("guidance needs a model with num_classes > 0")
        self.model = model
        self.scale = scale
        self.y_cond = y.cast("int32").clone().realize()
        self.y = self._pair_labels(self.y_cond).clone().realize()

    def _pair_labels(self, y_cond: Tensor) -> Tensor:
        return y_cond.cat(Tensor.full(y_cond.shape, self.model.num_classes, dtype="int32"))

    def set_labels(self, y: Tensor) -> None:
        """Update class labels, mutating buffers in place when the batch shape matches."""
        y_cond = y.cast("int32")
        if y_cond.shape == self.y_cond.shape:
            self.y_cond.assign(y_cond).realize()
            self.y.assign(self._pair_labels(self.y_cond)).realize()
        else:
            self.y_cond = y_cond.clone().realize()
            self.y = self._pair_labels(self.y_cond).clone().realize()

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        if self.scale == 1.0:
            return self.model(x, t, self.y_cond)
        if self.scale == 0.0:
            return self.model(x, t)
        v_y, v_none = self.model(x.cat(x), t.cat(t), self.y).chunk(2)
        return v_none + self.scale * (v_y - v_none)


MLP = MLPNetwork
NeuralNetwork = MLPNetwork


def create_mlp_simple(in_dim: int, out_dim: int, time_embed_dim: int) -> MLPNetwork:
    """
    Create simple 3-layer MLP (matches old MLP class).

    Args:
        in_dim: Input dimension
        out_dim: Output dimension
        time_embed_dim: Time embedding dimension

    Returns:
        MLPNetwork with [64, 64, 64] hidden layers
    """
    return MLPNetwork(in_dim, out_dim, time_embed_dim, hidden_dims=[64, 64, 64], activation="elu")


def create_mlp_deep(in_dim: int, out_dim: int, time_embed_dim) -> MLPNetwork:
    """
    Create deeper MLP with bottleneck (matches old NeuralNetwork class).

    Args:
        in_dim: Input dimension
        out_dim: Output dimension
        time_embed_dim: Time embedding dimension

    Returns:
        MLPNetwork with [64, 128, 64] hidden layers
    """
    return MLPNetwork(in_dim, out_dim, time_embed_dim, hidden_dims=[64, 128, 64], activation="elu")
