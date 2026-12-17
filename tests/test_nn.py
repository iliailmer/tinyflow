import numpy as np
import pytest
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.nn import DiT, UNet
from tinyflow.nn_utils.conv import ResBlock
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding
from tinyflow.nn_utils.transformer import DiTBlock, apply_rope, rope_freqs_1d, rope_freqs_2d


@pytest.mark.parametrize(
    ("in_channels", "image_size", "kwargs"),
    [
        (3, 32, {"channels": (8, 16), "blocks_per_level": 2, "attention_resolutions": (16,)}),
        (1, 28, {"channels": (8, 16, 16), "blocks_per_level": 1, "adaptive_norm": False}),
    ],
)
def test_unet_shapes_even_and_odd_resolutions(in_channels, image_size, kwargs):
    model = UNet(in_channels=in_channels, image_size=image_size, time_embed_dim=16, **kwargs)
    x = T.randn(2, in_channels, image_size, image_size)
    assert model(x, T.rand(2, 1)).shape == x.shape


def test_zero_init_starts_at_identity_and_zero_velocity():
    block = ResBlock(8, 8, time_dim=16, adaptive_norm=True)
    x = T.randn(2, 8, 4, 4).realize()
    assert float((block(x, T.randn(2, 16).realize()) - x).abs().max().item()) == 0.0

    model = UNet(
        in_channels=3,
        image_size=8,
        channels=(8, 16),
        blocks_per_level=1,
        attention_resolutions=(8,),
        time_embed_dim=16,
        num_classes=3,
    )
    out = model(T.randn(2, 3, 8, 8), T.rand(2, 1), T([0, 2]))
    assert float(out.abs().max().item()) == 0.0


def test_unet_trains_with_adagn_and_class_conditioning():
    T.manual_seed(0)
    model = UNet(
        in_channels=1,
        image_size=8,
        channels=(8, 16),
        blocks_per_level=1,
        attention_resolutions=(8,),
        time_embed_dim=16,
        num_classes=3,
        adaptive_norm=True,
    )
    optim = Adam(get_parameters(model), lr=1e-2)
    x = T.randn(2, 1, 8, 8).realize()
    t = T([[0.3], [0.7]]).realize()
    y = T([0, 2]).realize()
    target = T.randn(2, 1, 8, 8).realize()

    before_cls = model.class_embed.weight.numpy().copy()
    time_proj = model.encoder[0][0][0].time_proj
    assert time_proj is not None
    before_tproj = time_proj.weight.numpy().copy()

    losses = []
    with Context(TRAINING=1):
        for _ in range(4):
            optim.zero_grad()
            loss = (model(x, t, y) - target).square().mean().backward()
            losses.append(loss.realize(*optim.schedule_step()).item())

    assert losses[-1] < losses[0]
    assert not np.allclose(before_cls, model.class_embed.weight.numpy())
    assert not np.allclose(before_tproj, time_proj.weight.numpy())
    assert not np.allclose(model(x, t, T([0, 1])).numpy(), model(x, t, T([2, 0])).numpy())
    assert not np.allclose(model(x, t, T([0, 1])).numpy(), model(x, t).numpy())


def test_time_embedding_separates_close_times():
    embedding = SinusoidalTimeEmbedding(64)(T([[0.50], [0.51]])).numpy()
    assert abs(embedding[0] - embedding[1]).max() > 0.5


def test_rope_preserves_norm_and_encodes_relative_position():
    T.manual_seed(0)
    q = T.randn(1, 2, 6, 16).realize()
    cos1, sin1 = rope_freqs_1d(6, 16)
    rq = apply_rope(q, cos1, sin1)
    np.testing.assert_allclose(
        rq.square().sum(axis=-1).numpy(), q.square().sum(axis=-1).numpy(), rtol=1e-5, atol=1e-5
    )

    # Same vector placed at every position -> dot products depend only on relative shift
    u = T.randn(1, 1, 1, 16).expand(1, 1, 6, 16).realize()
    v = T.randn(1, 1, 1, 16).expand(1, 1, 6, 16).realize()
    scores_1d = (apply_rope(u, cos1, sin1) @ apply_rope(v, cos1, sin1).transpose(-2, -1)).numpy()[
        0, 0
    ]
    np.testing.assert_allclose(scores_1d[0, 2], scores_1d[3, 5], rtol=1e-5, atol=1e-5)

    # 2D RoPE on 3x3 grid: shift (+1 row, +1 col) gives same dot product from (0,0)->(1,1) and (1,1)->(2,2)
    cos2, sin2 = rope_freqs_2d(3, 3, 16)
    u2 = u[:, :, :1, :].expand(1, 1, 9, 16).realize()
    v2 = v[:, :, :1, :].expand(1, 1, 9, 16).realize()
    scores_2d = (apply_rope(u2, cos2, sin2) @ apply_rope(v2, cos2, sin2).transpose(-2, -1)).numpy()[
        0, 0
    ]
    np.testing.assert_allclose(scores_2d[0, 4], scores_2d[4, 8], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("in_channels", "image_size", "depth", "long_skip"),
    [(3, 32, 2, True), (1, 28, 3, True), (3, 8, 2, False)],
)
def test_dit_zero_init_and_shapes(in_channels, image_size, depth, long_skip):
    block = DiTBlock(dim=16, num_heads=2, zero_init=True)
    tok = T.randn(2, 4, 16).realize()
    cond = T.randn(2, 16).realize()
    assert float((block(tok, cond) - tok).abs().max().item()) == 0.0

    model = DiT(
        in_channels=in_channels,
        image_size=image_size,
        patch_size=2,
        hidden_dim=16,
        depth=depth,
        num_heads=2,
        time_embed_dim=16,
        num_classes=3,
        long_skip=long_skip,
    )
    x = T.randn(2, in_channels, image_size, image_size).realize()
    out = model(x, T.rand(2, 1), T([0, 2]))
    assert out.shape == x.shape
    assert float(out.abs().max().item()) == 0.0
    # Cached RoPE tensors must never leak into trainable parameters
    assert all(p.shape != (1, 1, (image_size // 2) ** 2, 4) for p in get_parameters(model))


def test_dit_trains_with_class_conditioning_and_long_skip():
    T.manual_seed(0)
    model = DiT(
        in_channels=3,
        image_size=8,
        patch_size=2,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        num_classes=3,
        long_skip=True,
    )
    optim = Adam(get_parameters(model), lr=1e-2)
    x = T.randn(2, 3, 8, 8).realize()
    t = T([[0.3], [0.7]]).realize()
    y = T([0, 2]).realize()
    target = T.randn(2, 3, 8, 8).realize()

    before_cls = model.class_embed.weight.numpy().copy()
    before_adaln = model.blocks[0].adaLN_modulation.weight.numpy().copy()
    before_skip = model.skip_projs[0].weight.numpy().copy()

    losses = []
    with Context(TRAINING=1):
        for _ in range(4):
            optim.zero_grad()
            loss = (model(x, t, y) - target).square().mean().backward()
            losses.append(loss.realize(*optim.schedule_step()).item())

    assert losses[-1] < losses[0]
    assert not np.allclose(before_cls, model.class_embed.weight.numpy())
    assert not np.allclose(before_adaln, model.blocks[0].adaLN_modulation.weight.numpy())
    assert not np.allclose(before_skip, model.skip_projs[0].weight.numpy())
    assert not np.allclose(model(x, t, T([0, 1])).numpy(), model(x, t, T([2, 0])).numpy())
    assert not np.allclose(model(x, t, T([0, 1])).numpy(), model(x, t).numpy())
