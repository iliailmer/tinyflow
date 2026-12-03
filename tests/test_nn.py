import numpy as np
import pytest
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.nn import UNet
from tinyflow.nn_utils.conv import ResBlock
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding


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
