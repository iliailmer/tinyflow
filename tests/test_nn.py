import numpy as np
import pytest
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.nn import MLP, NeuralNetwork, UNet
from tinyflow.nn_utils.conv import ResBlock
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding
from tinyflow.sampler import GuidedVelocity


class TestMLP:
    def test_output_shape(self):
        """Test MLP output shape"""
        model = MLP(2, 2, 4)
        x = T.randn(16, 2)
        t = T.rand(16, 1)
        output = model(x, t)
        assert output.shape == (16, 2)


class TestNeuralNetwork:
    def test_output_shape(self):
        """Test NeuralNetwork output shape"""
        model = NeuralNetwork(10, 10, 4)
        x = T.randn(8, 10)
        t = T.rand(8, 1)
        output = model(x, t)
        assert output.shape == (8, 10)


class TestUNet:
    @pytest.mark.parametrize(
        ("in_channels", "image_size", "kwargs"),
        [
            (1, 28, {}),
            (3, 32, {}),
            (
                3,
                32,
                {"channels": (16, 32, 32), "blocks_per_level": 2, "attention_resolutions": (16, 8)},
            ),
            (
                1,
                28,
                {
                    "channels": (16, 32, 32, 32),
                    "blocks_per_level": 1,
                    "attention_resolutions": (7,),
                },
            ),
            (3, 32, {"channels": (16, 32), "adaptive_norm": False, "num_classes": 3}),
        ],
    )
    def test_output_shape(self, in_channels, image_size, kwargs):
        model = UNet(in_channels=in_channels, image_size=image_size, time_embed_dim=16, **kwargs)
        x = T.randn(2, in_channels, image_size, image_size)
        output = model(x, T.rand(2, 1))
        assert output.shape == x.shape

    def test_zero_init_starts_at_identity_and_zero_velocity(self):
        block = ResBlock(16, 16, time_dim=32, adaptive_norm=True)
        x = T.randn(2, 16, 8, 8).realize()
        t_emb = T.randn(2, 32).realize()
        assert float((block(x, t_emb) - x).abs().max().item()) == 0.0

        model = UNet(
            in_channels=3,
            image_size=16,
            channels=(16, 32),
            blocks_per_level=1,
            attention_resolutions=(8,),
            time_embed_dim=16,
            num_classes=3,
        )
        out = model(T.randn(2, 3, 16, 16), T.rand(2, 1), T([0, 2]))
        assert float(out.abs().max().item()) == 0.0

    def test_overfit_step_flows_gradients_and_guidance(self):
        T.manual_seed(0)
        model = UNet(
            in_channels=1,
            image_size=8,
            channels=(16, 32),
            blocks_per_level=1,
            attention_resolutions=(8,),
            time_embed_dim=16,
            num_classes=3,
        )
        optim = Adam(get_parameters(model), lr=1e-2)
        x = T.randn(2, 1, 8, 8).realize()
        t = T([[0.3], [0.7]]).realize()
        y = T([0, 2]).realize()
        target = T.randn(2, 1, 8, 8).realize()

        losses = []
        with Context(TRAINING=1):
            for _ in range(5):
                optim.zero_grad()
                loss = (model(x, t, y) - target).square().mean().backward()
                losses.append(loss.realize(*optim.schedule_step()).item())

        assert losses[-1] < losses[0]
        assert not np.allclose(model(x, t, T([0, 1])).numpy(), model(x, t, T([2, 0])).numpy())
        guided = GuidedVelocity(model, y, 2.0)(x, t).numpy()
        v_y, v_none = model(x, t, y).numpy(), model(x, t).numpy()
        np.testing.assert_allclose(guided, v_none + 2.0 * (v_y - v_none), atol=1e-5)


def test_time_embedding_separates_close_times():
    embedding = SinusoidalTimeEmbedding(64)(T([[0.50], [0.51]])).numpy()
    assert abs(embedding[0] - embedding[1]).max() > 0.5


def test_class_conditioning_changes_output():
    model = UNet(in_channels=1, image_size=8, channels=(8, 16), num_classes=3, zero_init=False)
    x, t = T.randn(2, 1, 8, 8), T([[0.2], [0.8]])
    v0 = model(x, t, T([0, 1])).numpy()
    v1 = model(x, t, T([2, 0])).numpy()
    v_none = model(x, t).numpy()
    assert not (v0 == v1).all()
    assert not (v0 == v_none).all()


def test_adagn_flows_gradients_to_time_and_class_embeddings():
    model = UNet(
        in_channels=1,
        image_size=8,
        channels=(8, 16),
        num_classes=3,
        adaptive_norm=True,
        zero_init=False,
    )
    x, t, y = T.randn(2, 1, 8, 8), T([[0.3], [0.7]]), T([0, 2])
    with Context(TRAINING=1):
        loss = model(x, t, y).square().mean()
        loss.backward()
    assert model.class_embed.weight.grad is not None
    assert float(model.class_embed.weight.grad.abs().sum().item()) > 0
    time_proj = model.encoder[0][0][0].time_proj
    assert time_proj is not None and time_proj.weight.grad is not None
    assert float(time_proj.weight.grad.abs().sum().item()) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
