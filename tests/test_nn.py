import pytest
from tinygrad.tensor import Tensor as T

from tinyflow.nn import MLP, NeuralNetwork, UNet
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding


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
                {"channels": (16, 32, 64), "blocks_per_level": 2, "attention_resolutions": (16,)},
            ),
            (3, 32, {"channels": (16, 32, 64), "adaptive_norm": True, "num_classes": 3}),
        ],
    )
    def test_output_shape(self, in_channels, image_size, kwargs):
        model = UNet(in_channels=in_channels, image_size=image_size, **kwargs)
        x = T.randn(2, in_channels, image_size, image_size)
        output = model(x, T.rand(2, 1))
        assert output.shape == x.shape


def test_time_embedding_separates_close_times():
    embedding = SinusoidalTimeEmbedding(64)(T([[0.50], [0.51]])).numpy()
    assert abs(embedding[0] - embedding[1]).max() > 0.5


def test_class_conditioning_changes_output():
    model = UNet(in_channels=1, image_size=8, channels=(8, 16), num_classes=3)
    x, t = T.randn(2, 1, 8, 8), T([[0.2], [0.8]])
    v0 = model(x, t, T([0, 1])).numpy()
    v1 = model(x, t, T([2, 0])).numpy()
    v_none = model(x, t).numpy()
    assert not (v0 == v1).all()
    assert not (v0 == v_none).all()


def test_adagn_flows_gradients_to_time_and_class_embeddings():
    from tinygrad.helpers import Context

    model = UNet(in_channels=1, image_size=8, channels=(8, 16), num_classes=3, adaptive_norm=True)
    x, t, y = T.randn(2, 1, 8, 8), T([[0.3], [0.7]]), T([0, 2])
    with Context(TRAINING=1):
        loss = model(x, t, y).square().mean()
        loss.backward()
    assert model.class_embed.weight.grad is not None
    assert float(model.class_embed.weight.grad.abs().sum().item()) > 0
    time_proj = model.encoder[0][0].time_proj
    assert time_proj is not None and time_proj.weight.grad is not None
    assert float(time_proj.weight.grad.abs().sum().item()) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
