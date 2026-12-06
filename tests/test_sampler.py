import numpy as np
from tinygrad import nn
from tinygrad.helpers import TRAINING
from tinygrad.tensor import Tensor as T

from tinyflow.nn import BaseNeuralNetwork, MLPNetwork
from tinyflow.sampler import GuidedVelocity, Sampler
from tinyflow.solver import Heun, uniform_time_grid


class TinyCondModel(BaseNeuralNetwork):
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.class_embed = nn.Embedding(num_classes + 1, 4)
        self.linear = nn.Linear(5, 4)

    def __call__(self, x: T, t: T, y: T | None = None) -> T:
        if y is None:
            y = T.full((x.shape[0],), self.num_classes, dtype="int32")
        return self.linear(x.cat(t, dim=1)) + self.class_embed(y)


def test_guided_velocity_formula_short_circuit_and_label_safety():
    T.manual_seed(0)
    model = TinyCondModel(num_classes=3)
    x, t, y1, y2 = T.randn(2, 4).realize(), T([[0.3], [0.7]]), T([0, 2]), T([1, 0])
    v_y, v_none = model(x, t, y1).numpy(), model(x, t).numpy()

    seen_batches = []
    orig_call = TinyCondModel.__call__

    def spy_call(self, x_in, t_in, y_in=None):
        seen_batches.append(x_in.shape[0])
        return orig_call(self, x_in, t_in, y_in)

    TinyCondModel.__call__ = spy_call  # pyright: ignore
    try:
        for scale in [0.0, 1.0, 2.5]:
            guided = GuidedVelocity(model, y1, scale)(x, t).numpy()
            np.testing.assert_allclose(guided, v_none + scale * (v_y - v_none), atol=1e-5)
        assert seen_batches == [2, 2, 4]
    finally:
        TinyCondModel.__call__ = orig_call  # pyright: ignore

    guided = GuidedVelocity(model, y1, 2.0)
    guided.set_labels(y2)
    assert y1.numpy().tolist() == [0, 2]


def test_sampler_sample_and_snapshots_unconditional():
    model = MLPNetwork(2, 2, time_embed_dim=4)
    sampler = Sampler(model, Heun)
    grid = uniform_time_grid(6)
    x0 = T.randn(4, 2).realize()

    before_training = TRAINING.value
    out = sampler.sample(x0, grid)
    snapshots = sampler.sample_snapshots(x0, grid, num_snapshots=3)
    assert TRAINING.value == before_training

    assert out.shape == (4, 2) and len(snapshots) == 3 and snapshots[-1][0] == 1.0
    np.testing.assert_allclose(snapshots[-1][1], out.numpy(), atol=1e-5)


def test_sampler_batches_conditional_with_trailing_batch_and_reuse():
    T.manual_seed(0)
    model = TinyCondModel(num_classes=3)
    sampler = Sampler(model, Heun, guidance_scale=2.0)
    grid = uniform_time_grid(3)

    T.manual_seed(7)
    batches = [b.numpy() for b in sampler.sample_batches(5, (4,), grid, batch_size=2)]
    assert [b.shape[0] for b in batches] == [2, 2, 1]

    T.manual_seed(7)
    for start, batch_out in zip([0, 2, 4], batches, strict=True):
        b = batch_out.shape[0]
        x0 = T.randn(b, 4)
        labels = T(((start + np.arange(b)) % 3).astype(np.int32))
        expected = Heun(GuidedVelocity(model, labels, 2.0)).solve(x0, grid, jit=False).numpy()
        np.testing.assert_allclose(batch_out, expected, atol=1e-5)

    # A subsequent full batch after the trailing smaller batch must still reuse the JIT cleanly
    x_full = T.randn(2, 4).realize()
    y_full = T([2, 1])
    out_after = sampler.sample(x_full, grid, labels=y_full, jit=True).numpy()
    expected_after = Heun(GuidedVelocity(model, y_full, 2.0)).solve(x_full, grid, jit=False).numpy()
    np.testing.assert_allclose(out_after, expected_after, atol=1e-5)
