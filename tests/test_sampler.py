import numpy as np
from tinygrad.helpers import TRAINING
from tinygrad.tensor import Tensor as T

from tinyflow.nn import MLPNetwork, UNet
from tinyflow.sampler import GuidedVelocity, Sampler
from tinyflow.solver import Heun, uniform_time_grid


def test_guidance_mixes_conditional_and_unconditional_velocity():
    model = UNet(in_channels=1, image_size=8, channels=(4, 8), num_classes=3, zero_init=False)
    x, t, y = T.randn(2, 1, 8, 8), T([[0.3], [0.7]]), T([0, 2])
    v_y, v_none = model(x, t, y).numpy(), model(x, t).numpy()

    for scale in [0.0, 1.0, 2.5]:
        guided = GuidedVelocity(model, y, scale)(x, t).numpy()
        np.testing.assert_allclose(guided, v_none + scale * (v_y - v_none), atol=1e-5)


def test_guidance_short_circuits_and_preserves_caller_labels():
    model = UNet(in_channels=1, image_size=8, channels=(8, 16), num_classes=3, zero_init=False)
    seen_batches = []
    orig_call = UNet.__call__

    def spy_call(self, x, t, y=None):
        seen_batches.append(x.shape[0])
        return orig_call(self, x, t, y)

    UNet.__call__ = spy_call  # pyright: ignore
    try:
        x, t, y1, y2 = T.randn(2, 1, 8, 8), T([[0.3], [0.7]]), T([0, 1]), T([2, 0])
        GuidedVelocity(model, y1, 0.0)(x, t).realize()
        GuidedVelocity(model, y1, 1.0)(x, t).realize()
        GuidedVelocity(model, y1, 2.0)(x, t).realize()
        assert seen_batches == [2, 2, 4]
    finally:
        UNet.__call__ = orig_call  # pyright: ignore

    guided = GuidedVelocity(model, y1, 2.0)
    guided.set_labels(y2)
    assert y1.numpy().tolist() == [0, 1]


def test_sampler_sample_and_snapshots_unconditional():
    model = MLPNetwork(2, 2, time_embed_dim=4)
    sampler = Sampler(model, Heun)
    grid = uniform_time_grid(6)
    x0 = T.randn(4, 2).realize()

    before_training = TRAINING.value
    out = sampler.sample(x0, grid)
    snapshots = sampler.sample_snapshots(x0, grid, num_snapshots=3)
    assert TRAINING.value == before_training

    assert out.shape == (4, 2)
    assert len(snapshots) == 3
    assert snapshots[-1][0] == 1.0
    np.testing.assert_allclose(snapshots[-1][1], out.numpy(), atol=1e-5)


def test_sampler_batches_conditional_with_trailing_batch_and_reuse():
    T.manual_seed(0)
    model = UNet(in_channels=1, image_size=8, channels=(8, 16), num_classes=3, zero_init=False)
    sampler = Sampler(model, Heun, guidance_scale=2.0)
    grid = uniform_time_grid(3)

    T.manual_seed(7)
    batches = [b.numpy() for b in sampler.sample_batches(5, (1, 8, 8), grid, batch_size=2)]
    assert [b.shape[0] for b in batches] == [2, 2, 1]

    # Compare every batch against non-JIT GuidedVelocity with balanced labels (start + arange) % 3
    T.manual_seed(7)
    for start, batch_out in zip([0, 2, 4], batches, strict=True):
        b = batch_out.shape[0]
        x0 = T.randn(b, 1, 8, 8)
        labels = T(((start + np.arange(b)) % 3).astype(np.int32))
        expected = Heun(GuidedVelocity(model, labels, 2.0)).solve(x0, grid, jit=False).numpy()
        np.testing.assert_allclose(batch_out, expected, atol=1e-5)

    # A subsequent full batch after the trailing smaller batch must still reuse the JIT cleanly
    x_full = T.randn(2, 1, 8, 8).realize()
    y_full = T([2, 1])
    out_after = sampler.sample(x_full, grid, labels=y_full, jit=True).numpy()
    expected_after = Heun(GuidedVelocity(model, y_full, 2.0)).solve(x_full, grid, jit=False).numpy()
    np.testing.assert_allclose(out_after, expected_after, atol=1e-5)
