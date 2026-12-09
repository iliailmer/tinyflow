import numpy as np
import pytest
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.dataloader import MoonsLoader
from tinyflow.flow_map import MeanFlowObjective, ShortcutObjective
from tinyflow.losses import mse
from tinyflow.nn import BaseNeuralNetwork, DiT, MLPNetwork
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.sampler import Sampler
from tinyflow.solver import SOLVERS, FlowMapSolver, uniform_time_grid
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer


def test_dit_two_time_warm_start_preserves_exact_velocity(tmp_path):
    T.manual_seed(0)
    base = DiT(
        in_channels=3,
        image_size=8,
        patch_size=2,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        num_classes=3,
        zero_init=False,
        two_time=False,
    )
    ckpt = str(tmp_path / "base.safetensors")
    base.save_weights(ckpt)

    fm = DiT(
        in_channels=3,
        image_size=8,
        patch_size=2,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        num_classes=3,
        zero_init=False,
        two_time=True,
    )
    fm.load_weights(ckpt, strict=False)

    x = T.randn(2, 3, 8, 8).realize()
    t = T([[0.2], [0.7]]).realize()
    y = T([0, 2]).realize()
    ref = base(x, t, y).numpy()
    np.testing.assert_allclose(fm(x, t, y, d=T.zeros(2, 1)).numpy(), ref, atol=1e-6)
    np.testing.assert_allclose(fm(x, t, y, d=T.ones(2, 1)).numpy(), ref, atol=1e-6)


def test_meanflow_jvp_identity_matches_exact_quadratic_trajectory():
    """For x(tau) = tau^2 (v = 2*tau), exact average velocity is u(x, s, d) = 2*s + d."""

    class QuadraticAverageVelocity(BaseNeuralNetwork):
        def __call__(self, x: T, t: T, d: T | None = None) -> T:
            assert d is not None
            return (2.0 * t + d).expand(*x.shape)

    class QuadraticPath:
        def sample(self, x_1: T, t: T, x_0: T):
            # x(s) = s^2, dx/ds = 2*s
            return (t * t).expand(*x_1.shape), (2.0 * t).expand(*x_1.shape)

    obj = MeanFlowObjective(bootstrap_fraction=1.0, jvp_eps=1e-3, adaptive_p=0.0)
    x = T.zeros(8, 2).realize()
    x_0 = T.zeros(8, 2).realize()
    s = T([[0.0], [0.1], [0.25], [0.3], [0.4], [0.5], [0.6], [0.75]]).realize()
    d = T([[1.0], [0.8], [0.5], [0.4], [0.6], [0.5], [0.3], [0.25]]).realize()
    loss = obj.loss(QuadraticAverageVelocity(), QuadraticPath(), x, s, d, x_0, None, mse)  # pyright: ignore
    assert float(loss.item()) < 1e-8


def test_shortcut_and_meanflow_time_sampling_bounds():
    np.random.seed(0)
    T.manual_seed(0)
    ts = UniformTimeSampler()

    sc = ShortcutObjective(max_steps=64, bootstrap_fraction=0.25)
    t_sc, d_sc = sc.sample_times(ts, 64)
    t_np, d_np = t_sc.numpy(), d_sc.numpy()
    assert t_np.shape == (64, 1) and d_np.shape == (64, 1)
    assert np.all(d_np[:48] == 0.0)
    assert np.all(d_np[48:] > 0.0)
    assert np.all(t_np[48:] + d_np[48:] <= 1.0 + 1e-6)
    # Every bootstrap step size is a power of 2 in [1/32, 1]
    exps = np.log2(d_np[48:])
    np.testing.assert_allclose(exps, np.round(exps), atol=1e-6)

    mf = MeanFlowObjective(bootstrap_fraction=0.25)
    t_mf, d_mf = mf.sample_times(ts, 64)
    assert np.all(d_mf.numpy()[:48] == 0.0)
    assert np.all(d_mf.numpy()[48:] >= 0.0)
    assert np.all(t_mf.numpy()[48:] + d_mf.numpy()[48:] <= 1.0 + 1e-6)


def test_flow_map_solver_and_guided_sampler():
    assert SOLVERS["flow_map"] is FlowMapSolver

    class StepAwareField(BaseNeuralNetwork):
        def __init__(self):
            self.num_classes = 3

        def __call__(self, x: T, t: T, y: T | None = None, d: T | None = None) -> T:
            assert d is not None
            # Returns step size + class offset so we verify both d and CFG flow through
            cls_offset = (
                T.zeros(x.shape[0], 1) if y is None else y.cast("float32").reshape(-1, 1) * 0.1
            )
            return (d + cls_offset).expand(*x.shape)

    model = StepAwareField()
    x0 = T.zeros(3, 2).realize()
    labels = T([0, 1, 2]).realize()

    # 1-step jump with d=1.0, guidance=1.0 -> x1 = 0 + 1.0 * (1.0 + 0.1 * y)
    sampler_plain = Sampler(model, FlowMapSolver, guidance_scale=1.0)
    out_jit = sampler_plain.sample(x0, uniform_time_grid(1), labels=labels, jit=True).numpy()
    out_nojit = sampler_plain.sample(x0, uniform_time_grid(1), labels=labels, jit=False).numpy()
    expected = np.array([[1.0, 1.0], [1.1, 1.1], [1.2, 1.2]], dtype=np.float32)
    np.testing.assert_allclose(out_jit, expected, atol=1e-5)
    np.testing.assert_allclose(out_nojit, expected, atol=1e-5)

    # 4-step jump with d=0.25 each step, guidance=2.0: v_none = 0.25 + 0.3 (null class=3),
    # v_y = 0.25 + 0.1*y -> v_cfg = v_none + 2*(v_y - v_none) = 0.25 + 0.2*y - 0.3
    sampler_cfg = Sampler(model, FlowMapSolver, guidance_scale=2.0)
    out_cfg = sampler_cfg.sample(x0, uniform_time_grid(4), labels=labels, jit=True).numpy()
    expected_cfg = np.array([[-0.05, -0.05], [0.15, 0.15], [0.35, 0.35]], dtype=np.float32)
    np.testing.assert_allclose(out_cfg, expected_cfg, atol=1e-5)


@pytest.mark.parametrize(
    "objective",
    [
        ShortcutObjective(max_steps=16, bootstrap_fraction=0.25),
        MeanFlowObjective(bootstrap_fraction=0.25, jvp_eps=1e-3, adaptive_p=1.0),
    ],
)
def test_flow_map_trains_and_improves_1nfe_moons(objective):
    T.manual_seed(0)
    np.random.seed(0)
    loader = MoonsLoader(n_samples=256, noise=0.05)
    model = MLPNetwork(in_dim=2, out_dim=2, time_embed_dim=32, hidden_dims=[64, 64], two_time=True)
    before_step = model.step_embed.fc2.weight.numpy().copy()

    trainer = Trainer(
        model=model,
        optim=Adam(get_parameters(model), lr=5e-3),
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        objective=objective,
    )
    history = trainer.train(loader, num_epochs=150)

    assert history[-1]["loss"] < history[0]["loss"]
    assert not np.allclose(before_step, model.step_embed.fc2.weight.numpy())

    # 1-NFE generation should map standard Gaussian noise significantly closer to the moons data
    real, _ = next(iter(loader))
    noise = T.randn(128, 2).realize()
    samples_1nfe = Sampler(model, FlowMapSolver).sample(noise, uniform_time_grid(1)).numpy()
    assert np.all(np.isfinite(samples_1nfe))

    def mean_nn_dist(pts: np.ndarray) -> float:
        dists = np.linalg.norm(pts[:, None, :] - real[None, :, :], axis=-1)
        return float(dists.min(axis=1).mean())

    assert mean_nn_dist(samples_1nfe) < 0.5 * mean_nn_dist(noise.numpy())


@pytest.mark.parametrize(
    "objective",
    [
        ShortcutObjective(max_steps=8, bootstrap_fraction=0.25, cfg_scale=2.0),
        MeanFlowObjective(bootstrap_fraction=0.25, jvp_eps=1e-3, adaptive_p=1.0, cfg_scale=2.0),
    ],
)
def test_dit_flow_map_trains_with_baked_cfg(objective):
    T.manual_seed(0)
    np.random.seed(0)
    model = DiT(
        in_channels=3,
        image_size=8,
        patch_size=2,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        num_classes=3,
        dropout=0.1,
        two_time=True,
    )
    trainer = Trainer(
        model=model,
        optim=Adam(get_parameters(model), lr=1e-2),
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        grad_clip=1.0,
        label_dropout=0.25,
        objective=objective,
    )
    before_step = model.step_mlp[1].weight.numpy().copy()
    before_cls = model.class_embed.weight.numpy().copy()
    x_data = np.random.randn(8, 3, 8, 8).astype(np.float32)
    y_data = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int32)
    loader = [(x_data, y_data)]
    history = trainer.train(loader, num_epochs=4)

    assert all(np.isfinite(m["loss"]) for m in history)
    assert not np.allclose(before_step, model.step_mlp[1].weight.numpy())
    assert not np.allclose(before_cls, model.class_embed.weight.numpy())
