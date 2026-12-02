import numpy as np
import pytest
from tinygrad import nn
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters, safe_load
from tinygrad.tensor import Tensor as T

from tinyflow.dataloader import BaseDataloader
from tinyflow.losses import mse
from tinyflow.nn import BaseNeuralNetwork, GuidedVelocity, UNet
from tinyflow.nn_utils.lr_scheduler import NullLRScheduler, StepLRScheduler, WarmupScheduler
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.solver import Heun, uniform_time_grid
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer, clip_grad_norm, ot_pair
from tinyflow.utils import preprocess_time


class TinyModel(BaseNeuralNetwork):
    def __init__(self):
        self.linear = nn.Linear(5, 4)

    def __call__(self, x, t):
        return self.linear(x.flatten(1).cat(t, dim=1)).reshape(x.shape)


class Batches:
    """10 samples in batches of 4, so the last batch is smaller."""

    def __init__(self):
        self.images = np.random.rand(10, 1, 2, 2).astype(np.float32)

    def __len__(self):
        return 3

    def __iter__(self):
        return iter([(self.images[i : i + 4], None) for i in range(0, 10, 4)])


def make_trainer(lr_scheduler_gamma=None, **kwargs):
    model = TinyModel()
    optim = Adam(get_parameters(model), lr=0.01)
    lr_scheduler = None
    if lr_scheduler_gamma is not None:
        lr_scheduler = StepLRScheduler(optim, gamma=lr_scheduler_gamma, step_size=1)
    return Trainer(
        model=model,
        optim=optim,
        loss_fn=mse,
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        lr_scheduler=lr_scheduler,
        **kwargs,
    )


@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_epoch_updates_model_and_global_step(accumulation_steps):
    trainer = make_trainer(gradient_accumulation_steps=accumulation_steps)
    loader = Batches()
    before = trainer.model.linear.weight.numpy().copy()

    with Context(TRAINING=1):
        losses = [trainer.epoch(loader, i) for i in range(4)]

    assert np.isfinite(losses).all()
    assert len(trainer.losses) == 12
    assert trainer.global_step == (12 // accumulation_steps)
    assert not np.allclose(before, trainer.model.linear.weight.numpy())


def test_step_runs_with_and_without_jit():
    trainer = make_trainer()
    x = T.randn(4, 1, 2, 2).realize()
    t = T.rand(4, 1).realize()
    x_0 = T.randn(4, 1, 2, 2).realize()

    with Context(TRAINING=1):
        l_jit = trainer.step(x, t, x_0, jit=True).item()
        l_direct = trainer.step(x, t, x_0, jit=False).item()

    assert np.isfinite(l_jit) and np.isfinite(l_direct)


def test_train_returns_history_and_invokes_on_epoch_end():
    trainer = make_trainer(lr_scheduler_gamma=0.5)
    seen = []

    history = trainer.train(
        Batches(), num_epochs=2, on_epoch_end=lambda ep, m: seen.append((ep, dict(m)))
    )

    assert len(history) == 2
    assert [ep for ep, _ in seen] == [0, 1]
    assert all("loss" in m and "learning_rate" in m for m in history)
    assert seen[0][1] == history[0] and seen[1][1] == history[1]


def test_model_save_and_load_weights(tmp_path):
    src = TinyModel()
    dst = TinyModel()
    T.realize(*get_parameters(src), *get_parameters(dst))
    path = str(tmp_path / "weights.safetensors")

    src.save_weights(path)
    dst.load_weights(path)
    assert np.allclose(src.linear.weight.numpy(), dst.linear.weight.numpy())


def test_lr_scheduler_changes_reach_the_compiled_step():
    """With the learning rate near 0 after the first steps, later epochs change nothing."""
    trainer = make_trainer(lr_scheduler_gamma=1e-9)
    loader = Batches()

    with Context(TRAINING=1):
        trainer.epoch(loader, 0)
        after_first_epoch = trainer.model.linear.weight.numpy().copy()
        trainer.epoch(loader, 1)
        trainer.epoch(loader, 2)

    assert np.allclose(after_first_epoch, trainer.model.linear.weight.numpy())


def test_ema_weights_are_swapped_in_and_restored():
    trainer = make_trainer(ema_decay=0.9)
    loader = Batches()
    weight = trainer.model.linear.weight
    initial = weight.numpy().copy()

    with Context(TRAINING=1):
        for i in range(3):
            trainer.epoch(loader, i)
    raw = weight.numpy().copy()

    with trainer.ema_weights():
        ema = weight.numpy().copy()

    assert not np.allclose(ema, raw)
    assert not np.allclose(ema, initial)
    # The average is behind the raw weights, between the start and the current value
    assert np.abs(ema - raw).max() < np.abs(initial - raw).max()
    assert np.allclose(weight.numpy(), raw)


def test_checkpoint_during_training_saves_both_weights_and_changes_nothing(tmp_path):
    def run(checkpoint_after: int | None):
        T.manual_seed(0)
        np.random.seed(0)
        trainer = make_trainer(ema_decay=0.9)

        def on_epoch_end(epoch_idx, _metrics):
            if epoch_idx == checkpoint_after:
                trainer.save_weights(str(tmp_path / "ckpt.safetensors"))
                with trainer.ema_weights():
                    expected["ema"] = trainer.model.linear.weight.numpy().copy()
                expected["raw"] = trainer.model.linear.weight.numpy().copy()

        trainer.train(Batches(), num_epochs=4, on_epoch_end=on_epoch_end)
        return trainer.model.linear.weight.numpy()

    expected = {}
    with_checkpoint = run(checkpoint_after=1)
    without_checkpoint = run(checkpoint_after=None)

    assert np.allclose(with_checkpoint, without_checkpoint)
    ema = safe_load(str(tmp_path / "ckpt.safetensors"))["linear.weight"].numpy()
    raw = safe_load(str(tmp_path / "ckpt_raw.safetensors"))["linear.weight"].numpy()
    assert np.allclose(ema, expected["ema"])
    assert np.allclose(raw, expected["raw"])
    assert not np.allclose(ema, raw)


def test_nested_ema_weights_keep_the_raw_weights():
    trainer = make_trainer(ema_decay=0.9)
    with Context(TRAINING=1):
        trainer.epoch(Batches(), 0)
    raw = trainer.model.linear.weight.numpy().copy()

    with trainer.ema_weights():
        with trainer.ema_weights():
            pass
        assert not np.allclose(trainer.model.linear.weight.numpy(), raw)

    assert np.allclose(trainer.model.linear.weight.numpy(), raw)


def test_resume_from_state_gives_the_same_run(tmp_path):
    """Training 2 epochs, saving the state and training 2 more matches 4 epochs in one run."""
    state = str(tmp_path / "state.safetensors")

    def setup(seed: int) -> tuple[Trainer, BaseDataloader]:
        T.manual_seed(seed)
        np.random.seed(seed)
        images = np.random.RandomState(0).rand(12, 1, 2, 2).astype(np.float32)
        loader = BaseDataloader(images, np.zeros(12), batch_size=4, hflip=True)
        trainer = make_trainer(lr_scheduler_gamma=0.9, ema_decay=0.9)
        trainer.model.linear.weight.assign(
            T(np.random.RandomState(1).rand(4, 5).astype(np.float32))
        )
        return trainer, loader

    def result(trainer: Trainer) -> tuple[np.ndarray, np.ndarray]:
        raw = trainer.model.linear.weight.numpy().copy()
        with trainer.ema_weights():
            return raw, trainer.model.linear.weight.numpy().copy()

    full, full_loader = setup(0)
    full.train(full_loader, num_epochs=4)

    first, first_loader = setup(0)
    first.train(first_loader, num_epochs=2)
    first.save_state(state, epochs_done=2)

    resumed, resumed_loader = setup(123)
    resumed.train(resumed_loader, num_epochs=4, start_epoch=resumed.load_state(state))

    for a, b in zip(result(full), result(resumed), strict=True):
        assert np.allclose(a, b, atol=1e-6)
    assert resumed.global_step == full.global_step


def test_clip_grad_norm_scales_only_large_gradients():
    a, b = T.zeros(2), T.zeros(1)
    a.grad, b.grad = T([3.0, 0.0]), T([4.0])

    assert clip_grad_norm([a, b], max_norm=10.0).item() == pytest.approx(5.0)
    assert np.allclose(a.grad.numpy(), [3.0, 0.0])

    clip_grad_norm([a, b], max_norm=1.0)
    assert np.allclose(np.concatenate([a.grad.numpy(), b.grad.numpy()]), [0.6, 0.0, 0.8], atol=1e-5)


def test_warmup_starts_at_the_first_step():
    """The first update must use the warm-up start rate, not the base rate."""
    model = TinyModel()
    optim = Adam(get_parameters(model), lr=0.01)
    warmup = WarmupScheduler(optim, NullLRScheduler(optim), warmup_steps=4, warmup_start_lr=0.0)
    trainer = Trainer(
        model=model,
        optim=optim,
        loss_fn=mse,
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        lr_scheduler=warmup,
    )
    loader = Batches()
    assert optim.lr.item() == pytest.approx(0.0)

    with Context(TRAINING=1):
        trainer.epoch(loader, 0)  # 3 steps
    assert optim.lr.item() == pytest.approx(0.01 * 3 / 4)

    with Context(TRAINING=1):
        trainer.epoch(loader, 1)
    assert optim.lr.item() == pytest.approx(0.01)


def test_ot_pair_finds_the_cheapest_permutation():
    from itertools import permutations

    rng = np.random.default_rng(0)
    x_0, x_1 = rng.normal(size=(2, 5, 2, 3)).astype(np.float32)
    paired = ot_pair(T(x_0), T(x_1)).numpy()

    def cost(noise):
        return ((noise - x_1) ** 2).sum()

    best = min(cost(x_0[list(p)]) for p in permutations(range(5)))
    assert cost(paired) == pytest.approx(best, rel=1e-5)
    assert sorted(map(tuple, paired.reshape(5, -1).round(5))) == sorted(
        map(tuple, x_0.reshape(5, -1).round(5))
    )


class LabeledBatches:
    """10 labeled 8x8 images in batches of 4."""

    def __init__(self):
        self.images = np.random.rand(10, 1, 8, 8).astype(np.float32)
        self.labels = np.arange(10) % 3

    def __len__(self):
        return 3

    def __iter__(self):
        return iter([(self.images[i : i + 4], self.labels[i : i + 4]) for i in range(0, 10, 4)])


def test_class_conditional_epoch_trains_the_class_embedding():
    model = UNet(in_channels=1, image_size=8, channels=(4, 8), num_classes=3)
    optim = Adam(get_parameters(model), lr=0.01)
    trainer = Trainer(
        model=model,
        optim=optim,
        loss_fn=mse,
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
    )
    loader = LabeledBatches()
    before = model.class_embed.weight.numpy().copy()

    with Context(TRAINING=1):
        losses = [trainer.epoch(loader, i) for i in range(3)]

    assert np.isfinite(losses).all()
    assert not np.allclose(before, model.class_embed.weight.numpy())


def test_guidance_mixes_conditional_and_unconditional_velocity():
    model = UNet(in_channels=1, image_size=8, channels=(4, 8), num_classes=3, zero_init=False)
    x, t, y = T.randn(2, 1, 8, 8), T([[0.3], [0.7]]), T([0, 2])
    v_y, v_none = model(x, t, y).numpy(), model(x, t).numpy()

    for scale in [0.0, 1.0, 2.5]:
        guided = GuidedVelocity(model, y, scale)(x, t).numpy()
        np.testing.assert_allclose(guided, v_none + scale * (v_y - v_none), atol=1e-5)


def test_guidance_short_circuits_and_updates_labels():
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
    solver = Heun(guided, preprocess_hook=preprocess_time)
    grid = uniform_time_grid(3)
    out1 = solver.solve(x, grid, jit=True).numpy()
    guided.set_labels(y2)
    # set_labels must not mutate the caller's original label tensor
    assert y1.numpy().tolist() == [0, 1]
    out2 = solver.solve(x, grid, jit=True).numpy()
    expected2 = Heun(GuidedVelocity(model, y2, 2.0), preprocess_hook=preprocess_time).solve(
        x, grid, jit=False
    )
    assert not np.allclose(out1, out2)
    np.testing.assert_allclose(out2, expected2.numpy(), atol=1e-5)

    # Trailing smaller batch
    guided.set_labels(T([1]))
    out_small = solver.solve(x[:1], grid, jit=True).numpy()
    expected_small = Heun(
        GuidedVelocity(model, T([1]), 2.0), preprocess_hook=preprocess_time
    ).solve(x[:1], grid, jit=False)
    np.testing.assert_allclose(out_small, expected_small.numpy(), atol=1e-5)


def test_save_state_rejects_active_ema(tmp_path):
    trainer = make_trainer(ema_decay=0.9)
    with trainer.ema_weights(), pytest.raises(RuntimeError, match="EMA"):
        trainer.save_state(str(tmp_path / "state.safetensors"), epochs_done=1)


def test_save_weights_handles_non_safetensors_suffix(tmp_path):
    trainer = make_trainer(ema_decay=0.9)
    with Context(TRAINING=1):
        trainer.epoch(Batches(), 0)
    out = tmp_path / "model.ckpt"
    trainer.save_weights(str(out))
    raw = tmp_path / "model_raw.ckpt"
    assert out.exists() and raw.exists()
    assert not np.allclose(
        safe_load(str(out))["linear.weight"].numpy(),
        safe_load(str(raw))["linear.weight"].numpy(),
    )
