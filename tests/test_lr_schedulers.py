import pytest
from tinygrad.nn.optim import Adam
from tinygrad.tensor import Tensor

from tinyflow.nn_utils.lr_scheduler import (
    CosineAnnealingLR,
    NullLRScheduler,
    StepLRScheduler,
    WarmupScheduler,
)


@pytest.fixture
def optimizer():
    return Adam([Tensor.ones(4, 4)], lr=0.1)


def test_null_and_step_schedulers(optimizer):
    null = NullLRScheduler(optimizer)
    null.step(5)
    assert null.get_lr() == pytest.approx(0.1)

    step = StepLRScheduler(optimizer, gamma=0.5, step_size=10)
    step.step(5)
    assert step.get_lr() == pytest.approx(0.1)
    step.step(10)
    assert step.get_lr() == pytest.approx(0.05)
    step.step(20)
    assert step.get_lr() == pytest.approx(0.025)


def test_cosine_annealing_and_warm_restarts(optimizer):
    sched = CosineAnnealingLR(optimizer, t_max=100, eta_min=0.01, warm=False)
    sched.step(0)
    assert sched.get_lr() == pytest.approx(0.1, rel=0.01)
    sched.step(50)
    assert 0.01 < sched.get_lr() < 0.1
    sched.step(100)
    assert sched.get_lr() == pytest.approx(0.01)
    sched.step(150)
    assert sched.get_lr() == pytest.approx(0.01)

    warm = CosineAnnealingLR(optimizer, t_max=10, warm=True)
    warm.step(0)
    lr0 = warm.get_lr()
    warm.step(10)
    assert warm.get_lr() == pytest.approx(lr0, rel=0.01)


def test_warmup_scheduler_linear_ramp(optimizer):
    base = StepLRScheduler(optimizer, gamma=0.1, step_size=1000)
    sched = WarmupScheduler(optimizer, base_scheduler=base, warmup_steps=10, warmup_start_lr=0.0)
    sched.step(0)
    assert sched.get_lr() == pytest.approx(0.0, abs=1e-6)
    sched.step(5)
    assert sched.get_lr() == pytest.approx(0.05, rel=0.01)
    sched.step(10)
    assert sched.get_lr() == pytest.approx(0.1, rel=0.01)
