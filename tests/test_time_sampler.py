import numpy as np
from tinygrad.tensor import Tensor as T

from tinyflow.time_sampler import (
    CosSampler,
    LogitNormalSampler,
    ModeHeavyTailSampler,
    UniformTimeSampler,
)


def test_uniform_time_sampler_bounds():
    T.manual_seed(0)
    t_default = UniformTimeSampler().sample(500, 1).numpy()
    assert t_default.shape == (500, 1) and 0.0 <= t_default.min() and t_default.max() < 1.0

    t_custom = UniformTimeSampler(low=0.2, high=0.7).sample(500, 1).numpy()
    assert 0.2 <= t_custom.min() and t_custom.max() < 0.7


def test_logit_normal_sampler_distribution():
    T.manual_seed(0)
    t = LogitNormalSampler(mean=0.0, stddev=1.0).sample(2000, 1).numpy()
    assert t.min() > 0.0 and t.max() < 1.0
    assert abs(np.median(t) - 0.5) < 0.05

    t_low = LogitNormalSampler(mean=-2.0, stddev=1.0).sample(1000, 1).numpy()
    t_high = LogitNormalSampler(mean=2.0, stddev=1.0).sample(1000, 1).numpy()
    assert t_low.mean() < 0.5 < t_high.mean()

    t_tight = LogitNormalSampler(mean=0.0, stddev=0.01).sample(500, 1).numpy()
    assert abs(t_tight.mean() - 0.5) < 0.05 and t_tight.std() < 0.05


def test_mode_heavy_tail_and_cos_samplers_stay_in_unit_interval():
    T.manual_seed(0)
    for sampler in [ModeHeavyTailSampler(scale=0.5), CosSampler()]:
        t = sampler.sample(500, 1).numpy()
        assert t.shape == (500, 1) and np.isfinite(t).all()
        assert t.min() >= 0.0 and t.max() <= 1.0
