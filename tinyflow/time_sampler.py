import math

from tinygrad.tensor import Tensor


class BaseTimeSampler:
    def __init__(self):
        pass

    def sample(self, *shape):
        """Perform sampling operation"""
        raise NotImplementedError


class UniformTimeSampler(BaseTimeSampler):
    def __init__(self, low: float = 0.0, high: float = 1.0):
        self.l = low
        self.h = high

    def sample(self, *shape) -> Tensor:
        out = Tensor.rand(*shape)
        return (self.h - self.l) * out + self.l


class LogitNormalSampler(BaseTimeSampler):
    def __init__(self, mean: float = 0.0, stddev: float = 1.0):
        self.m = mean
        self.s = stddev

    def sample(self, *shape) -> Tensor:
        out: Tensor = self.m + self.s * Tensor.randn(*shape)
        out: Tensor = out.sigmoid()
        return out


class ModeHeavyTailSampler(BaseTimeSampler):
    def __init__(self, scale: float = 0.5):
        self.s = scale

    def sample(self, *shape) -> Tensor:
        u = Tensor.rand(*shape)
        c = (math.pi / 2 * u).cos() ** 2
        return 1 - u - self.s * (c - 1 + u)


class CosSampler(BaseTimeSampler):
    def __init__(self):
        pass

    def sample(self, *shape) -> Tensor:
        u = Tensor.rand(*shape)
        t = 1 - 1 / ((math.pi / 2 * u).tan() + 1)
        return t


class PowerLawTimeSampler(BaseTimeSampler):
    """
    Power-law time prior p_alpha(t) = (1 + alpha) * t^alpha on [0, 1] (Wildberger et al., 2023).

    Sampled via inverse CDF t = u^(1 / (1 + alpha)) with u ~ Uniform(0, 1).
    alpha = 0 reduces to Uniform(0, 1); alpha > 0 concentrates capacity near t = 1.
    """

    def __init__(self, alpha: float = 1.0):
        if alpha <= -1.0:
            raise ValueError(f"alpha must be > -1, got {alpha}")
        self.alpha = float(alpha)

    def sample(self, *shape) -> Tensor:
        u = Tensor.rand(*shape)
        if self.alpha == 0.0:
            return u
        return u ** (1.0 / (1.0 + self.alpha))
