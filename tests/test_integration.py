import numpy as np
import pytest
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.dataloader import MoonsLoader
from tinyflow.nn import MLPNetwork
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.solver import RK4, uniform_time_grid
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer
from tinyflow.utils import preprocess_time


def test_end_to_end_moons_train_and_sample():
    """Train a 2D velocity model through Trainer + MoonsLoader and integrate with RK4."""
    T.manual_seed(0)
    np.random.seed(0)

    model = MLPNetwork(2, 2, time_embed_dim=4)
    optim = Adam(get_parameters(model), lr=0.01)
    trainer = Trainer(
        model=model,
        optim=optim,
        path=AffinePath(scheduler=LinearScheduler()),
        time_sampler=UniformTimeSampler(),
    )
    history = trainer.train(MoonsLoader(n_samples=32, noise=0.05), num_epochs=5)
    assert len(history) == 5
    assert all(np.isfinite(m["loss"]) for m in history)

    with Context(TRAINING=0):
        solver = RK4(rhs_fn=model, preprocess_hook=preprocess_time)
        x = solver.solve(T.randn(10, 2), uniform_time_grid(10))

    assert x.shape == (10, 2)
    assert np.isfinite(x.numpy()).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
