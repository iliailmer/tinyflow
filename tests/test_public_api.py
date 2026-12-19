"""Tests for the curated tinyflow public API, ArrayLoader, and lean import hygiene."""

import subprocess
import sys

import numpy as np
import pytest
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

import tinyflow as tf


def test_top_level_exports_are_importable():
    assert isinstance(tf.__version__, str) and len(tf.__version__) > 0
    for name in tf.__all__:
        assert hasattr(tf, name), f"Missing exported symbol: {name}"
        assert getattr(tf, name) is not None


def test_import_tinyflow_stays_lean_without_optional_heavy_deps():
    code = (
        "import sys, tinyflow; "
        "heavy = {'matplotlib', 'skimage', 'sklearn', 'hydra', 'mlflow', 'fastapi'}; "
        "loaded = sorted(heavy & set(sys.modules)); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_array_loader_unconditional_conditional_and_validation():
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    c = np.arange(10, dtype=np.int32)

    uncond = tf.ArrayLoader(x, batch_size=4, shuffle=False, drop_last=True)
    assert len(uncond) == 2
    batches = list(uncond)
    assert len(batches) == 2
    assert batches[0][0].shape == (4, 2) and batches[0][1] is None

    cond = tf.ArrayLoader(x, cond=c, batch_size=4, shuffle=False, drop_last=False)
    assert len(cond) == 3
    cb = list(cond)
    assert cb[-1][0].shape == (2, 2)
    np.testing.assert_array_equal(cb[-1][1], np.array([8, 9], dtype=np.int32))

    with pytest.raises(ValueError, match="batch_size"):
        tf.ArrayLoader(x, batch_size=0)
    with pytest.raises(ValueError, match="conditioning"):
        tf.ArrayLoader(x, cond=c[:5], batch_size=2)


def test_minimal_public_api_train_and_sample_with_defaults():
    np.random.seed(0)
    T.manual_seed(0)

    # Shifted Gaussian cluster around (+3, -3)
    data = (np.random.randn(64, 2) * 0.1 + np.array([3.0, -3.0])).astype(np.float32)
    loader = tf.ArrayLoader(data, batch_size=32, shuffle=True)

    model = tf.MLPNetwork(in_dim=2, hidden_dims=[32, 32], time_embed_dim=16)
    trainer = tf.Trainer(model, Adam(get_parameters(model), lr=2e-2))

    history = trainer.train(loader, num_epochs=25)
    assert history[-1]["loss"] < history[0]["loss"]

    samples = tf.Sampler(model, tf.Heun).sample(T.randn(32, 2), tf.uniform_time_grid(10)).numpy()
    assert samples.shape == (32, 2)
    assert np.all(np.isfinite(samples))
    assert samples[:, 0].mean() > 1.5 and samples[:, 1].mean() < -1.5
