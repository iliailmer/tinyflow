import pickle
import struct

import numpy as np
import pytest
from skimage.io import imsave

from tinyflow.dataloader import (
    BaseDataloader,
    CIFAR10Loader,
    FashionMNISTLoader,
    MNISTLoader,
    MoonsLoader,
)


def make_loader(n=10, batch_size=4, **kwargs):
    images = np.arange(n, dtype=np.float32).reshape(n, 1)
    return BaseDataloader(images, np.arange(n), batch_size, **kwargs)


def test_base_dataloader_batching_and_validation():
    dropped = make_loader(n=10, batch_size=4, shuffle=False, drop_last=True)
    assert len(dropped) == 2 and [b[0].shape for b in dropped] == [(4, 1), (4, 1)]

    kept = make_loader(n=10, batch_size=4, shuffle=False, drop_last=False)
    assert len(kept) == 3 and [b[0].shape for b in kept] == [(4, 1), (4, 1), (2, 1)]

    assert len(make_loader(n=8, batch_size=4, drop_last=False)) == 2
    with pytest.raises(ValueError):
        BaseDataloader(np.zeros((3, 1)), np.zeros(2), batch_size=1)


def test_base_dataloader_shuffle_seeding_and_independent_passes():
    ordered = make_loader(n=8, batch_size=4, shuffle=False)
    assert np.concatenate([y for _, y in ordered]).tolist() == list(range(8))

    np.random.seed(0)
    loader = make_loader(n=64, batch_size=8, shuffle=True)
    first_iter = iter(loader)
    first_chunk = [next(first_iter)[1]]
    second_pass = np.concatenate([y for _, y in loader])
    rest = [y for _, y in first_iter]
    first_pass = np.concatenate(first_chunk + rest)

    assert sorted(first_pass.tolist()) == sorted(second_pass.tolist()) == list(range(64))
    assert first_pass.tolist() != second_pass.tolist()
    for images, labels in loader:
        assert images[:, 0].tolist() == labels.tolist()

    orders = []
    for _ in range(2):
        np.random.seed(7)
        orders.append(np.concatenate([y for _, y in make_loader(n=32)]).tolist())
    assert orders[0] == orders[1]


def test_base_dataloader_hflip_and_value_range():
    images = np.random.rand(64, 3, 4, 4).astype(np.float32)
    batch, labels = next(
        iter(BaseDataloader(images, np.arange(64), batch_size=64, shuffle=False, hflip=True))
    )
    flipped = np.all(batch == images[..., ::-1], axis=(1, 2, 3))
    kept = np.all(batch == images, axis=(1, 2, 3))
    assert np.all(flipped | kept) and 10 < flipped.sum() < 54
    assert np.array_equal(labels, np.arange(64))

    scaled, _ = next(
        iter(
            BaseDataloader(
                np.array([[0.0], [0.5], [1.0]], dtype=np.float32),
                np.arange(3),
                3,
                shuffle=False,
                value_range=(-1.0, 1.0),
            )
        )
    )
    assert scaled[:, 0].tolist() == [-1.0, 0.0, 1.0]


def test_mnist_loader(tmp_path):
    for digit in range(3):
        (tmp_path / str(digit)).mkdir()
        for i in range(4):
            imsave(
                tmp_path / str(digit) / f"{i}.jpg",
                np.full((28, 28), digit * 100, dtype=np.uint8),
                check_contrast=False,
            )
    pattern = str(tmp_path / "*" / "*.jpg")

    loader = MNISTLoader(path=pattern, batch_size=4, flatten=False)
    assert len(loader) == 3
    for images, labels in loader:
        assert images.shape == (4, 1, 28, 28) and images.dtype == np.float32
        assert 0.0 <= images.min() and images.max() <= 1.0
        assert (
            np.round(images.mean(axis=(1, 2, 3)) * 255 / 100).astype(int).tolist()
            == labels.tolist()
        )

    flat_images, _ = next(iter(MNISTLoader(path=pattern, batch_size=5, flatten=True)))
    assert flat_images.shape == (5, 784)

    with pytest.raises(FileNotFoundError):
        MNISTLoader(path=str(tmp_path / "missing" / "*.jpg"))


def test_fashion_mnist_loader(tmp_path):
    images = np.random.randint(0, 256, size=(6, 28, 28), dtype=np.uint8)
    labels = np.arange(6, dtype=np.uint8)
    with open(tmp_path / "train-images-idx3-ubyte", "wb") as f:
        f.write(struct.pack(">IIII", 2051, 6, 28, 28) + images.tobytes())
    with open(tmp_path / "train-labels-idx1-ubyte", "wb") as f:
        f.write(struct.pack(">II", 2049, 6) + labels.tobytes())

    loader = FashionMNISTLoader(path=str(tmp_path), batch_size=4, shuffle=False)
    batch_images, batch_labels = next(iter(loader))
    assert len(loader) == 1 and batch_images.shape == (4, 1, 28, 28)
    assert np.allclose(batch_images[:, 0], images[:4] / 255.0)
    assert batch_labels.tolist() == [0, 1, 2, 3]


def test_cifar10_loader(tmp_path):
    data = np.random.randint(0, 256, size=(6, 3072), dtype=np.uint8)
    with open(tmp_path / "test_batch", "wb") as f:
        pickle.dump({b"data": data, b"labels": list(range(6))}, f)

    loader = CIFAR10Loader(path=str(tmp_path), batch_size=3, shuffle=False, train=False)
    batch_images, batch_labels = next(iter(loader))
    assert len(loader) == 2 and batch_images.shape == (3, 3, 32, 32)
    assert batch_images.dtype == np.float32
    assert np.allclose(batch_images, data[:3].reshape(3, 3, 32, 32) / 255.0)
    assert batch_labels.tolist() == [0, 1, 2]


def test_moons_loader_generates_reproducible_float32_batches():
    loader = MoonsLoader(n_samples=16, noise=0.05, steps_per_epoch=2)
    assert len(loader) == 2

    np.random.seed(0)
    first = [x for x, _ in loader]
    assert len(first) == 2 and first[0].shape == (16, 2) and first[0].dtype == np.float32

    np.random.seed(0)
    second = [x for x, _ in loader]
    assert np.allclose(first[0], second[0]) and np.allclose(first[1], second[1])
