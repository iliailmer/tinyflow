import importlib.util
from pathlib import Path

import numpy as np
from skimage.io import imsave

import tinyflow.dataloader as dl

FID_PATH = Path(__file__).resolve().parent.parent / "scripts" / "fid.py"
_spec = importlib.util.spec_from_file_location("fid_script", FID_PATH)
assert _spec is not None and _spec.loader is not None
fid_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fid_script)


def test_load_real_mnist_returns_4d_uint8(tmp_path, monkeypatch):
    for digit in range(2):
        (tmp_path / str(digit)).mkdir()
        img = np.full((28, 28), digit * 120, dtype=np.uint8)
        imsave(tmp_path / str(digit) / "0.jpg", img, check_contrast=False)

    orig_loader = dl.MNISTLoader

    def patched_loader(**kwargs):
        return orig_loader(path=str(tmp_path / "*" / "*.jpg"), **kwargs)

    monkeypatch.setattr(dl, "MNISTLoader", patched_loader)
    images = fid_script.load_real("mnist", train=True)
    assert images.shape == (2, 1, 28, 28)
    assert images.dtype == np.uint8
