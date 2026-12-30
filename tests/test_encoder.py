import numpy as np
import torch

from still_an_artist.encoder import load_latents, shrink


def test_shrink_averages_neighbouring_patches():
    patches = torch.arange(256.0).reshape(1, 256, 1)
    out = shrink(patches, 4)
    assert out.shape == (1, 16, 1)
    assert out[0, 0, 0] == patches[0].reshape(16, 16)[:4, :4].mean()  # top left block
    assert out[0, 3, 0] == patches[0].reshape(16, 16)[:4, 12:].mean()  # top right


def test_latents_are_cached(tmp_path):
    np.save(tmp_path / "patches.npy", np.random.rand(2, 3, 256, 8).astype(np.float16))
    first = load_latents(tmp_path, 8)
    assert first.shape == (2, 3, 64, 8)
    (tmp_path / "patches.npy").unlink()
    assert np.array_equal(first, load_latents(tmp_path, 8))
