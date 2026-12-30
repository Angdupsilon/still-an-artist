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


def test_folders_join_in_order(tmp_path):
    from still_an_artist.data import load

    for name, episodes in (("a", 3), ("b", 2)):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "latents4.npy", np.random.rand(episodes, 5, 16, 8).astype("f2"))
        np.savez(tmp_path / name / "state.npz", pen=np.random.rand(episodes, 5, 3))
    latents, state = load([tmp_path / "a", tmp_path / "b"], 4)
    assert latents.shape == (5, 5, 16, 8) and state["pen"].shape == (5, 5, 3)
    assert np.array_equal(latents[3:].numpy(), np.load(tmp_path / "b" / "latents4.npy"))
