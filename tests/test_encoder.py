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


def test_episodes_joins_folders_in_order(tmp_path):
    from still_an_artist.data import Episodes

    for name, episodes in (("a", 3), ("b", 2)):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "latents4.npy", np.random.rand(episodes, 5, 16, 8).astype("f2"))
        np.savez(tmp_path / name / "state.npz", pen=np.random.rand(episodes, 5, 3))
    data = Episodes([tmp_path / "a", tmp_path / "b"], 4)
    a, b = (np.load(tmp_path / k / "latents4.npy") for k in "ab")
    assert len(data) == 5 and data.state["pen"].shape == (5, 5, 3)
    got = data.latents(np.array([[2], [4], [0]]), np.array([[1, 3]])).numpy()
    assert np.array_equal(got, np.stack([a[2, [1, 3]], b[1, [1, 3]], a[0, [1, 3]]]))


def test_windows_line_up_frames_actions_and_pen(tmp_path):
    import importlib.util
    from pathlib import Path

    from still_an_artist.data import Episodes

    # Every array holds its own frame number, so any slip in the indexing shows.
    t = np.arange(12)
    np.save(tmp_path / "latents4.npy", np.broadcast_to(t[None, :, None, None], (2, 12, 16, 3)).astype("f2"))
    np.savez(tmp_path / "state.npz", pen=np.tile(t[None, :, None], (2, 1, 3)),
             action=np.tile(t[None, :-1, None], (2, 1, 6)))
    path = Path(__file__).parent.parent / "scripts" / "train_world.py"
    spec = importlib.util.spec_from_file_location("train_world", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    windows = module.Windows(Episodes(tmp_path, 4), [0, 1], past=2, horizon=3)
    assert windows.starts()[:, 1].min() == 1 and windows.starts()[:, 1].max() == 8
    frames, action, pen = windows.cut(torch.tensor([[1, 5]]))
    assert frames[0, :, 0, 0].tolist() == [4, 5, 6, 7, 8]  # two past, three future
    assert action[0, :, 0].tolist() == [4, 5, 6, 7]  # each one leads to the next frame
    assert pen[0, :, 0].tolist() == [5, 6, 7, 8]  # now, then the future
