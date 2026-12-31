"""The world model's update after a jam, on a toy body where one action stops working."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from adapt_world import adapt  # noqa: E402
from train_world import Windows  # noqa: E402

from still_an_artist.data import Episodes  # noqa: E402
from still_an_artist.guard import LowMemory  # noqa: E402
from still_an_artist.world_model import WorldModel  # noqa: E402


def body(folder, works, seed=0, steps=300):
    """Latents that move with the actions; `works` scales what each action does."""
    rng = np.random.default_rng(seed)
    action = rng.normal(0, 1, (2, steps, 6)).astype(np.float32)
    push = np.random.default_rng(9).normal(0, 0.3, (6, 2 * 8))
    z = [np.zeros((2, 16))]
    for t in range(steps):
        z.append(0.8 * z[-1] + (action[:, t] * works) @ push)
    z = np.stack(z, 1).reshape(2, steps + 1, 2, 8)
    folder.mkdir()
    np.save(folder / "latents4.npy", z.astype(np.float16))
    np.savez(folder / "state.npz", action=action, pen=np.zeros((2, steps + 1, 3), np.float32))
    return Episodes(folder, 4)


def error(model, windows):
    frames, actions, _ = windows.cut(windows.starts(7))
    with torch.no_grad():
        dream = model.eval().dream(model.normalize(frames)[:, :2], actions)
    return float((dream - model.normalize(frames)[:, 2:]).square().mean())


@pytest.mark.parametrize("learn", ["actions", "all"])
def test_update_learns_the_jam_and_continues_after_low_memory(tmp_path, learn):
    torch.manual_seed(0)
    model = WorldModel(tokens=2, dim=8, width=32, layers=1, heads=2, dropout=0)
    healthy = Windows(body(tmp_path / "a", np.ones(6)), [0], 2, 5)
    jam = np.array([1, 1, 0, 1, 1, 1])
    minute = Windows(body(tmp_path / "b", jam, 1), [0], 2, 5)
    other = Windows(body(tmp_path / "c", jam, 2), [0, 1], 2, 5)
    adapt(model, healthy, 300, 64, 3e-3, learn="all")
    before, scale = error(model, other), model.scale.clone()

    class Busy:
        calls = 0

        def check(self):
            self.calls += 1
            if self.calls == 100:
                raise LowMemory

    resume = tmp_path / "x.resume"
    with pytest.raises(LowMemory):
        adapt(model, minute, 200, 64, 3e-3, guard=Busy(), resume_at=resume, learn=learn)
    fresh = WorldModel(**model.config)
    adapt(fresh, minute, 200, 64, 3e-3, resume_at=resume, learn=learn)
    assert error(fresh, other) < 0.5 * before
    assert torch.equal(fresh.scale, scale)
    kept = [torch.equal(a, b) for (name, a), b in zip(fresh.named_parameters(), model.parameters())
            if not name.startswith("embed_action")]
    assert all(kept) == (learn == "actions")
