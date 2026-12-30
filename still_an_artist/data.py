"""Loading collected movement, with one split shared by every model."""

from pathlib import Path

import numpy as np
import torch

from .encoder import load_latents


def split(episodes: int) -> dict:
    """Whole episodes only: neighbouring frames are too alike to split by frame."""
    test, val = max(1, episodes * 15 // 100), max(1, episodes * 10 // 100)
    cut = episodes - test - val
    return dict(train=slice(0, cut), val=slice(cut, cut + val), test=slice(cut + val, episodes))


def load(folder, grid: int, device="cpu"):
    """Latents (episodes, frames, tokens, dim) in half precision, and the true state."""
    state = np.load(Path(folder) / "state.npz")
    state = {k: torch.from_numpy(state[k]).to(device) for k in state.files}
    return torch.from_numpy(load_latents(Path(folder), grid)).to(device), state
