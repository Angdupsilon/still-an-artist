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


def load(folders, grid: int, device="cpu"):
    """Latents (episodes, frames, tokens, dim) in half precision, and the true state, for one
    folder or several joined in order.

    Latents are copied in small pieces: on a Spark the GPU shares the CPU's memory, so
    loading a file whole before copying it would briefly need twice the space.
    """
    folders = [Path(f) for f in (folders if isinstance(folders, (list, tuple)) else [folders])]
    files = [load_latents(f, grid) for f in folders]
    latents = torch.empty((sum(map(len, files)), *files[0].shape[1:]),
                          dtype=torch.float16, device=device)
    row = 0
    for file in files:
        for i in range(0, len(file), 50):
            piece = torch.from_numpy(np.array(file[i:i + 50]))
            latents[row:row + len(piece)] = piece.to(device)
            row += len(piece)
    states = [np.load(f / "state.npz") for f in folders]
    state = {k: torch.from_numpy(np.concatenate([s[k] for s in states])).to(device)
             for k in states[0].files}
    return latents, state
