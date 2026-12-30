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


class Episodes:
    """Movement from one folder, or several joined in order.

    Latents stay in memory-mapped files and only the frames asked for go to the device. The
    system can take that memory back at any time, which matters on a shared machine.
    """

    def __init__(self, folders, grid: int, device="cpu"):
        folders = [Path(f) for f in (folders if isinstance(folders, (list, tuple)) else [folders])]
        self.files = [load_latents(f, grid) for f in folders]
        self.first = np.cumsum([0] + [len(f) for f in self.files])  # each file's first episode
        self.steps, self.tokens, self.dim = self.files[0].shape[1:]
        self.device = device
        states = [np.load(f / "state.npz") for f in folders]
        self.state = {k: torch.from_numpy(np.concatenate([s[k] for s in states])).to(device)
                      for k in states[0].files}

    def __len__(self):
        return int(self.first[-1])

    def latents(self, episode, frame) -> torch.Tensor:
        """Half-precision latents at matching arrays of episode and frame numbers."""
        episode, frame = np.broadcast_arrays(np.asarray(episode), np.asarray(frame))
        out = np.empty((*episode.shape, self.tokens, self.dim), np.float16)
        which = np.searchsorted(self.first, episode, side="right") - 1
        for i in np.unique(which):
            here = which == i
            out[here] = self.files[i][episode[here] - self.first[i], frame[here]]
        return torch.from_numpy(out).to(self.device)
