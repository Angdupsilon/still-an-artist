"""The frozen ViT: DINOv2 turns a frame into 256 patches, averaged down to a small grid."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

MODEL = "facebook/dinov2-small"
GRID = 16  # 224 px / 14 px patches

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Encoder:
    def __init__(self, name: str = MODEL, device: str | None = None):
        self.device = device or pick_device()
        self.vit = AutoModel.from_pretrained(name).to(self.device).eval()
        self.vit.requires_grad_(False)
        self.dim = self.vit.config.hidden_size

    @torch.inference_mode()
    def patches(self, images: np.ndarray) -> torch.Tensor:
        """(N, 224, 224, 3) uint8 -> (N, 256, dim) patch features."""
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255
        x = (x - _MEAN.to(x.device)) / _STD.to(x.device)
        return self.vit(pixel_values=x).last_hidden_state[:, 1:]  # drop the CLS token


def shrink(patches: torch.Tensor, grid: int) -> torch.Tensor:
    """Average (N, 256, dim) patches down to (N, grid * grid, dim)."""
    n, _, dim = patches.shape
    x = patches.transpose(1, 2).reshape(n, dim, GRID, GRID)
    return F.adaptive_avg_pool2d(x, grid).flatten(2).transpose(1, 2)


def load_latents(folder: Path, grid: int) -> np.ndarray:
    """(episodes, frames, grid * grid, dim) float16, shrunk from patches.npy once and cached."""
    cache = Path(folder) / f"latents{grid}.npy"
    if not cache.exists():
        patches = np.load(Path(folder) / "patches.npy", mmap_mode="r")
        small = [
            shrink(torch.from_numpy(np.array(episode)).float(), grid).half().numpy()
            for episode in patches
        ]
        np.save(cache, np.stack(small))
    return np.load(cache, mmap_mode="r")
