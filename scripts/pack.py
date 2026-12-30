"""Squeeze latents for a slow connection, and unpack them on the other side.

    python scripts/pack.py pack data/healthy            # writes data/healthy/latents4.pack.zst
    python scripts/pack.py unpack data/mac/healthy

Values are rounded to a tenth of a standard deviation, which adds an error of about 0.001 of
the variance. Rendering the same pose on two machines already differs by 0.1, so nothing is
lost. Storing the change between frames instead of the frames makes them compress well.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

STEP = 0.1  # standard deviations


def pack(folder: Path):
    x = np.load(folder / "latents4.npy", mmap_mode="r")
    some = x[::10].astype(np.float32)
    mean, scale = some.mean((0, 1)), some.std((0, 1)) * STEP
    raw = folder / "latents4.pack"
    with open(raw, "wb") as f:
        np.save(f, np.array(x.shape))
        np.save(f, np.stack([mean, scale]).astype(np.float32))
        for episode in x:
            q = np.clip(np.round((episode - mean) / scale), -127, 127).astype(np.int8)
            np.diff(q, axis=0, prepend=np.zeros_like(q[:1])).tofile(f)  # int8 wraps, and unwraps
    subprocess.run(["zstd", "-q", "-f", "-T0", "-9", "--rm", str(raw)], check=True)


def unpack(folder: Path):
    subprocess.run(["zstd", "-q", "-d", "-f", str(folder / "latents4.pack.zst")], check=True)
    raw = folder / "latents4.pack"
    with open(raw, "rb") as f:
        shape = tuple(np.load(f))
        mean, scale = np.load(f)
        out = np.lib.format.open_memmap(folder / "latents4.npy", "w+", np.float16, shape)
        for i in range(shape[0]):
            q = np.fromfile(f, np.int8, int(np.prod(shape[1:]))).reshape(shape[1:])
            out[i] = np.cumsum(q, axis=0, dtype=np.int8) * scale + mean
    out.flush()
    raw.unlink()


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](Path(sys.argv[2]))
