"""Move randomly, film it, and encode every frame.

    python scripts/collect.py --out data/healthy --episodes 240 --steps 100

Writes images.npy, patches.npy (all 256 DINOv2 patches, float16) and state.npz. Only the
patches are model inputs; state.npz holds the simulator's truth, for labels and scoring.
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from still_an_artist.babble import rollout
from still_an_artist.sim import Arm, Camera

_arm = None


def _start(camera):
    global _arm
    _arm = Arm(camera)


def _run(job):
    return rollout(_arm, *job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fovy", type=float, default=Camera.fovy, help="smaller zooms in")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--gpu-fraction", type=float, default=0.08, help="memory cap on CUDA")
    args = p.parse_args()

    camera = Camera(fovy=args.fovy)
    args.out.mkdir(parents=True, exist_ok=True)
    shape = (args.episodes, args.steps + 1)
    images = np.lib.format.open_memmap(
        args.out / "images.npy", "w+", np.uint8, (*shape, 224, 224, 3)
    )

    start = time.time()
    jobs = [(args.seed * 1_000_000 + i, args.steps) for i in range(args.episodes)]
    state = {}
    with mp.get_context("spawn").Pool(args.workers, _start, (camera,)) as pool:
        for i, episode in enumerate(pool.imap(_run, jobs)):
            images[i] = episode.pop("image")
            for k, v in episode.items():
                state.setdefault(k, []).append(v)
    images.flush()
    np.savez(args.out / "state.npz", **{k: np.stack(v) for k, v in state.items()})
    print(f"rendered {np.prod(shape)} frames in {time.time() - start:.0f} s", flush=True)

    # Import late: the render workers don't need torch.
    import torch

    from still_an_artist.encoder import MODEL, Encoder

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    encoder = Encoder()
    patches = np.lib.format.open_memmap(
        args.out / "patches.npy", "w+", np.float16, (*shape, 256, encoder.dim)
    )
    start = time.time()
    frames, out = images.reshape(-1, 224, 224, 3), patches.reshape(-1, 256, encoder.dim)
    for i in range(0, len(frames), args.batch):
        out[i : i + args.batch] = encoder.patches(frames[i : i + args.batch]).half().cpu()
    patches.flush()
    print(f"encoded on {encoder.device} in {time.time() - start:.0f} s", flush=True)

    meta = dict(encoder=MODEL, camera=dataclasses.asdict(camera), seed=args.seed)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
