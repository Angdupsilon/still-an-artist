"""Move randomly, film it, and encode every frame.

    python scripts/collect.py --out data/healthy --episodes 400
    python scripts/collect.py --out data/healthy_more --episodes 3000 --seed 1 --latents-only

Writes images.npy, patches.npy (all 256 DINOv2 patches, float16), latents4.npy (shrunk to
4 x 4) and state.npz. Only the latents are model inputs; state.npz holds the simulator's
truth, for labels and scoring. --latents-only skips the two big files.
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

ROUND = 60  # episodes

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
    p.add_argument("--latents-only", action="store_true", help="don't keep images or patches")
    p.add_argument("--gpu-fraction", type=float, default=0.08, help="memory cap on CUDA")
    args = p.parse_args()

    # Import late: the render workers don't need torch.
    import torch

    from still_an_artist.encoder import MODEL, Encoder, shrink

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    encoder = Encoder()
    camera = Camera(fovy=args.fovy)
    args.out.mkdir(parents=True, exist_ok=True)

    def create(name, dtype, *frame):
        shape = (args.episodes, args.steps + 1, *frame)
        return np.lib.format.open_memmap(args.out / f"{name}.npy", "w+", dtype, shape)

    latents = create("latents4", np.float16, 16, encoder.dim)
    if not args.latents_only:
        images = create("images", np.uint8, 224, 224, 3)
        patches = create("patches", np.float16, 256, encoder.dim)

    began, state = time.time(), {}
    jobs = [(args.seed * 1_000_000 + i, args.steps) for i in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers, _start, (camera,)) as pool:
        # In rounds, so rendered frames can't pile up in memory faster than they're encoded.
        for first in range(0, len(jobs), ROUND):
            for i, episode in enumerate(pool.imap(_run, jobs[first : first + ROUND]), first):
                frames = episode.pop("image")
                full = torch.cat([encoder.patches(x) for x in np.array_split(frames, 2)])
                latents[i] = shrink(full, 4).half().cpu()
                if not args.latents_only:
                    images[i], patches[i] = frames, full.half().cpu()
                for k, v in episode.items():
                    state.setdefault(k, []).append(v)
            done = min(first + ROUND, len(jobs))
            if done == len(jobs) or done % (10 * ROUND) == 0:
                print(f"{done}/{len(jobs)} episodes, {time.time() - began:.0f} s", flush=True)
    np.savez(args.out / "state.npz", **{k: np.stack(v) for k, v in state.items()})

    meta = dict(encoder=MODEL, camera=dataclasses.asdict(camera), seed=args.seed)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
