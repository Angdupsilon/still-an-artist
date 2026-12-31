"""Move randomly, film it, and encode every frame.

    python scripts/collect.py --out data/healthy --episodes 400
    python scripts/collect.py --out data/healthy_more --episodes 3000 --seed 1 --latents-only
    python scripts/collect.py --out data/healthy_sheet --episodes 3000 --seed 2 --near-sheet \\
        --latents-only
    python scripts/collect.py --out data/jam1.68/minutes --jam 1.68 --from-home \\
        --episodes 3 --steps 640 --latents-only

Writes images.npy, patches.npy (all 256 DINOv2 patches, float16), latents4.npy (shrunk to
4 x 4) and state.npz. Only the latents are model inputs; state.npz holds the simulator's
truth, for labels and scoring. --latents-only skips the two big files.

On a shared machine, run it through scripts/patiently.sh: it saves after every round, steps
aside when memory runs low, and continues from the last finished round.
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from still_an_artist.babble import rollout
from still_an_artist.guard import Guard, LowMemory
from still_an_artist.sim import ARM_JOINTS, AROUND_SHEET, HOME, WORKSPACE, Arm, Camera

ROUND = 25  # episodes

_arm = None


def _start(camera, jam, joint):
    global _arm
    _arm = Arm(camera, jam=jam, joint=joint)


def _run(job):
    return rollout(_arm, *job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fovy", type=float, default=Camera.fovy, help="smaller zooms in")
    p.add_argument("--jam", type=float, help="lock a joint at this angle (rad)")
    p.add_argument("--joint", default="Elbow", choices=ARM_JOINTS, help="which joint --jam locks")
    p.add_argument("--from-home", action="store_true",
                   help="start where drawings start, not at a random pose")
    p.add_argument("--near-sheet", action="store_true",
                   help="head only for poses that put the pen near the drawing sheet")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--latents-only", action="store_true", help="don't keep images or patches")
    p.add_argument("--cap-gb", type=float, default=2, help="most GPU memory torch may use")
    p.add_argument("--min-free-gb", type=float, default=6,
                   help="quit if the whole machine has less than this left")
    args = p.parse_args()

    # Import late: the render workers don't need torch.
    import torch

    from still_an_artist.encoder import MODEL, Encoder, shrink

    guard = Guard(args.cap_gb, args.min_free_gb)
    encoder = Encoder()
    camera = Camera(fovy=args.fovy)
    rounds = args.out / "rounds"  # the state of each finished round, until all are done
    rounds.mkdir(parents=True, exist_ok=True)
    finished = len(list(rounds.glob("*.npz")))

    def array(name, dtype, *frame):
        shape = (args.episodes, args.steps + 1, *frame)
        mode = "r+" if finished else "w+"
        return np.lib.format.open_memmap(args.out / f"{name}.npy", mode, dtype, shape)

    latents = array("latents4", np.float16, 16, encoder.dim)
    if not args.latents_only:
        images = array("images", np.uint8, 224, 224, 3)
        patches = array("patches", np.float16, 256, encoder.dim)

    began = time.time()
    start = HOME if args.from_home else None
    box = AROUND_SHEET if args.near_sheet else WORKSPACE
    jobs = [(args.seed * 1_000_000 + i, args.steps, start, box) for i in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers, _start, (camera, args.jam, args.joint)) as pool:
        # In rounds, so rendered frames can't pile up in memory faster than they're encoded.
        for first in range(finished * ROUND, len(jobs), ROUND):
            state = {}
            for i, episode in enumerate(pool.imap(_run, jobs[first : first + ROUND]), first):
                guard.check()
                frames = episode.pop("image")
                full = torch.cat([encoder.patches(x) for x in np.array_split(frames, -(-len(frames) // 64))])
                latents[i] = shrink(full, 4).half().cpu()
                if not args.latents_only:
                    images[i], patches[i] = frames, full.half().cpu()
                for k, v in episode.items():
                    state.setdefault(k, []).append(v)
            latents.flush()
            np.savez(rounds / f"{first // ROUND:05d}.npz", **{k: np.stack(v) for k, v in state.items()})
            done = min(first + ROUND, len(jobs))
            if done == len(jobs) or done % (10 * ROUND) == 0:
                print(f"{done}/{len(jobs)} episodes, {time.time() - began:.0f} s", flush=True)

    parts = [np.load(f) for f in sorted(rounds.glob("*.npz"))]
    np.savez(args.out / "state.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0].files})
    shutil.rmtree(rounds)

    meta = dict(encoder=MODEL, camera=dataclasses.asdict(camera), seed=args.seed, jam=args.jam,
                joint=args.joint, near_sheet=args.near_sheet)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    try:
        main()
    except LowMemory as reason:
        print(f"stopped: {reason}. It will continue when run again.", flush=True)
        sys.exit(75)
