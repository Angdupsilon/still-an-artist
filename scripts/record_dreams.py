"""Save a few real dreams for the video: the same starting moments and the same lines, dreamed by the
actor before and after it practised with the updated world model.

    python scripts/record_dreams.py --data data/jamPitch-1.4/minutes --only 2 \\
        --reader runs/sharper/reader.pt --world runs/sharper/step4/jamPitch-1.4/world2.pt \\
        --actor runs/sharper/step3/s2.pt runs/sharper/step4/jamPitch-1.4/new2.pt --out runs/film/dreams.npz
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from still_an_artist.actor import AHEAD, load_actor
from still_an_artist.data import Episodes
from still_an_artist.dream import Dreamer, random_lines
from still_an_artist.encoder import pick_device
from still_an_artist.guard import Guard
from still_an_artist.reader import load_reader
from still_an_artist.world_model import load_world_model
from train_actor import Starts, jaw_goals


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--only", type=int, required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--actor", type=Path, nargs=2, required=True, help="before and after practice")
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    Guard(cap_gb=2, min_free_gb=6)
    device = pick_device()
    reader, saved = load_reader(args.reader, device)
    dreamer = Dreamer(load_world_model(args.world, device)[0], reader)
    data = Episodes([args.data], saved["grid"], device)
    horizon = dreamer.rules.horizon
    starts = Starts(data, [args.only], dreamer.world.past, horizon)
    torch.manual_seed(0)
    latents, last, command = starts.draw(args.count, torch.Generator().manual_seed(0))
    z = dreamer.world.normalize(latents)
    dots = random_lines(dreamer.read(z[:, -1]), horizon + AHEAD)
    jaw = jaw_goals(command[:, 5], horizon)
    out = dict(dots=dots[:, :horizon])
    for when, path in zip(("before", "after"), args.actor):
        seen, _, gaps = dreamer.dream(load_actor(path, device)[0], z, last, command, dots, jaw)
        out[when] = torch.stack([s[1][:, -1] for s in seen], 1)  # the pen at each moment
        print(when, "distance from the dot at each step (cm):", [round(g, 2) for g in gaps.mean(0).tolist()])
    minute = {k: data.state[k][args.only] for k in ("qpos", "pen")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: v.cpu().numpy() for k, v in (out | minute).items()})


if __name__ == "__main__":
    main()
