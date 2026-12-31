"""How much should the robot trust a new frame over what it expected to see?

    python scripts/tune_blend.py --data data/healthy --reader runs/reader.pt --world runs/step2/...pt

A frame's latent jitters. The world model's prediction does not, but it drifts. This follows the
held-out validation episodes of random movement with different blends of the two and reports how
far the reader is from the true pen. No drawing is involved.
"""

import argparse
import json
from pathlib import Path

import torch

from still_an_artist.data import Episodes, split
from still_an_artist.encoder import pick_device
from still_an_artist.guard import Guard
from still_an_artist.reader import load_reader
from still_an_artist.studio import blend
from still_an_artist.world_model import load_world_model

SLOW_CM = 0.4


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    Guard(cap_gb=2, min_free_gb=6, start_gb=10)
    device = pick_device()
    reader, saved = load_reader(args.reader, device)
    world = load_world_model(args.world, device)[0]
    data = Episodes(args.data, saved["grid"], device)
    e = torch.arange(len(data))[split(len(data))["val"]]
    seen = world.normalize(data.latents(e[:, None], torch.arange(data.steps)[None]))
    action, pen = data.state["action"][e], data.state["pen"][e]
    slow = pen.diff(dim=1).norm(dim=-1)[:, 1:] * 100 < SLOW_CM
    rows = []
    for trust in (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1):
        z, found = seen[:, :2], []
        for t in range(2, data.steps):
            z = blend(world, z, action[:, t - 2 : t], seen[:, t], trust)
            found.append(reader(world.restore(z[:, -1])))
        off = (torch.stack(found, 1) - pen[:, 2:]) * 100
        jump = off.diff(dim=1).norm(dim=-1)
        rows.append(dict(trust=trust, all=off.norm(dim=-1).mean().item(),
                         slow=off.norm(dim=-1)[slow].mean().item(),
                         jump_slow=jump[slow[:, 1:]].mean().item()))
        print("  ".join(f"{k} {v:.3f}" for k, v in rows[-1].items()), flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
