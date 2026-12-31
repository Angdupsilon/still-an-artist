"""Step 1 (see): can a small network find the pen in the shrunken DINOv2 frame?

    python scripts/train_reader.py --data data/healthy --out runs/step1

Trains at several dataset sizes and grid sizes, and scores each reader on whole episodes
it never saw. Neighbouring frames are nearly identical, so splitting by frame would leak.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from still_an_artist.data import Episodes, split
from still_an_artist.encoder import load_latents, pick_device
from still_an_artist.guard import Guard, LowMemory
from still_an_artist.reader import error_cm, fit, fit_ridge
from still_an_artist.sim import SHEET, Camera, in_workspace

GATE_CM = 1.0
ON_SHEET = SHEET + np.array([[-0.02, -0.10, -0.10], [0.02, 0.10, 0.10]])  # where drawing happens


def score(err: torch.Tensor, inside, back) -> dict:
    """err: (N, 3) in cm. `back` is the camera's viewing axis."""
    err = err[inside]
    depth = err @ back
    across = (err - depth[:, None] * back).norm(dim=-1)
    dist = err.norm(dim=-1)
    return dict(
        mean=dist.mean().item(), median=dist.median().item(),
        p95=dist.quantile(0.95).item(), depth=depth.abs().mean().item(),
        across=across.mean().item(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--more", type=Path, nargs="*", default=[],
                   help="extra folders used only for training")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grids", type=int, nargs="+", default=[4])
    p.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 3000, 10000, 0],
                   help="training images; 0 means all of them")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--hidden", type=int, default=512, help="width of the reader")
    p.add_argument("--no-linear", action="store_true",
                   help="skip the linear baseline, which needs a lot of memory at 8x8")
    p.add_argument("--cap-gb", type=float, default=4, help="most GPU memory we may use")
    p.add_argument("--min-free-gb", type=float, default=6)
    args = p.parse_args()

    device = pick_device()
    guard = Guard(args.cap_gb, args.min_free_gb)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.data / "meta.json").read_text())
    back = torch.tensor(Camera(**meta["camera"]).frame()[2], dtype=torch.float32, device=device)

    rows = []

    def record(row):
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        (args.out / "results.json").write_text(
            json.dumps(dict(gate_cm=GATE_CM, rows=rows), indent=2)
        )

    for grid in args.grids:
        data = Episodes([args.data, *args.more], grid)  # joined off the GPU, to stay under the cap
        # Test and validation episodes always come from --data; extra folders only train.
        episodes = len(load_latents(args.data, grid))
        parts = {k: np.arange(s.start, s.stop) for k, s in split(episodes).items()}

        def take(which, stride=1):
            e, t = which[:, None], np.arange(0, data.steps, stride)[None]
            pen, elbow = data.state["pen"][which][:, ::stride], data.state["qpos"][which][:, ::stride, 2]
            return [data.latents(e, t).flatten(0, 1), pen.flatten(0, 1), elbow.flatten()]

        *train, _ = take(parts["train"])
        if args.more:  # neighbouring frames are nearly the same, so every fourth will do
            more = take(np.arange(episodes, len(data)), stride=4)
            train = [torch.cat(pair) for pair in zip(train, more)]
        latent, pen = (x.to(device) for x in train)
        train = torch.arange(len(latent), device=device)
        val = [x.to(device) for x in take(parts["val"])[:2]]
        *test, elbow = (x.to(device) for x in take(parts["test"]))
        inside = torch.from_numpy(in_workspace(test[1].cpu())).to(device)
        on_sheet = torch.from_numpy(in_workspace(test[1].cpu(), ON_SHEET)).to(device)
        print(f"grid {grid}x{grid}: {len(train)} training images, "
              f"{len(test[0])} held-out test images", flush=True)

        guess = score((pen[train].mean(0) - test[1]) * 100, inside, back)
        record(dict(grid=grid, images=0, model="always guess the average", **guess))
        for size in args.sizes:
            size = min(size or len(train), len(train))
            for seed in range(args.seeds):
                guard.check()
                pick = np.random.default_rng(seed).permutation(len(train))[:size]
                pick = train[torch.from_numpy(pick).to(device)]
                if seed == 0 and not args.no_linear:
                    ridge = fit_ridge((latent[pick], pen[pick]), val)
                    err = (ridge(test[0]) - test[1]) * 100
                    record(dict(grid=grid, images=size, model="linear", seed=seed,
                                **score(err, inside, back)))
                reader = fit(latent, pen, pick, val, steps=args.steps, seed=seed, hidden=args.hidden)
                err = error_cm(reader, *test)
                row = dict(grid=grid, images=size, model="reader", seed=seed,
                           **score(err, inside, back))
                row["mean_on_sheet"] = err[on_sheet].norm(dim=-1).mean().item()
                # The reader stays frozen after the jam, so it must already work there.
                for angle in (0.74, 1.68):
                    near = ((elbow - angle).abs() < 0.15) & inside
                    row[f"mean_elbow_{angle}"] = err[near].norm(dim=-1).mean().item()
                record(row)
                torch.save(dict(config=reader.config, state=reader.state_dict(), grid=grid,
                                images=size, seed=seed, meta=meta, row=row),
                           args.out / f"reader_g{grid}_n{size}_s{seed}.pt")
        del latent, val, test, data
    best = min((r for r in rows if r["model"] == "reader"), key=lambda r: r["mean"])
    print(f"best: {best['mean']:.2f} cm mean ({'PASS' if best['mean'] <= GATE_CM else 'FAIL'} "
          f"at {GATE_CM} cm), {best['grid']}x{best['grid']}, {best['images']} images")


if __name__ == "__main__":
    try:
        main()
    except LowMemory as reason:
        print(f"stopped: {reason}", flush=True)
        sys.exit(75)
