"""Step 1 (see): can a small network find the pen in the shrunken DINOv2 frame?

    python scripts/train_reader.py --data data/healthy --out runs/step1

Trains at several dataset sizes and grid sizes, and scores each reader on whole episodes
it never saw. Neighbouring frames are nearly identical, so splitting by frame would leak.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from still_an_artist.encoder import load_latents, pick_device
from still_an_artist.reader import error_cm, fit, fit_ridge
from still_an_artist.sim import Camera, in_workspace

GATE_CM = 1.0


def load(folder: Path, grid: int, device: str):
    state = np.load(folder / "state.npz")
    latent = torch.from_numpy(load_latents(folder, grid)).to(device).float()
    return latent, torch.from_numpy(state["pen"]).to(device), state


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
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grids", type=int, nargs="+", default=[4])
    p.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 3000, 10000, 0],
                   help="training images; 0 means all of them")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--no-linear", action="store_true",
                   help="skip the linear baseline, which needs a lot of memory at 8x8")
    p.add_argument("--gpu-fraction", type=float, default=0.08)
    args = p.parse_args()

    device = pick_device()
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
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
        latent, pen, state = load(args.data, grid, device)
        episodes = len(latent)
        n_test, n_val = max(1, episodes * 15 // 100), max(1, episodes * 10 // 100)
        cut = episodes - n_test - n_val
        flat = lambda x: x.flatten(0, 1)
        train = flat(latent[:cut]), flat(pen[:cut])
        val = flat(latent[cut:cut + n_val]), flat(pen[cut:cut + n_val])
        test = flat(latent[-n_test:]), flat(pen[-n_test:])
        inside = torch.from_numpy(in_workspace(state["pen"][-n_test:]).ravel()).to(device)
        elbow = state["qpos"][-n_test:, :, 2].ravel()
        print(f"grid {grid}x{grid}: {cut}/{n_val}/{n_test} train/val/test episodes, "
              f"{len(train[0])} training images", flush=True)

        guess = score((train[1].mean(0) - test[1]) * 100, inside, back)
        record(dict(grid=grid, images=0, model="always guess the average", **guess))
        for size in args.sizes:
            size = min(size or len(train[0]), len(train[0]))
            for seed in range(args.seeds):
                pick = np.random.default_rng(seed).permutation(len(train[0]))[:size]
                pick = torch.from_numpy(pick).to(device)
                subset = train[0][pick], train[1][pick]
                if seed == 0 and not args.no_linear:
                    ridge = fit_ridge(subset, val)
                    err = (ridge(test[0]) - test[1]) * 100
                    record(dict(grid=grid, images=size, model="linear", seed=seed,
                                **score(err, inside, back)))
                reader = fit(subset, val, steps=args.steps, seed=seed)
                err = error_cm(reader, *test)
                row = dict(grid=grid, images=size, model="reader", seed=seed,
                           **score(err, inside, back))
                # The reader stays frozen after the jam, so it must already work there.
                for angle in (0.74, 1.68):
                    near = torch.from_numpy(np.abs(elbow - angle) < 0.15).to(device) & inside
                    row[f"mean_elbow_{angle}"] = err[near].norm(dim=-1).mean().item()
                record(row)
                torch.save(dict(config=reader.config, state=reader.state_dict(), grid=grid,
                                images=size, seed=seed, meta=meta, row=row),
                           args.out / f"reader_g{grid}_n{size}_s{seed}.pt")
        del latent, train, val, test
    best = min((r for r in rows if r["model"] == "reader"), key=lambda r: r["mean"])
    print(f"best: {best['mean']:.2f} cm mean ({'PASS' if best['mean'] <= GATE_CM else 'FAIL'} "
          f"at {GATE_CM} cm), {best['grid']}x{best['grid']}, {best['images']} images")


if __name__ == "__main__":
    main()
