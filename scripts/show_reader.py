"""Overlay the reader's guess on frames it never trained on.

    python scripts/show_reader.py --data data/healthy --reader runs/step1/reader_g4_n30300_s0.pt

Green ring: the true pen position. Red cross: where the reader thinks it is.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from still_an_artist.encoder import load_latents
from still_an_artist.reader import load_reader
from still_an_artist.sim import Camera, in_workspace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/reader_overlay.png"))
    p.add_argument("--columns", type=int, default=6)
    p.add_argument("--rows", type=int, default=3)
    args = p.parse_args()

    reader, saved = load_reader(args.reader)
    camera = Camera(**saved["meta"]["camera"])
    images = np.load(args.data / "images.npy", mmap_mode="r")
    pen = np.load(args.data / "state.npz")["pen"]
    latents = load_latents(args.data, saved["grid"])

    # Same split as train_reader.py: the last 15% of episodes are the test set.
    first = len(pen) - max(1, len(pen) * 15 // 100)
    rng = np.random.default_rng(0)
    tiles = []
    while len(tiles) < args.columns * args.rows:
        e, t = rng.integers(first, len(pen)), rng.integers(pen.shape[1])
        if not in_workspace(pen[e, t]):
            continue
        with torch.no_grad():
            guess = reader(torch.from_numpy(latents[e, t]).float()[None])[0].numpy()
        tile = cv2.resize(np.array(images[e, t]), (448, 448), interpolation=cv2.INTER_CUBIC)
        true_px, guess_px = ((camera.project(x) * 448).round().astype(int) for x in (pen[e, t], guess))
        cv2.circle(tile, true_px, 11, (0, 170, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(tile, guess_px, (230, 0, 0), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        off = np.linalg.norm(guess - pen[e, t]) * 100
        cv2.putText(tile, f"{off:.1f} cm", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[r * args.columns:][: args.columns]) for r in range(args.rows)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet[..., ::-1])


if __name__ == "__main__":
    main()
