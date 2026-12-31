"""Lay out the drawings of every trained actor next to what was wanted.

    python scripts/plot_step3.py runs/step3/pictures --out results/step3.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/step3.png"))
    args = p.parse_args()
    scores = json.loads((args.folder / "scores.json").read_text())
    actors = [k for k in scores if k != "answer_key"]
    names = list(scores[actors[0]])
    half = lambda who, name, i: np.split(np.array(Image.open(args.folder / f"{who}_{name}.png")), 2, 1)[i]

    fig, axes = plt.subplots(len(actors) + 1, len(names), dpi=150, squeeze=False,
                             figsize=(2.3 * len(names), 2.45 * (len(actors) + 1)))
    for col, name in enumerate(names):
        for row, who in enumerate(["wanted", *actors]):
            ax = axes[row, col]
            ax.imshow(half(actors[0], name, 0) if row == 0 else half(who, name, 1))
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color("#e6e6e6")
            if row:
                ax.set_xlabel(f"ink {scores[who][name]['line']:.2f} cm off", fontsize=8, color="#666666")
            if col == 0:
                ax.set_ylabel("Wanted" if row == 0 else f"Actor {row}", fontsize=10, color="#191919")
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")


if __name__ == "__main__":
    main()
