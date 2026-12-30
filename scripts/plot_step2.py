"""Chart how far ahead each world model can dream.

    python scripts/plot_step2.py runs/step2/change_*.json runs/step2/next_*.json --out results/step2.png
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {  # name: (colour, line style, label)
    "change": ("#257de0", "-", "Predicts the change"),
    "next": ("#f47230", "-", "Predicts the next latent"),
    "copy": (MUTED, "--", "Copies the current latent"),
    "real": (MUTED, ":", "Reader on real frames"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+")
    p.add_argument("--part", default="all", choices=["all", "slow"])
    p.add_argument("--out", type=Path, default=Path("results/step2.png"))
    args = p.parse_args()

    lines = defaultdict(list)
    for path in args.results:
        run = json.loads(path.read_text())
        lines[run["predict"]].append(run["test"][args.part]["model"])
        for name in ("copy", "real"):
            lines[name].append(run["test"][args.part][name])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    for ax, key, title in (
        (axes[0], "pen_cm", "Distance from the true pen (cm)"),
        (axes[1], "mse", "Latent error (1 = always guessing the average)"),
    ):
        ends = []
        for name, (color, dash, label) in STYLE.items():
            if name not in lines or (key == "mse" and name == "real"):
                continue
            y = np.mean([r[key] for r in lines[name]], axis=0)
            ax.plot(range(1, len(y) + 1), y, dash, color=color, lw=2, label=label)
            ends.append([y[-1], y[-1]])
        ax.set_ylim(0, max(e[0] for e in ends) * 1.12)
        # Name each line's last value, nudged apart where they would overlap.
        gap = ax.get_ylim()[1] * 0.055
        ends.sort()
        for low, high in zip(ends, ends[1:]):
            high[1] = max(high[1], low[1] + gap)
        for value, at in ends:
            ax.annotate(f"{value:.2f}", (10.2, at), va="center", color=INK, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Steps dreamed ahead (0.1 s each)", color=MUTED, fontsize=9)
        ax.set_xlim(1, 11), ax.set_xticks(range(1, 11))
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")


if __name__ == "__main__":
    main()
