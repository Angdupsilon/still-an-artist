"""What the healthy actors draw with each joint locked at its worst angle that a perfect
controller could still draw with. The intended lines are grey.

    python scripts/plot_joints.py runs --out results/step4_joints.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from still_an_artist.studio import SHEET

ROWS = [("Not jammed", "step3/pictures"), ("Wrist roll\nstuck at -1.2", "step4/joints/Wrist_Roll_-1.2"),
        ("Wrist bend\nstuck at 1.4", "step4/joints/Wrist_Pitch_1.4"),
        ("Elbow\nstuck at 0.74", "step4/jam0.74/pictures/jammed"),
        ("Shoulder\nstuck at -1.4", "step4/joints/Pitch_-1.4")]
VIEWS = [("fish", 1), ("heart", 1), ("house", 1), ("smiley", 1), ("smiley", 0)]  # 1: front, 0: side


def strokes(ax, points, on, **style):
    points = np.where(on[:, None], points, np.nan)
    ax.plot(points[:, 0], points[:, 1], solid_capstyle="round", **style)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("--actor", default="s0")
    p.add_argument("--out", type=Path, default=Path("results/step4_joints.png"))
    args = p.parse_args()
    fig, axes = plt.subplots(len(ROWS), len(VIEWS), figsize=(11, 11.4), dpi=130)
    for row, (label, folder) in enumerate(ROWS):
        for col, (name, view) in enumerate(VIEWS):
            ax, d = axes[row, col], np.load(args.runs / folder / f"{args.actor}_{name}.npz")
            flat = lambda x: (x - SHEET)[:, [view, 2]] * 100
            strokes(ax, flat(d["dots"][: len(d["pen"])]), d["down"], color="#c9c9c4", lw=3)
            strokes(ax, flat(d["pen"]), d["ink"], color="#2a78d6", lw=1.4)
            ax.set(xlim=(-12, 12), ylim=(-13, 11), aspect="equal", xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_color("#e6e6e6")
            off = np.linalg.norm(d["pen"] - d["dots"][: len(d["pen"])], axis=1)[d["down"]].mean() * 100
            if view:
                ax.set_xlabel(f"pen {off:.1f} cm off", fontsize=9, color="#666666")
            if row == 0:
                ax.set_title(name.capitalize() + (", from the side" if view == 0 else ""), fontsize=10)
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")


if __name__ == "__main__":
    main()
