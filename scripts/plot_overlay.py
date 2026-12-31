"""Drawings over the lines that were intended (grey), from the front and from the side.

    python scripts/plot_overlay.py runs --which joints --out results/step4_joints.png
    python scripts/plot_overlay.py runs --which shoulder --out results/step4_shoulder.png

joints: the healthy actors with each joint locked, at its worst angle that a perfect controller
could still draw with. shoulder: before the jam, jammed, relearned and the control. Always the
first actor, or --repeat.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from still_an_artist.studio import SHEET

SHOULDER = "step4/jamPitch-1.4/pictures"
ROWS = dict(
    joints=[("Not jammed", "step3/pictures/s"),
            ("Wrist roll\nstuck at -1.2", "step4/joints/Wrist_Roll_-1.2/s"),
            ("Wrist bend\nstuck at 1.4", "step4/joints/Wrist_Pitch_1.4/s"),
            ("Elbow\nstuck at 0.74", "step4/jam0.74/pictures/jammed/s"),
            ("Shoulder\nstuck at -1.4", "step4/joints/Pitch_-1.4/s")],
    shoulder=[("Before the jam", "step3/pictures/s"), ("Shoulder jammed", f"{SHOULDER}/jammed/s"),
              ("Updated its body\nmodel, then dreamed", f"{SHOULDER}/new/new"),
              ("Control: dreamed with\nthe old body model", f"{SHOULDER}/old/old")],
)
VIEWS = [("fish", 1), ("heart", 1), ("house", 1), ("smiley", 1), ("smiley", 0)]  # 1: front, 0: side


def strokes(ax, points, on, **style):
    points = np.where(on[:, None], points, np.nan)
    ax.plot(points[:, 0], points[:, 1], solid_capstyle="round", **style)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("--which", choices=list(ROWS), required=True)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = ROWS[args.which]
    fig, axes = plt.subplots(len(rows), len(VIEWS), figsize=(11, 2.28 * len(rows)), dpi=130)
    for row, (label, start) in enumerate(rows):
        for col, (name, view) in enumerate(VIEWS):
            ax, d = axes[row, col], np.load(args.runs / f"{start}{args.repeat}_{name}.npz")
            dots = d["dots"][: len(d["pen"])]
            flat = lambda x: (x - SHEET)[:, [view, 2]] * 100
            strokes(ax, flat(dots), d["down"], color="#c9c9c4", lw=3)
            strokes(ax, flat(d["pen"]), d["ink"], color="#2a78d6", lw=1.4)
            ax.set(xlim=(-12, 12), ylim=(-13, 11), aspect="equal", xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_color("#e6e6e6")
            if view:
                off = np.linalg.norm(d["pen"] - dots, axis=1)[d["down"]].mean() * 100
                ax.set_xlabel(f"pen {off:.1f} cm off", fontsize=9, color="#666666")
            if row == 0:
                ax.set_title(name.capitalize() + ("" if view else ", from the side"), fontsize=10)
        axes[row, 0].set_ylabel(label, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")


if __name__ == "__main__":
    main()
