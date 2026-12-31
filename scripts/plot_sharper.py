"""Before and after the reader was retrained near the sheet: scores, and the first actor's lines.

    python scripts/plot_sharper.py runs runs/sharper --out results

Writes results/sharper.json and results/sharper.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from still_an_artist.studio import SHEET

SHOULDER = "step4/jamPitch-1.4/pictures"
STAGES = dict(healthy="step3/pictures", jammed=f"{SHOULDER}/jammed", update_only=f"{SHOULDER}/update_only",
              new=f"{SHOULDER}/new", old=f"{SHOULDER}/old")
WINDOW = 9  # dots, about 4 cm of line


def wobble(d):
    """How far the pen strays, on the sheet, from its own running average error (cm, rms)."""
    off = (d["pen"] - d["dots"])[:, 1:] * 100
    padded = np.pad(off, ((WINDOW // 2, WINDOW // 2), (0, 0)), "edge")
    slow = np.stack([np.convolve(x, np.ones(WINDOW) / WINDOW, "valid") for x in padded.T], 1)
    return float(np.sqrt(np.square(off - slow)[d["down"]].sum(1).mean()))


def summary(folder):
    """The average over the pictures, for each actor."""
    out = {}
    for who, pictures in json.loads((folder / "scores.json").read_text()).items():
        if who != "answer_key":
            rows = [dict(s, wobble=wobble(np.load(folder / f"{who}_{k}.npz"))) for k, s in pictures.items()]
            out[who] = {k: float(np.mean([r[k] for r in rows])) for k in ("off", "line", "reader", "wobble")}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    runs = dict(before=args.before, after=args.after)
    out = {k: {stage: summary(top / f) for stage, f in STAGES.items()} for k, top in runs.items()}
    out["reader"] = json.loads((args.after / "reader" / "results.json").read_text())["rows"][-1]
    (args.out / "sharper.json").write_text(json.dumps(out, indent=1))
    for stage in STAGES:
        for k in runs:
            rows = out[k][stage].values()
            print(f"{stage:12s}{k:8s}" + "   ".join(
                f"{n} " + " ".join(f"{r[n]:.2f}" for r in rows) + f" = {np.mean([r[n] for r in rows]):.3f}"
                for n in ("off", "line", "reader", "wobble")))

    names = ["fish", "heart", "house", "smiley"]
    fig, axes = plt.subplots(2, len(names), figsize=(11, 5.6), dpi=130)
    for row, (k, label) in enumerate(dict(before="First reader", after="Retrained reader").items()):
        for ax, name in zip(axes[row], names):
            d = np.load(runs[k] / STAGES["healthy"] / f"s0_{name}.npz")
            for points, on, style in ((d["dots"], d["down"], dict(color="#c8c8c4", lw=4)),
                                      (d["pen"], d["ink"], dict(color="#2a78d6", lw=1.4))):
                at = np.where(on[:, None], (points - SHEET)[:, 1:] * 100, np.nan)
                ax.plot(*at.T, solid_capstyle="round", **style)
            ax.set(xlim=(-10, 10), ylim=(-10, 10), xticks=[], yticks=[], aspect="equal")
            for side in ax.spines.values():
                side.set_color("#e6e6e6")
            if row == 0:
                ax.set_title(name.capitalize(), fontsize=10)
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out / "sharper.png", facecolor="white")


if __name__ == "__main__":
    main()
