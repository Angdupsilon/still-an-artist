"""Collect the numbers of step 4 and lay out one repeat's drawings, for each jam angle.

    python scripts/plot_step4.py runs --out results

Writes results/step4.json and results/step4_<angle>.png. The figure always shows the first
repeat; the numbers cover all of them.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# What each folder of pictures shows, in the order things happen.
STAGES = dict(healthy="Before the jam", jammed="Jammed", update_only="Updated, no new dreams",
              new="Updated, then dreamed", old="Dreamed with the old model")
SHOWN = ["healthy", "jammed", "new", "old"]


def load(folder):
    """{actor: {picture: scores}} without the answer key, in order."""
    scores = json.loads((folder / "scores.json").read_text())
    return {k: v for k, v in scores.items() if k != "answer_key"}


def summary(scores):
    """The average over the pictures, for each repeat."""
    keys = ("off", "off_p95", "line", "missed", "reader", "shake_deg")
    return [{k: float(np.mean([s[k] for s in pictures.values()])) for k in keys}
            for pictures in scores.values()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    out = {}
    for top in sorted((args.runs / "step4").glob("jam*"), reverse=True):
        folders = {k: top / "pictures" / k for k in STAGES}
        folders["healthy"] = args.runs / "step3" / "pictures"
        scores = {k: load(f) for k, f in folders.items()}
        world = [json.loads(f.read_text()) for f in sorted(top.glob("world?.json"))]
        short = lambda w: dict(before=w["before"]["all"]["model"], after=w["after"]["all"]["model"],
                               copy=w["before"]["all"]["copy"], reader=w["before"]["all"]["real"])
        out[top.name] = dict(
            average={k: summary(s) for k, s in scores.items()}, pictures=scores,
            answer_key=json.loads((folders["jammed"] / "scores.json").read_text())["answer_key"],
            world=[short(w) for w in world])
        print(top.name)
        for k, repeats in out[top.name]["average"].items():
            show = lambda n: " ".join(f"{r[n]:.2f}" for r in repeats) + f" = {np.mean([r[n] for r in repeats]):.3f}"
            print(f"  {STAGES[k]:28s} off {show('off')}   line {show('line')}   missed {show('missed')}   reader {show('reader')}")

        if "Pitch" in top.name:
            continue  # plot_overlay.py draws the shoulder, whose lines fall outside this crop
        names = list(next(iter(scores["healthy"].values())))
        fig, axes = plt.subplots(len(SHOWN) + 1, len(names), dpi=150,
                                 figsize=(2.3 * len(names), 2.45 * (len(SHOWN) + 1)))
        for row, stage in enumerate(["wanted", *SHOWN]):
            folder, side = (folders["healthy"], 0) if row == 0 else (folders[stage], 1)
            who = list(scores["healthy" if row == 0 else stage])[0]
            for col, name in enumerate(names):
                ax = axes[row, col]
                ax.imshow(np.split(np.array(Image.open(folder / f"{who}_{name}.png")), 2, 1)[side])
                ax.set_xticks([]), ax.set_yticks([])
                for edge in ax.spines.values():
                    edge.set_color("#e6e6e6")
                if row:
                    ax.set_xlabel(f"pen {scores[stage][who][name]['off']:.2f} cm off", fontsize=8,
                                  color="#666666")
                if col == 0:
                    label = "Wanted" if row == 0 else STAGES[stage]
                    ax.set_ylabel(label, fontsize=9.5, color="#191919")
        fig.tight_layout()
        fig.savefig(args.out / f"step4_{top.name.removeprefix('jam').replace('.', '')}.png", facecolor="white")
        plt.close(fig)
    out["by_joint"] = {f.stem: json.loads(f.read_text())
                       for f in sorted((args.runs / "step4" / "scan").glob("*.json"))}
    out["joints"] = {f.parent.name: json.loads(f.read_text())
                     for f in sorted((args.runs / "step4" / "joints").glob("*/scores.json"))}
    # The trials that chose the settings, all at 1.5 and 0.9 rad.
    trials = {}
    for f in sorted((args.runs / "step4_try").glob("jam*/*.json")):
        saved = json.loads(f.read_text())
        trials[f"{f.parent.name}/{f.stem}"] = {k: v for k, v in saved.items() if k not in ("before", "after")}
    out["trials"] = trials
    (args.out / "step4.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
