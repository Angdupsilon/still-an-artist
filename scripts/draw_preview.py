"""Show what the artist would ask the arm to draw.

    python scripts/draw_preview.py picture.png [more.png ...] --out runs/artist
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from still_an_artist.artist import SPACING, draw, preview


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pictures", type=Path, nargs="+")
    p.add_argument("--size", type=float, default=0.16, help="longest side, metres")
    p.add_argument("--out", type=Path, default=Path("runs/artist"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.pictures:
        d = draw(path, args.size)
        Image.fromarray(preview(d)).save(args.out / f"{path.stem}.png")
        ink = d.pen.sum() * SPACING
        print(f"{path.stem}: {len(d)} dots ({len(d) / 10:.0f} s at 10 Hz), "
              f"{d.strokes} strokes, {ink:.2f} m of line")


if __name__ == "__main__":
    main()
