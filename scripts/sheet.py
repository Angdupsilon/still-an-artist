"""One picture: what the arm was shown, and what it drew, one under the other.

    python scripts/sheet.py runs/outlines/pictures runs/outlines/new panda ghost skull dog --out videos/emoji.png

The first folder has the pictures (panda.png), the second the drawings saved by draw.py (new2_panda.npz).
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

import film

SIDE, GAP, EDGE = 480, 24, 72


def pair(picture, take):
    """The picture on a white card, above the drawing."""
    tile = Image.new("RGB", (SIDE, 2 * SIDE), (24, 27, 35))
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, SIDE, SIDE - 1], fill="white")
    shown = ImageOps.contain(film.on_white(picture).convert("RGB"), (SIDE - 110, SIDE - 110), Image.LANCZOS)
    tile.paste(shown, ((SIDE - shown.width) // 2, (SIDE - shown.height) // 2))
    tile.paste(film.sketch(film.Take(take, picture), SIDE), (0, SIDE))
    round_off = Image.new("L", tile.size, 0)
    ImageDraw.Draw(round_off).rounded_rectangle([0, 0, SIDE - 1, 2 * SIDE - 1], 28, fill=255)
    return tile, round_off


def sheet(pairs, title, small, across=4):
    down = -(-len(pairs) // across)
    top, bottom = 230, 170
    width = 2 * EDGE + across * (SIDE + GAP) - GAP
    image = Image.new("RGB", (width, top + down * (2 * SIDE + GAP) - GAP + bottom), tuple(int(255 * c) for c in film.BACK))
    d = ImageDraw.Draw(image)
    d.text((width / 2, 122), title, font=film.font(92, "Bold", film.BOOK), fill=film.WHITE, anchor="mm")
    for n, (tile, round_off) in enumerate(pairs):
        image.paste(tile, (EDGE + n % across * (SIDE + GAP), top + n // across * (2 * SIDE + GAP)), round_off)
    for k, text in enumerate(small):
        d.text((width / 2, image.height - 108 + 46 * k), text, font=film.font(34, "Medium"), fill=film.GREY, anchor="mm")
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pictures", type=Path)
    p.add_argument("drawings", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--title", default="Its shoulder is stuck. It draws anyway.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pairs = [pair(args.pictures / f"{n}.png", args.drawings / f"new{film.REPEAT}_{n}.npz") for n in args.names]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(pairs, args.title, film.FINE_PRINT).save(args.out)


if __name__ == "__main__":
    main()
