"""One picture: what the arm was shown, and how it drew it healthy, stuck, and after dreaming.

    python scripts/sheet.py runs/outlines ghost cat pizza frog dog robot --out videos/emoji.png

The folder has pictures/ghost.png and the drawings saved by draw.py: healthy/s2_ghost.npz, jammed/s2_ghost.npz
and new/new2_ghost.npz, all from the middle one of the three repeats, as in the videos.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import film

ROWS = [("Healthy", film.WHITE, "healthy/s"), ("Shoulder\nstuck", film.RED, "jammed/s"), ("After\ndreaming", film.WHITE, "new/new")]
SIDE, GAP, EDGE, LABELS, TOP, BOTTOM = 400, 10, 60, 330, 250, 190
BACK = (24, 27, 35)  # the same behind everything, as in film.sketch


def emoji(path):
    """The picture as it is, on the page's own colour."""
    picture = ImageOps.contain(Image.open(path).convert("RGBA"), (SIDE - 100, SIDE - 100), Image.LANCZOS)
    cell = Image.new("RGBA", (SIDE, SIDE), BACK)
    cell.alpha_composite(picture, ((SIDE - picture.width) // 2, (SIDE - picture.height) // 2))
    return cell.convert("RGB")


def sheet(folder, names, title):
    width = EDGE + LABELS + len(names) * (SIDE + GAP) - GAP + EDGE
    image = Image.new("RGB", (width, TOP + 4 * (SIDE + GAP) - GAP + BOTTOM), BACK)
    d = ImageDraw.Draw(image)
    d.text((width / 2, 130), title, font=film.font(104, "Bold", film.BOOK), fill=film.WHITE, anchor="mm")
    across = lambda n: EDGE + LABELS + n * (SIDE + GAP)
    for n, name in enumerate(names):
        image.paste(emoji(folder / f"pictures/{name}.png"), (across(n), TOP))
    for k, (label, color, where) in enumerate(ROWS, start=1):
        y = TOP + k * (SIDE + GAP)
        takes = [film.Take(folder / f"{where}{film.REPEAT}_{n}.npz", folder / f"pictures/{n}.png") for n in names]
        for n, take in enumerate(takes):
            image.paste(film.sketch(take, SIDE), (across(n), y))
        lines = label.count("\n") + 1
        middle = y + SIDE / 2
        d.multiline_text((EDGE, middle - 24), label, font=film.font(52, "Bold"), fill=color, anchor="lm", spacing=6)
        off = np.mean([t.off for t in takes])
        print(f"{label!r}: {off:.2f} cm off", [round(t.off, 2) for t in takes])
        d.text((EDGE, middle + 32 * lines + 14), f"{off:.1f} cm off", font=film.font(38, "Medium"), fill=film.GREY, anchor="lm")
    for k, text in enumerate(film.FINE_PRINT):
        d.text((width / 2, image.height - 118 + 50 * k), text, font=film.font(38, "Medium"), fill=film.GREY, anchor="mm")
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--title", default="Its shoulder is stuck. It draws anyway.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(args.folder, args.names, args.title).save(args.out)


if __name__ == "__main__":
    main()
