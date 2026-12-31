"""Draw a year as a picture for the arm to copy: examples/2026.png and so on.

    python scripts/make_years.py 2026 2027
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

S = 2048  # drawn large, saved at 512 for smooth edges
OUT = Path(__file__).resolve().parent.parent / "examples"


def arc(cx, cy, rx, ry, start, stop):
    """Points on an ellipse. Degrees, 0 to the right, going clockwise on the page."""
    t = np.radians(np.linspace(start, stop, 60))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


# Centre lines in a box 0.6 wide and 1 high, y down.
DIGITS = {
    "0": arc(0.3, 0.5, 0.3, 0.5, 0, 360),
    "2": np.vstack([arc(0.3, 0.3, 0.3, 0.3, 190, 390), [[0.0, 1.0], [0.6, 1.0]]]),
    "6": np.vstack([[[0.46, 0.0]], arc(0.3, 0.7, 0.3, 0.3, 195, 555)]),
    "7": np.array([[0.0, 0.0], [0.6, 0.0], [0.2, 1.0]]),
}


def year(text, thick, stacked, colors=("#f5b301", "#1f9e89")):
    image = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    rows = [text[:2], text[2:]] if stacked else [text]
    high = (0.92 - thick * len(rows) - 0.06 * (len(rows) - 1)) / len(rows) if stacked else 0.30
    gap = thick + 0.05
    for r, row in enumerate(rows):
        wide = high * 0.6 if stacked else (0.94 - thick - gap * (len(row) - 1)) / len(row)
        left = 0.5 - (wide * len(row) + gap * (len(row) - 1)) / 2
        top = (0.04 + thick / 2 + r * (high + thick + 0.06)) if stacked else 0.5 - high / 2
        for i, digit in enumerate(row):
            line = DIGITS[digit] * [wide / 0.6, high] + [left + i * (wide + gap), top]
            along = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
            at = np.linspace(0, along[-1], 1500)  # stamp a round brush along the line
            for x, y in np.stack([np.interp(at, along, line[:, k]) for k in (0, 1)], 1) * S:
                w = thick * S / 2
                d.ellipse([x - w, y - w, x + w, y + w], fill=colors[i % 2])
    return image.resize((512, 512), Image.LANCZOS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("years", nargs="+")
    p.add_argument("--thick", type=float, default=0.10, help="stroke width, as part of the picture")
    p.add_argument("--one-row", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for text in args.years:
        year(text, args.thick, not args.one_row).save(args.out / f"{text}.png")


if __name__ == "__main__":
    main()
