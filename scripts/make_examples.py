"""Draw a few original test pictures into examples/, so the repo borrows nobody's art."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

S = 2048  # drawn large, saved at 512 for smooth edges
OUT = Path(__file__).resolve().parent.parent / "examples"


def save(name, background, paint):
    image = Image.new("RGBA", (S, S), background)
    paint(ImageDraw.Draw(image), lambda *v: [x * S for x in v])
    image.resize((512, 512), Image.LANCZOS).save(OUT / f"{name}.png")


def smiley(d, p):
    d.ellipse(p(0.08, 0.08, 0.92, 0.92), fill="#ffcc33")
    d.ellipse(p(0.30, 0.28, 0.40, 0.46), fill="#5b3a1a")
    d.ellipse(p(0.60, 0.28, 0.70, 0.46), fill="#5b3a1a")
    d.chord(p(0.25, 0.32, 0.75, 0.82), 10, 170, fill="#5b3a1a")


def house(d, p):
    d.rectangle(p(0.20, 0.45, 0.80, 0.90), fill="#f2c79b")
    d.polygon(p(0.10, 0.47, 0.50, 0.10, 0.90, 0.47), fill="#c0392b")
    d.rectangle(p(0.43, 0.62, 0.57, 0.90), fill="#6b4226")
    d.rectangle(p(0.26, 0.55, 0.37, 0.67), fill="#5dade2")
    d.rectangle(p(0.63, 0.55, 0.74, 0.67), fill="#5dade2")


def heart(d, p):
    t = np.linspace(0, 2 * np.pi, 400)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    d.polygon([(S * (0.5 + a / 40), S * (0.47 - b / 40)) for a, b in zip(x, y)], fill="#e63946")


def fish(d, p):
    d.polygon(p(0.70, 0.50, 0.94, 0.28, 0.94, 0.72), fill="#e67e22")
    d.ellipse(p(0.08, 0.27, 0.78, 0.73), fill="#f39c12")
    d.pieslice(p(0.36, 0.40, 0.62, 0.66), 300, 60, fill="#e67e22")
    d.ellipse(p(0.18, 0.39, 0.28, 0.49), fill="#ffffff")
    d.ellipse(p(0.21, 0.42, 0.26, 0.47), fill="#222222")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save("smiley", (0, 0, 0, 0), smiley)
    save("house", "#ffffff", house)
    save("heart", (0, 0, 0, 0), heart)
    save("fish", "#d6eef8", fish)
