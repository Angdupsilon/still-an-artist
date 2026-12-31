import numpy as np
import pytest
from PIL import Image, ImageDraw

from still_an_artist.artist import SPACING, draw


def picture(paint, size=512):
    image = Image.new("RGB", (size * 4, size * 4), "white")
    paint(ImageDraw.Draw(image))
    return image.resize((size, size), Image.LANCZOS)


@pytest.fixture
def disc():
    return picture(lambda d: d.ellipse((400, 400, 1648, 1648), fill="red"))


def test_disc_is_one_closed_circle_of_the_right_size(disc):
    d = draw(disc, size=0.16)
    assert d.strokes == 1
    ink = d.xy[d.pen]
    assert np.allclose(np.linalg.norm(ink, axis=1), 0.08, atol=0.001)
    assert np.linalg.norm(ink[0] - ink[-1]) < 1.5 * SPACING


def test_dots_are_evenly_spaced(disc):
    gaps = np.linalg.norm(np.diff(draw(disc).xy, axis=0), axis=1)
    assert np.abs(gaps - SPACING).max() < 0.0003


def test_shared_border_is_drawn_once():
    def paint(d):
        d.rectangle((400, 400, 1000, 1600), fill="red")
        d.rectangle((1000, 400, 1600, 1600), fill="blue")

    d = draw(picture(paint), size=0.12)
    middle = d.pen & (np.abs(d.xy[:, 0]) < 0.004) & (np.abs(d.xy[:, 1]) < 0.05)
    assert middle.sum() * SPACING == pytest.approx(0.10, abs=0.01)


def test_small_detail_keeps_its_own_colour():
    def paint(d):
        d.ellipse((300, 300, 1748, 1748), fill="yellow")
        d.ellipse((900, 900, 1100, 1100), fill="black")

    d = draw(picture(paint))
    assert d.strokes == 2
    assert any(tuple(c) == (0, 0, 0) for c in np.unique(d.rgb[d.pen], axis=0))


def test_picture_is_not_mirrored_or_upside_down():
    d = draw(picture(lambda d: d.polygon([(300, 300), (300, 1700), (1700, 1700)], fill="red")))
    ink = d.xy[d.pen]
    corner = lambda x, y: np.linalg.norm(ink - [x * 0.08, y * 0.08], axis=1).min()
    assert corner(-1, 1) < 0.005 and corner(1, -1) < 0.005  # top left, bottom right
    assert corner(1, 1) > 0.05


def test_shading_gets_no_line_but_an_edge_does():
    """A ball that slowly gets darker is one circle; a sharp spot on it adds a second."""
    y, x = np.mgrid[:512, :512]
    ball = np.hypot(x - 256, y - 256) < 180
    spot = np.hypot(x - 256, y - 200) < 40
    image = np.full((512, 512, 3), 255, np.uint8)
    image[ball] = (np.linspace(250, 90, 512)[y[ball]][:, None] * [1.0, 0.7, 0.1]).astype(np.uint8)
    assert draw(Image.fromarray(image)).strokes == 1
    image[spot] = 20
    assert draw(Image.fromarray(image)).strokes == 2


def test_blank_picture_is_refused():
    with pytest.raises(ValueError):
        draw(Image.new("RGB", (100, 100), "white"))
