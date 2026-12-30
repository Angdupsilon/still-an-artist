"""The artist: turns a picture into a pen path. Rules only, nothing is learned.

Group the colours, trace the borders between them, order the strokes, and space dots
2.5 mm apart along the whole path, each with the pen on or off. Made for clean pictures
such as emoji and logos; a busy photo will come out as noise.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SPACING = 0.0025  # m between dots

_PIXELS = 512  # working size of the picture's longest side
_COLOR_BIN = 8.0  # Lab units
_SAME_COLOR = 14.0  # Lab distance below which two groups are one colour
_MIN_REGION = 0.0008  # of the picture; smaller patches join their neighbour
_SHARED = 4  # pixels; borders closer than this are the same line seen from both sides
_MIN_STROKE = 0.008  # m


@dataclass
class Drawing:
    xy: np.ndarray  # (N, 2) metres, centred on the picture, x right, y up
    pen: np.ndarray  # (N,) bool: does the pen draw on the way to this dot?
    rgb: np.ndarray  # (N, 3) uint8, the picture's colour there, for showing the trail

    def __len__(self):
        return len(self.xy)

    @property
    def strokes(self) -> int:
        return int(np.sum(self.pen & ~np.r_[False, self.pen[:-1]]))


def draw(picture, size: float = 0.16, spacing: float = SPACING) -> Drawing:
    """`picture` is a path or PIL image; `size` is the drawing's longest side in metres."""
    rgb, solid = _load(picture)
    labels, palette = _group_colors(rgb, solid)
    ys, xs = np.nonzero(labels >= 0)
    if len(xs) == 0:
        raise ValueError("the picture is a single flat colour, so there is nothing to trace")
    scale = size / (max(np.ptp(xs), np.ptp(ys)) + 1)  # metres per pixel
    middle = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])

    strokes = [
        ((line - middle) * [scale, -scale], closed, color)
        for line, closed, color in _trace(labels, palette)
    ]
    strokes = [s for s in strokes if _length(s[0], s[1]) >= _MIN_STROKE]
    return _join(_order(strokes), spacing)


def _load(picture):
    image = Image.open(picture) if isinstance(picture, (str, Path)) else picture
    image = image.convert("RGBA")
    ratio = _PIXELS / max(image.size)
    image = image.resize([max(1, round(s * ratio)) for s in image.size], Image.LANCZOS)
    image = np.pad(np.asarray(image), ((4, 4), (4, 4), (0, 0)), mode="edge")
    rgb, alpha = image[..., :3], image[..., 3:] / 255
    white = (rgb * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
    return white, alpha[..., 0] > 0.5


def _group_colors(rgb, solid):
    """Label every pixel with a colour group; -1 is the background."""
    lab = cv2.cvtColor(cv2.medianBlur(rgb, 5).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # Start from the colours that actually occur, binned coarsely, however rare they are.
    bins = np.floor(lab / _COLOR_BIN).astype(np.int32).reshape(-1, 3)
    _, labels, count = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    labels, count = labels.ravel(), count.astype(float)
    centers = np.stack(
        [np.bincount(labels, lab[..., i].ravel()) / count for i in range(3)], axis=1
    )

    # Merge the closest pair of groups until every group is a clearly different colour.
    group = np.arange(len(centers))
    gap = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    np.fill_diagonal(gap, np.inf)
    while len(centers) > 1:
        a, b = np.unravel_index(gap.argmin(), gap.shape)
        if gap[a, b] >= _SAME_COLOR:
            break
        centers[a] = (centers[a] * count[a] + centers[b] * count[b]) / (count[a] + count[b])
        count[a] += count[b]
        group[group == b] = a
        gap[b] = gap[:, b] = np.inf
        alive = np.isfinite(gap[a])
        gap[a, alive] = gap[alive, a] = np.linalg.norm(centers[alive] - centers[a], axis=1)
    labels = group[labels].reshape(lab.shape[:2]).astype(np.int32)

    if solid.all():
        # No transparency: the background is whatever touches the frame in the corners' colour.
        corners = labels[[0, 0, -1, -1], [0, -1, 0, -1]]
        same = (labels == np.bincount(corners).argmax()).astype(np.uint8)
        _, parts = cv2.connectedComponents(same, connectivity=4)
        frame = np.r_[parts[0], parts[-1], parts[:, 0], parts[:, -1]]
        solid = ~np.isin(parts, np.unique(frame[frame > 0]))
    labels[~solid] = -1
    labels = _drop_slivers(labels)

    palette = {
        k: np.median(rgb[labels == k], axis=0).astype(np.uint8)
        for k in np.unique(labels) if k >= 0
    }
    return labels, palette


def _drop_slivers(labels):
    """Tiny patches, and the thin rims that smooth edges leave between two colours, are
    handed to whichever region they touch."""
    keep = np.zeros(labels.shape, bool)
    for k in np.unique(labels):
        _, parts, stats, _ = cv2.connectedComponentsWithStats(
            (labels == k).astype(np.uint8), connectivity=4
        )
        depth = cv2.distanceTransform((labels == k).astype(np.uint8), cv2.DIST_L2, 5)
        for i in range(1, len(stats)):
            part = parts == i
            big = stats[i, cv2.CC_STAT_AREA] >= _MIN_REGION * labels.size
            if k == -1 or (big and depth[part].max() > 2.5):
                keep |= part
    _, nearest = cv2.distanceTransformWithLabels(
        (~keep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(nearest.max() + 1, labels.dtype)
    lookup[nearest[keep]] = labels[keep]
    return lookup[nearest]


def _trace(labels, palette):
    """Follow the border of every region. Two regions share the border between them, so
    skip any part that runs within `_SHARED` pixels of a line already traced."""
    regions = []
    for k in palette:
        _, parts, stats, _ = cv2.connectedComponentsWithStats(
            (labels == k).astype(np.uint8), connectivity=4
        )
        regions += [(stats[i, cv2.CC_STAT_AREA], k, parts == i) for i in range(1, len(stats))]
    regions.sort(key=lambda r: -r[0])

    traced = np.zeros(labels.shape, np.uint8)
    brush = 2 * _SHARED + 1
    lines = []
    for _, k, region in regions:
        borders, tree = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        near = cv2.dilate(traced, np.ones((brush, brush), np.uint8)) > 0
        for border, (*_, parent) in zip(borders, tree[0]):
            color = palette[k]
            if parent >= 0:  # the rim of a hole: use the darker side, which shows on paper
                hole = np.zeros(labels.shape, np.uint8)
                cv2.drawContours(hole, [border], -1, 1, cv2.FILLED)
                inside = labels[(hole > 0) & ~region & (labels >= 0)]
                if len(inside):
                    color = min(color, palette[np.bincount(inside).argmax()], key=np.sum)
            border = border[:, 0]
            fresh = ~near[border[:, 1], border[:, 0]]
            if fresh.all():
                lines.append((_smooth(border, True), True, color))
            elif fresh.any():
                # Start just after a skipped part so no fresh run wraps around the end.
                start = np.flatnonzero(~fresh)[0]
                border, fresh = np.roll(border, -start, 0), np.roll(fresh, -start)
                edges = np.flatnonzero(np.diff(np.r_[0, fresh.astype(int), 0]))
                for a, b in edges.reshape(-1, 2):
                    # Reach over the gap so the line meets the one it branches from.
                    run = np.arange(a - _SHARED, b + _SHARED) % len(border)
                    lines.append((_smooth(border[run], False), False, color))
        for border in borders:
            traced[border[:, 0, 1], border[:, 0, 0]] = 1
    return lines


def _smooth(line, closed, sigma=2.0):
    """Round off the pixel staircase."""
    reach = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(line.astype(float), ((reach, reach), (0, 0)), "wrap" if closed else "edge")
    return np.stack([np.convolve(padded[:, i], kernel, "valid") for i in range(2)], 1)


def _length(line, closed):
    line = np.vstack([line, line[:1]]) if closed else line
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()


def _order(strokes):
    """Always go to the nearest stroke next, entering loops at their nearest point."""
    here, left, path = np.zeros(2), list(strokes), []
    while left:
        options = []
        for i, (line, closed, _) in enumerate(left):
            ends = range(len(line)) if closed else (0, len(line) - 1)
            gaps = np.linalg.norm(line[list(ends)] - here, axis=1)
            j = int(gaps.argmin())
            options.append((gaps[j], i, list(ends)[j]))
        _, i, start = min(options)
        line, closed, color = left.pop(i)
        if closed:
            line = np.roll(line, -start, 0)
            line = np.vstack([line, line[:1]])
        elif start:
            line = line[::-1]
        path.append((line, color))
        here = line[-1]
    return path


def _join(path, spacing):
    """Link the strokes with pen-up moves and space the dots evenly."""
    xy, pen, rgb = [path[0][0][:1]], [[False]], [path[0][1][None]]
    for line, color in path:
        here = xy[-1][-1]
        if np.linalg.norm(line[0] - here) > 1e-9:
            dots = _space(np.stack([here, line[0]]), spacing)
            xy.append(dots), pen.append([False] * len(dots)), rgb.append(np.tile(color, (len(dots), 1)))
        dots = _space(line, spacing)
        xy.append(dots), pen.append([True] * len(dots)), rgb.append(np.tile(color, (len(dots), 1)))
    return Drawing(np.vstack(xy), np.concatenate(pen).astype(bool), np.vstack(rgb))


def _space(line, spacing):
    """Evenly spaced dots along the line, ending exactly at its end, without its start."""
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    count = max(1, round(along[-1] / spacing))
    at = np.linspace(0, along[-1], count + 1)[1:]
    return np.stack([np.interp(at, along, line[:, i]) for i in range(2)], 1)


def preview(drawing: Drawing, pixels: int = 640) -> np.ndarray:
    """What a perfect arm would draw. Pen-up moves are faint grey."""
    span = np.abs(drawing.xy).max() * 1.1
    at = ((drawing.xy * [1, -1] / span + 1) / 2 * pixels * 8).round().astype(int)
    canvas = np.full((pixels, pixels, 3), 255, np.uint8)
    for wanted in (False, True):
        for a, b, on, color in zip(at[:-1], at[1:], drawing.pen[1:], drawing.rgb[1:]):
            if on == wanted:
                ink = tuple(int(c) for c in color) if on else (225, 225, 225)
                cv2.line(canvas, a, b, ink, 3 if on else 1, cv2.LINE_AA, shift=3)
    return canvas
