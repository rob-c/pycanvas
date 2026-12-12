"""Markers as ``TASImage`` sets their pixels: which pixels a ROOT marker is made of.

A marker of a picture ROOT saves is drawn at a whole pixel with every corner truncated to one
(``TImageDump::DrawPolyMarker``), so it is the same few pixels wherever it is: its *stamp*. Its
lines are those of :mod:`.raster`; a filled shape is every pixel whose centre's left edge lies
between two sides of it, the last row left out; and a circle is libAfterImage's
(``asim_straight_ellips``), the one shape with soft edges: its ring is worked out sixteen times
finer than the pixels, each fine point spread over the four pixels it lies between.

A stamp's rows are ``dx, dy, coverage``, the coverage out of 255, in the order they are set. A
pixel is there as often as it is set, which is seen where the colour lets what is under it
through: it is laid over once for each.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .raster import segment_pixels

__all__ = ["blend", "circle", "filled", "outline", "pixels", "rectangle"]

Stamp = np.ndarray[Any, Any]
Corner = tuple[int, int]

#: How many times finer than a pixel the circle's points are, each way.
FINE = 16
#: What a pixel's coverage may be, out of 255, and the filling of a disc still flow over it.
FLOODED = 140
#: How many markers' pixels are laid over a picture at once.
AT_ONCE = 4096


def pixels(found: Sequence[Corner], coverage: int = 255) -> Stamp:
    """Pixels set one by one, all as dark."""
    rows = np.full((len(found), 3), coverage, dtype=np.int64)
    rows[:, :2] = np.asarray(found, dtype=np.int64).reshape(-1, 2)
    return rows


def outline(corners: Sequence[Corner], thick: int) -> Stamp:
    """``DrawPolyLine``: the line from each corner to the next, ``thick`` pixels wide."""
    parts = [segment_pixels(*a, *b, thick) for a, b in itertools.pairwise(corners)]
    return pixels([at for xs, ys in parts for at in zip(xs, ys, strict=True)])


def rectangle(corner: Corner, side: int) -> Stamp:
    """``FillRectangle``: a square of ``side`` pixels, or one where it would have none."""
    across = range(max(side, 1))
    return pixels([(corner[0] + dx, corner[1] + dy) for dy in across for dx in across])


def filled(corners: Sequence[Corner]) -> Stamp:
    """``DrawFillArea``: row by row, the pixels between each other side the row crosses.

    Where a side crosses a row it is rounded up to a whole pixel, by X11's scan of polygons,
    which starts each span there and stops it one before the next side.
    """
    sides = [(a, b) if a[1] < b[1] else (b, a) for a, b in _sides(corners) if a[1] != b[1]]
    rows = [y for _, y in corners]
    found = []
    for y in range(min(rows), max(rows)):
        crossed = sorted(_crossing(a, b, y) for a, b in sides if a[1] <= y < b[1])
        for left, right in zip(crossed[::2], crossed[1::2], strict=True):
            found += [(x, y) for x in range(left, right)]
    return pixels(found)


def _sides(corners: Sequence[Corner]) -> list[tuple[Corner, Corner]]:
    """Each corner with the one before it, the first with the last."""
    return list(zip([corners[-1], *corners[:-1]], corners, strict=True))


def _crossing(top: Corner, bottom: Corner, y: int) -> int:
    """The first whole pixel at or past where a side crosses a row."""
    return top[0] - (top[0] - bottom[0]) * (y - top[1]) // (bottom[1] - top[1])


@functools.lru_cache(maxsize=256)
def circle(radius: int, thick: int, fill: bool = False) -> Stamp:
    """``DrawCircle``: a ring of ``radius`` drawn with a brush ``thick`` across, or a disc."""
    if radius <= 0:
        return pixels([])
    middle = radius + thick + 2
    canvas = np.zeros((2 * middle + 1, 2 * middle + 1), dtype=np.int64)
    xs, ys, coverage = _ring(radius)
    brush = range(thick)
    for dx, dy in itertools.product(brush, brush):
        inside = 0 < dx < thick - 1 and 0 < dy < thick - 1
        at = (middle + ys + dy - thick // 2, middle + xs + dx - thick // 2)
        np.maximum.at(canvas, at, 255 if inside else coverage)
    if fill:
        canvas[_flooded(canvas, middle)] = 255
    down, across = np.nonzero(canvas)
    return np.column_stack([across - middle, down - middle, canvas[down, across]])


def _ring(radius: int) -> tuple[Any, Any, Any]:
    """The pixels of a ring and how much of each is covered, from its fine points: those less
    than one of them from the circle - and three more at its top and its foot, which
    libAfterImage's loop runs on to."""
    last, width = radius * FINE + 4, radius * FINE + 1
    y, x = np.mgrid[0 : last + 1, 0 : width + 1]
    far = x * x + y * y
    ring = (far > (width - 2) ** 2) & (far <= width**2) | ((x == 0) & (y > width))
    x, y = x[ring], y[ring]
    fine = np.concatenate([np.column_stack([sx * x, sy * y]) for sx in (-1, 1) for sy in (-1, 1)])
    whole, part = fine // FINE, (fine % FINE) * FINE
    parts = []
    for dx, dy in itertools.product((0, 1), (0, 1)):
        share_x = part[:, 0] if dx else 255 - part[:, 0]
        share_y = part[:, 1] if dy else 255 - part[:, 1]
        parts.append(np.column_stack([whole[:, 0] + dx, whole[:, 1] + dy, share_x * share_y >> 8]))
    found = np.concatenate(parts)
    found = found[found[:, 2] > 0]
    return found[:, 0], found[:, 1], found[:, 2]


def _flooded(canvas: Stamp, middle: int) -> Any:
    """Where a filling poured in at the middle flows: over every pixel not too dark already."""
    open_ = canvas <= FLOODED
    wet = np.zeros_like(open_)
    wet[middle, middle] = open_[middle, middle]
    while True:
        spread = wet.copy()
        spread[1:] |= wet[:-1]
        spread[:-1] |= wet[1:]
        spread[:, 1:] |= wet[:, :-1]
        spread[:, :-1] |= wet[:, 1:]
        spread &= open_
        if (spread == wet).all():
            return wet
        wet = spread


def blend(picture: Stamp, points: Stamp, stamp: Stamp, colour: Sequence[float]) -> None:
    """``stamp`` laid over ``picture``, rows of RGBA bytes, at each of ``points``.

    As ``alpha_blend_point_argb32`` does in whole numbers: what is under keeps ``255 - a`` parts
    in 256 for a colour of ``a``, which is the whole of it where ``a`` is 255.
    """
    if colour[3] == 1.0:  # the same marker twice in one place is that marker
        points = np.unique(points, axis=0)
    for start in range(0, len(points), AT_ONCE):
        laid = points[start : start + AT_ONCE, None, :] + stamp[None, :, :2]
        coverage = np.broadcast_to(stamp[:, 2], laid.shape[:2])
        _blend(picture, laid.reshape(-1, 2), coverage.reshape(-1), colour)


def _blend(picture: Stamp, laid: Stamp, coverage: Stamp, colour: Sequence[float]) -> None:
    """One lot of pixels laid over the picture: those in it, each as often as it is set."""
    height, width = picture.shape[:2]
    inside = (laid >= 0).all(axis=1) & (laid[:, 0] < width) & (laid[:, 1] < height)
    places = laid[inside, 1] * width + laid[inside, 0]
    weight = math.floor(colour[3] * 255) * coverage[inside] // 255
    ink = np.rint(np.asarray(colour[:3]) * 255).astype(np.int64)
    under = picture.reshape(-1, picture.shape[2])
    for turn in _turns(places):
        at, a = places[turn], weight[turn][:, None]
        mixed = (under[at, :3].astype(np.int64) * (255 - a) + ink * a) >> 8
        under[at, :3] = np.where(a >= 255, ink, mixed)


def _turns(places: Stamp) -> list[Stamp]:
    """Where each place is met for the first time, the second, and so on: a place is written
    once at a time, for each writing to be laid over the one before."""
    order = np.argsort(places, kind="stable")
    ranked = places[order]
    first = np.r_[True, ranked[1:] != ranked[:-1]] if len(ranked) else np.zeros(0, dtype=bool)
    starts = np.flatnonzero(first)
    met = np.arange(len(ranked)) - np.repeat(starts, np.diff(np.r_[starts, len(ranked)]))
    return [order[met == turn] for turn in range(int(met.max(initial=-1)) + 1)]
