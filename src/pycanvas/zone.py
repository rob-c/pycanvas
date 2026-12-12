"""An exclusion graph's shaded side: ``TGraphPainter::PaintPolyLineHatches``.

A graph whose line is ``100 * f + w`` wide is drawn with a pen of ``w``
pixels and a zone beside it, ``f`` half per cents of the canvas across, on
the left of the line for a positive width and on its right for a negative
one. The zone is the polygon out along the graph's points and back along a
copy of them moved square to the line, whose loops - where the line turns
more sharply than the zone is wide - are cut off where they cross. It is
worked out in the canvas's longer side as 1, where a right angle is one.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["exclusion_zone", "pen"]

#: How much of the canvas's longer side each hundred of a line's width shades.
STEP = 0.005
#: What ``TGraphPainter`` moves a point by so that no line is exactly upright.
NUDGE = 0.000001
#: How near two numbers are to be one, to ``TGraphPainter``.
EPSILON = 1e-12

Point = tuple[float, float]


def pen(width: float) -> int:
    """``TAttLine::Modify``: the pixels a line of ``fLineWidth`` ``width`` is drawn with."""
    return abs(round(width)) % 100


def _distinct(points: Any) -> list[Point]:
    """The points, less any that repeats the one before, none straight above the last."""
    kept = [(float(points[0][0]), float(points[0][1]))]
    previous = kept[0]
    for at, (x, y) in enumerate(points[1:], 1):
        here = (float(x), float(y))
        if here == previous:
            continue
        # ROOT looks at the points by their own number, which is no longer their place
        # among those kept once one has been left out
        upright = at == len(kept) and here[0] == kept[-1][0]
        kept.append((here[0] + NUDGE, here[1]) if upright else here)
        previous = here
    return kept


def _slope(start: Point, end: Point) -> float:
    """The angle of the line through two points, between a right angle down and one up."""
    across = end[0] - start[0]
    return math.pi / 2 if across == 0 else math.atan((end[1] - start[1]) / across)


def _heading(start: Point, end: Point) -> float:
    """The angle a line goes in: its slope, turned about when it goes left."""
    return _slope(start, end) + (math.pi if end[0] < start[0] else 0.0)


def _beside(point: Point, angle: float, width: float) -> Point:
    """The point ``width`` to the left of ``point`` on a line going at ``angle``."""
    return point[0] - width * math.sin(angle), point[1] + width * math.cos(angle)


def _middle(a: Point, b: Point) -> Point:
    return (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5


def _facing(point: Point, side: Point, moved: Point) -> Point:
    """``moved``, or its reflection in ``point`` when that is on ``side``'s side of it."""
    across = (side[0] - point[0]) * (moved[0] - point[0])
    up = (side[1] - point[1]) * (moved[1] - point[1])
    if across < 0 and up < 0:
        return 2 * point[0] - moved[0], 2 * point[1] - moved[1]
    return moved


def _corner(before: Point, point: Point, after: Point, width: float) -> Point:
    """Where the zone's edge turns: half way round between its two sides' directions."""
    first = _beside(point, _heading(point, after), width)
    side = _middle(first, _beside(point, _heading(before, point), width))
    if side == first:
        return side
    return _facing(point, side, _beside(point, _slope(point, side) + math.pi / 2, width))


def _edge(points: list[Point], width: float) -> list[Point]:
    """The zone's far edge: each of the graph's points moved square to the line there."""
    corners = [_corner(*three, width)
               for three in zip(points, points[1:], points[2:], strict=False)]  # fmt: skip
    first = _beside(points[0], _heading(points[0], points[1]), width)
    last = _beside(points[-1], _heading(points[-2], points[-1]), width)
    if points[0] == points[-1]:
        side = _middle(last, first)
        turned = _beside(points[0], _slope(points[0], side) + math.pi / 2, -width)
        first = last = _facing(points[0], side, turned)
    return [first, *corners, last]


def _within(value: Any, ends: Any) -> Any:
    """Whether ``value`` is strictly between two ends, for each of those there are."""
    low, high = np.minimum(*ends), np.maximum(*ends)
    return (value > low + EPSILON) & (value < high - EPSILON)


def _crossing(edge: np.ndarray[Any, Any], at: int) -> tuple[int, Point] | None:
    """The last earlier piece of ``edge`` that its piece ending at ``at`` crosses, and where."""
    (x, y), (x0, y0) = edge[at], edge[at - 1]
    if at < 2 or abs(x0 - x) < EPSILON:
        return None
    ends, starts = edge[1:at], edge[: at - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (y0 - y) / (x0 - x)
        slopes = (starts[:, 1] - ends[:, 1]) / (starts[:, 0] - ends[:, 0])
        start = y - slope * x
        xs = (ends[:, 1] - slopes * ends[:, 0] - start) / (slope - slopes)
        ys = slope * xs + start
        met = _within(xs, (x, x0)) & _within(ys, (y, y0))
        met &= _within(xs, (ends[:, 0], starts[:, 0])) & _within(ys, (ends[:, 1], starts[:, 1]))
    met &= (np.abs(slope - slopes) > EPSILON) & (np.abs(starts[:, 0] - ends[:, 0]) >= EPSILON)
    found = np.flatnonzero(met)
    if not len(found):
        return None
    return int(found[-1]) + 1, (float(xs[found[-1]]), float(ys[found[-1]]))


def _back_along(edge: list[Point]) -> list[Point]:
    """The far edge from its end to its start, without the loops it makes of itself."""
    array = np.asarray(edge, float)
    kept, at = [], len(edge) - 1
    while at > 0:
        kept.append(edge[at])
        crossed = _crossing(array, at)
        if crossed is not None:
            at = crossed[0]
            kept.append(crossed[1])
        at -= 1
    return [*kept, edge[0]]


def exclusion_zone(pixels: Any, width: float, side: float) -> np.ndarray[Any, Any] | None:
    """The zone's polygon for a line through ``pixels`` (``y`` down) of a canvas whose longer
    side is ``side``; ``None`` for a line of less than a hundred, or one that goes nowhere."""
    across = int(width / 100) * STEP
    if not across or not len(pixels):
        return None
    points = _distinct(np.asarray(pixels, float) * (1.0, -1.0) / side)
    if len(points) < 2:
        return None
    polygon = [*points, *_back_along(_edge(points, across))]
    return np.asarray(polygon, float) * (1.0, -1.0) * side
