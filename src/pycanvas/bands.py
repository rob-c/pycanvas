"""Triangles cut into bands of colour, all of a surface's at once.

``TPainter3dAlgorithms::FillPolygon`` walks round each triangle once for every level that
crosses it, and ``FindPartEdge`` keeps of each side the part between two levels. The walk is the
same for every triangle and every band, so it is made once here for all of them together.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

__all__ = ["Parts", "banded"]

Array = np.ndarray[Any, Any]


class Parts(NamedTuple):
    """The polygons triangles are cut into: their corners end to end, how many each has, the
    triangle each is of, and the band - 0 below the first level."""

    points: Array
    counts: Array
    triangle: Array
    band: Array


def banded(corners: Array, values: Array, starts: list[float]) -> Parts:
    """Each triangle of ``corners`` - three points - cut where its ``values`` cross ``starts``,
    from its lowest band up."""
    levels = np.asarray(starts, float)
    first = np.searchsorted(levels, values.min(axis=1), side="left")
    last = np.searchsorted(levels, values.max(axis=1), side="right")
    many = last - first + 1
    triangle = np.repeat(np.arange(len(values)), many)
    band = np.arange(len(triangle)) - np.repeat(np.cumsum(many) - many, many) + first[triangle]
    ends = np.concatenate([[-np.inf], levels, [np.inf]])
    low, high = ends[band], ends[band + 1]
    made, kept = [], []
    for side in range(3):
        after = (side + 1) % 3
        ends_at = corners[triangle, side], corners[triangle, after]
        points, there = _side(*ends_at, values[triangle, side], values[triangle, after], low, high)
        made += points
        kept += there
    shown = np.column_stack(kept)
    shown[shown.sum(axis=1) < 3] = False
    counts = shown.sum(axis=1)
    whole = counts > 0
    return Parts(np.stack(made, axis=1)[shown], counts[whole], triangle[whole], band[whole])


def _side(one: Array, two: Array, f1: Array, f2: Array, low: Array,
          high: Array) -> tuple[list[Array], list[Array]]:  # fmt: skip
    """``FindPartEdge``: a side's first corner if it is in the band, then where the side crosses
    into or out of it, in the order it does - and whether each of the three is there."""
    falling = f1 > f2
    points, there = [one], [(low <= f1) & (f1 <= high)]
    least, most = np.minimum(f1, f2), np.maximum(f1, f2)
    for level in (np.where(falling, high, low), np.where(falling, low, high)):
        crossed = (least < level) & (level < most)
        share = np.zeros(len(level))
        np.divide(level - f1, f2 - f1, out=share, where=crossed)
        points.append(one + share[:, None] * (two - one))
        there.append(crossed)
    return points, there
