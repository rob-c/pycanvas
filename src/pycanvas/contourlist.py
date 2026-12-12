"""Contour lines joined end to end: the curves ``THistPainter`` makes of its segments.

The segments a contour is painted from come cell by cell. ``CONT LIST`` sorts those of a level
into curves, adding to either end whichever segment goes on from it, until none does; the next
curve starts with the first segment left. The levels are given out with those below zero first,
from the highest of them down, and then the others from the lowest up.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .contour import contour_segments

__all__ = ["contour_curves", "joined", "level_order"]

#: A segment, as its two ends.
Segment = tuple[tuple[float, float], tuple[float, float]]


def level_order(levels: list[float]) -> list[int]:
    """The levels' places in the order their curves are kept: below zero downwards, then up."""
    first = next((at for at, level in enumerate(levels) if level >= 0), len(levels))
    return [*range(first - 1, -1, -1), *range(first, len(levels))]


def joined(segments: list[Segment], corner: tuple[float, float]) -> list[list[Any]]:
    """The curves a level's segments make, as ROOT's passes over them find them.

    A segment used up is moved to the frame's ``corner``, which is also how one is known to be
    left: one with an end on the frame's lower or left edge is not started from, as in ROOT.
    """
    left: list[Segment | None] = list(segments)
    curves, start = [], 0
    while start >= 0 and left:
        curves.append(_grown(left, start))
        start = next((at for at, one in enumerate(left) if at and _startable(one, corner)), -1)
    return curves


def _startable(segment: Segment | None, corner: tuple[float, float]) -> bool:
    return segment is not None and segment[0][0] != corner[0] and segment[0][1] != corner[1]


def _grown(left: list[Segment | None], start: int) -> list[Any]:
    """One curve, from the segment at ``start``: each pass adds what goes on from its ends."""
    first = left[start]
    assert first is not None
    before: list[Any] = [first[0]]  # towards the start, the last of them outermost
    after: list[Any] = [first[1]]
    left[start] = None
    adding = True
    while adding:
        adding = False
        for at in range(1, len(left)):
            adding = _added(left, at, before, after) or adding
    return [*reversed(before), *after]


def _added(left: list[Segment | None], at: int, before: list[Any], after: list[Any]) -> bool:
    """Whether the segment at ``at`` went onto an end, which takes it out of what is left."""
    segment = left[at]
    if segment is None:
        return False
    if segment[0] == after[-1]:
        after.append(segment[1])
    elif segment[1] == before[-1]:
        before.append(segment[0])
    else:
        return False
    left[at] = None
    return True


def contour_curves(xs: Any, ys: Any, values: np.ndarray[Any, Any], levels: list[float],
                   corner: tuple[float, float]) -> list[tuple[int, list[Any]]]:  # fmt: skip
    """Each level's place and its curves, in the order ROOT's list of contours has them."""
    found: dict[int, list[Segment]] = {at: [] for at in range(len(levels))}
    for start, end in contour_segments(xs, ys, values, levels):
        found[start.level].append(((start.x, start.y), (end.x, end.y)))
    return [(at, joined(found[at], corner)) for at in level_order(levels)]
