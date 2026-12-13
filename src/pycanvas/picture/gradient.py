"""A rectangle of colours running into one another, as libAfterImage draws one.

One row of 16-bit levels is made several times over, each time started a little differently,
and the rows of the picture take turns between them, which hides the steps a byte would show.
A gradient down the picture takes its levels from those rows sideways, and a slanted one takes
them shifted a little further along in each row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .levels import GOOD, Levels, kept

__all__ = ["ACROSS", "DOWN", "FALLING", "RISING", "gradient"]

#: The four directions: left to right, top to bottom, and the two diagonals.
ACROSS, DOWN, FALLING, RISING = "across", "down", "falling", "rising"

#: What each of the rows made is started with, as red, green, blue and alpha.
SEEDS = ((0, 0, 0, 0), (0xFF, 0xFF, 0xFF, 0xFF), (0x0F, 0x7F, 0x0F, 0x7F),
         (0x7F, 0x0F, 0x7F, 0x0F))  # fmt: skip

Colour = tuple[int, int, int, int]


def gradient(width: int, height: int, stops: list[tuple[float, Colour]],
             direction: str = ACROSS, quality: int = GOOD) -> Any:  # fmt: skip
    """A picture ``width`` by ``height`` whose colour passes through ``stops``, each a place
    from 0 to 1 and an RGBA colour."""
    length = {ACROSS: width, DOWN: height}.get(direction, 2 * max(width, height))
    rows = min(quality + 1, height, width)
    made = np.stack([_row(length, stops, SEEDS[at]) for at in range(rows)])
    if direction == ACROSS:
        return kept(made, quality)[np.arange(height) % rows]
    if direction == DOWN:
        return kept(_downwards(made, width), quality)
    slanted = _wide if width >= height else _tall
    picture = kept(slanted(made, width, height), quality)
    return picture[::-1] if direction == RISING else picture


def _row(length: int, stops: list[tuple[float, Colour]], seed: Colour) -> Levels:
    """One row of levels from stop to stop, black where there is none."""
    row = np.zeros((length, 4), np.int64)
    start = 0
    for (place, before, after) in _stretches(stops):
        steps = min(int(place * float(length) - float(start)), length - start)
        if steps > 0:
            for channel in range(4):
                row[start : start + steps, channel] = _run(
                    before[channel] << 8, after[channel] << 8, seed[channel], steps)  # fmt: skip
            start += steps
    return row


def _stretches(stops: list[tuple[float, Colour]]) -> list[tuple[float, Colour, Colour]]:
    """The stops in the order they are passed, each with the colour before it: the next is
    always the one least far on, and of two in one place the one listed nearer the last."""
    left = dict(enumerate(stops))
    first = next((at for at, (place, _) in left.items() if place <= 0.0), None)
    at, colour = 0, (0, 0, 0, 0xFF)
    if first is not None:
        at, colour = first, left.pop(first)[1]
    place, found = 0.0, []
    while ahead := [one for one in left if left[one][0] >= place]:
        at = _next(left, ahead, at)
        place, after = left.pop(at)
        found.append((place, colour, after))
        colour = after
    return found


def _next(left: dict[int, Any], ahead: list[int], last: int) -> int:
    best = ahead[0]
    for one in ahead[1:]:
        if left[best][0] > left[one][0] or (best - last) ** 2 > (one - last) ** 2:
            best = one
    return best


def _run(start: int, stop: int, seed: int, steps: int) -> list[int]:
    """Levels from one to another, each carrying on half of what the last dropped."""
    step = int(((stop << 8) - (start << 8)) / steps)
    if step == 0:
        return [start] * steps
    level, out = (start << 8) + min(step, seed << 8), []
    for _ in range(steps):
        out.append(level >> 8)
        level += ((level & 0xFF) >> 1) + step
    return out


def _downwards(made: Levels, width: int) -> Levels:
    """Each level of the rows laid across the picture, the pixels of a row taking turns
    between them; a row all are the same in is kept at a byte."""
    ahead = np.zeros_like(made)
    ahead[:, :-1] = (made[:, 1:] & 0xFF) >> 1
    carried = made + ahead
    carried[:, :-1] = np.where(carried[:, :-1] > 0xFFFF, 0xFF00, carried[:, :-1])
    turns = carried[np.arange(width) % len(made)].transpose(1, 0, 2)
    same = (carried == carried[:1]).all(axis=0)[:, None, :]
    return np.where(same, turns & 0xFF00, turns)


def _turns(bigger: int, smaller: int) -> list[int]:
    """Where along the bigger side each step of the smaller is, by Bresenham's walk."""
    over, found = -(bigger >> 1), []
    for at in range(bigger):
        over += smaller
        if over << 1 >= bigger:
            found.append(at)
            over -= bigger
    return found


def _wide(made: Levels, width: int, height: int) -> Levels:
    """Each row of the picture is the next row made, from further along."""
    return np.stack([made[row % len(made), start : start + width]
                     for row, start in enumerate(_turns(width, height))])  # fmt: skip


def _tall(made: Levels, width: int, height: int) -> Levels:
    """Each pixel is from the next row made, its column's start and its row along it."""
    starts = np.asarray(_turns(height, width)) + 1
    starts = np.concatenate([starts, np.full(width - len(starts), height)])
    turn = np.arange(width * height).reshape(height, width) % len(made)
    return made[turn, np.arange(height)[:, None] + starts]
