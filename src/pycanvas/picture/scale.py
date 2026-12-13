"""A picture made larger or smaller, as libAfterImage resamples one.

Bresenham's walk says how many pixels of the larger side each of the smaller stands for.
Going down, those are averaged; going up, the ones put between two pixels are drawn from four
in a row - the two and those either side of them - by whole-number formulas that differ for
one, two, and more pixels between - or, at the poorest quality, only repeated.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .levels import BEST, GOOD, POOR, Levels, kept

__all__ = ["scaled"]


def scaled(rgba: Any, width: int, height: int, quality: int = GOOD) -> Any:
    """The picture resampled to ``width`` by ``height``, neither of which is under two."""
    width, height = max(width, 2), max(height, 2)
    pixels = np.asarray(rgba).astype(np.int64)
    rows = _across(pixels, width, quality)
    tall = len(pixels)
    if height <= tall:
        counts = _shares(tall, height, 1)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        return kept(np.add.reduceat(rows, starts, axis=0), quality, counts)
    if tall <= 3 or quality == POOR:
        return _repeated(kept(rows, quality), _shares(tall, height, 0), quality)
    return kept(_up(rows, _shares(tall, height, 1)), quality)


def _repeated(rows: Any, counts: Any, quality: int) -> Any:
    """Each row as many times over as it stands for. At its best quality the library keeps a
    row back until the next is ready, and by then has moved on to the last of the rows it was
    for: so each comes that much late, and those before the first are left black."""
    if quality != BEST:
        return np.repeat(rows, counts, axis=0)
    late = np.full((int(counts[0]) - 1, *rows.shape[1:]), (0, 0, 0, 255), np.uint8)
    return np.concatenate([late, np.repeat(rows, [*counts[1:], 1], axis=0)])


def _shares(size: int, to: int, tail: int) -> Any:
    """How many of the larger number each of the smaller stands for. Going up, the last is
    kept apart by ``tail`` and stands for one."""
    smaller, bigger = min(size, to), max(size, to)
    if smaller <= 1:
        return np.array([bigger])
    if smaller == bigger:
        return np.ones(smaller, np.int64)
    if size >= to or not tail:
        if smaller == 2:
            return np.array([bigger - bigger // 2, bigger // 2])
        return _walked(smaller, bigger)
    if smaller == 2:
        return np.array([bigger - 1, 1])
    return np.append(_walked(smaller - 1, bigger - 1), 1)


def _walked(smaller: int, bigger: int) -> Any:
    counts, at, over = np.zeros(smaller, np.int64), 0, -(bigger // 2)
    for _ in range(bigger):
        counts[at] += 1
        over += smaller
        if over + over >= bigger:
            at += 1
            over -= bigger
    return counts


def _across(pixels: Any, width: int, quality: int) -> Levels:
    """Each row resampled, as 16-bit levels."""
    wide = pixels.shape[1]
    if width == wide:
        return pixels << 8
    counts = _shares(wide, width, int(quality != POOR))
    if width < wide:
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        sums = np.add.reduceat(pixels, starts, axis=1)
        return (sums << 8) // counts[None, :, None]
    if wide == 1 or quality == POOR:
        return np.repeat(pixels << 8, counts, axis=1)
    return _widened(pixels, counts, _steps(width, wide))


def _steps(width: int, wide: int) -> int:
    """The most pixels any one becomes, by which the library chooses its formula."""
    most = width // (wide - 1) + 1
    return most + 1 if most * (wide - 1) < width else most


def _widened(pixels: Any, counts: Any, most: int) -> Levels:
    out = np.empty((len(pixels), int(counts.sum()), 4), np.int64)
    at = 0
    for x, count in enumerate(counts[:-1]):
        four = [pixels[:, min(max(x + off, 0), pixels.shape[1] - 1)] for off in (-1, 0, 1, 2)]
        for column in _between(four, int(count), most):
            out[:, at] = column
            at += 1
    out[:, at] = pixels[:, -1] << 8
    return out


def _between(four: list[Any], count: int, most: int) -> list[Any]:
    """A pixel and those put between it and the next, from it and three round it."""
    before, here, there, beyond = four
    if most > 3:
        return _along(four, count)
    if count == 1:
        return [here << 8]
    if count == 2:
        # In a row where others become three, the library leaves out the pixel beyond.
        end = there if most == 3 else beyond
        return [here << 8, np.maximum(5 * here + 5 * there - before - end, 0) << 5]
    first = np.maximum(5 * here + 3 * there - before - beyond, 0)
    second = np.maximum(3 * here + 5 * there - before - there, 0)
    return [here << 8, (first << 8) // 6, (second << 8) // 6]


def _along(four: list[Any], count: int) -> list[Any]:
    before, here, there, beyond = four
    total = (2 * count + 1) * here + there - before - beyond
    step = 2 * (there - here)
    return [(np.maximum(total + at * step, 0) << 7) // count for at in range(count)]


def _share(number: Any, by: int) -> Any:
    """Divided as C divides numbers without a sign, in which one under nothing is huge."""
    return (number & 0xFFFFFFFF) // by


def _towards_nothing(number: Any, by: int) -> Any:
    """Divided as C divides whole numbers, what is left over dropped."""
    return np.sign(number) * (abs(number) // by)


def _up(rows: Levels, counts: Any) -> Levels:
    """Rows put between rows, by the formulas' other form, from levels already widened."""
    last = len(rows) - 1
    four = [rows[min(max(at, 0), last)] for at in range(-1, 3)]
    out = []
    for row in range(last):
        made = _rows_between(four, int(counts[row]))
        out += made
        # Past the last row the library has none to read, and goes round to the place of the
        # one four before, which the rows it last put between are made in.
        stale = made[-1] if len(made) > 1 else four[0]
        four = [*four[1:], rows[row + 3] if row + 3 <= last else stale]
    return np.stack([*out, rows[last]])


def _rows_between(four: list[Any], count: int) -> list[Any]:
    before, here, there, beyond = four
    if count == 1:
        return [here]
    if count == 2:
        return [here, (here + there) >> 1]
    if count == 3:
        # The first of the two is made in the place of the row before, and the second from it.
        first = _share(5 * here + 3 * there - before - beyond, 6)
        return [here, first, _share(3 * here + 5 * there - first - beyond, 6)]
    total = _share((2 * count + 1) * here + there - before - beyond, 2 * count)
    step = _towards_nothing(2 * (there - here), 2 * count)
    return [here, *(total + at * step for at in range(count - 1))]
