"""How a picture's levels are kept while it is worked on, and how they are brought back to bytes.

libAfterImage works on 16-bit levels, a byte's value times 256, and puts the result back in
bytes. What the low byte held is not thrown away: at its usual quality half of it goes on to the
next pixel of the row, and at its best it is spread over the pixel to the right and three of the
row below, as Floyd and Steinberg spread it. A picture that has been through an operation is
therefore not the operation rounded pixel by pixel, and this is where the difference is made.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["BEST", "DRAFT", "GOOD", "POOR", "kept", "widened"]

#: The library's qualities: the first two drop what is lost, the third carries it along the
#: row, the last spreads it over two rows.
POOR, DRAFT, GOOD, BEST = range(4)

Levels = Any


def widened(rgba: Any) -> Levels:
    """Bytes as 16-bit levels."""
    return np.asarray(rgba).astype(np.int64) << 8


def kept(levels: Levels, quality: int = GOOD, ratio: Any = 1) -> Any:
    """16-bit levels as bytes; each row is first divided by its ``ratio``, for a row that is
    a sum of several."""
    levels = np.asarray(levels, np.int64)
    ratios = np.broadcast_to(np.asarray(ratio, np.int64), (len(levels),))
    if quality == BEST:
        return _spread(levels // ratios[:, None, None])
    if quality in (POOR, DRAFT):
        return (_limited(levels // ratios[:, None, None]) >> 8).astype(np.uint8)
    return _carried(levels, ratios)


def _limited(levels: Any) -> Any:
    """Within 0 to 65535: a level over it is brought to the most there is, and one so far over
    that it must have gone under nothing, in 32 bits without a sign, to nothing."""
    levels = np.asarray(levels) & 0xFFFFFFFF
    return np.where(levels & 0x7F000000, 0, np.where(levels > 0xFFFF, 0xFFFF, levels))


def _carried(levels: Any, ratios: Any) -> Any:
    """Half of what each pixel lost added to the next of its row, before that is divided."""
    out = np.empty(levels.shape, np.uint8)
    lost = np.zeros((len(levels), levels.shape[2]), np.int64)
    for x in range(levels.shape[1]):
        level = _limited((levels[:, x] + lost) // ratios[:, None])
        out[:, x] = level >> 8
        lost = (level & 0xFF) >> 1
    return out


def _spread(levels: Any) -> Any:
    """What each pixel lost spread 7 sixteenths to the right and 3, 5 and 1 below it.

    A pixel waits for the one left of it and for three above, so all those ``x + 2y`` along
    can be done together. The last row, with none below it, only carries along itself.
    """
    rows, columns, channels = levels.shape
    if rows > 1:
        work = np.zeros((rows, columns + 2, channels), np.int64)
        work[:, 1:-1] = levels
        lost = np.zeros((rows, columns + 2, channels), np.int64)
        out = np.empty(levels.shape, np.uint8)
        for step in range(columns + 2 * (rows - 2)):
            y = np.arange(max(0, (step - columns + 2) // 2), min(rows - 2, step // 2) + 1)
            x = step - 2 * y
            out[y, x], lost[y, x + 1] = _diffused(_above(work, lost, y, x), lost[y, x])
        last = _above(work, lost, np.full(columns, rows - 1), np.arange(columns))[None]
        return np.concatenate([out[:-1], _last(last)])
    return _last(levels)


def _above(work: Any, lost: Any, y: Any, x: Any) -> Any:
    """The levels of some pixels with what the row above them lost."""
    if not y.any():
        return work[y, x + 1]
    above = np.maximum(y - 1, 0)
    come = ((lost[above, x + 2] * 3) >> 4) + ((lost[above, x + 1] * 5) >> 4)
    return work[y, x + 1] + (come + (lost[above, x] >> 4)) * (y > 0)[:, None]


def _diffused(levels: Any, left: Any) -> tuple[Any, Any]:
    """Pixels' bytes, and what each lost."""
    level = _limited(levels) + ((left * 7) >> 4)
    return np.minimum(level >> 8, 255), level & 0xFF


def _last(levels: Any) -> Any:
    out = np.empty(levels.shape, np.uint8)
    lost = np.zeros((len(levels), levels.shape[2]), np.int64)
    for x in range(levels.shape[1]):
        level = _limited(levels[:, x]) + lost
        out[:, x] = np.minimum(level >> 8, 255)
        lost = (level & 0xFF) >> 1
    return out
