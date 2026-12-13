"""Pictures turned, cut, tiled, and drawn on: what is done to one pixel by pixel.

A picture is an array of bytes, a row for each row from the top, each pixel red, green, blue
and opacity. What gives another picture returns a new one; what draws on one changes it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import raster
from . import hues
from .levels import GOOD, kept, widened

__all__ = ["cropped", "draw_line", "fill_rectangle", "mirrored", "recoloured", "tiled", "turned"]

Colour = tuple[int, int, int, int]


def turned(rgba: Any, quarters: int) -> Any:
    """Turned anticlockwise by quarters of a circle."""
    return np.rot90(rgba, quarters % 4).copy()


def mirrored(rgba: Any, upside_down: bool) -> Any:
    """Its rows, or else its columns, the other way round."""
    return (rgba[::-1] if upside_down else rgba[:, ::-1]).copy()


def tiled(rgba: Any, width: int, height: int, start: tuple[int, int] = (0, 0),
          tint: Colour | None = None, quality: int = GOOD) -> Any:  # fmt: skip
    """A plane covered with the picture, from ``start`` of it: ``width`` by ``height``.

    A ``tint`` multiplies each channel: 0x7F, or near enough, leaves it as it is.
    """
    tall, wide = rgba.shape[:2]
    out = rgba[np.ix_((np.arange(height) + start[1]) % tall, (np.arange(width) + start[0]) % wide)]
    if tint is None:
        return out
    return kept(out.astype(np.int64) * [256 if c == 0x7F else c << 1 for c in tint], quality)


def cropped(rgba: Any, x: int, y: int, width: int, height: int) -> Any:
    """The part of the picture with its top left at ``(x, y)``."""
    return rgba[y : y + height, x : x + width].copy()


def recoloured(rgba: Any, hue: int, radius: int, turn: int, saturation: int, value: int,
               quality: int = GOOD) -> Any:  # fmt: skip
    """The colours near a hue turned, and made fuller or lighter by percentages."""
    levels = widened(rgba)
    levels[..., :3] = hues.adjusted(levels[..., :3], hue, radius, turn, saturation, value)
    return kept(levels, quality)


def blend(under: Any, colour: Colour) -> Any:
    """Bytes with a colour laid on them as far as it is opaque."""
    alpha = colour[3]
    if alpha == 255:
        return np.array(colour, np.uint8)
    under = under.astype(np.int64)
    mixed = (under * (255 - alpha) + np.array(colour) * alpha) >> 8
    mixed[..., 3] = ((under[..., 3] * (255 - alpha)) >> 8) + alpha
    return mixed.astype(np.uint8)


def fill_rectangle(rgba: Any, colour: Colour, x: int, y: int, width: int, height: int,
                   over: bool = False) -> None:  # fmt: skip
    """A rectangle of one colour, put in place of what is there, or laid ``over`` it."""
    place = np.s_[max(y, 0) : max(y + height, 0), max(x, 0) : max(x + width, 0)]
    rgba[place] = blend(rgba[place], colour) if over else colour


def _short_of_the_end(
    start: tuple[int, int], stop: tuple[int, int], thick: int, shape: tuple[int, ...]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """A line's ends, those of a level or an upright one moved to where libAfterImage puts it."""
    moved = [0, 0]
    for way, size in ((0, shape[1]), (1, shape[0])):
        if start[way] == stop[way]:
            first = start[way] - (thick >> 1 if thick > 1 else 0)
            moved[way] = min(size - thick - 1 - first, 0)
    return ((start[0] + moved[0], start[1] + moved[1]), (stop[0] + moved[0], stop[1] + moved[1]))


def draw_line(rgba: Any, start: tuple[int, int], stop: tuple[int, int], colour: Colour,
              thick: int = 1) -> None:  # fmt: skip
    """A line from pixel to pixel, as the canvas draws one. A thin one that slopes has its
    first pixel laid on twice, which shows where the colour is not opaque; a level or an
    upright one that would reach the last row or column is put just short of it."""
    start, stop = _short_of_the_end(start, stop, max(thick, 1), rgba.shape)
    xs, ys = (np.asarray(one, np.int64) for one in raster.segment_pixels(*start, *stop, thick))
    inside = (xs >= 0) & (ys >= 0) & (xs < rgba.shape[1]) & (ys < rgba.shape[0])
    places = np.unique(np.stack([ys[inside], xs[inside]]), axis=1)
    rgba[places[0], places[1]] = blend(rgba[places[0], places[1]], colour)
    wide, tall = abs(stop[0] - start[0]), abs(stop[1] - start[1])
    if thick <= 1 and wide and tall:
        along = int(tall > wide)
        x, y = stop if start[along] > stop[along] else start
        fill_rectangle(rgba, colour, x, y, 1, 1, over=True)
