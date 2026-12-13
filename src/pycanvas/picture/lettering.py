"""Text written into a picture from a font's file, a character at a time.

A character's edge is shaded in five steps and no more, from the mean of what it is written
over to the colour it is written in - and the steps between are not opaque, so the edge is
only seen where the picture is drawn without its opacity.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from ..fonts import face_file, flags
from .edit import blend

__all__ = ["draw_text"]

Colour = tuple[int, int, int, int]
Box = tuple[int, int, int, int]
#: How much of the em's next pixel FreeType's 26.6 numbers count.
PART = 64


def draw_text(rgba: Any, text: str, font: str, size: int, at: tuple[int, int], colour: Colour,
              within: Box | None = None) -> None:  # fmt: skip
    """``text`` with its top left corner at ``at``, ``size`` pixels to the em, where it is
    ``within`` the left, top, right and bottom given, if they are."""
    letters = list(_letters(text, font, size))
    bottoms, tops = ([one[at] for one in letters] for at in (2, 3))
    rise = max(tops, default=0) + max(-min(bottoms, default=0), 0)
    tall, wide = rgba.shape[:2]
    left, top, right, bottom = within if within is not None else (0, 0, wide, tall)
    inside = max(left, 0), max(top, 0), min(right, wide), min(bottom, tall)
    for cover, x, _, high in letters:
        _press(rgba, cover, at[0] + x, at[1] + rise - high, colour, inside)


def _letters(text: str, path: str, size: int) -> Iterator[tuple[Any, int, int, int]]:
    """How far each character covers each pixel, from 0 to 255, with the pixel it starts at
    and the rows of its bottom and its top, up from the line it is written on."""
    plain, unfitted = flags()
    font = face_file(path)
    font.set_size(float(size), 72.0)
    along, before = 0, 0
    for char in text:
        index = font.get_char_index(ord(char))
        if not index:
            continue
        along += int(font.get_kerning(before, index, unfitted)) if before else 0
        glyph = font.load_glyph(index, plain)
        corners, codes = font.get_path()
        if len(corners):
            yield _covered(corners + np.array([along / PART, 0.0]), codes)
        along += glyph.horiAdvance
        before = index


def _covered(corners: Any, codes: Any) -> tuple[Any, int, int, int]:
    """An outline's share of each pixel of the box of pixels its points are in."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D

    left, low = (int(side) for side in np.floor(corners.min(axis=0)))
    right, high = (int(side) for side in np.ceil(corners.max(axis=0)))
    wide, tall = max(right - left, 1), max(high - low, 1)
    paper: Any = RendererAgg
    page = paper(wide, tall, 72.0)
    pen = page.new_gc()
    pen.set_linewidth(0.0)
    pen.set_snap(False)
    page.draw_path(pen, Path(corners, codes), Affine2D().translate(-left, -low), (0.0, 0.0, 0.0))
    return np.asarray(page.buffer_rgba())[..., 3].copy(), left, low, low + tall


def _seen(xs: Any, ys: Any, inside: Box) -> Any:
    left, top, right, bottom = inside
    return (xs >= left) & (xs < right) & (ys >= top) & (ys < bottom)


def _press(rgba: Any, cover: Any, x: int, y: int, colour: Colour, inside: Box) -> None:
    """One character laid on the picture with its corner at a pixel."""
    ys, xs = np.mgrid[y : y + cover.shape[0], x : x + cover.shape[1]]
    there = _seen(xs, ys, (0, 0, rgba.shape[1], rgba.shape[0]))
    under = rgba[ys[there], xs[there], :3].astype(np.int64).sum(axis=0) // cover.size
    steps = np.minimum(((cover.astype(np.int64) + 10) * 5) >> 8, 4)
    seen = _seen(xs, ys, inside)
    ink = np.array(colour[:3])
    for step in range(1, 5):
        places = seen & (steps == step)
        shade = (ink * step + under * (4 - step)) >> 2
        red, green, blue = (int(level) for level in shade)
        rows, columns = ys[places], xs[places]
        if colour[3] == 255:
            rgba[rows, columns] = red, green, blue, 255 if step == 4 else 0
        else:
            ends = (red, green, blue, colour[3] if step == 4 else 0)
            rgba[rows, columns] = blend(rgba[rows, columns], ends)
