"""``TPaletteAxis``: the scale beside what is drawn in the palette's colours.

It is the levels the colours stand for, painted as boxes one on another - a hundredth of the
pad into the right margin and a twentieth of the pad wide, as ``PaintPalette`` makes it, or
wherever a saved or moved one is - with an axis up their right side in the attributes of the
histogram's z axis. One wider than it is tall lies down, with its axis along its bottom. Drawn
with ``CJUST`` it has no axis: each level is ticked where it starts, and labelled with its value.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np

from .axis import Axis, paint_axis
from .boxes import add_boxes
from .colourlevels import Levels, shades
from .dressing import axis_of, draw_painted, text_width
from .latex import paint_latex
from .model import lookup
from .raster import add_line
from .scene import Scene
from .text import nint

__all__ = ["paint_scale"]

#: Where ``PaintPalette`` puts a scale: how far right of the frame it starts and ends, and how
#: far from the pad's edge one that would leave the pad is stopped, as fractions of the pad.
GAP, WIDTH, SHORT = 0.005, 0.05, 0.0005
#: How many of its labels' heights a ``CJUST`` scale leaves between one label and the next.
CROWDED = 1.5

Corners = tuple[float, float, float, float]


def _corners(scene: Scene, saved: Any) -> Corners:
    """Where the scale is, in fractions of the pad: its ``TPaletteAxis``'s place, or ROOT's."""
    _left, right, bottom, top = scene.pad.margins
    if saved is None:
        x1, x2 = 1 - right + GAP, 1 - right + WIDTH
        return x1, bottom, x2 if x2 <= 1 else 1 - SHORT, 1 - top
    names = ("fX1NDC", "fY1NDC", "fX2NDC", "fY2NDC")
    x0, y0, x1, y1 = (float(lookup(saved, name, 0.0)) for name in names)
    return x0, y0, x1, y1


def _lying(corners: Corners) -> bool:
    """Whether the scale lies down: it is wider than it is tall."""
    x1, y1, x2, y2 = corners
    return x2 - x1 > y2 - y1


def _along(corners: Corners, share: float) -> float:
    """How far across the pad, or up it, ``share`` of the way along the scale is."""
    x1, y1, x2, y2 = corners
    return x1 + share * (x2 - x1) if _lying(corners) else y1 + share * (y2 - y1)


def _scaled(levels: Levels) -> Levels:
    """The scale ``TPaletteAxis::Paint`` graduates when there is no range: a tenth either way."""
    if levels.high > levels.low:
        return levels
    room = levels.low * 0.1 or 0.1
    return levels._replace(low=levels.low - room, high=levels.high + room)


def _strips(levels: Levels, scale: Levels) -> list[tuple[int, int, float, float]]:
    """Each level on the scale: which it is, its colour's rank, and where it starts and ends."""
    starts = levels.widened(0.01).starts()
    span = scale.high - scale.low
    made = []
    for at, start in enumerate(starts):
        end = starts[at + 1] if at + 1 < len(starts) else scale.high
        if end <= scale.low:
            continue
        start = max(start, scale.low)
        rank = at if levels.user else int(0.01 + (start - scale.low) * scale.number / span)
        made.append((at, rank, (start - scale.low) / span, (end - scale.low) / span))
    return made


def paint_scale(scene: Scene, levels: Levels, zaxis: Any, saved: Any = None,
                just: bool = False) -> None:  # fmt: skip
    """``TPaletteAxis::Paint``: the levels as boxes up the scale, and its axis beside them -
    or, ``just``, the levels themselves, as ``CJUST`` labels them."""
    corners = _corners(scene, saved)
    scale = _scaled(levels)
    strips = _strips(levels, scale)
    colours, shade = shades(scene, levels, np.array([rank for _, rank, _, _ in strips], int))
    boxes = [_strip_box(scene, corners, low, high) for _, _, low, high in strips]
    add_boxes(scene, np.array(boxes, np.int64).reshape(-1, 4), colours, shade)
    if just:
        x1, y1, x2, y2 = corners
        look = axis_of(zaxis, x0=x1, y0=y1, x1=x2, y1=y2, wmin=scale.low, wmax=scale.high)
        _justified(scene, corners, levels, strips, look)
    else:
        _graduated(scene, corners, scale, zaxis)


def _strip_box(scene: Scene, corners: Corners, low: float, high: float) -> list[int]:
    """The pixels of the part of the scale between two places along it: up it, or across."""
    x1, y1, x2, y2 = corners
    start, end = _along(corners, low), _along(corners, high)
    if _lying(corners):
        (x1, x2) = (start, end)
    else:
        (y1, y2) = (start, end)
    left, right = scene.pixel(x1, y1), scene.pixel(x2, y2)
    return [nint(left[0]), nint(right[1]), nint(right[0]), nint(left[1])]


def _graduated(scene: Scene, corners: Corners, scale: Levels, zaxis: Any) -> None:
    """The axis up the right of the scale, or along the bottom of one that lies down: the z
    axis's primary divisions alone, its ticks inwards and its labels outside."""
    x1, y1, x2, y2 = corners
    lying = _lying(corners)
    ends = {"x0": x1 if lying else x2, "y0": y1, "x1": x2, "y1": y1 if lying else y2}
    low, high = (10.0**scale.low, 10.0**scale.high) if scale.log else (scale.low, scale.high)
    axis = axis_of(zaxis, wmin=low, wmax=high, pad=scene.pixels, width=text_width(scene), **ends)
    ndiv = abs(axis.ndiv)
    chopt = "S+L" + ("N" if axis.ndiv < 0 else "") + ("G" if scale.log else "")
    axis = replace(axis, ndiv=ndiv % 100 + ndiv // 1000000 * 1000000, chopt=chopt,
                   title=axis.title.split(";")[0])  # fmt: skip

    def pixel(u: float, v: float) -> tuple[int, int]:
        """A point of NDC in the whole pixels ``PaintAxis`` measures its title's angle in."""
        px, py = scene.pixel(u, v)
        return nint(px), nint(py)

    draw_painted(scene, paint_axis(axis, pixel), axis)


def _justified(scene: Scene, corners: Corners, levels: Levels,
               strips: list[tuple[int, int, float, float]], axis: Axis) -> None:  # fmt: skip
    """``CJUST``: a line along the scale, a tick where each level starts and the last ends, and
    beside it the value there - unless the label below is closer than one and a half of it."""
    left, right, bottom, top = scene.pad.margins
    wide, tall = 1 - right - left, 1 - top - bottom
    lying, starts = _lying(corners), levels.starts()
    marks = [(_along(corners, low), _value(levels, starts[at])) for at, _, low, _ in strips]
    marks.append((_along(corners, 1.0), _value(levels, levels.high)))

    def beside(at: float, off: float) -> tuple[float, float]:
        """The pixel ``off`` the scale's axis, at a place along it."""
        return scene.pixel(*((at, corners[1] - off) if lying else (corners[2] + off, at)))

    colour, tick = scene.colors.rgb(axis.line_color), axis.tick_size * wide
    add_line(scene, [beside(marks[0][0], 0.0), beside(marks[-1][0], 0.0)], colour)
    for at, _ in marks:
        add_line(scene, [beside(at, -tick), beside(at, 0.0)], colour)
    attributes = {"font": axis.label_font, "size": axis.label_size, "color": axis.label_color,
                  "align": 23 if lying else 12, "angle": 0.0}  # fmt: skip
    for at, value in _uncrowded(marks, CROWDED * axis.label_size * tall):
        paint_latex(scene, f"{value:g}", beside(at, axis.label_offset * wide), attributes)


def _uncrowded(marks: list[tuple[float, float]], room: float) -> Iterator[tuple[float, float]]:
    """The marks more than ``room`` past the last one labelled."""
    last = float("-inf")
    for at, value in marks:
        if at - last > room:
            yield at, value
            last = at


def _value(levels: Levels, level: float) -> float:
    """What a level is worth: itself, or ten to it on a logarithmic scale."""
    return float(10.0**level) if levels.log else level
