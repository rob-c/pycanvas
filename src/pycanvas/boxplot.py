"""``BOX``: ``THistPainter::PaintBoxes`` - a box in each bin, as large as its content is.

A box's side is the square root of how far the content is from the least towards the most, so
that its area is what is seen; one too small to see is half a pixel more than nothing, and is
seen. Contents below zero are measured by their size and crossed out, and on a logarithmic
scale are left out. ``BOX1`` draws each as a button, with its upper edges lit and its lower ones
in shade - the other way round for one below zero.
"""

from __future__ import annotations

import colorsys
import math
from typing import Any, NamedTuple

import numpy as np

from . import styles
from .boxes import add_boxes, area_boxes
from .colourlevels import Values, cells_of, extremes, log_ends
from .datapaint import SOLID, paint_boxes, pixels_of
from .model import lookup
from .raster import add_line
from .scene import Scene

__all__ = ["paint_box_plot"]

#: The least a box is across and up, in pixels.
LEAST = 0.51
#: How much of a button's side its edge is, and how much lighter and darker the edges are.
EDGE, LIGHT, SHADE = 0.1, 1.2, 0.7


class Sides(NamedTuple):
    """The boxes to paint, in the axes' units, and which are of contents below zero."""

    x0: Values
    x1: Values
    y0: Values
    y1: Values
    below: Values


def _scale(obj: Any, values: Values, log: bool) -> tuple[float, float] | None:
    """What contents have no box and what have a whole one, as logarithms if ``log``; nothing
    if no content has one."""
    least, most = extremes(obj, values)
    if log:
        return log_ends(least, most)
    return max(least, 0.0), max(abs(most), abs(least))


def _shares(values: Values, scale: tuple[float, float], log: bool) -> Values:
    """How much of its bin's width and height each content's box is."""
    low, high = scale
    if high <= low:
        return np.zeros_like(values)
    size = np.abs(values)
    if log:
        size = np.log10(np.where(values > 0, values, 10.0**low))
    return np.asarray(np.sqrt(np.clip((np.minimum(size, high) - low) / (high - low), 0.0, 1.0)))


def _reach(edges: Values, shares: Values, pixel: float, log: bool) -> tuple[Values, Values]:
    """Each box's two ends along an axis, about the middle of its bin."""
    middle, width = 0.5 * (edges[:-1] + edges[1:]), np.diff(edges)
    high = middle + 0.5 * shares * width
    low = 2 * middle - high
    high = np.where(high - low < LEAST * pixel, low + LEAST * pixel, high)
    if log:
        low = np.where(low > 0, low, np.finfo(float).tiny)
    return low, high


def _sides(scene: Scene, h: Any, values: Values, shares: Values) -> Sides:
    """The boxes inside the frame, the bins along x for each along y in turn."""
    cells = cells_of(h, None)
    ends = scene.ax.get_xlim(), scene.ax.get_ylim()
    frame = scene.ax.get_window_extent()
    sizes = [(b - a) / side for (a, b), side in
             zip(ends, (frame.width, frame.height), strict=True)]  # fmt: skip
    x0, x1 = _reach(cells.xedges, shares.T, sizes[0], scene.pad.logx)
    y0, y1 = _reach(cells.yedges, shares, sizes[1], scene.pad.logy)
    sides = [np.clip(side, *end) for side, end in
             zip((x0, x1, y0.T, y1.T), np.repeat(ends, 2, axis=0), strict=True)]  # fmt: skip
    keep = (shares.T > 0) & (sides[0] < sides[1]) & (sides[2] < sides[3])
    left, right, low, high = (side[keep] for side in sides)
    return Sides(left, right, low, high, (values.T < 0)[keep])


def _pixels(scene: Scene, sides: Sides) -> Values:
    """The boxes as their pixels: left, top, right, bottom."""
    first, last = pixels_of(scene, sides.x0, sides.y1), pixels_of(scene, sides.x1, sides.y0)
    return np.asarray(np.floor(np.hstack([first, last]) + 0.5), np.int64)


def _lines(scene: Scene, lines: list[Values], look: Any) -> None:
    """Lines in the histogram's own line, which no frame clips."""
    if lines and look.color:
        add_line(scene, lines, look.color, look.width, look.line_style, None, True)


def _crosses(boxes: Values) -> list[Values]:
    """What ``PaintBoxes`` draws over a box of a content below zero: its two diagonals."""
    return [box[at].reshape(-1, 2) for box in boxes for at in ([0, 3, 2, 1], [0, 1, 2, 3])]


def _outlined(scene: Scene, boxes: Values, below: Values, look: Any) -> None:
    """The boxes' outlines, each at least a pixel across and up as ``TImage`` draws one, with
    those of what is below zero crossed out."""
    ends = np.column_stack([boxes[:, :2], np.maximum(boxes[:, 2:], boxes[:, :2] + 1)])
    lines = [box[[0, 3, 2, 3, 2, 1, 0, 1, 0, 3]].reshape(-1, 2) for box in ends]
    _lines(scene, lines + _crosses(boxes[below]), look)


def _lit(colour: Any, factor: float) -> tuple[float, float, float]:
    """``GetColorBright`` and ``GetColorDark``: the colour with its lightness scaled, in whole
    255ths as ``TImageDump`` writes a colour, what is left over dropped."""
    hue, light, depth = colorsys.rgb_to_hls(*colour)
    red, green, blue = colorsys.hls_to_rgb(hue, min(factor * light, 1.0), depth)
    return _whole(red), _whole(green), _whole(blue)


def _whole(part: float) -> float:
    return math.floor(255 * part + 1e-6) / 255


def _buttons(scene: Scene, sides: Sides, colour: Any) -> None:
    """Each box in its colour inside an edge lit from the upper left."""
    boxes: list[Values] = []
    shade: list[int] = []
    for x0, x1, y0, y1, below in zip(*sides, strict=True):
        wide, high = EDGE * (x1 - x0), EDGE * (y1 - y0)
        left, right, low, top = x0 + wide, x1 - wide, y0 + high, y1 - high
        lit = [(x0, y0), (left, low), (left, top), (right, top), (x1, y1), (x0, y1)]
        shaded = [(x0, y0), (left, low), (right, low), (right, top), (x1, y1), (x1, y0)]
        for corners, kind in ((lit, 2 if below else 1), (shaded, 1 if below else 2)):
            made = area_boxes(pixels_of(scene, *zip(*corners, strict=True)))
            boxes.append(made)
            shade += [kind] * len(made)
        inner = Sides(*(np.array([one]) for one in (left, right, low, top, below)))
        boxes.append(_pixels(scene, inner))
        shade.append(0)
    if boxes:
        colours = [colour, _lit(colour, LIGHT), _lit(colour, SHADE)]
        add_boxes(scene, np.vstack(boxes), colours, shade)


def paint_box_plot(scene: Scene, layer: Any, h: Any, owner: Any, button: bool) -> None:
    """``h``'s boxes in the look of its ``layer``, measured by ``owner``: itself, or the
    histogram of the pad that it is drawn ``SAME`` as."""
    from matplotlib.colors import to_rgba

    values = cells_of(h, layer).values
    measure = values if owner is h else cells_of(owner, layer).values
    scale = _scale(owner, measure, scene.pad.logz)
    if scale is None:
        return
    shares = _shares(values, scale, scene.pad.logz)
    if scene.pad.logz:
        shares = np.where(values < 0, 0.0, shares)
    sides = _sides(scene, h, values, shares)
    boxes, look, colour = _pixels(scene, sides), layer.look, layer.look.fill
    fills, hatch, _ = styles.fill(look.fill_style or SOLID)
    if button:
        _buttons(scene, sides, scene.colors.rgba(lookup(h, "fFillColor", 0))[:3])
    elif colour is None or not fills:
        _outlined(scene, boxes, sides.below, look)
    elif hatch is None:
        add_boxes(scene, boxes, [to_rgba(colour)], np.zeros(len(sides.x0)))
        _lines(scene, _crosses(boxes[sides.below]), look)
    else:
        paint_boxes(scene, layer._replace(x0=sides.x0, x1=sides.x1, y0=sides.y0, y1=sides.y1))
