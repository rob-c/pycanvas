"""``COL``: a histogram's cells in the colours of their levels, as ``THistPainter`` paints them.

ROOT shades a cell by its level, not by its value: ``PaintColorLevels`` cuts the range from
the histogram's minimum - an empty bin's nothing among the contents - to its maximum into
``gStyle``'s twenty levels, or as many as ``SetContour`` asked for, or at the levels it was
given, and gives each level the colour that far along the palette. The cell is a box of whole
pixels, from the pixel its low edge is on up to, and not on, the pixel of its high edge, so
neighbours never overlap; one thinner than a pixel is a pixel wide, and the last painted shows.

:mod:`~.paletteaxis` paints the same levels as the scale ``COLZ`` has beside it.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from pyhist.hist import Histogram
from pyhist.profile import Profile
from pymaths.contraction import fmuladd

from .boxes import add_boxes
from .extents import shown_bins
from .model import lookup
from .scene import Scene

__all__ = ["CONTOURS", "Cells", "Levels", "cells_of", "levels_of", "paint_cells", "shades"]

#: ``fMinimum`` and ``fMaximum`` of a histogram given neither.
UNSET = -1111
#: ``TH1::kUserContour``: the bit of a histogram told its levels, and not how many.
USER_CONTOUR = 1 << 10
#: The first level ``TF2::SetContour`` keeps of a function told only how many to have.
UNSET_LEVEL = -9999
#: ``gStyle``'s ``fNumberContours``.
CONTOURS = 20

Values = np.ndarray[Any, Any]


class Cells(NamedTuple):
    """The bins to shade: their edges, their contents, x first, and which are not painted -
    ``blank`` never, and ``empty`` unless the scale goes below zero."""

    xedges: Values
    yedges: Values
    values: Values
    blank: Values
    empty: Values


class Levels(NamedTuple):
    """The z scale cut into levels: its ends - logarithms, on a logarithmic one - and how many
    levels there are between them, or where each starts if the histogram was told."""

    low: float
    high: float
    number: int
    user: tuple[float, ...]
    log: bool

    def ranks(self, values: Values) -> Values:
        """The level each value is on, from zero: below it for one under the first."""
        if self.user:
            return np.searchsorted(np.asarray(self.user), values, side="right") - 1
        span = self.high - self.low
        scale = self.number / span if span else 1.0
        ranks = np.trunc(0.01 + (values - self.low) * scale).astype(np.int64)
        return np.asarray(np.where(values < self.low, -1, ranks))

    def heights(self, values: Values) -> Values:
        """The values as the scale measures them: on a logarithmic one their logarithms, and
        its lowest end for what has none."""
        if not self.log:
            return values
        return np.asarray(np.log10(np.where(values > 0, values, 10.0**self.low)))

    def widened(self, share: float) -> Levels:
        """The levels of contents all the same: ``share`` of the value either side of it."""
        if self.high > self.low:
            return self
        return self._replace(low=self.low - share * abs(self.low),
                             high=self.high + share * abs(self.high))  # fmt: skip

    def starts(self) -> list[float]:
        """Where each level starts: ``TH1::SetContour``'s, evenly up the scale, or as told."""
        if self.user:
            return list(self.user)
        step = (self.high - self.low) / self.number
        return [fmuladd(step, at, self.low) for at in range(self.number)]


def cells_of(obj: Any, layer: Any) -> Cells:
    """The cells of ``obj``: a histogram's bins as far as its axes' ranges reach, and the cells
    of the picture's ``layer`` for what is no histogram.

    A bin of nothing is not painted, nor is a profile's that nothing was filled in; one whose
    contents came to nothing is, since it has an error. On a scale with negative contents
    nothing is a content like any other, though still not in a profile.
    """
    if not isinstance(obj, Histogram):
        values = np.asarray(layer.values, float)
        blank = np.isnan(values)
        return Cells(layer.xedges, layer.yedges, np.nan_to_num(values), blank, blank)
    (x0, x1), (y0, y1) = shown_bins(obj, 0), shown_bins(obj, 1)
    shown = (slice(x0, x1), slice(y0, y1))
    values = np.asarray(obj.values(), float)[shown]
    blank = np.zeros(values.shape, bool)
    if isinstance(obj, Profile):
        empty = blank = np.asarray(obj.bin_entries())[shown] == 0
    else:
        empty = (values == 0) & (np.asarray(obj.errors())[shown] == 0)
    return Cells(obj.edges(0)[x0 : x1 + 1], obj.edges(1)[y0 : y1 + 1], values, blank, empty)


def extremes(obj: Any, values: Values) -> tuple[float, float]:
    """``GetMinimum`` and ``GetMaximum``: what was set, or the least and the most in a bin."""
    stored = [float(lookup(obj, name, UNSET)) for name in ("fMinimum", "fMaximum")]
    found = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    low, high = (f if s == UNSET else s for s, f in zip(stored, found, strict=True))
    return low, high


def _told(obj: Any, count: int) -> tuple[int, tuple[float, ...]]:
    """How many levels ``SetContour`` asked for, or else ``count``; and the levels, if given."""
    kept = lookup(obj, "fContour")
    levels = () if kept is None else tuple(float(one) for one in kept)
    given = bool(int(lookup(obj, "fBits", 0) or 0) & USER_CONTOUR)
    return len(levels) or count, levels if given else ()


def log_ends(low: float, high: float) -> tuple[float, float] | None:
    """The ends of a logarithmic scale of contents from ``low`` to ``high``, or none when nothing
    has a logarithm: from a thousandth of the highest, or one if that is less, when the lowest
    content is not above zero."""
    if high <= 0:
        return None
    return math.log10(low if low > 0 else min(1.0, 0.001 * high)), math.log10(high)


def levels_of(obj: Any, values: Values, log: bool, count: int = CONTOURS) -> Levels | None:
    """The levels ``values`` are shaded by, or none when a logarithmic scale cannot show them:
    as many as ``obj`` was given, or ``count``."""
    low, high = extremes(obj, values)
    count, user = _told(obj, count)
    if not log:
        return Levels(low, high, count, user, False)
    ends = log_ends(low, high)
    if ends is None:
        return None
    told = tuple(math.log10(one) if one > 0 else 0.0 for one in user)
    return Levels(*ends, count, told, True)


def shades(scene: Scene, levels: Levels, ranks: Values) -> tuple[list[Any], Values]:
    """The palette's colours, and which of them each level is: as far along as the level is."""
    from matplotlib.colors import to_rgb

    colours = [to_rgb(one) for one in scene.colors.colormap().colors]
    along = np.trunc((ranks + 0.99) * len(colours) / levels.number).astype(np.int64)
    return colours, np.minimum(along, len(colours) - 1)


def _pixels(scene: Scene, edges: Values, axis: int) -> Values:
    """An axis's edges as the pixels they are on, those past the frame brought to its side."""
    low, high = (scene.ax.get_xlim, scene.ax.get_ylim)[axis]()
    inside = np.clip(edges, low, high)
    other = np.full(len(inside), (scene.ax.get_ylim, scene.ax.get_xlim)[axis]()[0])
    points = np.column_stack([inside, other] if axis == 0 else [other, inside])
    shown = scene.ax.transData.transform(points)[:, axis]
    return np.asarray(np.floor((shown if axis == 0 else scene.canvas[1] - shown) + 0.5), np.int64)


def paint_cells(scene: Scene, cells: Cells, levels: Levels) -> None:
    """``PaintColorLevels``: a box for each bin with something in it, in its level's colour."""
    levels = levels.widened(0.1)
    values = levels.heights(cells.values)
    ranks = levels.ranks(values)
    bare = cells.blank if levels.low < 0 and not levels.log else cells.empty
    keep = ~bare & (ranks >= 0) & (values >= levels.low)
    colours, shade = shades(scene, levels, ranks)
    xs, ys = _pixels(scene, cells.xedges, 0), _pixels(scene, cells.yedges, 1)
    down, across = np.nonzero(keep.T)  # y by y, and along x in each, as ROOT paints them
    boxes = np.column_stack([xs[across], ys[down + 1], xs[across + 1], ys[down]])
    add_boxes(scene, boxes, colours, shade[across, down])
