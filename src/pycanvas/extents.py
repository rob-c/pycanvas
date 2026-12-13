"""The extent of a pad's frame: what ROOT works out its axes from as it first draws a thing.

Each painter has its own rule, and they are all here, since a picture is placed by them:

* a histogram's is ``THistPainter::PaintInit``'s - a twentieth of its bins' spread above and
  below, or from zero, and on a logarithmic scale half the lowest to twice nine tenths over
  95 hundredths of the highest;
* a graph's is ``TGraph::GetHistogram``'s - a tenth of its points' spread all round, kept from
  crossing zero;
* a ``TMultiGraph``'s is its own ``Paint``'s - a twentieth, and on a logarithmic height a share
  of the decades it spans;
* a ``THStack``'s is ``BuildAndPaint``'s - from zero up to the summed heights, or the same share
  of the decades;
* a function's is the histogram ``TF1::Paint`` fills with it, at the middles of ``fNpx`` bins.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from pyfit.function import Function
from pyfit.graph import Graph
from pyfit.scatterplot import ScatterPlot
from pyfit.stacks import MultiGraph, Stack
from pyhist.efficiency import Efficiency
from pyhist.hist import Histogram
from pyhist.profile import Profile

from . import errors as _errors
from .model import Pad, lookup
from .options import ERRORS, histogram_option

__all__ = ["Extent", "extent", "reach", "shown_bins"]

#: ``gStyle->GetHistTopMargin()``: the share of a histogram's spread left above and below it.
TOP_MARGIN = 0.05
#: The share of its points' spread left round a graph, and round a ``TMultiGraph``.
GRAPH_MARGIN, MULTI_MARGIN = 0.1, 0.05
#: How far a logarithmic axis reaches past a histogram: ``PaintInit``'s two factors.
LOG_BELOW, LOG_ABOVE = 0.5, 2 * (0.9 / 0.95)
#: What is drawn, on a logarithmic height, of a histogram with nothing above zero.
LOG_EMPTY = (0.01, 10.0)
#: ``TF1::fNpx`` of a function never told how many points to be drawn with.
FUNCTION_BINS = 100
#: ``fMinimum`` and ``fMaximum`` of what was given neither.
UNSET = -1111

Extent = tuple[float, float, float, float]
Values = np.ndarray[Any, Any]


def _linear_y(low: float, high: float, below: bool, above: bool) -> tuple[float, float]:
    """A linear range with room at the ends the histogram left open: a twentieth of the spread
    below, or from zero where that would reach it, and then a twentieth of what is shown above."""
    if below:
        under = low - TOP_MARGIN * (high - low)
        low = 0.0 if low >= 0 and under <= 0 else under
    return low, high + (TOP_MARGIN * (high - low) if above else 0.0)


def _limit(obj: Any, name: str, fallback: float) -> float:
    """``fMinimum`` or ``fMaximum`` if the histogram was given one, or else ``fallback``.

    ROOT keeps ``-1111`` in them to mean unset, so the frame fits the bins.
    """
    value = lookup(obj, name)
    return fallback if value is None or float(value) == -1111 else float(value)


def shown_bins(h: Any, axis: int = 0) -> tuple[int, int]:
    """The bins of an axis that are drawn, from zero and past the last: all, or its range.

    ``TAxis::SetRange`` and ``SetRangeUser`` keep the first and last bin to
    draw, counted from one, as ``fFirst`` and ``fLast``; both zero, or a
    range outside the axis, is the whole of it.
    """
    count = h.axes[axis].nbins
    members = lookup(h, f"f{'XYZ'[axis]}axis") or {}
    first, last = int(lookup(members, "fFirst", 0) or 0), int(lookup(members, "fLast", 0) or 0)
    if 1 <= first <= last <= count:
        return first - 1, last
    return 0, count


def _ends(h: Any, axis: int) -> tuple[float, float]:
    """Where an axis starts and ends, as far as its range reaches."""
    first, last = shown_bins(h, axis)
    edges = h.axes[axis].edges()
    return float(edges[first]), float(edges[last])


def _histogram_extent(h: Histogram, option: str, log: bool) -> Extent:
    """A histogram's frame: its axes' ranges, and in one dimension the bins' heights round them.

    Error bars, drawn or implied by weights or by being a profile, reach the frame too, as
    ``THistPainter`` counts them - but not for a histogram drawn ``HIST``,
    which draws none.
    """
    (xlow, xhigh) = _ends(h, 0)
    if len(h.axes) > 1:
        ylow, yhigh = _ends(h, 1)
        return xlow, ylow, xhigh, yhigh
    first, last = shown_bins(h)
    values, errors = h.values()[first:last], h.errors()[first:last]
    words = histogram_option(option)
    barred = h.weighted or isinstance(h, Profile)
    if words & ERRORS or (barred and "HIST" not in words):
        values = np.concatenate([values - errors, values + errors])
    low, high = _height(values, _limit(h, "fMinimum", UNSET), _limit(h, "fMaximum", UNSET), log)
    return xlow, low, xhigh, high


def _height(values: Values, minimum: float, maximum: float, log: bool) -> tuple[float, float]:
    """``PaintInit``'s y extent of bins of a histogram given a minimum and maximum, or neither."""
    if log:
        return _log_y(values, minimum, maximum)
    finite = values[np.isfinite(values)]
    if not finite.size:
        finite = np.zeros(1)
    low = float(finite.min()) if minimum == UNSET else minimum
    high = float(finite.max()) if maximum == UNSET else maximum
    return _linear_y(*_crossed(low, high), minimum == UNSET, maximum == UNSET)




def _log_y(values: Values, minimum: float, maximum: float) -> tuple[float, float]:
    """``PaintInit`` on a logarithmic scale: the lowest positive bin and the highest, the
    histogram's own minimum and maximum over them - and room below and above, where it has none.

    A minimum at or above the maximum is a thousandth of it - as a
    ``RooPlot``'s frame has, whose one bin holds the maximum it is given.
    """
    finite = values[np.isfinite(values)]
    positive = finite[finite > 0]
    low, high = (float(positive.min()), float(positive.max())) if positive.size else LOG_EMPTY
    low, high = low if minimum == UNSET else minimum, high if maximum == UNSET else maximum
    if low >= high and high > 0:
        low = 0.001 * high
    if low <= 0 or high <= 0:  # which ROOT refuses to draw: its bins are, as if it had no limits
        return _log_y(finite, UNSET, UNSET)
    return _log_room(low, high, minimum == UNSET, maximum == UNSET)


def _log_room(low: float, high: float, below: bool, above: bool) -> tuple[float, float]:
    """A logarithmic range with room at the ends the histogram left open."""
    return low * (LOG_BELOW if below else 1.0), high * (LOG_ABOVE if above else 1.0)


def _crossed(low: float, high: float) -> tuple[float, float]:
    """``PaintInit``'s answer to a minimum at or above the maximum - the one a plot given a
    maximum of -1 and a minimum of 0 has: ``[0, 1]``, or doubled away from zero."""
    if low < high:
        return low, high
    if low > 0:
        return 0.0, 2.0 * high
    if low < 0:
        return 2.0 * low, 0.0
    return 0.0, 1.0


def _efficiency_extent(e: Efficiency, pad: Pad) -> Extent:
    """An efficiency's frame: its axes, or its axis and its points' intervals round them."""
    axis = e.axes[0]
    if len(e.axes) > 1:
        return axis.low, e.axes[1].low, axis.high, e.axes[1].high
    low, high = e.intervals()
    y0, y1 = _graph_y(float(low.min()), float(high.max()), pad.logy)
    return axis.low, y0, axis.high, y1


def _points_range(values: Values, log: bool) -> tuple[float, float]:
    """``TGraph::ComputeRange`` along one axis: the lowest and highest of a graph's points.

    For a logarithmic axis the lowest is the last the search passed that was above zero - not
    the lowest there is, where one below zero came before it.
    """
    low, high = float(values.min()), float(values.max())
    passed = np.minimum.accumulate(values)[1:]
    if log and (passed > 0).any():
        low = float(passed[passed > 0].min())
    return low, high


def reach(values: Values, errors: Any, log: bool) -> tuple[float, float]:
    """``TGraphErrors::ComputeRange`` along one axis: the points, out to their bars' ends.

    A bar that reaches down to zero is not followed there on a logarithmic axis: a third of its
    point is taken for its end.
    """
    low, high = _points_range(values, log)
    if errors is None:
        return low, high
    below, above = (np.broadcast_to(np.asarray(side, dtype=float), values.shape) for side in errors)
    ends = values - below
    if log:
        ends = np.where(below < values, ends, values / 3)
    return min(low, float(ends.min())), max(high, float((values + above).max()))


def _apart(low: float, high: float) -> tuple[float, float]:
    """A range with something in it: one that begins where it ends goes on for one more."""
    return low, high + (1.0 if low == high else 0.0)


def _kept_positive(low: float, high: float) -> float:
    """Where a logarithmic axis of a graph starts, when it would be at zero or below."""
    if low > 0:
        return low
    return 1.0 if high > 1000 else 0.001 * high


def _graph_x(low: float, high: float, log: bool) -> tuple[float, float]:
    """``TGraph::GetHistogram``'s x range: a tenth past the points, but not past zero."""
    low, high = _apart(low, high)
    margin = GRAPH_MARGIN * (high - low)
    x0, x1 = low - margin, high + margin
    if x0 < 0 <= low:
        x0 = 0.9 * low if log else 0.0
    if x1 > 0 >= high:
        x1 = 1.1 * high if log else 0.0
    return (_kept_positive(x0, x1) if log else x0), x1


def _graph_y(low: float, high: float, log: bool) -> tuple[float, float]:
    """``TGraph::GetHistogram``'s y range: a tenth past the points, and nine tenths of the
    lowest where that would be past zero."""
    low, high = _apart(low, high)
    margin = GRAPH_MARGIN * (high - low)
    y0, y1 = low - margin, high + margin
    if y0 < 0 <= low:
        y0 = 0.9 * low
    return (0.001 * y1 if log and y0 <= 0 else y0), y1


def _graph_extent(g: Graph, pad: Pad) -> Extent:
    """A graph's frame: the histogram it was given to draw it in, or else its points'."""
    found = _framed(g)
    if found is None:
        if not len(g.x):
            return 0.0, 0.0, 1.0, 1.0
        x0, x1 = _graph_x(*reach(np.asarray(g.x, float), g.xerr, pad.logx), pad.logx)
        y0, y1 = _graph_y(*reach(np.asarray(g.y, float), g.yerr, pad.logy), pad.logy)
        found = x0, y0, x1, y1
    return _limited(g, found)


def _limited(obj: Any, found: Extent) -> Extent:
    """``found``, its height that of the thing's own ``SetMinimum`` and ``SetMaximum``."""
    x0, y0, x1, y1 = found
    return x0, _limit(obj, "fMinimum", y0), x1, _limit(obj, "fMaximum", y1)


def _framed(obj: Any) -> Extent | None:
    """The frame of a graph that already has the histogram it is drawn in: as that one is.

    It is one a script reached through ``GetXaxis()`` and set limits and a range on; its
    ``fMinimum`` and ``fMaximum`` are its height.
    """
    framing = lookup(obj, "fHistogram")
    if not isinstance(framing, Histogram):
        return None
    x0, x1 = _limited_ends(framing)
    yaxis = lookup(framing, "fYaxis") or {}
    y0 = _limit(framing, "fMinimum", float(lookup(yaxis, "fXmin", 0.0)))
    return x0, y0, x1, _limit(framing, "fMaximum", float(lookup(yaxis, "fXmax", 1.0)))


def _multi_extent(graphs: MultiGraph, pad: Pad) -> Extent:
    """A ``TMultiGraph``'s frame: the histogram it was given, or else its graphs' points."""
    return _limited(graphs, _framed(graphs) or _multi_points(list(graphs), pad))


def _multi_points(graphs: list[Graph], pad: Pad) -> Extent:
    """``TMultiGraph::Paint``'s range of its graphs' points: a twentieth more all round."""
    held = [g for g in graphs if len(g.x)]
    if not held:
        return 0.0, 0.0, 1.0, 1.0
    across = [reach(np.asarray(g.x, float), g.xerr, pad.logx) for g in held]
    up = [reach(np.asarray(g.y, float), g.yerr, pad.logy) for g in held]
    low, high = _apart(min(end[0] for end in across), max(end[1] for end in across))
    margin = MULTI_MARGIN * (high - low)
    x0, x1 = low - margin, high + margin
    if pad.logx:
        x0, x1 = 0.9 * low if x0 < 0 <= low else x0, 1.1 * high if x1 > 0 >= high else x1
        x0 = _kept_positive(x0, x1)
    y0, y1 = _multi_y(*_apart(min(end[0] for end in up), max(end[1] for end in up)), pad.logy)
    return x0, y0, x1, y1


def _multi_y(low: float, high: float, log: bool) -> tuple[float, float]:
    """``TMultiGraph::Paint``'s height: a twentieth more each way but not past zero, or on a
    logarithmic scale as many decades more as there are, times a share."""
    if log:
        return _decades(low if low > 0 else 0.001 * high, high)
    margin = MULTI_MARGIN * (high - low)
    y0, y1 = low - margin, high + margin
    return 0.0 if y0 < 0 <= low else y0, 0.0 if y1 > 0 >= high else y1


def _decades(low: float, high: float) -> tuple[float, float]:
    """The room ``TMultiGraph`` and ``THStack`` leave on a logarithmic scale."""
    span = math.log10(high / low)
    return low / (1 + 0.5 * span), high * (1 + 0.2 * span)


def _limited_ends(h: Histogram) -> tuple[float, float]:
    """Where a frame histogram's x axis starts and ends: its limits as they are now.

    ``TAxis::SetLimits`` moves ``fXmin`` and ``fXmax`` and leaves the bins as
    many; each edge is ``GetBinLowEdge``'s, ``fXmin`` and a whole number of widths.
    """
    members = lookup(h, "fXaxis") or {}
    first, last = shown_bins(h)
    low, high = float(lookup(members, "fXmin", 0.0)), float(lookup(members, "fXmax", 1.0))
    width = (high - low) / h.axes[0].nbins
    return low + first * width, low + last * width


def _function_bins(f: Function, log: bool) -> Values:
    """``TF1::DoCreateHistogram``: the function at the middles of the bins it is drawn as."""
    low, high = (float(end) for end in f.range[:2])
    count = int(lookup(f, "fNpx", FUNCTION_BINS) or FUNCTION_BINS)
    if log and low > 0:
        edges = 10 ** (math.log10(low) + np.arange(count + 1) * (math.log10(high / low) / count))
    else:
        edges = low + np.arange(count + 1) * ((high - low) / count)
    try:
        return np.asarray(f(0.5 * (edges[1:] + edges[:-1])), dtype=float)
    except _errors.recoverable_errors():  # a function that will not draw says so when it is drawn
        return np.zeros(0)


def _function_extent(f: Function, pad: Pad) -> Extent:
    """A function's frame: its range, and the heights it reaches, sampled as ``TF1`` draws it.

    A function of two variables has both its ranges, for what it reaches is in colours.
    """
    if f.dimensions == 2:
        (x0, x1), (y0, y1) = f.range
        return float(x0), float(y0), float(x1), float(y1)
    if f.dimensions != 1:
        return 0.0, 0.0, 1.0, 1.0  # it is not drawn, and says so when it is not
    values = _function_bins(f, pad.logx)
    minimum = _limit(f, "fMinimum", _function_floor(values, pad.logy))
    y0, y1 = _height(values, minimum, _limit(f, "fMaximum", UNSET), pad.logy)
    return float(f.range[0]), y0, float(f.range[1]), y1


def _function_floor(values: Values, log: bool) -> float:
    """The minimum ``TF1::Paint`` gives the histogram of a function that is nowhere zero or
    less: a twentieth of its spread below it, but not below zero - or, on a logarithmic scale,
    its own lowest value where that would be."""
    finite = values[np.isfinite(values)]
    if not finite.size or finite.min() <= 0:
        return UNSET
    low = float(finite.min())
    floor = max(low - TOP_MARGIN * (float(finite.max()) - low), 0.0)
    return low if log and floor <= 0 else floor


def extent(obj: Any, option: str, pad: Pad) -> Extent:
    """The extent ROOT would draw ``obj``'s frame with: ``xmin, ymin, xmax, ymax``."""
    if isinstance(obj, ScatterPlot):  # its frame is the TH2 GetHistogram makes
        obj = obj.frame()
    kinds: tuple[tuple[type, Callable[[], Extent]], ...] = (
        (Histogram, lambda: _histogram_extent(obj, option, pad.logy)),
        (Graph, lambda: _graph_extent(obj, pad)),
        (MultiGraph, lambda: _multi_extent(obj, pad)),
        (Stack, lambda: _stack_extent(obj, option, pad)),
        (Function, lambda: _function_extent(obj, pad)),
        (Efficiency, lambda: _efficiency_extent(obj, pad)),
    )
    return next((made() for kind, made in kinds if isinstance(obj, kind)), (0.0, 0.0, 1.0, 1.0))


def _stack_extent(stack: Stack, option: str, pad: Pad) -> Extent:
    """``THStack::BuildAndPaint``'s frame: every histogram's axis, and the height of their sum -
    or, drawn ``NOSTACK``, of the tallest - up from zero."""
    if not len(stack):
        return 0.0, 0.0, 1.0, 1.0
    words = option.upper()
    heights = _stack_heights(stack, "NOSTACK" in words, "E" in words.replace("NOSTACK", ""))
    maximum = _limit(stack, "fMaximum", float(heights.max()))
    y0, y1 = _stack_y(heights, _limit(stack, "fMinimum", UNSET), maximum, pad.logy)
    if not pad.logy and _limit(stack, "fMaximum", UNSET) == UNSET:
        y1 = (1 + TOP_MARGIN) * maximum
    low, high = _crossed(y0, y1)
    framing = lookup(stack, "fHistogram")
    if isinstance(framing, Histogram):  # its axis is what a script sets a range on
        first, last = _ends(framing, 0)
        return first, low, last, high
    axes = [h.axes[0] for h in stack]
    return min(axis.low for axis in axes), low, max(axis.high for axis in axes), high


def _stack_heights(stack: Stack, apart: bool, errors: bool) -> Values:
    """Every height a stack reaches: its histograms' sums, or each of theirs, and their bars'."""
    contents = [h.values() for h in stack]
    spreads = [h.errors() for h in stack]
    if not apart:
        contents = [np.sum(contents, axis=0)]
        spreads = [np.sqrt(np.sum(np.square(spreads), axis=0))]
    if errors:
        bars = list(zip(contents, spreads, strict=True))
        contents = [c - e for c, e in bars] + [c + e for c, e in bars]
    return np.concatenate([np.ravel(content) for content in contents])


def _stack_y(heights: Values, minimum: float, maximum: float, log: bool) -> tuple[float, float]:
    """A stack's height: from zero, or on a logarithmic scale from nine tenths of its lowest
    with the room of :func:`_decades`."""
    if not log:
        return min(float(heights.min()), 0.0) if minimum == UNSET else minimum, maximum
    if minimum == UNSET:
        positive = heights[heights > 0]
        minimum = 0.9 * float(positive.min()) if positive.size else 0.001 * maximum
    if minimum <= 0 or maximum <= 0:
        return _log_y(heights, UNSET, UNSET)
    return _decades(minimum, maximum)
