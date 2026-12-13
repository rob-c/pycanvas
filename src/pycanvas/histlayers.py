"""In what order ``THistPainter`` paints the parts of a one-dimensional histogram, and which.

A picture of a histogram is its outline and fill, its error bars, its markers and a line
through its bins, whichever its option asks for. ROOT's pad differs from most in a few things:
it paints the error bars under the fill, a line through the bins instead of the outline and
not as well as it, and markers with no errors instead of both.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymultiplot.model import Band, Bars, Boxes, Curve, Points, Steps

from .extents import shown_bins
from .model import lookup
from .options import ERRORS, histogram_option

__all__ = ["arranged", "bar_of"]

#: What is painted before a histogram's fill and outline: its errors, whatever they are drawn as.
BEFORE = (Band, Boxes, Points)


def arranged(h: Any, option: str, layers: list[Any]) -> list[Any]:
    """The ``layers`` of the picture of ``h`` drawn with ``option``, as ROOT's pad has them."""
    words = histogram_option(option)
    if words & ERRORS:
        kept = [_by_the_bar(h, one) for one in layers if not isinstance(one, Bars)]
        return sorted(kept, key=lambda one: (not isinstance(one, BEFORE)) + _is_after(one))
    if "L" in words:
        return _under_a_line(h, layers)
    if "P" in words:
        return [one for one in layers if not isinstance(one, Steps)]
    return layers


def bar_of(h: Any) -> tuple[float, float]:
    """``GetBarOffset`` and ``GetBarWidth``: where in its bin a bar starts, and how wide it is."""
    return float(lookup(h, "fBarOffset", 0)) / 1000, float(lookup(h, "fBarWidth", 1000)) / 1000


def _by_the_bar(h: Any, one: Any) -> Any:
    """Error bars about the middles of the bins' bars, whether or not those are drawn."""
    (offset, wide), edges = bar_of(h), np.asarray(h.edges(), float)
    if not isinstance(one, Points) or offset + 0.5 * wide == 0.5:
        return one
    bins = np.diff(edges)[np.searchsorted(edges, one.x, side="right") - 1]
    return one._replace(x=one.x + (offset + 0.5 * wide - 0.5) * bins)


def _is_after(one: Any) -> bool:
    """Whether a layer is neither the errors nor the steps: a fit's line, or numbers."""
    return not isinstance(one, (*BEFORE, Steps))


def _under_a_line(h: Any, layers: list[Any]) -> list[Any]:
    """A line through the middles of the bins the axis shows, over the fill of those bins."""
    edges, values = np.asarray(h.edges(), float), np.asarray(h.values(), float)
    middles, (first, last) = 0.5 * (edges[:-1] + edges[1:]), shown_bins(h)
    found: list[Any] = []
    for one in layers:
        if isinstance(one, Curve) and np.array_equal(one.x, middles):
            found.append(Steps(edges, values, one.look._replace(color=None)))
            one = one._replace(x=middles[first:last], y=values[first:last])
        if not isinstance(one, Steps):
            found.append(one)
    return found
