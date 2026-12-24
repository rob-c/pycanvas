"""A pad's frame: the axes its data is drawn in, and how they are dressed.

A pad whose first histogram, or a graph drawn with ``A``, draws axes has a
frame: the pad less its margins. Its extent is what ROOT last drew it with
(``fUxmin`` to ``fUymax``) when the pad was drawn before it was saved, and
otherwise what ROOT would work out drawing it now - a histogram's axis and
its highest bin with five percent above it, a graph's points with a tenth
of their spread either side. A pad with no frame is one axes over the whole
of it, its range ``fX1`` to ``fY2``, with no axis lines at all.

The dressing is ROOT's: ticks inside the frame, on the top and right as
well when ``fTickx`` and ``fTicky`` say so, a dotted grid for ``fGridx`` and
``fGridy``, logarithmic scales for ``fLogx`` and ``fLogy``, and the axis
titles at the far end of each axis, sized as their ``TAttAxis`` says.
"""

from __future__ import annotations

from typing import Any

from pyfit.function import Function
from pyfit.graph import Graph
from pyfit.scatterplot import ScatterPlot
from pyfit.stacks import MultiGraph, Stack
from pyhist.efficiency import Efficiency
from pyhist.hist import Histogram

from . import styles
from .extents import Extent, extent, shown_bins
from .model import Pad, lookup
from .options import axisless
from .scene import Scene

__all__ = ["open_axes", "dress", "extent", "owner", "shown_bins"]

#: What ``TAttAxis`` gives an axis never styled: label and title size, tick length.
LABEL_SIZE, TITLE_SIZE, TICK_LENGTH = 0.035, 0.035, 0.03
#: What ``InheritsFrom(TPaveText::Class())`` is true of, among what a pad holds.
TITLE_PAVES = frozenset({"TPaveText", "TPavesText", "TPaveStats", "TDiamond"})
#: ``TH1::kNoTitle``: the bit of a histogram drawn with no title.
NO_TITLE = 1 << 17
#: Where ``gStyle`` puts a title a pad was saved without: its middle top, and its size.
TITLE_X, TITLE_Y, TITLE_SIZE_PAD = 0.5, 0.995, 0.05

#: How far below the top a logarithmic axis starts when its bottom is not above zero.
LOG_FLOOR = 1e-3

def owner(pad: Pad) -> tuple[Any, str] | None:
    """What draws a pad's frame: the first histogram not drawn ``SAME``, or graph drawn ``A``.

    A histogram of three drawn the ``GL`` way cannot: the GL painter owns its
    drawing, and paints nothing in batch - neither frame nor axes nor box - so
    the pad stays as bare as ROOT's, and what is drawn after it may own the pad
    instead.
    """
    for obj, option in pad.primitives:
        upper = option.upper()
        if isinstance(obj, (Graph, MultiGraph, ScatterPlot)):
            if "A" in upper.replace("SAME", ""):
                return obj, option
        elif isinstance(obj, (Histogram, Stack, Function, Efficiency)) and "SAME" not in upper:
            if isinstance(obj, Histogram) and len(obj.axes) > 2 and "GL" in upper:
                continue
            return obj, option
    return None


def open_axes(scene: Scene) -> None:
    """The pad's axes: over its frame, scaled and ranged, or over all of it, bare."""
    pad = scene.pad
    scene.owner = owner(pad)
    x, y, w, h = scene.box
    if scene.owner is None:
        rect = (x, y, w, h)
    else:
        left, right, bottom, top = pad.margins
        rect = (x + left * w, y + bottom * h, w * (1 - left - right), h * (1 - bottom - top))
    ax = scene.figure.add_axes(rect, label=pad.name or "pad")
    ax.patch.set_visible(False)
    scene.ax = ax
    if scene.owner is None:
        x1, y1, x2, y2 = _usable(pad.range, (0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(x1, x2)
        ax.set_ylim(y1, y2)
        ax.set_axis_off()
        return
    if pad.logx:
        ax.set_xscale("log")
    if pad.logy:
        ax.set_yscale("log")
    ax.xaxis.set_visible(False)  # ROOT's axes are painted over the frame, as ``TGaxis`` paints them
    ax.yaxis.set_visible(False)
    worked_out = extent(*scene.owner, pad)
    xmin, ymin, xmax, ymax = _usable(pad.frame, worked_out) if pad.painted else worked_out
    ax.set_xlim(*_positive(xmin, xmax, pad.logx))
    ax.set_ylim(*_positive(ymin, ymax, pad.logy))


def _usable(ends: Extent, otherwise: Extent) -> Extent:
    """``ends``, unless they enclose nothing - a range never set - when ``otherwise``."""
    x1, y1, x2, y2 = ends
    return ends if x1 != x2 and y1 != y2 else otherwise


def _positive(low: float, high: float, log: bool) -> tuple[float, float]:
    """An axis's ends, the lower above zero on a logarithmic one, as ROOT moves it.

    ROOT takes a thousandth of the upper end when the lower is not above
    zero - an axis from zero, drawn logarithmically, starts somewhere.
    """
    if log and low <= 0:
        return high * LOG_FLOOR, high
    return low, high


def _axes_of(obj: Any) -> Any:
    """What holds the axes' styles: a histogram, or the one a graph draws its frame with."""
    if isinstance(obj, Histogram):
        return obj
    framing = lookup(obj, "fHistogram")
    return framing if isinstance(framing, Histogram) else None


#: How low the frame's fill and its outline are drawn: under all the data.
BACKDROP, OUTLINE = -50, -40
#: The frame's attributes, as a ``TFrame`` keeps them and as its pad does.
FRAME_MEMBERS = {
    "fFillStyle": ("fFrameFillStyle", 1001),
    "fFillColor": ("fFrameFillColor", 0),
    "fLineColor": ("fFrameLineColor", 1),
    "fLineWidth": ("fFrameLineWidth", 1),
}


def frame_style(pad: Pad) -> dict[str, Any]:
    """The frame's fill and line: the ``TFrame`` it was drawn with, or else its pad's."""
    frames = [obj for obj, _option in pad.primitives if getattr(obj, "classname", "") == "TFrame"]
    if frames:
        return {
            name: lookup(frames[0], name, default) for name, (_, default) in FRAME_MEMBERS.items()
        }
    return {name: pad.get(member, default) for name, (member, default) in FRAME_MEMBERS.items()}


def _frame(scene: Scene) -> None:
    """The frame's fill and its outline in the frame's line style, both behind the data.

    ``PaintFrame`` comes first, so a colour plot's cells lie over the far sides of the outline,
    and the axes painted after them draw the near ones again.
    """
    from matplotlib.patches import Rectangle

    from .gradient import shade

    style = frame_style(scene.pad)
    fills, _hatch, alpha = styles.fill(style["fFillStyle"])
    if fills:
        backdrop = Rectangle((0, 0), 1, 1, transform=scene.ax.transAxes, zorder=BACKDROP,
                             facecolor=scene.colors.rgba(style["fFillColor"], alpha),
                             edgecolor="none")  # fmt: skip
        scene.ax.add_artist(backdrop)
        shade(scene, backdrop, style["fFillColor"])
    from .raster import add_line, frame_clip

    for spine in scene.ax.spines.values():
        spine.set_visible(False)
    x0, y0, x1, y1 = frame_clip(scene)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    outline = add_line(scene, corners, scene.colors.stroke(style["fLineColor"]),
                       int(style["fLineWidth"]))  # fmt: skip
    outline.set_zorder(OUTLINE)  # what reaches the frame's edge is painted over it


def dress(scene: Scene) -> None:
    """The frame's fill and outline behind everything, and its axes, once everything is drawn.

    They are drawn last, when the pad's range is known, but the axes at the heights the scene
    kept for them just above the owner's data - so the stats box, the title and a legend
    drawn later stand over them, as in ROOT. A lego or surface plot has neither: its
    box and axes are its own.
    """
    if scene.owner is None or scene.solid:
        return
    from .dressing import dress_axes

    obj, option = scene.owner
    with scene.in_frame():  # under the stats box, the title and what was drawn after
        _frame(scene)
        if not axisless(option, isinstance(obj, (Graph, MultiGraph, ScatterPlot))):
            dress_axes(scene, _axes_of(obj))


def _painted_title(obj: Any) -> str:
    """The title painted for ``obj``: a graph's frame histogram's, if it has one, else its own."""
    framing = lookup(obj, "fHistogram") if isinstance(obj, (Graph, MultiGraph)) else None
    if isinstance(obj, ScatterPlot):
        framing = obj.frame()
    if isinstance(framing, Histogram) and framing.title:
        return str(framing.title)
    return str(getattr(obj, "title", "") or "")


def _has_title(pad: Any) -> bool:
    """Whether the pad holds a pave named ``title``, as ``PaintTitle`` looks for one: that is
    then its title, even if it is empty, which is how a macro draws a pad without one."""
    return any(getattr(one, "classname", "") in TITLE_PAVES and one.name == "title"
               for one, _option in pad.primitives)  # fmt: skip


def default_title(scene: Scene) -> None:
    """The title ``gStyle`` draws for a pad saved without its own ``title`` pave."""
    if scene.owner is None or scene.pad.painted:
        return
    obj = scene.owner[0]
    title = _painted_title(obj)
    if not title or int(lookup(obj, "fBits", 0) or 0) & NO_TITLE or _has_title(scene.pad):
        return
    from .latex import paint_latex

    attributes = {"font": 42, "size": TITLE_SIZE_PAD, "color": 1, "align": 23, "angle": 0.0}
    paint_latex(scene, title, scene.pixel(TITLE_X, TITLE_Y), attributes)
