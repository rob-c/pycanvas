"""``THistPainter::PaintAxis``: the axes round a frame, each painted by a ``TGaxis``.

The x axis runs along the frame's bottom and the y axis up its left side,
each with the attributes of its ``TAxis`` - ``fNdivisions``, the label and
title fonts, sizes and offsets, ``fTickLength`` - and the options
``THistPainter`` gives it: ``S`` for ticks of the axis's own length, ``N``
for divisions never optimised, ``G`` for a logarithmic scale, ``W`` for a
grid across the frame. ``fTickx`` and ``fTicky`` add the axes' twins on the
top and right, ticked inward and, unless 2, unlabelled.

What each axis paints comes from :func:`~.axis.paint_axis`; this draws it:
segments in NDC, a pixel wide, in the axis's colour, the grid dotted as
``gStyle``'s grid is, and every label through :func:`~.latex.paint_latex`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .axis import Axis, Painted, Width, paint_axis
from .latex import formula_form, paint_latex
from .model import lookup
from .raster import add_line
from .scene import Scene
from .text import nint

__all__ = ["axis_of", "dress_axes", "draw_painted", "text_width"]

#: ``TAxis::kAxisRange``: only the bins from ``fFirst`` to ``fLast`` are shown.
AXIS_RANGE = 1 << 11
#: ``kLabelsHori`` and its like, by the letter ``LabelsOption`` is given for each.
TURNS = {"h": 1 << 18, "v": 1 << 19, "d": 1 << 20, "u": 1 << 21}

#: ``TAxis``'s bits in ``fBits``, by the name :class:`~.axis.Axis` knows each by.
BITS = {
    "decimals": 1 << 7, "tickplus": 1 << 9, "tickminus": 1 << 10, "centertitle": 1 << 12,
    "centerlabels": 1 << 14, "rotatetitle": 1 << 15, "morelog": 1 << 16, "noexponent": 1 << 17,
}  # fmt: skip
#: ``gStyle``'s grid: dotted (style 3), a pixel wide, in the axis's colour.
GRID_STYLE, GRID_WIDTH = 3, 1


def text_width(scene: Scene) -> Width:
    """What fraction of ``scene``'s pad a text is wide, as ``TLatex`` measures it."""

    def width(text: str, size: float, font: int) -> float:
        return formula_form(text, size, font, scene.whole, scene.height).width / scene.pixels[0]

    return width


def _middle(members: Any, number: int) -> float:
    """``GetBinCenter``: the middle of bin ``number``, whether the bins are all as wide or not."""
    edges = lookup(members, "fXbins", None)
    if edges is not None and len(edges):
        return (float(edges[number - 1]) + float(edges[number])) / 2.0
    low, high = float(lookup(members, "fXmin", 0.0)), float(lookup(members, "fXmax", 1.0))
    return low + (number - 0.5) * (high - low) / int(lookup(members, "fNbins", 1))


def _named_bins(members: Any, low: float, high: float) -> tuple[tuple[str, float], ...]:
    """The bins shown, if any of the axis's has a name: each one's, and its middle's place as a
    fraction of the way from ``low`` to ``high``."""
    labels = lookup(members, "fLabels", None) or ()
    names = {int(lookup(one, "fUniqueID", at + 1)): str(lookup(one, "fString", ""))
             for at, one in enumerate(labels)}  # fmt: skip
    if not names:
        return ()
    first, last = 1, int(lookup(members, "fNbins", 1))
    if int(lookup(members, "fBits", 0) or 0) & AXIS_RANGE:
        first, last = int(lookup(members, "fFirst", first)), int(lookup(members, "fLast", last))
    return tuple((names.get(i, ""), (_middle(members, i) - low) / (high - low))
                 for i in range(first, last + 1))  # fmt: skip


def _with_names(members: Any, axis: Axis) -> Axis:
    """``axis``, with the names its ``TAxis`` has for its bins - on a scale that is linear."""
    if "G" in axis.chopt:
        return axis
    bits = int(lookup(members, "fBits", 0) or 0)
    told = "".join(letter for letter, bit in TURNS.items() if bits & bit)
    turned = str(lookup(members, "_labels_option", "") or told)
    return replace(axis, bins=_named_bins(members, axis.wmin, axis.wmax), turned=turned)


def axis_of(members: Any, **placed: Any) -> Axis:
    """An :class:`~.axis.Axis` with a ``TAxis``'s attributes.

    These are what ``TGaxis::ImportAxisAttributes`` copies, so a frame's axis is
    painted just as a ``TGaxis`` would be with them.
    """
    bits = int(lookup(members, "fBits", 0) or 0)
    return Axis(
        ndiv=int(lookup(members, "fNdivisions", 510)),
        label_font=int(lookup(members, "fLabelFont", 42) or 42),
        label_size=float(lookup(members, "fLabelSize", 0.035)),
        label_color=int(lookup(members, "fLabelColor", 1)),
        label_offset=float(lookup(members, "fLabelOffset", 0.005)),
        tick_size=float(lookup(members, "fTickLength", 0.03)),
        title=str(lookup(members, "fTitle", "") or ""),
        title_offset=float(lookup(members, "fTitleOffset", 1.0)),
        title_size=float(lookup(members, "fTitleSize", 0.035)),
        title_font=int(lookup(members, "fTitleFont", 42) or 42),
        title_color=int(lookup(members, "fTitleColor", 1)),
        line_color=int(lookup(members, "fAxisColor", 1)),
        bits=frozenset(name for name, bit in BITS.items() if bits & bit),
        **placed,
    )


def draw_painted(scene: Scene, painted: Painted, axis: Axis) -> None:
    """An axis's segments, its grid, and its labels and title, drawn in the pad."""
    color = scene.colors.rgb(axis.line_color)
    for segments, style in ((painted.lines, 1), (painted.grid, GRID_STYLE)):
        for x1, y1, x2, y2 in segments:
            add_line(scene, [scene.pixel(x1, y1), scene.pixel(x2, y2)], color, GRID_WIDTH, style)
    for label in painted.labels:
        attributes = {"font": label.font, "size": label.size, "color": label.color,
                      "align": label.align, "angle": label.angle, "line": 2}  # fmt: skip
        paint_latex(scene, label.text, scene.pixel(label.u, label.v), attributes)


def _divisions(ndiv: int, scene: Scene) -> int:
    """``fNdivisions`` over 1000, whose primaries scale with the pad's width.

    ``PaintAxis`` does this so a narrow pad is not crowded with labels.
    """
    if ndiv <= 1000:
        return ndiv
    primary = max(1, ndiv % 100)
    return 100 * (ndiv // 100) + int(primary * scene.box[2])


def _chopt(ndiv: int, grid: bool, log: bool) -> str:
    """The ``chopt`` ``THistPainter::PaintAxis`` gives a frame's axis.

    Its ticks and labels are sized as the ``TAxis`` says (``S``), and it is left
    unoptimised when ``fNdivisions`` is negative (``N``), gridded (``W``) if the
    pad is, and logarithmic (``G``) if the pad's scale is.
    """
    return "SDH" + ("N" if ndiv < 0 else "") + ("W" if grid else "") + ("G" if log else "")


def _axis_members(source: Any, name: str) -> Any:
    """The ``TAxis`` the frame has for an axis, or nothing, which is ROOT's every default."""
    return lookup(source, name) or {}


def dress_axes(scene: Scene, source: Any) -> None:
    """The frame's axes, and their twins on the far sides when the pad asks for them."""
    pad = scene.pad
    left, right, bottom, top = pad.margins
    x0, x1, y0, y1 = left, 1 - right, bottom, 1 - top
    (xmin, xmax), (ymin, ymax) = scene.ax.get_xlim(), scene.ax.get_ylim()
    tickx, ticky = pad.ticks
    gridx, gridy = pad.grid

    def pixel(u: float, v: float) -> tuple[int, int]:
        """A point of NDC in the whole pixels ``PaintAxis`` measures its title's angle in."""
        px, py = scene.pixel(u, v)
        return nint(px), nint(py)

    members = _axis_members(source, "fXaxis")
    xaxis = axis_of(members, x0=x0, y0=y0, x1=x1, y1=y0,
                    wmin=xmin, wmax=xmax, grid_length=y1 - y0, pad=scene.pixels,
                    width=text_width(scene))  # fmt: skip
    ndiv = _divisions(xaxis.ndiv, scene)
    xaxis = replace(xaxis, ndiv=abs(ndiv), chopt=_chopt(ndiv, gridx, pad.logx))
    xaxis = _with_names(members, xaxis)
    _paint(scene, xaxis, pixel)
    if tickx:
        twin = xaxis.chopt.replace("W", "z") + "-" + ("U" if tickx < 2 else "")
        _paint(scene, replace(xaxis, y0=y1, y1=y1, chopt=twin, title=""), pixel)
    members = _axis_members(source, "fYaxis")
    yaxis = axis_of(members, x0=x0, y0=y0, x1=x0, y1=y1,
                    wmin=ymin, wmax=ymax, grid_length=x1 - x0, pad=scene.pixels,
                    width=text_width(scene))  # fmt: skip
    ndiv = yaxis.ndiv
    yaxis = replace(yaxis, ndiv=abs(ndiv), chopt=_chopt(ndiv, gridy, pad.logy))
    yaxis = _with_names(members, yaxis)
    _paint(scene, yaxis, pixel)
    if ticky:
        twin = yaxis.chopt.replace("W", "z") + ("U" if ticky < 2 else "+L")
        size = -yaxis.tick_size if ticky < 2 else yaxis.tick_size
        _paint(scene, replace(yaxis, x0=x1, x1=x1, chopt=twin, title="", tick_size=size), pixel)


def _paint(scene: Scene, axis: Axis, pixel: Any) -> None:
    """One of the frame's axes, worked out as ``TGaxis::PaintAxis`` would and drawn in the pad."""
    draw_painted(scene, paint_axis(axis, pixel), axis)
