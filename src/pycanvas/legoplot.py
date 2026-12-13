"""``THistPainter::PaintLego`` and ``PaintSurface``: a two-dimensional histogram in three.

``LEGO`` draws each bin as a block standing on the z axis's bottom, and
``SURF`` a mesh through the bins' middles; both are seen from the pad's
``fTheta`` and ``fPhi`` (:mod:`.view3d`), drawn from the front to the back
with hidden lines removed (:mod:`.lego`), in the histogram's line colour,
width and style. With a digit after it the option fills the faces, painted
from the back to the front (:mod:`.surfaces`). The box round them has its back walls lined at the z
axis's divisions and its front edges drawn over everything; its three
axes run along the box's edges nearest the eye (``PaintLegoAxis``), each a
``TGaxis`` (:mod:`.axis`). There is no frame: the pad's range is the box's
shadow, fitted into the pad's margins.

The z range is ``TableInit``'s - the lowest and highest bin, five percent
of the span above, and below unless that passes zero - with another five
percent on top, as ``PaintLego`` adds. On a logarithmic one it is their
logarithms', with half a decade's worth below and a little above.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np

from .axis import paint_axis
from .cutout import CutOut
from .dressing import axis_of, draw_painted, text_width
from .frame import shown_bins
from .lego import MovingScreen
from .legofaces import Block, box_corners, front_box, lego_cells, surface_cells
from .legofill import FILLED, Plot, draw_segments
from .model import lookup
from .paintedfaces import PaintedFaces
from .raster import add_line
from .scene import Scene
from .surfaces import Kind, kind_of
from .text import nint
from .view3d import View3D

__all__ = ["paint_three_d", "three_d_kind"]

#: ``gStyle``'s ``fHistTopMargin``: the room above the highest bin.
TOP_MARGIN = 0.05
#: The pad's view angles when never set: ``fTheta`` and ``fPhi``.
THETA, PHI = 30.0, 30.0
#: ``PaintLegoAxis``'s nearness, in NDC, below which an axis's ends are one point and it is
#: left out: the x and y axes', and the z axis's.
SHORT_AXIS = 0.001
SHORT_Z_AXIS = 0.1
#: ``PadRange``'s nearness of a corner to a side of the box's shadow that is on it.
ALIKE = 1e-4
#: Axes none of which is logarithmic.
NO_LOGS = (False, False, False)


def three_d_kind(option: str) -> str:
    """``"LEGO"`` or ``"SURF"`` if ``option`` asks for one of them, else nothing."""
    upper = option.upper()
    return next((kind for kind in ("LEGO", "SURF") if kind in upper), "")


def _stored(h: Any, name: str) -> float | None:
    """``fMinimum`` or ``fMaximum``, if it was set."""
    value = float(lookup(h, name, -1111))
    return None if value == -1111 else value


def _linear_range(zmin: float, zmax: float, h: Any) -> tuple[float, float]:
    """``TableInit``'s z range, of the lowest content and the highest."""
    low, high = _stored(h, "fMinimum"), _stored(h, "fMaximum")
    zmax = high if high is not None else zmax + TOP_MARGIN * (zmax - zmin)
    if low is not None:
        return low, zmax
    dz = TOP_MARGIN * (zmax - zmin)
    return (0.0 if zmin >= 0 and zmin - dz <= 0 else zmin - dz), zmax


def _log_range(zmin: float, zmax: float, h: Any) -> tuple[float, float]:
    """``TableInit``'s range of a logarithmic z: its ends' logarithms, with room at an end
    that was not set. Contents none of which is above zero are given two decades to one."""
    low, high = _stored(h, "fMinimum"), _stored(h, "fMaximum")
    zmin, zmax = low if low is not None else zmin, high if high is not None else zmax
    if zmax <= 0:
        zmin, zmax = 0.01, 10.0
    if zmin >= zmax:
        zmin = 0.001 * zmax
    if zmin <= 0:
        zmin = min(1.0, 0.001 * zmax)
    below = 0.0 if low is not None else math.log10(0.5)
    above = 0.0 if high is not None else math.log10(2 * (0.9 / 0.95))
    return math.log10(zmin) + below, math.log10(zmax) + above


def _reach(values: np.ndarray[Any, Any], h: Any, log: bool = False) -> tuple[float, float]:
    """``TableInit``'s z range: the axis's bottom, and the highest a bin reaches."""
    ends = float(values.min()), float(values.max())
    zmin, zmax = (_log_range if log else _linear_range)(*ends, h)
    if zmin == 0 and zmax == 0:
        zmin, zmax = -1.0, 1.0
    if zmin >= zmax:
        delta = abs(zmin) or 1.0
        zmin, zmax = zmin - 0.5 * delta, zmax + 0.5 * delta
    return zmin, zmax


def _z_range(values: np.ndarray[Any, Any], h: Any, log: bool = False) -> tuple[float, float]:
    """The z axis's bottom and its top: ``TableInit``'s range, with ``PaintLego``'s margin."""
    zmin, zmax = _reach(values, h, log)
    return zmin, zmin + (zmax - zmin) * (1 + TOP_MARGIN)


class _Side:
    """The bins shown along x or y, and where their edges and middles are along the box:
    their logarithms on a logarithmic axis, from the first edge above zero, as ``TableInit``
    starts it. An axis that has none is ``hopeless``, and ROOT draws no such plot."""

    def __init__(self, h: Any, dim: int, log: bool) -> None:
        first, last = shown_bins(h, dim)
        edges = np.asarray(h.axes[dim].edges(), float)
        self.hopeless = log and bool(edges[last] <= 0)
        if log and not self.hopeless and edges[first] <= 0:
            near = 0.01 * (edges[first + 1] - edges[first])
            first = min(int(np.searchsorted(edges, near, side="right")), last - 1)
        self.bins = slice(first, last)
        shown = edges[first : last + 1]
        middles = shown[:-1] + 0.5 * np.diff(shown)
        self.edges, self.middles = ((np.log10(shown), np.log10(middles))
                                    if log and not self.hopeless else (shown, middles))  # fmt: skip


class _Table:
    """The histogram's shown bins, their edges and contents, and the box they fill; ``logs``
    is which of x, y and z are logarithmic."""

    def __init__(self, h: Any, logs: tuple[bool, bool, bool] = NO_LOGS) -> None:
        self.x, self.y = _Side(h, 0, logs[0]), _Side(h, 1, logs[1])
        self.hopeless = self.x.hopeless or self.y.hopeless
        self.xedges, self.yedges = self.x.edges, self.y.edges
        self.values = h.values()[self.x.bins, self.y.bins]
        self.zmin, self.zmax = _reach(self.values, h, logs[2])
        self.ztop = _z_range(self.values, h, logs[2])[1]
        if logs[2]:
            above = self.values > 0
            heights = np.log10(np.where(above, self.values, 1.0))
            self.values = np.where(above, heights, self.zmin)
        self.outside = h.outside[self.x.bins, self.y.bins] if isinstance(h, CutOut) else None
        self.skips = False

    def cut(self, ix: int, iy: int) -> bool:
        """Whether a graphical cut in the option leaves a bin out."""
        return self.outside is not None and bool(self.outside[ix - 1, iy - 1])

    def box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The box's lowest and highest corners: the shown bins' edges, and the z range."""
        return (float(self.xedges[0]), float(self.yedges[0]), self.zmin), (
            float(self.xedges[-1]), float(self.yedges[-1]), self.ztop)  # fmt: skip

    def clamp(self, value: float) -> float:
        """A bin's content kept within the z range, as ``TableInit`` draws it."""
        return min(max(float(value), self.zmin), self.zmax)

    def block(self, ix: int, iy: int) -> Block | None:
        """``LegoFunction``: a bin's corners and its block's bottom and top, unless it is cut
        out, or empty and ``LEGO 0`` ``skips`` it."""
        x1, x2 = float(self.xedges[ix - 1]), float(self.xedges[ix])
        y1, y2 = float(self.yedges[iy - 1]), float(self.yedges[iy])
        top = self.clamp(self.values[ix - 1, iy - 1])
        if self.cut(ix, iy) or (self.skips and top <= self.zmin):
            return None
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], (self.zmin, top)

    def shown(self, ix: int, iy: int) -> list[tuple[float, float, float]] | None:
        """A square of the surface, unless the bin it starts from is cut out."""
        return None if self.cut(ix, iy) else self.square(ix, iy)

    def square(self, ix: int, iy: int) -> list[tuple[float, float, float]]:
        """``SurfaceFunction``: the middles of four neighbouring bins, at their contents."""
        xs, ys = self.x.middles, self.y.middles
        corners = ((0, 0), (1, 0), (1, 1), (0, 1))
        return [(float(xs[ix - 1 + a]), float(ys[iy - 1 + b]),
                 self.clamp(self.values[ix - 1 + a, iy - 1 + b]))
                for a, b in corners]  # fmt: skip


class _Pad:
    """The pad's range once ``PadRange`` has set it: pad coordinates into its NDC and pixels.

    The range is the pad's from then on, so a text drawn after a surface, at coordinates that
    are no fractions of the pad, is placed by where the box is and not by the histogram's axes.
    """

    def __init__(self, scene: Scene, pad_range: tuple[float, float, float, float]) -> None:
        self.scene = scene
        self.x1, self.y1, self.x2, self.y2 = pad_range
        left, right, bottom, top = scene.pad.margins
        wide, high = self.x2 - self.x1, self.y2 - self.y1
        scene.ax.set_xscale("linear")
        scene.ax.set_yscale("linear")
        scene.ax.set_xlim(self.x1 + left * wide, self.x2 - right * wide)
        scene.ax.set_ylim(self.y1 + bottom * high, self.y2 - top * high)

    def ndc(self, x: float, y: float) -> tuple[float, float]:
        """A point of the pad's range in the pad's NDC."""
        return (x - self.x1) / (self.x2 - self.x1), (y - self.y1) / (self.y2 - self.y1)

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        """A point of the pad's range as the canvas's pixel, unrounded."""
        return self.scene.pixel(*self.ndc(x, y))


#: An axis's two ends in the pad's coordinates.
Ends = list[tuple[float, float]]


def _axis_ends(view: View3D) -> dict[str, Ends]:
    """``PaintLegoAxis``'s ends of the x, y and z axes: the box's corners ``AxisVertex`` picks.

    A y axis that is all but upright is made exactly so.
    """
    corners = box_corners(view)
    ends = view.corners()
    tips = {name: [view.to_ndc(corners[k - 1])[:2] for k in pair]
            for name, pair in zip("xyz", (ends.x, ends.y, ends.z), strict=False)}  # fmt: skip
    if abs(tips["y"][0][0] - tips["y"][1][0]) < SHORT_AXIS:
        tips["y"][1] = (tips["y"][0][0], tips["y"][1][1])
    return tips


def _axis_option(name: str, a: tuple[float, float], b: tuple[float, float]) -> str | None:
    """The ``TGaxis`` option an axis is drawn with - its ticks' side - or none if it is too short.

    z's ticks go the way it runs up; x's and y's the way they run left.
    """
    if name == "z":
        sign, far = ("+" if b[1] > a[1] else "-"), SHORT_Z_AXIS
    else:
        sign, far = ("+" if a[0] > b[0] else "-"), SHORT_AXIS
    if abs(a[0] - b[0]) < far and abs(a[1] - b[1]) <= far:
        return None
    return "SDH=" + sign


def _axes(pad: _Pad, view: View3D, h: Any,
          logs: tuple[bool, bool, bool] = NO_LOGS) -> None:  # fmt: skip
    """``PaintLegoAxis``: x and y along the box's front bottom edges, z up its side."""
    tips = _axis_ends(view)
    for index, name in enumerate("xyz"):
        (a, b) = tips[name]
        chopt = _axis_option(name, a, b)
        if chopt is not None:
            span = view.rmin[index], view.rmax[index]
            if logs[index]:
                chopt, span = chopt + "G", (10.0 ** span[0], 10.0 ** span[1])
            _one_axis(pad, h, index, (a, b), chopt, span)


def _one_axis(pad: _Pad, h: Any, index: int, ends: Any, chopt: str,
              span: tuple[float, float]) -> None:  # fmt: skip
    """One of the box's axes as a ``TGaxis`` from the histogram's axis.

    As ``PaintLegoAxis`` sets it: its divisions never optimised when they
    are negative, x's and y's labels pushed out past their ticks, and y's
    title offset one and a half when it has none.
    """
    members = lookup(h, f"f{'XYZ'[index]}axis") or {}
    (x0, y0), (x1, y1) = (pad.ndc(*end) for end in ends)
    axis = axis_of(members, x0=x0, y0=y0, x1=x1, y1=y1, wmin=span[0], wmax=span[1], chopt=chopt,
                   pad=pad.scene.pixels, width=text_width(pad.scene))  # fmt: skip
    ndiv = axis.ndiv
    axis = replace(axis, ndiv=abs(ndiv), chopt=chopt + ("N" if ndiv < 0 else ""))
    if index < 2:
        axis = replace(axis, label_offset=axis.label_offset + axis.tick_size)
    if index == 1 and axis.title_offset == 0:
        axis = replace(axis, title_offset=1.5)

    def pixel(u: float, v: float) -> tuple[int, int]:
        """A point of the pad's NDC as the whole pixel ``TGaxis`` rounds it to."""
        px, py = pad.scene.pixel(u, v)
        return nint(px), nint(py)

    draw_painted(pad.scene, paint_axis(axis, pixel), axis)


def paint_three_d(scene: Scene, h: Any, option: str, cells: bool = True) -> None:
    """A two-dimensional histogram as ``LEGO`` or ``SURF``, with its box and axes - or,
    without ``cells``, just the box and axes, which a ``TGraph2D`` draws its points in:
    ``PaintTriangles``'s box, from the histogram's minimum to its maximum, no margin."""
    scene.ax.set_axis_off()  # no frame: the box is drawn instead
    logs = _logs(scene.pad) if cells else NO_LOGS
    table = _Table(h, logs)
    if table.hopeless:
        return
    if not cells:
        table.zmin, table.ztop = float(lookup(h, "fMinimum")), float(lookup(h, "fMaximum"))
        table.zmax = table.ztop
    kind = kind_of(option if cells else "") or Kind("", 0, True, True)
    table.skips = kind.skips
    _in_box(_plot(scene, h, table, kind), logs)


def _logs(pad: Any) -> tuple[bool, bool, bool]:
    """Which of x, y and z the pad draws logarithmically."""
    return bool(pad.logx), bool(pad.logy), bool(pad.logz)


def _plot(scene: Scene, h: Any, table: _Table, kind: Kind) -> Plot:
    """The table seen from the pad's angles, which from here on sets the pad's range."""
    theta = float(scene.pad.get("fTheta", THETA))
    phi = float(scene.pad.get("fPhi", PHI))
    view = View3D(*table.box(), -90 - phi, 90 - theta)
    pad = _Pad(scene, view.pad_range(scene.pad.margins))
    scene.view3d = (view, pad)
    screen = MovingScreen(view)
    zaxis = lookup(h, "fZaxis") or {}
    screen.grid_levels(int(lookup(zaxis, "fNdivisions", 510)) % 100)
    return Plot(scene, h, table, view, pad, screen, kind)


def _in_box(plot: Plot, logs: tuple[bool, bool, bool]) -> None:
    """The plot between its box's back and front, and its axes unless it is in another's."""
    kind, pad = plot.kind, plot.pad
    if not kind.same or kind.word == "LEGO":
        _backdrop(plot)
    FILLED.get(kind.word, {}).get(kind.digit, _mesh)(plot)
    draw_segments(pad, plot.screen.segments)
    if kind.front:
        front = [[pad.pixel(x, y) for x, y in line] for line in front_box(plot.screen)]
        add_line(plot.scene, front, plot.scene.colors.rgb(1), many=True)
    if not kind.same:
        _axes(pad, plot.view, plot.h, logs)


def _backdrop(plot: Plot) -> None:
    """``PadRange``'s background: the box's outline filled with the frame's colour."""
    scene = plot.scene
    colour, style = int(scene.pad.get("fFrameFillColor", 0)), scene.pad.get("fFrameFillStyle", 1001)
    if colour > 0 and int(style) != 0:
        outline = [plot.pad.pixel(x, y) for x, y in _outline(plot.view)]
        PaintedFaces(scene).fill(outline, scene.colors.rgb(colour))


def _outline(view: View3D) -> list[tuple[float, float]]:
    """The six corners of the box's shadow, from its lowest round by the left."""
    zs, ys, xs = zip(view.rmin[::-1], view.rmax[::-1], strict=True)
    corners = np.array([view.to_ndc((x, y, z))[:2] for z, y, x in itertools.product(zs, ys, xs)])
    across, up = view.extent()

    def level(side: float) -> float:
        """How far along the last corner is that is as high as ``side``."""
        return float(corners[np.abs(corners[:, 1] - side) <= ALIKE][-1, 0])

    def upright(side: float) -> tuple[float, float]:
        """The lowest and the highest corner on the left or the right."""
        heights = corners[np.abs(corners[:, 0] - side) <= ALIKE][:, 1]
        return float(heights.min()), float(heights.max())

    (a, b), (c, d) = upright(-across), upright(across)
    return [(level(-up), -up), (-across, a), (-across, b), (level(up), up), (across, d),
            (across, c)]  # fmt: skip


def _mesh(plot: Plot) -> None:
    """``LEGO``'s blocks or ``SURF``'s mesh, in lines with those behind hidden, if either; and
    the back walls where they show."""
    nx, ny = plot.table.values.shape
    if plot.kind.word == "LEGO":
        lego_cells(plot.screen, nx, ny, plot.table.block, plot.look)
    elif plot.kind.word == "SURF":
        surface_cells(plot.screen, nx - 1, ny - 1, plot.table.shown, plot.look)
    plot.walls()
