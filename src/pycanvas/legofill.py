"""What each numbered ``LEGO`` and ``SURF`` paints, in ``THistPainter``'s order.

The box's back walls come before faces that are filled, which cover them, and after the ones
drawn as lines, which hide them. ``LEGO1`` has them both times, so a wall's edge is drawn
where a block stopped short of it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import numpy as np

from .colourlevels import CONTOURS, levels_of
from .lego import MovingScreen, Segment
from .legofaces import (
    Point,
    back_box,
    draw_hidden_levels,
    lego_blocks,
    level_lines,
    surface_cells,
    surface_squares,
)
from .model import lookup
from .paintedfaces import Pen
from .raster import add_line
from .surfaces import Faces, Kind, block_colours, corner_lights, lamplight, palette_bands
from .view3d import View3D

__all__ = ["FILLED", "Plot", "draw_segments"]

Look = tuple[int, int, int]


def draw_segments(pad: Any, segments: list[Segment]) -> None:
    """The visible pieces, one pixel line per colour, width and style."""
    grouped: dict[Look, list[Any]] = {}
    for one in segments:
        grouped.setdefault((one.color, one.width, one.style), []).append(
            [pad.pixel(one.x1, one.y1), pad.pixel(one.x2, one.y2)])
    for (color, width, style), lines in grouped.items():
        add_line(pad.scene, lines, pad.scene.colors.rgb(color), width, style, many=True)


class Plot(NamedTuple):
    """One histogram in its box: the scene, its table of bins, the view, and the screen that
    hides lines."""

    scene: Any
    h: Any
    table: Any
    view: View3D
    pad: Any
    screen: MovingScreen
    kind: Kind

    @property
    def look(self) -> Look:
        """The histogram's line: its colour, width and style."""
        return (int(lookup(self.h, "fLineColor", 1)), int(lookup(self.h, "fLineWidth", 1)),
                int(lookup(self.h, "fLineStyle", 1)))  # fmt: skip

    @property
    def squares(self) -> tuple[int, int]:
        """How many squares there are between the bins' middles, along x and along y."""
        nx, ny = self.table.values.shape
        return nx - 1, ny - 1

    def cells(self, towards: bool) -> Iterator[tuple[int, int, list[Point]]]:
        """The squares there are to draw, in the order the painter takes them."""
        return surface_squares(self.view, *self.squares, self.table.shown, towards)

    def surface(self) -> Any:
        """The squares' corners from the back to the front, as one array."""
        return np.array([points for _ix, _iy, points in self.cells(True)]).reshape(-1, 4, 3)

    def faces(self, mesh: bool) -> Faces:
        """Where faces are painted, edged in the histogram's line if there is a ``mesh``."""
        colour, width, style = self.look
        pen = Pen(self.scene.colors.rgb(colour), width, style) if mesh else None
        return Faces(self.scene, self.view, self.pad, pen)

    def walls(self) -> None:
        """The back walls, where nothing drawn through the screen yet hides them."""
        if self.kind.back and not (self.kind.same and self.lined):
            back_box(self.screen)

    @property
    def lined(self) -> bool:
        """Whether this is a surface in lines, whose walls come last, and only once in a box."""
        return self.kind.word == "SURF" and self.kind.digit in (0, 3, 6)

    def flush(self) -> None:
        """What has been drawn through the screen put on the pad, below what comes next."""
        draw_segments(self.pad, self.screen.segments)
        self.screen.segments.clear()

    def levels(self) -> Any:
        """The contour levels the colours stand for, or none on an impossible scale."""
        pad = self.scene.pad
        values = np.asarray(self.h.values(), float)
        return levels_of(self.h, values, pad.logz, int(pad.get("fNumberContours", CONTOURS)))


def _blocks(plot: Plot) -> Any:
    nx, ny = plot.table.values.shape
    return lego_blocks(plot.view, nx, ny, plot.table.block, towards=True)


def _plain_lego(mesh: bool, shadows: bool) -> Callable[[Plot], None]:
    """``LEGO1``: blocks of the fill colour. ``LEGO3`` has no ``mesh``, ``LEGO4`` no dark sides."""

    def paint(plot: Plot) -> None:
        plot.walls()
        plot.flush()
        colours = block_colours(plot.scene, int(lookup(plot.h, "fFillColor", 0)), shadows)
        faces = plot.faces(mesh)
        for side, points in _blocks(plot):
            faces.plain(points, colours[side in (1, 3)])
        plot.walls()

    return paint


def _shaded_lego(plot: Plot) -> None:
    """``LEGO2``: blocks in the palette's colours, by height."""
    plot.walls()
    plot.flush()
    sides = np.array([points for _side, points in _blocks(plot)]).reshape(-1, 4, 3)
    plot.faces(True).banded(sides, sides[..., 2], palette_bands(plot.scene, plot.levels()))


def _shaded_surface(mesh: bool) -> Callable[[Plot], None]:
    """``SURF1``, and without the ``mesh`` ``SURF2``: the palette's colours, by height."""

    def paint(plot: Plot) -> None:
        plot.walls()
        plot.flush()
        squares = plot.surface()
        plot.faces(mesh).banded(squares, squares[..., 2], palette_bands(plot.scene, plot.levels()))

    return paint


def _lid(plot: Plot, points: list[Point]) -> list[Point]:
    """A square lifted to the top of the box."""
    return [(x, y, plot.view.rmax[2]) for x, y, _z in points]


def _projected(plot: Plot) -> None:
    """``SURF3``: the colours on the box's lid, and the mesh alone below them."""
    squares = plot.surface()
    lid = squares.copy()
    lid[..., 2] = plot.view.rmax[2]
    plot.faces(False).banded(lid, squares[..., 2], palette_bands(plot.scene, plot.levels()))
    surface_cells(plot.screen, *plot.squares, plot.table.shown, plot.look)
    plot.walls()


def _lit(plot: Plot) -> None:
    """``SURF4``: the fill colour, lit from over the viewer's shoulder."""
    plot.walls()
    plot.flush()
    bands = lamplight(plot.scene, int(lookup(plot.h, "fFillColor", 0)))
    lights = corner_lights(plot.view, plot.table.square, *plot.squares)
    lit = [[lights[ix - 1 + a, iy - 1 + b] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
           for ix, iy, _points in plot.cells(True)]  # fmt: skip
    plot.faces(False).banded(plot.surface(), lit, bands)


def _level_mesh(plot: Plot) -> None:
    """``SURF6``: where the surface crosses each contour level, and no mesh; the walls are
    lined at the same levels."""
    levels = plot.levels()
    plot.screen.levels = levels.widened(0.01).starts() if levels is not None else []
    for _ix, _iy, points in plot.cells(False):
        draw_hidden_levels(plot.screen, points, plot.look)
    plot.walls()


def _lined(plot: Plot) -> None:
    """``SURF7``: ``SURF2``, and on the lid a line where it crosses each division of z."""
    _shaded_surface(False)(plot)
    colour, width, style = plot.look
    pen, faces = Pen(plot.scene.colors.rgb(colour), width, style), plot.faces(False)
    for _ix, _iy, points in plot.cells(False):
        heights = [z for _x, _y, z in points]
        ring, values = [*_lid(plot, points), _lid(plot, points)[0]], [*heights, heights[0]]
        for at in (0, 2):
            faces.lines(level_lines(plot.screen, ring[at : at + 3], values[at : at + 3]), pen)


#: How each option that fills its faces, or draws more than a mesh, is painted, by its digit.
FILLED: dict[str, dict[int, Callable[[Plot], None]]] = {
    "LEGO": {
        1: _plain_lego(True, True), 2: _shaded_lego,
        3: _plain_lego(False, True), 4: _plain_lego(True, False), 9: Plot.walls,
    },
    "SURF": {
        1: _shaded_surface(True), 2: _shaded_surface(False), 3: _projected, 4: _lit,
        6: _level_mesh, 7: _lined,
    },
}  # fmt: skip
