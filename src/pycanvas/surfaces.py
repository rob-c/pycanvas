"""Legos and surfaces in colours: the faces ``TPainter3dAlgorithms`` fills.

``SURF1`` cuts each square between four bins' middles into two triangles, the one leaning away
first, and fills each between its levels in the palette's colours (``DrawFaceMode2``);
``SURF2`` leaves out the mesh. ``SURF3`` paints the colours flat on the box's lid, over the
plain mesh of ``SURF``. ``SURF4`` is one colour under a lamp, each corner as bright as the mean
slope of the squares round it makes it (``GouraudFunction``). ``SURF6`` is the level lines
alone, those behind hidden, and ``SURF7`` is ``SURF2`` with lines on the lid. ``LEGO1``,
``LEGO3`` and ``LEGO4`` fill a block's sides in its colour and the darker one of it, the last
two without mesh and without the dark; ``LEGO2`` shades the blocks by height.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from .bands import banded
from .colourlevels import Levels, shades
from .hls import darkened
from .iso import AMBIENT, LIGHT, QA, QD, QS, SHADES, luminosity
from .iso import shades as lamp_shades
from .paintedfaces import PaintedFaces, Pen

__all__ = ["Banding", "Faces", "Kind", "kind_of", "lamplight", "corner_lights", "palette_bands"]

Point = tuple[float, float, float]
Values = np.ndarray[Any, Any]
#: ``kEpsFaceMode2``: how much more a triangle must lean for its order to change.
LEAN = 1e-12
#: ``DefineColorLevels``: no more levels than this are painted.
MOST_LEVELS = 99
#: The corners of a face's two halves.
HALVES = ((0, 1, 2), (2, 3, 0))
#: The grey a lego is filled in when its colour is black, whose mesh would not show.
NOT_BLACK = 17


class Kind(NamedTuple):
    """What an option asks for: ``LEGO`` or ``SURF``, the digit after it, whether the box has
    its back walls and its front edges, whether it is drawn in another's axes (``SAME``), and
    whether a lego leaves out its empty blocks (``0``)."""

    word: str
    digit: int
    back: bool
    front: bool
    same: bool = False
    skips: bool = False


def kind_of(option: str) -> Kind | None:
    """The :class:`Kind` in a draw option, or ``None``. ``SURF5`` is for round plots only,
    and ``SURF3`` is drawn for it."""
    upper = option.upper()
    found = re.search(r"(LEGO|SURF)(\d?)", upper)
    if found is None:
        return None
    word, digit = found[1], int(found[2] or 0)
    if word == "SURF" and digit == 5:
        digit = 3
    rest = upper[found.end() :]
    return Kind(word, digit, "BB" not in upper, "FB" not in upper, "SAME" in upper,
                word == "LEGO" and "0" in rest)  # fmt: skip


class Banding(NamedTuple):
    """Where each band of colour starts, and the bands' colours, the first below them all."""

    starts: list[float]
    colours: list[Any]


def palette_bands(scene: Any, levels: Levels | None) -> Banding | None:
    """``DefineColorLevels``: the palette's colours from each contour level up, or none where
    the levels do not rise, when ROOT fills no face."""
    if levels is None:
        return None
    starts = levels.widened(0.01).starts()[:MOST_LEVELS]
    if any(after <= before for before, after in itertools.pairwise(starts)):
        return None
    colours, shade = shades(scene, levels._replace(number=len(starts)), np.arange(len(starts)))
    below = scene.colors.rgb(scene.pad.get("fFillColor", 0))
    return Banding(starts, [below, *(colours[one] for one in shade)])


def lamplight(scene: Any, fill: int) -> Banding:
    """``SURF4``'s 28 shades of the fill colour, from no light to all of it."""
    low, high = AMBIENT * QA, AMBIENT * QA + (LIGHT + 0.1) * (QD + QS)
    starts = [low + at * ((high - low) / SHADES) for at in range(SHADES + 1)]
    lit = lamp_shades(scene.colors.rgb(fill))
    below = scene.colors.rgb(scene.pad.get("fFillColor", 0))
    return Banding(starts, [below, lit[0], *lit])


def corner_lights(view: Any, square: Callable[[int, int], list[Point]], nx: int,
                  ny: int) -> Values:  # fmt: skip
    """``GouraudFunction``: how bright the surface is at each corner of its ``nx`` by ``ny``
    squares, from the mean of the directions the four round it face - the nearest square
    standing for one past the edge."""
    slopes = np.array([[_slope(square(ix, iy)) for iy in range(1, ny + 1)]
                       for ix in range(1, nx + 1)])  # fmt: skip
    lights = np.empty((nx + 1, ny + 1))
    for i, j in np.ndindex(lights.shape):
        (left, right), (under, over) = (_beside(i, nx), _beside(j, ny))
        meeting = slopes[left, under] + slopes[right, under] + slopes[right, over]
        lights[i, j] = luminosity(view, meeting + slopes[left, over])
    return lights


def _beside(corner: int, count: int) -> tuple[int, int]:
    """The squares either side of a corner, or the last one twice at an edge."""
    return max(corner - 1, 0), min(corner, count - 1)


def _slope(corners: list[Point]) -> Any:
    """The direction a square faces: its diagonals' cross product, of length one."""
    one, two, three, four = (np.array(corner) for corner in corners)
    across = np.cross(three - one, four - two)
    return across / np.sqrt(across @ across)


class Pieces(NamedTuple):
    """Polygons or lines before they are in order: their points end to end, how many each has,
    its look, and a key that says when it is painted."""

    points: Values
    counts: Values
    looks: Values
    keys: Values


class Faces:
    """Faces painted from the back to the front, through one view of the box."""

    def __init__(self, scene: Any, view: Any, pad: Any, pen: Pen | None) -> None:
        self.scene, self.view, self.pad, self.pen = scene, view, pad, pen
        self.painted = PaintedFaces(scene)

    def _pixels(self, points: Any) -> Values:
        """Points of the box as the canvas's pixels."""
        x, y, z = np.moveaxis(np.asarray(points, float), -1, 0)
        return self._placed(np.stack(self.view.to_ndc((x, y, z))[:2], axis=-1))

    def _placed(self, flat: Values) -> Values:
        return np.stack(self.pad.pixel(flat[..., 0], flat[..., 1]), axis=-1)

    def banded(self, faces: Any, values: Any, bands: Banding | None) -> None:
        """``DrawFaceMode2``: four-sided ``faces`` as two triangles each, the one that turns
        less the painter's way first, filled band by band and then edged; and last the line
        between the two, where they lean different ways."""
        points = np.asarray(faces, float).reshape(-1, 4, 3)
        heights = np.asarray(values, float).reshape(-1, 4)
        x, y, z = np.moveaxis(points, -1, 0)
        flat = np.stack(self.view.to_ndc((x, y, z))[:2], axis=-1)
        turns = np.stack([_turns(flat[:, one]) for one in HALVES], axis=1)
        order = np.where(turns[:, :1] > turns[:, 1:] + LEAN, [[1, 0]], [[0, 1]])
        corners = np.array(HALVES)[order]  # of each face, each half's three corners
        rows = np.arange(len(points))[:, None, None]
        halves, levels = flat[rows, corners].reshape(-1, 3, 2), heights[rows, corners]
        pieces = [] if bands is None else [self._bands(halves, levels.reshape(-1, 3), bands)]
        if self.pen is not None:
            pieces += self._edges(halves, flat[:, [0, 2]][turns[:, 0] * turns[:, 1] <= 0],
                                  np.flatnonzero(turns[:, 0] * turns[:, 1] <= 0))  # fmt: skip
        self._add(pieces)

    def _bands(self, halves: Values, levels: Values, bands: Banding) -> Pieces:
        parts = banded(halves, levels, bands.starts)
        looks = np.array([self.painted.look(colour) for colour in bands.colours])
        return Pieces(parts.points, parts.counts, looks[parts.band], parts.triangle * 2.0)

    def _edges(self, halves: Values, between: Values, faces: Values) -> list[Pieces]:
        """Each half's edges, after its fill, and the lines ``between`` the halves of some
        ``faces``, after both."""
        pen = self.painted.look(self.pen.colour, self.pen)
        return [Pieces(one.reshape(-1, 2), np.full(len(one), one.shape[1]),
                       np.full(len(one), pen), key)
                for one, key in ((halves, np.arange(len(halves)) * 2.0 + 1),
                                 (between, faces * 4.0 + 3.5))]  # fmt: skip

    def _add(self, pieces: list[Pieces]) -> None:
        """Pieces of several kinds put down in the order their keys say."""
        if not pieces:
            return
        points, counts, looks, keys = (np.concatenate(one) for one in zip(*pieces, strict=True))
        order = np.argsort(keys, kind="stable")
        starts = np.cumsum(counts) - counts
        begins = np.cumsum(counts[order]) - counts[order]
        taken = np.arange(len(points)) + np.repeat(starts[order] - begins, counts[order])
        self.painted.add(self._placed(points[taken]), counts[order], looks[order])

    def plain(self, points: list[Point], colour: Any) -> None:
        """``DrawFaceMode3``: a face in one colour, with its edges."""
        shown = self._pixels([*points, points[0]])
        self.painted.fill(shown[:-1], colour)
        if self.pen is not None:
            self.painted.line(shown, self.pen)

    def lines(self, lines: list[tuple[Point, Point]], pen: Pen) -> None:
        """``DrawLevelLines``: lines drawn over everything, hidden by nothing."""
        if lines:
            many = len(lines)
            look = self.painted.look(pen.colour, pen)
            self.painted.add(self._pixels(lines), np.full(many, 2), np.full(many, look))


def _turns(corners: Values) -> Values:
    """Twice the area of each triangle, below zero for one that turns clockwise."""
    (x0, y0), (x1, y1), (x2, y2) = np.moveaxis(corners, 0, -1)
    return np.asarray((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))


def block_colours(scene: Any, fill: int, shadows: bool) -> tuple[Any, Any]:
    """``LEGO1``'s two colours: its fill colour, and the dark one of it for two of its sides."""
    main = scene.colors.rgb(NOT_BLACK if fill == 1 else fill)
    return main, darkened(main) if shadows else main
