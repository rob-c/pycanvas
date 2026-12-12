"""ROOT's markers and lines, in the canvas's pixels, as ``TImageDump`` draws them.

``TImageDump::DrawPolyMarker`` draws each marker at the whole pixel its
point rounds to, ``8 * fMarkerSize`` pixels across (less for a marker with
a thick outline): a dot is one pixel, 6 and 7 a small and a larger cross of
pixels, 20 (and 8) a filled disc of radius ``int(size / 2)``, 21 a filled
square, 22 and 23 triangles, and so on - each a polygon filled or outlined,
or a few lines. :func:`marker_path` is that shape as a path about the
point's pixel, and :func:`draw_markers` puts one at every point.

A line is drawn between the pixels its ends round to, ``fLineWidth``
pixels wide: straight across or down a line of that many pixels, and
otherwise a square brush that thick moved along it (``TASImage::DrawWideLine``).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from . import stamps
from .raster import straight_pixels
from .styles import DPI

__all__ = ["PixelMarks", "draw_markers", "marker_path", "marker_pixels", "marker_stamp"]

#: ``kBASEMARKER``: how many pixels across a marker of size 1 is.
BASE = 8
#: The markers drawn as a single pixel: ``TImageDump``'s 1, and 9 to 19.
DOT_STYLES = frozenset({1, *range(9, 20)})
#: The outlined styles that 50 and every number after it are again, wider line by wider line.
THICKER = (2, 3, 5, 24, 25, 26, 27, 28, 30, 32, 35, 36, 37, 38, 40, 42, 44, 46)
#: The first of them, whose lines are two pixels wide.
FIRST_THICKER = 50

#: The corners ``TImageDump::DrawPolyMarker`` gives each shape, as fractions of its size about
#: its middle, ``y`` down, in its order - which the outline, drawn corner to corner, follows.
CROSS = ((-1 / 6, -1 / 6), (-1 / 6, -0.5), (1 / 6, -0.5), (1 / 6, -1 / 6), (0.5, -1 / 6),
         (0.5, 1 / 6), (1 / 6, 1 / 6), (1 / 6, 0.5), (-1 / 6, 0.5), (-1 / 6, 1 / 6),
         (-0.5, 1 / 6), (-0.5, -1 / 6))  # fmt: skip
STAR = ((0.0, 0.5), (0.112255, 0.15451), (0.47552, 0.15451), (0.181635, -0.05902),
        (0.29389, -0.40451), (0.0, -0.19098), (-0.29389, -0.40451), (-0.181635, -0.05902),
        (-0.47552, 0.15451), (-0.112255, 0.15451))  # fmt: skip
UP = ((0.0, -0.5), (0.5, 0.5), (-0.5, 0.5))
DOWN = ((-0.5, -0.5), (0.5, -0.5), (0.0, 0.5))
DIAMOND = ((0.0, -0.5), (1 / 3, 0.0), (0.0, 0.5), (-1 / 3, 0.0))
THREE_TRIANGLES = ((0.0, 0.0), (-0.25, -0.5), (-0.5, 0.0), (0.5, 0.0), (0.25, -0.5),
                   (-0.25, 0.5), (0.25, 0.5))  # fmt: skip
FOUR_TRIANGLES = ((0.0, 0.0), (0.25, 0.5), (0.5, 0.25), (0.0, 0.0), (0.5, -0.25), (0.25, -0.5),
                  (0.0, 0.0), (-0.25, -0.5), (-0.5, -0.25), (0.0, 0.0), (-0.5, 0.25),
                  (-0.25, 0.5))  # fmt: skip
FOUR_POINTS = ((0.0, 0.5), (-0.125, 0.125), (-0.5, 0.0), (-0.125, -0.125), (0.0, -0.5),
               (0.125, -0.125), (0.5, 0.0), (0.125, 0.125))  # fmt: skip
CROSSED = ((0.0, 0.25), (-0.25, 0.5), (-0.5, 0.25), (-0.25, 0.0), (-0.5, -0.25), (-0.25, -0.5),
           (0.0, -0.25), (0.25, -0.5), (0.5, -0.25), (0.25, 0.0), (0.5, 0.25),
           (0.25, 0.5))  # fmt: skip
#: How much the corners of a hole are moved, for its sides to meet those of the shape round it.
OUT, IN = 1.005, 0.995

#: Each filled marker's corners; 21, a square, is measured by its side.
FILLED: dict[int, tuple[tuple[float, float], ...]] = {
    22: UP, 23: DOWN, 29: STAR, 33: DIAMOND, 34: CROSS,
    39: THREE_TRIANGLES, 41: FOUR_TRIANGLES, 43: FOUR_POINTS,
    45: ((0.1, 0.1), (0.25, 0.5), (-0.25, 0.5), (-0.1, 0.1), (-0.5, 0.25), (-0.5, -0.25),
         (-0.1, -0.1), (-0.25, -0.5), (0.25, -0.5), (0.1, -0.1), (0.5, -0.25), (0.5, 0.25),
         (0.1, 0.1)),
    47: CROSSED,
    48: ((0.0, 0.25 * OUT), *CROSSED[1:], (0.0, 0.25 * IN), (0.25 * IN, 0.0), (0.0, -0.25 * IN),
         (-0.25 * IN, 0.0), (0.0, 0.25 * IN)),
    49: ((-1 / 6, -1 / 6 * OUT), *CROSS[1:], (-1 / 6, -1 / 6 * IN), (-1 / 6, 1 / 6),
         (1 / 6, 1 / 6), (1 / 6, -1 / 6), (-1 / 6, -1 / 6 * OUT)),
}  # fmt: skip
#: Each outlined marker's corners, the last where its line stops; 25 is a square, as 21 is.
OUTLINED: dict[int, tuple[tuple[float, float], ...]] = {
    26: (*UP, UP[0]), 27: (*DIAMOND, DIAMOND[0]), 28: (*CROSS, CROSS[0]), 30: (*STAR, STAR[0]),
    32: (*DOWN, DOWN[0]),
    35: ((-0.5, 0.0), (0.0, -0.5), (0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.5, 0.0), (0.0, 0.5),
         (0.0, -0.5)),
    36: ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5), (0.5, 0.5),
         (-0.5, 0.5), (0.5, -0.5)),
    37: (*THREE_TRIANGLES, (0.0, 0.0)),
    38: ((-0.5, 0.0), (-0.5, -0.25), (-0.25, -0.5), (0.25, -0.5), (0.5, -0.25), (0.5, 0.25),
         (0.25, 0.5), (-0.25, 0.5), (-0.5, 0.25), (-0.5, 0.0), (0.5, 0.0), (0.0, 0.0),
         (0.0, -0.5), (0.0, 0.5), (0.0, 0.0)),
    40: (*FOUR_TRIANGLES, (0.0, 0.0)), 42: (*FOUR_POINTS, FOUR_POINTS[0]),
    44: ((0.0, 0.0), (0.25, 0.5), (-0.25, 0.5), (0.25, -0.5), (-0.25, -0.5), (0.0, 0.0),
         (0.5, 0.25), (0.5, -0.25), (-0.5, 0.25), (-0.5, -0.25), (0.0, 0.0)),
    46: (*CROSSED, CROSSED[0]),
}  # fmt: skip
#: A square's corners, in the order ``DrawRectangle`` draws its sides.
SQUARE = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
#: Half the width of ``TImageDump``'s diagonal cross: ``0.707`` of half a marker.
DIAGONAL = 0.5 * 0.707
#: The markers made of lines: plus, cross and asterisk, as pairs of ends.
PLUS = ((-0.5, 0.0, 0.5, 0.0), (0.0, -0.5, 0.0, 0.5))
TIMES = ((-DIAGONAL, -DIAGONAL, DIAGONAL, DIAGONAL), (-DIAGONAL, DIAGONAL, DIAGONAL, -DIAGONAL))
STROKES: dict[int, tuple[tuple[float, float, float, float], ...]] = {
    2: PLUS, 5: TIMES, 3: PLUS + TIMES, 31: PLUS + TIMES,
}  # fmt: skip
#: The styles that have a shape; any other is drawn as a single pixel.
SHAPED = frozenset({6, 7, 20, 21, 24, 25, *STROKES, *FILLED, *OUTLINED})
#: Where a marker's corners are truncated about: a pixel well inside a picture, as any is, so
#: that a corner a rounding short of a whole pixel is on it, as ROOT's is.
INSIDE = 256


def base_style(style: int) -> int:
    """``TAttMarker::GetMarkerStyleBase``, then ``TImageDump``'s own folding of the styles."""
    style = abs(int(style))
    base = THICKER[(style - FIRST_THICKER) % len(THICKER)] if style >= FIRST_THICKER else style
    base = {4: 24, 8: 20}.get(base, base)
    return base if base in SHAPED else 1


def line_width(style: int) -> int:
    """``TAttMarker::GetMarkerLineWidth``: two pixels for the first styles from 50, then three."""
    return max((abs(int(style)) - FIRST_THICKER) // len(THICKER) + 2, 1)


def marker_pixels(style: int, size: float) -> float:
    """How many pixels across ``TImageDump`` draws a marker."""
    base = base_style(style)
    pixels = (float(np.float32(size)) - math.floor(line_width(style) / 2) / 4) * BASE
    return pixels * {6: 0.2, 7: 0.3}.get(base, 1.0)


def _dots(base: int) -> list[tuple[int, int]]:
    """The pixels of the dot markers, about the point: 1 alone, 6 a plus of five, 7 nine."""
    plus = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]
    corners = [(-1, -1), (-1, 1), (1, 1), (1, -1)]
    return {6: plus, 7: corners + plus}.get(base, [(0, 0)])


def _corner(x: float, y: float, m: float) -> tuple[int, int]:
    """A corner of a marker ``m`` across, truncated to a whole pixel as ROOT truncates it."""
    return int(INSIDE + x * m) - INSIDE, int(INSIDE + y * m) - INSIDE


def _corners(points: Iterable[tuple[float, float]], m: float) -> list[tuple[int, int]]:
    """Each corner of a shape, in whole pixels."""
    return [_corner(x, y, m) for x, y in points]


def _strokes(base: int, m: float) -> list[list[tuple[int, int]]]:
    """The two ends of each line of a marker made of lines, in whole pixels."""
    return [_corners([(x1, y1), (x2, y2)], m) for x1, y1, x2, y2 in STROKES[base]]


@functools.lru_cache(maxsize=256)
def marker_stamp(style: int, size: float, alpha: int = 255) -> np.ndarray[Any, Any]:
    """The pixels ``TImageDump`` sets for a marker about its point's: ``dx, dy, coverage``.

    ``alpha`` is its colour's, of 255: ROOT draws a disc that lets what is under it through as
    rings one inside another, and a thick ring with a brush that does so as well as the colour.
    """
    base, m, width = base_style(style), marker_pixels(style, size), line_width(style)
    if base in (20, 24):
        return _round_stamp(int(m / 2), width, base == 20, alpha)
    if base in STROKES:
        return np.concatenate([stamps.outline(ends, width) for ends in _strokes(base, m)])
    if base in (21, 25):
        corner, side = _corner(-0.5, -0.5, m), int(max(m, 0.0))
        return stamps.rectangle(corner, side) if base == 21 else _square(corner, side, width)
    if base in FILLED:
        return stamps.filled(_corners(FILLED[base], m))
    if base in OUTLINED:
        return stamps.outline(_corners(OUTLINED[base], m), width)
    return stamps.pixels(_dots(base))


def _round_stamp(radius: int, width: int, disc: bool, alpha: int) -> np.ndarray[Any, Any]:
    """A ring, a disc, or the rings a see-through disc is made of with its middle pixel."""
    if not disc:
        ring = stamps.circle(radius, width)
        return ring if width == 1 else ring * [1, 1, alpha] // [1, 1, 255]
    if alpha == 255:
        return stamps.circle(radius, width, fill=True)
    rings = [stamps.circle(inner, 1) for inner in range(radius, 0, -1)]
    return np.concatenate([*rings, stamps.pixels([(0, 0)])])


def _square(corner: tuple[int, int], side: int, width: int) -> np.ndarray[Any, Any]:
    """``DrawRectangle``: a square's four sides, its corners set by both that meet there."""
    (left, top), right, bottom = corner, corner[0] + side, corner[1] + side
    ends = ((left, top, right, top), (right, top, right, bottom),
            (left, bottom, right, bottom), (left, top, left, bottom))  # fmt: skip
    sides = [straight_pixels(*end, width, down=at % 2 == 1) for at, end in enumerate(ends)]
    return stamps.pixels([at for xs, ys in sides for at in zip(xs, ys, strict=True)])


@functools.lru_cache(maxsize=256)
def marker_path(style: int, size: float) -> tuple[Any, bool, int]:
    """A marker as a path in pixels about the middle of its point's pixel, ``y`` down.

    Returns the path, whether it is filled, and its outline's width. It is what a PDF or an
    SVG draws, and a picture of other than ROOT's size; one of ROOT's size has the pixels of
    :func:`marker_stamp`.
    """
    from matplotlib.path import Path

    base, m, width = base_style(style), marker_pixels(style, size), line_width(style)
    if base in (1, 6, 7):
        square = Path.unit_rectangle()
        squares = [square.transformed(_shift(dx - 0.5, dy - 0.5)) for dx, dy in _dots(base)]
        return Path.make_compound_path(*squares), True, 0
    if base in (20, 24):
        radius = int(m / 2)
        circle = Path.circle((0.0, 0.0), radius + (0.5 if base == 20 else 0.0))
        return circle, base == 20, width
    if base in STROKES:
        lines = [Path(ends) for ends in _strokes(base, m)]
        return Path.make_compound_path(*lines), False, width
    solid = base == 21 or base in FILLED
    points = SQUARE if base in (21, 25) else FILLED[base] if solid else OUTLINED[base]
    corners = _corners(points, m)
    if solid or base == 25:  # a closed path's last vertex is its closing code: the first again
        corners.append(corners[0])
    return Path(corners, closed=solid), solid, width


def _shift(dx: float, dy: float) -> Any:
    """A move by ``dx`` and ``dy`` pixels, placing a dot marker's square about its point."""
    from matplotlib.transforms import Affine2D

    return Affine2D().translate(dx, dy)


def _collection_base() -> Any:
    """matplotlib's ``PathCollection``, imported only once a marker is drawn."""
    from matplotlib.collections import PathCollection

    return PathCollection


class PixelMarks(_collection_base()):  # type: ignore[misc]
    """Markers drawn pixel for pixel as ROOT's in a raster of ROOT's size, and as the
    collection of paths they also are in anything else."""

    #: The pixels of one marker, opaque and see-through: ``style`` and ``size`` as given.
    root_marker: tuple[int, float] = (1, 1.0)
    #: The colour the markers are drawn in.
    root_color: Any = "black"

    def draw(self, renderer: Any) -> None:
        """The markers' own pixels where one of the raster's is one of the canvas's."""
        from matplotlib.backends.backend_agg import RendererAgg

        if not isinstance(renderer, RendererAgg) or self.figure.dpi != DPI:
            super().draw(renderer)
        elif self.get_visible():
            self._stamp(renderer)

    def _stamp(self, renderer: Any) -> None:
        """Each marker's pixels laid over those already drawn."""
        from matplotlib.colors import to_rgba

        colour = to_rgba(self.root_color)
        placed = self.get_offset_transform().transform(self.get_offsets())
        points = np.column_stack([placed[:, 0], renderer.height - placed[:, 1]])
        stamp = marker_stamp(*self.root_marker, alpha=math.floor(colour[3] * 255))
        picture = np.asarray(renderer.buffer_rgba())
        stamps.blend(picture, np.floor(points + 1e-6).astype(np.int64), stamp, colour)


def draw_markers(scene: Any, pixels: np.ndarray[Any, Any], style: int, size: float,
                 color: Any) -> None:  # fmt: skip
    """A marker at each of ``pixels`` - the canvas's, ``y`` down, rounded - as ``TImageDump``'s."""
    from matplotlib.transforms import Affine2D

    if not len(pixels):
        return
    path, filled, width = marker_path(int(style), float(size))
    scale = Affine2D().scale(1 / 100, 1 / 100) + scene.figure.dpi_scale_trans
    points = np.rint(np.asarray(pixels, dtype=float)) + 0.5
    collection = PixelMarks(
        [path.transformed(Affine2D().scale(1, -1))], offsets=points, transform=scale,
        facecolors=[color] if filled else ["none"], edgecolors=["none"] if filled else [color],
        linewidths=[0.72 * max(width, 1)], zorder=scene.layer(), clip_on=False,
        urls=EACH_ALONE,
    )  # fmt: skip
    collection.root_marker, collection.root_color = (int(style), float(size)), color
    if hasattr(collection, "set_offset_transform"):
        collection.set_offset_transform(scene.display)
    else:  # pragma: no cover - matplotlib before 3.6 keeps it unexposed
        collection._transOffset = scene.display
    collection.set_gid(MARKER_GID)
    scene.ax.add_collection(collection, autolim=False)


#: Two links, both to nothing: a collection with more than one is drawn marker by marker. One of
#: a single path otherwise goes through Agg's stamp, which rounds each point to a whole pixel
#: and puts the marker's middle one pixel right of, and one below, the pixel it was given.
EACH_ALONE = (None, None)
#: What marks a marker's collection, which is placed at pixels' middles and never snapped.
MARKER_GID = "root-markers"
