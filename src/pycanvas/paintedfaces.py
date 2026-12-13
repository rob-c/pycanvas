"""Faces of a surface painted one over another, from the back to the front.

A lego or a surface in colours hides what is behind it by being painted later: each face is
filled, then its edges are drawn, and the next one covers both. So the order fills and lines
come in is the picture, and they are kept here in that order and put down together: in a raster
pixel by pixel - a filled polygon as ``TASImage::DrawFillArea`` fills it, a line as ROOT draws
one - and as filled paths and strokes, in the same order, in anything else.

A surface in fifty colours is tens of thousands of polygons a pixel or two wide, so every
polygon's pixels are worked out at once, and each pixel left the colour of the last to cover it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from .raster import _artist_base, _rectangles, _runs, polyline_pixels, root_dashes, thin_pixels

__all__ = ["PaintedFaces", "Pen", "area_pixels"]

Points = Sequence[tuple[float, float]]
Array = np.ndarray[Any, Any]


class Pen(NamedTuple):
    """What a line is drawn with: its colour, how many pixels wide, and ``fLineStyle``."""

    colour: Any
    width: int = 1
    style: int = 1


class _Look(NamedTuple):
    """What pieces are painted with: a colour, and the pen of a line or ``None`` for a fill."""

    colour: Any
    pen: Pen | None


class _Batch(NamedTuple):
    """Pieces: the whole pixels they go through, end to end, how many each has, and its look."""

    points: Array
    counts: Array
    looks: Array

    def pieces(self) -> Iterator[tuple[Array, int]]:
        """Each piece's points, and its look."""
        ends = np.cumsum(self.counts).tolist()
        for start, end, look in zip([0, *ends[:-1]], ends, self.looks.tolist(), strict=True):
            yield self.points[start:end], look


class PaintedFaces(_artist_base()):  # type: ignore[misc]
    """Polygons and lines in the order they are added, each over those before it."""

    def __init__(self, scene: Any) -> None:
        super().__init__()
        self.batches: list[_Batch] = []
        self.looks: dict[_Look, int] = {}
        self.canvas_size = scene.canvas
        self.to_figure = scene.display
        self.set_zorder(scene.layer())
        scene.ax.add_artist(self)
        self.set_clip_on(False)

    def look(self, colour: Any, pen: Pen | None = None) -> int:
        """The number :meth:`add` knows a fill of ``colour``, or a line of ``pen``, by."""
        return self.looks.setdefault(_Look(tuple(colour), pen), len(self.looks))

    def add(self, points: Any, counts: Any, looks: Any) -> None:
        """Pieces through the canvas's pixels ``points``, the first ``counts[0]`` the first's:
        each a polygon or a line as its look says. One of no pixels' width is not drawn."""
        made = np.floor(np.asarray(points, float).reshape(-1, 2) + 0.5).astype(np.int64)
        self.batches.append(_Batch(made, np.asarray(counts, np.int64), np.asarray(looks, np.int64)))

    def fill(self, points: Points, colour: Any) -> None:
        """A polygon through ``points``, in the canvas's pixels."""
        self.add(points, [len(points)], [self.look(colour)])

    def line(self, points: Points, pen: Pen) -> None:
        """A line through ``points``."""
        self.add(points, [len(points)], [self.look(pen.colour, pen)])

    def _together(self) -> _Batch:
        columns = zip(*self.batches, strict=True)
        points, counts, looks = (np.concatenate(column) for column in columns)
        return _Batch(points, counts, looks)

    def pixels(self) -> Array:
        """Which look each of the canvas's pixels is left with, and -1 for none."""
        width, height = (round(side) for side in self.canvas_size)
        batch, filled = self._together(), np.array([look.pen is None for look in self.looks])
        fills = filled[batch.looks]
        found = [_owned(area_pixels(*_chosen(batch, fills)), np.flatnonzero(fills))]
        for look, number in self.looks.items():
            if look.pen is not None and look.pen.width > 0:
                mine = batch.looks == number
                lines = [points for points, one in batch.pieces() if one == number]
                found.append(_owned(_line_pixels(lines, look.pen, height), np.flatnonzero(mine)))
        piece, across, down = np.concatenate(found).T
        seen = (across >= 0) & (down >= 0) & (across < width) & (down < height)
        left = np.full(height * width, -1, np.int64)
        np.maximum.at(left, down[seen] * width + across[seen], piece[seen])
        return np.where(left < 0, -1, batch.looks[left]).reshape(height, width)

    def draw(self, renderer: Any) -> None:
        """Pixel for pixel in a raster (Agg), and as paths in anything else."""
        from matplotlib.backends.backend_agg import RendererAgg

        if not self.get_visible() or not self.batches:
            return
        if isinstance(renderer, RendererAgg):
            self._draw_pixels(renderer)
        else:
            self._draw_paths(renderer)

    def _draw_pixels(self, renderer: Any) -> None:
        from matplotlib.transforms import IdentityTransform

        left, scale = self.pixels(), renderer.width / self.canvas_size[0]
        for look, number in self.looks.items():
            down, across = np.nonzero(left == number)
            if len(down):
                path = _rectangles(_runs(np.column_stack([across, down])), renderer.height, scale)
                gc = _context(renderer, look, 0.0)
                renderer.draw_path(gc, path, IdentityTransform(), look.colour)
                gc.restore()

    def _draw_paths(self, renderer: Any) -> None:
        from matplotlib.path import Path
        from matplotlib.transforms import IdentityTransform

        looks, batch, still = list(self.looks), self._together(), IdentityTransform()
        contexts = [_context(renderer, look, 0.72 * look.pen.width if look.pen else 0.0)
                    for look in looks]  # fmt: skip
        middles = np.array([0.5 * (look.pen is not None) for look in looks])
        shift = np.repeat(middles[batch.looks], batch.counts)[:, None]
        placed = batch._replace(points=self.to_figure.transform(batch.points + shift))
        for points, number in placed.pieces():
            look = looks[number]
            if look.pen is None:
                path = Path(np.vstack([points, points[:1]]), _ring(len(points)))
                renderer.draw_path(contexts[number], path, still, look.colour)
            elif look.pen.width > 0:
                renderer.draw_path(contexts[number], Path(points), still, None)
        for context in contexts:
            context.restore()


def _ring(count: int) -> Any:
    """The codes of a closed path through ``count`` points."""
    from matplotlib.path import Path

    return [Path.MOVETO, *[Path.LINETO] * (count - 1), Path.CLOSEPOLY]


def _chosen(batch: _Batch, which: Array) -> tuple[Array, Array]:
    """The points and the counts of the pieces ``which`` is true of."""
    return batch.points[np.repeat(which, batch.counts)], batch.counts[which]


def _owned(pixels: Array, owners: Array) -> Array:
    """Rows of ``piece, x, y`` with each piece's number among all of them, not its own kind."""
    return np.column_stack([owners[pixels[:, 0]], pixels[:, 1:]])


def _line_pixels(lines: list[Array], pen: Pen, height: float) -> Array:
    """Every pixel of each line, with which it is of, as ``pen`` draws it."""
    dashes = root_dashes(pen.style)
    if pen.width == 1 and not dashes:
        return thin_pixels(lines)
    found = [polyline_pixels(line, pen.width, dashes, height) for line in lines]
    numbers = np.repeat(np.arange(len(lines)), [len(one) for one in found])
    return np.column_stack([numbers, np.concatenate(found)])


def area_pixels(points: Any, counts: Any) -> Array:
    """Every pixel ``DrawFillArea`` fills of each polygon, with which it is of: the pixels of
    :func:`~.boxes.area_boxes`, worked out for all of them at once."""
    points, counts = np.asarray(points, np.int64).reshape(-1, 2), np.asarray(counts, np.int64)
    owner = np.repeat(np.arange(len(counts)), counts)
    after = np.arange(1, len(points) + 1)
    after[np.cumsum(counts) - 1] -= counts
    down = points[:, 1] <= points[after, 1]
    top = np.where(down[:, None], points, points[after])
    bottom = np.where(down[:, None], points[after], points)
    side, row = _counted(top[:, 1], bottom[:, 1])
    (x0, y0), (x1, y1) = top[side].T, bottom[side].T
    across = x0 - (y0 - row) * (x1 - x0) // (y1 - y0)
    order = np.lexsort((across, row, owner[side]))
    low, high = across[order][::2], across[order][1::2]
    span, x = _counted(low, high)
    at = order[::2][span]
    return np.column_stack([owner[side][at], x, row[at]])


def _counted(first: Array, last: Array) -> tuple[Array, Array]:
    """The whole numbers from each ``first`` to before its ``last``, and which each is of."""
    many = np.maximum(last - first, 0)
    which = np.repeat(np.arange(len(first)), many)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(many) - many, many) + first[which]


def _context(renderer: Any, look: _Look, width: float) -> Any:
    gc = renderer.new_gc()
    gc.set_foreground(look.colour)
    gc.set_antialiased(False)
    gc.set_linewidth(width)
    dashes = root_dashes(look.pen.style) if look.pen else ()
    if dashes:
        gc.set_dashes(0, [0.72 * length for length in dashes])
    return gc
