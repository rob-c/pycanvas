"""Filled boxes of whole pixels, as ``TImageDump::DrawBox`` fills them: many, in a few colours.

``TASImage`` fills a box from its first corner's pixel up to, and not on, its second's, and one
with no width or height is a pixel of it. A colour plot is thousands of them side by side, so
they are kept together: worked out as one picture of the pixels each colour is left on - a box
painted later lies over one painted before - and drawn a colour at a time.

An area with slanted sides is boxes too, a pixel high: ``TASImage::DrawFillArea`` fills each
row of it from where one side crosses the row to where the next does.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .raster import _artist_base, _rectangles, _runs

__all__ = ["PixelBoxes", "add_boxes", "area_boxes"]


class PixelBoxes(_artist_base()):  # type: ignore[misc]
    """Boxes of pixels - left, top, right, bottom, ``y`` down - each in one of ``colours``."""

    def __init__(self, scene: Any, boxes: Any, colours: list[Any], shade: Any) -> None:
        super().__init__()
        self.boxes = np.asarray(boxes, np.int64).reshape(-1, 4).copy()
        for low, high in ((0, 2), (1, 3)):
            flat = self.boxes[:, low] == self.boxes[:, high]
            self.boxes[flat, high] += 1
        self.colours, self.shade = colours, np.asarray(shade, np.int64)
        self.canvas_size = scene.canvas
        self.to_figure = scene.display

    def pixels(self) -> np.ndarray[Any, Any]:
        """Which colour each of the canvas's pixels is left, rows first, and -1 where none is."""
        width, height = (round(side) for side in self.canvas_size)
        found = np.full((height, width), -1, np.int64)
        for (x0, y0, x1, y1), shade in zip(self.boxes.tolist(), self.shade.tolist(), strict=True):
            found[max(y0, 0) : y1, max(x0, 0) : x1] = shade
        return found

    def draw(self, renderer: Any) -> None:
        """Pixel for pixel in a raster (Agg), and as filled boxes in anything else."""
        from matplotlib.backends.backend_agg import RendererAgg

        if not self.get_visible():
            return
        if isinstance(renderer, RendererAgg):
            self._draw_pixels(renderer)
        else:
            self._draw_boxes(renderer)

    def _filled(self, renderer: Any, path: Any, transform: Any, colour: Any) -> None:
        gc = renderer.new_gc()
        gc.set_foreground(colour)
        gc.set_antialiased(False)
        gc.set_linewidth(0.0)
        renderer.draw_path(gc, path, transform, colour)
        gc.restore()

    def _draw_pixels(self, renderer: Any) -> None:
        from matplotlib.transforms import IdentityTransform

        left, scale = self.pixels(), renderer.width / self.canvas_size[0]
        for shade in np.unique(left[left >= 0]):
            down, across = np.nonzero(left == shade)
            path = _rectangles(_runs(np.column_stack([across, down])), renderer.height, scale)
            self._filled(renderer, path, IdentityTransform(), self.colours[shade])

    def _draw_boxes(self, renderer: Any) -> None:
        from matplotlib.path import Path

        for shade in np.unique(self.shade):
            corners = self.boxes[self.shade == shade][:, [0, 1, 2, 1, 2, 3, 0, 3, 0, 1]]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
            path = Path(corners.reshape(-1, 2).astype(float), np.tile(codes, len(corners)))
            self._filled(renderer, path, self.to_figure, self.colours[shade])


def add_boxes(scene: Any, boxes: Any, colours: list[Any], shade: Any) -> PixelBoxes:
    """A :class:`PixelBoxes` in the pad, over everything drawn in it before."""
    made = PixelBoxes(scene, boxes, colours, shade)
    made.set_zorder(scene.layer())
    scene.ax.add_artist(made)
    made.set_clip_on(False)
    return made


def area_boxes(points: Any) -> np.ndarray[Any, Any]:
    """The boxes ``DrawFillArea`` fills of the area ``points`` go round: in each row of pixels
    from one side's crossing, rounded up, to just before the next one's, an even number of
    times round being outside."""
    start = np.floor(np.asarray(points, float) + 0.5).astype(np.int64).tolist()
    crossings: dict[int, list[int]] = {}
    for (x0, y0), (x1, y1) in zip(start, [*start[1:], start[0]], strict=True):
        if y1 < y0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        for row in range(y0, y1):
            crossings.setdefault(row, []).append(x0 - (y0 - row) * (x1 - x0) // (y1 - y0))
    made = []
    for row, across in sorted(crossings.items()):
        across.sort()
        pairs = zip(across[::2], across[1::2], strict=True)
        made += [(low, row, high, row + 1) for low, high in pairs if low < high]
    return np.array(made, np.int64).reshape(-1, 4)
