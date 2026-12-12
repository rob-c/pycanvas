"""``CONT`` and ``CONT4``: the levels of a histogram filled, each in its colour of the palette.

``PaintContour`` fills the curves its segments join into, each level's over the one before, so
what lies below the first level crossed stays bare. ``CONT4`` is ``SURF2`` seen from above: all
of the grid of the bins' centres, the lowest level too.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .boxes import add_boxes, area_boxes
from .colourlevels import Levels, shades
from .contour import contoured
from .contourlist import contour_curves
from .raster import frame_clip
from .scene import Scene

__all__ = ["paint_contour_areas", "paint_contour_bands"]


def paint_contour_areas(scene: Scene, layer: Any, scale: Levels) -> None:
    """``CONT``: what each level goes round, filled in its colour, in the order ROOT fills."""
    from .datapaint import pixels_of

    levels, values = contoured(layer, scale)
    colours, shade = shades(scene, scale, np.arange(len(levels)))
    corner = (float(scene.ax.get_xlim()[0]), float(scene.ax.get_ylim()[0]))
    made, ranks = [np.empty((0, 4), np.int64)], []
    for level, curves in contour_curves(layer.x, layer.y, values, levels, corner):
        for curve in curves:
            xs, ys = zip(*curve, strict=True)
            made.append(_clipped(scene, area_boxes(pixels_of(scene, xs, ys))))
            ranks += [shade[level]] * len(made[-1])
    add_boxes(scene, np.concatenate(made), colours, ranks)


def _clipped(scene: Scene, boxes: Any) -> Any:
    """What of each of ``boxes`` is in the frame."""
    left, top, right, bottom = frame_clip(scene)
    cut = np.clip(boxes, (left, top, left, top), (right, bottom, right, bottom))
    return cut[(cut[:, 0] < cut[:, 2]) & (cut[:, 1] < cut[:, 3])]


def paint_contour_bands(scene: Scene, layer: Any, scale: Levels) -> None:
    """``CONT4``: every height between the bins' centres in its level's colour."""
    levels, values = contoured(layer, scale)
    colours, shade = shades(scene, scale, np.arange(len(levels)))
    scene.ax.contourf(layer.x, layer.y, values.T, levels=[*levels, scale.widened(0.01).high],
                      colors=[colours[one] for one in shade], extend="max",
                      antialiased=False, zorder=scene.layer())  # fmt: skip
