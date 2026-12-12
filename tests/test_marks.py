"""Markers land on the pixel their point rounds to, as ``TImageDump`` puts them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D

from pycanvas.marks import draw_markers

#: The size of the picture drawn on, in pixels each way.
SIDE = 100


def inked(points: list[tuple[float, float]], style: int) -> np.ndarray:
    """How dark each pixel is, ``y`` down, once markers of ``style`` are drawn at ``points``."""
    figure = Figure(figsize=(1, 1), dpi=SIDE)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.axis("off")
    down = Affine2D().scale(1, -1).translate(0, SIDE)
    scene = SimpleNamespace(figure=figure, ax=ax, display=down, layer=lambda: 1)
    draw_markers(scene, np.array(points), style, 1.0, "black")
    canvas.draw()
    return 255.0 - np.asarray(canvas.buffer_rgba())[:, :, 0]


@pytest.mark.parametrize("style", [20, 24])
@pytest.mark.parametrize("points", [[(20.0, 30.0)], [(20.3, 29.6), (60.0, 70.0)]])
def test_a_round_marker_is_centred_on_the_pixel_its_point_rounds_to(points, style) -> None:
    ink = inked(points, style)[21:40, 11:30]  # nine pixels either side of (20, 30)
    rows, columns = np.mgrid[-9:10, -9:10]
    middle = [float((ink * place).sum() / ink.sum()) for place in (columns, rows)]
    assert middle == pytest.approx([0.0, 0.0], abs=0.01)
