"""Markers and lines are the pixels ROOT sets, every one, as its own pictures of them show.

The pictures in ``data`` are ROOT 6.40.04's, of every marker style at five sizes - one of them
in a colour half let through - and of lines of seven widths, solid and dashed, in every
direction; ``data/pixels.C`` draws them.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.image import imread

from pycanvas import stamps
from pycanvas.colors import Colors
from pycanvas.datapaint import _outline
from pycanvas.fonts import extent
from pycanvas.marks import base_style, line_width, marker_path, marker_stamp
from pycanvas.marks import draw_markers as draw
from pycanvas.model import Primitive
from pycanvas.raster import add_line
from pycanvas.scene import Scene
from pycanvas.shapes import ellipse

DATA = Path(__file__).parent / "data"
#: The size of ROOT's pictures, and each size of marker drawn in one.
WIDE, HIGH = 1000, 600
SIZES = {"tiny": 0.3, "small": 0.7, "default": 1.0, "large": 2.5, "clear": 1.5}

#: ``ellipses.C``'s: the middle, the radii, the angles, the tilt, the fill and the line's width.
ELLIPSES = [
    (0.2, 0.3, 0.15, 0.2, 0, 360, 0, 0, 1),
    (0.6, 0.5, 0.2, 0.1, 0, 360, 30, 0, 2),
    (0.8, 0.8, 0.01, 0.01, 0, 360, 0, 0, 1),
    (0.3, 0.75, 0.1, 0.15, 0, 90, 0, 0, 1),
    (0.8, 0.2, 0.1, 0.12, 20, 200, 0, 5, 1),
    (0.55, 0.85, 0.08, 0.08, 0, 360, 0, 3, 3),
]


def _scene(width: int = WIDE, height: int = HIGH, dpi: int = 100) -> Scene:
    figure = Figure(figsize=(width / 100, height / 100), dpi=dpi)
    pad = SimpleNamespace(margins=(0, 0, 0, 0))
    scene = Scene(figure, pad, (0, 0, 1, 1), Colors(), (width, height), [])
    scene.ax = figure.add_axes((0, 0, 1, 1))
    scene.ax.axis("off")
    return scene


def _shown(scene: Scene) -> np.ndarray:
    canvas = FigureCanvasAgg(scene.figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].astype(int)


def _roots(name: str) -> np.ndarray:
    return np.rint(imread(DATA / f"{name}.png")[:, :, :3] * 255).astype(int)


@pytest.mark.parametrize("name", SIZES)
def test_every_marker_is_drawn_in_the_pixels_root_draws_it_in(name):
    scene = _scene()
    ink = (0.0, 0.0, 0.0, 0.5) if name == "clear" else "black"
    for style in range(1, 100):
        at = (30 + 40 * ((style - 1) % 20), 30 + 40 * ((style - 1) // 20))
        draw(scene, np.array([at], dtype=float), style, SIZES[name], ink)
    # a ring's soft edge rounds a level apart, where ROOT's alpha is a byte of its colour's
    assert np.abs(_shown(scene) - _roots(f"markers-{name}")).max() <= 1


def test_lines_of_every_width_dash_and_direction_are_the_pixels_root_draws():
    scene = _scene()
    for k in range(112):
        x, y, turn, reach = 35 + 70 * (k % 14), 35 + 70 * (k // 14), 0.41 * k, 5 + 7 * k % 28
        dx, dy = reach * math.cos(turn), reach * math.sin(turn)
        ends = [(int(x - dx), HIGH - int(y - dy)), (int(x + dx), HIGH - int(y + dy))]
        add_line(scene, ends, "black", 1 + k % 14 % 7, 1 if k % 14 < 7 else 1 + k // 14 % 5)
    assert np.abs(_shown(scene) - _roots("lines")).max() == 0


def test_a_style_from_fifty_is_one_before_it_again_with_wider_lines():
    assert [base_style(style) for style in (50, 53, 67, 68, 86)] == [2, 24, 46, 2, 2]
    assert [line_width(style) for style in (20, 49, 50, 67, 68, 86)] == [1, 1, 2, 2, 3, 4]
    assert [base_style(style) for style in (4, 8, 12, 0, -21)] == [24, 20, 1, 1, 21]


def test_markers_laid_over_each_other_darken_only_where_they_are_see_through():
    middle = []
    for ink in ((0.0, 0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0)):
        scene = _scene(20, 20)
        draw(scene, np.full((2, 2), 10.0), 21, 0.5, ink)
        middle.append(int(_shown(scene)[10, 10, 0]))
    assert middle == [63, 0]  # (255 * 128 >> 8) * 128 >> 8, in the whole numbers ROOT mixes in


def test_a_marker_over_the_edge_is_what_is_inside_and_one_that_is_hidden_is_not_drawn():
    scene = _scene(20, 20)
    draw(scene, np.array([[0.0, 0.0], [19.0, 19.0]]), 21, 1.0, "black")
    assert (_shown(scene)[:, :, 0] == 0).sum() == 4 * 4 + 5 * 5
    (marks,) = scene.ax.collections
    marks.set_visible(False)
    assert (_shown(scene) == 255).all()
    draw(scene, np.zeros((0, 2)), 21, 1.0, "black")
    assert len(scene.ax.collections) == 1


@pytest.mark.parametrize("style", [1, 2, 3, 5, 7, 20, 21, 22, 24, 25, 29, 32, 38, 45, 49, 51])
def test_a_picture_of_another_size_or_kind_draws_a_marker_by_its_outline(style, tmp_path):
    scene = _scene(40, 40, dpi=300)
    draw(scene, np.array([[20.0, 20.0]]), style, 2.0, "black")
    shown = _shown(scene)
    rows, columns = np.nonzero(shown[:, :, 0] < 128)
    reach = 3 * (np.abs(marker_path(style, 2.0)[0].vertices).max() + 2)
    assert shown.shape == (120, 120, 3)
    assert abs(rows - 61.5).max() <= reach and abs(columns - 61.5).max() <= reach
    FigureCanvasSVG(scene.figure).print_svg(tmp_path / "mark.svg")
    assert "root-markers" in (tmp_path / "mark.svg").read_text()


def test_a_marker_too_small_for_its_shape_is_still_a_pixel_where_root_sets_one():
    assert marker_stamp(21, 0.0).tolist() == [[0, 0, 255]]
    assert marker_stamp(20, 0.1).tolist() == []  # a disc of no radius is none
    assert marker_stamp(20, 0.1, alpha=127).tolist() == [[0, 0, 255]]  # but its middle is
    picture = np.full((2, 2, 4), 255, dtype=np.uint8)
    stamps.blend(picture, np.zeros((1, 2), dtype=int), marker_stamp(20, 0.1), (0, 0, 0, 1.0))
    assert (picture == 255).all()


def test_blanks_after_a_text_are_as_wide_as_each_is_and_are_counted_once():
    """ROOT's ``GetXsize`` adds each one's advance; their glyphs, which have no outline, reach
    nowhere."""
    bare, one, three = (extent(text, 42, 18).width for text in ("Mean", "Mean ", "Mean   "))
    assert three - bare == 3 * (one - bare) > 0
    assert extent(" Mean", 42, 18).width > bare


@pytest.mark.parametrize(("ends", "first", "last"), [
    ((-1.0, 4.0), (0.0, 0.0), (3.0, 0.0)),
    ((0.0, 3.0), (0.0, 1.0), (3.0, 2.0)),
    ((1.0, 2.0), (0.0, 1.0), (3.0, 2.0)),
])  # fmt: skip
def test_an_outline_drops_to_the_baseline_at_an_end_inside_the_frame(ends, first, last):
    """And not on the frame's own side, which stays black in ``data/steps.png``."""
    axes = SimpleNamespace(get_xlim=lambda: ends, get_ylim=lambda: (0.0, 5.0))
    layer = SimpleNamespace(edges=[0.0, 1.0, 2.0, 3.0], values=[1.0, 4.0, 2.0], baseline=None)
    xs, ys = _outline(SimpleNamespace(ax=axes), layer)
    assert (xs[0], ys[0]) == first and (xs[-1], ys[-1]) == last


def test_a_web_pages_level_line_is_two_rows_of_pixels_half_as_dark():
    """ROOT 7's page draws along the edge between two rows, where a picture fills one."""
    for paged, rows in ((False, [255, 0, 255]), (True, [128, 128, 255])):
        scene = _scene(60, 40)
        scene.paged = paged
        add_line(scene, [(10, 20), (50, 20)], "black", 1, 1)
        assert np.abs(_shown(scene)[19:22, 30, 0] - rows).max() <= 1
    scene = _scene(60, 40)
    scene.paged = True
    add_line(scene, [(10, 20), (50, 20)], "black", 1, 2)
    assert 0 < (_shown(scene)[20, 10:50, 0] < 200).sum() < 40  # dashed as it is in a picture


@pytest.mark.parametrize("font", [42, 41])
def test_a_web_page_centres_a_text_on_half_the_height_of_an_x(font):
    """A formula and a string alike: 0.26 of the size under the point, whatever the letters."""
    from pycanvas.latex import paint_latex

    low = {}
    for paged in (False, True):
        scene = _scene(200, 100)
        scene.paged = paged
        paint_latex(scene, "8000", (100, 50),
                    {"font": font, "size": 0.4, "color": 1, "align": 22, "angle": 0.0})  # fmt: skip
        dark = np.where((_shown(scene)[:, :, 0] < 128).any(axis=1))[0]
        low[paged] = int(dark[-1])
    # to the pixel, and one more where another FreeType shades a letter's last row lighter
    assert low[True] == pytest.approx(50 + 0.26 * 37, abs=2.0)
    assert low[False] >= low[True] + 2


def test_a_web_pages_point_stands_halfway_between_its_bins_whole_pixels():
    """And its bar is as long on either side; a point with no bar is on the pixel nearest it."""
    from pycanvas.datapaint import _whole

    centre = np.array([[10.45, 20.5], [31.4, 7.2]])
    middle, (up, down, left, right) = _whole(
        centre, np.array([15.2, 3.0]), np.array([25.7, 9.9]),
        np.array([7.6, 31.4]), np.array([13.3, 31.4]),
    )  # fmt: skip
    assert middle.tolist() == [[11, 21], [31, 7]]
    assert (up.tolist(), down.tolist()) == ([15, 3], [26, 10])
    assert (left.tolist(), right.tolist()) == ([8, 31], [14, 31])


def test_a_web_pages_points_are_painted_on_those_pixels():
    from pymultiplot.model import Look, Points

    from pycanvas.datapaint import paint_points

    rows = {}
    for paged in (False, True):
        scene = _scene(100, 100)
        scene.pad = SimpleNamespace(margins=(0, 0, 0, 0))
        scene.paged = paged
        scene.ax.set_xlim(0, 100)
        scene.ax.set_ylim(0, 100)
        half = np.array([2.85])
        paint_points(scene, Points(x=np.array([10.45]), y=np.array([50.0]), xlow=half, xhigh=half,
                                   ylow=half * 4, yhigh=half * 4, look=Look(color="black")))
        rows[paged] = np.where(_shown(scene)[45, :, 0] < 200)[0].tolist()
    assert rows[True] == [10, 11]  # along the edge between two columns, at 11
    assert rows[False] == [10]


def test_an_ellipse_is_outlined_in_the_pixels_root_outlines_it_in():
    """``data/ellipses.C``'s: whole, tilted, filled, small, and slices that go by their centre."""
    scene = _scene(796, 572)
    for number, (x, y, across, up, low, high, tilt, fill, width) in enumerate(ELLIPSES):
        prim = Primitive("TEllipse", {
            "fX1": x, "fY1": y, "fR1": across, "fR2": up, "fPhimin": low, "fPhimax": high,
            "fTheta": tilt, "fFillColor": fill, "fFillStyle": 1001 if fill else 0,
            "fLineColor": 1, "fLineStyle": 1 + number % 2, "fLineWidth": width,
        })  # fmt: skip
        ellipse(scene, prim, "")
    apart = np.abs(_shown(scene) - _roots("ellipses")).max(axis=2) > 30
    assert apart.sum() <= 100  # between the dashes of a wide outline, where a fill's rim shows
