"""Legos and surfaces in colours, against ROOT 6.40.04's pictures of the same.

``data/surfaces.C`` draws them, 320 by 240 pixels each and with no letter in them, and
``data/surfaces.png`` is the lot of them one above the other.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.image import imread
from pyfit import Function
from pyhist.hist import Histogram

from pycanvas import Canvas, data
from pycanvas.boxes import area_boxes
from pycanvas.colors import Colors
from pycanvas.colourlevels import UNSET_LEVEL, USER_CONTOUR, levels_of
from pycanvas.cutout import CutOut
from pycanvas.hls import darkened, relit
from pycanvas.legoplot import _log_range, _Table
from pycanvas.model import Primitive
from pycanvas.paintedfaces import area_pixels
from pycanvas.surfaces import Kind, kind_of, palette_bands

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 320, 240
NO_STATS = 1 << 9
#: ``surfaces.C``'s cases, in its order.
CASES = re.findall(r'\{"([^"]+)", (\d)\}', (DATA / "surfaces.C").read_text())


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held: list[tuple[object, str]]) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _made() -> Histogram:
    i, j = np.meshgrid(np.arange(1, 8), np.arange(1, 7), indexing="ij")
    heights = ((i * 7 + j * j * 3) % 11).astype(float)
    made = Histogram.new("h", (np.arange(-1.0, 7.0), np.arange(1.0, 8.0)), heights)
    made._core["fBits"] = NO_STATS
    made._core["TAttLine"]["fLineColor"], made._core["TAttFill"]["fFillColor"] = 2, 861
    for axis in ("fXaxis", "fYaxis", "fZaxis"):
        made._core[axis]["TAttAxis"]["fLabelSize"] = 0.0
    return made


def _saved(held: list[tuple[object, str]], path: Path, **pad: object) -> None:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, **pad}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(path)


def _drawn(held: list[tuple[object, str]], tmp_path: Path, **pad: object) -> np.ndarray:
    _saved(held, tmp_path / "c.png", **pad)
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def _told(h: Histogram, option: str) -> None:
    """The contour levels a case's option asks ``surfaces.C`` for."""
    if "told" in option:
        h._core["fContour"] = np.array([1.0, 2.0, 5.0, 8.0])
        h._core["fBits"] |= USER_CONTOUR
    if "many" in option:
        h._core["fContour"] = np.zeros(120)


def _pad(digits: int) -> dict[str, object]:
    pad: dict[str, object] = {"fFrameFillColor": 5} if digits & 1 else {}
    if digits & 2:
        pad |= {"fTheta": -25.0, "fPhi": 130.0}
    return pad | dict.fromkeys(("fLogx", "fLogy", "fLogz"), int(bool(digits & 4)))


@pytest.mark.parametrize("at", range(len(CASES)), ids=[f"{one} {pad}" for one, pad in CASES])
def test_a_lego_or_a_surface_is_the_pixels_root_draws(at: int, tmp_path: Path) -> None:
    case, digits = CASES[at]
    h, option = _made(), re.sub("told|many|over", "", case)
    _told(h, case)
    held: list[tuple[object, str]] = [(h, option)]
    if "over" in case:
        over = _made()
        over.scale(0.5)
        over._bins.reshape(8, 9)[3, 3] = 9.0
        over._core["TAttLine"]["fLineColor"] = 4
        held.append((over, option + " same"))
    here = _drawn(held, tmp_path, **_pad(int(digits)))
    root = np.rint(imread(DATA / "surfaces.png")[HIGH * at : HIGH * (at + 1), :, :3] * 255)
    assert np.any(here != root, axis=2).sum() == 0


def _function(contour: object) -> Function:
    made = Function("f", "x*y", range=((0.0, 2.0), (0.0, 2.0)))
    if contour is not None:
        made.members["fContour"] = np.asarray(contour, float)
    return made


def test_a_functions_surface_has_the_levels_the_function_was_given() -> None:
    def kept(contour: object) -> object:
        return levels_of(data.function_surface(_function(contour)), np.array([0.0, 4.0]), False)

    assert (kept(None).number, kept(None).user) == (20, ())
    assert (kept([UNSET_LEVEL, 0, 0]).number, kept([UNSET_LEVEL, 0, 0]).user) == (3, ())
    assert kept([1.0, 2.0]).user == (1.0, 2.0)


def test_a_surface_within_a_cut_leaves_out_bins_and_keeps_the_box(tmp_path: Path) -> None:
    whole, outside = _made(), np.ones((7, 6), bool)
    outside[2:5, 2:5] = False
    part = CutOut(whole, outside)
    table = _Table(part)
    assert (table.zmin, table.zmax) == (_Table(whole).zmin, _Table(whole).zmax)
    assert table.block(1, 1) is None and table.shown(1, 1) is None
    assert table.block(3, 3) == _Table(whole).block(3, 3)
    assert table.shown(3, 3) == _Table(whole).square(3, 3)
    for option in ("lego1", "surf1"):
        bare = _drawn([(part, option)], tmp_path) != 255
        assert 0 < bare.sum() < (_drawn([(whole, option)], tmp_path) != 255).sum()


@pytest.mark.parametrize(
    ("option", "wanted"),
    [
        ("surf5", Kind("SURF", 3, True, True)),
        ("LEGO2 0 SAME", Kind("LEGO", 2, True, True, same=True, skips=True)),
        ("surf1 0bbfb", Kind("SURF", 1, False, False)),
        ("colz", None),
    ],
)
def test_an_options_kind_is_its_word_its_digit_and_what_is_left_out(
    option: str, wanted: Kind | None
) -> None:
    assert kind_of(option) == wanted


@pytest.mark.parametrize(
    ("ends", "stored", "wanted"),
    [
        ((1.0, 100.0), {}, (np.log10(0.5), 2 + np.log10(2 * (0.9 / 0.95)))),
        ((1.0, 100.0), {"fMinimum": 10.0, "fMaximum": 1000.0}, (1.0, 3.0)),
        ((-5.0, 100.0), {"fMaximum": 100.0}, (-1 + np.log10(0.5), 2.0)),
        ((-5.0, 1e6), {"fMaximum": 1e6}, (np.log10(0.5), 6.0)),
        ((-5.0, -1.0), {"fMaximum": 0.0}, (-2 + np.log10(0.5), 1.0)),
        ((1.0, 100.0), {"fMinimum": 500.0, "fMaximum": 100.0}, (-1.0, 2.0)),
    ],
)
def test_a_logarithmic_z_starts_a_thousandth_of_the_way_up_where_it_must(
    ends: tuple[float, float], stored: dict[str, float], wanted: tuple[float, float]
) -> None:
    assert _log_range(*ends, SimpleNamespace(members=stored)) == pytest.approx(wanted)


def test_an_axis_with_nothing_above_zero_has_no_logarithmic_plot(tmp_path: Path) -> None:
    h = Histogram.new("h", (np.arange(-4.0, 0.0), np.arange(1.0, 5.0)), np.ones((3, 3)))
    h._core["fBits"] = NO_STATS
    assert _Table(h, (True, False, False)).hopeless
    assert np.all(_drawn([(h, "surf1")], tmp_path, fLogx=1) == 255)
    assert np.any(_drawn([(h, "surf1")], tmp_path) != 255)


def test_levels_that_do_not_rise_colour_no_face(tmp_path: Path) -> None:
    h = _made()
    h._core["fContour"] = np.array([5.0, 2.0])
    h._core["fBits"] |= USER_CONTOUR
    plain = _drawn([(h, "surf1")], tmp_path)
    assert len(np.unique(plain.reshape(-1, 3), axis=0)) == 3  # the paper, the box and the mesh
    assert palette_bands(SimpleNamespace(), None) is None


def test_surf6_of_contents_below_zero_on_a_logarithmic_scale_has_no_lines(tmp_path: Path) -> None:
    h = _made()
    h.scale(-1.0)
    lines = _drawn([(h, "surf6")], tmp_path, fLogz=1)
    red = np.all(lines == Colors().rgb(2) * np.array([255, 255, 255]), axis=2)
    assert not red.any()


def test_a_vector_picture_has_the_faces_filled_and_stroked_in_order(tmp_path: Path) -> None:
    h = _made()
    h._core["TAttLine"]["fLineStyle"], h._core["TAttLine"]["fLineWidth"] = 2, 3
    _saved([(h, "lego1")], tmp_path / "c.svg")
    drawn = (tmp_path / "c.svg").read_text()
    assert drawn.count("stroke-dasharray") >= 42 and drawn.count("z\n") >= 42
    h._core["TAttLine"]["fLineStyle"] = 1
    _saved([(h, "lego1")], tmp_path / "s.svg")
    assert (tmp_path / "s.svg").read_text().count("stroke-dasharray") < 42


def test_lines_of_no_width_leave_the_faces_without_a_mesh(tmp_path: Path) -> None:
    h = _made()
    h._core["TAttLine"]["fLineWidth"] = 0
    assert np.array_equal(_drawn([(h, "surf1 bb fb")], tmp_path),
                          _drawn([(h, "surf2 bb fb")], tmp_path))  # fmt: skip
    for option in ("surf1", "surf2"):
        _saved([(h, f"{option} bb fb")], tmp_path / f"{option}.svg")
    strokes = [(tmp_path / f"{option}.svg").read_text().count("<path") for option in
               ("surf1", "surf2")]  # fmt: skip
    assert strokes[0] == strokes[1]


def test_a_dashed_mesh_has_gaps_and_a_wide_one_more_pixels(tmp_path: Path) -> None:
    def red(width: int, style: int) -> int:
        h = _made()
        h._core["TAttLine"]["fLineWidth"], h._core["TAttLine"]["fLineStyle"] = width, style
        h._core["TAttFill"]["fFillColor"] = 0
        here = _drawn([(h, "lego1 bb fb")], tmp_path)
        return int(np.all(here == [255, 0, 0], axis=2).sum())

    assert 0 < red(1, 2) < red(1, 1) < red(3, 1)


def test_a_flat_surface_with_no_levels_to_colour_it_by_is_nothing_but_its_axes(
    tmp_path: Path,
) -> None:
    flat = Histogram.new("h", (np.arange(4.0), np.arange(4.0)), np.full((3, 3), -1.0))
    flat._core["fBits"] = NO_STATS
    bare = _drawn([(flat, "surf2 bb fb")], tmp_path, fLogz=1)
    assert np.array_equal(_drawn([(flat, "surf7 bb fb")], tmp_path, fLogz=1), bare)


def test_text_after_a_surface_is_placed_in_the_views_range(tmp_path: Path) -> None:
    """``PadRange`` makes the pad's middle the box's, at nought, so a marker there is in the
    middle of the frame whatever the histogram's axes are."""
    mark = Primitive("TMarker", {"fX": 0.0, "fY": 0.0, "fMarkerStyle": 21, "fMarkerColor": 3,
                                 "fMarkerSize": 1.0})  # fmt: skip
    here = _drawn([(_made(), "surf bb fb"), (mark, "")], tmp_path)
    green = np.all(here == np.rint(np.array(Colors().rgb(3)) * 255), axis=2)
    down, across = np.nonzero(green)
    assert (down.mean(), across.mean()) == pytest.approx((HIGH / 2, WIDE / 2), abs=1.5)


@pytest.mark.parametrize("classname", ["TPaveText", "TPaveLabel"])
def test_an_empty_pave_called_title_is_the_pads_title(classname: str, tmp_path: Path) -> None:
    h = _made()
    h._core["TNamed"]["fTitle"] = "words"
    pave = Primitive(classname, {"fName": "title", "fX1NDC": 0.1, "fX2NDC": 0.1, "fY1NDC": 0.1,
                                 "fY2NDC": 0.1, "fBorderSize": 0, "fFillStyle": 0})  # fmt: skip
    top = _drawn([(h, "surf"), (pave, "")], tmp_path)[:20]
    assert np.any(top != 255) == (classname == "TPaveLabel")


@pytest.mark.parametrize(
    ("rgb", "dark"),
    [
        ((1.0, 0.0, 0.0), (178, 0, 0)),
        ((0.0, 1.0, 0.0), (0, 178, 0)),
        ((0.0, 0.0, 1.0), (0, 0, 178)),
        ((1.0, 0.0, 0.5), (178, 0, 89)),
        ((1.0, 0.5, 0.0), (178, 89, 0)),
        ((0.5, 0.5, 0.5), (89, 89, 89)),
    ],
)
def test_a_dark_colour_is_seven_tenths_as_light(
    rgb: tuple[float, float, float], dark: tuple[int, int, int]
) -> None:
    assert tuple(round(one * 255) for one in darkened(rgb)) == dark


def test_a_shade_has_the_fraction_of_its_255ths_dropped_as_roots_hex_has() -> None:
    """kAzure+1 under ``SURF4``'s lamp: single precision leaves the blue a hair under 255."""
    shade = relit((0.2, 0.6, 1.0), 0.4 + 9 * (0.5 / 28))
    assert [round(one * 255) for one in shade] == [30, 142, 254]


def test_the_frames_colour_behind_the_box_is_not_there_when_its_fill_is_hollow(
    tmp_path: Path,
) -> None:
    plain = _drawn([(_made(), "surf")], tmp_path)
    assert np.array_equal(
        _drawn([(_made(), "surf")], tmp_path, fFrameFillColor=5, fFrameFillStyle=0), plain
    )


def test_a_picture_with_no_faces_and_one_not_shown_draw_nothing(tmp_path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from pycanvas.paintedfaces import PaintedFaces

    figure = Figure(figsize=(1, 1))
    canvas = FigureCanvasAgg(figure)
    scene = SimpleNamespace(canvas=(100, 100), display=None, ax=figure.add_axes((0, 0, 1, 1)),
                            layer=lambda: 5.0)  # fmt: skip
    scene.ax.set_axis_off()
    blank = np.asarray(canvas.buffer_rgba()) if canvas.draw() is None else None
    faces = PaintedFaces(scene)
    canvas.draw()
    assert np.array_equal(np.asarray(canvas.buffer_rgba()), blank)
    faces.fill([(10, 10), (50, 10), (50, 50)], (1.0, 0.0, 0.0))
    faces.set_visible(False)
    canvas.draw()
    assert np.array_equal(np.asarray(canvas.buffer_rgba()), blank)


def test_many_areas_are_filled_at_once_as_each_is_alone() -> None:
    """Polygons of three to seven corners, some crossing themselves and some flat."""
    random = np.random.default_rng(4)
    polygons = [random.integers(-6, 25, (count, 2)) for count in random.integers(3, 8, 200)]
    polygons.append(np.array([[3, 5], [9, 5], [6, 5]]))
    rows = [(at, *row) for at, one in enumerate(polygons) for row in area_boxes(one).tolist()]
    wanted = [(at, x, y) for at, x0, y, x1, _y1 in rows for x in range(x0, x1)]
    found = area_pixels(np.concatenate(polygons), [len(one) for one in polygons])
    assert sorted(map(tuple, found.tolist())) == sorted(wanted)
