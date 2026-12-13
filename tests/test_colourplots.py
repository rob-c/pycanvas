"""Colour plots, their scales and filled contours, against ROOT 6.40.04's pictures of the same.

``data/colours.C`` draws them, 320 by 240 pixels each and with no letter in them, and
``data/colours.png`` is the fifteen one above the other.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import imread
from pyhist.hist import Histogram
from pyhist.profile import Profile

from pycanvas import Canvas, data, paletteaxis
from pycanvas.boxes import PixelBoxes, area_boxes
from pycanvas.colors import Colors
from pycanvas.colourlevels import Levels, cells_of, levels_of
from pycanvas.model import Primitive

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 320, 240
#: ``TH1::kNoStats`` and ``TH1::kUserContour``.
NO_STATS, USER_CONTOUR = 1 << 9, 1 << 10
NAMES = ("cells", "scale", "logarithmic", "below zero", "levels told", "just", "lying", "flat",
         "profile", "fine", "same", "areas", "lines", "bands", "range")  # fmt: skip
OPTIONS = dict.fromkeys(NAMES, "colz") | {
    "cells": "col", "just": "colz cjust", "fine": "col", "same": "col", "areas": "contz",
    "lines": "cont1", "bands": "cont4z",
}  # fmt: skip


def _heights(name: str, nx: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(1, nx + 1), np.arange(1, 7), indexing="ij")
    if name in ("areas", "lines", "bands"):
        return 10 - 0.5 * ((i - 4.2) ** 2 + (j - 3.1) ** 2)
    if name == "flat":
        return np.full(i.shape, 4.0)
    return (i * 7.0 + j * 3) % 11 - (3 if name == "below zero" else 0)


def _profile() -> Profile:
    made = Profile.book("h", (8, 0.0, 8.0), (6, 0.0, 6.0))
    heights = _heights("profile", 8)
    i, j = np.nonzero(heights > 2)
    made.fill(i + 0.5, j + 0.5, heights[i, j] - 5)
    return made


def _made(name: str) -> Histogram:
    nx = 400 if name == "fine" else 8
    if name == "profile":
        made = _profile()
    else:
        edges = np.linspace(0, 8, nx + 1), np.arange(7.0)
        made = Histogram.new("h", edges, _heights(name, nx))
    members = made._core
    members["fBits"] = int(members.get("fBits", 0)) | NO_STATS
    if name == "levels told":
        members["fContour"] = np.array([2.0, 5.0, 8.0])
        members["fBits"] |= USER_CONTOUR
    if name in ("just", "areas", "lines"):
        members["fContour"] = np.zeros(6)
    for axis in ("fXaxis", "fYaxis", "fZaxis"):
        members[axis]["TAttAxis"]["fLabelSize"] = 0.0
    if name == "range":
        members["fXaxis"]["fFirst"], members["fXaxis"]["fLast"] = 3, 6
    if name == "lying":
        place = {"fX1NDC": 0.1, "fX2NDC": 0.9, "fY1NDC": 0.91, "fY2NDC": 0.95}
        made.functions.append(Primitive("TPaletteAxis", place))
    return made


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held: list[tuple[object, str]]) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _drawn(held: list[tuple[object, str]], tmp_path: Path, **pad: object) -> np.ndarray:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, **pad}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def _roots(name: str) -> np.ndarray:
    top = HIGH * NAMES.index(name)
    return np.rint(imread(DATA / "colours.png")[top : top + HIGH, :, :3] * 255).astype(int)


def _shown(name: str, tmp_path: Path) -> np.ndarray:
    held: list[tuple[object, str]] = [(_made(name), OPTIONS[name])]
    if name == "same":
        twice = _made("cells")
        twice.scale(2.0)
        held.append((twice, "col same"))
    return _drawn(held, tmp_path, fLogz=int(name == "logarithmic"))


@pytest.mark.parametrize("name", [name for name in NAMES if name != "bands"])
def test_a_colour_plot_and_its_scale_are_the_pixels_root_draws(name: str, tmp_path: Path) -> None:
    assert np.any(_shown(name, tmp_path) != _roots(name), axis=2).sum() == 0


def test_the_bands_of_cont4_are_roots_but_for_a_pixel_or_two_at_each_end(tmp_path: Path) -> None:
    """ROOT fills each bin's bands one at a time, as a surface seen from above: every pixel here
    is the colour of ROOT's there, or of one no more than two away."""
    here, root = _shown("bands", tmp_path), np.pad(_roots("bands"), ((2, 2), (2, 2), (0, 0)))
    near = [np.all(here == root[down : down + HIGH, across : across + WIDE], axis=2)
            for down in range(5) for across in range(5)]  # fmt: skip
    assert np.all(np.any(near, axis=0))
    assert near[12].mean() > 0.96


def test_col2_is_col_by_another_algorithm(tmp_path: Path) -> None:
    here = _drawn([(_made("scale"), "COLZ2")], tmp_path)
    assert np.array_equal(here, _roots("scale"))


def test_a_vector_picture_has_the_cells_as_filled_boxes(tmp_path: Path) -> None:
    held: list[tuple[object, str]] = [(_made("cells"), "col")]
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.svg")
    drawn = (tmp_path / "c.svg").read_text()
    assert drawn.count("z\n") >= 44  # the cells that are not empty


def test_an_area_is_filled_from_where_a_side_crosses_a_row_to_before_the_next() -> None:
    assert area_boxes([(0, 0), (4, 0), (0, 4)]).tolist() == [
        [0, 0, 4, 1], [0, 1, 3, 2], [0, 2, 2, 3], [0, 3, 1, 4],
    ]  # fmt: skip
    ring = [(0, 0), (6, 0), (6, 3), (0, 3), (0, 0), (2, 1), (4, 1), (4, 2), (2, 2), (2, 1)]
    assert area_boxes(ring).tolist() == [
        [0, 0, 6, 1], [0, 1, 2, 2], [4, 1, 6, 2], [0, 2, 6, 3],
    ]  # fmt: skip
    assert area_boxes([(0, 0), (0, 3), (0, 1)]).shape == (0, 4)  # no width is nothing


def test_levels_are_cut_between_the_least_and_the_most_or_where_the_histogram_was_told() -> None:
    plain, told = _made("scale"), _made("levels told")
    heights = np.asarray(plain.values(), float)
    levels = levels_of(plain, heights, False, 20)
    assert levels == Levels(0.0, 10.0, 20, (), False)
    assert levels.ranks(np.array([-1.0, 0.0, 0.5, 10.0])).tolist() == [-1, 0, 1, 20]
    assert levels_of(told, heights, False, 20).starts() == [2.0, 5.0, 8.0]
    logarithmic = levels_of(plain, heights, True, 20)
    assert logarithmic.heights(np.array([0.0, 100.0])).tolist() == [logarithmic.low, 2.0]
    assert levels_of(plain, -heights, True, 20) is None  # nothing has a logarithm


def test_what_is_no_histogram_is_shaded_by_its_cells_but_for_those_with_no_height() -> None:
    layer = SimpleNamespace(values=[[1.0, np.nan]], xedges=[0, 1], yedges=[0, 1, 2])
    cells = cells_of(object(), layer)
    assert cells.values.tolist() == [[1.0, 0.0]] and cells.blank.tolist() == [[False, True]]


@pytest.mark.parametrize("option", ["colz", "contz"])
def test_nothing_is_shaded_on_a_logarithmic_scale_none_of_the_contents_are_on(
    option: str, tmp_path: Path
) -> None:
    made = _made("cells")
    made.scale(-1.0)
    here = _drawn([(made, option)], tmp_path, fLogz=1)
    assert len(np.unique(here[30:200, 45:270].reshape(-1, 3), axis=0)) == 1


def test_a_scale_not_to_be_seen_is_not_drawn() -> None:
    figure = Figure(figsize=(1, 1), dpi=10)
    scene = SimpleNamespace(canvas=(10, 10), display=None)
    boxes = PixelBoxes(scene, [(0, 0, 9, 9)], [(1, 0, 0, 1)], [0])
    figure.add_artist(boxes)
    for seen, level in ((True, 0), (False, 255)):
        boxes.set_visible(seen)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        assert np.asarray(canvas.buffer_rgba())[5, 5, 1] == level


def _written(held: list[tuple[object, str]], monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    said: list[tuple] = []

    def noted(_scene: object, text: str, at: tuple[float, float], how: dict[str, object]) -> None:
        said.append((text, round(at[0]), round(at[1]), how["align"], how["angle"], how["size"]))

    monkeypatch.setattr(data, "paint_latex", noted)
    monkeypatch.setattr(paletteaxis, "paint_latex", noted)
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).plot()
    return said


def test_text_is_in_the_middle_of_a_cell_and_on_end_over_a_bin(monkeypatch) -> None:
    grid = Histogram.new("g", (np.arange(3.0), np.arange(3.0)), np.array([[1.0, 0], [0, 2]]))
    grid._core["fBits"] = NO_STATS
    grid._core["TAttMarker"]["fMarkerSize"] = 2.0
    assert _written([(grid, "text")], monkeypatch) == [
        ("1", 96, 168, 22, 0.0, 0.04), ("2", 224, 72, 22, 0.0, 0.04),
    ]  # fmt: skip
    line = Histogram.new("h", np.arange(3.0), np.array([4.0, 4.2]))
    line._core["fBits"] = NO_STATS
    upright = _written([(line, "hist text")], monkeypatch)
    assert [(said[0], said[1], *said[3:]) for said in upright] == [
        ("4", 96, 12, 90.0, 0.02), ("4.2", 224, 12, 90.0, 0.02),
    ]  # fmt: skip
    for option, align in (("hist text0", 21), ("hist text45", 11)):
        assert {said[3] for said in _written([(line, option)], monkeypatch)} == {align}


def test_a_just_scale_says_where_each_level_starts_unless_that_is_crowded(monkeypatch) -> None:
    made = _made("just")
    made._core["fZaxis"]["TAttAxis"]["fLabelSize"] = 0.035
    said = _written([(made, "colz cjust")], monkeypatch)
    assert [one[0] for one in said] == ["0", "1.66667", "3.33333", "5", "6.66667", "8.33333", "10"]
    made._core["fZaxis"]["TAttAxis"]["fLabelSize"] = 0.15
    crowded = _written([(made, "colz cjust")], monkeypatch)
    assert [one[0] for one in crowded] == ["0", "3.33333", "6.66667", "10"]


def test_a_level_told_under_the_least_of_the_contents_has_no_part_of_the_scale(monkeypatch) -> None:
    made = _made("levels told")
    made._core["fContour"] = np.array([-5.0, -3.0, 5.0])
    made._core["fZaxis"]["TAttAxis"]["fLabelSize"] = 0.035
    assert [one[0] for one in _written([(made, "colz cjust")], monkeypatch)] == ["-3", "5", "10"]


def test_a_fill_of_colour_0_is_no_fill_even_where_the_canvas_saved_the_colour() -> None:
    """``BOX`` outlines its boxes then, and a canvas that saves a palette saves colour 0 too."""
    colours = Colors()
    colours.adopt([Primitive("TColor", {"fNumber": n, "fRed": 1.0, "fGreen": 1.0, "fBlue": blue})
                   for n, blue in ((0, 1.0), (5, 0.0))])  # fmt: skip
    made = _made("cells")
    fill = made._core["TAttFill"]
    found = []
    for colour, style in ((0, 1001), (5, 1001), (5, 0), (7, 1001)):
        fill["fFillColor"], fill["fFillStyle"] = colour, style
        found.append(data._saved_colours(SimpleNamespace(colors=colours), made).get("fill"))
    assert found == [None, "#ffff00", None, None]
