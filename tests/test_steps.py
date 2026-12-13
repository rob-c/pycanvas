"""Histograms of one dimension, and stacks of them, against ROOT 6.40.04's pictures.

``data/steps.C`` draws them, 320 by 240 pixels each and with no letter in them, and
``data/steps.png`` is the seventeen one above the other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread
from pyfit.stacks import Stack
from pyhist.hist import Histogram

from pycanvas import Canvas
from pycanvas.data import running_sums
from pycanvas.histlayers import arranged
from pycanvas.options import axisless

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 320, 240
#: ``TH1::kNoStats``.
NO_STATS = 1 << 9
ALONE = {"outline": "hist", "over": "hist", "range": "hist", "errors under": "hist e",
         "errors": "e hist", "line": "hist l", "markers": "hist p", "bars": "bar",
         "errors at bars": "e b"}  # fmt: skip
PILED = {"weighted": "", "own options": "hist", "apart": "nostack", "beside": "nostackb",
         "logarithmic": "hist", "range of a stack": "hist", "limits": "hist",
         "errors of sums": "e"}  # fmt: skip
NAMES = (*ALONE, *PILED)


def _made(seed: int, low: float = 0.0, weighted: bool = False) -> Histogram:
    heights = 2.0 + (np.arange(1, 9) * seed) % 5
    made = Histogram.new("h", (np.linspace(low, low + 8, 9),), heights)
    members = made._core
    members["fBits"] = int(members.get("fBits", 0)) | NO_STATS
    for axis in ("fXaxis", "fYaxis"):
        members[axis]["TAttAxis"]["fLabelSize"] = 0.0
    members["TAttLine"]["fLineColor"] = 2 * seed + 1
    members["TAttFill"]["fFillColor"] = 2 * seed
    if weighted:
        made.sumw2()
    return made


class Listed(list):
    """A ``TList``, each thing with its option, as a file keeps it."""

    def __init__(self, held: list[tuple[object, str]]) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _drawn(held: list[tuple[object, str]], tmp_path: Path, log: bool = False) -> np.ndarray:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, "fLogy": int(log)}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def _alone(name: str) -> list[tuple[object, str]]:
    made = _made(3 if name in ("errors", "errors at bars") else 1)
    members = made._core
    members["fMinimum"] = 0.0
    if name in ("errors", "errors at bars"):
        members["TAttFill"]["fFillColor"] = 0
    if name == "range":
        members["fXaxis"]["fFirst"], members["fXaxis"]["fLast"] = 3, 6
    if name in ("bars", "errors at bars"):
        members["fBarWidth"], members["fBarOffset"] = 700, 200
    held: list[tuple[object, str]] = [(made, ALONE[name])]
    return [*held, (_made(3, -1.0), "hist same")] if name == "over" else held


def _piled(name: str) -> Stack:
    held = [_made(seed, weighted=name == "weighted") for seed in (1, 2, 3)]
    frame = _made(1)
    if name == "range of a stack":
        frame._core["fXaxis"]["fFirst"], frame._core["fXaxis"]["fLast"] = 3, 6
    options = ("", "e", "l") if name == "own options" else ("", "", "")
    least, most = (3.0, 9.0) if name == "limits" else (-1111.0, -1111.0)
    return Stack("THStack", {
        "TNamed": {"fName": "s", "fTitle": ""}, "fMinimum": least, "fMaximum": most,
        "fHists": Listed(list(zip(held, options, strict=True))), "fHistogram": frame,
    })  # fmt: skip


def _shown(name: str, tmp_path: Path) -> np.ndarray:
    held = [(_piled(name), PILED[name])] if name in PILED else _alone(name)
    return _drawn(held, tmp_path, name == "logarithmic")


def _roots(name: str) -> np.ndarray:
    top = HIGH * NAMES.index(name)
    return np.rint(imread(DATA / "steps.png")[top : top + HIGH, :, :3] * 255).astype(int)


@pytest.mark.parametrize("name", [name for name in NAMES if name != "range of a stack"])
def test_a_histogram_and_a_stack_are_the_pixels_root_draws(name: str, tmp_path: Path) -> None:
    assert np.any(_shown(name, tmp_path) != _roots(name), axis=2).sum() == 0


def test_a_stack_in_a_range_is_roots_but_for_one_line_on_the_frames_side(tmp_path: Path) -> None:
    """The topmost sum goes on past the frame, and ROOT leaves its step on the side out."""
    name = "range of a stack"
    assert np.unique(np.nonzero(_shown(name, tmp_path) != _roots(name))[1]).tolist() == [288]


def test_running_sums_are_each_in_the_look_of_their_own_histogram() -> None:
    sums = running_sums(_piled("weighted"))
    assert [int(one._core["TAttFill"]["fFillColor"]) for one in sums] == [2, 4, 6]
    assert sums[2].values()[0] == 3 + 4 + 5
    assert sums[2].errors()[0] == pytest.approx(np.sqrt(12))


def test_a_stack_with_colours_from_the_palette_or_nothing_in_it_is_its_picture(
    tmp_path: Path,
) -> None:
    """``PFC`` gives each histogram a colour along the palette, whatever its own is."""
    stack = _piled("weighted")
    here = _drawn([(stack, "hist pfc")], tmp_path)
    assert not np.any(np.all(here[60:210, 40:280] == [255, 0, 0], axis=2))
    empty = Stack("THStack", {"TNamed": {"fName": "s", "fTitle": ""}, "fHists": None})
    assert np.all(_drawn([(empty, "")], tmp_path)[40:200, 50:270] == 255)


def test_a_stack_without_a_list_of_options_or_a_frame_is_drawn_by_its_own(tmp_path: Path) -> None:
    """As one read from a file that was written before it was drawn."""
    stack = _piled("limits")
    stack.members["fHists"], stack.members["fHistogram"] = list(stack), None
    assert np.array_equal(_shown("limits", tmp_path)[30:200, 45:270],
                          _drawn([(stack, "hist")], tmp_path)[30:200, 45:270])  # fmt: skip


def test_a_stack_drawn_apart_has_its_axes() -> None:
    assert not axisless("nostack", False) and not axisless("nostackb hist", False)
    assert axisless("a", False)


def test_a_line_of_something_else_is_not_the_histograms_own() -> None:
    """A fit drawn with the histogram stays as it is, over everything."""
    from pymultiplot.model import Curve, Look

    made = _made(1)
    fit = Curve(np.array([0.0, 8.0]), np.array([2.0, 3.0]), Look())
    assert arranged(made, "hist l", [fit]) == [fit]
    assert arranged(made, "e", [fit]) == [fit]


def test_bars_with_no_fill_are_black_unless_they_are_hollow(tmp_path: Path) -> None:
    """``PaintBar`` takes the next colour to the frame's own; a fill style of 0 is an outline."""
    made = _made(1)
    made._core["TAttFill"]["fFillColor"], made._core["fMinimum"] = 0, 0.0
    assert np.all(_drawn([(made, "bar")], tmp_path)[205, 60:260] == 0)
    made._core["TAttFill"]["fFillStyle"] = 0
    assert np.any(_drawn([(made, "bar")], tmp_path)[205, 60:260] == 255)


def test_a_graphs_bars_are_about_its_points(tmp_path: Path) -> None:
    """``TGraph``'s ``B`` has no bins, nor a width and an offset in them."""
    from pyfit.graph import Graph

    graph = Graph.new("g", [1.0, 2.0, 3.0], [1.0, 3.0, 2.0])
    graph.members["TAttFill"]["fFillColor"] = 4
    here = _drawn([(graph, "ab")], tmp_path)
    assert np.any(np.all(here == [0, 0, 255], axis=2))
