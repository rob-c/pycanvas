"""``BOX`` and ``BOX1`` against ROOT 6.40.04's pictures of the same.

``data/boxes.C`` draws them, 320 by 240 pixels each and with no letter in them, and
``data/boxes.png`` is the twelve one above the other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread
from pyhist.hist import Histogram

from pycanvas import Canvas

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 320, 240
#: ``TH1::kNoStats``.
NO_STATS = 1 << 9
NAMES = ("plain", "a pixel each", "below zero", "logarithmic", "filled", "buttons", "thick",
         "range", "least told", "same", "buttons below zero", "apart")  # fmt: skip
#: The content of the first bins, where it is not none.
LEAST = {"below zero": -4, "logarithmic": 1, "over": 3, "buttons below zero": -4}
#: ``fFillColor``, where a histogram has one.
FILLS = {"filled": 5, "buttons": 4, "buttons below zero": 4}


def _made(name: str) -> Histogram:
    nx, ny = (90, 90) if name in ("a pixel each", "apart") else (8, 6)
    i, j = np.meshgrid(np.arange(1, nx + 1), np.arange(1, ny + 1), indexing="ij")
    heights = LEAST.get(name, 0) + (i * 7.0 + j * 5) % 11
    if name == "apart":  # nothing beside a box to hide where it ends
        alone = (i % 3 == 0) & (j % 3 == 0)
        heights = np.where(alone, np.where(i + j == 6, 30.0, (i // 3 + j // 3) % 4), 0.0)
    made = Histogram.new("h", (np.linspace(0, 4, nx + 1), np.linspace(0, 3, ny + 1)), heights)
    members = made._core
    members["fBits"] = int(members.get("fBits", 0)) | NO_STATS
    for axis in ("fXaxis", "fYaxis", "fZaxis"):
        members[axis]["TAttAxis"]["fLabelSize"] = 0.0
    members["TAttLine"]["fLineColor"] = 2 if name == "over" else 4
    members["TAttLine"]["fLineWidth"] = 3 if name == "thick" else 1
    members["TAttFill"]["fFillColor"] = FILLS.get(name, 0)
    if name == "range":
        members["fXaxis"]["fFirst"], members["fXaxis"]["fLast"] = 3, 6
        members["fMaximum"] = 7.0
    if name == "least told":
        members["fMinimum"] = 3.0
    return made


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held: list[tuple[object, str]]) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _drawn(held: list[tuple[object, str]], tmp_path: Path, log: bool = False) -> np.ndarray:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, "fLogz": int(log)}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def _shown(name: str, tmp_path: Path) -> np.ndarray:
    held: list[tuple[object, str]] = [(_made(name), "box1" if "buttons" in name else "box")]
    if name == "same":
        held.append((_made("over"), "box same"))
    return _drawn(held, tmp_path, name == "logarithmic")


def _roots(name: str) -> np.ndarray:
    top = HIGH * NAMES.index(name)
    return np.rint(imread(DATA / "boxes.png")[top : top + HIGH, :, :3] * 255).astype(int)


@pytest.mark.parametrize("name", NAMES)
def test_a_box_plot_is_the_pixels_root_draws(name: str, tmp_path: Path) -> None:
    assert np.any(_shown(name, tmp_path) != _roots(name), axis=2).sum() == 0


def test_a_logarithmic_scale_of_contents_from_nothing_starts_at_a_thousandth(
    tmp_path: Path,
) -> None:
    """As ``TableInit`` has it: boxes there are, and none when no content has a logarithm."""
    made = _made("plain")
    here = _drawn([(made, "box")], tmp_path, log=True)[30:200, 45:270]
    assert np.any(here != 255, axis=2).sum() == 3974  # ROOT's count for this histogram
    made.scale(-1.0)
    here = _drawn([(made, "box")], tmp_path, log=True)[30:200, 45:270]
    assert np.all(here == 255)


def test_a_histogram_with_no_spread_or_no_line_shows_no_box(tmp_path: Path) -> None:
    level, unlined = _made("plain"), _made("plain")
    level.scale(0.0)
    unlined._core["TAttLine"]["fLineColor"] = 0
    for made in (level, unlined):
        here = _drawn([(made, "box")], tmp_path)
        assert len(np.unique(here[30:200, 45:270].reshape(-1, 3), axis=0)) == 1


def test_a_filled_box_below_zero_is_crossed_out_unless_there_is_no_line(tmp_path: Path) -> None:
    made = _made("below zero")
    made._core["TAttFill"]["fFillColor"] = 5
    colours = len(np.unique(_drawn([(made, "box")], tmp_path).reshape(-1, 3), axis=0))
    made._core["TAttLine"]["fLineColor"] = 0
    assert len(np.unique(_drawn([(made, "box")], tmp_path).reshape(-1, 3), axis=0)) == colours - 1


def test_hatched_boxes_are_drawn_in_their_hatch(tmp_path: Path) -> None:
    made = _made("filled")
    made._core["TAttFill"]["fFillStyle"] = 3004
    here = _drawn([(made, "box")], tmp_path)[30:200, 45:270]
    assert 0 < np.any(here != 255, axis=2).mean() < 0.5


def test_boxes_on_logarithmic_axes_stay_inside_the_frame(tmp_path: Path) -> None:
    made = _made("plain")
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed([(made, "box")]),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, "fLogx": 1}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    here = imread(tmp_path / "c.png")[:, :, :3]
    assert np.all(here[:, :30] == 1) and np.any(here[60:180, 60:260] != 1)


def test_buttons_that_are_all_empty_are_none(tmp_path: Path) -> None:
    made = _made("buttons")
    made.scale(0.0)
    here = _drawn([(made, "box1")], tmp_path)
    assert len(np.unique(here[30:200, 45:270].reshape(-1, 3), axis=0)) == 1
