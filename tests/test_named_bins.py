"""Names for bins, and titles that keep clear of the labels, against ROOT 6.40.04's pictures.

``data/named.C`` draws them, 320 by 240 pixels each, and ``data/named.png`` is the ten one above
the other.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from matplotlib.image import imread
from pyhist.hist import Histogram

from pycanvas import Canvas
from pycanvas.axis import Axis, paint_axis
from pycanvas.axisnames import names_of
from pycanvas.data import _texts
from pycanvas.fonts import face

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 320, 240
NO_STATS = 1 << 9
NAMES = ("one", "c_{Hq}", "three", "a rather long name", "", "six")
PICTURES = ("aslant", "flat", "on end", "upward", "downward", "crowded", "grid", "far", "big",
            "logarithmic")  # fmt: skip
#: ``TAxis::kAxisRange``: only the bins from ``fFirst`` to ``fLast`` are shown.
AXIS_RANGE = 1 << 11
#: ``kLabelsHori``, ``kLabelsVert``, ``kLabelsUp`` and ``kLabelsDown``, which ``LabelsOption`` sets.
TURNED = {"flat": 1 << 18, "on end": 1 << 19, "upward": 1 << 21, "downward": 1 << 20}


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _named(members, names) -> None:
    members["fLabels"] = [
        {"TObject": {"fUniqueID": at}, "fString": name} for at, name in enumerate(names, 1)
    ]


def _made(name: str) -> Histogram:
    if name == "grid":
        i, j = np.meshgrid(np.arange(1, 4), np.arange(1, 4), indexing="ij")
        edges = np.arange(4.0), np.linspace(-1, 1, 4)
        made = Histogram.new("h", edges, i * 0.37 - j * 0.21)
        _named(made._core["fYaxis"], NAMES[1:4])
        made._core["TAttMarker"]["fMarkerSize"] = 2.5
    else:
        bins = 60 if name == "crowded" else 6
        each = 3e6 if name == "big" else 1234.5
        made = Histogram.new("h", np.arange(bins + 1.0), np.arange(1, bins + 1) * each)
    members = made._core
    members["fBits"] = int(members.get("fBits", 0)) | NO_STATS
    members["TAttLine"]["fLineColor"] = 602
    x, y = members["fXaxis"], members["fYaxis"]
    x["TNamed"]["fTitle"], y["TNamed"]["fTitle"] = "across", "upward"
    y["TAttAxis"]["fTitleOffset"] = 0.0
    if name not in ("big", "logarithmic"):
        _named(x, NAMES[:3] if name == "grid" else NAMES)
    if name in TURNED:
        x["fBits"] = TURNED[name]
    if name == "far":
        x["fFirst"], x["fLast"], x["fBits"] = 2, 4, AXIS_RANGE
    return made


def _drawn(name: str, tmp_path: Path) -> np.ndarray:
    option = "col text" if name == "grid" else ""
    ticks = 2 if name == "far" else 0
    held = Listed([(_made(name), option)])
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": held,
               "TAttPad": {"fLeftMargin": 0.2, "fRightMargin": 0.2, "fBottomMargin": 0.1,
                           "fTopMargin": 0.1}, "fPaintTextFormat": "5.2f",
               "fTickx": ticks, "fTicky": ticks, "fLogy": int(name == "logarithmic"),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def _roots(name: str) -> np.ndarray:
    top = HIGH * PICTURES.index(name)
    return np.rint(imread(DATA / "named.png")[top : top + HIGH, :, :3] * 255).astype(int)


def _ink(picture: np.ndarray) -> np.ndarray:
    """Where something is drawn, rather than a letter's faintest edges."""
    return picture.min(axis=2) < 160


#: How many pixels may be apart, by the face letters are drawn in: ROOT's pictures are in
#: Helvetica, and Liberation Sans has its widths but not quite its outlines, which leaves as
#: many as four edges of a whole picture's letters the other side of what is ink.
STRAY = {"Helvetica.ttc": 1, "LiberationSans-Regular.ttf": 4}


#: matplotlib before 3.11, which is Python 3.10's, draws each letter at a whole pixel and not
#: where it is put, so that its letters are up to a pixel from ROOT's.
letters = pytest.mark.skipif(
    matplotlib.__version_info__ < (3, 11), reason="this matplotlib puts letters on whole pixels"
)


def _beside(ink: np.ndarray) -> np.ndarray:
    """The pixels inked and the eight round each."""
    wide = np.pad(ink, 1)
    return np.any([np.roll(wide, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                  axis=0)[1:-1, 1:-1]  # fmt: skip


@letters
@pytest.mark.parametrize("name", PICTURES)
def test_names_numbers_and_titles_are_where_root_writes_them(name: str, tmp_path: Path) -> None:
    """Each letter is within a pixel of ROOT's: what differs is how FreeType smooths it, which
    can leave one edge of a letter on the other side of what counts here as ink."""
    stray = STRAY.get(Path(face(42)).name)
    if stray is None:
        pytest.skip("no face with Helvetica's widths is installed, to draw ROOT's letters in")
    here, root = _ink(_drawn(name, tmp_path)), _ink(_roots(name))
    assert here.sum() > 1000
    assert (here & ~_beside(root)).sum() <= stray
    assert (root & ~_beside(here)).sum() <= stray


def _upright(**given: object) -> Axis:
    return Axis(0.1, 0.1, 0.1, 0.9, 0.0, 10.0, chopt="SDH", title="t", title_offset=0.0,
                pad=(100.0, 100.0), **given)  # fmt: skip


def test_a_title_keeps_clear_of_the_widest_label_if_there_is_any() -> None:
    def pixel(u: float, v: float) -> tuple[int, int]:
        return round(100 * u), round(100 * v)

    clear = paint_axis(_upright(width=lambda text, size, font: 0.02 * len(text)), pixel)
    assert clear.labels[-1].text == "t"
    assert clear.labels[-1].u == pytest.approx(0.1 - 0.035 - 0.04)  # of "10", two letters wide
    assert paint_axis(_upright(), pixel).labels[-1].u == pytest.approx(0.1 - 1.6 * 0.035)
    bare = _upright()
    bare.chopt += "U"
    assert paint_axis(bare, pixel).labels[-1].u == pytest.approx(0.1 - 1.6 * 0.035)


def test_a_files_axis_says_how_its_names_turn_by_its_bits() -> None:
    scene = SimpleNamespace(whole=(400, 300), height=300.0)
    lying = {"fLabels": [{"fUniqueID": 2, "fString": "b"}], "fNbins": 2, "fXmin": 0.0,
             "fXmax": 4.0, "fBits": TURNED["on end"] | TURNED["downward"]}  # fmt: skip
    named = names_of(scene, lying, 320.0)
    assert (named.shown, named.angle) == (((1, 0.25, ""), (2, 0.75, "b")), -20.0)
    uneven = {**lying, "fXbins": np.array([0.0, 1.0, 4.0])}
    assert names_of(scene, uneven, 320.0).shown == ((1, 0.125, ""), (2, 0.625, "b"))


def test_numbers_are_written_as_they_come_where_no_style_says_how() -> None:
    layer = SimpleNamespace(texts=("0.5",), values=(0.5,))
    assert _texts(SimpleNamespace(pad={}), layer) == ("0.5",)
    assert _texts(SimpleNamespace(pad={"fPaintTextFormat": "4.2f m"}), layer) == ("0.50 m",)
