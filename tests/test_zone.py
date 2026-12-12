"""An exclusion graph's shaded side, against ROOT 6.40.04's pictures of the same graphs.

``data/zones.C`` draws them, 400 by 300 pixels each, and ``data/zones.png`` is the five one
above the other: a zone is what is filled there, but for the pixel its edge goes through.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread
from matplotlib.path import Path as Outline
from pyfit.function import Function
from pyfit.graph import Graph

from pycanvas import Canvas
from pycanvas.zone import exclusion_zone, pen

DATA = Path(__file__).parent / "data"
UP_AND_DOWN = ([1, 2, 3, 4, 5], [1, 3, 2, 4, 3])
ROUND = ([1, 1, 2, 2, 2, 1.5, 1], [1, 2, 2, 2, 1, 0.5, 1])
#: The line width of each of ROOT's pictures, and the points it goes through.
ZONES = [(1503, UP_AND_DOWN), (-1503, UP_AND_DOWN), (300, UP_AND_DOWN), (1002, ROUND),
         (-2002, ROUND)]  # fmt: skip


def _blue(rgba: np.ndarray) -> np.ndarray:
    return np.all(np.rint(rgba[:, :, :3] * 255) == (0, 0, 255), axis=2)


def _grown(mask: np.ndarray) -> np.ndarray:
    """The pixels set and the eight round each."""
    wide = np.pad(mask, 1)
    return np.any([np.roll(wide, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                  axis=0)[1:-1, 1:-1]  # fmt: skip


def _shaded(zone: np.ndarray) -> np.ndarray:
    """The pixels of a picture whose middles are in a zone, and in its frame."""
    down, across = np.mgrid[0:300, 0:400]
    middles = np.column_stack([across.ravel(), down.ravel()]) + 0.5
    inside = Outline(zone).contains_points(middles).reshape(300, 400)
    return inside & (across > 40) & (across < 360) & (down > 30) & (down < 270)


@pytest.mark.parametrize("at", range(len(ZONES)))
def test_the_zone_beside_a_line_is_the_one_root_shades(at: int) -> None:
    width, points = ZONES[at]
    xs, ys = (np.asarray(column, float) for column in points)
    # the frame a graph makes for itself: a tenth of its range beyond each end
    across = 40 + 320 * ((xs - xs.min()) / np.ptp(xs) + 0.1) / 1.2
    down = 270 - 240 * ((ys - ys.min()) / np.ptp(ys) + 0.1) / 1.2
    zone = exclusion_zone(np.column_stack([across, down]), width, 400)
    roots = _blue(imread(DATA / "zones.png"))[300 * at : 300 * (at + 1)]
    here = _shaded(zone)
    line = _grown(_grown(_line(across, down)))  # the line is drawn over the zone's near edge
    assert not np.any(here & ~_grown(roots) & ~line)
    assert not np.any(roots & ~_grown(here))


def _line(across: np.ndarray, down: np.ndarray) -> np.ndarray:
    drawn = np.zeros((300, 400), bool)
    for at in range(len(across) - 1):
        steps = np.linspace(0, 1, 500)
        xs = across[at] + steps * (across[at + 1] - across[at])
        ys = down[at] + steps * (down[at + 1] - down[at])
        drawn[np.rint(ys).astype(int), np.rint(xs).astype(int)] = True
    return drawn


def test_a_line_is_drawn_as_wide_as_its_width_is_past_the_hundreds() -> None:
    assert [pen(width) for width in (1, 3.0, 99, 603, -603, -9901, 1500)] == [1, 3, 99, 3, 3, 1, 0]


def test_a_line_that_shades_nothing_or_goes_nowhere_has_no_zone() -> None:
    assert exclusion_zone([(0, 0), (9, 9)], 99, 100) is None
    assert exclusion_zone([], 500, 100) is None
    assert exclusion_zone([(3, 3), (3, 3)], 500, 100) is None


def test_a_point_repeated_is_one_and_a_line_straight_up_is_moved_off_the_upright() -> None:
    """ROOT moves a point straight above the last one a millionth of the canvas across - but
    not once a repeated point has put the two it compares out of step."""
    zone = exclusion_zone([(50, 90), (50, 50), (50, 10)], 200, 100)
    assert zone[1][0] == pytest.approx(50.0001, abs=1e-9)
    assert zone[-1] == pytest.approx([49, 90], abs=1e-3)
    repeated = exclusion_zone([(50, 90), (50, 90), (50, 50), (50, 10)], 200, 100)
    assert len(repeated) == len(zone) and repeated[1][0] == 50


def test_the_far_edge_is_cut_where_it_crosses_itself() -> None:
    """A dip narrower than the zone is wide: its two sides cross, and the loop below is left out."""
    dip = [(0, 50), (30, 50), (48, 80), (52, 80), (70, 50), (100, 50)]
    far_edge = exclusion_zone(dip, 3000, 100)[len(dip) :]
    assert far_edge == pytest.approx(
        np.array([[100, 35], [62.61, 36.95], [50, 57.96], [37.39, 36.95], [0, 35]]), abs=0.01
    )
    other_side = exclusion_zone(dip, -3000, 100)
    assert len(other_side) == 2 * len(dip)


class Listed(list):
    """A ``TList`` of one thing drawn ``AL``, as a file keeps it."""

    options = ("AL",)


def test_only_a_graphs_line_has_a_zone_on_a_canvas(tmp_path: Path) -> None:
    """A function's is drawn as wide as the rest of its number, as ``THistPainter`` does."""
    members = {"TAttLine": {"fLineWidth": 1501, "fLineColor": 2, "fLineStyle": 1},
               "TAttFill": {"fFillColor": 4, "fFillStyle": 1001}}  # fmt: skip
    graph = Graph.new("g", [1.0, 2.0], [1.0, 2.0])
    function = Function("f", "x", range=(1.0, 2.0))
    shaded = []
    for drawn in (graph, function):
        drawn.members.update(members)
        pad = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed([drawn]),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
        Canvas("TCanvas", {"TPad": pad, "fCw": 400, "fCh": 300}).save(tmp_path / "c.png")
        shaded.append(int(_blue(imread(tmp_path / "c.png")).sum()))
    assert shaded[0] > 2000 and shaded[1] == 0
