"""A stats box says what ROOT 6.40.04's says, line by line and space by space.

The lines are those ``GetListOfLines`` gave of ROOT's own boxes, for the same histograms and
the same ``gStyle``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread
from pyfit.function import Function
from pyfit.graph import Graph
from pyhist.hist import Histogram
from pyhist.profile import Profile

from pycanvas import Canvas
from pycanvas.model import Primitive
from pycanvas.statbox import fit_lines, line_count, shows_stats, stats_lines, stats_rows


def _histogram() -> Histogram:
    made = Histogram.book("h", (4, 0.0, 4.0))
    made.fill(np.array([0.5, 1.5, 1.5, 2.5, 2.5, 2.5, 3.5, -1, 7, 8]))
    return made


def _grid() -> Histogram:
    made = Histogram.book("g", (2, 0.0, 2.0), (2, 0.0, 2.0))
    made.fill(np.array([0.5, 1.5, 1.5, -1, 5]), np.array([0.5, 0.5, 1.5, 5, 0.5]))
    return made


def _profile() -> Profile:
    made = Profile.book("p", (2, 0.0, 2.0))
    made.fill(np.array([0.5, 1.5, 1.5]), np.array([1.0, 2.0, 3.0]))
    return made


def _fitted(held: object, values: list[float], errors: list[float], chi2: float, ndf: int,
            held_still: int | None = None) -> None:  # fmt: skip
    function = Function("f", "pol1", range=(0.0, 4.0), parameters=values)
    if held_still is not None:
        function.fix(held_still)
    function.parameter_errors[:] = errors
    function.fit_result = {"chi2": chi2, "ndf": ndf, "npfits": ndf + 2}
    held.functions.append(function)


def test_a_histogram_of_one_axis_says_each_statistic_in_its_order() -> None:
    assert stats_lines(_histogram(), 111111111) == [
        "h", "Entries = 10     ", "Mean  =  2.071", "Std Dev   = 0.9035", "Underflow =      1",
        "Overflow  =      2", "Integral =      7", "Skewness = -0.2135", "Kurtosis = -0.7325",
    ]  # fmt: skip


def test_a_digit_of_two_says_the_error_and_is_two_lines_of_the_boxs_height() -> None:
    assert stats_lines(_histogram(), 220002210) == [
        "Entries = 10     ", "Mean  =  2.071 #pm 0.3415", "Std Dev   = 0.9035 #pm 0.2415",
        "Skewness = -0.2135 #pm 0.9258", "Kurtosis = -0.7325 #pm  1.852",
    ]  # fmt: skip
    assert line_count(_histogram(), 220002210, 0) == 9


def test_an_integral_of_two_is_by_the_bins_widths_and_many_entries_are_rounded() -> None:
    wide = Histogram.book("w", (2, 0.0, 1.0))
    wide.fill(np.array([0.1, 0.2, 0.7]))
    wide._core["fEntries"] = 123456789.0
    assert stats_lines(wide, 2000010) == [
        "Entries =   1.234568e+08", "Integral(w) =    1.5",
    ]  # fmt: skip


def test_a_histogram_of_two_axes_says_both_and_what_is_round_it() -> None:
    assert stats_lines(_grid(), 1111111) == [
        "g", "Entries = 5      ", "Mean x =  1.167", "Mean y = 0.8333", "Std Dev x = 0.4714",
        "Std Dev y = 0.4714", "Integral =      3", "1|0|0\n", "0|3|1\n", "0|0|0\n",
    ]  # fmt: skip
    assert line_count(_grid(), 1111111, 0) == 10


def test_a_histogram_of_three_axes_has_room_for_what_is_round_it_and_does_not_say_it() -> None:
    made = Histogram.book("s", *[(2, 0.0, 2.0)] * 3)
    made.fill(*[np.array([0.5, 1.5])] * 3)
    said = stats_lines(made, 10100)
    assert [line.split(" =")[0] for line in said] == ["Mean x", "Mean y", "Mean z"]
    assert line_count(made, 10100, 0) == 6


def test_a_profile_says_the_mean_and_spread_of_what_it_averages() -> None:
    assert stats_lines(_profile(), 2211) == [
        "p", "Entries = 3      ", "Mean  =  1.167 #pm 0.2722", "Mean y =      2 #pm 0.4714",
        "Std Dev   = 0.4714 #pm 0.1925", "Std Dev y = 0.8165 #pm 0.3333",
    ]  # fmt: skip
    assert line_count(_profile(), 2211, 1) == 12  # fOptFit has its room, fitted or not


@pytest.mark.parametrize(("option", "lines", "height"), [
    (1111, ["#chi^{2} / ndf = 2.412 / 3", "Prob  = 0.4914", "p0       = 0.4265 #pm 0.5941 "], 8),
    (2, ["p0       = 0.4265 ", "p1       =   0.5 "], 8),
    (1, ["#chi^{2} / ndf = 2.412 / 3", "p0       = 0.4265 #pm 0.5941 "], 7),
    (0, [], 4),
])  # fmt: skip
def test_a_fit_says_what_its_option_asks_and_a_parameter_held_still_only_for_two(
    option: int, lines: list[str], height: int
) -> None:
    made = _histogram()
    _fitted(made, [0.4265, 0.5], [0.5941, 0.0], 2.412, 3, held_still=1)
    assert fit_lines(made, option) == lines
    assert line_count(made, 1111, option) == height


def test_a_graphs_errors_are_in_the_fits_format_and_a_grids_fit_says_everything() -> None:
    graph = Graph.new("q", [1.0, 2, 3, 4], [1.0, 2.1, 2.9, 4.2])
    _fitted(graph, [-0.05, 1.04], [0.1775, 0.06481], 0.042, 2)
    assert fit_lines(graph, 1111) == [
        "#chi^{2} / ndf = 0.042 / 2", "Prob  = 0.9792", "p0       = -0.05 #pm 0.1775 ",
        "p1       =  1.04 #pm 0.06481 ",
    ]  # fmt: skip
    grid = _grid()
    _fitted(grid, [1.0, 0.0], [1.541, 1.225], 0.0, 1)
    assert fit_lines(grid, 1) == [
        "#chi^{2} / ndf =      0 / 1", "p0       =     1 #pm 1.541 ",
        "p1       =     0 #pm 1.225 ",
    ]  # fmt: skip
    assert line_count(grid, 11, 1) == 2


def test_an_error_is_written_to_as_many_decimals_as_its_value_shows() -> None:
    made = _histogram()
    function = Function("f", "[0]+[1]*x+[2]*x*x+[3]*x*x*x+[4]*x*x*x*x", range=(0.0, 4.0),
                        parameters=[1234567, -0.00001234, 12, 3e20, 123456])  # fmt: skip
    function.parameter_errors[:] = [0.25, 3.21e-6, 2.345, 4.5e18, 12.25]
    made.functions.append(function)
    assert [line.split(" = ")[1] for line in fit_lines(made, 111)] == [
        "1.235e+06 #pm 0.2 ", "-1.234e-05 #pm 3.210e-06 ", "   12 #pm 2.3 ", "3e+20 #pm 4.5e+18 ",
        "1.235e+05 #pm 1.225e+01 ",
    ]  # fmt: skip


@pytest.mark.parametrize(("bits", "option", "shown"), [
    (0, "", True), (0, "same", False), (0, "sames", True), (0, "axis", False), (512, "", False),
])  # fmt: skip
def test_a_histogram_has_a_box_unless_told_not_to_or_drawn_over_another(
    bits: int, option: str, shown: bool
) -> None:
    made = _histogram()
    made._core["fBits"] = bits
    assert shows_stats(made, option) is shown


def test_an_option_of_one_stands_for_the_usual_statistics() -> None:
    assert stats_lines(_histogram(), 1) == stats_lines(_histogram(), 1111)
    assert line_count(_histogram(), 1, 0) == 4


def test_a_row_is_a_lines_name_and_its_value() -> None:
    assert stats_rows(_histogram(), 111) == [("h", ""), ("Entries", "10"), ("Mean", "2.071")]


def test_what_is_round_a_grid_is_ruled_in_thirds_under_the_rest(tmp_path: Path) -> None:
    lines = [Primitive("TLatex", {"fTitle": line}) for line in ("g", "a = 1", "1|2|3\n", "4|5|6\n")]
    box = Primitive("TPaveStats", {
        "fX1NDC": 0.1, "fY1NDC": 0.1, "fX2NDC": 0.7, "fY2NDC": 0.9, "fOption": "brNDC",
        "fBorderSize": 1, "fFillColor": 0, "fFillStyle": 1001, "fLineColor": 1, "fTextFont": 42,
        "fTextSize": 0.0, "fOptStat": 1, "fLines": lines,
    })  # fmt: skip
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": [box],
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": 200, "fCh": 100}).save(tmp_path / "c.png")
    ink = imread(tmp_path / "c.png")[:, :, :3].sum(axis=2) < 1.5
    ruled = [row for row in range(100) if ink[row, 25:135].all()]
    assert ruled == [10, 30, 50, 70, 90]  # the box, under its name, and over each line of thirds
    upright = [column for column in range(200) if ink[52:88, column].all()]
    assert upright == [20, 60, 100, 140]
