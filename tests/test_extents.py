"""A pad's frame is the one ROOT draws, to the last digit its ``GetUxmin`` prints.

``data/frames.txt`` is what ROOT 6.40.04 answered of graphs, multigraphs, histograms, functions
and stacks on every scale: ``data/frames.C`` asked it, and here the same are asked of
:func:`pycanvas.extents.extent`.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyfit.function import Function
from pyfit.graph import Graph
from pyfit.stacks import MultiGraph, Stack
from pyhist.hist import Histogram
from pyhist.profile import Profile

from pycanvas.extents import extent

X = [[1, 2, 3, 4, 5], [0.1, 2, 30, 400, 5000], [-3, -2, -1, 4, 9], [-9, -5, -4, -3, -2]]
Y = [[10, 12, 11, 14, 13], [0.5, 60, 3, 2, 900], [-1, 3, 0.2, 5, 2], [-9, -5, -4, -3, -2]]
HEIGHTS = [[10, 12, 11, 14, 13], [1, 60, 3, 2, 900], [-1, 3, 0, 5, 2], [-9, -5, -4, -3, -2],
           [7] * 5, [0] * 5]  # fmt: skip
BARS = [0.5, 0.5, 0.5, 1, 3]
NAMED = {"TNamed": {"fName": "n", "fTitle": ""}}


def _graph(x, y, bars=None, **members):
    made = Graph.new("g", np.array(x, float), np.array(y, float), xerr=bars, yerr=bars)
    made.members.update(members)
    return made


def _histogram(heights):
    errors = np.sqrt(np.abs(np.array(heights, float)))
    return Histogram.new("h", np.arange(6.0), np.array(heights, float), errors=errors)


def _multi(*graphs, **members):
    return MultiGraph("TMultiGraph", {**NAMED, "fGraphs": list(graphs), **members})


def _stack(*held, **members):
    return Stack("THStack", {**NAMED, "fHists": list(held), **members})


def _drawn(kind, scale, case):
    """What ``frames.C`` drew for a line of the file, and the option it drew it with."""
    if kind == "graph":
        return (_graph(X[0], Y[0], fMinimum=-1.0) if scale == 8 else _graph(X[case], Y[case])), "a"
    functions = {(0, 0): ("x*x+3", (1.0, 4.0)), (0, 1): ("sin(x)", (0.0, 7.0)),
                 (2, 2): ("exp(x)", (0.0, 7.0))}  # fmt: skip
    makers = {
        "errors": lambda: (_graph(X[case], Y[case], BARS), "ap"),
        "multi": lambda: (_multi(_graph(X[case], Y[case]), _graph(X[0], Y[0], BARS)), "ap"),
        "hist0": lambda: (_histogram(HEIGHTS[case]), "hist"),
        "hist1": lambda: (_histogram(HEIGHTS[case]), "e"),
        "func": lambda: (Function("f", functions[scale, case][0],
                                  range=functions[scale, case][1]), ""),
        "stack": lambda: (_stack(*[_histogram(HEIGHTS[0])] * 2), "nostack" if case else ""),
    }  # fmt: skip
    return makers[kind]()


def _pad(scale):
    """A pad's scales: along x for an odd number, and up y for 2 and 3."""
    return SimpleNamespace(logx=bool(scale & 1), logy=bool(scale & 2))


def _asked(kind, scale):
    """The scale a line of the file is of: a histogram's says only whether its height is."""
    return (2 if scale else 0) if kind.startswith("hist") else scale


ROOTS = [line.split() for line in (Path(__file__).parent / "data/frames.txt").open()]


@pytest.mark.parametrize("line", ROOTS, ids=["-".join(line[:3]) for line in ROOTS])
def test_a_thing_is_framed_as_root_frames_it(line):
    kind, scale, case = line[0], _asked(line[0], int(line[1])), int(line[2])
    pad = _pad(scale % 8)
    obj, option = _drawn(kind, scale, case)
    x0, y0, x1, y1 = extent(obj, option, pad)
    ends = [(x0, pad.logx), (x1, pad.logx), (y0, pad.logy), (y1, pad.logy)]
    found = [math.log10(end) if log else end for end, log in ends]
    # ROOT printed twelve digits; a decade's logarithm near zero loses one of them
    assert found == pytest.approx([float(word) for word in line[3:]], rel=1e-10, abs=1e-11)


def test_a_frame_with_nothing_in_it_is_still_a_frame():
    nothing = (0.0, 0.0, 1.0, 1.0)
    assert extent(_graph([], []), "a", _pad(0)) == nothing
    assert extent(_multi(_graph([], [])), "a", _pad(0)) == nothing
    assert extent(_stack(), "", _pad(0)) == nothing
    empty = extent(_histogram([math.nan] * 5), "hist", _pad(0))
    assert empty == pytest.approx((0.0, 0.0, 5.0, 1.05))


def test_one_point_is_framed_by_one_more_and_a_log_axis_never_reaches_zero():
    assert extent(_graph([2.0], [3.0]), "a", _pad(0)) == pytest.approx((1.9, 2.9, 3.1, 4.1))
    low, _, high, _ = extent(_graph([-5.0, 20.0], [1, 2]), "a", _pad(1))
    assert (low, high) == pytest.approx((0.0225, 22.5))
    assert extent(_graph([-5.0, 20000.0], [1, 2]), "a", _pad(1))[0] == 1.0  # from one, past 1000
    assert extent(_multi(_graph([1, 2], [-4.0, -3.0])), "a", _pad(0))[3] == -2.95


def test_a_thing_told_its_height_has_it():
    told = {"fMinimum": 2.0, "fMaximum": 50.0}
    assert extent(_graph(X[0], Y[0], **told), "a", _pad(0))[1::2] == (2.0, 50.0)
    assert extent(_multi(_graph(X[0], Y[0]), **told), "a", _pad(0))[1::2] == (2.0, 50.0)
    stack = _stack(_histogram(HEIGHTS[0]), **told)
    assert extent(stack, "", _pad(0))[1::2] == (2.0, 50.0)
    h = _histogram(HEIGHTS[0])
    h._core.update(told)
    assert extent(h, "hist", _pad(2))[1::2] == (2.0, 50.0)
    h._core.update(fMinimum=-3.0)  # which a logarithmic scale has no place for
    assert extent(h, "hist", _pad(2))[1::2] == pytest.approx((5.0, 14 * 2 * 0.9 / 0.95))


def test_a_stack_on_a_log_scale_with_nothing_above_zero_is_framed_as_an_empty_histogram():
    nothing = _stack(_histogram([0] * 5))
    assert extent(nothing, "", _pad(2))[1::2] == pytest.approx((0.005, 20 * 0.9 / 0.95))
    some = _stack(_histogram([0, 0, 10, 0, 0]), fMaximum=100.0)
    low, high = extent(some, "", _pad(2))[1::2]
    share = math.log10(100 / 9)
    assert (low, high) == pytest.approx((9 / (1 + 0.5 * share), 100 * (1 + 0.2 * share)))
    bars = extent(_stack(_histogram([4, 4, 4, 4, 4])), "e", _pad(0))
    assert bars[3] == pytest.approx(1.05 * 6)


def test_a_function_on_a_log_axis_is_looked_at_decade_by_decade():
    f = Function("f", "x", range=(1.0, 100.0))
    _, low, _, high = extent(f, "", _pad(1))
    edges = 10 ** np.linspace(0, 2, 101)
    first, last = edges[:2].mean(), edges[-2:].mean()
    floor = max(first - 0.05 * (last - first), 0.0)
    assert (low, high) == pytest.approx((floor, last + 0.05 * (last - floor)))


def test_a_profile_is_framed_with_its_error_bars_unless_it_is_drawn_without_them():
    """As ROOT 6.40.04's ``GetUymin`` and ``GetUymax`` are of the same profile."""
    profile = Profile.book("p", (2, 0.0, 2.0))
    profile.fill(np.array([0.5, 1.5, 1.5]), np.array([1.0, 2.0, 3.0]))
    assert extent(profile, "", _pad(0)) == pytest.approx((0, 0.90732233047, 2, 2.9508649436))
    assert extent(profile, "hist", _pad(0)) == pytest.approx((0, 0.925, 2, 2.57875))


def test_a_function_of_two_variables_is_framed_by_both_its_ranges():
    f = Function("f", "x*y", range=[(0.5, 3.0), (1.0, 2.0)])
    assert extent(f, "col", _pad(0)) == (0.5, 1.0, 3.0, 2.0)
