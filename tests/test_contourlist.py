"""Contour segments joined into curves, by themselves and from a grid of values."""

from __future__ import annotations

import numpy as np

from pycanvas.contourlist import contour_curves, joined, level_order


def test_levels_below_zero_come_first_from_the_highest_of_them_down() -> None:
    assert level_order([-0.7, -0.1, 0.0, 0.4]) == [1, 0, 2, 3]
    assert level_order([-2.0, -1.0]) == [1, 0]


def test_segments_join_at_either_end_and_one_on_the_frames_edge_starts_no_curve() -> None:
    segments = [((2, 2), (3, 2)), ((1, 2), (2, 2)), ((3, 2), (3, 3)), ((5, 5), (6, 5))]
    assert joined(segments, (0.0, 0.0)) == [[(1, 2), (2, 2), (3, 2), (3, 3)], [(5, 5), (6, 5)]]
    assert joined([((2, 2), (3, 2)), ((0, 5), (1, 5))], (0.0, 0.0)) == [[(2, 2), (3, 2)]]
    assert joined([], (0.0, 0.0)) == []


def test_a_peak_has_one_closed_curve_about_it_at_a_level_below_its_height() -> None:
    values = np.zeros((5, 5))
    values[2, 2] = 1.0
    found = dict(contour_curves(range(5), range(5), values, [-1.0, 0.5], (-0.5, -0.5)))
    assert found[0] == []
    (curve,) = found[1]
    assert (curve[0], len(set(curve))) == (curve[-1], len(curve) - 1)
    assert {(2.0, 1.5), (2.0, 2.5), (1.5, 2.0), (2.5, 2.0)} <= set(curve)
