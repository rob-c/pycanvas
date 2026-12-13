"""The names of an axis's bins, placed as ``TGaxis::PaintAxis`` of ROOT 6.40.04 places them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pycanvas.axis import Axis, Label, paint_axis
from pycanvas.axisnames import SHARE, Names, names_of
from pycanvas.dressing import BITS, axis_of, dress_axes

#: A pad of 400 by 300 pixels, which is all of a scene that measuring a name takes.
SCENE: Any = SimpleNamespace(whole=(400, 300), height=300.0)
HORI, VERT, DOWN, UP = (1 << at for at in (18, 19, 20, 21))


def _members(*names: str, **others: Any) -> dict[str, Any]:
    count = others.pop("fNbins", len(names))
    given = {str(at): name for at, name in enumerate(names, 1) if name}
    return {"fNbins": count, "fXmin": 0.0, "fXmax": float(count), "_labels": given, **others}


def _found(*names: str, pixels: float = 320.0, **others: Any) -> Names:
    found = names_of(SCENE, _members(*names, **others), pixels)
    assert found is not None
    return found


def _axis(names: Names | None, upright: bool = False, **others: Any) -> Axis:
    x1, y1 = (0.1, 0.9) if upright else (0.9, 0.1)
    return Axis(0.1, 0.1, x1, y1, 0.0, 4.0, chopt="SDH", grid_length=0.8, names=names, **others)


def _written(axis: Axis) -> list[Label]:
    return paint_axis(axis, lambda u, v: (round(u * 400), round(v * 300))).labels


def test_an_axis_with_no_names_has_none() -> None:
    assert names_of(SCENE, {"fNbins": 2, "fXmax": 2.0}, 100.0) is None


def test_each_name_is_in_the_middle_of_its_bin_and_two_thirds_as_tall_as_a_number() -> None:
    first, _, last = _written(_axis(_found("one", "two", "three-four")))
    assert (first.text, first.u, first.v) == ("one", pytest.approx(0.1 + 0.8 / 6),
                                              pytest.approx(0.1 - 3 * 0.005 * 0.8))  # fmt: skip
    assert (first.align, first.angle, first.size) == (23, 0.0, 0.035 * SHARE)
    assert last.text == "three-four"  # its minus sign left alone, as a number's is not


def test_a_long_tick_starts_each_bin_however_the_axis_was_divided() -> None:
    painted = paint_axis(_axis(_found("a", "b", "c", "d"), ndiv=510), lambda u, v: (u, v))
    starts = sorted({round(x1, 6) for x1, y1, x2, y2 in painted.lines if x1 == x2})
    assert starts == [0.1, 0.3, 0.5, 0.7, 0.9]


def test_names_in_a_file_are_numbered_by_their_unique_ids_and_bins_may_be_uneven() -> None:
    held = [{"TObject": {"fUniqueID": 2}, "fString": "wide"}]
    members = {"fNbins": 2, "fXbins": np.array([0.0, 1.0, 4.0]), "fLabels": held}
    found = names_of(SCENE, members, 300.0)
    assert found is not None and found.shown == ((1, 0.125, ""), (2, 0.625, "wide"))


def test_only_the_names_of_the_bins_in_the_range_are_shown() -> None:
    found = _found("a", "b", "c", "d", fFirst=2, fLast=3)
    assert found.shown == ((2, 0.25, "b"), (3, 0.75, "c")) and found.given == 4


def test_names_that_do_not_fit_slope_down_and_many_stand_upright() -> None:
    assert _found("a name", "b").angle == 0.0
    tight = _found("a name much too long for a bin", "b", pixels=60.0)
    assert (tight.angle, _written(_axis(tight))[0].align) == (-20.0, 12)
    crowd = _found(*(f"n{at}" for at in range(51)), pixels=3000.0)
    assert (crowd.angle, _written(_axis(crowd))[0].align) == (90.0, 32)


@pytest.mark.parametrize(("bits", "angle", "align"), [
    (HORI, 0.0, 23), (VERT, 90.0, 32), (UP, 20.0, 32), (DOWN, -20.0, 12),
])  # fmt: skip
def test_the_axiss_bits_turn_its_names(bits: int, angle: float, align: int) -> None:
    found = _found("a name much too long for a bin", "b", pixels=60.0, fBits=bits)
    label = _written(_axis(found))[0]
    assert (label.angle, label.align) == (angle, align)


def test_names_up_the_side_are_level_whatever_the_bits_and_outside_the_frame() -> None:
    found = _found("a", "b", fBits=VERT)
    near, far = (_written(_axis(one, upright=True))[0]
                 for one in (found, found._replace(far=True)))  # fmt: skip
    assert (near.angle, near.align, far.align) == (0.0, 32, 12)
    assert (near.u, far.u) == (pytest.approx(0.088), pytest.approx(0.112))
    assert near.v == pytest.approx(0.3)


def test_names_along_the_top_are_over_it() -> None:
    label = _written(_axis(_found("a", "b")._replace(far=True)))[0]
    assert (label.align, label.v) == (21, pytest.approx(0.112))


def test_a_font_sized_in_pixels_keeps_its_size() -> None:
    assert _found("a", fLabelFont=43, fLabelSize=14).size == 14.0


def test_a_name_is_changed_by_its_bins_number_or_from_the_end_and_erased_at_no_size() -> None:
    first = (1, -1.0, -1.0, -1, 2, -1, "first")
    last = (-1, -1.0, 0.0, -1, -1, -1, "")
    labels = _written(_axis(_found("a", "b", "c"), changed=(first, last)))
    assert [(label.text, label.color) for label in labels] == [("first", 2), ("b", 1)]


def test_names_are_left_out_of_an_axis_that_is_not_labelled_or_is_logarithmic() -> None:
    from dataclasses import replace

    axis = _axis(_found("a", "b"))
    assert not _written(replace(axis, chopt="SDHU"))
    assert [label.text for label in _written(replace(axis, chopt="SDHG", wmin=1.0, wmax=20.0))] == [
        "1", "10"]  # fmt: skip


def test_an_axis_has_the_changes_and_the_bits_of_its_own() -> None:
    change = (1, -1.0, -1.0, -1, 2, -1, "")
    made = axis_of({"_changed_labels": [change], "fBits": 1 << 23}, x0=0, y0=0, x1=1, y1=0,
                   wmin=0, wmax=1)  # fmt: skip
    assert made.changed == (change,)
    assert made.bits == {"morelog"}  # ``TAxis::kMoreLogLabels``
    assert BITS["noexponent"] == 1 << 17


def test_both_sides_of_a_frame_are_named_if_its_ticks_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    from pycanvas import dressing

    drawn: list[Axis] = []
    monkeypatch.setattr(dressing, "_paint", lambda _scene, axis, _pixel: drawn.append(axis))
    pad = SimpleNamespace(margins=(0.1, 0.1, 0.1, 0.1), ticks=(2, 2), grid=(False, False),
                          logx=False, logy=False)  # fmt: skip
    ax = SimpleNamespace(get_xlim=lambda: (0.0, 2.0), get_ylim=lambda: (0.0, 1.0))
    scene: Any = SimpleNamespace(pad=pad, ax=ax, pixels=(400, 300), whole=(400, 300),
                                 height=300.0, box=(0, 0, 1, 1))  # fmt: skip
    dress_axes(scene, {"fXaxis": {**_members("a", "b"), "fTitle": "x"}, "fYaxis": {}})
    assert [axis.names is not None for axis in drawn] == [True, True, False, False]
    assert [axis.names.far for axis in drawn if axis.names] == [False, True]
    assert [axis.title for axis in drawn] == ["x", "", "", ""]
