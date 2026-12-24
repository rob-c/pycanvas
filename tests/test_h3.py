"""A histogram of three dimensions and its draw options.

``TH3`` drawn ``ISO`` is the isosurface through the mean of its contents; the GL way
of drawing any of its plots - ``gliso``, ``glbox`` - belongs to ROOT's GL painter,
which in batch has no screen to draw on and paints nothing at all.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.image import imread
from pyhist.hist import Histogram

from pycanvas import Canvas

WIDE, HIGH = 320, 240


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held: list[tuple[object, str]]) -> None:
        super().__init__(one for one, _ in held)
        self.options = tuple(option for _, option in held)


def _made() -> Histogram:
    """A cube of contents high at its centre, as a blob the isosurface closes round."""
    i, j, k = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij")
    near = ((i - 1) ** 2 + (j - 1) ** 2 + (k - 1) ** 2).astype(float)
    made = Histogram.new("h", (np.arange(4.0),) * 3, 1.0 + 3.0 - near)
    made._core["TAttFill"]["fFillColor"] = 9
    return made


def _drawn(held: list[tuple[object, str]], tmp_path: Path) -> np.ndarray:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return np.rint(imread(tmp_path / "c.png")[:, :, :3] * 255).astype(int)


def test_a_histogram_of_three_drawn_the_gl_way_paints_nothing(tmp_path: Path) -> None:
    """``gliso`` asks ROOT's GL painter for the surface, and with no screen to draw on -
    as ROOT in batch has none - it paints nothing at all: no box, no surface, no stats,
    and not even the frame and axes of the pad it is drawn in."""
    blank = _drawn([(_made(), "gliso")], tmp_path)
    assert (blank == 255).all()
    assert (_drawn([(_made(), "glbox")], tmp_path) == 255).all()


def test_a_gl_drawn_histogram_of_three_cannot_own_the_pad(tmp_path: Path) -> None:
    """A pad's owner is what frames it, and the GL painter cannot: what it draws never
    reaches the pad in batch. So a histogram drawn after it owns the pad instead, and
    the pad is drawn as that one's - frame and all - while the GL one paints nothing."""
    from pycanvas.frame import owner

    class _Pad:
        def __init__(self, held: list[tuple[object, str]]) -> None:
            self.primitives = held

    assert owner(_Pad([(_made(), "gliso")])) is None
    drawn_after = _made()
    found = owner(_Pad([(_made(), "gliso"), (drawn_after, "box")]))
    assert found is not None and found[0] is drawn_after


def test_a_histogram_of_three_drawn_iso_is_its_surface(tmp_path: Path) -> None:
    """``iso`` - the painter of ROOT's own, not its GL one - is the isosurface through
    the mean of the contents, shaded by light, in the histogram's box."""
    drawn = _drawn([(_made(), "iso")], tmp_path)
    assert (drawn != 255).any()
