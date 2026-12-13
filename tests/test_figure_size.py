"""A picture has every pixel of its canvas, whichever matplotlib draws it."""

from __future__ import annotations

from pathlib import Path

from matplotlib.image import imread

from pycanvas import Canvas
from pycanvas.styles import DPI, inches


def test_a_side_in_inches_is_never_short_of_its_pixels() -> None:
    """452 / 100 * 100 is a rounding below 452, which matplotlib 3.10 cuts to 451."""
    assert 452 / DPI * DPI < 452
    assert all(int(inches(pixels) * DPI) == pixels for pixels in range(1, 5000))
    assert inches(144, 72.0) == 2.0


def test_a_canvas_is_drawn_with_as_many_rows_as_it_has(tmp_path: Path) -> None:
    pad = {"TNamed": {"fName": "c", "fTitle": ""}, "fX2": 1.0, "fY2": 1.0, "fPrimitives": []}
    Canvas("TCanvas", {"TPad": pad, "fCw": 203, "fCh": 452}).save(tmp_path / "c.png")
    assert imread(tmp_path / "c.png").shape[:2] == (452, 203)
