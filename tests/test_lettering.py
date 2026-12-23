"""Text in a picture is ROOT's: the same characters at the same pixels, shaded in its steps.

``data/written_*.png`` are ROOT's own pictures, written by ``data/written.C`` with the
DejaVu Sans that comes with matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest

from pycanvas import fonts
from pycanvas.fonts import measure_em
from pycanvas.picture import draw_text, fill_rectangle, read
from pycanvas.reach import reach

DATA = Path(__file__).parent / "data"
FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")


def _page() -> Any:
    page = np.zeros((60, 150, 4), np.uint8)
    fill_rectangle(page, (0xEE, 0xDD, 0xCC, 255), 0, 0, 150, 60)
    fill_rectangle(page, (0x20, 0x30, 0x40, 255), 60, 0, 90, 30)
    return page


@pytest.mark.parametrize(("number", "text", "size", "at", "colour", "within"), [
    (0, "Wavy AVg!", 24, (4, 3), (0, 0, 255, 255), None),
    (1, "Tilting j", 32, (-5, 40), (255, 0, 0, 0x80), None),
    (3, "clipped here", 20, (30, 20), (0, 255, 0, 255), (0, 0, 100, 50)),
])  # fmt: skip
def test_text_is_where_root_writes_it(number: int, text: str, size: int, at: Any, colour: Any,
                                      within: Any) -> None:  # fmt: skip
    here = _page()
    draw_text(here, text, FONT, measure_em(size), at, colour, within)
    roots = read(DATA / f"written_{number}.png")
    # ROOT's text runs on past the picture's left edge at its right, a row up; not here
    apart = np.abs(here.astype(int) - roots)[:, :140, :3].max(axis=2)
    # a pixel covered within a hair of the next of the five steps is in either
    assert (apart > 0).sum() < 60
    assert (apart > 64).sum() < 4
    assert (np.abs(_page().astype(int) - roots)[:, :140, :3].max(axis=2) > 64).sum() > 200


def test_an_edge_is_not_opaque_and_what_the_font_has_not_is_left_out() -> None:
    here, again = _page(), _page()
    draw_text(here, "o", FONT, 20, (10, 10), (1, 2, 3, 255))
    assert sorted(set(here[..., 3].ravel().tolist())) == [0, 255]
    draw_text(again, "\N{EGYPTIAN HIEROGLYPH A001}o ", FONT, 20, (10, 10), (1, 2, 3, 255))
    assert (here == again).all()
    draw_text(again, "", FONT, 20, (10, 10), (1, 2, 3, 255))
    assert (here == again).all()


@pytest.mark.parametrize(("text", "em", "ends"), [
    ('A RooPlot of "time"', 19, (15, 1)),
    ('A RooPlot of "cos(alpha)"', 19, (14, 5)),
    ("Histogram of hh_cos__t_cosa", 19, (15, 5)),
    ("plain", 19, (15, 5)),
    ("plain", 24, (18, 6)),
    ("Gauss", 24, (18, 1)),
])  # fmt: skip
def test_bold_letters_reach_as_far_up_and_down_as_roots_whatever_face_draws_them(text, em, ends):
    """ROOT 6.40's own ``TLatex::GetYsize`` of each is the sum, at those two sizes of a pad."""
    found = fonts.extent(text, 62, em)
    assert (found.ascent, found.descent) == ends
    below = fonts.extent(text, 2, em)  # the serif bold, another face of the same heights
    assert (below.width, below.ascent, below.descent) == (found.width, found.ascent, found.descent)
    # their pens end apart, as ROOT's own two faces do: FreeSerifBold's advances are not
    # Heros Bold's, by as much as 4 of FreeType's 64ths of a pixel over a string this long
    assert abs(below.advance - found.advance) <= 4


def test_a_letter_of_no_known_height_is_as_tall_as_the_face_that_draws_it(monkeypatch):
    assert reach("\N{LATIN SMALL LETTER E WITH ACUTE}", 42, 20) is None
    assert reach("g", 132, 20) is None
    assert reach("g", 2, 100) == reach("g", 62, 100) == (-1395, 3514)
    own = fonts.face(42)
    monkeypatch.setitem(fonts.TTF_FILES, 4, own)
    fonts.extent.cache_clear()
    loaded = fonts.extent("g", 42, 1000)
    fonts.extent.cache_clear()
    assert loaded.descent != 0
