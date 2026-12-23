"""Text pressed into a picture's own pixels is ROOT's: five shades, the mean of the box,
and nothing written outside the pad.

The shades and the fold are ROOT's own whole-number arithmetic
(``TASImage::DrawGlyph``), so every value here is worked out by hand from
its formulas; the glyphs are rendered by the engine's FreeType from the
faces its kit ships, so the fraction of a glyph's pen is in the edges of its
coverage, as ``FT_Glyph_Transform`` puts it there.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pycanvas import fonts, press
from pycanvas.press import Press, _fold, _ink, quantise, ramp


def test_coverage_becomes_roots_five_steps_and_no_more() -> None:
    """A coverage of 41 is nothing, of 42 the first step, and 195 the whole ink."""
    cover = np.array([0, 41, 42, 92, 93, 143, 144, 194, 195, 255], dtype=np.uint8)
    assert quantise(cover).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_a_shade_is_a_step_of_the_way_from_what_is_under_to_the_ink() -> None:
    """Each step is ``(ink * step + under * (4 - step)) >> 2``, whole numbers down."""
    shades = ramp((10, 20, 30), (250, 251, 252))
    assert shades.tolist() == [
        [250, 251, 252],
        [190, 193, 196],
        [130, 135, 141],
        [70, 77, 85],
        [10, 20, 30],
    ]


def test_a_matplotlib_colour_is_roots_whole_numbers() -> None:
    assert _ink((0.5, 1.0, 0.0, 1.0)) == ((128, 255, 0), 255)
    assert _ink("#8080c0") == ((128, 128, 192), 255)
    assert _ink((1.0, 0.0, 0.0, 0.5)) == ((255, 0, 0), 128)


def _picture() -> Any:
    page = np.full((10, 10, 4), 255, np.uint8)
    page[:5, :, :3] = (100, 150, 200)
    return page


def test_a_half_covered_glyph_takes_the_mean_of_its_whole_box() -> None:
    """The mean is over the box the glyph covers, not the pixels it happens to write:
    a box over the picture's two colours takes both in, however it is placed."""
    page = _picture()
    before = page.copy()
    cover = np.full((4, 4), 128, np.uint8)  # a step of two, half way
    _fold(page, cover, (3, 3), (0, 0, 0), 255, (0, 0, 10, 10))
    # the box holds two rows of the upper colour and two of white: their mean,
    # (177, 202, 227), makes the half-way shade (88, 101, 113)
    written = page[3:7, 3:7]
    assert (written[..., :3] == [88, 101, 113]).all()
    assert (written[..., 3] == 255).all()
    assert (page[:3] == before[:3]).all() and (page[7:] == before[7:]).all()


def test_a_whole_covered_glyph_writes_the_ink_and_opaque_pixels() -> None:
    page = _picture()
    before = page.copy()
    _fold(page, np.full((2, 3), 255, np.uint8), (0, 0), (7, 8, 9), 255, (0, 0, 10, 10))
    assert (page[0:2, 0:3, :3] == [7, 8, 9]).all()
    assert (page[0:2, 0:3, 3] == 255).all()
    assert (page[2:] == before[2:]).all()


def test_nothing_is_written_outside_the_picture_or_the_pad() -> None:
    page = _picture()
    before = page.copy()
    cover = np.full((6, 6), 255, np.uint8)
    _fold(page, cover, (5, 5), (0, 0, 0), 255, (0, 0, 3, 3))  # the pad misses the whole box
    assert (page == before).all()
    _fold(page, cover, (2, 2), (0, 0, 0), 255, (3, 3, 6, 6))  # the pad takes a corner
    assert (page[3:6, 3:6, :3] == 0).all()
    assert not (page[:3, :3, :3] == 0).any() and not (page[6:, 6:, :3] == 0).any()
    over = _picture()
    _fold(over, cover, (8, 8), (0, 0, 0), 255, (0, 0, 10, 10))  # past the picture
    assert (over[8:, 8:, :3] == 0).all()
    assert (over[:8, :8, :3] == 255).any()


def test_a_transparent_ink_is_laid_over_what_is_under_it() -> None:
    """An opacity of its own keeps what is under: ``(under * (255 - a) + ink * a) >> 8``."""
    page = np.full((2, 2, 4), 200, np.uint8)
    page[..., 3] = 255
    _fold(page, np.full((2, 2), 255, np.uint8), (0, 0), (100, 100, 100), 128, (0, 0, 2, 2))
    assert (page[..., :3] == (200 * 127 + 100 * 128) >> 8).all()
    assert (page[..., 3] == ((255 * 127) >> 8) + 128).all()


def test_the_least_coverage_writes_nothing_at_all() -> None:
    page = _picture()
    before = page.copy()
    _fold(page, np.full((3, 3), 41, np.uint8), (0, 0), (0, 0, 0), 255, (0, 0, 10, 10))
    assert (page == before).all()


def test_a_glyphs_pen_keeps_its_fraction_of_a_pixel() -> None:
    """A glyph at half a pixel further along is not the one at the pixel: the fraction is
    in its coverage's edges and in where its box falls, as ``FT_Glyph_Transform`` has it."""
    run = fonts.places("ll", 62, 40)
    assert len(run) == 2
    straight = press._coverage(run[0], fonts.face(62), 40)
    shifted = press._coverage(run[0]._replace(pen=32), fonts.face(62), 40)
    assert straight[1] != shifted[1] or straight[2] != shifted[2]
    assert (
        straight[0].shape != shifted[0].shape
        or (straight[0] != shifted[0]).any()
    )  # fmt: skip
    assert run[0].advance > 32


def test_the_run_of_a_string_ends_where_its_extent_says() -> None:
    for text in ("Wavy AVg!", "Histogram of hh_cos__t_cosa", "#club"):
        run = fonts.places(text, 62, 19)
        found = fonts.extent(text, 62, 19)
        assert run[-1].pen + run[-1].advance == found.advance


class _Renderer:
    """What matplotlib's drawing wrapper asks of a renderer before an artist draws."""

    _raster_depth = 0
    _rasterizing = False


def test_a_press_without_freetype_or_pixels_draws_matplotlibs_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Scene:
        display = None
        figure = None
        box, canvas = (0.0, 0.0, 1.0, 1.0), (10.0, 10.0)

        def layer(self) -> float:
            return 1.0

    class Drawn:
        drawn = False

        def draw(self, renderer: Any) -> None:
            self.drawn = True

        def set_figure(self, figure: Any) -> None:
            pass

    made = Drawn()
    pressed = Press(Scene(), "hi", (1, 1), 62, 10, "black", 0.0, 1.0, make=lambda: made)
    monkeypatch.setattr(press, "_freetype", lambda: None)
    pressed.artist.draw(_Renderer())
    assert made.drawn
