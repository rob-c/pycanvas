"""Pictures worked on as ROOT works on them, each compared with the picture ROOT itself made.

``data/pictures.C`` did every operation with ROOT on ``flower.png`` and ``seen.png``, which is
the same flower fading out to the left, and ``data/pictures.npz`` holds the bytes it wrote.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pycanvas import errors, picture
from pycanvas.picture import colourmap

DATA = Path(__file__).parent / "data"
ROOTS = np.load(DATA / "pictures.npz")
FLOWER, SEEN = (picture.read(DATA / f"{name}.png") for name in ("flower", "seen"))

#: The way each of ROOT's angles runs; from 135 to 270 it takes the colours the other way round.
WAYS = dict(zip(range(0, 360, 45), (picture.ACROSS, picture.FALLING, picture.DOWN,
                                    picture.RISING) * 2, strict=True))  # fmt: skip
SMOOTH = [(0.0, (255, 0, 0, 255)), (0.5, (0, 255, 0, 255)), (1.0, (0, 0, 255, 0x22))]
UNEVEN = [(0.1, (0x12, 0x34, 0x56, 255)), (0.2, (0x89, 0xAB, 0xCD, 255)), (1.0, (1, 2, 3, 255))]


def _shaded(angle: int, quality: int) -> Any:
    out = FLOWER
    for stops, at, size in ((SMOOTH, (2, 3), (14, 20)), (UNEVEN, (18, 3), (20, 14))):
        if 135 <= angle <= 270:
            stops = [(1.0 - place, colour) for place, colour in stops[::-1]]
        made = picture.gradient(*size, stops, WAYS[angle], quality)
        out = picture.laid_over(out, made, at=at, quality=quality)
    return out


def _framed(quality: int) -> Any:
    raised = picture.Bevel((255, 255, 255, 255), (0, 0, 0, 254), (255, 255, 255, 255),
                           (204, 204, 204, 151), (0, 0, 0, 127), 3, 5)  # fmt: skip
    laid = picture.bevelled(raised.middle, 14, 18, raised)
    out = picture.laid_over(FLOWER, laid, at=(1, 2), quality=quality)
    sunken = picture.Bevel((0, 32, 64, 254), (255, 128, 64, 128), (0, 16, 32, 127),
                           (204, 128, 102, 49), (255, 153, 76, 153), 2, 4)  # fmt: skip
    laid = picture.bevelled(sunken.middle, 16, 5, sunken)
    return picture.laid_over(out, laid, at=(18, 4), quality=quality)


def _drawn() -> Any:
    out = FLOWER.copy()
    picture.fill_rectangle(out, (255, 0, 255, 255), 2, 22, 5, 4)
    picture.fill_rectangle(out, (255, 0, 255, 128), 12, 22, 5, 14, over=True)
    picture.draw_line(out, (1, 10), (10, 1), (0, 0, 255, 255), 4)
    picture.draw_line(out, (20, 1), (30, 20), (0, 255, 0, 255))
    picture.draw_line(out, (38, 1), (30, 25), (0, 255, 0, 128))
    out[..., 3] = 255  # a picture without opacity of its own is written without any
    return out


def _grown(width: int, height: int, quality: int) -> Any:
    piece = picture.cropped(FLOWER, 12, 10, width, height)
    return picture.scaled(piece, width * 7, height * 5, quality)


def _odd(what: str) -> Any:
    """The cases out of the ordinary, as ``pictures.C`` lists them."""
    if what == "edge":
        soft = picture.Bevel((255, 128, 64, 255), (0, 32, 64, 255), (255, 153, 76, 255),
                             (204, 128, 102, 152), (0, 16, 32, 127), 0, 3)  # fmt: skip
        laid = picture.bevelled((204, 128, 102, 255), 20, 16, soft)
        return picture.laid_over(FLOWER, laid, at=(4, 5))
    if what == "stops":
        stops = [(0.6, (255, 0, 0, 255)), (0.3, (0, 255, 0, 255)), (0.3, (0, 0, 255, 255)),
                 (1.0, (255, 255, 0, 255))]  # fmt: skip
        return picture.laid_over(FLOWER, picture.gradient(40, 30, stops))
    if what == "row":
        row = picture.cropped(FLOWER, 0, 12, 40, 1)
        return picture.recoloured(row, 0, 200, 40, 10, 10, quality=picture.BEST)
    if what == "place":
        return picture.laid_over(FLOWER, SEEN, "add", (50, 50))
    if what == "tint":
        return picture.tiled(FLOWER, 90, 70, (10, 7), (255, 255, 0, 255))
    return picture.scaled(picture.cropped(FLOWER, 12, 10, 3, 5), 5, 5)


HUES = ((0, 40, 40, 0, 0), (300, 90, -30, 20, -10), (10, 200, 300, -20, 10), (120, 60, 90, 0, 30))

#: What is done for each kind of picture ROOT made, given what its name says after that.
DONE: dict[str, Callable[..., Any]] = {
    "merge": lambda way, quality: picture.laid_over(
        FLOWER, picture.turned(SEEN, 2), picture.way_named(way), (5, -4), int(quality)),
    "gradient": lambda angle, quality: _shaded(int(angle), int(quality)),
    "bevel": lambda quality: _framed(int(quality)),
    "scale": lambda *sizes: picture.scaled(SEEN, *map(int, sizes)),
    "grown": lambda *sizes: _grown(*map(int, sizes)),
    "hsv": lambda at: picture.recoloured(FLOWER, *HUES[int(at)], quality=picture.BEST),
    "flip": lambda angle: picture.turned(SEEN, int(angle) // 90),
    "mirror": lambda over: picture.mirrored(SEEN, over == "1"),
    "tile": lambda: picture.tiled(FLOWER, 90, 70),
    "crop": lambda: picture.cropped(FLOWER, 3, 4, 10, 9),
    "drawn": _drawn,
    "odd": _odd,
}  # fmt: skip


@pytest.mark.parametrize("name", ROOTS.files)
def test_an_operation_gives_the_bytes_roots_gives(name: str) -> None:
    kind, *rest = name.split("_")
    made, roots = DONE[kind](*rest), ROOTS[name]
    assert made.shape == roots.shape and made.dtype == np.uint8
    assert not (made != roots).any(axis=-1).any()


@pytest.mark.parametrize("name", ["flower", "seen", "crowd", "clear"])
def test_an_xpm_is_the_text_root_writes(name: str, tmp_path: Path) -> None:
    """``seen`` has pixels that are left out, and so one more colour, which is ``None``, and
    ``clear`` is a corner of it with no other; ``crowd`` has more colours than an XPM is given,
    and takes the choosing of them twice through."""
    source = SEEN[:3, :4] if name == "clear" else picture.read(DATA / f"{name}.png")
    picture.write(tmp_path / "made.xpm", source, "xpm")
    assert (tmp_path / "made.xpm").read_text() == (DATA / f"{name}.xpm").read_text()


@pytest.mark.parametrize("kind, ending", [("gif", "gif"), ("bmp", "bmp"), ("tiff", "tiff"),
                                          ("jpeg", "jpg")])  # fmt: skip
def test_a_file_holds_the_pixels_roots_holds(kind: str, ending: str, tmp_path: Path) -> None:
    """Written at ROOT's usual quality, 50 of 100, at which a TIFF is compressed as a JPEG is."""
    made = tmp_path / f"made.{ending}"
    picture.write(made, FLOWER, kind, quality=50)
    roots = picture.read(DATA / f"flower.{ending}")
    assert (picture.read(made) == roots).all()


def test_opacity_is_kept_in_a_file_that_can_and_a_fine_tiff_loses_nothing(tmp_path: Path) -> None:
    for kind in ("png", "tiff"):
        picture.write(tmp_path / f"made.{kind}", SEEN, kind, quality=100)
        assert (picture.read(tmp_path / f"made.{kind}") == SEEN).all()
    picture.write(tmp_path / "made.bmp", SEEN, "bmp")
    assert (picture.read(tmp_path / "made.bmp")[..., 3] == 255).all()


def test_a_picture_file_without_pillow_says_what_to_install(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(errors.UnsupportedFeatureError, match="pip install Pillow"):
        picture.read(DATA / "flower.png")


def test_colours_too_many_to_count_in_32_bits_are_given_up_as_the_library_gives_them_up() -> None:
    walk = colourmap._Walk([1, 2, 3], [1 << 30, 1 << 29, 1 << 29], [0, 0, 0], 8)
    assert walk.chosen(2) == []


def test_a_few_colours_are_named_by_a_letter_each() -> None:
    greys = np.full((1, 100, 4), 255, np.uint8)
    greys[0, :, :3] = (np.arange(100) * 2)[:, None] & 0xF0
    first = picture.xpm(greys).splitlines()[3]
    assert first == '"100 1 13 1",'


def test_a_straight_line_that_would_reach_the_last_row_or_column_stops_short_of_it() -> None:
    out = np.full((7, 8, 4), 255, np.uint8)
    for start, stop, thick in (((1, 6), (5, 6), 1), ((7, 0), (7, 3), 2), ((0, 2), (3, 2), 1)):
        picture.draw_line(out, start, stop, (0, 0, 0, 255), thick)
    assert ["".join(".#"[int(level == 0)] for level in row) for row in out[..., 0]] == [
        ".....##.", ".....##.", "####.##.", ".....##.", "........", ".#####..", "........"]
