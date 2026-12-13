"""A picture in a pad is where ROOT puts it, of the size and in the pixels ROOT gives it.

``data/drawn.png`` is ROOT's own canvas, written by ``data/drawn.C``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.image import imread

from pycanvas.fonts import face
from pycanvas.model import Canvas, Pad, Primitive
from pycanvas.palette import colorize
from pycanvas.picture import colour_named, read, scaled

DATA = Path(__file__).parent / "data"
FLOWER = read(DATA / "flower.png")
#: ``TAttImage``'s palette for a picture made without one.
PALETTE = {
    "fPoints": np.array([0, *(np.arange(10) / 9), 1]),
    **{name: np.array([int(level, 16) for level in levels.split()]) for name, levels in {
        "fColorRed": "0 0 7000 0 0 0 ffff ffff 7000 8000 ffff ffff",
        "fColorGreen": "0 0 0 0 ffff ffff ffff 0 0 8000 ffff ffff",
        "fColorBlue": "0 0 7000 ffff ffff 0 0 0 0 a000 ffff ffff",
        "fColorAlpha": "ffff " * 12}.items()},
}  # fmt: skip
VALUES = (np.arange(60) ** 2 / 7.0 - 100).reshape(6, 10)[::-1]
NUMBERS = {"rgba": colorize(VALUES, PALETTE), "palette": PALETTE,
           "fMinValue": VALUES.min(), "fMaxValue": VALUES.max()}  # fmt: skip
USUAL = (0.1, 0.1, 0.1, 0.1)
#: The macro's pads: the option each picture is drawn with, the margins, and its members.
PADS: list[tuple[str, tuple[float, ...], dict[str, Any]]] = [
    ("", USUAL, {}), ("X", USUAL, {}), ("t", USUAL, {}), ("T3,5,#80ff8040", USUAL, {}),
    ("", (0.2, 0.1, 0.15, 0.05), {}), ("", USUAL, {"fConstRatio": False}),
    ("", USUAL, {"zoom": (5, 4, 20, 11)}),
    ("", USUAL, {"rgba": scaled(FLOWER, 33, 20, 3), "as_it_is": True}),
    ("", USUAL, NUMBERS), ("", (0.05, 0.35, 0.1, 0.1), {**NUMBERS, "fConstRatio": False}),
    ("", USUAL, {**NUMBERS, "palette": None}), ("x", USUAL, {}),
]  # fmt: skip


class Listed(list[Any]):
    """A pad's list of primitives, each with its option."""

    def __init__(self, held: list[Any], options: list[str]) -> None:
        super().__init__(held)
        self.options = options


def _pad(at: int, option: str, margins: tuple[float, ...], members: dict[str, Any]) -> Pad:
    left, right, bottom, top = margins
    wide, tall = 1 - left - right, 1 - bottom - top
    whole = option.lower() == "x"
    ends = [0, 0, 1, 1]
    if not whole:
        ends = [-left / wide, -bottom / tall, 1 + right / wide, 1 + top / tall]
    prim = Primitive("TASImage", {"rgba": FLOWER, "fImageQuality": at % 4,
                                  "fConstRatio": not whole, **members})  # fmt: skip
    return Pad("TPad", {
        "TNamed": {"fName": f"c_{at + 1}", "fTitle": ""}, "fPrimitives": Listed([prim], [option]),
        **dict(zip(("fX1", "fY1", "fX2", "fY2"), ends, strict=True)),
        "fXlowNDC": at % 4 / 4 + 0.002, "fYlowNDC": 1 - (at // 4 + 1) / 3 + 0.002,
        "fWNDC": 1 / 4 - 0.004, "fHNDC": 1 / 3 - 0.004, "fLeftMargin": left,
        "fRightMargin": right, "fBottomMargin": bottom, "fTopMargin": top, "fFillColor": 0,
    })  # fmt: skip


def _canvas(pads: list[Pad], path: Path, wide: int = 636, tall: int = 452) -> Any:
    Canvas("TCanvas", {
        "TPad": {"TNamed": {"fName": "c", "fTitle": ""}, "fX1": 0.0, "fY1": 0.0, "fX2": 1.0,
                 "fY2": 1.0, "fPrimitives": Listed(pads, [""] * len(pads))},
        "fCw": wide, "fCh": tall,
    }).save(path)  # fmt: skip
    return (imread(path)[:, :, :3] * 255).round().astype(int)


def test_each_picture_has_roots_pixels_at_roots_place(tmp_path: Path) -> None:
    here = _canvas([_pad(at, *pad) for at, pad in enumerate(PADS)], tmp_path / "drawn.png")
    roots = (imread(DATA / "drawn.png")[:, :, :3] * 255).round().astype(int)
    assert here.shape == roots.shape
    apart = np.abs(here - roots).max(axis=2) > 1
    tall, wide = (side / count for side, count in zip(apart.shape, (3, 4), strict=True))
    for at in range(len(PADS)):
        row, column = round(at // 4 * tall), round(at % 4 * wide)
        pad = apart[row : row + int(tall), column : column + int(wide)]
        # a palette's own axis is text, which the two FreeTypes shade differently: the
        # picture and the palette are to its left, the next pad's after its last label
        start, edge = {8: (0, 148), 9: (2, 138)}.get(at, (0, int(wide)))
        assert (at, pad[:, start:edge].sum()) == (at, 0)
        # and where Helvetica is not installed its outlines are another face's
        assert pad[:, edge:].sum() < (300 if Path(face(42)).name == "Helvetica.ttc" else 400)


def test_a_picture_with_no_pixels_draws_nothing_and_a_small_pad_is_reported(tmp_path: Path) -> None:
    empty = {"rgba": np.zeros((0, 4, 4), np.uint8)}
    pads = [_pad(0, "", USUAL, {"rgba": None}), _pad(1, "", USUAL, empty)]
    assert (_canvas(pads, tmp_path / "none.png") == 255).all()
    with pytest.warns(UserWarning, match="pad too small to display an image"):
        assert (_canvas([_pad(0, "", USUAL, {})], tmp_path / "small.png", 120, 90) == 255).all()


def test_a_picture_in_a_low_frame_is_as_tall_as_it_and_in_proportion(tmp_path: Path) -> None:
    here = _canvas([_pad(0, "", (0.1, 0.1, 0.4, 0.2), {})], tmp_path / "low.png")
    rows, columns = np.nonzero((here < 250).any(axis=2))
    # 149 pixels of pad, 0.4 of them the frame's, and the flower's 40 by 30
    assert (np.ptp(rows) + 1, np.ptp(columns) + 1) == (60, 80)


@pytest.mark.parametrize(("text", "colour"), [
    ("#123456", (0x12, 0x34, 0x56, 255)), ("#80123456 rest", (0x12, 0x34, 0x56, 0x80)),
    ("#abc", (0xAF, 0xBF, 0xCF, 255)), ("#1abc", (0xAF, 0xBF, 0xCF, 0x1F)),
    ("#111222333444", (0x11, 0x22, 0x34, 255)), ("red", (255, 0, 0, 255)),
    ("Purple", (160, 32, 240, 255)), ("teal", None), ("nothing", None), ("#12", None), ("", None),
])  # fmt: skip
def test_a_colour_is_read_as_the_library_reads_it(text: str, colour: Any) -> None:
    assert colour_named(text) == colour
