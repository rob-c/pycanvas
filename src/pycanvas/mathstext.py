"""ROOT's ``TMathText`` painted: TeX's mathematics, a character and a rule at a time.

:mod:`.mathslayout` says where everything in a formula goes; this puts it in
the pad as ``TMathTextRenderer`` does, each character a string of its own at
a whole pixel of the canvas and each rule a filled rectangle between whole
pixels. ROOT rounds a formula's origin to a pixel twice - once at the pad's
own zero, to find how big the formula is for its alignment, and once where
it is drawn - and cuts what it puts about that origin to the pixel it is in,
which is done the same way here.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .boxes import add_boxes, area_boxes
from .mathslayout import Box, Glyph, laid_out
from .scene import Scene
from .text import glyphs, nint, pixel_size

__all__ = ["formula_box", "paint_maths", "rewritten"]

#: What ``TMathText::PaintMathText`` writes otherwise before its formula is read, in order.
WRITTEN = (
    ("\\omicron", "o"), ("\\Alpha", "A"), ("\\Beta", "B"), ("\\Epsilon", "E"), ("\\Zeta", "Z"),
    ("\\Eta", "H"), ("\\Iota", "I"), ("\\Kappa", "K"), ("\\Mu", "M"), ("\\Nu", "N"),
    ("\\Omicron", "O"), ("\\Rho", "P"), ("\\Tau", "T"), ("\\Chi", "X"), ("\\varomega", "\\varpi"),
    ("\\mbox", "\\hbox"), ("\\bar", "\\wwbar"),
)  # fmt: skip
#: The commands of two groups it makes one group of, split by a bar.
HALVES = (("\\frac", " \\over "), ("\\splitline", " \\atop "))


def rewritten(text: str) -> str:
    """``text`` as ROOT's reader takes it: no ``\\frac``, and Greek capitals that are Latin ones."""
    for name, other in WRITTEN:
        text = text.replace(name, other)
    for name, bar in HALVES:
        # the first "}{" after the command is where ROOT splits it, whatever is in its groups
        pattern = re.compile(re.escape(name) + r"(.*?)\}\{", re.DOTALL)
        while name in text:
            made = pattern.sub(lambda found, bar=bar: found[1] + bar, text, count=1)  # type: ignore[misc]
            text = made if made != text else text.replace(name, "")
    return text


def formula_box(text: str, size: float) -> Box:
    """How big a formula is, ``size`` the size of its text, from its baseline's left."""
    return laid_out(rewritten(text), size).box


def _aligned(box: Box, align: int) -> tuple[float, float]:
    """The point of a formula its ``fTextAlign`` puts where it is asked for."""
    across, up = divmod(align, 10)
    x = {0: box.left, 2: box.centre, 3: box.right}.get(across, 0.0)
    y = {0: box.bottom, 2: box.middle, 3: box.top}.get(up, 0.0)
    return x, y


def _origin(scene: Scene) -> tuple[float, float]:
    """The canvas pixel of the pad's own zero, where ROOT sizes a formula before it places it."""
    scales = (scene.ax.get_xscale(), scene.ax.get_yscale())
    return scene.pixel(*scene.to_ndc(*(1.0 if scale == "log" else 0.0 for scale in scales)))


def paint_maths(
    scene: Scene, text: str, at: tuple[float, float], attributes: dict[str, Any]
) -> None:
    """``TMathText::PaintMathText``: ``text`` aligned on canvas pixel ``at``.

    A font of precision 0 or 1 is for text alone, which is drawn as written.
    """
    font, align = int(attributes["font"]), int(attributes["align"])
    size, angle = float(attributes["size"]), float(attributes["angle"])
    color = scene.colors.rgb(attributes["color"])
    if font % 10 < 2:
        glyphs(scene, text, at, font, pixel_size(scene, size, font), color, align, angle)
        return
    scale = float(min(scene.whole))
    laid = laid_out(rewritten(text), size / scale if font % 10 > 2 else size)
    turn = math.radians(angle)
    cos, sin = scale * math.cos(turn), scale * math.sin(turn)

    def placed(x: float, y: float, start: tuple[float, float]) -> tuple[int, int]:
        """The whole pixel of a formula's own ``(x, y)``, its origin at ``start``."""
        return int(x * cos - y * sin + start[0]), int(start[1] - x * sin - y * cos)

    zero = _origin(scene)
    first = placed(*_aligned(laid.box, align), (nint(zero[0]), nint(zero[1])))
    start = (nint(at[0] - first[0] + zero[0]), nint(at[1] - first[1] + zero[1]))
    for mark in laid.marks:
        if isinstance(mark, Glyph):
            glyphs(scene, mark.char, placed(mark.x, mark.y, start), mark.font, mark.size * scale,
                   color, angle=angle)  # fmt: skip
            continue
        left, bottom, right, top = mark
        corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
        rows = area_boxes([placed(x, y, start) for x, y in corners])
        add_boxes(scene, rows, [color], [0] * len(rows))
