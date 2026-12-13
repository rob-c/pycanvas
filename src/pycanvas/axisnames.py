"""The names of an axis's bins, where ``TGaxis::PaintAxis`` writes them instead of numbers.

An axis whose bins are named has a long tick where each bin starts, and the name in the
middle of the bin, two thirds as tall as a number would be. Names along the bottom are
level if every one of them fits in its bin and slope down at 20 degrees if one does not -
all of them - unless ``TH1::LabelsOption`` said how to turn them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .latex import formula_form
from .model import lookup

if TYPE_CHECKING:
    from .scene import Scene

__all__ = ["Names", "names_of", "places"]

#: How tall a name is beside a number, unless the font's size is in pixels: ``PaintAxis``'s share.
SHARE = 0.66666
#: How many ``fLabelOffset`` of the frame a name is off the axis.
APART = 3
#: ``TAxis``'s bits that say how names are turned, and the angle each is: the last one set counts.
TURNS = ((1 << 18, 0.0), (1 << 19, 90.0), (1 << 21, 20.0), (1 << 20, -20.0))
#: More names than this along the bottom stand upright.
CROWD = 50


class Names(NamedTuple):
    """The names an axis shows: each with its bin and the bin's middle, as a share of the axis."""

    shown: tuple[tuple[int, float, str], ...]
    #: How many names the axis was given, which ``ChangeLabel`` counts back from.
    given: int
    size: float
    angle: float
    #: Whether the axis is on the frame's top or right, and has its names on its other side.
    far: bool = False


def _given(members: Any) -> dict[int, str]:
    """``fLabels`` by the number of the bin: as a program gave them, or as a file has them."""
    named = lookup(members, "_labels")
    if named is not None:
        return {int(at): str(name) for at, name in named.items()}
    return {
        int(lookup(each, "fUniqueID", at)): str(lookup(each, "fString", ""))
        for at, each in enumerate(lookup(members, "fLabels") or (), 1)
    }


def _placed(members: Any, given: dict[int, str]) -> tuple[tuple[int, float, str], ...]:
    """Each bin in the axis's range, where its middle is in it, and its name if it has one."""
    count = int(lookup(members, "fNbins", 1))
    edges = np.asarray(lookup(members, "fXbins", ()), float)
    if len(edges) != count + 1:
        start, end = (float(lookup(members, name, 0.0)) for name in ("fXmin", "fXmax"))
        edges = np.linspace(start, end, count + 1)
    first, last = (int(lookup(members, name, 0) or 0) for name in ("fFirst", "fLast"))
    if not 1 <= first <= last <= count:
        first, last = 1, count
    low, high = edges[first - 1], edges[last]
    middles = (0.5 * (edges[:-1] + edges[1:]) - low) / (high - low)
    return tuple((at, float(middles[at - 1]), given.get(at, "")) for at in range(first, last + 1))


def names_of(scene: Scene, members: Any, pixels: float) -> Names | None:
    """The names along the axis ``members`` is, ``pixels`` long, or ``None`` if it has none."""
    given = _given(members)
    if not given:
        return None
    shown = _placed(members, given)
    font = int(lookup(members, "fLabelFont", 42) or 42)
    size = float(lookup(members, "fLabelSize", 0.035)) * (1.0 if font % 10 == 3 else SHARE)
    room = pixels / len(shown)
    tight = any(int(formula_form(name, size, font, scene.whole, scene.height).width) >= room
                for _, _, name in shown if name)  # fmt: skip
    angle = _turned(int(lookup(members, "fBits", 0) or 0), len(shown), tight)
    return Names(shown, len(given), size, angle)


def _turned(bits: int, count: int, tight: bool) -> float:
    """How names along the bottom are turned: as the axis's bits say, or else as they fit."""
    angle = 90.0 if count > CROWD else -20.0 if tight else 0.0
    return ([angle] + [turned for bit, turned in TURNS if bits & bit])[-1]


def places(names: Names, level: bool, away: float) -> list[tuple[int, str, float, float, int]]:
    """Each name's bin and text, where along the axis and off it it is, and its alignment.

    ``level`` is an axis along the bottom or the top, and ``away`` its ``fLabelOffset`` as a
    share of the pad: that of the frame across the axis.
    """
    off = (APART if names.far else -APART) * away
    if level:
        align = {0.0: 21 if names.far else 23, -20.0: 12}.get(names.angle, 32)
    else:
        align = 12 if names.far else 32
    return [(number, name, along, off, align) for number, along, name in names.shown]
