"""A raised or sunken edge laid round a rectangle, as libAfterImage draws a button's.

The edge has a hard part outside the rectangle, its top and left one colour and its bottom and
right another, met at mitred corners; and inside it a soft part, where the same colours fade
into what is there. All of it is worked out a row at a time, on 16-bit levels.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

__all__ = ["Bevel", "bevelled"]

Colour = tuple[int, int, int, int]
Row = Any


class Bevel(NamedTuple):
    """The edge's colours - the light side's and the dark's, and those of the three sorts of
    corner - and how wide its hard and its soft parts are."""

    light: Colour
    dark: Colour
    lightest: Colour
    middle: Colour
    darkest: Colour
    hard: int
    soft: int


def bevelled(fill: Colour, width: int, height: int, bevel: Bevel) -> Any:
    """The levels of a picture of one colour with the edge round it, ``bevel.hard`` wider on
    every side: as they are, for laying on another before anything of them is dropped."""
    hard = bevel.hard
    out = np.empty((height + 2 * hard, width + 2 * hard, 4), np.int64)
    frame = _Frame(bevel, width, height)
    for row, line in enumerate(out):
        line[:] = _level(fill)
        if row < hard:
            frame.ruled(line, row + 1, True)
        elif row >= hard + height:
            frame.ruled(line, hard - (row - hard - height) + 1, False)
        else:
            frame.side(line, row - hard)
    return out


class _Frame:
    """The edge's measures, with the soft part no wider than the rectangle has room for."""

    def __init__(self, bevel: Bevel, width: int, height: int) -> None:
        self.bevel = bevel
        self.left = min(bevel.soft, width)
        self.top = min(bevel.soft, height)
        self.right = min(bevel.soft, width - self.left)
        self.bottom = min(bevel.soft, height - self.top)
        self.height = height
        self.start, self.stop = bevel.hard, bevel.hard + width

    def ruled(self, line: Row, reach: int, top: bool) -> None:
        """A row above or below the rectangle: light then dark, parted at the corner."""
        bevel, wide = self.bevel, len(line)
        part = max(self.stop + bevel.hard - reach, 0) if top else reach
        line[:part] = _level(bevel.light)
        line[reach - 1] = _level(bevel.lightest if top else bevel.middle)
        line[part:] = _level(bevel.dark)
        line[wide - reach] = _level(bevel.middle if top else bevel.darkest)

    def side(self, line: Row, row: int) -> None:
        """A row of the rectangle: its hard ends, and the soft part fading inwards."""
        bevel = self.bevel
        line[: self.start], line[self.stop :] = _level(bevel.light), _level(bevel.dark)
        below = row - (self.height - self.bottom)
        if row < self.top:
            left = self.left - row * self.left // self.top
            right = self.right - (row * self.right // self.top - 1)
            self._sides(line, left, right)
            strength = (bevel.light[3] << 8) // (self.left + 1) * (left + 1)
            self._across(line, left - 1, right - 1, strength,
                         (bevel.lightest, bevel.light, bevel.middle))  # fmt: skip
        elif below >= 0:
            left = below * self.left // self.bottom + 1
            right = below * self.right // self.bottom - 1
            self._sides(line, left, right)
            strength = (bevel.dark[3] << 8) // (self.right + 1) * (right + 1)
            self._across(line, left - 1, right, strength,
                         (bevel.middle, bevel.dark, bevel.darkest))  # fmt: skip
        else:
            self._sides(line, 0, 0)

    def _sides(self, line: Row, left: int, right: int) -> None:
        """The two sides' colours, stronger the nearer the edge."""
        bevel = self.bevel
        rise = (bevel.light[3] << 8) // (self.left + 1)
        first = min(len(line), self.start + self.left - left)
        for nth, at in enumerate(range(first - 1, self.start - 1, -1)):
            line[at] = _mixed(line[at], bevel.light, rise * (left + 1 + nth))
        rise = (bevel.dark[3] << 8) // (self.right + 1)
        first = max(self.start, self.stop + right - self.right)
        for nth, at in enumerate(range(first + 1, self.stop)):
            line[at] = _mixed(line[at], bevel.dark, rise * (right + 1 + nth))

    def _across(self, line: Row, left: int, right: int, strength: int,
                colours: tuple[Colour, Colour, Colour]) -> None:  # fmt: skip
        """The soft part's own line, along the top or the bottom, between its corners. The
        library takes a corner's colour for a level as it is, so a corner is all but black."""
        first = self.start + self.left - left
        last = min(self.stop + right - self.right, len(line))
        line[first - 1] = _blended(line[first - 1], np.array(colours[0]), strength)
        if last < len(line):
            line[last] = _blended(line[last], np.array(colours[2]), strength)
        line[first:last] = _mixed(line[first:last], colours[1], strength)


def _level(colour: Colour) -> Any:
    return np.array(colour, np.int64) << 8


def _mixed(under: Any, colour: Colour, strength: int) -> Any:
    return _blended(under, _level(colour), strength)


def _blended(under: Any, level: Any, strength: int) -> Any:
    share = strength >> 8
    return (under * (255 - share) + level * share) >> 8
