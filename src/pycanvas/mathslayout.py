"""TeX's rules for setting a formula, as ROOT's ``mathtext`` follows them for a ``TMathText``.

Appendix G of *The TeXbook* says where everything goes: how far a script is
raised, how tall a bracket must be, how far a fraction's halves stand from
its bar. Every atom becomes a box - the rectangle its ink is in, how far it
moves on what follows, and how far its top leans past that - and a list is
its atoms' boxes side by side, spaced by their classes. The numbers are
``mathtext``'s own, in ems, and so are its departures from TeX: no display
style, since ``TMathText`` never asks for one, a root sign in whichever
face has its style's number, and a bar as thick as the size it is drawn at.

Positions are in the unit of the size asked for, ``y`` upwards from the
formula's baseline, with no pixel anywhere.
"""

from __future__ import annotations

import math
from functools import reduce
from itertools import pairwise
from typing import NamedTuple

from . import fonts
from .mathsnames import Face, Kind, Symbol, symbol
from .mathstree import Atom, Bar, Boundary, Field, Item, Kern, parsed

__all__ = ["EMPTY", "Box", "Glyph", "Laid", "Rule", "laid_out"]

#: The styles, each the number ``mathtext`` gives it; an odd one is cramped.
SCRIPT_SCRIPT, TEXT = 2, 6
#: How big each style is, from the cramped script's script up.
SIZES = (0.55, 0.55, 0.7, 0.7, 1.0, 1.0)

#: How high the middle of a formula - a fraction's bar, a minus - is over its baseline.
AXIS = 0.253
#: How thick a rule is.
RULE = 0.049
#: How much of what it encloses a bracket must cover, over and under the axis together.
DELIMITED = 0.002 * 901.0
#: How tall a fraction's brackets are at the least.
FRACTION_BRACKET = 1.01
#: How far up a numerator goes over a bar and with none, and how far down a denominator.
NUMERATOR, STACKED, DENOMINATOR = 0.404, 0.454, 0.355
#: How far up a superscript goes, and in a cramped style; how far down a subscript, alone
#: and under a superscript.
SUPERSCRIPT, CRAMPED, SUBSCRIPT, SUBSCRIPT_BOTH = 0.363, 0.289, 0.150, 0.269
#: How far over a tall nucleus's top a superscript's baseline may fall short, and how far
#: under its bottom a subscript's must be.
SUP_DROP, SUB_DROP = 0.386, 0.050

#: The space between two classes, in TeX's table: 1 thin, 2 medium and 3 thick, a letter for
#: one a script leaves out, and ``x`` for a pair that cannot be.
SPACING = ("01bc000a", "11xc000a", "bbxxbxxb", "ccx0bxxb", "00x00000", "01bc000a", "aaxaaaaa",
           "a1bca0aa")  # fmt: skip
#: The thin, medium and thick space in eighteenths of an em.
SPACES = {"1": 3.0, "a": 3.0, "b": 4.0, "c": 5.0}

#: The faces a bracket is looked for in, each with a bigger one, for an upright one and a bold.
BIGGER = {
    False: (Face.STIX, Face.SIZE_1, Face.SIZE_2, Face.SIZE_3, Face.SIZE_4),
    True: (Face.STIX_BOLD, Face.SIZE_1_BOLD, Face.SIZE_2_BOLD, Face.SIZE_3_BOLD,
           Face.SIZE_4_BOLD),
}  # fmt: skip

#: The pieces a bracket too tall for every face is built of: top, middle, bottom, and what
#: is repeated between them.
PIECES = {
    "(": ("⎛", "", "⎝", "⎜"), ")": ("⎞", "", "⎠", "⎟"),
    "[": ("⎡", "", "⎣", "⎢"), "]": ("⎤", "", "⎦", "⎥"),
    "{": ("⎧", "⎨", "⎩", "⎪"), "}": ("⎫", "⎬", "⎭", "⎪"),
    "|": ("|", "", "|", "|"),
}  # fmt: skip


class Box(NamedTuple):
    """The rectangle a piece's ink is in, its advance, and how far it leans past that."""

    left: float = 0.0
    bottom: float = 0.0
    right: float = 0.0
    top: float = 0.0
    advance: float = 0.0
    lean: float = 0.0

    @property
    def height(self) -> float:
        """From the bottom of the ink to its top."""
        return self.top - self.bottom

    @property
    def centre(self) -> float:
        """The middle of the ink, across."""
        return 0.5 * (self.left + self.right)

    @property
    def middle(self) -> float:
        """The middle of the ink, up."""
        return 0.5 * (self.bottom + self.top)

    def moved(self, x: float, y: float) -> Box:
        """The box with its origin at ``(x, y)``, its advance counted from the old one."""
        return Box(self.left + x, self.bottom + y, self.right + x, self.top + y,
                   self.advance + x, self.lean)  # fmt: skip

    def merged(self, other: Box) -> Box:
        """The box round both; the one that reaches further right says how far it leans."""
        further = other if other.right > self.right else self
        advance = max(self.right + self.advance, other.right + other.advance) - further.right
        return Box(min(self.left, other.left), min(self.bottom, other.bottom), further.right,
                   max(self.top, other.top), advance, further.lean)  # fmt: skip


class Glyph(NamedTuple):
    """One character to draw: where its origin is, its face and its size."""

    x: float
    y: float
    char: str
    font: int
    size: float

    def moved(self, x: float, y: float) -> Glyph:
        """The glyph ``x`` and ``y`` further on."""
        return self._replace(x=self.x + x, y=self.y + y)


class Rule(NamedTuple):
    """A filled rectangle to draw: a fraction's bar, or a root's."""

    left: float
    bottom: float
    right: float
    top: float

    def moved(self, x: float, y: float) -> Rule:
        """The rule ``x`` and ``y`` further on."""
        return Rule(self.left + x, self.bottom + y, self.right + x, self.top + y)


class Laid(NamedTuple):
    """A piece laid out: its box and what it draws, about its own origin."""

    box: Box
    marks: tuple[Glyph | Rule, ...] = ()

    def moved(self, x: float, y: float) -> Laid:
        """The piece with its origin at ``(x, y)``."""
        return Laid(self.box.moved(x, y), tuple(mark.moved(x, y) for mark in self.marks))


#: A list's pieces, how far on it goes, and the class of the last of them.
Row = tuple[list[Laid], float, int]

#: A piece that is not there.
EMPTY = Laid(Box())


def _joined(parts: list[Laid]) -> Laid:
    """The pieces as one, in the order they are drawn; none is an empty one."""
    if not parts:
        return EMPTY
    box = reduce(Box.merged, (part.box for part in parts))
    return Laid(box, tuple(mark for part in parts for mark in part.marks))


def _ruled(left: float, bottom: float, right: float, top: float) -> Laid:
    """A filled rectangle as a piece."""
    return Laid(Box(left, bottom, right, top), (Rule(left, bottom, right, top),))


def _cramped(style: int) -> int:
    """The style itself, cramped: what is under a root, and every denominator and subscript."""
    return style - (style % 2 == 0)


def _script(style: int) -> int:
    """The style of a superscript, or a numerator, on something in ``style``."""
    return max(style - 2, 2 - style % 2)


def _glyph(char: str, font: int, size: float) -> Laid:
    """One character as a piece, with the lean ``mathtext`` gives one wider than its advance."""
    left, bottom, right, top, advance = fonts.metrics(char, font)
    lean = max(0.0, right + max(0.0, left) - advance) if right > advance else 0.0
    box = Box(*(size * edge for edge in (left, bottom, right, top, advance, lean)))
    return Laid(box, (Glyph(0.0, 0.0, char, font, size),))


def _stacked(laid: list[Laid]) -> Laid:
    """Pieces of a bracket one on another, the first with its origin on the baseline."""
    heights = [0.0]
    for under, over in pairwise(laid):
        heights.append(heights[-1] + under.box.top - over.box.bottom)
    return _joined([one.moved(0.0, up) for one, up in zip(laid, heights, strict=True)])


def _built(char: str, size: float, tall: float) -> Laid:
    """A bracket built of its pieces, as many repeated as make it ``tall``."""
    face = Face.STIX if char == "|" else Face.SIZE_1
    top, middle, bottom, repeat = (
        _glyph(piece, face.font, size) if piece else None for piece in PIECES[char]
    )
    assert top and bottom and repeat
    ends = sum(piece.box.height for piece in (top, middle, bottom) if piece)
    many = max(0, math.ceil((tall - ends) / repeat.box.height))
    if middle is None:
        return _stacked([bottom, *[repeat] * many, top])
    half = [repeat] * ((many + 1) // 2)
    return _stacked([bottom, *half, middle, *half, top])


def _apart(over: Box, under: Box, rule: float, size: float) -> tuple[float, float]:
    """How far a numerator goes up and a denominator down, to be clear of the bar or each other."""
    up, down = (NUMERATOR if rule > 0 else STACKED) * size, DENOMINATOR * size
    if rule > 0:
        axis = AXIS * size
        up = max(up, axis + 1.5 * rule - over.bottom)
        down = max(down, under.top + 1.5 * rule - axis)
        return up, down
    short = 3.0 * RULE * size - (up + over.bottom - under.top + down)
    more = 0.5 * max(0.0, short)
    return up + more, down + more


def _bar_at(items: list[Item]) -> int | None:
    """Where a list's first fraction bar is, if it has one."""
    return next((at for at, item in enumerate(items) if isinstance(item, Bar)), None)


def _spacing(left: int | None, right: int, style: int) -> float:
    """The space between atoms of two classes, in ems of the formula's own size."""
    if not left or not right:
        return 0.0
    place = [(kind if kind <= Kind.INNER else Kind.ORD) - 1 for kind in (left, right)]
    space = SPACING[place[0]][place[1]]
    if space.isalpha() and style < TEXT - 1:
        return 0.0
    return SPACES.get(space, 0.0) / 18.0


#: Where Unicode keeps Chinese, Japanese and Korean, their punctuation and full-width letters.
EASTERN = (
    ("\u2e80", "\ua4cf"), ("\ua700", "\ua71f"), ("\uac00", "\ud7af"), ("\uf900", "\ufaff"),
    ("\ufe10", "\ufe1f"), ("\ufe30", "\ufe4f"), ("\uff00", "\uffef"),
    ("\U00020000", "\U0002a6df"), ("\U0002a700", "\U0002b73f"), ("\U0002f800", "\U0002fa1f"),
)  # fmt: skip

#: The classes a binary operator is no operator after: ``=-1`` has a sign in it. ``None`` is
#: the beginning of a list.
UNARY = (None, Kind.BIN, Kind.OP, Kind.REL, Kind.OPEN, Kind.PUNCT)


def _classes(before: int | None, kind: int) -> tuple[int | None, int]:
    """Two neighbours' classes, a binary operator with nothing to join made an ordinary one."""
    if kind == Kind.BIN and before in UNARY:
        return before, Kind.ORD
    if before == Kind.BIN and kind in (Kind.REL, Kind.CLOSE, Kind.PUNCT):
        return Kind.ORD, kind
    return before, kind


def _accent(item: Item) -> bool:
    """Whether an item is drawn over or through the one after it."""
    return isinstance(item, Atom) and (item.kind == Kind.ACC or _combining(item.nucleus))


def _combining(nucleus: Field) -> bool:
    """Whether an atom is a character Unicode combines with another, such as ``\\not``."""
    return isinstance(nucleus, Symbol) and (
        "̀" <= nucleus.char <= "ͯ" or "⃐" <= nucleus.char <= "⃿" or "︠" <= nucleus.char <= "︯"
    )


def _text_font(char: str) -> int:
    """The font a character of plain text is in: Helvetica, or 29x for Cyrillic and Chinese."""
    if "\u0400" <= char <= "\u052f" or any(first <= char <= last for first, last in EASTERN):
        return 292
    return Face.REGULAR.font


def laid_out(code: str, size: float) -> Laid:
    """A whole formula, ``size`` big, from its baseline's left."""
    return Layout(size).field(parsed(code), TEXT)


class Layout:
    """One formula being laid out; its spaces are all of ``size``, whatever style they are in."""

    def __init__(self, size: float) -> None:
        """A layout of text ``size`` big."""
        self.size = size

    def sized(self, style: int) -> float:
        """How big ``style`` is."""
        return SIZES[style - 1] * self.size

    def x_height(self, style: int) -> float:
        """How tall an italic ``x`` is in ``style``."""
        return _glyph("x", Face.ITALIC.font, self.sized(style)).box.top

    def field(self, what: Field, style: int) -> Laid:
        """A nucleus, a script or a whole formula: a symbol, some text, or a list."""
        if isinstance(what, Symbol):
            return _glyph(what.char, what.face.font, self.sized(style))
        if isinstance(what, str):
            return self._text(what, self.sized(style))
        if not what:
            return EMPTY
        if isinstance(what[0], Boundary) and isinstance(what[-1], Boundary):
            return self._bracketed(what[0].symbol, what[1:-1], what[-1].symbol, style)
        return _joined(self._inside(what, style, None)[0])

    def _text(self, text: str, size: float) -> Laid:
        """A run of text, upright, each character its advance on from the last."""
        pen, parts = 0.0, []
        for char in text:
            one = _glyph(char, _text_font(char), size)
            parts.append(one.moved(pen, 0.0))
            pen += one.box.advance
        return _joined(parts)

    def _gap(self, left: int | None, right: int, style: int) -> float:
        """The space between atoms of two classes."""
        return _spacing(left, right, style) * self.size

    # -- lists -----------------------------------------------------------------------------

    def _inside(self, items: list[Item], style: int, before: int | None) -> Row:
        """What a list without its brackets is: a fraction, or atoms in a row.

        ``before`` is the class of the bracket it comes after, or ``None``
        where it begins a list of its own.
        """
        at = _bar_at(items)
        if at is None:
            return self._row(items, style, before)
        return (*self._fraction(items, at, style), before or Kind.UNKNOWN)

    def _row(self, items: list[Item], style: int, before: int | None) -> Row:
        """Atoms side by side: their pieces, where the last one ends, and its class."""
        parts: list[Laid] = []
        pen, accented = 0.0, False
        for item, after in zip(items, [*items[1:], None], strict=True):
            if isinstance(item, Kern):
                pen += item.mu / 18.0 * self.size
            elif isinstance(item, Atom) and _accent(item) and isinstance(after, Atom):
                gap = self._gap(before, item.kind, style)
                parts.append(self._over(item, after, style).moved(pen + gap, 0.0))
                accented = True
            elif isinstance(item, Atom):
                current = _cramped(style) if accented else style
                one, before = self._beside(item, before, current)
                parts.append(one.moved(pen, 0.0))
                pen, accented = pen + one.box.advance, False
            before = before or Kind.UNKNOWN  # what comes next does not begin the list
        return parts, pen, before or Kind.UNKNOWN

    def _beside(self, item: Atom, before: int | None, style: int) -> tuple[Laid, int]:
        """An atom with the space it stands from one of class ``before``, and its own class."""
        before, kind = _classes(before, item.kind)
        return self.atom(item, style).moved(self._gap(before, kind, style), 0.0), kind

    def _over(self, accent: Atom, base: Atom, style: int) -> Laid:
        """An accent centred on the atom after it, raised as far as that is taller than an x."""
        mark, under = self.atom(accent, style), self.atom(base, style).box
        across = under.centre + 0.5 * under.lean - mark.box.centre
        up = max(0.0, under.top - self.x_height(style)) if accent.kind == Kind.ACC else 0.0
        return mark.moved(across, up)

    def _bracketed(self, left: Symbol, items: list[Item], right: Symbol, style: int) -> Laid:
        """A list between brackets as tall as it is, each centred on the axis."""
        size = self.sized(style)
        axis, ink = AXIS * size, self.field(items, style).box
        tall = max(ink.top - axis, axis - ink.bottom) * DELIMITED
        if _bar_at(items) is not None:
            tall = max(tall, FRACTION_BRACKET * size)
        opening, closing = self._tall(left, style, tall), self._tall(right, style, tall)
        parts, wide, last = self._inside(items, style, left.kind)
        before, kind = _classes(last, right.kind)
        pen = opening.box.advance
        end = pen + wide + self._gap(before, kind, style)
        return _joined([
            opening.moved(0.0, axis - opening.box.middle),
            *(part.moved(pen, 0.0) for part in parts),
            closing.moved(end, axis - closing.box.middle),
        ])  # fmt: skip

    def _tall(self, sign: Symbol, style: int, tall: float) -> Laid:
        """A bracket or root sign at least ``tall``: the first face's that is, or one built up.

        ``.`` is no bracket. One with no pieces to build it of stays as it is.
        """
        if sign.char == ".":
            return EMPTY
        size = self.sized(style)
        for face in (sign.face, *BIGGER[sign.face.bold]):
            one = _glyph(sign.char, face.font, size)
            if one.box.height >= tall:
                return one
        if sign.char in PIECES:
            return _built(sign.char, size, tall)
        return _glyph(sign.char, sign.face.font, size)

    def _fraction(self, items: list[Item], at: int, style: int) -> tuple[list[Laid], float]:
        """A list split at its bar: the denominator, the rule if there is one, the numerator."""
        size, bar = self.sized(style), items[at]
        assert isinstance(bar, Bar)
        rule = bar.thickness * RULE * size
        over = self.field(items[:at], _script(style))
        under = self.field(items[at + 1 :], _cramped(_script(style)))
        up, down = _apart(over.box, under.box, rule, size)
        further = over.box.centre - under.box.centre
        across, beneath = max(0.0, -further), max(0.0, further)
        parts = [under.moved(beneath, -down)]
        if rule > 0:
            left, right = min(over.box.left, under.box.left), max(over.box.right, under.box.right)
            parts.append(_ruled(0.0, 0.0, right - left, rule).moved(left, AXIS * size - 0.5 * rule))
        parts.append(over.moved(across, up))
        wide = max(across + over.box.left + over.box.right,
                   beneath + under.box.left + under.box.right)  # fmt: skip
        return parts, wide

    # -- atoms -----------------------------------------------------------------------------

    def atom(self, atom: Atom, style: int) -> Laid:
        """An atom: its nucleus - a root, a big operator or anything else - and its scripts."""
        lift = 0.0
        if atom.kind == Kind.RAD:
            parts, nucleus, pen = self._root(atom, style)
        elif atom.kind == Kind.OP and isinstance(atom.nucleus, Symbol):
            one = _glyph(atom.nucleus.char, Face.STIX.font, self.sized(style))
            lift = AXIS * self.sized(style) - one.box.middle
            parts, nucleus, pen = [one.moved(0.0, lift)], one.box, one.box.advance
        else:
            one = self.field(atom.nucleus, style)
            parts, nucleus, pen = [one], one.box, one.box.advance
        for script, at, up in self._scripts(atom, nucleus, style):
            parts.append(script.moved(pen + at, lift + up))
        return _joined(parts)

    def _root(self, atom: Atom, style: int) -> tuple[list[Laid], Box, float]:
        """A root: its index, its sign, its bar and what is under it; its box and its advance.

        The sign hangs from the bar, clear of what is under it by a rule and a
        quarter, or by more where the sign is taller than that needs.
        """
        size = self.sized(style)
        rule = RULE * size
        under = self.field(atom.nucleus, _cramped(style))
        sign, clear = self._sign(under.box, rule, style)
        parts, pen = [], 0.0
        up, wide = under.box.top + clear, under.box.advance
        if atom.index != []:
            small = self.field(atom.index, SCRIPT_SCRIPT)
            beside = self.field(atom.index, _cramped(style)).box
            tall = max(beside.top, up + 2.0 * rule) + min(beside.bottom, under.box.bottom)
            parts = [small.moved(5.0 / 18.0 * size, 0.6 * tall)]
            pen = small.box.advance - 5.0 / 18.0 * size
        parts.append(sign.moved(pen, up - sign.box.top + rule))
        pen += sign.box.advance
        parts += [
            _ruled(-1.5 * rule, -0.5 * rule, wide, 0.5 * rule).moved(pen, up),
            Laid(Box(0.0, -2.0 * rule, wide, rule)).moved(pen, up),
            under.moved(pen, 0.0),
        ]
        box = _joined(parts).box
        return parts, box if atom.index != [] else Box().merged(box), pen + wide

    def _sign(self, under: Box, rule: float, style: int) -> tuple[Laid, float]:
        """The sign over ``under``, and how far over it the middle of the bar is."""
        clear = 1.25 * rule
        sign = self._tall(symbol("\\surd", Face(style)), style, under.height + clear + rule)
        spare = sign.box.height - rule - under.height
        return sign, 0.5 * (clear + spare) if spare > clear else clear

    def _scripts(self, atom: Atom, nucleus: Box, style: int) -> list[tuple[Laid, float, float]]:
        """An atom's scripts, each with how far on from its nucleus it is, and how far up."""
        if atom.above == []:
            return self._subscript(atom, nucleus, style) if atom.below != [] else []
        high, size = _script(style), self.sized(style)
        above, x_height = self.field(atom.above, high), self.x_height(high)
        up = max(
            nucleus.top - SUP_DROP * self.sized(high),
            (CRAMPED if style % 2 else SUPERSCRIPT) * size,
            0.2 * x_height - above.box.bottom,
        )
        if atom.below == []:
            return [(above, nucleus.lean, up)]
        low = _cramped(high)
        below = self.field(atom.below, low)
        down = max(SUB_DROP * self.sized(low) - nucleus.bottom, SUBSCRIPT_BOTH * size)
        gap = 4.0 * RULE * size
        if up + above.box.bottom - below.box.top + down < gap:
            down = gap + below.box.top - above.box.bottom - up
            more = max(0.0, 0.8 * x_height - up - above.box.bottom)
            up, down = up + more, down - more
        return [(above, nucleus.lean, up), (below, 0.0, -down)]

    def _subscript(self, atom: Atom, nucleus: Box, style: int) -> list[tuple[Laid, float, float]]:
        """A subscript with no superscript over it, which need not go as far down."""
        low = _cramped(_script(style))
        below = self.field(atom.below, low)
        down = max(
            SUB_DROP * self.sized(low) - nucleus.bottom,
            SUBSCRIPT * self.sized(style),
            below.box.top - 0.8 * self.x_height(low),
        )
        return [(below, 0.0, -down)]
