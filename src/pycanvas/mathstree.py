"""TeX mathematics read into atoms, as ROOT's ``mathtext`` reads it for a ``TMathText``.

A formula is a list of atoms, kerns and at most one fraction bar, and an
atom a nucleus with a superscript and a subscript, each of them a symbol, a
run of plain text or a list again. ``mathtext`` is not TeX: a font command
holds for the one group after it, ``\\over`` splits the whole of the list it
is in, a root's index is what stands between ``\\root`` and ``\\of``, and a
name it does not know is a symbol with no glyph rather than an error. The
reader below takes those turns in the order ROOT takes them, since what a
badly written formula looks like depends on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .mathsnames import FONT_COMMANDS, OPERATORS, Alphabet, Face, Kind, Symbol, symbol

__all__ = ["Atom", "Bar", "Boundary", "Field", "Item", "Kern", "parsed", "split"]

#: The face a formula's symbols are in: an alphabet's, or ``None`` for TeX's own italic.
Family = Face | Alphabet | None


@dataclass
class Atom:
    """A nucleus and its scripts; ``index`` is a root's, and an empty list is none."""

    kind: Kind
    nucleus: Field
    above: Field = field(default_factory=list)
    below: Field = field(default_factory=list)
    index: Field = field(default_factory=list)


@dataclass(frozen=True)
class Kern:
    """A space ``mu`` eighteenths of an em wide, or a step back for a negative one."""

    mu: float


@dataclass(frozen=True)
class Bar:
    """Where a list is split into a numerator and a denominator, ``\\atop``'s with no rule."""

    thickness: float


@dataclass(frozen=True)
class Boundary:
    """The bracket ``\\left`` or ``\\right`` puts at an end of a list, as tall as the list."""

    symbol: Symbol


Item = Atom | Kern | Bar | Boundary
Field = Symbol | str | list[Item]

#: The spaces TeX has a command for, in eighteenths of an em.
KERNS = {"\\!": -3.0, "\\,": 3.0, "\\:": 4.0, "\\;": 5.0, "\\quad": 18.0, "\\qquad": 36.0}
#: The two commands that split a list, and how many rules thick the bar is.
BARS = {"\\over": 1.0, "\\atop": 0.0}
#: One token: ``\\sqrt`` with an index in brackets, a command, an escaped character, or one.
TOKEN = re.compile(r"\\sqrt\[[^\]]+\]?|\\[A-Za-z]+|\\.|.", re.DOTALL)
#: The commands whose argument is text to be set as it is written.
BOXES = ("\\hbox", "\\text")


def _group_end(code: str, at: int) -> int:
    """Where the group whose ``{`` is at ``at`` ends, past its ``}``, escaped braces apart."""
    level, end = 1, at + 1
    while end < len(code) and level > 0:
        if code[end - 1] != "\\":
            level += {"{": 1, "}": -1}.get(code[end], 0)
        end += 1
    return end


def _boxed(code: str, at: int) -> tuple[str, int]:
    """What ``\\hbox`` is given at ``at`` - a group, or one character - and where it ends."""
    if code[at] == "{":
        end = _group_end(code, at)
        return code[at + 1 : end - 1], end
    end = at + (2 if code[at] == "\\" else 1)
    return code[at:end], end


def split(code: str) -> list[str]:
    """``code`` as its tokens, the spaces between them dropped, and a box's text as one."""
    found: list[str] = []
    at, boxed = 0, False
    while at < len(code):
        if code[at] == " ":
            at += 1
            continue
        if boxed:
            token, at = _boxed(code, at)
        else:
            token = TOKEN.match(code, at)[0]  # type: ignore[index]  # it matches any character
            at += len(token)
        boxed = not boxed and token in BOXES
        found.append(token)
    return found


def parsed(code: str) -> list[Item]:
    """The atoms of a whole formula."""
    return _read(split(code), None)


def _read(tokens: list[str], family: Family) -> list[Item]:
    """The atoms of ``tokens``, whose letters are in ``family``."""
    reader = _Reader(family)
    for token in tokens:
        reader.take(token)
    return reader.items


def _kind(nucleus: Field) -> Kind:
    """An atom's class: its symbol's, or an inner one's if it is a fraction."""
    if isinstance(nucleus, Symbol):
        return nucleus.kind
    if not isinstance(nucleus, str) and any(isinstance(item, Bar) for item in nucleus):
        return Kind.INNER
    return Kind.ORD


class _Reader:
    """One list being read, a token at a time."""

    def __init__(self, family: Family) -> None:
        """An empty list, in ``family`` but where a font command says otherwise."""
        self.items: list[Item] = []
        self.default = self.family = family
        self.level = self.brackets = 0
        self.held: list[str] = []
        self.index: list[str] = []
        self.script = ""
        self.root = ""
        self.closing = self.box = False

    @property
    def _outside(self) -> bool:
        """Whether the reading is in no group and between no brackets."""
        return self.level == 0 and self.brackets == 0

    def take(self, token: str) -> None:
        """Read one token: a command for what follows, the end of a group, or part of one."""
        if self._outside and (self._command(token) or self._operator(token)):
            return
        if self._closed(token):
            return
        self._placed(token)
        self.level += token[:1] == "{"
        self.brackets += token == "\\left"
        if self._outside and self.root != "index":
            self.script = self.root = ""
            self.closing = self.box = False
            self.family = self.default

    def _command(self, token: str) -> bool:
        """Whether ``token`` only says how to take the next: as a script, a root, a box."""
        if token[:1] in ("^", "_"):
            # ROOT keeps two flags and looks at the superscript's first
            self.script = "^" if self.script == "^" else token[0]
        elif token == "\\sqrt":
            self.root, self.index = "radicand", []
        elif token.startswith("\\root"):
            self.root = "index"
        elif self.root == "index" and token == "\\of":
            self.root, self.index, self.held = "radicand", self.held, []
        elif token.startswith(BOXES):
            self.box = True
        elif token in FONT_COMMANDS:
            self.family = FONT_COMMANDS[token]
        else:
            return False
        return True

    def _operator(self, token: str) -> bool:
        """Put a big operator in the list, if ``token`` is one: its character, or its word."""
        operator = OPERATORS.get(token)
        if operator is None:
            return False
        nucleus: Field = (
            Symbol(operator.char, Face.STIX, Kind.OP)
            if operator.char
            else _read(split(operator.word), Face.REGULAR)
        )
        self.items.append(Atom(Kind.OP, nucleus))
        return True

    def _closed(self, token: str) -> bool:
        """End a group at its ``}``; whether ``token`` was the ``\\right`` before a bracket."""
        if token[:1] == "}":
            self.level -= 1
            if self._outside:
                self._add(_read(self.held, self.family))
                self.held = []
        elif token == "\\right":
            self.brackets -= 1
            self.closing = self._outside
        return token == "\\right" and self._outside

    def _placed(self, token: str) -> None:
        """Put ``token`` where it goes: in the group being read, or in the list."""
        if self.level > 0 or self.brackets > 0 or self.root == "index":
            self.held.append(token)
        elif self.closing:
            self._bracketed(token)
        elif self.box:
            self._add(token, root=False)
        elif token[:1] not in ("{", "}") and token not in ("\\left", "\\right"):
            self._single(token)

    def _bracketed(self, right: str) -> None:
        """A list between the bracket it began with and ``right``; ROOT's ``.`` is none."""
        left, inner = (self.held or ["."])[0], self.held[1:]
        self.held = []
        self._add([
            Boundary(symbol(left, self.family)), *_read(inner, self.family),
            Boundary(symbol(right, self.family)),
        ])  # fmt: skip

    def _single(self, token: str) -> None:
        """A token by itself: a radicand, a fraction's bar, a space or a symbol."""
        if self.root:
            self._add(_read([token], self.family))
        elif token in BARS:
            self.items.append(Bar(BARS[token]))
        elif token in KERNS:
            self.items.append(Kern(KERNS[token]))
        else:
            self._add(symbol(token, self.family))

    def _add(self, nucleus: Field, root: bool = True) -> None:
        """``nucleus`` as an atom of its own, under a root's sign, or as the last one's script."""
        if self.root == "radicand" and root:
            self.items.append(Atom(Kind.RAD, nucleus, index=_read(self.index, self.family)))
            self.root = ""
        elif self.script:
            self._scripted(nucleus)
        else:
            self.items.append(Atom(_kind(nucleus), nucleus))

    def _scripted(self, script: Field) -> None:
        """Give the last atom ``script`` - or a blank one, where a script comes first."""
        if not self.items:
            self.items.append(Atom(Kind.ORD, []))
        last = self.items[-1]
        if not isinstance(last, Atom):
            return  # on a space or a bar, where ROOT keeps a script it never draws
        if self.script == "^":
            last.above = script
        else:
            last.below = script
        self._accented(last)

    def _accented(self, last: Atom) -> None:
        """Keep an accent on what it was written before: a script goes on the two together."""
        if len(self.items) < 2 or last.above == last.below == []:
            return
        accent = self.items[-2]
        if isinstance(accent, Atom) and accent.kind == Kind.ACC:
            whole = Atom(Kind.ORD, [accent, Atom(last.kind, last.nucleus, index=last.index)],
                         last.above, last.below)  # fmt: skip
            self.items[-2:] = [whole]
