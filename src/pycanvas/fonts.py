"""ROOT's fonts: which face each ``fTextFont`` is, how big, and how wide a string is in it.

ROOT draws text in a picture with FreeType, from fonts it ships: font 4x is
TeX Gyre Heros, a Helvetica, 1x, 2x, 3x and 13x the FreeSerif Times, 8x to
11x FreeMono's Courier, 12x and 15x Symbol, whose Greek letters sit
where the Latin ones would, 16x to 28x STIX in all its sizes, and 29x a
face of Chinese and Japanese. Those exact faces are shipped with this
engine in its ``faces`` directory, because a picture's pixels are compared
with pictures drawn from these outlines: no face a machine happens to
have installed - Arial for TeX Gyre Heros on macOS, another cut of STIX, a
Symbol of twice the width - keeps both the same advances and the same
curves. :func:`face` takes the shipped one; where the kit has been stripped
out of an installation it falls to the first installed of a list of faces
with the same widths - TeX Gyre Heros, Nimbus Sans, Helvetica, Arial,
Liberation Sans, then matplotlib's own DejaVu Sans, which is always there
and a little wider - and Symbol becomes matplotlib's STIX, its Greek
written as Unicode. Only TrueType and OpenType files are taken (``.ttf``,
``.ttc`` and ``.otf``), which every matplotlib writes into a PDF.

A size is ROOT's too. A text size is a fraction of the pad's shorter side
in pixels (or, for a font of precision 3, pixels); FreeType is given
``int(size * 0.93376068 + 0.5)`` pixels to the em - ``TTF::SetTextSize``'s
scale - when a string is measured, and 0.985 of that size when
``TASImage`` draws it, so text is drawn a little smaller than it was laid
out for, as ROOT's is. A string is measured as ``TTF::LayoutGlyphs``
measures it: unhinted advances, kerning, and the box round the glyphs in
whole pixels.
"""

from __future__ import annotations

import functools
import unicodedata
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .reach import reach

__all__ = ["Extent", "FACES", "KIT", "Place", "TTF_FILES", "add_ttf", "draw_em", "extent", "face",
           "face_file", "flags", "kit_face", "known", "measure_em", "metrics", "outline",
           "places", "properties"]  # fmt: skip

#: FreeType's scale in ``TTF::SetTextSize``: a size's pixels to an em's.
TTF_SCALE = 0.93376068
#: How much smaller ``TASImage::DrawText`` draws text than it is measured.
DRAW_SCALE = 0.985

#: Faces with Helvetica's widths, the first installed of which is ROOT's 4x.
SANS = (
    "TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial",
    "Liberation Sans", "FreeSans", "DejaVu Sans",
)  # fmt: skip
#: Faces with Times's widths, for ROOT's FreeSerif.
SERIF = (
    "FreeSerif", "TeX Gyre Termes", "Nimbus Roman", "Nimbus Roman No9 L", "Times New Roman",
    "Times", "Liberation Serif", "DejaVu Serif",
)  # fmt: skip
#: Faces with Courier's widths, for ROOT's FreeMono.
MONO = (
    "FreeMono", "TeX Gyre Cursor", "Nimbus Mono PS", "Nimbus Mono L", "Courier New",
    "Liberation Mono", "Courier", "DejaVu Sans Mono",
)  # fmt: skip
#: The faces ROOT's Symbol font is drawn in: a Symbol of Adobe's widths if one is
#: installed, else matplotlib's own STIX, its Greek a Times's.
SYMBOL = ("Symbol", "Standard Symbols PS", "STIXGeneral")
#: The faces of Chinese, Japanese and Korean, for ROOT's 29x, Droid Sans Fallback.
CJK = (
    "Droid Sans Fallback", "Arial Unicode MS", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
    "Hiragino Sans GB", "AppleGothic", "DejaVu Sans",
)  # fmt: skip
#: Each ``fTextFont // 10``: the faces it may be, and whether italic and bold.
FONTS: dict[int, tuple[tuple[str, ...], bool, bool]] = {
    0: (SANS, False, True),
    1: (SERIF, True, False),
    2: (SERIF, False, True),
    3: (SERIF, True, True),
    4: (SANS, False, False),
    5: (SANS, True, False),
    6: (SANS, False, True),
    7: (SANS, True, True),
    8: (MONO, False, False),
    9: (MONO, True, False),
    10: (MONO, False, True),
    11: (MONO, True, True),
    12: (SYMBOL, False, False),
    13: (SERIF, False, False),
    14: (SANS, False, False),
    15: (SYMBOL, True, False),
    **{
        16 + at: ((family,), italic, bold)
        for at, (family, italic, bold) in enumerate((
            ("STIXGeneral", False, False), ("STIXGeneral", True, False),
            ("STIXGeneral", False, True), ("STIXGeneral", True, True),
            ("STIXSizeOneSym", False, False), ("STIXSizeOneSym", False, True),
            ("STIXSizeTwoSym", False, False), ("STIXSizeTwoSym", False, True),
            ("STIXSizeThreeSym", False, False), ("STIXSizeThreeSym", False, True),
            ("STIXSizeFourSym", False, False), ("STIXSizeFourSym", False, True),
            ("STIXSizeFiveSym", False, False),
        ))
    },
    29: (CJK, False, False),
}  # fmt: skip
#: The files a face may be read from: TrueType and OpenType, which every matplotlib embeds in a PDF.
TRUETYPE = (".ttf", ".ttc", ".otf")
#: The face each font id is drawn from when this engine's kit is installed: the files
#: ``TTF::SetTextFont``'s table names, whose outlines and advances are what a picture's
#: text is compared with, pixel for pixel.
KIT: dict[int, str] = {
    0: "FreeSansBold.otf", 1: "FreeSerifItalic.otf", 2: "FreeSerifBold.otf",
    3: "FreeSerifBoldItalic.otf", 4: "texgyreheros-regular.otf",
    5: "texgyreheros-italic.otf", 6: "texgyreheros-bold.otf",
    7: "texgyreheros-bolditalic.otf", 8: "FreeMono.otf", 9: "FreeMonoOblique.otf",
    10: "FreeMonoBold.otf", 11: "FreeMonoBoldOblique.otf", 12: "symbol.ttf",
    13: "FreeSerif.otf", 14: "wingding.ttf", 15: "symbol.ttf",
    16: "STIXGeneral.otf", 17: "STIXGeneralItalic.otf", 18: "STIXGeneralBol.otf",
    19: "STIXGeneralBolIta.otf", 20: "STIXSiz1Sym.otf", 21: "STIXSiz1SymBol.otf",
    22: "STIXSiz2Sym.otf", 23: "STIXSiz2SymBol.otf", 24: "STIXSiz3Sym.otf",
    25: "STIXSiz3SymBol.otf", 26: "STIXSiz4Sym.otf", 27: "STIXSiz4SymBol.otf",
    28: "STIXSiz5Sym.otf", 29: "DroidSansFallback.ttf",
}  # fmt: skip
#: Where the kit's faces are: this package's own ``faces`` directory.
FACES = Path(__file__).with_name("faces")
#: The TrueType file a font id is drawn from, by ``fTextFont // 10``: what
#: ``TWebCanvas::AddFont`` loaded, which ROOT draws like a font of its own. A registered id
#: takes the file it was given rather than the faces :data:`FONTS` would look for.
TTF_FILES: dict[int, str] = {}
#: The weights at and above which a face is bold, as matplotlib numbers them.
BOLD = 600


class Extent(NamedTuple):
    """A string laid out as ``TTF::LayoutGlyphs`` lays it out, in pixels.

    ``width`` is ``TTF::GetTextExtent``'s - the right of the glyphs' box, and
    the width of any blanks after them - and ``ascent`` and ``descent`` the
    box's top above the baseline and bottom below it. ``advance`` and
    ``top`` are ``fgWidth`` and ``fgAscent``, the pen's advance and the
    highest glyph's bearing, in FreeType's 64ths of a pixel, which is what
    ``TASImage`` aligns a string by.
    """

    width: int
    ascent: int
    descent: int
    advance: int
    top: int


def _weight(entry: Any) -> int:
    """A face's weight as a number, matplotlib's names for it read as bold or regular."""
    weight = entry.weight
    if isinstance(weight, str):
        return BOLD if "bold" in weight.lower() or weight.lower() == "heavy" else 400
    return int(weight)


def _matches(entry: Any, family: str, italic: bool, bold: bool) -> bool:
    """Whether a face matplotlib found is ``family`` in the style asked for.

    A collection (``.ttc``) is read by its first face, its regular one, so
    it stands only for that.
    """
    suffix = Path(entry.fname).suffix.lower()
    return (
        entry.name == family
        and (entry.style != "normal") == italic
        and (_weight(entry) >= BOLD) == bold
        and suffix in TRUETYPE
        and (suffix != ".ttc" or not (italic or bold))
    )


def add_ttf(code: int, path: str) -> None:
    """Draw the font ``code`` from ``path``: a ``.ttf`` a script loaded, as ROOT's TTF does.

    ROOT gives a loaded font an id of its own above the built-in ones, and draws every
    ``fTextFont`` of that id from the file; ``face`` finds it here by the id's tens digit.
    """
    TTF_FILES[int(code) // 10] = str(path)
    face.cache_clear()
    face_of.cache_clear()  # a string already laid out in the font it replaced


def kit_face(code: int) -> str | None:
    """The shipped face of ``fTextFont`` ``code``, or ``None`` where the kit has none.

    A kit that an installation has stripped of its faces falls back to what is installed,
    as :func:`face` does; the check is on the file, not the id, so a half-stripped kit
    draws what it still has from the kit and the rest from installed faces.
    """
    name = KIT.get(int(code) // 10)
    path = FACES / name if name is not None else None
    return str(path) if path is not None and path.is_file() else None


@functools.cache
def face(code: int) -> str:
    """The file ``fTextFont`` ``code`` is drawn from: the kit's face, or the first of its
    faces installed.

    The kit's face is taken first, whose outlines are what a picture is compared with; a
    face with no file of the style asked for falls to the next; when none has one,
    matplotlib's own nearest DejaVu is taken.
    """
    from matplotlib import font_manager

    registered = TTF_FILES.get(int(code) // 10)
    if registered is not None:
        return registered
    shipped = kit_face(code)
    if shipped is not None:
        return shipped
    faces, italic, bold = FONTS.get(int(code) // 10, FONTS[4])
    entries = font_manager.fontManager.ttflist
    for family in faces:
        found: list[str] = sorted(
            entry.fname for entry in entries if _matches(entry, family, italic, bold)
        )
        if found:
            return found[0]
    prop = font_manager.FontProperties(
        family="DejaVu Sans",
        style="italic" if italic else "normal",
        weight="bold" if bold else "normal",
    )
    return str(font_manager.findfont(prop))


#: Where a Symbol character its face has not is looked for: the kit's STIX faces, and its
#: face of the pieces of big brackets.
SYMBOL_FALLBACKS = {"STIXGeneral": "STIXGeneral.otf", "STIXSizeOneSym": "STIXSiz1Sym.otf"}


@functools.cache
def _fallback(family: str) -> str:
    """The kit's file for ``family``, or the file matplotlib finds for it, looked for once."""
    from matplotlib import font_manager

    name = SYMBOL_FALLBACKS.get(family)
    if name is not None and (FACES / name).is_file():
        return str(FACES / name)
    return str(font_manager.findfont(font_manager.FontProperties(family=family)))


def _has(path: str, text: str) -> bool:
    """Whether the face in ``path`` has a glyph for every character of ``text``."""
    font = face_file(path)
    return all(font.get_char_index(ord(char)) for char in text)


@functools.lru_cache(maxsize=4096)
def face_of(code: int, text: str) -> str:
    """The file ``text`` in ``fTextFont`` ``code`` is drawn from.

    A Symbol character the installed Symbol has no glyph for is drawn from
    the first of matplotlib's STIX faces that has it.
    """
    own = face(code)
    if int(code) // 10 not in (12, 15) or not text or _has(own, text):
        return own
    return next((path for path in map(_fallback, SYMBOL_FALLBACKS) if _has(path, text)), own)


@functools.lru_cache(maxsize=4096)
def known(code: int, text: str) -> str:
    """``text`` without the characters its face has no glyph for, which ROOT leaves out.

    matplotlib draws a box in the place of each.
    """
    font = face_file(face_of(code, text))
    return "".join(char for char in text if font.get_char_index(ord(char)))


def properties(code: int, text: str = "") -> Any:
    """The ``FontProperties`` matplotlib draws ``text`` in ``fTextFont`` ``code`` with."""
    from matplotlib.font_manager import FontProperties

    return FontProperties(fname=face_of(code, text))


def measure_em(pixels: float) -> int:
    """The em FreeType is given for text ``pixels`` big, as ``TTF::SetTextSize`` rounds it."""
    scaled = np.float32(pixels) * np.float32(TTF_SCALE) + np.float32(0.5)
    return int(scaled)


def draw_em(pixels: float) -> int:
    """The em ``TASImage::DrawText`` draws text ``pixels`` big at: 0.985 of it, measured."""
    return measure_em(float(np.float32(pixels) * np.float32(DRAW_SCALE)))


class Metrics(NamedTuple):
    """A glyph's box in ems, as its font has it: no hinting, and no size chosen yet."""

    left: float
    bottom: float
    right: float
    top: float
    advance: float


#: How far right of its origin, in ems, an accent that a face installed in place of the kit's
#: STIX draws left of where ROOT's own release of it has it: upright and italic, and bold.
#: The kit's own faces need no such move; these are for the cuts matplotlib ships, whose
#: accents were moved after the release ROOT carries.
ASIDE = {16: 0.48, 17: 0.48, 18: 0.51, 19: 0.51}


def _aside(char: str, code: int, path: str) -> float:
    """How far ``char`` is moved to be where ROOT's own release of its face has it.

    Only a face standing in for the kit's is moved: the kit's own is ROOT's release, and
    its accents are already where ROOT draws them.
    """
    if not unicodedata.combining(char) or Path(path).is_relative_to(FACES):
        return 0.0
    return ASIDE.get(int(code) // 10, 0.0)


@functools.lru_cache(maxsize=4096)
def metrics(char: str, code: int) -> Metrics:
    """``char``'s box in ``fTextFont`` ``code``; one the face has not got is its empty box."""
    from matplotlib import ft2font

    loading = getattr(ft2font, "LoadFlags", None)
    unscaled = loading.NO_SCALE if loading is not None else ft2font.LOAD_NO_SCALE
    path = face_of(code, char)
    font = face_file(path)
    glyph = font.load_glyph(font.get_char_index(ord(char)), unscaled)
    em, top = font.units_per_EM, glyph.horiBearingY
    left = glyph.horiBearingX / em + _aside(char, code, path)
    return Metrics(left, (top - glyph.height) / em, left + glyph.width / em, top / em,
                   glyph.horiAdvance / em)  # fmt: skip


#: The em :func:`outline` draws a glyph at.
OUTLINE = 1000


@functools.lru_cache(maxsize=1024)
def outline(char: str, code: int) -> Any:
    """``char``'s outline in ``fTextFont`` ``code``, :data:`OUTLINE` units to the em, ``y`` up."""
    from matplotlib.path import Path

    path = face_of(code, char)
    font = face_file(path)
    font.set_size(float(OUTLINE), 72.0)
    font.load_char(ord(char), flags()[0])
    corners, codes = font.get_path()
    return Path(corners + np.array([_aside(char, code, path) * OUTLINE, 0.0]), codes)


def flags() -> tuple[Any, Any]:
    """FreeType's no-hinting load flag and unfitted kerning mode, in this matplotlib's spelling."""
    from matplotlib import ft2font

    # One expression for both spellings, so that whichever this matplotlib has is
    # the line that runs, and coverage is the same on every version of it.
    loading = getattr(ft2font, "LoadFlags", None)
    return (
        (loading.NO_HINTING, ft2font.Kerning.UNFITTED)
        if loading is not None
        else (ft2font.LOAD_NO_HINTING, ft2font.KERNING_UNFITTED)
    )


@functools.cache
def face_file(path: str) -> Any:
    """A FreeType face of its own for measuring, laid out at one pixel to the pixel.

    matplotlib's own faces are stretched eight times across for hinting
    until 3.11, which deprecates the stretch; this one never is.
    """
    import warnings

    from matplotlib.ft2font import FT2Font

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return FT2Font(path, hinting_factor=1)
        except TypeError:  # pragma: no cover - matplotlib 3.13 has no stretch to undo
            return FT2Font(path)


def _floor(value: int) -> int:
    """FreeType's 26.6 fixed point to whole pixels, rounded down, as ``FT_FLOOR`` does."""
    return value // 64


def _ceil(value: int) -> int:
    """FreeType's 26.6 fixed point to whole pixels, rounded up, as ``FT_CEIL`` does."""
    return -(-value // 64)


def _upright(one: Place, code: int, em: int) -> tuple[int, int, int]:
    """How low and how high a glyph goes, and how far above the baseline it is said to: as
    ROOT's own Helvetica has them, or as the face drawn does."""
    ends = None if int(code) // 10 in TTF_FILES else reach(one.char, code, em)
    if ends is not None:
        return (*ends, ends[1])
    return one.bottom, one.top, one.rise


class Place(NamedTuple):
    """One glyph of a laid-out string: which it is, where the pen reached it, and the box
    the face gives it, in FreeType's 64ths of a pixel.

    ``TTF::LayoutGlyphs`` walks a string this way, kerning added to the pen before a
    glyph's origin and its advance after, and keeps each glyph's outline for drawing:
    :func:`places` keeps what drawing one needs of it instead.
    """

    char: str
    index: int
    pen: int
    left: int
    bottom: int
    right: int
    top: int
    rise: int
    advance: int


@functools.lru_cache(maxsize=65536)
def places(text: str, code: int, em: int) -> tuple[Place, ...]:
    """The run of ``text`` in ``fTextFont`` ``code`` at ``em`` pixels: each of its glyphs
    with the origin ``TTF::LayoutGlyphs`` gives it.

    Kerning is added to the pen before a glyph is laid down and its advance after it,
    both unfitted and unhinted as ROOT takes them; the origins keep their fractions of
    a pixel, which is what a glyph drawn from one is moved by.
    """
    font = face_file(face_of(code, text))
    font.set_size(float(em), 72.0)
    no_hinting, unfitted = flags()
    pen = 0
    previous = 0
    found: list[Place] = []
    for char in text:
        index = font.get_char_index(ord(char))
        if not index:
            continue
        if previous:
            pen += int(font.get_kerning(previous, index, unfitted))
        previous = index
        glyph = font.load_glyph(index, no_hinting)
        left, bottom, right, top = glyph.bbox
        found.append(Place(char, index, pen, left, bottom, right, top,
                           int(glyph.horiBearingY), int(glyph.horiAdvance)))
        pen += int(glyph.horiAdvance)
    return tuple(found)


@functools.lru_cache(maxsize=65536)
def extent(text: str, code: int, em: int) -> Extent:
    """``text`` in ``fTextFont`` ``code`` at ``em`` pixels, laid out as ``TTF`` lays it out.

    Characters the face has no glyph for are left out, as ROOT leaves them.
    """
    font = face_file(face_of(code, text))
    font.set_size(float(em), 72.0)
    pen = top = 0
    box = [32000, 32000, -32000, -32000]
    for one in places(text, code, em):
        ymin, ymax, rise = _upright(one, code, em)
        at = one.pen if one.right > one.left else 0  # a blank has no outline to move
        box = [
            min(box[0], _floor(at + one.left)),
            min(box[1], _floor(ymin)),
            max(box[2], _ceil(at + one.right)),
            max(box[3], _ceil(ymax)),
        ]
        pen = one.pen + one.advance
        top = max(top, rise)
    if box[0] > box[2]:
        return Extent(0, 0, 0, pen, top)
    blanks = len(text) - len(text.rstrip(" "))
    trailing = _floor(int(font.load_char(32, flags()[0]).horiAdvance)) * blanks if blanks else 0
    width = box[2] + max(-box[0], 0) + trailing
    return Extent(width, box[3], abs(box[1]), pen, top)
