"""TeX's mathematics as ``TMathText`` sets it, against ROOT 6.40.04's picture of the same.

``data/maths.C`` draws the formulas and ``data/maths.png`` is what ROOT makes of them: all of
them in STIX alone, which matplotlib ships as ROOT does, so that only the layout can differ.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from matplotlib import ft2font
from matplotlib.image import imread

from pycanvas import Canvas, fonts, mathslayout, mathstext
from pycanvas.mathslayout import Box, Glyph, Rule, laid_out
from pycanvas.mathsnames import FONT_COMMANDS, NAMES, OPERATORS, Face, Kind, symbol
from pycanvas.mathstext import formula_box, rewritten
from pycanvas.mathstree import Atom, Bar, Boundary, Kern, parsed, split
from pycanvas.model import Primitive

DATA = Path(__file__).parent / "data"
WIDE, HIGH = 396, 372
#: ``maths.C``'s formulas: where each is, its size, angle, alignment and font, and its text.
FORMULAS = [
    ast.literal_eval(f"({one})")
    for one in re.findall(r"^   one\((.*)\);$", (DATA / "maths.C").read_text(), re.MULTILINE)
]


class Listed(list):
    """A ``TList`` of what is drawn, each with its option, as a file keeps it."""

    def __init__(self, held: list[Primitive]) -> None:
        super().__init__(held)
        self.options = ("",) * len(held)


def _formula(x: float, y: float, size: float, angle: float, align: int, font: int,
             text: str) -> Primitive:  # fmt: skip
    return Primitive("TMathText", {
        "fX": x, "fY": y, "fTitle": text, "fTextSize": size, "fTextAngle": angle,
        "fTextAlign": align, "fTextFont": font, "fTextColor": 1,
    })  # fmt: skip


def _drawn(held: list[Primitive], tmp_path: Path, **pad: object) -> np.ndarray:
    members = {"TNamed": {"fName": "c", "fTitle": ""}, "fPrimitives": Listed(held),
               "fX1": 0.0, "fY1": 0.0, "fX2": 1.0, "fY2": 1.0, **pad}  # fmt: skip
    Canvas("TCanvas", {"TPad": members, "fCw": WIDE, "fCh": HIGH}).save(tmp_path / "c.png")
    return imread(tmp_path / "c.png")[:, :, :3].mean(axis=2)


def _chars(text: str) -> str:
    return "".join(mark.char for mark in laid_out(text, 1.0).marks if isinstance(mark, Glyph))


#: matplotlib before 3.11, which is Python 3.10's, draws each letter at a whole pixel and not
#: where it is put, so that its letters are up to a pixel from ROOT's.
letters = pytest.mark.skipif(
    matplotlib.__version_info__ < (3, 11), reason="this matplotlib puts letters on whole pixels"
)


@letters
def test_formulas_are_where_root_sets_them(tmp_path: Path) -> None:
    root = imread(DATA / "maths.png")[:, :, :3].mean(axis=2)
    here = _drawn([_formula(*one) for one in FORMULAS], tmp_path)
    assert len(FORMULAS) == 7 and here.shape == root.shape
    # the two FreeTypes shade a few edges differently; a formula a pixel out is thousands
    assert (np.abs(here - root) > 0.25).sum() < 200
    assert (np.abs(np.roll(here, 1, axis=0) - root) > 0.25).sum() > 2000


def test_a_formula_is_split_into_the_tokens_root_reads() -> None:
    assert split(r"a_{jk} \sum\, x") == ["a", "_", "{", "j", "k", "}", r"\sum", r"\,", "x"]
    assert split(r"\hbox{a {b}\} c}x") == [r"\hbox", r"a {b}\} c", "x"]
    assert split(r"\hbox \%y\text z") == [r"\hbox", r"\%", "y", r"\text", "z"]
    assert split(r"\sqrt[3]x") == [r"\sqrt[3]", "x"]
    assert split(r"\hbox{open") == [r"\hbox", "ope"]  # the last is taken for the brace
    assert split("") == []


def test_scripts_go_on_the_atom_before_them() -> None:
    (atom,) = parsed("a^b_c")
    assert (atom.nucleus.char, atom.above.char, atom.below.char) == ("a", "b", "c")
    (blank,) = parsed("^2")
    assert blank.nucleus == [] and blank.above.char == "2"
    (both,) = parsed("a_^b")
    assert both.above.char == "b" and both.below == []
    assert parsed(r"a\,^b")[1:] == [Kern(3.0)]


def test_a_script_after_an_accented_letter_goes_on_the_two_together() -> None:
    (whole,) = parsed(r"\^g_a^b")
    accent, letter = whole.nucleus
    assert (accent.kind, letter.nucleus.char) == (Kind.ACC, "g")
    assert (whole.above.char, whole.below.char, letter.above) == ("b", "a", [])
    assert len(parsed(r"xg^b")) == 2


def test_scripts_that_would_meet_are_kept_four_rules_apart() -> None:
    def scripts(text: str) -> tuple[Box, Box]:
        (atom,) = parsed(text)
        layout = mathslayout.Layout(1.0)
        nucleus = layout.field(atom.nucleus, 6).box
        (above, _, up), (below, _, down) = layout._scripts(atom, nucleus, 6)
        return above.box.moved(0.0, up), below.box.moved(0.0, down)

    above, below = scripts("a^b_c")
    assert above.bottom - below.top > 4 * mathslayout.RULE
    for text in ("a^{b_{c_d}}_{e^{f^g}}", "a^{b}_{e^{f^{g^h}}}", r"A^{{a\over b}}_{{a\over b}}"):
        above, below = scripts(text)
        assert above.bottom - below.top == pytest.approx(4 * mathslayout.RULE)


def test_a_root_has_its_index_between_root_and_of() -> None:
    (root,) = parsed(r"\root n \of{x}")
    assert root.kind == Kind.RAD and root.index[0].nucleus.char == "n"
    (bare,) = parsed(r"\sqrt x")
    assert bare.index == [] and bare.nucleus[0].nucleus.char == "x"
    (tall,) = parsed(r"\sqrt\left(x\right)")
    assert isinstance(tall.nucleus[0], Boundary)


def test_brackets_hold_lists_and_bars_split_them() -> None:
    (held,) = parsed(r"\left(\left[a\right]\over{b}\right)^2")
    assert held.kind == Kind.INNER and held.above.char == "2"
    assert [type(item) for item in held.nucleus] == [Boundary, Atom, Bar, Atom, Boundary]
    (empty,) = parsed(r"\left\right)")
    assert [end.symbol.char for end in empty.nucleus] == [".", ")"]
    assert parsed(r"a\atop b")[1] == Bar(0.0)


def test_a_font_command_holds_for_the_one_group_after_it() -> None:
    bold, plain = parsed(r"\mathbf{a}b")
    assert bold.nucleus[0].nucleus.face == Face.BOLD and plain.nucleus.face == Face.ITALIC
    blackboard = FONT_COMMANDS[r"\mathbb"]
    assert [symbol(one, blackboard).char for one in "RAa1"] == [
        "\u211d", "\U0001d538", "\U0001d552", "\U0001d7d9",
    ]  # fmt: skip
    assert symbol("+", blackboard) == ("+", Face.REGULAR, Kind.BIN)
    assert symbol(r"\ge", Face.BOLD).face == Face.STIX_BOLD
    assert symbol("A", FONT_COMMANDS[r"\mathscr"]).face == Face.STIX_ITALIC
    assert symbol("1", FONT_COMMANDS[r"\mathscr"]) == ("1", Face.REGULAR, Kind.ORD)


def test_names_have_the_characters_and_classes_root_gives_them() -> None:
    assert len(NAMES) == 532 and len(OPERATORS) == 66
    assert symbol(r"\alpha", None) == ("α", Face.ITALIC, Kind.ORD)  # noqa: RUF001
    assert symbol("-", None) == ("\u2212", Face.REGULAR, Kind.BIN)
    assert symbol(r"\langle", None).kind == Kind.OPEN
    assert symbol(r"\nosuchname", None) == ("\0", Face.ITALIC, Kind.UNKNOWN)
    assert [Face.REGULAR.font, Face.BOLD_ITALIC.font, Face.STIX.font, Face.SIZE_4.font] == [
        42, 72, 162, 262,
    ]  # fmt: skip


def test_a_word_operator_is_set_upright_and_a_drawn_one_is_centred() -> None:
    assert _chars(r"\cos x") == "cosx"
    assert _chars(r"\limsup") == "limsup"
    (word,) = parsed(r"\sin")
    assert all(letter.nucleus.face == Face.REGULAR for letter in word.nucleus)
    (sum_sign,) = laid_out(r"\sum", 1.0).marks
    box = laid_out(r"\sum", 1.0).box
    assert box.middle == pytest.approx(mathslayout.AXIS) and sum_sign.y != 0.0


def test_atoms_stand_apart_by_their_classes() -> None:
    def gap(text: str) -> float:
        """How much further on the last character is than its neighbours' advances put it."""
        marks = laid_out(text, 1.0).marks
        wide = sum(fonts.metrics(mark.char, mark.font).advance for mark in marks[:-1])
        return round((marks[-1].x - wide) * 18.0, 6)

    assert [gap(text) for text in ("ab", r"a\,b", "a=b", "a+b", "a,b")] == [0, 3, 10, 8, 3]
    assert gap("=-b") == 5.0 and gap("-b") == 0.0  # a sign, with nothing on its left to join
    assert gap("a+=b") == 14.0  # nothing on its right to join either
    assert gap("a\0") == 0.0  # what has no name has no class to be spaced by


def test_a_space_in_a_script_is_left_out_where_tex_leaves_it_out() -> None:
    def wide(text: str) -> float:
        (script,) = parsed(text)
        return mathslayout.Layout(1.0).field(script.above, 4).box.right

    letters = sum(0.7 * fonts.metrics(*one).advance for one in (("a", 52), ("=", 42)))
    assert wide("x^{a=b}") == pytest.approx(letters + 0.7 * fonts.metrics("b", 52).right)


def test_a_fraction_is_centred_on_its_bar_and_clear_of_it() -> None:
    marks = laid_out(r"abc\over d", 1.0).marks
    (bar,) = (mark for mark in marks if isinstance(mark, Rule))
    under, over = marks[0], marks[2:]
    assert (bar.bottom + bar.top) / 2 == pytest.approx(mathslayout.AXIS)
    assert under.y < bar.bottom < bar.top < over[0].y and under.x > over[0].x == 0.0
    assert laid_out(r"a\over bcd", 1.0).marks[-1].x > 0.0
    stacked = laid_out(r"{a\atop b}", 1.0).marks
    assert [type(mark) for mark in stacked] == [Glyph, Glyph]
    tall = laid_out(r"{a_{j_k}\atop b^{k^l}}", 1.0)
    assert tall.box.height > laid_out(r"{a\atop b}", 1.0).box.height
    deep = laid_out(r"{{a\over b}\over {c\over d}}", 1.0)
    assert deep.box.height > 1.5


def brackets(inner: str, left: str = "(", right: str = ")") -> list[Glyph]:
    """The glyphs the brackets round ``inner`` are drawn with."""
    marks = laid_out(rf"\left{left}{inner}\right{right}", 1.0).marks
    return [mark for mark in marks if isinstance(mark, Glyph) and mark.char not in "ab"]


def heaped(deep: int) -> str:
    """A fraction of fractions, ``deep`` of them one in another."""
    return "a" if not deep else rf"{{{heaped(deep - 1)}\over {heaped(deep - 1)}}}"


def test_a_bracket_is_the_first_face_tall_enough() -> None:
    assert [mark.font for mark in brackets("a")] == [42, 42]
    assert {mark.font for mark in brackets(heaped(2))} <= {202, 222, 242, 262}
    bold = laid_out(r"\mathbf{\left({a\over b}\right)}", 1.0).marks[0]
    assert bold.font in (182, 212, 232)


def test_a_bracket_taller_than_every_face_is_built_of_pieces() -> None:
    built = brackets(heaped(7))
    assert {mark.char for mark in built} == set("⎛⎜⎝⎞⎟⎠")
    assert built[0].char == "⎝" and built[0].y < built[1].y
    middle = [mark.char for mark in brackets(heaped(7), r"\{", ".")]
    assert middle.count("⎨") == 1 and middle.count("⎪") % 2 == 0
    assert [mark.font for mark in brackets(heaped(7), "|", ".")][:2] == [162, 162]
    assert [mark.char for mark in brackets(heaped(7), "/", ".")] == ["/"]  # it has no pieces


def test_a_roots_sign_is_as_tall_as_what_is_under_it() -> None:
    def sign(text: str) -> Box:
        (mark,) = (one for one in laid_out(text, 1.0).marks if getattr(one, "char", "") == "√")
        low, high = (getattr(fonts.metrics("√", mark.font), side) for side in ("bottom", "top"))
        return Box(bottom=mark.y + low * mark.size, top=mark.y + high * mark.size)

    plain, heap = sign(r"\sqrt x"), sign(r"\sqrt{{a\over b}\over c}")
    assert heap.height > plain.height > fonts.metrics("x", 52).top
    with_index = laid_out(r"\root n \of x", 1.0)
    assert with_index.box.right > laid_out(r"\sqrt x", 1.0).box.right
    assert laid_out(r"\sqrt x^2", 1.0).box.top > laid_out(r"\sqrt x", 1.0).box.top


def test_an_accent_goes_over_its_letter_and_a_stroke_through_it() -> None:
    (low, _), (high, _) = (laid_out(rf"\^{letter}", 1.0).marks for letter in "xA")
    assert low.y == 0.0 < high.y
    stroke, letter = laid_out(r"\not A", 1.0).marks
    assert stroke.y == letter.x == 0.0
    accented = laid_out(r"a\^ xb", 1.0).marks
    assert accented[1].x > accented[0].x
    assert laid_out("a\\^", 1.0).marks[-1].x > 0.0  # with nothing after it, it is a letter


def test_text_in_a_box_is_set_as_it_is_written() -> None:
    marks = laid_out(r"\hbox{a Й物}", 1.0).marks
    assert "".join(mark.char for mark in marks) == "a Й物"
    assert [mark.font for mark in marks] == [42, 42, 292, 292]
    assert laid_out(r"\hbox{}", 1.0) == mathslayout.EMPTY


def test_a_formula_with_nothing_in_it_draws_nothing() -> None:
    assert laid_out("", 1.0) == mathslayout.EMPTY
    assert laid_out("{}", 1.0).marks == ()


def test_what_root_writes_otherwise_is_written_so() -> None:
    assert rewritten(r"\frac{a}{\frac{b}{c}}") == r"{a \over {b \over c}}"
    assert rewritten(r"\splitline{a}{b}") == r"{a \atop b}"
    assert rewritten(r"\Alpha\bar x \mbox{\Chi}") == r"A\wwbar x \hbox{X}"
    assert rewritten(r"\frac12") == "12"
    assert formula_box(r"\frac{a}{b}", 2.0) == laid_out(r"{a \over b}", 2.0).box


def test_a_font_of_precision_one_is_text_and_one_of_three_is_sized_in_pixels(
    tmp_path: Path,
) -> None:
    as_text = _drawn([_formula(0.1, 0.5, 0.1, 0, 11, 41, r"\alpha")], tmp_path)
    as_formula = _drawn([_formula(0.1, 0.5, 0.1, 0, 11, 42, r"\alpha")], tmp_path)
    assert (as_text < 1).sum() > 2 * (as_formula < 1).sum() > 0
    in_pixels = _drawn([_formula(0.1, 0.5, 0.1 * HIGH, 0, 11, 43, r"\alpha")], tmp_path)
    assert np.array_equal(in_pixels, as_formula)


def test_a_formula_is_aligned_by_its_own_ink(tmp_path: Path) -> None:
    def ink(align: int) -> tuple[int, int]:
        rows, columns = np.nonzero(
            _drawn([_formula(0.5, 0.5, 0.1, 0, align, 42, "A")], tmp_path) < 1
        )
        return int(columns.min()), int(rows.max())

    left, middle, right = (ink(align)[0] for align in (1, 21, 31))
    assert left > middle > right
    bottom, centre, top = (ink(align)[1] for align in (10, 12, 13))
    assert bottom < centre < top


def test_a_formulas_origin_is_where_a_pads_own_zero_is() -> None:
    def scene(scale: str) -> SimpleNamespace:
        return SimpleNamespace(
            ax=SimpleNamespace(get_xscale=lambda: scale, get_yscale=lambda: "linear"),
            to_ndc=lambda x, y: (x, y), pixel=lambda u, v: (u, v),
        )  # fmt: skip

    assert mathstext._origin(scene("linear")) == (0.0, 0.0)
    assert mathstext._origin(scene("log")) == (1.0, 0.0)


def test_a_character_the_face_has_no_glyph_for_is_left_out(tmp_path: Path) -> None:
    assert fonts.known(162, "a" + chr(0x5D2) + "b") == "ab"
    assert (_drawn([_formula(0.1, 0.5, 0.1, 0, 11, 42, r"\gimel")], tmp_path) == 1).all()


def test_an_accent_of_stix_is_where_roots_release_of_it_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert fonts.metrics("̀", 162).left == pytest.approx(0.109)
    assert fonts.metrics("̀", 182).left == pytest.approx(0.141)
    # the kit's own STIX has the accent start at the origin itself, where ROOT draws it;
    # a face standing in for it is moved there by the aside, from left of the origin
    assert fonts.outline("̀", 162).vertices[:, 0].min() >= 0.0
    assert fonts._aside("̀", 162, str(fonts.FACES / "STIXGeneral.otf")) == 0.0
    assert fonts._aside("̀", 162, "/installed/STIXGeneral.ttf") == 0.48
    assert fonts._aside("a", 162, "/installed/STIXGeneral.ttf") == 0.0
    flags = getattr(ft2font, "LoadFlags", None)
    if flags is not None:  # a matplotlib before 3.10 has the one spelling alone
        monkeypatch.setattr(ft2font, "LoadFlags", None)
        monkeypatch.setattr(ft2font, "LOAD_NO_SCALE", flags.NO_SCALE, raising=False)
        assert fonts.metrics.__wrapped__("A", 162) == fonts.metrics("A", 162)
