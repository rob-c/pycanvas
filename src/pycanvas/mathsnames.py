"""What TeX's names and characters are: which glyph, in which face, and how it is spaced.

ROOT's ``TMathText`` sets TeX mathematics with a library of its own,
``mathtext``, which knows each control sequence by the character STIX draws
it with and by its class - a relation, a binary operator, an opening
bracket - since TeX spaces a formula by the classes of what stands side by
side. These are those names and classes. A letter is italic and a digit
upright; a font command's letters come from Unicode's own mathematical
alphabets, the few that were in Unicode before those looked up apart.

The tables of names are regrouped from two of that library's headers, as
ROOT 6.40.04 carries them: ``mathglyphstd.h`` and ``mathopstd.h``, in
``graf2d/mathtext``. They are copyright (C) 2008-2012 Yue Shi Lai, and were
published under the GNU Lesser General Public License, version 2.1 or any
later one, which is ROOT's licence too. That licence lets them be passed on
under this package's, the GNU General Public License, version 3 or later.
They were changed in December 2026: put together by class and by face, as
Python.
"""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

__all__ = ["FONT_COMMANDS", "OPERATORS", "Alphabet", "Face", "Kind", "Operator", "Symbol", "symbol"]


class Kind(IntEnum):
    """TeX's classes of atom, which say how far apart two stand."""

    UNKNOWN = 0
    ORD = 1
    OP = 2
    BIN = 3
    REL = 4
    OPEN = 5
    CLOSE = 6
    PUNCT = 7
    INNER = 8
    ACC = 9
    RAD = 10


class Face(IntEnum):
    """The faces a glyph is drawn in: the text's own four, STIX's four and its bigger brackets."""

    REGULAR = 1
    ITALIC = 2
    BOLD = 3
    BOLD_ITALIC = 4
    STIX = 5
    STIX_ITALIC = 6
    STIX_BOLD = 7
    STIX_BOLD_ITALIC = 8
    SIZE_1 = 9
    SIZE_1_BOLD = 10
    SIZE_2 = 11
    SIZE_2_BOLD = 12
    SIZE_3 = 13
    SIZE_3_BOLD = 14
    SIZE_4 = 15
    SIZE_4_BOLD = 16

    @property
    def bold(self) -> bool:
        """Whether it is one of the bold ones, whose bigger brackets are bold too."""
        return self in BOLD

    @property
    def font(self) -> int:
        """The ``fTextFont`` it is: Helvetica's 4x to 7x, and STIX's from 16x up."""
        tens = self + 3 if self <= Face.BOLD_ITALIC else self + 11
        return tens * 10 + 2


BOLD = frozenset({
    Face.BOLD, Face.BOLD_ITALIC, Face.STIX_BOLD, Face.STIX_BOLD_ITALIC,
    Face.SIZE_1_BOLD, Face.SIZE_2_BOLD, Face.SIZE_3_BOLD, Face.SIZE_4_BOLD,
})  # fmt: skip

#: STIX's face for each of the text's, for what only STIX has.
STIX = {
    Face.REGULAR: Face.STIX, Face.ITALIC: Face.STIX_ITALIC,
    Face.BOLD: Face.STIX_BOLD, Face.BOLD_ITALIC: Face.STIX_BOLD_ITALIC,
}  # fmt: skip


class Symbol(NamedTuple):
    """One character as it is set: its glyph, its face and its class."""

    char: str
    face: Face
    kind: Kind


class Alphabet(NamedTuple):
    """A font command's letters: the face they are in, and where Unicode's alphabet starts.

    ``capitals``, ``letters`` and ``digits`` are the code points of its ``A``,
    ``a`` and ``0``, 0 where it has none, and ``apart`` those Unicode has elsewhere.
    """

    face: Face
    capitals: int
    letters: int
    digits: int
    apart: dict[str, str]

    def character(self, char: str) -> str:
        """The alphabet's own ``char``, or nothing if it has none."""
        if char in self.apart:
            return self.apart[char]
        for first, last, start in (("A", "Z", self.capitals), ("a", "z", self.letters),
                                   ("0", "9", self.digits)):  # fmt: skip
            if start and first <= char <= last:
                return chr(start + ord(char) - ord(first))
        return ""


#: What each font command sets its group in: one of the text's faces, or an alphabet.
FONT_COMMANDS: dict[str, Face | Alphabet] = {
    "\\mathbb": Alphabet(Face.STIX, 0x1D538, 0x1D552, 0x1D7D8, {
        "C": "\u2102", "H": "\u210d", "N": "\u2115", "P": "\u2119", "Q": "\u211a", "R": "\u211d",
        "Z": "\u2124",
    }),
    "\\mathbf": Face.BOLD,
    "\\mathfr": Alphabet(Face.STIX, 0x1D504, 0x1D51E, 0, {
        "H": "\u210c", "I": "\u2111", "R": "\u211c", "Z": "\u2128", "C": "\u212d",
    }),
    "\\mathit": Face.ITALIC,
    "\\mathrm": Face.REGULAR,
    "\\mathscr": Alphabet(Face.STIX_ITALIC, 0x1D49C, 0x1D4B6, 0, {
        "H": "\u210b", "I": "\u2110", "L": "\u2112", "P": "\u2118", "R": "\u211b", "B": "\u212c",
        "E": "\u2130", "F": "\u2131", "M": "\u2133", "g": "\u210a", "l": "\u2113", "e": "\u212f",
        "o": "\u2134",
    }),
    "\\mathsf": Alphabet(Face.STIX, 0x1D5A0, 0x1D5BA, 0x1D7E2, {}),
    # ROOT names a typewriter face here that it has no font for, and reads past the end of its
    # table of sizes; the letters are set upright instead.
    "\\mathtt": Face.REGULAR,
}  # fmt: skip


class Operator(NamedTuple):
    """A big operator: the character it is drawn with, or the word it is set as."""

    char: str
    word: str


#: The operators set as their own names, upright.
WORDS = """
    Pr arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker lg lim ln
    log max min sec sin sinh sup tan tanh
""".split()
#: The operators drawn, each with its character's code.
DRAWN = """
    awoint 2233 awointop 2233 barint 2a0d barintop 2a0d bigcap 22c2 bigcup 22c3 bigodot 2a00
    bigoplus 2a01 bigotimes 2a02 bigsqcup 2a06 biguplus 2a04 bigvee 22c1 bigwedge 22c0 coprod
    2210 cwint 2231 cwintop 2231 cwoint 2232 cwointop 2232 iiint 222d iiintop 222d iint 222c
    iintop 222c int 222b intop 222b oiiint 2230 oiiintop 2230 oiint 222f oiintop 222f oint 222e
    ointop 222e prod 220f slashint 2a0f slashintop 2a0f sum 2211
"""


def _coded(table: str) -> dict[str, str]:
    """A table of names and codes as the control sequence for each character."""
    words = table.split()
    return {
        "\\" + name: chr(int(code, 16)) for name, code in zip(words[::2], words[1::2], strict=True)
    }


#: Every big operator by its control sequence.
OPERATORS: dict[str, Operator] = {
    **{"\\" + word: Operator("", word) for word in WORDS},
    "\\liminf": Operator("", "lim\\,inf"),
    "\\limsup": Operator("", "lim\\,sup"),
    **{name: Operator(char, "") for name, char in _coded(DRAWN).items()},
}

#: The relations, arrows among them.
RELATIONS = r"""
    Bumpeq 224e Doteq 2251 Downarrow 21d3 Leftarrow 21d0 Leftrightarrow 21d4 Lleftarrow 21da
    Longleftarrow 27f8 Longleftrightarrow 27fa Longrightarrow 27f9 Lsh 21b0 Rightarrow 21d2
    Rrightarrow 21db Rsh 21b1 Subset 22d0 Supset 22d1 Uparrow 21d1 Updownarrow 21d5 Vdash 22a9
    Vvdash 22aa approx 2248 approxeq 224a asymp 224d backepsilon 220b backsim 223d backsimeq
    22cd because 2235 between 226c blacktriangleleft 25c4 blacktriangleright 25ba bowtie 22c8
    bulletdashcirc 22b7 bumpeq 224f circdashbullet 22b6 circeq 2257 circlearrowleft 21ba
    circlearrowright 21bb coloneq 2254 cong 2245 curlyeqprec 22de curlyeqsucc 22df
    curvearrowleft 293a dasharrow 21e2 dashdownarrow 21e3 dashleftarrow 21e0 dashrightarrow 21e2
    dashuparrow 21e1 dashv 22a3 defineeq 225d defineequal 225d doteq 2250 doteqdot 2251
    downarrow 2193 downdownarrows 21ca downdownharpoons 2965 downharpoonleft 21c3
    downharpoonright 21c2 downuparrows 21f5 downupharpoons 296f eqcirc 2256 eqcolon 2255 eqsim
    2242 eqslantgtr 2a96 eqslantless 2a95 equiv 2261 fallingdotseq 2252 frown 2322 ge 2265 geq
    2265 geqq 2267 geqslant 2a7e gets 2190 gg 226b ggg 226b gggtr 226b gnapprox 2a8a gneq 2a88
    gneqq 2269 gnsim 22e7 gtrapprox 2a86 gtreqless 22db gtreqqless 2a8c gtrless 2277 gtrsim 2273
    hateq 2259 hookleftarrow 21a9 hookrightarrow 21aa in 2208 ldbrack 27e6 le 2264 leftarrow
    2190 leftarrowtail 21a2 leftharpoondown 21bd leftharpoonup 21bc leftleftarrows 21d4
    leftrightarrow 2194 leftrightarrows 21c6 leftrightharpoons 21cb leftsquigarrow 21dc leq 2264
    leqq 2266 leqslant 2a7d lessapprox 2a85 lesseqgtr 22da lesseqqgtr 2a8b lessgtr 2276 lesssim
    2272 lightning 21af ll 226a lll 226a llless 226a lnapprox 2a89 lneq 2a87 lneqq 2268 lnsim
    22e6 longleftarrow 27f5 longleftrightarrow 27f7 longmapsto 27fc longrightarrow 27f6 mapsto
    21a6 multimap 22b8 nLeftarrow 21cd nLeftrightarrow 21ce nRightarrow 21cf nVDash 22af nVdash
    22ae napprox 2249 nasymp 226d ncong 2247 ne 2260 nearrow 2197 neq 2260 nequiv 2262 ngeq 2271
    ngeqq e08a ngeqslant e0b1 ngtr 226f ni 220b nleftarrow 219a nleftrightarrow 21ae nleq 2270
    nleqq e088 nleqslant e0af nless 226e nmid 2224 not 338 notapprox 2249 notasymp 226d notcong
    2247 notequiv 2262 notgeq 2271 notgr 226f notin 2209 notleq 2270 notless 226e notni 220c
    notprec 2280 notsimeq 2244 notsubset 2284 notsubseteq 2288 notsucc 2281 notsupset 2285
    notsupseteq 2289 nparallel 2226 nprec 2280 nrightarrow 219b nsim 2241 nsimeq 2244 nsubset
    2284 nsubseteq 2288 nsubseteqq e0bd nsucc 2281 nsupset 2285 nsupseteq 2289 nsupseteqq e0bf
    ntriangleleft 22ea ntrianglelefteq 22ec ntriangleright 22eb ntrianglerighteq 22ed nvDash
    22ad nvdash 22ac nwarrow 2196 owns 220b parallel 2225 perp 22a5 pitchfork 22d4 prec 227a
    precapprox 2ab7 preccurlyeq 227c preceq 2aaf precnapprox 2ab9 precneqq 2ab5 precnsim 22e8
    precsim 227e propto 221d rdbrack 27e7 restriction 21be rightarrow 2192 rightarrowtail 21a3
    rightharpoondown 21c1 rightharpoonup 21c0 rightleftarrows 21c4 rightleftharpoons 21cc
    rightrightarrows 21d2 rightsquigarrow 21dd risingdotseq 2253 searrow 2198 sim 223c simarrow
    2b47 simeq 2243 smallfrown 2322 smallsmile 2323 smile 2323 sqsubset 228f sqsubseteq 2291
    sqsupset 2290 sqsupseteq 2292 subset 2282 subseteq 2286 subseteqq 2ac5 subsetneq 228a
    subsetneqq 2acb succ 227b succapprox 2ab8 succcurlyeq 227d succeq 2ab0 succnapprox 2aba
    succneqq 2ab6 succnsim 22e9 succsim 227f supset 2283 supseteq 2287 supseteqq 2ac6 supsetneq
    228b supsetneqq 2acc swarrow 2199 therefore 2234 to 2192 trianglelefteq 22b4 triangleq 225c
    trianglerighteq 22b5 twoheadleftarrow 219e twoheadrightarrow 21a0 undercurvearrowright 293b
    uparrow 2191 updownarrow 2195 updownarrows 21c5 updownharpoons 296e upharpoonleft 21bf
    upharpoonright 21be upuparrows 21c8 upupharpoons 2963 vDash 22a8 varpropto 221d vartriangle
    25b5 vartriangleleft 25c5 vartriangleright 25bb vdash 22a2
"""
#: The binary operators.
BINARY = r"""
    Cap 22d2 Cup 22d3 Diamond 25c7 Vert 2016 barwedge 22bc bigcirc 20dd bigtriangledown 25bd
    bigtriangleup 25b3 boxdot 22a1 boxminus 229f boxplus 229e boxtimes 22a0 bullet 2022 cap 2229
    cdot b7 centerdot 2b1d circ 25e6 circledast 229b circledcirc 229a circleddash 229d comp 2218
    cup 222a curlyvee 22ce curlywedge 22cf dagger 2020 ddagger 2021 diamond 22c4 div f7
    divideontimes 22c7 dotplus 2214 doublebarwedge 2a5e doublecap 22d2 doublecup 22d3 gtrdot
    22d7 intercal 22ba land 2227 leadsfrom 219c leadsto 219d leftthreetimes 22cb lessdot 22d6
    lor 2228 ltimes 22c9 mp 2213 odot 2299 ominus 2296 oplus 2295 oslash 2298 otimes 2297 pm b1
    rightthreetimes 22cc rtimes 22ca setdif 2216 smallsetminus 2216 sqcap 2293 sqcup 2294 star
    22c6 times d7 triangleleft 25b9 triangleright 25c3 uplus 228e vee 2228 veebar 22bb vert 7c
    wedge 2227 wr 2240 | 2016
"""
#: The ordinary symbols, upright.
UPRIGHT = r"""
    Box 25a1 Finv 2132 Game 2141 Im 2111 P b6 Re 211c S a7 aleph 2135 angle 2220 backprime 2035
    backslash 5c beth 2136 bigstar 2605 blacklozenge 29eb blacksquare 25a0 blacktriangle 25b4
    blacktriangledown 25be cdots 22ef checkmark 2713 circledR ae circledS 24c8 clubsuit 2663
    complement 2201 daleth 2138 ddots 22f1 diagdown 2572 diagup 2571 diamondsuit 2666 emptyset
    2205 eth f0 exists 2203 flat 266d forall 2200 gimel 5d2 hbar 127 heartsuit 2665 hslash 210f
    infty 221e ldots 2026 lnot ac lozenge 25ca maltese 2720 measuredangle 2221 mho 2127 nabla
    2207 natural 266e neg ac nexists 2204 openclubsuit 2667 openspadesuit 2664 partial 2202
    prime 2032 sharp 266f spadesuit 2660 sphericalangle 2222 square 25a1 top 22a4 triangledown
    25bf upDelta 394 upDigamma 3dc upGamma 393 upKoppa 3de upLambda 39b upOmega 3a9 upPhi 3a6
    upPi 3a0 upPsi 3a8 upSampi 3e0 upSan 3fa upSho 3f7 upSigma 3a3 upStigma 3da upTheta 398
    upUpsilon 3a5 upVarKoppa 3d8 upXi 39e upalpha 3b1 upbeta 3b2 upchi 3c7 updbar 111 updelta
    3b4 updigamma 3dd upepsilon 3f5 upeta 3b7 upgamma 3b3 upiota 3b9 upkappa 3ba upkoppa 3df
    uplambda 3bb upmu 3bc upnu 3bd upomega 3c9 upphi 3d5 uppi 3c0 uppsi 3c8 uprho 3c1 upsampi
    3e1 upsan 3fb upsho 3f8 upsigma 3c3 upstigma 3db uptau 3c4 uptheta 3b8 upupsilon 3c5
    upvarbeta 3d0 upvarepsilon 3b5 upvarkappa 3f0 upvarkoppa 3d9 upvarphi 3c6 upvarpi 3d6
    upvarrho 3f1 upvarsigma 3c2 upvartheta 3d1 upxi 3be upzeta 3b6 varnothing 2205 vdots 22ee wp
    2118 yen a5
"""
#: The ordinary symbols as italic as a letter is: the Greek ones.
SLANTED = r"""
    Delta 394 Digamma 3dc Gamma 393 Koppa 3de Lambda 39b Omega 3a9 Phi 3a6 Pi 3a0 Psi 3a8 Sampi
    3e0 San 3fa Sho 3f7 Sigma 3a3 Stigma 3da Theta 398 Upsilon 3a5 VarKoppa 3d8 Xi 39e alpha 3b1
    beta 3b2 chi 3c7 dbar 111 delta 3b4 digamma 3dd ell 2113 epsilon 3f5 eta 3b7 gamma 3b3 imath
    131 iota 3b9 jmath 237 kappa 3ba koppa 3df lambda 3bb mu 3bc nu 3bd omega 3c9 phi 3d5 pi 3c0
    psi 3c8 rho 3c1 sampi 3e1 san 3fb sho 3f8 sigma 3c3 stigma 3db tau 3c4 theta 3b8 upsilon 3c5
    varbeta 3d0 varepsilon 3b5 varkappa 3f0 varkoppa 3d9 varphi 3c6 varpi 3d6 varrho 3f1
    varsigma 3c2 vartheta 3d1 xi 3be zeta 3b6
"""
#: The accents, which stand over what follows them.
ACCENTS = r"""
    " a8 ' b4 . 2d9 = af ^ 2c6 ` 60 aa 2da ddddot 20dc dddot 20db t 2040 u 2d8 v 2c7 vec 20d7
    wwbar 305 ~ 2dc
"""
#: The opening brackets.
OPENING = r"""
    langle 27e8 lceil 2308 lfloor 230a llcorner 230e ulcorner 230c { 7b
"""
#: The closing ones.
CLOSING = r"""
    lrcorner 230f rangle 27e9 rceil 2309 rfloor 230b urcorner 230d } 7d
"""
#: The operators set no bigger than a symbol.
SMALL = r"""
    coprod 2a3f smallint 222b surd 221a
"""

#: Every other control sequence: its character, its class, and whether it stays upright.
NAMES: dict[str, tuple[str, Kind, bool]] = {
    name: (char, kind, table is not SLANTED)
    for table, kind in (
        (RELATIONS, Kind.REL), (BINARY, Kind.BIN), (UPRIGHT, Kind.ORD), (SLANTED, Kind.ORD),
        (ACCENTS, Kind.ACC), (OPENING, Kind.OPEN), (CLOSING, Kind.CLOSE), (SMALL, Kind.OP),
    )
    for name, char in _coded(table).items()
}  # fmt: skip

#: The characters that stand for themselves or for another, by class: ``-`` is a minus.
CHARACTERS: dict[str, tuple[str, Kind, bool]] = {
    **{char: (char, Kind.ORD, True) for char in "|/.0123456789"},
    **{char: (char, Kind.ORD, False) for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{char: (char, Kind.ORD, False) for char in "abcdefghijklmnopqrstuvwxyz"},
    **{char: (char, Kind.REL, True) for char in "<=>:"},
    **{char: (char, Kind.OPEN, True) for char in "(["},
    **{char: (char, Kind.CLOSE, True) for char in "!?)]"},
    **{char: (char, Kind.PUNCT, True) for char in ",;"},
    "+": ("+", Kind.BIN, True),
    "-": ("\u2212", Kind.BIN, True),
    "*": ("\u2217", Kind.BIN, True),
}
#: What a name ROOT does not know is: no character, and so its face's empty box.
UNKNOWN = ("\0", Kind.UNKNOWN, False)


def _of_text(char: str) -> bool:
    """Whether the text's own face has ``char``: Latin, Greek, Cyrillic, and the minus."""
    return (
        char <= "\u017e"
        or "\u0384" <= char <= "\u03ce"
        or "\u0400" <= char <= "\u052f"
        or char == "\u2212"
    )


def symbol(code: str, family: Face | Alphabet | None) -> Symbol:
    """``code``, a character or control sequence, as it is set in ``family``.

    No family is a formula's own: its letters italic and all else upright.
    What is in neither the family's alphabet nor the text's own face is
    looked for in STIX.
    """
    char, kind, upright = CHARACTERS.get(code) or NAMES.get(code, UNKNOWN)
    if isinstance(family, Alphabet):
        found = family.character(code) if len(code) == 1 else ""
        if found:
            return Symbol(found, family.face, Kind.ORD)
        family = Face.REGULAR
    face = family or (Face.REGULAR if upright else Face.ITALIC)
    return Symbol(char, face if _of_text(char) else STIX.get(face, face), kind)
