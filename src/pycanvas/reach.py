"""How far up and down the letters of ROOT's Helvetica reach, whichever face is drawn here.

ROOT measures text in TeX Gyre Heros, which is an OpenType face and so is never the one
:mod:`.fonts` takes. The Helvetica or Arial that stands in for it has its widths, but a
bold ``g`` there ends two hundredths of an em higher: at the size of a title a pixel or
two, out of which ROOT's painters make a box, and out of the box the size of the text.
These are that face's own numbers for the printable ASCII characters; any other
character is as tall as the face that draws it.
"""

from __future__ import annotations

import functools

__all__ = ["reach"]

#: Each style, by ``fTextFont // 10``: the characters that reach from one height above the
#: baseline to another, in thousandths of an em.
REACH: dict[int, dict[tuple[int, int], str]] = {
    4: {
        (-218, 524): "y", (-218, 539): "gpq", (-218, 707): "j", (-212, 729): "()[]{|}",
        (-177, -127): "_", (-147, 104): ",", (-147, 524): ";", (-142, 741): "@", (-126, 770): "$",
        (-69, 569): "<>", (-54, 747): "Q", (-23, 709): "&", (-20, 697): "#", (-20, 709): "%",
        (-20, 729): "/\\", (-18, 729): "JU", (-18, 747): "CGOS", (-15, 524): "u",
        (-15, 539): "aceos", (-15, 694): "5", (-15, 709): "03689", (-15, 729): "bd", (-7, 668): "t",
        (0, 104): ".", (0, 524): ":vwxz", (0, 539): "mnr", (0, 694): "7", (0, 707): "i",
        (0, 709): "124", (0, 729): "!ABDEFHIKLMNPRTVWXYZhkl", (0, 732): "f", (0, 741): "?",
        (26, 474): "+", (125, 375): "=", (240, 312): "-", (268, 438): "~", (329, 709): "^",
        (441, 729): "*", (464, 709): "\"'", (581, 729): "`",
    },
    5: {
        (-218, 524): "y", (-218, 539): "g", (-218, 707): "j", (-213, 539): "pq",
        (-213, 729): "()[]{|}", (-177, -127): "_", (-148, 103): ",", (-148, 524): ";",
        (-142, 741): "@", (-126, 770): "$", (-69, 569): "<>", (-54, 747): "Q", (-23, 709): "&",
        (-20, 697): "#", (-20, 709): "%", (-20, 729): "/\\", (-18, 729): "JU", (-18, 747): "CGOS",
        (-15, 524): "u", (-15, 539): "aceos", (-15, 694): "5", (-15, 709): "03689",
        (-15, 729): "bd", (-7, 668): "t", (0, 103): ".", (0, 524): ":vwxz", (0, 539): "mnr",
        (0, 694): "7", (0, 707): "i", (0, 709): "124", (0, 729): "!ABDEFHIKLMNPRTVWXYZhkl",
        (0, 732): "f", (0, 741): "?", (26, 474): "+", (125, 375): "=", (240, 312): "-",
        (268, 438): "~", (329, 709): "^", (438, 729): "*", (464, 709): "\"'", (581, 729): "`",
    },
    6: {
        (-219, 540): "y", (-218, 549): "gpq", (-218, 745): "j", (-200, 729): "()[]{|}",
        (-189, -120): "_", (-174, 146): ",", (-174, 520): ";", (-144, 741): "@", (-126, 763): "$",
        (-105, 605): "<>", (-43, 741): "Q", (-32, 697): "#", (-23, 723): "&", (-20, 709): "%",
        (-14, 714): "/\\", (-12, 729): "JU", (-12, 741): "CGOS", (-9, 540): "u", (-9, 549): "aceos",
        (-9, 709): "5", (-9, 724): "03689", (-9, 729): "bd", (-4, 674): "t", (0, 146): ".",
        (0, 520): ":", (0, 540): "vwxz", (0, 549): "mnr", (0, 709): "147", (0, 724): "2",
        (0, 726): "!", (0, 729): "ABDEFHIKLMNPRTVWXYZfhkl", (0, 744): "?", (0, 745): "i",
        (18, 482): "+", (109, 391): "=", (142, 314): "~", (207, 342): "-", (270, 695): "^",
        (407, 729): "*", (470, 729): "\"'", (598, 752): "`",
    },
    7: {
        (-219, 540): "y", (-218, 549): "gpq", (-218, 741): "j", (-200, 729): "()[]{|}",
        (-189, -120): "_", (-174, 146): ",", (-174, 520): ";", (-137, 745): "@", (-126, 763): "$",
        (-105, 605): "<>", (-43, 741): "Q", (-32, 697): "#", (-23, 709): "\\", (-23, 723): "&",
        (-20, 709): "%", (-14, 714): "/", (-12, 729): "JU", (-12, 741): "CGOS", (-9, 540): "u",
        (-9, 549): "aceos", (-9, 709): "5", (-9, 724): "03689", (-9, 729): "bd", (-4, 674): "t",
        (0, 146): ".", (0, 520): ":", (0, 540): "vwxz", (0, 549): "mnr", (0, 709): "147",
        (0, 724): "2", (0, 726): "!", (0, 729): "ABDEFHIKLMNPRTVWXYZfhkl", (0, 741): "i",
        (0, 744): "?", (18, 482): "+", (109, 391): "=", (142, 314): "~", (207, 342): "-",
        (270, 695): "^", (407, 729): "*", (470, 729): "\"'", (598, 752): "`",
    },
}


@functools.cache
def _heights(style: int) -> dict[str, tuple[int, int]]:
    """Each character of a style, and its two heights."""
    return {char: ends for ends, chars in REACH.get(style, {}).items() for char in chars}


def reach(char: str, code: int, em: int) -> tuple[int, int] | None:
    """The bottom and top of ``char`` in ``fTextFont`` ``code`` at ``em`` pixels, in FreeType's
    sixty-fourths of one, or nothing where this does not say."""
    style = int(code) // 10
    ends = _heights(style if style else 6).get(char)  # the fonts below 10 are drawn bold
    return None if ends is None else (_scaled(ends[0], em), _scaled(ends[1], em))


def _scaled(thousandths: int, em: int) -> int:
    """A length of the face at ``em`` pixels, rounded to a sixty-fourth as FreeType rounds it."""
    size = abs(thousandths) * em * 64
    return (size + 500) // 1000 * (1 if thousandths >= 0 else -1)
