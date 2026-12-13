"""Colours as they are written: ``#rrggbb``, ``#aarrggbb``, or by name."""

from __future__ import annotations

import re

__all__ = ["colour_named"]

#: The four colours X11 and the web share a name for, and mean different ones by: X11's.
OF_X11 = {"gray": (190, 190, 190), "grey": (190, 190, 190), "green": (0, 255, 0),
          "maroon": (176, 48, 96), "purple": (160, 32, 240)}  # fmt: skip
#: The web's names X11 never had.
OF_THE_WEB = frozenset({"aqua", "crimson", "fuchsia", "indigo", "lime", "olive", "rebeccapurple",
                        "silver", "teal"})  # fmt: skip


def colour_named(text: str) -> tuple[int, int, int, int] | None:
    """Red, green, blue and opacity as ``text`` begins with them, or ``None``.

    As many digits as there are say how many each channel has, the opacity being there when
    they are a multiple of four but not twelve. Of a channel written in more than two digits
    the first two count, and one digit has an ``f`` after it. A name is X11's, whatever its
    case; its numbered shades, ``red2``, are not known here.
    """
    found = re.match(r"#([0-9a-fA-F]{3,})", text)
    if found is None:
        return _by_name(text)
    digits = found[1]
    channels = 4 if len(digits) % 4 == 0 and len(digits) != 12 else 3
    wide = len(digits) // channels
    levels = [int((digits[at * wide : (at + 1) * wide] + "f")[:2], 16) for at in range(channels)]
    *alpha, red, green, blue = levels
    return red, green, blue, alpha[0] if alpha else 255


def _by_name(text: str) -> tuple[int, int, int, int] | None:
    from matplotlib.colors import CSS4_COLORS

    name = text.lower()
    if name in OF_X11:
        return (*OF_X11[name], 255)
    if name in OF_THE_WEB or name not in CSS4_COLORS:
        return None
    red, green, blue = bytes.fromhex(str(CSS4_COLORS[name])[1:])
    return red, green, blue, 255
