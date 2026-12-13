"""Colours by hue, lightness and saturation, in the single precision ``TColor`` keeps them in.

A pixel's colour is a colour's three shares of 255 with the fraction dropped, so a share worked
out in double precision, a hair above the whole number ``TColor``'s is a hair below, is another
colour. :func:`relit` gives what ``HLStoRGB`` does, and drops the fraction as ROOT's does.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import fmuladdf

__all__ = ["darkened", "relit"]

RGB = tuple[float, float, float]
#: ``TColor::GetColorDark``: how light the dark colour is, of the one it is the dark of.
DARK = np.float32(0.7)


def _hls(rgb: RGB) -> tuple[Any, Any, Any]:
    """``RGBtoHLS``: a colour's hue in degrees, its lightness, and its saturation."""
    r, g, b = (np.float32(min(max(one, 0.0), 1.0)) for one in rgb)
    low, high = min(r, g, b), max(r, g, b)
    gap, total = high - low, high + low
    light = np.float32(0.5) * total
    if not gap:
        return np.float32(0), light, np.float32(0)
    saturation = gap / total if light < 0.5 else gap / (np.float32(2) - total)
    short = [(high - one) / gap for one in (r, g, b)]
    if r == high:
        turn = np.float32(6) + short[2] - short[1]
    elif g == high:
        turn = np.float32(2) + short[0] - short[2]
    else:
        turn = np.float32(4) + short[1] - short[0]
    hue = np.float32(60) * turn
    return hue - np.float32(360) if hue > 360 else hue, light, saturation


def _share(low: Any, high: Any, hue: Any) -> Any:
    """``HLStoRGB1``: one of red, green and blue, by how far round the circle it is."""
    hue = hue - np.float32(360) if hue > 360 else hue
    hue = hue + np.float32(360) if hue < 0 else hue
    if hue < 60:
        return low + (high - low) * hue / np.float32(60)
    if hue < 180:
        return high
    if hue < 240:
        return low + (high - low) * (np.float32(240) - hue) / np.float32(60)
    return low


def _shown(share: Any) -> float:
    """A share as a pixel shows it: the whole 255ths in it, as ``AsHexString`` writes them."""
    return int(share * np.float32(255)) / 255.0


def relit(rgb: RGB, light: float) -> RGB:
    """``rgb``'s hue and saturation with the lightness ``light``."""
    hue, _light, saturation = _hls(rgb)
    level, saturation = np.float32(light), min(saturation, np.float32(1))  # both within one
    if level <= 0.5:
        high = level * (np.float32(1) + saturation)
    else:
        high = np.float32(fmuladdf(-level, saturation, level + saturation))
    low = np.float32(2) * level - high
    red, green, blue = (_shown(_share(low, high, hue + np.float32(turn)))
                        for turn in (120, 0, -120))  # fmt: skip
    return red, green, blue


def darkened(rgb: RGB) -> RGB:
    """``TColor::GetColorDark``: ``rgb`` at seven tenths of its lightness."""
    return relit(rgb, DARK * _hls(rgb)[1])
