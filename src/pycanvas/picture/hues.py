"""Hue, saturation, value and luminance as libAfterImage counts them, in whole numbers.

Its hue goes round in 65280 steps, six stretches of 10880, with 1 for red and 0 for a grey,
which has none; saturation and value are 16-bit levels. The divisions are all of integers and
drop what is left over, and one stretch runs the wrong way round - blue less than red, at the
top of the circle - which a picture's colours show, so each is done as the library does it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["adjusted", "from_hls", "from_hsv", "hue_of", "luminance_of", "saturation_of",
           "to_hls", "value_of"]  # fmt: skip

#: The steps of one sixth of the circle of hues.
SIXTH = 85 << 7
#: The first and the last hue a colour can have.
FIRST, LAST = 1, 0xFEFF


def _ends(rgb: Any) -> tuple[Any, Any]:
    return rgb.max(axis=-1), rgb.min(axis=-1)


def value_of(rgb: Any) -> Any:
    """The greatest of the three levels."""
    return rgb.max(axis=-1)


def luminance_of(rgb: Any) -> Any:
    """Halfway between the greatest level and the least."""
    most, least = _ends(rgb)
    return (most + least) >> 1


def saturation_of(rgb: Any) -> Any:
    """How much of the greatest level the least is short of it by, of 65535."""
    most, least = _ends(rgb)
    return np.where(most > 1, ((most - least) << 15) // np.maximum(most >> 1, 1), 0)


def hue_of(rgb: Any) -> Any:
    """The hue of each colour, 0 for a grey."""
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    most, least = _ends(rgb)
    short = np.maximum(most - least, 1)

    def part(sixths: int, one: Any, other: Any) -> Any:
        return SIXTH * sixths + (one - other) * SIXTH // short

    reds = np.where(blue <= green, np.maximum(part(0, green, blue), FIRST), part(5, red, blue))
    greens = np.where(blue >= red, part(2, blue, red), part(1, green, red))
    blues = np.where(red >= green, part(4, red, green), part(3, blue, green))
    hues = np.where(red == most, reds, np.where(green == most, greens, blues))
    return np.where(most == least, 0, hues)


def _coloured(hue: Any, short: Any, most: Any) -> Any:
    """The colour of a hue whose greatest level is ``most`` and least ``short`` below it."""
    sixth = hue // SIXTH
    least = most - short
    middle = (hue - SIXTH * sixth) * short // SIXTH
    up, down = middle + least, most - middle
    turns = [(most, up, least), (down, most, least), (least, most, up),
             (least, down, most), (up, least, most), (most, least, down)]  # fmt: skip
    return np.stack(
        [np.select([sixth == at for at in range(6)], [turn[channel] for turn in turns])
         for channel in range(3)], axis=-1)  # fmt: skip


def from_hsv(hue: Any, saturation: Any, value: Any) -> Any:
    """The colours of hues, saturations and values: greys where there is no hue."""
    short = (saturation * (value >> 1)) >> 15
    grey = (saturation == 0) | (hue == 0)
    return np.where(grey[..., None], value[..., None], _coloured(hue, short, value))


def to_hls(rgb: Any) -> tuple[Any, Any]:
    """The hue of each colour and its saturation as a share of its luminance."""
    most, least = _ends(rgb)
    luminance = np.clip((most + least) >> 1, 1, 0xFFFE)
    of = np.where(luminance < 0x8000, luminance, 0xFFFF - luminance)
    return hue_of(rgb), ((most - least) << 15) // of


def from_hls(hue: Any, luminance: Any, saturation: Any) -> Any:
    """The colours of hues, luminances and such saturations."""
    of = np.where(luminance < 0x8000, luminance, 0xFFFF - luminance)
    short = (saturation * of) >> 15
    most = short + (((luminance << 1) - short) >> 1)
    return np.where((saturation == 0)[..., None], luminance[..., None],
                    _coloured(hue, short, most))  # fmt: skip


def _degrees(degrees: int) -> int:
    return (degrees % 360) * SIXTH // 60 or FIRST


def _ranges(hue: int, radius: int) -> list[tuple[int, int]]:
    """The hues within ``radius`` degrees of one, in two stretches where they pass red."""
    if hue > radius:
        if hue + radius < 360:
            return [(_degrees(hue - radius), _degrees(hue + radius))]
        return [(_degrees(hue - radius), LAST), (FIRST, _degrees(hue + radius - 360))]
    return [(_degrees(hue + 360 - radius), LAST), (FIRST, _degrees(hue + radius))]


def _hundredths(per_cent: int) -> int:
    """A percentage of 65536, rounded towards nothing as C divides."""
    share = abs(per_cent << 16) // 100
    return share if per_cent >= 0 else -share


def _moved(level: Any, per_cent: int) -> Any:
    """A level changed by a percentage, and at the most it can be if that is too much - or
    less than nothing, which the library's sum, having no sign, takes for a great deal."""
    changed = level + _hundredths(per_cent)
    return np.where((changed < 0) | (changed > 0xFFFF), 0xFFFF, changed)


def adjusted(rgb: Any, hue: int, radius: int, turn: int, saturation: int, value: int) -> Any:
    """Levels with the colours near a hue turned by ``turn`` degrees and their saturation and
    value changed by percentages; greys change too, in value, where red is among the hues."""
    hue, radius = hue % 360, radius % 360
    hues = hue_of(rgb)
    near = np.zeros(hues.shape, bool) if radius < 180 else np.ones(hues.shape, bool)
    for first, last in _ranges(hue, radius):
        near |= (hues >= first) & (hues <= last)
    turned = hues + _degrees(turn)
    turned = np.where(turned > LAST, turned - LAST, turned)
    changed = from_hsv(turned, _moved(saturation_of(rgb), saturation),
                       _moved(value_of(rgb), value))  # fmt: skip
    out = np.where((near & (hues != 0))[..., None], changed, rgb)
    if value and (hue + radius >= 360 or hue <= radius):
        greys = np.clip(rgb + _hundredths(value), 0, 0xFFFF)
        out = np.where((hues == 0)[..., None], greys, out)
    return out
