"""One picture laid on another, in each of the ways libAfterImage knows.

Both are widened to 16-bit levels, and each way says what a pixel of the lower picture becomes
where a pixel of the upper lies on it; most pass over a pixel the upper is fully seen through
at.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from . import hues
from .levels import GOOD, kept, widened

__all__ = ["WAYS", "laid_over", "way_named"]

Way = Callable[[Any, Any], Any]


def _joined(rgb: Any, alpha: Any) -> Any:
    return np.concatenate([rgb, alpha[..., None]], axis=-1)


def _of_colours(how: Callable[[Any, Any], Any], alpha: Callable[[Any, Any], Any]) -> Way:
    """A way that treats the three colours by one rule and the opacity by another."""

    def way(low: Any, high: Any) -> Any:
        return _joined(how(low[..., :3], high[..., :3]), alpha(low[..., 3], high[..., 3]))

    return way


def _add_alpha(low: Any, high: Any) -> Any:
    return np.minimum(np.maximum(low, high) + high, 0xFFFF)


def _blended(low: Any, high: Any) -> Any:
    """The upper colour as far as it is opaque and the lower for the rest."""
    alpha = high[..., 3:]
    share = alpha >> 8
    mixed = (low * (255 - share) + high * share) >> 8
    mixed[..., 3] = ((low[..., 3] * (255 - share[..., 0])) >> 8) + high[..., 3]
    whole = np.concatenate([high[..., :3], np.full(alpha.shape, 0xFF00)], axis=-1)
    return np.where(alpha >= 0xFF00, whole, np.where(alpha > 0xFF, mixed, low))


def _screened(low: Any, high: Any) -> Any:
    """The levels' complements multiplied. The library does it in 32 bits with a sign, so two
    dark levels pass its greatest number and come out as white."""
    product = (0xFFFF - low) * (0xFFFF - high)
    product = np.where(product > 0x7FFFFFFF, product - (1 << 32), product)
    return 0xFFFF - (product >> 16)


def _overlaid(low: Any, high: Any) -> Any:
    """Screened where the lower is light and multiplied where it is dark, in 32 bits."""
    mixed = low * _screened(low, high) + (0xFFFF - low) * ((low * high) >> 16)
    return (mixed & 0xFFFFFFFF) >> 16


def _coloured(low: Any, high: Any) -> Any:
    hue, saturation = hues.to_hls(high)
    return hues.from_hls(hue, hues.luminance_of(low), saturation)


def _hued(low: Any, high: Any) -> Any:
    hue = hues.hue_of(high)
    turned = hues.from_hsv(hue, hues.saturation_of(low), hues.value_of(low))
    return np.where((hue > 0)[..., None], turned, low)


def _saturated(low: Any, high: Any) -> Any:
    return hues.from_hsv(hues.hue_of(low), hues.saturation_of(high), hues.value_of(low))


def _valued(low: Any, high: Any) -> Any:
    return hues.from_hsv(hues.hue_of(low), hues.saturation_of(low), hues.value_of(high))


#: Each way by the library's name for it. They are looked through in this order, and a name
#: needs only to begin with one.
WAYS: dict[str, Way] = {
    "add": _of_colours(lambda low, high: np.minimum(low + high, 0xFFFF), _add_alpha),
    "alphablend": _blended,
    "allanon": lambda low, high: (low + high) >> 1,
    "colorize": _of_colours(_coloured, np.minimum),
    "darken": np.minimum,
    "diff": _of_colours(lambda low, high: abs(low - high), np.maximum),
    "hue": _of_colours(_hued, np.minimum),
    "lighten": np.maximum,
    "overlay": _of_colours(_overlaid, np.maximum),
    "saturate": _of_colours(_saturated, np.minimum),
    "screen": _of_colours(_screened, np.maximum),
    "sub": _of_colours(lambda low, high: np.maximum(low - high, 0), np.maximum),
    "tint": _of_colours(lambda low, high: (low * (high >> 1)) >> 15, lambda low, high: low),
    "value": _of_colours(_valued, np.minimum),
}


def way_named(name: str) -> str | None:
    """The way a name begins with, whatever its case, or ``None``."""
    name = name.lstrip().lower()
    return next((way for way in WAYS if name.startswith(way)), None)


def laid_over(below: Any, above: Any, way: str = "alphablend", at: tuple[int, int] = (0, 0),
              quality: int = GOOD) -> Any:  # fmt: skip
    """``below`` with ``above`` - bytes, or a bevel's levels - laid on it, its top left corner
    at ``at``; what falls outside is cut off."""
    levels = widened(below)
    x, y = at
    left, top = max(x, 0), max(y, 0)
    right, bottom = max(levels.shape[1] - x, 0), max(levels.shape[0] - y, 0)
    part = np.asarray(above)[top - y : bottom, left - x : right]
    if part.size:
        place = np.s_[top : top + part.shape[0], left : left + part.shape[1]]
        high = widened(part) if part.dtype == np.uint8 else part
        laid = WAYS[way](levels[place], high)
        levels[place] = np.where(high[..., 3:] != 0, laid, levels[place])
    return kept(levels, quality)
