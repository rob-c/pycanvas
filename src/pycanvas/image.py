"""A ``TASImage`` in a pad: sized, zoomed, tiled and put at the pixels ROOT puts it at.

A picture is drawn in the pad's margins, at its own proportions unless it was told to fill
them, and is resampled to that size before it is laid on the canvas - so what is seen is the
resampling's doing, and is the same only if that is. One made from numbers has its palette
beside it, with an axis of the numbers the colours stand for.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

import numpy as np

from .gaxis import gaxis
from .model import Primitive

__all__ = ["IMAGES", "Drawing", "drawing", "paint_image"]

#: The least pixels a side of what a picture is drawn in may have.
SMALLEST = 25
#: ``T10,20,#rrggbb``: where in the picture a tiling starts, and its tint, if it says.
TILING = re.compile(r"t(?:\s*([-+]?\d+)(?:,\s*([-+]?\d+)(?:,\s*(\S+))?)?)?")


class Drawing(NamedTuple):
    """What is drawn of a picture, the room it was given, and whether that is the whole pad."""

    rgba: Any
    width: int
    height: int


def paint_image(scene: Any, prim: Any, option: str) -> None:
    """The picture, and beside it the palette of one made from numbers."""
    rgba = prim.get("rgba")
    if rgba is None or not rgba.size:
        return
    drawn = drawing(scene, prim, option.lower())
    if drawn is None:
        scene.skipped.append("TASImage in a pad too small to display an image")
        return
    x1, y1, x2, y2 = _range(scene)
    left, top = scene.pixel((0.0 - x1) / (x2 - x1), (1.0 - y1) / (y2 - y1))
    _lay(scene, drawn.rgba, _nearest(left), _nearest(top))
    if prim.get("palette") is not None:
        _scale(scene, prim, drawn)


def _range(scene: Any) -> tuple[float, ...]:
    return tuple(float(scene.pad.get(name, end)) for name, end in
                 (("fX1", 0.0), ("fY1", 0.0), ("fX2", 1.0), ("fY2", 1.0)))  # fmt: skip


def _nearest(pixel: float) -> int:
    return int(np.floor(pixel + 0.5))


def drawing(scene: Any, prim: Any, option: str) -> Drawing | None:
    """The picture as it is drawn, or ``None`` where there is too little room for one."""
    from .picture import GOOD, colour_named, tiled

    rgba, quality = prim.get("rgba"), int(prim.get("fImageQuality", GOOD))
    tiling = TILING.search(option)
    expanded = tiling is None and "x" in option
    room = _room(scene, expanded)
    if min(room) < SMALLEST and not expanded:
        return None
    zoom = prim.get("zoom", (0, 0, rgba.shape[1], rgba.shape[0]))
    if not expanded and prim.get("fConstRatio", True):
        room = _proportioned(room, *zoom[2:])
    if tiling is None:
        return Drawing(_resampled(prim, room, zoom, quality), *room)
    x, y, tint = tiling.groups("0")
    return Drawing(tiled(rgba, *room, (int(x), int(y)), colour_named(tint), quality), *room)


def _resampled(prim: Any, room: tuple[int, int], zoom: tuple[int, ...], quality: int) -> Any:
    """The part of the picture zoomed in on - counted from the bottom - made to fill the room;
    one scaled since it was last drawn is left as that made it."""
    from .picture import scaled

    rgba = prim.get("rgba")
    if prim.get("as_it_is", False):
        return rgba
    x, y, wide, tall = zoom
    top = rgba.shape[0] - tall - y
    return scaled(rgba[top : top + tall, x : x + wide], *room, quality)


def _room(scene: Any, expanded: bool) -> tuple[int, int]:
    """The pixels of the pad, or those within its margins."""
    width, height = (_nearest(side) for side in scene.pixels)
    if expanded:
        return width, height
    left, right, bottom, top = scene.pad.margins
    return int(width * (1.0 - left - right) + 0.5), int(height * (1.0 - bottom - top) + 0.5)


def _proportioned(room: tuple[int, int], wide: int, tall: int) -> tuple[int, int]:
    """The most of the room that has the proportions of what is shown."""
    width, height = room
    if width / wide < height / tall:
        return width, int(float(tall) * width / wide)
    return int(float(wide) * height / tall), height


#: How far inside its pixels a picture is laid: matplotlib before 3.11 rounds a picture's
#: size up, and one a rounding over 100 pixels would be stretched to 101.
INSIDE = 0.001


def _lay(scene: Any, rgba: Any, left: int, top: int) -> None:
    """The picture with its top left corner at a pixel of the canvas, a pixel to each."""
    limits = scene.ax.get_xlim(), scene.ax.get_ylim()
    height, width = rgba.shape[:2]
    inside = (left + INSIDE, left + width - INSIDE, top + height - INSIDE, top + INSIDE)
    scene.ax.imshow(rgba, extent=inside, interpolation="nearest",
                    transform=scene.display, aspect="auto", zorder=scene.layer(),
                    clip_on=False)  # fmt: skip
    scene.ax.set_xlim(limits[0])
    scene.ax.set_ylim(limits[1])


def _scale(scene: Any, prim: Any, drawn: Drawing) -> None:
    """The palette from its last colour down to its first, a tenth of the right margin from
    the picture and a third of it wide, with an axis up its right side."""
    from .picture import DOWN, GOOD, gradient

    x1, y1, x2, y2 = _range(scene)
    margins = scene.pad.margins
    corner = scene.pixel(0.0, 1.0)
    margin = scene.pixels[0] * margins[1]
    # ROOT counts the gap from the canvas's side and not the pad's, as the next pads show
    gap, width = _nearest(corner[0] + margin) // 10, _nearest(margin) // 3
    left = drawn.width + _nearest(corner[0] + scene.pixels[0] * margins[0]) + gap
    top = _nearest(scene.pixel(0.0, (1.0 - y1) / (y2 - y1))[1])
    _lay(scene, gradient(width, drawn.height, _stops(prim.get("palette")), DOWN,
                         int(prim.get("fImageQuality", GOOD))), left, top)  # fmt: skip
    across = x1 + (left + width - corner[0]) / scene.pixels[0] * (x2 - x1)
    low, high = (y2 - (pixel - corner[1]) / scene.pixels[1] * (y2 - y1)
                 for pixel in (top + drawn.height, top + 1))  # fmt: skip
    gaxis(scene, Primitive("TGaxis", {
        "fX1": across, "fY1": low, "fX2": across, "fY2": high, "fNdiv": 510, "fChopt": "+L",
        "fWmin": float(prim.get("fMinValue", 0.0)), "fWmax": float(prim.get("fMaxValue", 1.0)),
    }), "")  # fmt: skip


def _stops(palette: Any) -> list[tuple[float, tuple[int, int, int, int]]]:
    """A palette's places and colours from the top down."""
    channels = [np.asarray(palette[name], np.int64) >> 8
                for name in ("fColorRed", "fColorGreen", "fColorBlue")]  # fmt: skip
    colours = np.stack([*channels, np.full_like(channels[0], 255)], axis=-1)
    places = 1 - np.asarray(palette["fPoints"], float)
    return [(float(place), tuple(colour)) for place, colour in
            zip(places[::-1], colours[::-1].tolist(), strict=True)]  # fmt: skip


#: The painter of each picture class.
IMAGES = {"TASImage": paint_image}
