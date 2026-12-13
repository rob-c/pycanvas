"""Pictures read from files and written to them.

Pillow knows the formats, and is asked for only when a file is read or written. What it does
not settle is done here as libAfterImage does it: which 255 or 512 colours a GIF or an XPM is
given, how an XPM is laid out, and which kind of TIFF is written.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .. import errors
from .colourmap import Reduced, reduced

__all__ = ["KINDS", "read", "write", "xpm"]

#: Each kind of file that is written, by its name here and Pillow's.
KINDS = {"png": "PNG", "jpeg": "JPEG", "gif": "GIF", "xpm": "XPM", "bmp": "BMP", "tiff": "TIFF"}

#: The characters an XPM names its colours with, in the library's order.
LETTERS = (" .XoO+@#$%&*=-;:>,<1234567890qwertyuipasdfghjklzxcvbnmMNBVCZASDFGHJKLPIUYTREWQ"
           "!~^/()_`'][{}|")  # fmt: skip


def _pillow() -> Any:
    try:
        from PIL import Image
    except ImportError:
        raise errors.unsupported_error(
            "Reading or writing a picture file needs Pillow, which is not installed: "
            "pip install Pillow"
        ) from None
    return Image


def read(path: str | Path) -> Any:
    """A file's picture as an array of RGBA bytes, top row first. A file that is not one is
    refused with Pillow's ``OSError``."""
    with _pillow().open(path) as picture:
        return np.array(picture.convert("RGBA"))


def write(path: str | Path, rgba: Any, kind: str, quality: int = 0) -> None:
    """The picture as a file of one of :data:`KINDS`. ``quality`` is a JPEG's, 0 for the
    usual; a TIFF is compressed as a JPEG is unless it is over 50."""
    if kind == "xpm":
        Path(path).write_text(xpm(rgba))
    elif kind == "tiff" and quality <= 50:
        Path(path).write_bytes(_tiff_of_a_jpeg(rgba))
    else:
        _save(path, rgba, kind, quality)


def _save(path: str | Path, rgba: Any, kind: str, quality: int) -> None:
    pixels = np.ascontiguousarray(rgba)
    image = _pillow().fromarray(pixels if _seen_through(pixels, kind) else pixels[..., :3].copy())
    options: dict[str, Any] = {}
    if kind == "gif":
        image, options = _few(reduced(pixels, 255, dither=0, threshold=0))
    elif kind == "jpeg" and quality > 0:
        options = {"quality": min(quality, 100)}
    image.save(path, KINDS[kind], **options)


def _seen_through(pixels: Any, kind: str) -> bool:
    """Whether a file keeps the picture's opacity: where it can, and any pixel lacks some."""
    return kind in ("png", "tiff") and bool((pixels[..., 3] != 255).any())


def _tiff_of_a_jpeg(rgba: Any) -> bytes:
    """A TIFF whose one strip is a JPEG of the best quality, its colour at half the size: the
    kind the TIFF library makes for libAfterImage, and Pillow has no way to ask it for."""
    stream = io.BytesIO()
    _pillow().fromarray(np.ascontiguousarray(rgba[..., :3])).save(
        stream, "JPEG", quality=100, subsampling="4:2:0")  # fmt: skip
    jpeg = stream.getvalue()
    height, width = rgba.shape[:2]
    short, long = 3, 4
    # The strip is first, after the header; then the three depths, and then the directory.
    depths = 8 + len(jpeg) + len(jpeg) % 2
    entries = [(256, long, 1, width), (257, long, 1, height), (258, short, 3, depths),
               (259, short, 1, 7), (262, short, 1, 6), (273, long, 1, 8), (274, short, 1, 1),
               (277, short, 1, 3), (278, long, 1, height), (279, long, 1, len(jpeg)),
               (284, short, 1, 1)]  # fmt: skip
    directory = struct.pack("<H", len(entries))
    directory += b"".join(struct.pack("<HHII", *entry) for entry in entries)
    return (struct.pack("<2sHI", b"II", 42, depths + 6) + jpeg.ljust(depths - 8, b"\0")
            + struct.pack("<3H", 8, 8, 8) + directory + struct.pack("<I", 0))  # fmt: skip


def _few(picture: Reduced) -> tuple[Any, dict[str, Any]]:
    """A picture of at most 255 colours, as Pillow's own with its table in order."""
    image = _pillow().fromarray(picture.pixels.astype(np.uint8))
    image.putpalette(picture.colours.tobytes())
    return image, {"optimize": False}


def xpm(rgba: Any) -> str:
    """The picture as an XPM: 512 colours at most, each named by as few characters as do."""
    picture = reduced(rgba, 512)
    count = len(picture.colours) + picture.transparent
    wide = 1
    while len(LETTERS) ** wide < count:
        wide += 1
    names = [_name(at, wide) for at in range(len(picture.colours) + 1)]
    table = [f'"{name} c #{red:02X}{green:02X}{blue:02X}",\n'
             for name, (red, green, blue) in zip(names[:-1], picture.colours.tolist(),
                                                 strict=True)]  # fmt: skip
    if picture.transparent:
        table.append(f'"{names[-1]} c None",\n')
    rows = ['"' + "".join(map(names.__getitem__, row)) + '"' for row in picture.pixels.tolist()]
    height, width = picture.pixels.shape
    return ("/* XPM */\nstatic char *asxpm[] = {\n/* columns rows colors chars-per-pixel */\n"
            f'"{width} {height} {count} {wide}",\n{"".join(table)}' + ",\n".join(rows) + "\n};\n")


def _name(number: int, wide: int) -> str:
    """A colour's number in digits of :data:`LETTERS`, the greatest first."""
    digits = ""
    for _ in range(wide):
        number, digit = divmod(number, len(LETTERS))
        digits = LETTERS[digit] + digits
    return digits
