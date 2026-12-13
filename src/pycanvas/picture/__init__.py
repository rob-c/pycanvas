"""Pictures as they are worked on: read and written, drawn on, laid over one another.

A picture is an array of bytes, rows from the top, each pixel red, green, blue and opacity.
The arithmetic is libAfterImage's, whole number for whole number, so that a picture made by a
chain of these is the one that library would have made.
"""

from __future__ import annotations

from .bevel import Bevel, bevelled
from .colourmap import Reduced, reduced
from .edit import (
    cropped,
    draw_line,
    fill_rectangle,
    mirrored,
    recoloured,
    tiled,
    turned,
)
from .files import read, write, xpm
from .gradient import ACROSS, DOWN, FALLING, RISING, gradient
from .lettering import draw_text
from .levels import BEST, DRAFT, GOOD, POOR
from .merge import laid_over, way_named
from .names import colour_named
from .scale import scaled

__all__ = [
    "ACROSS", "BEST", "Bevel", "DOWN", "DRAFT", "FALLING", "GOOD", "POOR", "RISING", "Reduced",
    "bevelled", "colour_named", "cropped", "draw_line", "draw_text", "fill_rectangle", "gradient",
    "laid_over", "mirrored", "read", "recoloured", "reduced", "scaled", "tiled", "turned",
    "way_named", "write", "xpm",
]  # fmt: skip
