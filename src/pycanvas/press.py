"""A string of glyphs pressed into the picture's own pixels, as ``TASImage`` presses them.

``TASImage::DrawText`` does not hand its glyphs to a compositor: each glyph's
outline is moved to where the pen has reached - in FreeType's 64ths of a
pixel, fraction and all - then rendered to a map of how much of each pixel
it covers, and that map is folded into the picture in five shades and no
more. A shade is a step of the way from the colour of the text to the mean
of what it is written over, taken over the whole box the glyph covers, in
whole numbers; where the text's colour has no opacity the pixel becomes that
shade outright, and where it has some, it is laid over what is there with
the opacity's own arithmetic. A pixel outside the pad is left alone, as
ROOT's clip leaves it.

Falling short of that - a text at an angle, or a renderer that keeps no
pixels to write into, or no FreeType of the engine's own to render with -
the string is drawn as matplotlib draws text, which is close but not the
same, by a pixel and a shade almost everywhere.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from .fonts import Place, face_of, places
from .scene import Scene

__all__ = ["Press", "quantise", "ramp"]

#: How much FreeType's 26.6 numbers count to a pixel.
PART = 64


def ramp(colour: tuple[int, ...], back: tuple[int, ...]) -> Any:
    """The five shades a glyph's coverage becomes: the whole way from the mean of what it
    is written over, in ``back``, to the colour of the text, in ``colour``.

    ``TASImage::DrawGlyph`` works each step out in whole numbers,
    ``(colour * step + back * (4 - step)) >> 2``, so a step is the shade below its
    fraction, as ROOT's is.
    """
    steps = np.arange(5)[:, None]
    ink = np.asarray(colour, dtype=np.int64)[None, :]
    under = np.asarray(back, dtype=np.int64)[None, :]
    return (ink * steps + under * (4 - steps)) >> 2


def quantise(cover: Any) -> Any:
    """A glyph's map of coverage, out of 255, as the shade of the ramp each pixel takes.

    ``TASImage::DrawGlyph`` makes a coverage of ``c`` the step
    ``min(4, ((c + 10) * 5) >> 8)``, which leaves the least coverage nothing at all.
    """
    return np.minimum(((cover.astype(np.int64) + 10) * 5) >> 8, 4)


@functools.cache
def _freetype() -> Any:
    """FreeType of the engine's own, or ``None`` where it is not installed."""
    try:
        import freetype
    except ImportError:  # the fallback draws the string as matplotlib draws text
        return None
    return freetype


@functools.lru_cache(maxsize=64)
def _face(path: str) -> Any:
    """The face in ``path``, kept for the glyphs it renders, one at a time."""
    return _freetype().Face(path)  # type: ignore[no-any-return]


def _coverage(one: Place, path: str, em: int) -> tuple[Any, int, int]:
    """One glyph rendered as ROOT renders it: its outline moved to where the pen reached
    it, fraction of a pixel included, then ``FT_Render_Glyph``'s map of how much of each
    pixel it covers, with the map's left and top from the origin.

    The glyph is taken out of the face's own slot as one of its own - ``FT_Get_Glyph`` -
    and rendered where the pen reached it, its origin given to ``FT_Glyph_To_Bitmap`` as
    a vector in FreeType's own fixed point, which no raw call of the library needs. The
    fraction of the pen lands in the map's edges, which is what a glyph drawn at a whole
    pixel differs by; the map's left and top are its box, as the bitmap glyph keeps them.
    """
    freetype = _freetype()
    face = _face(path)
    face.set_char_size(em * PART, em * PART, 72, 72)
    face.load_glyph(one.index, freetype.FT_LOAD_NO_HINTING)
    glyph = face.glyph.get_glyph()  # held: a bitmap taken of a glyph no one keeps is empty
    drawn = glyph.to_bitmap(freetype.FT_RENDER_MODE_NORMAL, freetype.Vector(one.pen, 0))
    bitmap = drawn.bitmap
    rows, pitch, wide = bitmap.rows, bitmap.pitch, bitmap.width
    flat = np.frombuffer(bytes(bitmap.buffer), dtype=np.uint8)
    cover = flat.reshape(rows, pitch)[:, :wide] if rows else np.zeros((0, max(wide, 1)), "u1")
    return cover, drawn.left, drawn.top


def _picture(renderer: Any) -> Any:
    """The pixels a renderer keeps, as rows of RGBA bytes, or ``None`` where it keeps none.

    Writing into what this returns is writing into the picture itself: it is the buffer
    the renderer will hand whoever asked for it, not a copy of it.
    """
    if not hasattr(renderer, "buffer_rgba"):
        return None
    picture = np.asarray(renderer.buffer_rgba())
    return picture if picture.flags.writeable else None


def _ink(colour: Any) -> tuple[tuple[int, int, int], int]:
    """A matplotlib colour as ROOT's whole numbers: its channels, and its opacity."""
    from matplotlib.colors import to_rgba

    red, green, blue, alpha = (round(float(level) * 255) for level in to_rgba(colour))
    return (red, green, blue), alpha


def _whole(value: Any) -> int:
    """A point of a transform as the picture's whole pixel it falls in."""
    return round(float(value))


@functools.cache
def _stamped() -> Any:
    """The artist that presses glyphs, made once matplotlib is there to be drawn by.

    matplotlib is an extra of this engine's, so the artist cannot be a subclass at
    import; this makes the one class the first string drawn needs, and every string
    after it an instance of the same.
    """
    from matplotlib.artist import Artist

    class Stamped(Artist):  # type: ignore[misc]
        """One string of ROOT's glyphs, pressed into the picture's own pixels."""

        def __init__(self, owner: Press, make: Callable[[], Any]) -> None:
            super().__init__()
            self.owner, self.make = owner, make
            self.set_transform(owner.scene.display)
            self.set_zorder(owner.height)
            self.set_clip_on(False)

        def draw(self, renderer: Any) -> None:
            freetype = _freetype()
            picture = _picture(renderer) if freetype is not None else None
            if picture is None or self.owner.angle:
                drawn = self.make()
                drawn.set_figure(self.owner.scene.figure)
                drawn.draw(renderer)
                return
            self.owner.press(freetype, picture, renderer)

    return Stamped


class Press:
    """A string laid out and ready to be pressed into the pixels of whatever renders it.

    Made where a string was drawn as a text artist before, this holds what
    :func:`~.text.glyphs` worked out - the string, where its origin falls, its font and
    its pixel and colour - and a way of making the artist it stands in for. Drawn, it
    presses the string's glyphs over the picture at the height it was given, or falls
    back to that artist where the picture cannot be written into.
    """

    def __init__(
        self,
        scene: Scene,
        text: str,
        at: tuple[int, int],
        font: int,
        em: int,
        colour: Any,
        angle: float,
        height: float,
        make: Callable[[], Any],
    ) -> None:
        self.scene, self.text = scene, text
        self.at, self.font, self.em = at, int(font), int(em)
        self.colour, self.angle, self.height = colour, float(angle), height
        self.artist = _stamped()(self, make)

    def __getattr__(self, name: str) -> Any:
        """The artist's own faces, so the string is added and drawn as any artist is."""
        return getattr(self.artist, name)

    def press(self, freetype: Any, picture: Any, renderer: Any) -> None:
        """The string's glyphs pressed into ``picture``, ROOT's shades and ROOT's clip.

        Each glyph is rendered where the pen reached it and folded in over the mean of
        what its own box holds, so a glyph stands over whatever was drawn before it and
        the one after over it, as ROOT's painting order has it.
        """
        along, up, clip = self._placed(renderer)
        ink, alpha = _ink(self.colour)
        path = face_of(self.font, self.text)
        for one in places(self.text, self.font, self.em):
            cover, left, top = _coverage(one, path, self.em)
            _fold(picture, cover, (along + left, up - top), ink, alpha, clip)

    def _placed(self, renderer: Any) -> tuple[int, int, tuple[int, int, int, int]]:
        """The string's origin as the picture's own pixels, and the pad's box there too."""
        turned = self.artist.get_transform().transform
        across, down = turned(self.at)
        origin = (_whole(across), _whole(renderer.height - down))
        box = self.scene.box
        near = turned((box[0] * self.scene.canvas[0], (1 - box[1] - box[3]) * self.scene.canvas[1]))
        far = turned(
            ((box[0] + box[2]) * self.scene.canvas[0], (1 - box[1]) * self.scene.canvas[1])
        )
        left, right = _whole(min(near[0], far[0])), _whole(max(near[0], far[0]))
        top, bottom = _whole(renderer.height - max(near[1], far[1])), \
            _whole(renderer.height - min(near[1], far[1]))
        return (*origin, (left, top, right, bottom))


def _fold(
    picture: Any, cover: Any, at: tuple[int, int], ink: tuple[int, int, int],
    alpha: int, clip: tuple[int, int, int, int],
) -> None:
    """One glyph's coverage folded into the picture at ``at``: its box's own mean taken
    first, then each pixel of it given its shade of the ramp, or laid over where the
    text has opacity of its own.

    No pixel outside the picture or the pad is written, as ``TASImage::DrawGlyph`` leaves
    them; the mean is taken over the whole box, as ROOT's is, even where its pixels
    are outside both.
    """
    rows, wide = cover.shape
    if not rows or not wide:
        return
    height, breadth = picture.shape[:2]
    across, down = np.meshgrid(np.arange(wide), np.arange(rows))
    columns, Lines = at[0] + across, at[1] + down
    within = (columns >= 0) & (columns < breadth) & (Lines >= 0) & (Lines < height)
    seen = picture.reshape(-1, picture.shape[2])[Lines[within] * breadth + columns[within], :3]
    mean = seen.sum(axis=0, dtype=np.int64) // (rows * wide)
    steps = quantise(cover)
    shades = ramp(ink, tuple(int(level) for level in mean))
    written = (
        within
        & (columns >= clip[0]) & (columns < clip[2])
        & (Lines >= clip[1]) & (Lines < clip[3])
        & (steps > 0)
    )  # fmt: skip
    rows_at, columns_at = Lines[written], columns[written]
    if alpha >= 255:  # the picture has no opacity of its own to keep
        picture[rows_at, columns_at, :3] = shades[steps[written]]
        picture[rows_at, columns_at, 3] = 255
        return
    under = picture[rows_at, columns_at, :3].astype(np.int64)
    laid = (under * (255 - alpha) + np.asarray(ink, dtype=np.int64) * alpha) >> 8
    was = picture[rows_at, columns_at, 3].astype(np.int64)
    picture[rows_at, columns_at, :3] = laid
    picture[rows_at, columns_at, 3] = ((was * (255 - alpha)) >> 8) + alpha
