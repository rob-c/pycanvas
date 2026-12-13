"""The things a pad draws that are data: histograms, graphs, stacks and functions.

Each is drawn the way :mod:`xrdroot.plot` draws it - the same option read
the same way, the same attributes read off the object, the same layers -
by asking it for the :func:`~xrdroot.plot.picture` of the object and the
option the pad kept, and drawing the layers onto the pad's axes. The frame
is the pad's, not the picture's: its range, scales and titles are set
from the pad, so what a histogram drawn ``SAME`` would say about them does
not change the frame the first one drew.

Round that, a canvas adds what ROOT's pad adds. A ``COLZ`` scale goes where
its ``TPaletteAxis`` was, or in the pad's right margin, rather than taking
room from the frame. The stats box a histogram saved is drawn with the lines
it was saved with, and one saved without is given ``gStyle``'s. A
multigraph draws each graph by the option it was added with. The colours a
canvas saved are the ones its data is drawn in.

What the picture refuses - an option ROOT takes that is not drawn here,
``SCAT`` or ``LEGO`` on axes without depth - is drawn as the object would
be without it, and said in the canvas's warning; a three-dimensional
histogram, or a function that cannot be worked out here, is left out and
said too.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from pyfit.function import Function
from pyfit.graph import Graph
from pyfit.graph2d import Graph2D
from pyfit.scatterplot import ScatterPlot
from pyfit.stacks import MultiGraph, Stack
from pyhist.efficiency import Efficiency
from pyhist.hist import Histogram
from pymultiplot import picture
from pymultiplot.backends.withmatplotlib import DRAWN
from pymultiplot.model import Contour, Curve, Dots, Frame, Labels, Mesh, Picture

from . import errors as _errors
from .colourlevels import (
    CONTOURS,
    UNSET_LEVEL,
    USER_CONTOUR,
    Levels,
    cells_of,
    levels_of,
    paint_cells,
)
from .contour import paint_contour_lines
from .contourfill import paint_contour_areas, paint_contour_bands
from .datapaint import PAINTED, paint_zone, pixels_of
from .latex import paint_latex
from .legobox import paint_h3_boxes
from .model import lookup
from .options import histogram_option, strip_same
from .paletteaxis import paint_scale
from .paves import stats_box
from .scene import Scene
from .statbox import default_stats, shows_stats

__all__ = ["DATA", "paint_data"]

#: ``PaintText``'s: ``gStyle``'s text font, how high a number is for each unit of the markers'
#: size, and how far it stands above a bin's top - these two as fractions of the pad.
TEXT_FONT, TEXT_SIZE, TEXT_LIFT = 62, 0.02, 0.004
#: The attributes whose colour a canvas may have saved, and the keyword each is.
COLOURED = (("fLineColor", "color"), ("fMarkerColor", "markercolor"))


# -- a picture, drawn onto the pad -------------------------------------------------


def _saved_colours(scene: Scene, obj: Any) -> dict[str, Any]:
    """The keywords that draw ``obj`` in the colours its canvas saved, where it saved any."""
    saved = scene.colors.saved
    style: dict[str, Any] = {}
    for member, keyword in COLOURED:
        index = lookup(obj, member)
        if index is not None and int(index) in saved:
            style[keyword] = scene.colors.hexed(index)
    if "color" in style:  # which is the markers' too, where they are given none of their own
        style.setdefault("markercolor", scene.colors.hexed(lookup(obj, "fMarkerColor", 1)))
    if _filled(obj) in saved:
        style["fill"] = scene.colors.hexed(_filled(obj))
    if scene.colors.palette:
        style["palette"] = scene.colors.colormap()
    return style


def _filled(obj: Any) -> int | None:
    """The colour ``obj`` is filled with, if it is: colour 0 is no fill, saved or not."""
    styled = int(lookup(obj, "fFillStyle", 0) or 0)
    return (int(lookup(obj, "fFillColor") or 0) or None) if styled else None


def _pad_default(obj: Any, option: str) -> str:
    """ROOT's pad paints a 2-D histogram given no option as ``COL``, with no colour scale:
    ``THistPainter``'s default since 6.30. The plots of :mod:`xrdroot.plot` add the scale
    to say what the colours mean; a pad is drawn as ROOT draws it. ``CJUST`` is of the scale,
    which the pad paints, and ``COL2`` is ``COL`` by another algorithm."""
    if not str(getattr(obj, "classname", "")).startswith(("TH2", "TProfile2D")):
        return option
    option = re.sub("CJUST", "", re.sub("(COLZ?)2", r"\1", option, flags=re.I), flags=re.I)
    if option.strip().upper() == "SAME":
        return "COL SAME"
    return option if option.strip() else "COL"


def _pictured(scene: Scene, obj: Any, option: str) -> Picture | None:
    """The picture of ``obj`` drawn with ``option``, or as it would be without it.

    An option the picture refuses is said in the warning, and the object is
    drawn as it is with no option but ``SAME``; one that cannot be drawn at
    all is left out, and said.
    """
    style = _saved_colours(scene, obj)
    option = _pad_default(obj, option)
    try:
        return picture(obj, option, style)
    except ValueError as why:
        scene.skipped.append(f"{_named(obj)} drawn without its option {option!r} ({why})")
    except _errors.recoverable_errors() as why:
        scene.skipped.append(f"{_named(obj)} ({why})")
        return None
    return picture(obj, _plain(option), style)


def _plain(option: str) -> str:
    """What an object is drawn with when its own option cannot be: nothing but ``SAME``."""
    return "SAME" if "SAME" in option.upper() else ""


def _named(obj: Any) -> str:
    """How a warning names what it leaves out: its class and its name, as ROOT would print them."""
    return f"{obj.classname} {obj.name!r}"


def _draw(scene: Scene, obj: Any, drawn: Picture) -> None:
    """The picture's layers onto the pad's axes, whose range and scales stay the pad's."""
    ax = scene.ax
    limits = ax.get_xlim(), ax.get_ylim()
    frame = Frame(logz=scene.pad.logz)
    for index, layer in enumerate(drawn.layers):
        if _painted(scene, layer, obj):
            continue
        DRAWN[type(layer)](ax, layer, frame, drawn.native if index == 0 else {})
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])


def _paint(scene: Scene, obj: Any, option: str) -> None:
    """``obj`` by ``option``, as :mod:`xrdroot.plot` pictures it, if it can be drawn at all."""
    drawn = _pictured(scene, obj, option)
    if drawn is None:
        return
    if drawn.deep and option != _plain(option):  # LEGO and SURF, on the flat axes of a pad
        scene.skipped.append(
            f"{_named(obj)} drawn without its option {option!r} (it draws in three "
            f"dimensions, and a pad's axes have two)"
        )
        drawn = picture(obj, _plain(option), _saved_colours(scene, obj))
    scene.shading = _gradient_fill(scene, obj)
    try:
        _draw(scene, obj, drawn)
    finally:
        scene.shading = None


def _gradient_fill(scene: Scene, obj: Any) -> int | None:
    """The object's fill colour when it is a gradient the canvas saved, for its areas to be
    shaded by; the picture's layers carry only the colour it resolves to."""
    index = lookup(obj, "fFillColor")
    return int(index) if index is not None and int(index) in scene.colors.gradients else None


def _painted(scene: Scene, layer: Any, obj: Any) -> bool:
    """A layer the pad paints in pixels itself, as ROOT's painters do; whether it was one."""
    for kind, paint in SCALED:
        if isinstance(layer, kind):
            paint(scene, layer, obj)
            return True
    if type(layer) not in PAINTED:
        return False
    if isinstance(layer, Curve) and isinstance(obj, Graph):
        paint_zone(scene, layer)
    painter = cast("Callable[[Scene, Any], None]", PAINTED[type(layer)])
    painter(scene, layer)
    if isinstance(layer, Dots) and layer.scale is not None:
        _dots_scale(scene, layer, obj)
    return True


def _shaded(scene: Scene, layer: Mesh, obj: Any) -> None:
    """``COL``: the cells in their levels' colours, and ``COLZ``'s scale beside them.

    One drawn ``SAME`` is shaded on the scale of the first two-dimensional histogram of the
    pad, as ROOT shades it.
    """
    cells = cells_of(obj, layer)
    first = _scale_owner(scene, obj)
    values = cells.values if first is obj else cells_of(first, layer).values
    levels = _levels(scene, first, values)
    if levels is not None:
        paint_cells(scene, cells, levels)
    if layer.scale:
        _scale_beside(scene, obj, values)


def _contoured(scene: Scene, layer: Contour, obj: Any) -> None:
    """``CONT``: each level's lines, or what they go round filled, and ``CONTZ``'s scale."""
    values = np.asarray(layer.values, float)
    levels = _levels(scene, obj, values)
    if levels is None:
        return
    if layer.mode:
        paint_contour_lines(scene, layer, levels)
    elif "CONT4" in _option_of(scene, obj):
        paint_contour_bands(scene, layer, levels)
    else:
        paint_contour_areas(scene, layer, levels)
    if layer.scale:
        _scale_beside(scene, obj, values)


def _labelled(scene: Scene, layer: Labels, obj: Any) -> None:
    """``TEXT``: ``PaintText``'s numbers in ``gStyle``'s text font and the markers' colour, two
    hundredths of the pad high for each of the markers' size - in the middle of a cell, or
    just over the top of a bin of a histogram of one axis, where they stand on end unless the
    option says an angle."""
    flat = len(getattr(obj, "axes", "xy")) == 1
    angle = 90.0 if flat and not re.search(r"TEXT\d", _option_of(scene, obj)) else layer.angle
    align = {0.0: 21, 90.0: 12}.get(angle, 11) if flat else 22
    attributes = {"font": TEXT_FONT, "size": TEXT_SIZE * float(lookup(obj, "fMarkerSize", 1.0)),
                  "color": int(lookup(obj, "fMarkerColor", 1)), "align": align,
                  "angle": angle}  # fmt: skip
    (xmin, xmax), (ymin, ymax) = scene.ax.get_xlim(), scene.ax.get_ylim()
    places = pixels_of(scene, layer.x, layer.y)
    places[:, 1] -= (TEXT_LIFT if flat else 0.0) * scene.pixels[1]
    for x, y, place, text in zip(layer.x, layer.y, places, _texts(scene, layer), strict=True):
        if xmin <= x <= xmax and ymin <= y <= ymax:
            paint_latex(scene, text, (float(place[0]), float(place[1])), attributes)


def _texts(scene: Scene, layer: Labels) -> tuple[str, ...]:
    """The numbers as ``gStyle``'s ``fPaintTextFormat`` writes them, which a live pad brings
    with it as it does its style's number of contours; as they come, where it brings none."""
    form = scene.pad.get("fPaintTextFormat")
    if form is None or not layer.values:
        return layer.texts
    return tuple(f"%{form}" % value for value in layer.values)


#: The layers the pad paints by what they were made from, as well as by what they are.
SCALED: tuple[tuple[type, Callable[[Scene, Any, Any], None]], ...] = (
    (Mesh, _shaded), (Contour, _contoured), (Labels, _labelled),
)  # fmt: skip


def _option_of(scene: Scene, obj: Any) -> str:
    """The option the pad draws ``obj`` with, in capitals; none for what it only drew with."""
    drawn = next((option for one, option in scene.pad.primitives if one is obj), "")
    return str(drawn).upper()


def _levels(scene: Scene, obj: Any, values: Any) -> Levels | None:
    """The levels of ``values``, as many as the session's ``gStyle`` makes where ``obj`` says
    nothing: a live pad brings its number with it."""
    return levels_of(obj, values, scene.pad.logz, int(scene.pad.get("fNumberContours", CONTOURS)))


def _scale_beside(scene: Scene, obj: Any, values: Any) -> None:
    """``Z``: the scale of what ``obj`` was drawn in, as long as its values have one."""
    levels = _levels(scene, obj, values)
    if levels is not None:
        paint_scale(scene, levels, lookup(obj, "fZaxis") or {}, _saved_scale(scene, obj),
                    "CJUST" in _option_of(scene, obj))  # fmt: skip


def _scale_owner(scene: Scene, obj: Any) -> Any:
    """What the colours of ``obj`` are measured by: itself, or what it is drawn ``SAME`` as."""
    for one, option in scene.pad.primitives:
        if one is obj and "SAME" not in str(option).upper():
            return obj
        if isinstance(one, Histogram) and len(one.axes) == 2:
            return one
    return obj


def _saved_scale(scene: Scene, obj: Any) -> Any:
    """The ``TPaletteAxis`` of ``obj``, once it was drawn with one: kept among its functions,
    or drawn in the pad."""
    held = [one for one in getattr(obj, "functions", []) if _is_scale(one)]
    beside = [one for one, _ in scene.pad.primitives if _is_scale(one)]
    return next((one for one in [*held, *beside] if lookup(one, "fH", obj) is obj), None)


def _is_scale(one: Any) -> bool:
    return getattr(one, "classname", "") == "TPaletteAxis"


def _dots_scale(scene: Scene, layer: Dots, obj: Any) -> None:
    """The scale of points coloured by a value: a ``TScatter``'s, as fine as its palette is."""
    low, high = layer.scale or (0.0, 1.0)
    count = len(scene.colors.colormap().colors)
    paint_scale(scene, Levels(low, high, count, (), False), lookup(obj, "fZaxis") or {},
                _saved_scale(scene, obj))  # fmt: skip


# -- what ROOT hangs on what it draws -------------------------------------------------


def _stats(scene: Scene, obj: Any, option: str) -> None:
    """The stats box saved with ``obj``, or ``gStyle``'s for a histogram saved with none.

    The frame and its axes are kept below it first, as ``THistPainter`` paints them
    before the box.
    """
    scene.keep_frame(obj)
    saved = [one for one in obj.functions if getattr(one, "classname", "") == "TPaveStats"]
    for box in saved:
        stats_box(scene, box, "")
    if not saved and _stats_made(scene, obj, option):
        default_stats(scene, obj)


def _stats_made(scene: Scene, obj: Any, option: str) -> bool:
    """Whether drawing ``obj`` now would make a stats box, as ROOT does for a histogram.

    A pad drawn before it was saved kept the box it made, if any, so this
    is only for one saved without being drawn.
    """
    return isinstance(obj, Histogram) and not scene.pad.painted and shows_stats(obj, option)


# -- each kind of data ----------------------------------------------------------------


def paint_histogram(scene: Scene, h: Histogram, option: str) -> None:
    """A histogram by its draw option, with its stats box: in three dimensions for ``LEGO``
    and ``SURF``, and a histogram of three as its boxes or its isosurface."""
    from .legoplot import three_d_kind

    upper = option.upper()
    if "AXIS" in upper:
        if "SAME" in upper:
            scene.raise_frame(h)  # the owner's axes painted again, over what came between
        return  # The frame painter supplies axes; neither bins nor statistics are drawn.
    if len(h.axes) > 2:
        if not _boxed(upper):
            scene.skipped.append(f"{_named(h)} (only LEGO, BOX and ISO draw three dimensions here)")
            return
        scene.solid = True
        paint_h3_boxes(scene, h, option)
    elif len(h.axes) == 2 and three_d_kind(option):
        scene.solid = True
        _in_depth(scene, h, option)
    else:
        _paint(scene, h, option)
    _stats(scene, h, option)


def _in_depth(scene: Scene, h: Histogram, option: str) -> None:
    """``LEGO`` or ``SURF``, with ``Z`` and the scale of its colours beside it."""
    from .legoplot import paint_three_d

    paint_three_d(scene, h, option)
    if "Z" in histogram_option(option):
        _scale_beside(scene, h, np.asarray(h.values(), float))


def _boxed(upper: str) -> bool:
    """Whether a three-dimensional histogram's option draws its box: ``LEGO``, ``BOX``, ``ISO``."""
    return any(word in upper for word in ("LEGO", "BOX", "ISO")) and "SAME" not in upper


def paint_graph(scene: Scene, g: Graph, option: str) -> None:
    """A graph, by the letters of its draw option, with the stats box of its fit."""
    _paint(scene, g, option)
    _stats(scene, g, option)


def paint_multigraph(scene: Scene, mg: MultiGraph, option: str) -> None:
    """A ``TMultiGraph``: each graph by its own option, or the multigraph's without its axes.

    ROOT draws a graph added with an option of its own by that option, and
    one added with none by the multigraph's; the fits made to all of them
    together are drawn over them.
    """
    shared = strip_same(option).replace("A", "")
    listed = mg.members.get("fGraphs") or []
    options = list(getattr(listed, "options", [""] * len(mg)))
    for graph, own in zip(mg, options, strict=False):
        paint_graph(scene, graph, (strip_same(own).replace("A", "") or shared) + " SAME")
    for function in mg.functions:
        if isinstance(function, Function):
            paint_function(scene, function, "SAME")


def paint_stack(scene: Scene, stack: Stack, option: str) -> None:
    """A ``THStack``: stacked, the top drawn first so each fill shows, or ``NOSTACK``."""
    _paint(scene, stack, option)


def paint_function(scene: Scene, f: Function, option: str) -> None:
    """A ``TF1`` as a line over its range, a ``TF2`` as its contours - or, ``LEGO`` or
    ``SURF``, as ``TF2::Paint`` draws it: the histogram of it it fills, in its attributes."""
    from .legoplot import three_d_kind

    if f.dimensions == 2 and three_d_kind(option):
        scene.solid = True
        _in_depth(scene, function_surface(f), option)
        return
    _paint(scene, f, option)


def function_surface(f: Function) -> Histogram:
    """``TF2::CreateHistogram``: a ``TH2F`` of the function at the centres of its ``Npx`` by
    ``Npy`` bins, its minimum, maximum and contours, and the function's lines and fills."""
    import copy

    import numpy as np

    (xmin, xmax), (ymin, ymax) = f.range
    nx, ny = int(f._f1.get("fNpx") or 30), int(f.members.get("fNpy") or 30)
    xs = xmin + (np.arange(1, nx + 1) - 0.5) * ((xmax - xmin) / nx)
    ys = ymin + (np.arange(1, ny + 1) - 0.5) * ((ymax - ymin) / ny)
    grid = np.stack([np.repeat(xs, ny), np.tile(ys, nx)], axis=1)
    values = np.asarray(f.evaluate(grid), dtype=np.float32).astype(np.float64)
    edges = (np.linspace(xmin, xmax, nx + 1), np.linspace(ymin, ymax, ny + 1))
    made = Histogram.new("Func", edges, values.reshape(nx, ny), title=f.title, entries=1.0)
    core = made._core
    for name in ("TAttLine", "TAttFill", "TAttMarker", "fMinimum", "fMaximum"):
        core[name] = copy.deepcopy(f._f1[name])
    contour = f.members.get("fContour")
    if contour is not None and len(contour):
        core["fContour"] = np.asarray(contour, dtype=np.float64)
        if contour[0] != UNSET_LEVEL:
            core["TNamed"]["fBits"] = USER_CONTOUR
    return made


def paint_efficiency(scene: Scene, e: Efficiency, option: str) -> None:
    """A ``TEfficiency``: its points and their intervals, or of two axes its shaded grid."""
    _paint(scene, e, option)


def _paint_graph2d(scene: Scene, g: Graph2D, option: str) -> None:
    """A ``TGraph2D``: see :mod:`.graph2d`."""
    from .graph2d import paint_graph2d

    paint_graph2d(scene, g, option)


def _paint_scatterplot(scene: Scene, s: ScatterPlot, option: str) -> None:
    """A ``TScatter`` or ``TScatter2D``: see :mod:`.scatterplot`."""
    from .scatterplot import paint_scatterplot

    paint_scatterplot(scene, s, option)


#: How each kind of data draws, by the Python class it comes back as.
DATA: tuple[tuple[type, Any], ...] = (
    (Histogram, paint_histogram),
    (Efficiency, paint_efficiency),
    (Graph, paint_graph),
    (Graph2D, _paint_graph2d),
    (ScatterPlot, _paint_scatterplot),
    (MultiGraph, paint_multigraph),
    (Stack, paint_stack),
    (Function, paint_function),
)


def paint_data(scene: Scene, obj: Any, option: str) -> bool:
    """Draw ``obj`` if it is data, and say whether it was."""
    for kind, paint in DATA:
        if isinstance(obj, kind):
            paint(scene, obj, option)
            scene.keep_frame(obj)  # a stack or a multigraph: the axes just above its data
            return True
    return False
