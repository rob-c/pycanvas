"""A histogram's stats box, as ``THistPainter::PaintStat`` writes it.

ROOT keeps a histogram's stats box in the histogram's list of functions -
a ``TPaveStats``, saved with the lines it was last drawn with - and, when a
histogram that has none is drawn, makes one from ``gStyle``: the name,
entries, mean and standard deviation (``SetOptStat(1111)``) at the top right
of the pad. A saved box draws the lines it was saved with; this is the
other case, and the lines are worked out the way ROOT works them out,
digit by digit of ``fOptStat`` and of ``fOptFit`` for a fitted histogram -
in ROOT's own order and spelling for one, two and three axes, and for a
profile, which says the mean and spread of what it averages as well.

The spaces are ROOT's too: a box's text is as big as its longest name and
value leave room for, and they count. So is the height, which counts a
digit of 2 as two lines though only one is written.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from pyfit.function import Function
from pyhist.profile import Profile
from pymaths.tails import prob

from .extents import shown_bins
from .model import Primitive, lookup
from .paves import stats_box
from .scene import Scene

__all__ = ["Measure", "default_stats", "fit_lines", "fit_rows", "line_count", "stats_lines",
           "stats_rows"]  # fmt: skip

#: ``gStyle``'s own ``fOptStat`` and ``fOptFit``: a fit is not described
#: unless the session that drew it asked, which it saved in the box.
OPT_STAT = 1111
OPT_FIT = 0
#: What an ``fOptFit`` of 1 stands for.
FIT_USUAL = 111
#: ``gStyle``'s formats of a statistic and of a fit's numbers.
STAT_FORMAT, FIT_FORMAT = "6.4g", "5.4g"
#: ``gStyle``'s place for a stats box: its top right corner and its size, in NDC.
STAT_X, STAT_Y, STAT_W = 0.98, 0.935, 0.2
#: Below how many entries ``PaintStat`` writes them as a whole number.
ENTRIES_WHOLE = 1e7
#: How tall each line of a stats box made from ``gStyle`` is.
STAT_LINE = 0.04
#: ``TH1::kNoStats``: the bit a histogram drawn without a stats box carries.
NO_STATS = 1 << 9
#: ``TF1::kNotDraw``: the bit of a function that is not drawn with its histogram.
NOT_DRAW = 1 << 9

#: A statistic by name - ``"mean"``, ``"std"``, ``"skewness"`` or ``"kurtosis"``, each with an
#: ``"_error"``, and ``"integral"`` and ``"width"``, its integral by its bins' widths - along an
#: axis counted from zero.
Measure = Callable[[str, int], float]


def _measured(h: Any) -> Measure:
    """What a histogram says of itself, over all it was filled with."""

    def measure(what: str, axis: int) -> float:
        if what in ("integral", "width"):
            return float(h.integral(width=what == "width"))
        if what in ("skewness_error", "kurtosis_error"):  # the same along any axis
            return float(getattr(h, what)())
        return float(getattr(h, what)(axis))

    return measure


def _printed(number: float, form: str) -> str:
    """``number`` as C's ``printf`` writes it by ``form``."""
    return str(f"%{form}" % number)


def _entries(number: float) -> str:
    """The entries as ``PaintStat`` writes them: whole below ten million, else ``"14.7g"``."""
    return f"{int(number + 0.5):<7d}" if number < ENTRIES_WHOLE else f"{number:14.7g}"


class _Writer:
    """The lines of one histogram's box, written one after another."""

    def __init__(self, h: Any, measure: Measure, form: str) -> None:
        self.h, self.measure, self.form = h, measure, form
        self.lines: list[str] = []
        self.flat = len(h.axes) == 1

    def one(self, name: str, what: str, axis: int = 0, digit: int = 1) -> None:
        """One statistic, with its error when the digit is two or more."""
        value = _printed(self.measure(what, axis), self.form)
        if digit > 1:
            value += " #pm " + _printed(self.measure(f"{what}_error", axis), self.form)
        self.lines.append(f"{name} = {value}")

    def moment(self, name: str, what: str, digit: int, pad: str = "") -> None:
        """A moment along each axis; ``pad`` is what ROOT leaves after it on one axis."""
        if not digit:
            return
        if self.flat:
            self.one(name + pad, what, 0, digit)
            return
        for axis in range(len(self.h.axes)):
            self.one(f"{name} {'xyz'[axis]}", what, axis, digit)

    def spread(self, name: str, what: str, digit: int, pad: str) -> None:
        """The mean or the deviation, which a profile has of the values it averages too."""
        self.moment(name, what, digit, pad)
        if digit and self.flat and isinstance(self.h, Profile):
            self.one(f"{name} y", what, 1, digit)

    def integral(self, digit: int) -> None:
        """The integral, by the bins' widths when the digit is two on one axis."""
        if digit > 1 and self.flat:
            self.one("Integral(w)", "width")
        elif digit:
            self.one("Integral" + (" " if len(self.h.axes) > 2 else ""), "integral")

    def flow(self, under: int, over: int) -> None:
        """What fell below the axis and above it."""
        cells = self.h.values(flow=True)
        for digit, name, at in ((under, "Underflow", 0), (over, "Overflow ", -1)):
            if digit:
                self.lines.append(f"{name} = {_printed(float(cells[at]), self.form)}")

    def around(self) -> None:
        """What is in range in two dimensions, and in the eight places round it: a line each
        for above, beside and below."""
        cells = self.h.values(flow=True)
        (x0, x1), (y0, y1) = shown_bins(self.h, 0), shown_bins(self.h, 1)
        across = (slice(0, x0 + 1), slice(x0 + 1, x1 + 1), slice(x1 + 1, None))
        for up in (slice(y1 + 1, None), slice(y0 + 1, y1 + 1), slice(0, y0 + 1)):
            told = [f"{float(cells[part, up].sum()):g}" for part in across]
            self.lines.append("|".join(told) + "\n")  # ROOT's line break is in its line too


def _digits(option: int, usual: int, count: int) -> list[int]:
    """An option a decimal digit at a time, the lowest first: 1 stands for the ``usual`` one."""
    option = usual if option == 1 else option
    return [(option // 10**place) % 10 for place in range(count)]


def stats_lines(h: Any, option: int, measure: Measure | None = None,
                form: str = STAT_FORMAT) -> list[str]:  # fmt: skip
    """The lines ``fOptStat`` asks for, as ROOT's painter adds them to the box."""
    name, entries, mean, std, under, over, integral, skew, kurt = _digits(option, OPT_STAT, 9)
    made = _Writer(h, measure or _measured(h), form)
    if name:
        made.lines.append(h.name)
    if entries:
        made.lines.append(f"Entries = {_entries(h.entries)}")
    made.spread("Mean", "mean", mean, " ")
    made.spread("Std Dev", "std", std, "  ")
    if made.flat:
        made.flow(under, over)
    made.integral(integral)
    made.moment("Skewness", "skewness", skew)
    made.moment("Kurtosis", "kurtosis", kurt)
    if len(h.axes) == 2 and (under or over):
        made.around()
    return made.lines


def _rows(lines: list[str]) -> list[tuple[str, str]]:
    """Lines as names and values, without the spaces that only their widths need."""
    parted = (line.partition("=") for line in lines)
    return [(name.strip(), value.strip()) for name, _, value in parted]


def stats_rows(h: Any, option: int) -> list[tuple[str, str]]:
    """The lines ``fOptStat`` asks for, as names and values under the histogram's name."""
    return _rows(stats_lines(h, option))


def line_count(h: Any, option: int, fit: int) -> int:
    """How many lines tall ``PaintStat`` makes a box: as many as each digit of ``fOptStat`` says,
    and for one axis of ``fOptFit``, whatever is then written. With more axes a fit adds
    ``gStyle``'s height of a stats box instead, which is not a number of lines."""
    name, entries, mean, std, under, over, integral, skew, kurt = _digits(option, OPT_STAT, 9)
    axes = _axes(h)
    if axes > 1:
        return name + entries + axes * (mean + std) + integral + (3 if under or over else 0)
    count = name + entries + mean + std + under + over + integral + skew + kurt
    if isinstance(h, Profile):
        count += mean + std
    values, _errors, chi2, probability = _digits(fit, FIT_USUAL, 4)
    count += values + chi2 + probability
    function = _fitted(h, fit)
    if function is None:
        return count
    return count + len(function.parameters) - (len(_held(function)) if values < 2 else 0)


# -- a fit ------------------------------------------------------------------------------


def _fitted(h: Any, option: int) -> Any:
    """The function hung on ``h`` whose fit ``option`` asks to be told of, if there is one."""
    found = [one for one in h.functions if isinstance(one, Function)] if option else []
    return found[0] if found else None


def _axes(h: Any) -> int:
    """How many axes ``h`` has: none, for a graph, whose errors are all in the fit's format."""
    return len(getattr(h, "axes", ()))


def _held(function: Any) -> set[int]:
    """The places of the parameters a fit held still, whose limits ROOT crosses to say so."""
    return {at for at, still in enumerate(function.fixed) if still}


def _error_form(value: float, error: float, form: str) -> str:
    """``GetBestFormat``: the format of an error, to as many decimals as its value shows."""
    shown = _printed(value, form)
    if "e" not in shown:
        return f".{len(shown) - shown.index('.') - 1}f" if "." in shown else ".1f"
    if "+" in shown and error < 1:
        return ".1f"
    return f".{shown.index('e') - shown.find('.') - 1}e"


def fit_lines(h: Any, option: int, form: str = FIT_FORMAT) -> list[str]:
    """What ``fOptFit`` asks to be said of the fit hung on the histogram, if there is one.

    On more than one axis ROOT says it all, whatever the option asks for but none of it.
    """
    function = _fitted(h, option)
    if function is None:
        return []
    many = _axes(h) > 1
    values, errors, chi2, probability = (2, 1, 1, 0) if many else _digits(option, FIT_USUAL, 4)
    lines = _goodness(function.fit_result or {}, chi2, probability, STAT_FORMAT if many else form)
    if values or errors:
        shown = set(range(len(function.parameters))) - (_held(function) if values < 2 else set())
        lines += _parameters(function, shown, form, bool(errors), _axes(h) == 1)
    return lines


def _parameters(function: Any, shown: set[int], form: str, errors: bool,
                best: bool) -> Iterator[str]:  # fmt: skip
    """Each parameter ``shown`` and, asked for, its error: in the fit's format or the ``best``."""
    told = zip(function.parameter_names, function.parameters, function.parameter_errors,
               strict=False)  # fmt: skip
    for at, (name, value, error) in enumerate(told):
        if at in shown:
            how = _error_form(value, error, form) if best else form
            spread = f" #pm {_printed(error, how)}" if errors else ""
            yield f"{name:<8} = {_printed(value, form)}{spread} "


def fit_rows(h: Any, option: int) -> list[tuple[str, str]]:
    """What ``fOptFit`` asks to be said of a fit, as names and values."""
    return _rows(fit_lines(h, option))


def _goodness(result: dict[str, Any], chi2: int, probability: int, form: str) -> list[str]:
    """The fit's chi-square over its degrees of freedom, and its probability, as asked."""
    if "chi2" not in result:
        return []
    ndf = int(result.get("ndf", 0))
    lines = [f"#chi^{{2}} / ndf = {_printed(result['chi2'], form)} / {ndf}"] if chi2 else []
    if probability:
        lines.append(f"Prob  = {_printed(prob(result['chi2'], ndf), form)}")
    return lines


def shows_stats(h: Any, option: str) -> bool:
    """Whether drawing ``h`` with ``option`` makes a stats box, as ``gStyle`` would."""
    if int(lookup(h, "fBits", 0)) & NO_STATS:
        return False
    upper = option.upper()
    return "AXIS" not in upper and ("SAMES" in upper or "SAME" not in upper)


def default_stats(scene: Scene, h: Any) -> None:
    """A stats box for a histogram saved with none, placed and filled from ``gStyle``."""
    lines = stats_lines(h, OPT_STAT) + fit_lines(h, OPT_FIT)
    tall = STAT_LINE * line_count(h, OPT_STAT, OPT_FIT)
    top = STAT_Y - scene.stats * (tall + 0.01)
    corners = {
        "fX1NDC": STAT_X - STAT_W,
        "fY1NDC": top - tall,
        "fX2NDC": STAT_X,
        "fY2NDC": top,
        "fOption": "brNDC",
        "fBorderSize": 1,
        "fFillColor": 0,
        "fFillStyle": 1001,
        "fLineColor": 1,
        "fTextFont": 42,
        "fTextSize": 0.0,
        "fOptStat": OPT_STAT,
        "fLines": [Primitive("TLatex", {"fTitle": line}) for line in lines],
    }
    stats_box(scene, Primitive("TPaveStats", corners), "")
    scene.stats += 1
