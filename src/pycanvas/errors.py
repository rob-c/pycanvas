"""Exception hierarchy and host-override seam for ``pycanvas``."""

from __future__ import annotations

from pyfit.errors import FitError
from pymultiplot.errors import PlotError

__all__ = [
    "CanvasError",
    "UnsupportedFeatureError",
    "use_error_types",
    "unsupported_error",
    "recoverable_errors",
]


class CanvasError(Exception):
    """Base error for ``pycanvas`` rendering."""


class UnsupportedFeatureError(CanvasError, NotImplementedError):
    """Raised when a canvas feature or output backend is unsupported."""


_ROOT_ERROR: type[Exception] = CanvasError
_UNSUPPORTED_ERROR: type[Exception] = UnsupportedFeatureError


def use_error_types(
    root_error_type: type[Exception] | None = None,
    unsupported_error_type: type[Exception] | None = None,
) -> None:
    """Install host exception types raised and caught by ``pycanvas``."""
    global _ROOT_ERROR, _UNSUPPORTED_ERROR
    if root_error_type is not None:
        _ROOT_ERROR = root_error_type
    if unsupported_error_type is not None:
        _UNSUPPORTED_ERROR = unsupported_error_type


def unsupported_error(message: str) -> Exception:
    """Construct the active unsupported-feature exception."""
    return _UNSUPPORTED_ERROR(message)


def recoverable_errors() -> tuple[type[Exception], ...]:
    """Tuple of data-drawing errors caught cleanly and reported as canvas warnings."""
    return (CanvasError, PlotError, FitError, _ROOT_ERROR, _UNSUPPORTED_ERROR)
