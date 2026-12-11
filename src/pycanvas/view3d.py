"""Compatibility names for the shared geometry projection arithmetic.

Canvas and geometry keep one implementation so both paths use the same
rounding and the same view objects.
"""

from __future__ import annotations

from pygeom.projection import (
    AXIS_ENDS as AXIS_ENDS,
)
from pygeom.projection import (
    CORNER_ORDER as CORNER_ORDER,
)
from pygeom.projection import (
    RAD as RAD,
)
from pygeom.projection import (
    Angles as Angles,
)
from pygeom.projection import (
    Corners as Corners,
)
from pygeom.projection import (
    View3D as View3D,
)
from pygeom.projection import (
    _direction as _direction,
)
from pygeom.projection import (
    _rotation as _rotation,
)
from pygeom.projection import (
    _translation as _translation,
)

__all__ = ["View3D"]
