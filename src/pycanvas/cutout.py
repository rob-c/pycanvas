"""A histogram drawn within a graphical cut: which of its bins are outside it.

``h->Draw("surf1 [cut]")`` leaves the bins outside the cut out of the picture, not out of the
histogram - its range, its colours and its levels are still those of every bin. So the bins
to leave out are told beside the contents, which stay as they are.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyhist.hist import Histogram

__all__ = ["CutOut"]


class CutOut(Histogram):
    """A two-dimensional histogram, and the bins of it, by x and y, that are not drawn."""

    __slots__ = ("outside",)

    def __init__(self, h: Histogram, outside: Any) -> None:
        super().__init__(h.classname, h.members)
        self.outside = np.asarray(outside, bool)
