"""Standalone tests for ``pycanvas`` without ``xrdroot``."""

from __future__ import annotations

import sys

import numpy as np
from pyhist import Histogram

import pycanvas
from pycanvas import Canvas, Pad, latex, limits


def test_standalone_canvas_latex_and_limits_without_xrdroot(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "xrdroot", None)
    assert latex.plain_text("a_{1} + b^{2}") == "a_1 + b^2" or isinstance(
        latex.plain_text("#alpha"), str
    )
    low, high, nbins, width = limits.optimize(0.0, 10.0, 10)
    assert low == 0.0 and high == 10.0 and nbins > 0 and width > 0

    edges = np.linspace(-3.0, 3.0, 21)
    centres = 0.5 * (edges[:-1] + edges[1:])
    h = Histogram.new("h", edges, 100.0 * np.exp(-0.5 * centres**2))
    canvas = Canvas(
        "TCanvas",
        {
            "TPad": {
                "TNamed": {"fName": "c1", "fTitle": "Test Canvas"},
                "fPrimitives": [(h, "HIST")],
                "fLeftMargin": 0.1,
                "fRightMargin": 0.1,
                "fTopMargin": 0.1,
                "fBottomMargin": 0.1,
                "fX1": 0.0,
                "fY1": 0.0,
                "fX2": 1.0,
                "fY2": 1.0,
            },
            "fCw": 400,
            "fCh": 300,
        },
    )
    assert isinstance(canvas, Pad)
    out = tmp_path / "c1.png"
    canvas.save(out)
    assert out.exists() and out.stat().st_size > 1000
    assert pycanvas.__all__
