"""A window system with no window is asked everything ROOT's is, and does nothing."""

from __future__ import annotations

import pytest

from pycanvas import virtualx


@pytest.mark.parametrize("name", virtualx.DONE_TO_NOTHING.split())
def test_what_is_done_to_a_window_is_done_to_none(name: str) -> None:
    assert getattr(virtualx.BatchVirtualX(), name)(0, 1, 2) is None


@pytest.mark.parametrize("name", virtualx.ASKED_OF_NOTHING.split())
def test_what_a_window_system_numbers_is_number_0_where_there_is_none(name: str) -> None:
    assert getattr(virtualx.BatchVirtualX(), name)() == 0


def test_what_roots_own_class_answers_with_no_window_is_answered() -> None:
    """The numbers are those ``TVirtualX.cxx`` returns."""
    batch = virtualx.BatchVirtualX()
    assert batch.IsCmdThread()
    assert batch.TextWidth(0, "text", 4) == 5
    assert batch.ScreenWidthMM() == 400
    assert batch.SupportsExtension("GLX") == -1


def test_a_window_systems_function_has_its_own_name() -> None:
    assert virtualx.TVirtualX.GrabButton.__name__ == "GrabButton"
