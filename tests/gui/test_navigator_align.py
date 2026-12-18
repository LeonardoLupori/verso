"""Align-view rework: navigator parallel-view removal, tilt clamp, canvas handle.

Covers:
- NavigatorPanel hides exactly the view parallel to the slices (the one whose
  axis is the project's slicing axis), for every axis.
- ``_SliceView`` tilt rotations are clamped to ±44° from the slicing axis.
- The canvas shows the align handle only in Align mode with an overlay present,
  centred on the overlay. The handle's own zones are in ``test_align_handle.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakes import SMALL_SHAPE, small_atlas
from verso.engine.anchoring import plane_tilt_deg, series_default_anchoring
from verso.gui.widgets.align_handle import _HANDLE_GRIP_PX
from verso.gui.widgets.canvas import ImageCanvas
from verso.gui.widgets.navigator import NavigatorPanel


def _default_anchoring(axis: int) -> list[float]:
    return series_default_anchoring(
        image_width=1000,
        image_height=800,
        max_width=1000,
        max_height=800,
        atlas_shape=SMALL_SHAPE,
        interpolation_axis=axis,
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_navigator_hides_only_parallel_view(qtbot, axis):
    panel = NavigatorPanel()
    qtbot.addWidget(panel)
    panel.set_interpolation_axis(axis)
    for ax in (0, 1, 2):
        assert panel._groups[ax].isHidden() == (ax == axis)


@pytest.mark.parametrize("view_axis", [0, 2])  # the two tilt views for a coronal project
def test_slice_view_tilt_clamped_to_44(qtbot, view_axis):
    panel = NavigatorPanel()
    qtbot.addWidget(panel)
    panel.set_interpolation_axis(1)  # coronal project
    panel.set_atlas(small_atlas())
    panel.set_anchoring(_default_anchoring(1))
    tilts: list[float] = []
    panel.anchoring_changed.connect(lambda a: tilts.append(plane_tilt_deg(a, 1)))
    view = panel._sag if view_axis == 0 else panel._hor

    # Push past the limit in 1° steps; tilt must never exceed 44°.
    for _ in range(50):
        view._btn_cw.click()
    assert max(tilts) <= 44.0 + 1e-6
    assert tilts[-1] == pytest.approx(44.0, abs=1e-3)

    # Rotating back must be allowed (the lock is not sticky).
    for _ in range(10):
        view._btn_ccw.click()
    assert tilts[-1] == pytest.approx(34.0, abs=1e-3)


def test_canvas_shows_the_handle_in_align_mode_centred_on_the_overlay(qtbot):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.set_interaction_mode("align")
    handle = canvas._align_handle
    assert not handle.isVisible()  # no overlay yet

    canvas.set_overlay(np.zeros((40, 50, 4), dtype=np.uint8), 50, 40)
    assert handle.isVisible()  # align + overlay
    # The overlay is 50 x 40, so its centre is (25, 20): the grips sit around it.
    assert handle.zone_at(25.0 + _HANDLE_GRIP_PX, 20.0, 1.0) == "stretch_x"
    assert handle.zone_at(25.0, 20.0 + _HANDLE_GRIP_PX, 1.0) == "stretch_y"

    canvas.set_overlay(None)
    assert not handle.isVisible()  # overlay gone

    canvas.set_overlay(np.zeros((40, 50, 4), dtype=np.uint8), 50, 40)
    canvas.set_interaction_mode("warp")
    assert not handle.isVisible()  # other modes never show it


def test_navigator_redraws_only_when_the_plane_changes(qtbot, monkeypatch):
    panel = NavigatorPanel()
    qtbot.addWidget(panel)
    panel.set_interpolation_axis(1)
    panel.set_atlas(small_atlas())
    plane = _default_anchoring(1)
    panel.set_anchoring(plane)
    refreshes: list[None] = []
    monkeypatch.setattr(panel, "_refresh_images", lambda: refreshes.append(None))

    panel.set_anchoring(list(plane))  # e.g. an overlay update that only re-warped
    assert refreshes == []

    moved = list(plane)
    moved[1] += 5.0
    panel.set_anchoring(moved)
    panel.set_anchoring(None)
    assert len(refreshes) == 2
