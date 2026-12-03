"""The Batch menu follows control-point edits made in the Warp view."""

from __future__ import annotations

import pytest

from fakes import make_section
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project


@pytest.mark.parametrize("auto", [False, True], ids=["manual", "automatic"])
def test_a_new_control_point_offers_clearing_its_kind(main_window, auto):
    section = make_section("s001", original_path="a.png", thumbnail_path="a.png")
    main_window._state._project = Project(
        name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[section]
    )
    action = main_window._act_clear_auto_cps if auto else main_window._act_clear_manual_cps
    main_window._update_batch_actions()
    assert not action.isEnabled()

    section.warp.control_points.append(ControlPoint(1, 2, 3, 4, auto=auto))
    main_window._warp.cp_changed.emit()  # as after a click, delete, undo or auto-apply

    assert action.isEnabled()


def test_a_control_point_change_without_a_project_is_harmless(main_window):
    main_window._state._project = None

    main_window._warp.cp_changed.emit()

    assert not main_window._act_clear_manual_cps.isEnabled()
