"""The Batch menu follows control-point edits made in the Warp view.

Uses the real MainWindow on purpose: the point is the connection between the
Warp view's ``cp_changed`` and the window's batch actions.
"""

from __future__ import annotations

import pytest

from fakes import make_section
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project


@pytest.mark.parametrize("auto", [False, True], ids=["manual", "automatic"])
def test_a_control_point_change_updates_clearing_its_kind(main_window, auto):
    section = make_section("s001", original_path="a.png", thumbnail_path="a.png")
    main_window._state._project = Project(
        name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[section]
    )
    action = main_window._act_clear_auto_cps if auto else main_window._act_clear_manual_cps
    other = main_window._act_clear_manual_cps if auto else main_window._act_clear_auto_cps
    main_window._update_batch_actions()
    assert not action.isEnabled()

    section.warp.control_points.append(ControlPoint(1, 2, 3, 4, auto=auto))
    main_window._warp.cp_changed.emit()  # as after a click, delete, undo or auto-apply

    assert action.isEnabled()
    assert not other.isEnabled()  # only the kind that exists is offered

    section.warp.control_points.clear()
    main_window._warp.cp_changed.emit()

    assert not action.isEnabled()
