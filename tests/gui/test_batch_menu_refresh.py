"""The Batch menu follows control-point edits made in the Warp view."""

from __future__ import annotations

import gc

import pytest
from PyQt6 import sip

from fakes import make_section
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project
from verso.gui.controllers import job_controller


class _NoElastix:
    """Stands in for the elastix child process, which the window would warm up."""

    def start(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


@pytest.fixture
def window(monkeypatch):
    """A real MainWindow, closed and freed on the UI thread at teardown.

    The window leaves Qt objects in reference cycles (pyqtgraph's parentless
    menus among them); they are collected here rather than by a later automatic
    collection that may run on another test's job thread.
    """
    monkeypatch.setattr(job_controller, "ElastixWorker", _NoElastix)
    from verso.gui.main_window import MainWindow

    window = MainWindow()
    yield window
    assert window.close()  # nothing unsaved, so no prompt and the shutdowns ran
    sip.delete(window)
    gc.collect()


@pytest.mark.parametrize("auto", [False, True], ids=["manual", "automatic"])
def test_a_new_control_point_offers_clearing_its_kind(window, auto):
    section = make_section("s001", original_path="a.png", thumbnail_path="a.png")
    window._state._project = Project(
        name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[section]
    )
    action = window._act_clear_auto_cps if auto else window._act_clear_manual_cps
    window._update_deepslice_enabled()
    assert not action.isEnabled()

    section.warp.control_points.append(ControlPoint(1, 2, 3, 4, auto=auto))
    window._warp.cp_changed.emit()  # as after a click, delete, undo or auto-apply

    assert action.isEnabled()


def test_a_control_point_change_without_a_project_is_harmless(window):
    window._state._project = None

    window._warp.cp_changed.emit()

    assert not window._act_clear_manual_cps.isEnabled()
