"""Shared fixtures for GUI tests.

One ``QApplication`` lives for the whole GUI test session; the fixture is
autouse, so tests don't request it. Test modules used to create their own in
module-scoped fixtures: the first module's application was destroyed when that
module finished and a second one created later, so widgets made under the first
one outlived it. Tearing those down at interpreter exit segfaulted the run intermittently,
after every test had passed (exit code 139 on CI).

``main_window`` gives a test a real :class:`MainWindow`; ``open_project`` loads a
project into it. ``blank_images`` stands in for the working images.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication

from fakes import small_atlas
from verso.engine.io import image_io
from verso.engine.model.project import Project
from verso.gui.controllers import job_controller

# Module-level so the application outlives every fixture and test module.
_APP: QApplication | None = None


@pytest.fixture(scope="session", autouse=True)
def _session_qapp() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


@pytest.fixture(autouse=True)
def _free_qt_objects():
    """Free a test's widgets as soon as it ends.

    A view built in a test sits in reference cycles, so it is freed only by a
    later automatic collection, at any moment of a later test. When that frees
    a pyqtgraph scene while a Qt timer of it is still pending, the timer reads
    freed memory and the run segfaults intermittently. Autouse fixtures are set
    up first and torn down last, so this runs after ``qtbot`` closed the widgets.
    """
    yield
    gc.collect()


class _NoElastix:
    """Stands in for the elastix child process, which the window would warm up."""

    def start(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


@pytest.fixture
def main_window(monkeypatch):
    """A real MainWindow, closed and freed on the UI thread at teardown.

    Section edits a failing test left unsaved are dropped first, and a project
    file it left outdated is forgotten, so closing never waits on the "Unsaved
    changes" prompt (unsaved annotation edits would still prompt). The window
    leaves Qt objects in reference
    cycles (pyqtgraph's parentless menus among them); they are collected here
    rather than by a later automatic collection that may run on another test's
    job thread.
    """
    monkeypatch.setattr(job_controller, "ElastixWorker", _NoElastix)
    from verso.gui.main_window import MainWindow

    window = MainWindow()
    yield window
    window._state._drafts.clear_all()
    window._state.project_file_outdated = False
    try:
        assert window.close()  # nothing unsaved, so no prompt and the shutdowns ran
    finally:
        sip.delete(window)
        gc.collect()


@pytest.fixture
def blank_images(monkeypatch) -> None:
    """Every working image is black, one channel, at the section's working size.

    So views show a section without an image file on disk.
    """

    def blank(section, _scale) -> np.ndarray:
        width, height = section.resolution_thumbnail_wh
        return np.zeros((height, width, 1), np.uint8)

    monkeypatch.setattr(image_io, "ensure_working_copy", blank)


@pytest.fixture
def open_project(main_window, blank_images):
    """Load a project into the real window: ``open_project(project, path=None)``.

    The window already holds :func:`fakes.small_atlas`, so no atlas download
    starts. With ``path`` the project is saved there first, as an opened
    project is. Returns the window.
    """

    def open_(project: Project, path: Path | None = None):
        main_window._state._atlas = small_atlas()
        if path is not None:
            project.save(path)
        main_window._state.load_project(project, path)
        return main_window

    return open_
