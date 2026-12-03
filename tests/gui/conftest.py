"""Shared fixtures for GUI tests.

One ``QApplication`` lives for the whole GUI test session; the fixture is
autouse, so tests don't request it. Test modules used to create their own in
module-scoped fixtures: the first module's application was destroyed when that
module finished and a second one created later, so widgets made under the first
one outlived it. Tearing those down at interpreter exit segfaulted the run intermittently,
after every test had passed (exit code 139 on CI).

``main_window`` gives a test a real :class:`MainWindow`.
"""

from __future__ import annotations

import gc

import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication

from verso.gui.controllers import job_controller

# Module-level so the application outlives every fixture and test module.
_APP: QApplication | None = None


@pytest.fixture(scope="session", autouse=True)
def _session_qapp() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


class _NoElastix:
    """Stands in for the elastix child process, which the window would warm up."""

    def start(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


@pytest.fixture
def main_window(monkeypatch):
    """A real MainWindow, closed and freed on the UI thread at teardown.

    Section edits a failing test left unsaved are dropped first, so closing never
    waits on the "Unsaved changes" prompt (unsaved annotation edits would still
    prompt). The window leaves Qt objects in reference
    cycles (pyqtgraph's parentless menus among them); they are collected here
    rather than by a later automatic collection that may run on another test's
    job thread.
    """
    monkeypatch.setattr(job_controller, "ElastixWorker", _NoElastix)
    from verso.gui.main_window import MainWindow

    window = MainWindow()
    yield window
    window._state.clear_all_edits()
    try:
        assert window.close()  # nothing unsaved, so no prompt and the shutdowns ran
    finally:
        sip.delete(window)
        gc.collect()
