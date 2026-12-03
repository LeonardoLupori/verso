"""ExportController._run_export: a cancelled export ends quietly, a failed one says why."""

from __future__ import annotations

from types import SimpleNamespace

from PyQt6.QtWidgets import QApplication, QWidget

from verso.engine.cancel import Cancelled
from verso.gui.controllers import export_controller
from verso.gui.controllers.export_controller import ExportController


def _controller(qtbot, monkeypatch) -> tuple[ExportController, list[str]]:
    window = QWidget()
    qtbot.addWidget(window)
    window._state = SimpleNamespace(project=None)
    warnings: list[str] = []
    monkeypatch.setattr(
        export_controller.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    return ExportController(window), warnings


def test_a_cancelled_export_ends_quietly(qtbot, monkeypatch):
    controller, warnings = _controller(qtbot, monkeypatch)

    def export(tick, _should_cancel):
        tick(0, 2, "a.tif")
        raise Cancelled

    assert controller._run_export(export, "Exporting…", "Export", 2) is None
    assert warnings == []
    assert QApplication.activeModalWidget() is None  # the progress dialog is closed


def test_a_failed_export_says_why(qtbot, monkeypatch):
    controller, warnings = _controller(qtbot, monkeypatch)

    def export(_tick, _should_cancel):
        raise OSError("disk full")

    assert controller._run_export(export, "Exporting…", "Export", 2) is None
    assert warnings == ["The export failed:\ndisk full"]
