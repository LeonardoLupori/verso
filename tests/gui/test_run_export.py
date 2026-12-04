"""ExportController's shared export glue: running behind a progress dialog, and the report.

``_run_export`` hands back the engine's result, ends quietly when cancelled and
says why when the export failed; ``_report_run`` tells the user how it went.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from fakes import make_section
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import ExportPlan, ExportRules, ExportRun, Step
from verso.gui.controllers import export_controller
from verso.gui.controllers.export_controller import ExportController


@pytest.fixture
def window(qtbot) -> QWidget:
    """A bare widget in place of the MainWindow, which these paths use only as dialog parent."""
    widget = QWidget()
    qtbot.addWidget(widget)
    widget._state = SimpleNamespace(project=None)
    return widget


@pytest.fixture
def warnings(monkeypatch) -> list[tuple[str, str]]:
    """``(title, text)`` of every warning box shown."""
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        export_controller.QMessageBox,
        "warning",
        lambda _parent, title, text: shown.append((title, text)),
    )
    return shown


def _open_progress_dialogs(window: QWidget) -> list[QProgressDialog]:
    return [dialog for dialog in window.findChildren(QProgressDialog) if dialog.isVisible()]


# ---------------------------------------------------------------------------
# _run_export
# ---------------------------------------------------------------------------


def test_a_finished_export_hands_back_its_result(window, warnings):
    seen: list[tuple[str, int, int, bool]] = []

    def export(tick, should_cancel):
        tick(1, 2, "b.tif")
        (dialog,) = _open_progress_dialogs(window)  # up while the export runs
        seen.append((dialog.labelText(), dialog.value(), dialog.maximum(), should_cancel()))
        return "the run"

    assert ExportController(window)._run_export(export, "Exporting…", "Export", 2) == "the run"
    assert seen == [("Exporting…\nb.tif", 1, 2, False)]
    assert warnings == []
    assert _open_progress_dialogs(window) == []


def test_cancel_in_the_dialog_reaches_the_export(window, warnings):
    def export(_tick, should_cancel):
        (dialog,) = _open_progress_dialogs(window)
        dialog.cancel()  # what the Cancel button does
        if should_cancel():
            raise Cancelled
        return "the run"

    assert ExportController(window)._run_export(export, "Exporting…", "Export", 2) is None
    assert warnings == []  # a cancelled export ends quietly
    assert _open_progress_dialogs(window) == []


def test_a_failed_export_says_why(window, warnings):
    def export(_tick, _should_cancel):
        raise OSError("disk full")

    assert ExportController(window)._run_export(export, "Exporting…", "Export", 2) is None
    assert warnings == [("Export", "The export failed:\ndisk full")]
    assert _open_progress_dialogs(window) == []


# ---------------------------------------------------------------------------
# _report_run
# ---------------------------------------------------------------------------


def _run(out_dir: Path | None, *, errors=(), fallbacks=None) -> ExportRun:
    plan = ExportPlan(ExportRules(), frozenset(Step), [], fallbacks or {})
    return ExportRun(plan, out_dir, errors=list(errors))


@pytest.fixture
def done_boxes(monkeypatch) -> list[tuple[str, list[str]]]:
    """``(text, button labels)`` of every "Export complete" box, closed with OK."""
    shown: list[tuple[str, list[str]]] = []

    def fake_exec(box: QMessageBox) -> int:
        shown.append((box.text(), [button.text() for button in box.buttons()]))
        return 0

    monkeypatch.setattr(export_controller.QMessageBox, "exec", fake_exec)
    return shown


def test_report_says_where_the_export_went_and_which_fallbacks_applied(
    window, warnings, done_boxes, tmp_path
):
    two = [make_section("s1"), make_section("s2")]
    run = _run(tmp_path, fallbacks={Step.MASK: two})

    ExportController(window)._report_run(run, "Wrote the images to:")

    ((text, buttons),) = done_boxes
    assert (
        text == f"Wrote the images to:\n{tmp_path}\n\n2 section(s) with no slice mask: whole image"
    )
    assert "Open folder" in buttons
    assert warnings == []


def test_report_offers_no_folder_that_does_not_exist(window, done_boxes, tmp_path):
    ExportController(window)._report_run(_run(tmp_path / "never-made"), "Wrote the images to:")

    ((text, buttons),) = done_boxes
    assert text == f"Wrote the images to:\n{tmp_path / 'never-made'}"
    assert "Open folder" not in buttons


def test_report_lists_the_errors_of_a_partly_failed_export(window, warnings, done_boxes, tmp_path):
    run = _run(tmp_path, errors=["s2: cannot read a.tif"])

    ExportController(window)._report_run(run, "Wrote the images to:")

    ((title, text),) = warnings
    assert title == "Export finished with errors"
    assert str(tmp_path) in text
    assert "s2: cannot read a.tif" in text
    assert done_boxes == []  # not reported as a clean export


def test_report_says_so_when_every_section_was_skipped(window, monkeypatch, warnings, done_boxes):
    told: list[str] = []
    monkeypatch.setattr(
        export_controller.QMessageBox,
        "information",
        lambda _parent, title, _text: told.append(title),
    )

    ExportController(window)._report_run(_run(None), "Wrote the images to:")

    assert told == ["Nothing exported"]
    assert warnings == [] and done_boxes == []
