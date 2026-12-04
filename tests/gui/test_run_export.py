"""ExportController: the shared export glue, and the flows from dialog to engine call.

``_run_export`` hands back the engine's result, ends quietly when cancelled and
says why when the export failed; ``_report_run`` tells the user how it went.
The flows (images with overlay, aligned stack, quantify) are run with their
dialog accepted untouched and the engine call recorded, not executed.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QDialog, QMessageBox, QProgressDialog, QWidget

import verso.engine
from fakes import CORONAL_25UM, fake_atlas, make_section
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import ExportPlan, ExportRules, ExportRun, Step
from verso.engine.io import export_images, export_stack
from verso.engine.io.export_images import ExportOptions
from verso.engine.io.export_stack import ExportStackOptions
from verso.engine.model.project import AtlasRef, ChannelSpec, Project
from verso.engine.quantification import QuantifyOptions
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


# ---------------------------------------------------------------------------
# The flows: preflight, dialog, section choice, engine call
# ---------------------------------------------------------------------------


@pytest.fixture
def loaded(window, monkeypatch, tmp_path) -> QWidget:
    """``window`` with a saved three-section project, an atlas, and every dialog accepted."""
    project = Project(
        name="p",
        atlas=AtlasRef(name="allen_mouse_25um"),
        channels=[ChannelSpec("DAPI")],
        sections=[make_section(f"s{i}", i, plane=CORONAL_25UM) for i in (1, 2, 3)],
        export_rules=ExportRules(no_control_points="alignment_only", no_mask="whole_image"),
    )
    window._state = SimpleNamespace(
        project=project, atlas=fake_atlas(), project_path=tmp_path / "project-verso.json"
    )
    window.confirm_discard_active_draft = lambda: True
    window._overview = SimpleNamespace(selected_rows=lambda: [1])
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted.value)
    return window


def _record(monkeypatch, module, name: str, result=None) -> list[tuple[tuple, dict]]:
    """Replace the engine function ``module.name``; return the calls it receives."""
    calls: list[tuple[tuple, dict]] = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(module, name, fake)
    return calls


@pytest.mark.parametrize(
    ("missing", "reason"),
    [
        ("project", "No project is loaded."),
        ("atlas", "The atlas is still loading. Try again in a moment."),
        ("project_path", "Save the project to disk before exporting"),
    ],
)
def test_an_export_needs_a_project_its_atlas_and_a_place_on_disk(loaded, warnings, missing, reason):
    setattr(loaded._state, missing, None)

    assert ExportController(loaded)._export_preflight() is None
    ((title, text),) = warnings
    assert title == "Export" and text.startswith(reason)


def test_images_export_writes_the_selected_sections_to_the_exports_folder(
    loaded, monkeypatch, done_boxes, tmp_path
):
    out_dir = tmp_path / "exports"
    calls = _record(monkeypatch, export_images, "export_images_with_overlay", _run(out_dir))

    ExportController(loaded).export_images_with_overlay()

    ((args, _kwargs),) = calls
    sections, project, atlas, options, target = args
    assert [s.id for s in sections] == ["s2"]  # row 1, the one selected in the overview
    assert (project, atlas) == (loaded._state.project, loaded._state.atlas)
    assert options == ExportOptions() and target == out_dir
    assert done_boxes[0][0].startswith(f"Wrote the images to:\n{out_dir}")


def test_stack_export_takes_every_section_when_none_is_selected(
    loaded, monkeypatch, done_boxes, tmp_path
):
    loaded._overview.selected_rows = lambda: []
    out_dir = tmp_path / "exports"
    calls = _record(monkeypatch, export_stack, "export_aligned_stack", _run(out_dir))

    ExportController(loaded).export_aligned_stack()

    ((args, _kwargs),) = calls
    assert [s.id for s in args[0]] == ["s1", "s2", "s3"]
    assert args[3] == ExportStackOptions() and args[4] == out_dir
    assert done_boxes[0][0].startswith(f"Wrote the aligned stack to:\n{out_dir}")


def test_a_cancelled_dialog_exports_nothing(loaded, monkeypatch):
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Rejected.value)
    images = _record(monkeypatch, export_images, "export_images_with_overlay")
    stack = _record(monkeypatch, export_stack, "export_aligned_stack")
    quantify = _record(monkeypatch, verso.engine, "quantify_intensity")
    controller = ExportController(loaded)

    controller.export_images_with_overlay()
    controller.export_aligned_stack()
    controller.quantify_intensity()

    assert images == stack == quantify == []


def _write_annotation(project_dir: Path, folder: str, meta: str) -> None:
    path = project_dir / "annotations" / folder / "annotation.json"
    path.parent.mkdir(parents=True)
    path.write_text(meta, encoding="utf-8")


def test_annotation_titles_are_read_by_kind_without_loading_the_points(tmp_path):
    _write_annotation(tmp_path, "a", json.dumps({"type": "area", "title": "lesion"}))
    _write_annotation(tmp_path, "b", json.dumps({"type": "point_series", "title": "cells"}))
    _write_annotation(tmp_path, "c", json.dumps({"title": "old points"}))  # no type: points
    _write_annotation(tmp_path, "d", "not json")

    assert ExportController._annotation_titles(tmp_path, "area") == ["lesion"]
    assert ExportController._annotation_titles(tmp_path, "dots") == ["cells", "old points"]
    assert ExportController._annotation_titles(tmp_path / "no-project", "dots") == []


def test_quantify_runs_the_engine_in_a_job_and_reports_the_folder(
    loaded, qtbot, monkeypatch, done_boxes, tmp_path
):
    calls = _record(monkeypatch, verso.engine, "quantify_intensity")
    controller = ExportController(loaded)

    controller.quantify_intensity()
    qtbot.waitUntil(lambda: controller._quant_job is None and bool(done_boxes))

    ((args, kwargs),) = calls
    assert args == (loaded._state.project,)
    assert kwargs["project_dir"] == tmp_path and kwargs["atlas"] is loaded._state.atlas
    assert kwargs["options"] == QuantifyOptions(out_dir=str(tmp_path / "exports"))
    assert done_boxes[0][0].startswith("Intensity quantification complete.")
    # No section has a mask: the fallback that applied is named.
    assert "3 section(s) with no slice mask: whole image" in done_boxes[0][0]


@pytest.mark.parametrize(
    ("kind", "engine_function", "meta"),
    [
        ("dots", "quantify_dots", {"type": "point_series", "title": "cells"}),
        ("area", "quantify_area", {"type": "area", "title": "lesion"}),
    ],
)
def test_quantify_hands_the_engine_the_chosen_annotation(
    loaded, qtbot, monkeypatch, done_boxes, tmp_path, kind, engine_function, meta
):
    _write_annotation(tmp_path, "a", json.dumps(meta))
    calls = _record(monkeypatch, verso.engine, engine_function)
    controller = ExportController(loaded)

    controller._quantify(kind)
    qtbot.waitUntil(lambda: controller._quant_job is None and bool(done_boxes))

    ((args, _kwargs),) = calls
    assert args == (loaded._state.project, meta["title"])


def test_quantify_says_so_when_there_is_no_annotation_to_quantify(loaded, monkeypatch):
    told: list[str] = []
    monkeypatch.setattr(
        export_controller.QMessageBox,
        "information",
        lambda _parent, _title, text: told.append(text),
    )
    dots = _record(monkeypatch, verso.engine, "quantify_dots")

    ExportController(loaded).quantify_dots()

    assert dots == []
    assert told[0].startswith("This project has no point series to quantify.")
