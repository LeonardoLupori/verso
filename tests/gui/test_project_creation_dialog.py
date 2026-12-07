"""New Project: the atlas picker, and creation off the UI thread with the dialog guarded (#66)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import tifffile
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from verso.engine.constants import SUPPORTED_ATLASES
from verso.engine.io.project_metadata import AtlasUnavailableError
from verso.engine.model.project import AtlasRef, Project
from verso.gui.dialogs import new_project
from verso.gui.dialogs.new_project import NewProjectDialog
from verso.gui.jobs import BackgroundJob, FunctionWorker


def _dialog(qtbot, tmp_path: Path) -> NewProjectDialog:
    image = tmp_path / "a.tif"
    tifffile.imwrite(image, np.zeros((8, 8), dtype=np.uint8))
    dlg = NewProjectDialog()
    qtbot.addWidget(dlg)
    dlg._name_edit.setText("p")
    dlg._location_edit.setText(str(tmp_path / "projects"))
    dlg._add_paths([str(image)])
    return dlg


def _signals(dlg: NewProjectDialog) -> list[str]:
    seen: list[str] = []
    dlg.accepted.connect(lambda: seen.append("accepted"))
    dlg.rejected.connect(lambda: seen.append("rejected"))
    return seen


def test_a_pick_with_a_name_conflict_adds_none_of_it_and_names_both_files(
    qtbot, tmp_path, monkeypatch
):
    dlg = _dialog(qtbot, tmp_path)
    first = tmp_path / "a.tif"
    fine = tmp_path / "b.tif"
    clash = tmp_path / "other" / "a.tif"
    clash.parent.mkdir()
    for image in (fine, clash):
        tifffile.imwrite(image, np.zeros((8, 8), dtype=np.uint8))
    boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: boxes.append(args[1:3]))

    # The same file under another spelling is the image already listed, not a conflict.
    dlg._add_paths([f"{tmp_path}/./a.tif"])
    assert not boxes

    dlg._add_paths([str(fine), str(clash)])

    ((title, text),) = boxes
    assert title == "No images were added"
    assert text.startswith("None of the selected images were added.")
    assert f"{clash}\n    same name as {first} (already added)" in text
    assert [Path(row[0]) for row in dlg._current_entries()] == [first]  # not even b.tif


def test_atlas_picker_offers_only_supported_atlases(qtbot, tmp_path, monkeypatch):
    received: list[str] = []

    def create_project(name, location, images, **kwargs):
        received.append(kwargs["atlas_name"])
        return Project(name="p", atlas=AtlasRef(name=kwargs["atlas_name"])), tmp_path / "p.json"

    monkeypatch.setattr(new_project, "create_project", create_project)
    dlg = _dialog(qtbot, tmp_path)
    combo = dlg._atlas_combo
    assert not combo.isEditable()
    items = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
    assert items == [(a.label, a.name) for a in SUPPORTED_ATLASES]

    combo.setCurrentIndex(combo.findData("allen_mouse_10um"))
    dlg._on_accept()
    qtbot.waitUntil(lambda: dlg._job is None)
    assert received == ["allen_mouse_10um"]  # the BrainGlobe name, not the label


def test_new_project_is_created_off_the_ui_thread(qtbot, tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []
    project = Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"))

    def slow_create_project(name, location, images, **kwargs):
        threads.append(threading.current_thread())
        kwargs["on_progress"](0, 1, "a.tif")
        started.set()
        assert release.wait(10)
        return project, tmp_path / "p.json"

    monkeypatch.setattr(new_project, "create_project", slow_create_project)
    dlg = _dialog(qtbot, tmp_path)
    seen = _signals(dlg)

    dlg._on_accept()  # returns at once; the creation runs in a worker
    qtbot.waitUntil(started.is_set)
    assert threads[0] is not threading.main_thread()
    # The job's modal dialog blocks this one (OK, Cancel, Esc) while it runs.
    assert QApplication.activeModalWidget() is dlg._job._progress
    assert seen == []

    release.set()
    qtbot.waitUntil(lambda: seen == ["accepted"])
    assert dlg._job is None  # accepted only after the worker thread stopped
    assert dlg.result_project() is project
    assert dlg.result_project_path() == tmp_path / "p.json"


def test_failed_creation_explains_why_and_keeps_the_dialog_open(qtbot, tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise AtlasUnavailableError("no internet")

    shown: list[str] = []
    monkeypatch.setattr(new_project, "create_project", offline)
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, text: shown.append(title))
    dlg = _dialog(qtbot, tmp_path)
    seen = _signals(dlg)

    dlg._on_accept()
    qtbot.waitUntil(lambda: dlg._job is None)

    # The exception itself crossed threads, so the atlas failure is told apart.
    assert shown == ["Atlas download failed"]
    assert QApplication.activeModalWidget() is None  # the job dialog is gone
    assert seen == []
    assert dlg.result_project() is None


def test_progress_dialog_labels_a_step_of_unknown_length(qtbot):
    parent = QWidget()
    qtbot.addWidget(parent)
    job = BackgroundJob(parent, FunctionWorker(lambda _progress, _should_cancel: None))
    dialog = job._progress
    assert dialog is not None

    job._on_progress(0, 0, "Reading the atlas metadata…")
    assert dialog.maximum() == 0  # busy bar
    assert dialog.labelText() == "Reading the atlas metadata…"

    job._on_progress(0, 1, "Generating thumbnails…\na.tif")  # one item, no message
    assert dialog.maximum() == 1
    assert dialog.labelText() == "Generating thumbnails…\na.tif"
    job._teardown()
