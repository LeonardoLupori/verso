"""New Project: the atlas picker, and creation off the UI thread with the dialog guarded (#66)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import tifffile
from PyQt6.QtWidgets import QApplication, QMessageBox

from fakes import make_project
from verso.engine.io.project_metadata import AtlasUnavailableError
from verso.engine.model.project import AtlasRef
from verso.gui.dialogs import new_project
from verso.gui.dialogs.new_project import _IDX_COL, NewProjectDialog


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

    dlg._add_paths([str(fine), str(clash)])

    ((title, text),) = boxes
    assert title == "No images were added"
    assert text.startswith("None of the selected images were added.")
    assert str(clash) in text and str(first) in text  # the engine's explanation follows
    assert [Path(row[0]) for row in dlg._current_entries()] == [first]  # not even b.tif


def test_atlas_picker_offers_only_supported_atlases(qtbot, tmp_path, monkeypatch):
    received: list[str] = []

    def create_project(name, location, images, **kwargs):
        received.append(kwargs["atlas_name"])
        return make_project(atlas=AtlasRef(name=kwargs["atlas_name"])), tmp_path / "p.json"

    monkeypatch.setattr(new_project, "create_project", create_project)
    dlg = _dialog(qtbot, tmp_path)
    combo = dlg._atlas_combo
    assert not combo.isEditable()
    names = [combo.itemData(i) for i in range(combo.count())]
    assert names == ["allen_mouse_25um", "allen_mouse_10um", "allen_mouse_50um"]  # default first
    assert combo.currentData() == "allen_mouse_25um"

    combo.setCurrentIndex(combo.findData("allen_mouse_10um"))
    dlg._on_accept()
    qtbot.waitUntil(lambda: dlg._job is None)
    assert received == ["allen_mouse_10um"]  # the BrainGlobe name, not the label


def test_new_project_is_created_off_the_ui_thread(qtbot, tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []
    project = make_project()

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


def test_a_slice_index_that_int_cannot_parse_is_rejected(qtbot, tmp_path):
    """A superscript two is a digit for ``str.isdigit`` but not for ``int``."""
    dlg = _dialog(qtbot, tmp_path)
    item = dlg._file_table.item(0, _IDX_COL)
    before = item.text()

    item.setText("1²")

    assert item.text() == before
    assert dlg._current_entries()[0][3] == int(before)


def test_typed_slice_indices_survive_adding_and_removing_images(qtbot, tmp_path):
    """Only "Auto-number from names" replaces an index the user typed (#133)."""
    images = [tmp_path / f"m1_s00{n}.tif" for n in (1, 2, 3, 4)]
    for image in images:
        tifffile.imwrite(image, np.zeros((8, 8), dtype=np.uint8))
    dlg = NewProjectDialog()
    qtbot.addWidget(dlg)
    dlg._add_paths([str(image) for image in images[:3]])

    def indices() -> dict[str, int]:
        return {Path(path).name: index for path, _scene, _name, index in dlg._current_entries()}

    dlg._file_table.item(1, _IDX_COL).setText("20")
    dlg._add_paths([str(images[3])])
    assert indices() == {"m1_s001.tif": 1, "m1_s002.tif": 20, "m1_s003.tif": 3, "m1_s004.tif": 4}

    dlg._file_table.selectRow(0)
    dlg._remove_selected()
    assert indices() == {"m1_s002.tif": 20, "m1_s003.tif": 3, "m1_s004.tif": 4}

    dlg._auto_number()
    assert indices() == {"m1_s002.tif": 2, "m1_s003.tif": 3, "m1_s004.tif": 4}


def test_files_that_cannot_be_read_are_reported_and_not_added(qtbot, tmp_path, monkeypatch):
    """A missing or broken image is caught when it is added, not at the end (#134)."""
    dlg = _dialog(qtbot, tmp_path)
    broken = tmp_path / "broken.png"
    broken.write_text("not an image")
    boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: boxes.append(args[1:3]))

    dlg._add_paths([str(broken), str(tmp_path / "missing.tif")])

    ((title, text),) = boxes
    assert title == "Some files could not be read"
    assert "broken.png" in text and "missing.tif" in text
    assert [Path(row[0]).name for row in dlg._current_entries()] == ["a.tif"]


def test_the_location_must_be_a_full_path(qtbot, tmp_path, monkeypatch):
    """A relative location would land in whatever folder VERSO was started from."""
    dlg = _dialog(qtbot, tmp_path)
    boxes = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: boxes.append(args[1]))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows reads

    for location in ("projects", "~nosuchuser_verso/projects"):
        dlg._location_edit.setText(location)
        assert dlg._path_preview.text() == "The location must be a full folder path."
        assert dlg._chosen_place() is None
    assert boxes == ["Location is not a full path"] * 2

    dlg._location_edit.setText("~/projects")
    assert dlg._chosen_place() == ("p", "~/projects")
    assert str(tmp_path / "projects" / "p") in dlg._path_preview.text()
