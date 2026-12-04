"""ExportController's QuickNII/VisuAlign exports, driven end to end.

The writers have their own engine tests; these check the controller calls them
the way they are defined, refuses VisuAlign before asking for a path, and
offers the PNG copies QuickNII and VisuAlign read.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from verso.engine.io import image_io
from verso.engine.model.alignment import Alignment
from verso.engine.model.project import AtlasRef, Project, Section
from verso.gui.controllers import export_controller
from verso.gui.controllers.export_controller import ExportController

_PNG = "thumbnails/a-thumb.png"  # where the export of section a.tif looks for its image


def _controller(qtbot, atlas_name: str, *, confirm: bool = True) -> ExportController:
    section = Section(
        id="s001",
        slice_index=1,
        original_path="a.tif",
        thumbnail_path="",
        resolution_thumbnail_wh=(400, 300),
        alignment=Alignment.from_plane([0.0, 200.0, 320.0, 456.0, 0, 0, 0, 0, -320.0]),
    )
    project = Project(name="p", atlas=AtlasRef(name=atlas_name), sections=[section])
    window = QWidget()
    qtbot.addWidget(window)
    window._state = SimpleNamespace(project=project)
    window.confirm_discard_active_draft = lambda: confirm
    return ExportController(window)


@pytest.fixture
def png_offers(monkeypatch) -> list[str]:
    """Titles of the "create PNG copies?" questions asked; each is answered No."""
    asked: list[str] = []

    def question(_parent, title, _text, _buttons):
        asked.append(title)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(export_controller.QMessageBox, "question", question)
    return asked


@pytest.mark.parametrize("method", ["export_quicknii", "export_quicknii_xml", "export_visualign"])
def test_export_writes_the_file_then_offers_the_pngs(
    qtbot, tmp_path: Path, monkeypatch, png_offers, method: str
):
    out = tmp_path / "out"
    monkeypatch.setattr(export_controller.file_dialogs, "save_file", lambda *a, **k: str(out))

    getattr(_controller(qtbot, "allen_mouse_25um"), method)()

    assert out.exists()
    assert png_offers == ["PNG images required"]


def test_nothing_is_exported_when_the_unsaved_edits_prompt_is_cancelled(
    qtbot, monkeypatch, png_offers
):
    monkeypatch.setattr(
        export_controller.file_dialogs,
        "save_file",
        lambda *a, **k: pytest.fail("asked for a path"),
    )

    _controller(qtbot, "allen_mouse_25um", confirm=False).export_quicknii()

    assert png_offers == []


def test_nothing_is_exported_when_the_file_dialog_is_cancelled(qtbot, monkeypatch, png_offers):
    monkeypatch.setattr(export_controller.file_dialogs, "save_file", lambda *a, **k: "")
    written = []
    monkeypatch.setattr("verso.engine.io.quint_io.save_quicknii", lambda *a: written.append(a))

    _controller(qtbot, "allen_mouse_25um").export_quicknii()

    assert written == []
    assert png_offers == []


def test_visualign_export_is_refused_before_asking_for_a_path(
    qtbot, monkeypatch, atlas_without_capabilities
):
    warnings = []
    monkeypatch.setattr(export_controller.QMessageBox, "warning", lambda *a: warnings.append(a))
    monkeypatch.setattr(
        export_controller.file_dialogs,
        "save_file",
        lambda *a, **k: pytest.fail("asked for a path"),
    )

    _controller(qtbot, atlas_without_capabilities.name).export_visualign()

    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# The PNG copies written next to the export
# ---------------------------------------------------------------------------


@pytest.fixture
def answer(monkeypatch):
    """Answer the PNG question with the given button; returns the questions asked."""

    def set_answer(button: QMessageBox.StandardButton) -> list[tuple[str, str]]:
        asked: list[tuple[str, str]] = []

        def question(_parent, title, text, _buttons):
            asked.append((title, text))
            return button

        monkeypatch.setattr(export_controller.QMessageBox, "question", question)
        return asked

    return set_answer


@pytest.fixture(autouse=True)
def _working_image(monkeypatch):
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.full((30, 40, 1), 7, np.uint8)
    )


def test_missing_pngs_are_written_on_yes(qtbot, tmp_path: Path, answer):
    asked = answer(QMessageBox.StandardButton.Yes)
    controller = _controller(qtbot, "allen_mouse_25um")

    controller._maybe_create_pngs(str(tmp_path / "p-quicknii.json"))

    ((title, text),) = asked
    assert title == "PNG images required"
    assert "1 of 1 section images" in text
    with Image.open(tmp_path / _PNG) as png:
        assert png.size == (40, 30)
    # The progress dialog of the copy is gone once it has finished.
    assert not any(d.isVisible() for d in controller._window.findChildren(QProgressDialog))


def test_no_png_is_written_on_no(qtbot, tmp_path: Path, answer):
    answer(QMessageBox.StandardButton.No)

    _controller(qtbot, "allen_mouse_25um")._maybe_create_pngs(str(tmp_path / "p-quicknii.json"))

    assert not (tmp_path / "thumbnails").exists()


def test_existing_pngs_are_offered_for_replacement_since_they_may_be_stale(
    qtbot, tmp_path: Path, answer
):
    stale = tmp_path / _PNG
    stale.parent.mkdir()
    stale.write_bytes(b"stale")
    asked = answer(QMessageBox.StandardButton.Yes)

    _controller(qtbot, "allen_mouse_25um")._maybe_create_pngs(str(tmp_path / "p-quicknii.json"))

    ((title, _text),) = asked
    assert title == "Update PNG images"
    with Image.open(stale) as png:  # replaced by a real image
        assert png.size == (40, 30)
