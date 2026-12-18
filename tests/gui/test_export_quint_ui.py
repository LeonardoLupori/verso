"""ExportController's QuickNII/VisuAlign exports, driven end to end.

The writers have their own engine tests; these check the controller calls them
the way they are defined, refuses VisuAlign before asking for a path, and
offers the PNG copies QuickNII and VisuAlign read.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from fakes import make_project, make_section, register_atlas
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef
from verso.gui.controllers import export_controller
from verso.gui.controllers.export_controller import ExportController

pytestmark = pytest.mark.usefixtures("blank_images")

_PNG = "thumbnails/a-thumb.png"  # where the export of section a.tif looks for its image


def _controller(qtbot, atlas_name: str, *, confirm: bool = True) -> ExportController:
    section = make_section(
        "s001",
        original_path="a.tif",
        thumbnail_path="",
        plane=[0.0, 200.0, 320.0, 456.0, 0, 0, 0, 0, -320.0],
        cps=[ControlPoint(1, 2, 3, 4)],
    )
    project = make_project(section, atlas=AtlasRef(name=atlas_name))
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

    if method == "export_quicknii_xml":
        assert ET.parse(out).getroot().find("slice") is not None
    else:
        (entry,) = json.loads(out.read_text(encoding="utf-8"))["slices"]
        assert ("markers" in entry) is (method == "export_visualign")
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


def test_visualign_export_is_refused_before_asking_for_a_path(qtbot, monkeypatch):
    warnings = []
    monkeypatch.setattr(export_controller.QMessageBox, "warning", lambda *a: warnings.append(a))
    monkeypatch.setattr(
        export_controller.file_dialogs,
        "save_file",
        lambda *a, **k: pytest.fail("asked for a path"),
    )

    _controller(qtbot, register_atlas(monkeypatch, visualign_target=None).name).export_visualign()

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


def test_missing_pngs_are_written_on_yes(qtbot, tmp_path: Path, answer):
    asked = answer(QMessageBox.StandardButton.Yes)
    controller = _controller(qtbot, "allen_mouse_25um")

    controller._maybe_create_pngs(str(tmp_path / "p-quicknii.json"))
    qtbot.waitUntil(lambda: controller._job is None)

    ((title, text),) = asked
    assert title == "PNG images required"
    assert "1 of 1 section images" in text
    with Image.open(tmp_path / _PNG) as png:
        assert png.size == (40, 30)
    # The progress dialog of the copy is gone once it has finished.
    qtbot.waitUntil(
        lambda: not any(d.isVisible() for d in controller._window.findChildren(QProgressDialog))
    )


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
    controller = _controller(qtbot, "allen_mouse_25um")

    controller._maybe_create_pngs(str(tmp_path / "p-quicknii.json"))
    qtbot.waitUntil(lambda: controller._job is None)

    ((title, _text),) = asked
    assert title == "Update PNG images"
    with Image.open(stale) as png:  # replaced by a real image
        assert png.size == (40, 30)
