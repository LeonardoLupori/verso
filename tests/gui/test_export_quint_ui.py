"""ExportController's QuickNII/VisuAlign exports, driven end to end.

The writers have their own engine tests; these check the controller calls them
the way they are defined, and refuses VisuAlign before asking for a path.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from verso.engine.model.alignment import Alignment
from verso.engine.model.project import AtlasRef, Project, Section
from verso.gui.controllers import export_controller
from verso.gui.controllers.export_controller import ExportController


def _controller(atlas_name: str) -> ExportController:
    section = Section(
        id="s001",
        slice_index=1,
        original_path="a.tif",
        thumbnail_path="",
        resolution_thumbnail_wh=(400, 300),
        alignment=Alignment.from_plane([0.0, 200.0, 320.0, 456.0, 0, 0, 0, 0, -320.0]),
    )
    project = Project(name="p", atlas=AtlasRef(name=atlas_name), sections=[section])
    window = SimpleNamespace(
        _state=SimpleNamespace(project=project),
        confirm_discard_active_draft=lambda: True,
    )
    controller = ExportController(window)
    controller._maybe_create_pngs = lambda path: None
    return controller


@pytest.mark.parametrize("method", ["export_quicknii", "export_quicknii_xml", "export_visualign"])
def test_export_writes_the_file(tmp_path: Path, monkeypatch, method: str):
    out = tmp_path / "out"
    monkeypatch.setattr(export_controller.file_dialogs, "save_file", lambda *a, **k: str(out))

    getattr(_controller("allen_mouse_25um"), method)()

    assert out.exists()


def test_visualign_export_is_refused_before_asking_for_a_path(
    monkeypatch, atlas_without_capabilities
):
    warnings = []
    monkeypatch.setattr(export_controller.QMessageBox, "warning", lambda *a: warnings.append(a))
    monkeypatch.setattr(
        export_controller.file_dialogs,
        "save_file",
        lambda *a, **k: pytest.fail("asked for a path"),
    )

    _controller(atlas_without_capabilities.name).export_visualign()

    assert len(warnings) == 1
