"""Prep refuses to edit a slice mask it can't read, so Save can't overwrite it (#89)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from fakes import make_section
from verso.engine.io import image_io
from verso.engine.model.project import AtlasRef, Project
from verso.gui.state import AppState
from verso.gui.views.prep_view import PrepView


def _prep_with_mask(tmp_path: Path, monkeypatch, mask_bytes: bytes):
    mask_path = tmp_path / "masks" / "s0-slice-mask.png"
    mask_path.parent.mkdir()
    mask_path.write_bytes(mask_bytes)
    section = make_section("s0", 0, mask_path=str(mask_path))
    state = AppState()
    state.load_project(
        Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[section])
    )
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda s, scale: np.zeros((8, 10, 1), np.uint8)
    )
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[1]))
    view = PrepView(state)
    view.load_section(section)
    return view, state, section, mask_path, warnings


def test_unreadable_mask_warns_and_blocks_edits(tmp_path: Path, monkeypatch):
    view, state, section, mask_path, warnings = _prep_with_mask(tmp_path, monkeypatch, b"not a png")

    assert warnings == ["Cannot read slice mask"]
    view.clear_mask()
    view.autodetect_mask()
    view.apply_morph(1, "dilate")
    view._on_canvas_drag_started(1.0, 1.0)

    assert state.get_working(section.id, "prep") is None
    assert not state.is_dirty(section.id, "prep")
    assert mask_path.read_bytes() == b"not a png"


def test_readable_mask_stays_editable(tmp_path: Path, monkeypatch):
    from verso.engine.preprocessing import save_mask

    good = tmp_path / "good.png"
    save_mask(np.ones((8, 10), dtype=bool), good)
    view, state, section, _path, warnings = _prep_with_mask(
        tmp_path, monkeypatch, good.read_bytes()
    )

    assert warnings == []
    view.clear_mask()
    assert state.is_dirty(section.id, "prep")
