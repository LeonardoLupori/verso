"""Prep refuses to edit a slice mask it can't read, so Save can't overwrite it (#89)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from fakes import make_section
from verso.engine.drafts import slice_mask_path_for
from verso.engine.io import image_io
from verso.engine.model.project import AtlasRef, Project
from verso.engine.preprocessing import save_mask
from verso.gui.state import AppState
from verso.gui.views.prep_view import PrepView


def _prep_with_mask(qtbot, tmp_path: Path, monkeypatch, mask_bytes: bytes):
    """A real PrepView showing a section whose saved mask file holds ``mask_bytes``.

    The mask sits where Save writes a section's mask, so a Save that wrote one
    would overwrite it.
    """
    section = make_section("s0", 0, thumbnail_path=str(tmp_path / "thumbnails" / "s0.ome.tif"))
    mask_path = slice_mask_path_for(section)
    mask_path.parent.mkdir()
    mask_path.write_bytes(mask_bytes)
    section.preprocessing.slice_mask_path = str(mask_path)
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
    qtbot.addWidget(view)
    view.load_section(section)
    return view, state, section, mask_path, warnings


def _good_mask_bytes(tmp_path: Path) -> bytes:
    good = tmp_path / "good.png"
    save_mask(np.ones((8, 10), dtype=bool), good)
    return good.read_bytes()


def _brush_click(view: PrepView) -> None:
    view.set_draw_mode("brush")
    view.canvas.canvas_clicked.emit(4.0, 4.0)


def _brush_drag(view: PrepView) -> None:
    view.set_draw_mode("brush")
    view.canvas.canvas_drag_started.emit(2.0, 2.0)
    view.canvas.canvas_dragged.emit(5.0, 4.0)
    view.canvas.canvas_drag_ended.emit(7.0, 5.0)


def _freehand_stroke(view: PrepView) -> None:
    view.set_draw_mode("freehand")
    view.canvas.canvas_drag_started.emit(1.0, 1.0)
    view.canvas.canvas_dragged.emit(8.0, 1.0)
    view.canvas.canvas_dragged.emit(8.0, 6.0)
    view.canvas.canvas_drag_ended.emit(1.0, 6.0)


# Every way the user can change the mask, the canvas gestures through the
# canvas's own signals.
_EDITS: dict[str, Callable[[PrepView], None]] = {
    "clear": PrepView.clear_mask,
    "autodetect": PrepView.autodetect_mask,
    "morph": lambda view: view.apply_morph(1, "dilate"),
    "brush click": _brush_click,
    "brush drag": _brush_drag,
    "freehand stroke": _freehand_stroke,
}


def test_unreadable_mask_is_reported_once_on_load(qtbot, tmp_path: Path, monkeypatch):
    *_rest, warnings = _prep_with_mask(qtbot, tmp_path, monkeypatch, b"not a png")

    assert warnings == ["Cannot read slice mask"]


@pytest.mark.parametrize("edit", _EDITS.values(), ids=_EDITS.keys())
def test_unreadable_mask_blocks_every_edit(qtbot, tmp_path: Path, monkeypatch, edit):
    view, state, section, _path, _warnings = _prep_with_mask(
        qtbot, tmp_path, monkeypatch, b"not a png"
    )
    told: list[str] = []
    state.status_message.connect(told.append)

    edit(view)

    assert state.get_working(section.id, "prep") is None
    assert not state.is_dirty(section.id, "prep")
    assert told and all("can't be read" in message for message in told)


@pytest.mark.parametrize("edit", _EDITS.values(), ids=_EDITS.keys())
def test_readable_mask_takes_every_edit(qtbot, tmp_path: Path, monkeypatch, edit):
    """The same gestures do edit a mask that loaded, so the test above is not vacuous."""
    view, state, section, _path, warnings = _prep_with_mask(
        qtbot, tmp_path, monkeypatch, _good_mask_bytes(tmp_path)
    )

    edit(view)

    assert warnings == []
    assert state.get_working(section.id, "prep") is not None
    assert state.is_dirty(section.id, "prep")


def test_save_leaves_the_unreadable_file_alone(qtbot, tmp_path: Path, monkeypatch):
    """A flip can still be saved; the refused mask edits put nothing in that Save."""
    view, state, section, mask_path, _warnings = _prep_with_mask(
        qtbot, tmp_path, monkeypatch, b"not a png"
    )
    for edit in _EDITS.values():
        edit(view)
    section.preprocessing.flip_horizontal = True
    view.mark_flip_changed()

    assert view.save() is True

    assert mask_path.read_bytes() == b"not a png"
    assert section.preprocessing.slice_mask_path == str(mask_path)
    assert not state.is_dirty(section.id, "prep")


def test_reset_removes_the_unreadable_file_and_turns_editing_back_on(
    qtbot, tmp_path: Path, monkeypatch
):
    """The way out the warning offers: Reset starts a new mask."""
    view, state, section, mask_path, _warnings = _prep_with_mask(
        qtbot, tmp_path, monkeypatch, b"not a png"
    )

    assert view.clear() is True

    assert not mask_path.exists()
    assert section.preprocessing.slice_mask_path is None
    view.clear_mask()
    assert state.is_dirty(section.id, "prep")
