"""The save policy on a real MainWindow: Save all, Discard all and the unsaved-changes prompt.

Edits are drafts until saved. Save all (Ctrl+S) saves the active view plus every
other unsaved section and step, then writes the project file once; Discard all
reloads the last-saved project; anything that would lose drafts first asks
Save / Discard / Cancel (``MainWindow.confirm_discard_active_draft``).
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QMessageBox

from fakes import fake_atlas, make_section
from verso.engine.io import image_io
from verso.engine.io.annotation_io import load_annotations
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, ChannelSpec, Project
from verso.gui import file_dialogs, menus
from verso.gui import main_window as main_window_module
from verso.gui.controllers import project_controller

_SHAPE = (40, 30, 20)  # (AP, DV, LR)
_PLANE = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]  # coronal, inside _SHAPE


def _atlas():
    """A fake atlas with one coloured region, so the Align overlay really renders."""
    atlas = fake_atlas(
        np.ones(_SHAPE, np.int32),
        reference=np.full(_SHAPE, 100, np.uint8),
        color_dict={1: (200, 50, 50)},
    )
    atlas.atlas_name = "allen_mouse_25um"
    atlas.resolution_um = 25.0
    return atlas


@pytest.fixture(autouse=True)
def _working_image(monkeypatch):
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((80, 100, 3), np.uint8)
    )


@pytest.fixture
def opened(main_window, tmp_path):
    """The window with a saved three-section project open: ``(window, project_path)``.

    s001 has a saved alignment; s002 and s003 carry only automatic proposals.
    """
    main_window._state._atlas = _atlas()  # already loaded, so no atlas download starts
    thumbnails = tmp_path / "thumbnails"
    sections = [
        make_section(
            f"s00{i}",
            i,
            thumbnail_path=str(thumbnails / f"s00{i}.ome.tif"),
            plane=_PLANE if i == 1 else None,
            work=(100, 80),
            full=(1000, 800),
        )
        for i in (1, 2, 3)
    ]
    project = Project(
        name="p",
        atlas=AtlasRef(name="allen_mouse_25um"),
        channels=[ChannelSpec("c0")],
        sections=sections,
    )
    path = tmp_path / "project-verso.json"
    project.save(path)
    main_window._state.load_project(project, path)
    yield main_window, path
    # A failing test may leave annotation edits behind; closing the window at
    # teardown would then wait on the real "Unsaved changes" prompt.
    main_window._annotations._dirty = False


def _count_project_writes(monkeypatch) -> list:
    writes: list = []
    save = Project.save

    def counting_save(self, path):
        writes.append(path)
        return save(self, path)

    monkeypatch.setattr(Project, "save", counting_save)
    return writes


def _answer_unsaved_prompt(monkeypatch, button) -> list[str]:
    """Answer the "Unsaved changes" prompt with ``button``; returns the texts asked."""
    asked: list[str] = []

    def question(_parent, _title, text, *_args):
        asked.append(text)
        return button

    monkeypatch.setattr(main_window_module.QMessageBox, "question", question)
    return asked


def _save_all_action(window) -> QAction:
    return next(a for a in window.findChildren(QAction) if a.text() == "&Save all")


def _edit_plane(window, section) -> list[float]:
    """An unsaved Align edit on ``section``, as a drag in the Align view leaves it."""
    edited = [v + 1.0 for v in section.alignment.current_anchoring]
    section.alignment.current_anchoring = edited
    if not section.alignment.is_registered:
        section.alignment.source = "manual"  # as MainWindow._on_anchoring_changed tags it
    window._state.mark_dirty(section.id, "align")
    return edited


# ----------------------------------------------------------------------
# Save all
# ----------------------------------------------------------------------


def test_save_all_saves_the_active_view_and_every_other_draft_in_one_write(opened, monkeypatch):
    window, path = opened
    state = window._state
    s1, s2, s3 = state.project.sections
    # Drafts on a section that is not the visible one: a mask, a plane, a control point.
    mask = np.zeros((80, 100), bool)
    mask[10:20, 10:20] = True
    state.set_working(s2.id, "prep", mask)
    state.mark_dirty(s2.id, "prep")
    proposed = _edit_plane(window, s2)
    s2.warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    state.mark_dirty(s2.id, "warp")
    # The visible section, in Align, with an edited plane.
    window._switch_view(menus.VIEW_ALIGN)
    edited = _edit_plane(window, s1)
    writes = _count_project_writes(monkeypatch)

    _save_all_action(window).trigger()  # File > Save all, Ctrl+S

    assert writes == [path]
    assert not state.any_dirty()
    assert s1.alignment.stored_anchoring == edited
    assert s2.alignment.stored_anchoring == proposed and s2.alignment.is_registered
    assert s2.warp.status == AlignmentStatus.COMPLETE
    assert s2.preprocessing.slice_mask_path and not state.has_working(s2.id, "prep")
    assert not s3.alignment.is_registered  # untouched and not visible: still a proposal

    on_disk = Project.load(path)
    d1, d2, d3 = on_disk.sections
    assert d1.alignment.stored_anchoring == edited
    assert d2.alignment.is_registered and len(d2.warp.control_points) == 1
    assert d2.preprocessing.slice_mask_path == s2.preprocessing.slice_mask_path
    assert (path.parent / "masks" / "s002-slice-mask.png").is_file()
    assert not d3.alignment.is_registered
    # Annotations were not edited, so no folder is made for them.
    assert not (path.parent / "annotations").exists()


def test_save_all_is_on_ctrl_s(main_window):
    assert _save_all_action(main_window).shortcut() == QKeySequence(QKeySequence.StandardKey.Save)


def test_save_all_keeps_the_plane_unsaved_control_points_were_placed_on(opened):
    """Control points accept the plane they were placed on (see ``commit_warp``)."""
    window, _path = opened
    state = window._state
    s1, s2, _s3 = state.project.sections
    placed_on = list(s2.alignment.current_anchoring)  # an untouched proposal
    s2.warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    state.mark_dirty(s2.id, "warp")
    window._switch_view(menus.VIEW_ALIGN)
    _edit_plane(window, s1)  # saving this keyframe re-interpolates the proposals

    assert window._project.save_all() is True

    assert s2.warp.status == AlignmentStatus.COMPLETE
    assert s2.alignment.stored_anchoring == placed_on


def test_save_all_also_saves_unsaved_annotations(opened):
    window, path = opened
    window._annotations.new_point_series()
    assert window._annotations.is_dirty()

    assert window._project.save_all() is True

    assert not window._annotations.is_dirty()
    assert [a.title for a in load_annotations(path.parent)] == ["points"]


def test_save_all_without_a_project_saves_nothing(main_window):
    assert main_window._project.save_all() is False


# ----------------------------------------------------------------------
# Save project as
# ----------------------------------------------------------------------


def _pick_save_path(monkeypatch, path) -> None:
    """Answer the "Save Project As" file picker with ``path`` ("" cancels it)."""
    monkeypatch.setattr(file_dialogs, "save_file", lambda *_args, **_kwargs: str(path))


def test_save_as_saves_every_draft_into_the_new_file_only(opened, monkeypatch, tmp_path):
    window, path = opened
    s2 = window._state.project.sections[1]
    edited = _edit_plane(window, s2)  # a draft on a section that is not the visible one
    old_file = path.read_text(encoding="utf-8")
    copy = tmp_path / "elsewhere" / "copy.json"
    _pick_save_path(monkeypatch, copy)

    assert window._project.save_project_as() is True

    assert window._state.project_path == copy
    assert not window._state.any_dirty()
    assert Project.load(copy).sections[1].alignment.stored_anchoring == edited
    assert path.read_text(encoding="utf-8") == old_file


def test_a_failed_save_as_keeps_the_project_path(opened, monkeypatch, tmp_path):
    window, path = opened
    in_the_way = tmp_path / "a-file"
    in_the_way.write_text("not a folder")
    _pick_save_path(monkeypatch, in_the_way / "copy.json")
    reported: list[str] = []
    monkeypatch.setattr(
        project_controller.QMessageBox, "critical", lambda _p, title, _text: reported.append(title)
    )

    assert window._project.save_project_as() is False

    assert reported == ["Cannot save project"]
    assert window._state.project_path == path


def test_cancelling_the_file_prompt_of_a_project_without_a_file_saves_nothing(opened, monkeypatch):
    window, _path = opened
    window._state._project_path = None
    s2 = window._state.project.sections[1]
    _edit_plane(window, s2)
    _pick_save_path(monkeypatch, "")

    assert window._project.save_all() is False

    assert window._state.is_dirty(s2.id, "align")
    assert not s2.alignment.is_registered


# ----------------------------------------------------------------------
# Discard all
# ----------------------------------------------------------------------


def test_discard_all_reloads_the_last_saved_project(opened):
    window, path = opened
    state = window._state
    before = state.project
    s1, s2, _s3 = before.sections
    _edit_plane(window, s1)
    s2.warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    state.mark_dirty(s2.id, "warp")
    s2.preprocessing.flip_horizontal = True
    state.mark_dirty(s2.id, "prep")
    state.set_section(1)

    window._project.discard_all()

    assert state.project is not before
    assert state.project_path == path
    assert not state.any_dirty()
    r1, r2, _r3 = state.project.sections
    assert r1.alignment.current_anchoring == _PLANE and r1.alignment.stored_anchoring == _PLANE
    assert r2.warp.control_points == [] and not r2.preprocessing.flip_horizontal
    assert state.section_index == 0


# ----------------------------------------------------------------------
# The "Unsaved changes" prompt
# ----------------------------------------------------------------------


def test_nothing_unsaved_means_no_prompt(opened, monkeypatch):
    window, _path = opened
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    assert window.confirm_discard_active_draft() is True
    assert asked == []


def test_the_prompt_names_what_is_unsaved(opened, monkeypatch):
    window, _path = opened
    s1, s2, _s3 = window._state.project.sections
    _edit_plane(window, s1)
    _edit_plane(window, s2)
    window._state.mark_dirty(s2.id, "warp")  # a second step of the same section
    window._annotations.new_point_series()
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    assert window.confirm_discard_active_draft() is False

    assert len(asked) == 1
    assert "2 section(s) and annotations" in asked[0]


def test_save_at_the_prompt_saves_everything_and_lets_the_caller_proceed(opened, monkeypatch):
    window, path = opened
    s2 = window._state.project.sections[1]
    edited = _edit_plane(window, s2)
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Save)

    assert window.confirm_discard_active_draft() is True

    assert not window._state.any_dirty()
    assert window._state.project.sections[1] is s2  # saved in place, not reloaded
    assert Project.load(path).sections[1].alignment.stored_anchoring == edited


def test_discard_at_the_prompt_reloads_the_project_and_lets_the_caller_proceed(opened, monkeypatch):
    window, path = opened
    before = window._state.project
    _edit_plane(window, before.sections[0])
    window._annotations.new_point_series()
    saved_file = path.read_text(encoding="utf-8")
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Discard)

    assert window.confirm_discard_active_draft() is True

    assert window._state.project is not before
    assert window._state.project.sections[0].alignment.current_anchoring == _PLANE
    assert not window._state.any_dirty() and not window._annotations.is_dirty()
    assert path.read_text(encoding="utf-8") == saved_file
    assert not (path.parent / "annotations").exists()


def test_cancel_at_the_prompt_changes_nothing_and_stops_the_caller(opened, monkeypatch):
    window, path = opened
    before = window._state.project
    edited = _edit_plane(window, before.sections[0])
    saved_file = path.read_text(encoding="utf-8")
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    assert window.confirm_discard_active_draft() is False

    assert window._state.project is before
    assert before.sections[0].alignment.current_anchoring == edited
    assert window._state.is_dirty("s001", "align")
    assert path.read_text(encoding="utf-8") == saved_file


def test_closing_the_window_is_refused_when_the_prompt_is_cancelled(opened, monkeypatch):
    window, _path = opened
    _edit_plane(window, window._state.project.sections[0])
    window.show()
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    assert window.close() is False

    assert len(asked) == 1 and window.isVisible()
