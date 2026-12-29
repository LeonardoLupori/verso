"""The save policy on a real MainWindow: what a write holds, Save all, Discard all, the prompt.

Edits are drafts until saved. Whatever writes the project file, the file holds
each section's alignment and warp as last saved, never an unsaved edit (issue
#77). Save all (Ctrl+S) saves the active view plus every other unsaved section
and step, then writes the project file once; Discard all, and File > Revert to
saved after asking, reload the last-saved project; anything that would lose
drafts first asks Save / Discard / Cancel
(``MainWindow.confirm_discard_active_draft``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QMessageBox

from fakes import SMALL_CORONAL, make_project, make_section
from verso.engine import deepslice, drafts
from verso.engine import sections as sections_module
from verso.engine.anchoring import anchoring_center
from verso.engine.drafts import SavedSteps
from verso.engine.export_rules import ExportRules
from verso.engine.io.annotation_io import load_annotations
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import ChannelSpec, Project
from verso.engine.preprocessing import load_mask
from verso.gui import main_window as main_window_module
from verso.gui import menus
from verso.gui.controllers import job_controller, project_controller
from verso.gui.dialogs.export_rules import ExportRulesDialog
from verso.gui.dialogs.new_project import SaveProjectAsDialog


@pytest.fixture
def opened(open_project, tmp_path):
    """The window with a saved three-section project open: ``(window, project_path)``.

    s001 has a saved alignment; s002 and s003 carry only automatic proposals.
    """
    thumbnails = tmp_path / "thumbnails"
    sections = [
        make_section(
            f"s00{i}",
            i,
            thumbnail_path=str(thumbnails / f"s00{i}.ome.tif"),
            plane=SMALL_CORONAL if i == 1 else None,
            work=(100, 80),
            full=(1000, 800),
        )
        for i in (1, 2, 3)
    ]
    path = tmp_path / "project-verso.json"
    window = open_project(make_project(*sections, channels=[ChannelSpec("c0")]), path)
    yield window, path
    # A failing test may leave annotation edits behind; closing the window at
    # teardown would then wait on the real "Unsaved changes" prompt.
    window._annotations._dirty = False


def _count_project_writes(monkeypatch) -> list:
    writes: list = []
    save = SavedSteps.save

    def counting_save(self, project, path):
        writes.append(path)
        return save(self, project, path)

    monkeypatch.setattr(SavedSteps, "save", counting_save)
    return writes


def _answer_unsaved_prompt(monkeypatch, button) -> list[str]:
    """Answer the "Unsaved changes" prompt with ``button``; returns the texts asked."""
    asked: list[str] = []

    def exec_(box) -> int:
        asked.append(box.text())
        return button.value

    monkeypatch.setattr(main_window_module.QMessageBox, "exec", exec_)
    return asked


def _errors_shown(monkeypatch) -> list[str]:
    """Swallow the project controller's error boxes; returns their titles."""
    shown: list[str] = []
    monkeypatch.setattr(
        project_controller.QMessageBox, "critical", lambda _p, title, _text: shown.append(title)
    )
    return shown


def _fail_project_writes(monkeypatch) -> None:
    """Every write of a project file fails, as on a full disk."""

    def fail(_data, _path):
        raise OSError("disk full")

    monkeypatch.setattr(drafts, "write_project_json", fail)


def _action(window, text: str) -> QAction:
    """The window's menu action labelled ``text``."""
    return next(a for a in window.findChildren(QAction) if a.text() == text)


def _edit_plane(window, section) -> list[float]:
    """An unsaved Align edit on ``section``, as a drag in the Align view leaves it."""
    edited = [v + 1.0 for v in section.alignment.current_anchoring]
    section.alignment.current_anchoring = edited
    if not section.alignment.is_registered:
        section.alignment.source = "manual"  # as AlignView._apply_edit tags it
    window._state.mark_dirty(section.id, "align")
    return edited


def _add_point(window, section) -> ControlPoint:
    """An unsaved control point on ``section``, as a click in the Warp view leaves it."""
    point = ControlPoint(0.1, 0.2, 0.3, 0.4)
    section.warp.control_points.append(point)
    window._state.mark_dirty(section.id, "warp")
    return point


def _show(window, view, index: int) -> None:
    window._switch_view(view)
    window._state.set_section(index)


def _paint_in_prep(window, x: float, y: float) -> None:
    """One brush dab on the section Prep shows, through the canvas as a click arrives."""
    prep = window._prep
    prep.set_draw_mode("brush")
    prep.set_brush_size(4)
    prep.canvas.canvas_clicked.emit(x, y)


def _in_file(path, index: int):
    """Section ``index`` as the project file holds it."""
    return Project.load(path).sections[index]


def _saved_point_on_s1(window) -> ControlPoint:
    """Give s001 one saved control point, through the Warp view's Save."""
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_WARP, 0)
    point = _add_point(window, s1)
    window._saves.on_save("warp")
    assert not window._state.any_dirty()
    return point


def _run_deepslice_on_s1(window, monkeypatch) -> list[float]:
    """DeepSlice proposes a plane for s001, emptying its control points; returns the plane."""
    proposed = [v + 2.0 for v in SMALL_CORONAL]

    def apply_deepslice_suggestions(project, _result, *, reverse_axis):
        section = project.sections[0]
        section.alignment.set_auto_proposal(list(proposed), source="deepslice")
        section.warp.control_points.clear()
        return {section.id}

    monkeypatch.setattr(deepslice, "apply_deepslice_suggestions", apply_deepslice_suggestions)
    window._jobs._on_deepslice_done(object())
    return proposed


# ----------------------------------------------------------------------
# A write holds only what was saved (issue #77)
# ----------------------------------------------------------------------


def test_saving_one_section_keeps_another_sections_unsaved_points_out_of_the_file(opened):
    window, path = opened
    s1, s2, _s3 = window._state.project.sections
    _add_point(window, s1)
    _show(window, menus.VIEW_ALIGN, 1)
    edited = _edit_plane(window, s2)

    window._saves.on_save("align")  # the Save button of the Align view, on s002

    assert _in_file(path, 1).alignment.stored_anchoring == edited
    assert _in_file(path, 0).warp.control_points == []
    assert window._state.is_dirty(s1.id, "warp") and len(s1.warp.control_points) == 1

    window._project.discard_all()  # and so Discard really goes back

    assert window._state.project.sections[0].warp.control_points == []


def test_align_save_keeps_the_same_sections_unsaved_points_out_of_the_file(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_ALIGN, 0)
    edited = _edit_plane(window, s1)
    _add_point(window, s1)

    window._saves.on_save("align")

    in_file = _in_file(path, 0)
    assert in_file.alignment.stored_anchoring == edited
    assert in_file.warp.control_points == []
    assert window._state.is_dirty(s1.id, "warp") and not window._state.is_dirty(s1.id, "align")


def test_prep_save_writes_the_mask_and_no_unsaved_plane_or_points(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _edit_plane(window, s1)
    _add_point(window, s1)
    _show(window, menus.VIEW_PREP, 0)
    window._prep.autodetect_mask()

    window._saves.on_save("prep")

    in_file = _in_file(path, 0)
    assert in_file.preprocessing.slice_mask_path
    assert in_file.alignment.stored_anchoring == SMALL_CORONAL
    assert in_file.warp.control_points == []
    assert window._state.is_dirty(s1.id, "align") and window._state.is_dirty(s1.id, "warp")


def test_warp_save_on_a_never_saved_section_saves_the_plane_under_the_points(opened):
    window, path = opened
    s2 = window._state.project.sections[1]
    _show(window, menus.VIEW_WARP, 1)
    placed_on = list(s2.alignment.current_anchoring)  # an untouched proposal
    _add_point(window, s2)

    window._saves.on_save("warp")

    in_file = _in_file(path, 1)
    assert in_file.alignment.stored_anchoring == placed_on
    assert len(in_file.warp.control_points) == 1
    assert not window._state.any_dirty()


def test_warp_save_saves_the_edited_plane_the_points_were_placed_on(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_WARP, 0)
    edited = _edit_plane(window, s1)
    _add_point(window, s1)

    window._saves.on_save("warp")

    in_file = _in_file(path, 0)
    assert in_file.alignment.stored_anchoring == edited
    assert len(in_file.warp.control_points) == 1
    assert not window._state.any_dirty()


def test_warp_save_without_points_leaves_an_unsaved_plane_edit_unsaved(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_WARP, 0)
    _edit_plane(window, s1)

    window._saves.on_save("warp")

    assert _in_file(path, 0).alignment.stored_anchoring == SMALL_CORONAL
    assert window._state.is_dirty(s1.id, "align")


def test_align_save_after_deepslice_saves_the_new_plane_without_the_old_points(opened, monkeypatch):
    window, path = opened
    _saved_point_on_s1(window)
    _show(window, menus.VIEW_ALIGN, 0)
    proposed = _run_deepslice_on_s1(window, monkeypatch)

    window._saves.on_save("align")

    in_file = _in_file(path, 0)
    assert in_file.alignment.stored_anchoring == proposed
    assert in_file.warp.control_points == []
    assert not window._state.any_dirty()


def test_clear_edits_after_deepslice_brings_back_the_plane_and_its_points(opened, monkeypatch):
    window, _path = opened
    s1 = window._state.project.sections[0]
    point = _saved_point_on_s1(window)
    _show(window, menus.VIEW_ALIGN, 0)
    _run_deepslice_on_s1(window, monkeypatch)
    assert s1.warp.control_points == []

    window._saves.on_revert("align")  # "Clear edits"

    assert s1.alignment.stored_anchoring == SMALL_CORONAL and s1.alignment.is_registered
    assert s1.alignment.current_anchoring == SMALL_CORONAL
    assert s1.warp.control_points == [point]
    assert not window._state.any_dirty()


def test_clear_edits_on_a_never_saved_section_goes_back_to_the_default_proposal(opened):
    window, path = opened
    s2 = window._state.project.sections[1]
    _show(window, menus.VIEW_ALIGN, 1)
    proposal = list(s2.alignment.current_anchoring)
    _edit_plane(window, s2)
    on_disk = path.read_text(encoding="utf-8")

    window._saves.on_revert("align")

    assert s2.alignment.current_anchoring == proposal
    assert not s2.alignment.is_registered and s2.alignment.source != "manual"
    assert not window._state.any_dirty()
    assert path.read_text(encoding="utf-8") == on_disk


def test_align_reset_also_deletes_the_sections_unsaved_points_for_good(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _saved_point_on_s1(window)
    _add_point(window, s1)  # a second, unsaved one
    _show(window, menus.VIEW_ALIGN, 0)

    window._saves.on_clear("align")  # "Reset"

    in_file = _in_file(path, 0)
    assert not in_file.alignment.is_registered and in_file.warp.control_points == []
    assert not window._state.any_dirty()
    _show(window, menus.VIEW_WARP, 0)
    window._saves.on_revert("warp")  # nothing saved is left to go back to
    assert s1.warp.control_points == []


def test_clear_edits_after_save_all_goes_back_to_what_save_all_saved(opened):
    window, path = opened
    s2 = window._state.project.sections[1]
    saved = _edit_plane(window, s2)
    assert window._project.save_all() is True
    _show(window, menus.VIEW_ALIGN, 1)
    _edit_plane(window, s2)

    window._saves.on_revert("align")

    assert s2.alignment.current_anchoring == saved and s2.alignment.is_registered
    assert not window._state.any_dirty()
    assert _in_file(path, 1).alignment.stored_anchoring == saved


def test_a_batch_clear_is_what_later_writes_hold(opened, monkeypatch):
    window, path = opened
    s1 = window._state.project.sections[0]
    _saved_point_on_s1(window)
    monkeypatch.setattr(
        job_controller.QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes
    )

    window._jobs.clear_all_manual_cps()
    assert window._project.write_project() is True  # any later write

    assert s1.warp.control_points == []
    assert _in_file(path, 0).warp.control_points == []
    assert _in_file(path, 0).alignment.stored_anchoring == SMALL_CORONAL


def test_changing_the_export_rules_asks_nothing_and_leaves_unsaved_edits_unsaved(
    opened, monkeypatch
):
    window, path = opened
    s1 = window._state.project.sections[0]
    edited = _edit_plane(window, s1)
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    def choose_a_fallback(dialog) -> ExportRulesDialog.DialogCode:
        dialog._fallback_buttons["no_control_points"].setChecked(True)
        return ExportRulesDialog.DialogCode.Accepted

    monkeypatch.setattr(ExportRulesDialog, "exec", choose_a_fallback)

    assert window._export.edit_export_rules() == ExportRules(no_control_points="alignment_only")

    assert asked == []
    on_disk = Project.load(path)
    assert on_disk.export_rules == ExportRules(no_control_points="alignment_only")
    assert on_disk.sections[0].alignment.stored_anchoring == SMALL_CORONAL
    assert s1.alignment.current_anchoring == edited and window._state.is_dirty(s1.id, "align")


# ----------------------------------------------------------------------
# Settings are written when changed (issue #81)
# ----------------------------------------------------------------------


def test_a_committed_channel_edit_is_in_the_file_at_once(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _edit_plane(window, s1)
    renamed = ChannelSpec("DAPI", color=(0, 0, 255), scale=2.0)

    window._on_channels_committed([renamed])  # slider release or a discrete edit in the dialog

    on_disk = Project.load(path)
    assert on_disk.channels == [renamed]
    # The draft stays a draft.
    assert on_disk.sections[0].alignment.stored_anchoring == SMALL_CORONAL
    assert window._state.is_dirty(s1.id, "align")

    window._project.discard_all()  # a setting is not a draft: Discard keeps it

    assert window._state.project.channels == [renamed]


def test_a_control_point_style_change_is_in_the_file_at_once(opened):
    window, path = opened
    s1 = window._state.project.sections[0]
    _add_point(window, s1)

    window._props.warp.cp.style_changed.emit(17, "Square", "#00ff00")

    on_disk = Project.load(path)
    assert (on_disk.cp_size, on_disk.cp_shape, on_disk.cp_color) == (17, "Square", "#00ff00")
    assert on_disk.sections[0].warp.control_points == []
    assert window._state.is_dirty(s1.id, "warp")
    assert (window._warp._cp_size, window._warp._cp_shape) == (17, "Square")


def test_a_settings_change_in_a_project_without_a_file_is_kept_in_memory(opened):
    window, path = opened
    on_disk = path.read_text(encoding="utf-8")
    window._state._project_path = None

    window._props.warp.cp.style_changed.emit(17, "Square", "#00ff00")

    assert window._state.project.cp_size == 17
    assert path.read_text(encoding="utf-8") == on_disk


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

    _action(window, "&Save all").trigger()  # File > Save all, Ctrl+S

    assert writes == [path]
    assert not state.any_dirty()
    assert s1.alignment.stored_anchoring == edited
    assert s2.alignment.stored_anchoring == proposed and s2.alignment.is_registered
    assert s2.warp.status == AlignmentStatus.COMPLETE
    assert s2.preprocessing.slice_mask_path and state.get_working(s2.id, "prep") is None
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


@pytest.mark.parametrize("at_the_prompt", [False, True], ids=["save all", "save at the prompt"])
def test_save_all_does_not_accept_the_visible_untouched_proposal(
    opened, monkeypatch, at_the_prompt
):
    """Issue #109: an export must not pick up a plane nobody saved."""
    window, path = opened
    _s1, s2, s3 = window._state.project.sections
    _show(window, menus.VIEW_ALIGN, 2)  # s003: an untouched proposal, on screen
    _edit_plane(window, s2)

    if at_the_prompt:
        _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Save)
        assert window.confirm_discard_active_draft() is True
    else:
        assert window._project.save_all() is True

    assert s2.alignment.is_registered
    assert not s3.alignment.is_registered
    assert not _in_file(path, 2).alignment.is_registered


def test_the_align_save_button_accepts_an_untouched_proposal(opened):
    window, path = opened
    s3 = window._state.project.sections[2]
    _show(window, menus.VIEW_ALIGN, 2)
    proposal = list(s3.alignment.current_anchoring)
    bar = window._props.align.save_bar
    assert bar._save_btn.isEnabled() and not bar._revert_btn.isEnabled()

    bar._save_btn.click()

    assert _in_file(path, 2).alignment.stored_anchoring == proposal
    assert not window._props.align.save_bar._save_btn.isEnabled()  # saved: nothing left to accept


def test_the_align_save_button_is_idle_on_a_saved_untouched_section(opened):
    window, _path = opened
    _show(window, menus.VIEW_ALIGN, 0)

    assert not window._props.align.save_bar._save_btn.isEnabled()


def test_save_all_is_on_ctrl_s(main_window):
    save_all = _action(main_window, "&Save all")
    assert save_all.shortcut() == QKeySequence(QKeySequence.StandardKey.Save)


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


def test_prep_comes_back_to_the_mask_save_all_wrote_from_another_view(opened):
    """Issue #151: Prep kept the mask and the undo history from before the save."""
    window, _path = opened
    prep = window._prep
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_PREP, 0)
    _paint_in_prep(window, 20.0, 20.0)
    window._saves.on_save("prep")
    _paint_in_prep(window, 60.0, 50.0)  # an unsaved edit of the saved mask
    edited = prep._current_mask.copy()
    prep.canvas._vb.setRange(xRange=(10, 40), yRange=(10, 30), padding=0)
    zoomed = prep.canvas._vb.viewRange()

    window._switch_view(menus.VIEW_ALIGN)
    _action(window, "&Save all").trigger()
    window._switch_view(menus.VIEW_PREP)
    prep.undo()  # Ctrl+Z: nothing from before the save to go back to

    np.testing.assert_array_equal(prep._current_mask, edited)
    np.testing.assert_array_equal(load_mask(s1.preprocessing.slice_mask_path, (80, 100)), edited)
    assert not window._state.any_dirty()
    assert prep.canvas._vb.viewRange() == zoomed  # the image was not loaded again


# ----------------------------------------------------------------------
# Undo and what is saved
# ----------------------------------------------------------------------


def test_an_undone_edit_leaves_a_proposal_following_the_saved_planes(opened):
    """Issue #122: nudged and undone, a proposal kept its old plane and Save all saved it."""
    window, path = opened
    _s1, s2, s3 = window._state.project.sections
    _show(window, menus.VIEW_ALIGN, 1)
    proposal = list(s2.alignment.current_anchoring)
    window._align._navigator._sag._btn_right.click()  # one step along the series
    assert s2.alignment.current_anchoring != proposal

    window._align.undo()

    assert s2.alignment.current_anchoring == proposal and not window._state.any_dirty()
    _show(window, menus.VIEW_ALIGN, 2)
    _edit_plane(window, s3)
    window._saves.on_save("align")  # a new saved plane next to it
    assert s2.alignment.current_anchoring != proposal
    assert s2.alignment.source == "series_interpolation"
    assert window._project.save_all() is True
    assert not _in_file(path, 1).alignment.is_registered  # still nobody saved it


def test_undo_onto_the_saved_plane_keeps_a_replaced_alignment_unsaved(opened, monkeypatch):
    """The flag was cleared, and the next Save all dropped the saved plane from the file."""
    window, path = opened
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_ALIGN, 0)
    _run_deepslice_on_s1(window, monkeypatch)
    navigator = window._align._navigator
    navigator.anchoring_changed.emit(list(SMALL_CORONAL))  # by hand, back onto the saved plane
    assert s1.alignment.current_anchoring == SMALL_CORONAL and not s1.alignment.is_registered
    navigator.anchoring_changed.emit([v + 1.0 for v in SMALL_CORONAL])

    window._align.undo()

    assert s1.alignment.current_anchoring == SMALL_CORONAL
    assert window._state.is_dirty(s1.id, "align")
    assert window._project.save_all() is True
    assert _in_file(path, 0).alignment.stored_anchoring == SMALL_CORONAL


def test_undo_does_not_reach_back_past_a_save_all_the_view_took_no_part_in(opened):
    """Without an atlas the Align view saves nothing itself; Save all still saves the plane."""
    window, path = opened
    s1 = window._state.project.sections[0]
    _show(window, menus.VIEW_ALIGN, 0)
    window._state._atlas = None  # still downloading, or the download failed
    window._panel.set_atlas(None)
    window._panel.overlay_panned.emit(10.0, 0.0)
    edited = list(s1.alignment.current_anchoring)
    assert edited != SMALL_CORONAL

    assert window._project.save_all() is True
    window._align.undo()

    assert s1.alignment.current_anchoring == edited == _in_file(path, 0).alignment.stored_anchoring
    assert not window._state.any_dirty()


def test_undoing_a_point_on_a_plane_deepslice_replaced_leaves_warp_as_it_was(opened, monkeypatch):
    """DeepSlice emptied the saved points with the plane; that is Align's unsaved change."""
    window, _path = opened
    s1 = window._state.project.sections[0]
    _saved_point_on_s1(window)
    _run_deepslice_on_s1(window, monkeypatch)
    assert s1.warp.control_points == [] and not window._state.is_dirty(s1.id, "warp")
    window._panel.canvas_clicked.emit(50.0, 40.0)
    assert len(s1.warp.control_points) == 1 and window._state.is_dirty(s1.id, "warp")

    window._warp.undo()

    assert s1.warp.control_points == []
    assert not window._state.is_dirty(s1.id, "warp")
    assert window._state.is_dirty(s1.id, "align")


# ----------------------------------------------------------------------
# A new section order
# ----------------------------------------------------------------------


def _coronal_at(ap: float) -> list[float]:
    """A coronal plane of the small atlas at ``ap``."""
    return [0.0, ap, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]


def test_a_new_slice_index_keeps_unsaved_planes_and_reseeds_only_untouched_proposals(
    open_project, tmp_path
):
    sections = [
        make_section(sid, index, plane=plane, work=(100, 80), full=(1000, 800))
        for sid, index, plane in [
            ("s1", 1, _coronal_at(10.0)),
            ("s2", 2, None),
            ("s3", 3, None),
            ("s4", 4, None),
            ("s5", 5, _coronal_at(30.0)),
        ]
    ]
    path = tmp_path / "project-verso.json"
    window = open_project(make_project(*sections, channels=[ChannelSpec("c0")]), path)
    window.show()  # the Overview fills its table only while shown
    _s1, moved, with_point, untouched, last = window._state.project.sections
    edited = _edit_plane(window, moved)
    under_point = list(with_point.alignment.current_anchoring)
    point = _add_point(window, with_point)
    # The untouched proposal lies 3/4 of the way from s1 to s5.
    assert anchoring_center(untouched.alignment.current_anchoring)[1] == pytest.approx(25.0)

    window._overview._table.item(4, 0).setText("9")  # s5 becomes slice 9

    assert last.slice_index == 9
    assert moved.alignment.current_anchoring == edited
    assert window._state.is_dirty(moved.id, "align")
    assert with_point.alignment.current_anchoring == under_point
    assert with_point.warp.control_points == [point]
    # Slice 4 now lies 3/8 of the way from slice 1 to slice 9.
    assert anchoring_center(untouched.alignment.current_anchoring)[1] == pytest.approx(17.5)

    assert window._project.save_all() is True

    assert _in_file(path, 1).alignment.stored_anchoring == edited
    assert _in_file(path, 2).alignment.stored_anchoring == under_point


@pytest.fixture
def series(open_project, tmp_path):
    """``series(hand_index)`` opens brain_s010 … brain_s050 with s4's slice index typed by hand.

    Returns ``(window, s4)``. s1 and s5 are saved at AP 10 and 30, so an untouched
    proposal lies on the line between them: at AP 25 for s4 once it is slice 40
    again, as its filename says.
    """

    def open_(hand_index: int):
        planes = [_coronal_at(10.0), None, None, None, _coronal_at(30.0)]
        sections = [
            make_section(
                f"s{i}",
                hand_index if i == 4 else 10 * i,
                original_path=f"brain_s0{i}0.tif",
                plane=plane,
                work=(100, 80),
                full=(1000, 800),
            )
            for i, plane in enumerate(planes, start=1)
        ]
        project = make_project(*sections, channels=[ChannelSpec("c0")])
        project.sort_sections()
        window = open_project(project, tmp_path / "project-verso.json")
        return window, sections[3]

    return open_


def _reorder_by_filename(window, monkeypatch) -> None:
    """Image ▸ Reorder slices based on filename, answered OK."""
    monkeypatch.setattr(
        project_controller.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Ok,
    )
    _action(window, "Reorder slices based on &filename…").trigger()


def test_reorder_by_filename_ends_the_undo_history_of_the_view_on_screen(series, monkeypatch):
    """Ctrl+Z brought back the old order's proposal, as an untouched one (issue #152)."""
    window, s4 = series(45)  # slice 45 and slice 40 are the same place in the list
    _show(window, menus.VIEW_ALIGN, 3)
    assert anchoring_center(s4.alignment.current_anchoring)[1] == pytest.approx(27.5)
    window._align._navigator._sag._btn_right.click()  # one step along the series
    nudged = list(s4.alignment.current_anchoring)
    assert anchoring_center(nudged)[1] == pytest.approx(28.5)

    _reorder_by_filename(window, monkeypatch)
    assert s4.slice_index == 40 and window._state.current_section is s4
    window._align.undo()

    assert s4.alignment.current_anchoring == nudged
    assert s4.alignment.source == "manual"
    assert window._state.is_dirty(s4.id, "align")


@pytest.mark.parametrize("hand_index", [45, 25], ids=["same place", "moves"])
def test_reorder_by_filename_shows_the_proposal_of_the_new_order(series, monkeypatch, hand_index):
    """The untouched proposal was re-seeded behind the view, which kept showing the old one."""
    window, s4 = series(hand_index)
    sections = window._state.project.sections
    _show(window, menus.VIEW_ALIGN, sections.index(s4))
    old = list(s4.alignment.current_anchoring)
    drawn: list[list[float]] = []
    window._panel.overlay_updated.connect(lambda plane, _w, _h: drawn.append(plane))

    _reorder_by_filename(window, monkeypatch)

    proposal = s4.alignment.current_anchoring
    assert sections.index(s4) == 3 and window._state.current_section is s4
    assert proposal != old and anchoring_center(proposal)[1] == pytest.approx(25.0)
    assert s4.alignment.source == "series_interpolation" and not window._state.any_dirty()
    assert drawn and drawn[-1] == proposal
    assert window._align._navigator._anchoring == proposal
    window._align._navigator._sag._btn_right.click()  # the next nudge starts from it
    assert anchoring_center(s4.alignment.current_anchoring)[1] == pytest.approx(26.0)


def test_reorder_by_filename_keeps_the_filmstrip_dots(series, monkeypatch):
    """The tiles are rebuilt for the new order; they came back without their dots."""
    window, _s4 = series(45)
    _show(window, menus.VIEW_ALIGN, 3)
    dots = [button._status_color for button in window._filmstrip._buttons]
    assert None not in dots and len(set(dots)) == 2  # saved and not saved

    _reorder_by_filename(window, monkeypatch)

    assert [button._status_color for button in window._filmstrip._buttons] == dots


@pytest.mark.parametrize("view", [menus.VIEW_OVERVIEW, menus.VIEW_ALIGN], ids=["shown", "hidden"])
def test_reorder_by_filename_shows_the_new_slice_indices_in_the_overview(series, monkeypatch, view):
    """Same order, other indices: the table kept the index typed by hand."""
    window, _s4 = series(45)
    window.show()  # the Overview fills its table only while shown
    table = window._overview._table
    assert [table.item(row, 0).text() for row in range(5)] == ["10", "20", "30", "45", "50"]
    window._switch_view(view)

    _reorder_by_filename(window, monkeypatch)
    window._switch_view(menus.VIEW_OVERVIEW)

    assert [table.item(row, 0).text() for row in range(5)] == ["10", "20", "30", "40", "50"]


def test_a_section_that_moves_in_the_list_is_loaded_once(series, monkeypatch):
    """It was loaded when its row changed, before the re-seeding, and again after it."""
    window, s4 = series(25)
    _show(window, menus.VIEW_ALIGN, 2)
    loaded: list[str] = []
    window._panel.section_loaded.connect(lambda section: loaded.append(section.id))

    _reorder_by_filename(window, monkeypatch)

    assert window._state.section_index == 3 and window._panel.section is s4
    assert loaded == ["s4"]


def test_removing_the_current_section_shows_the_one_that_takes_its_row(series, monkeypatch):
    """Same row, another section: nothing says the selection changed, yet all of it must."""
    window, _s4 = series(40)
    window.show()  # the Overview fills its table only while shown
    monkeypatch.setattr(
        project_controller.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(sections_module, "delete_section_files", lambda *_args: None)

    window._project.remove_sections(["s1", "s2"])  # s1 was current

    table = window._overview._table
    assert [table.item(row, 0).text() for row in range(table.rowCount())] == ["30", "40", "50"]
    assert window._state.section_index == 0 == table.currentRow()
    assert window._state.current_section.id == "s3"
    assert window._props.overview._title.text() == "brain_s030.tif"
    assert [button._selected for button in window._filmstrip._buttons] == [True, False, False]
    window._switch_view(menus.VIEW_ALIGN)
    assert window._panel.section is window._state.current_section


# ----------------------------------------------------------------------
# Save project as
# ----------------------------------------------------------------------


def _answer_save_as(monkeypatch, name: str, location) -> None:
    """Fill in and accept the "Save Project As" dialog (``name=""`` cancels it)."""

    def exec_(dlg) -> SaveProjectAsDialog.DialogCode:
        if not name:
            return SaveProjectAsDialog.DialogCode.Rejected
        dlg._name_edit.setText(name)
        dlg._location_edit.setText(str(location))
        dlg._on_accept()
        return SaveProjectAsDialog.DialogCode(dlg.result())

    monkeypatch.setattr(SaveProjectAsDialog, "exec", exec_)


def _save_as(qtbot, window) -> None:
    """Run Save project as to its end (the copy is made on a worker thread)."""
    window._project.save_project_as()
    qtbot.waitUntil(lambda: window._project._save_as_job is None, timeout=5000)


def test_save_as_makes_a_copy_of_the_project_and_continues_in_it(
    opened, qtbot, monkeypatch, tmp_path
):
    """The copy shares no file with the project it was saved from (#78, #136)."""
    window, path = opened
    s1, s2, _s3 = window._state.project.sections
    for relative in ("masks/s001-slice-mask.png", "annotations/cells/points.csv", "exports/x.csv"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(relative)
    edited = _edit_plane(window, s2)  # a draft on a section that is not the visible one
    old_file = path.read_text(encoding="utf-8")
    _answer_save_as(monkeypatch, "Copy", tmp_path / "elsewhere")

    _save_as(qtbot, window)

    copy = tmp_path / "elsewhere" / "Copy"
    assert window._state.project_path == copy / "Copy_verso.json"
    assert window._state.project.name == "Copy" == window._project_label.text()
    assert not window._state.any_dirty()
    # The project now uses the copied files...
    assert s1.preprocessing.slice_mask_path == str(copy / "masks" / "s001-slice-mask.png")
    assert all(Path(s.thumbnail_path).parent == copy / "thumbnails" for s in (s1, s2))
    assert (copy / "annotations" / "cells" / "points.csv").is_file()
    assert not (copy / "exports").exists()
    # ... the draft went into the copy only, and the original is as it was saved.
    in_copy = Project.load(copy / "Copy_verso.json")
    assert in_copy.name == "Copy"
    assert in_copy.sections[1].alignment.stored_anchoring == edited
    assert path.read_text(encoding="utf-8") == old_file
    assert (tmp_path / "masks" / "s001-slice-mask.png").is_file()


def test_a_cancelled_save_as_changes_nothing(opened, monkeypatch, tmp_path):
    window, path = opened
    _answer_save_as(monkeypatch, "", tmp_path)

    window._project.save_project_as()

    assert window._project._save_as_job is None
    assert window._state.project_path == path and window._state.project.name == "p"


def test_save_as_refuses_a_folder_that_is_not_empty(opened, monkeypatch, tmp_path):
    window, path = opened
    (tmp_path / "elsewhere" / "Copy").mkdir(parents=True)
    (tmp_path / "elsewhere" / "Copy" / "in-the-way.txt").write_text("x")
    warned: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, _text: warned.append(title))
    _answer_save_as(monkeypatch, "Copy", tmp_path / "elsewhere")

    window._project.save_project_as()

    assert warned == ["Folder already exists"]
    assert window._project._save_as_job is None and window._state.project_path == path


def test_a_failed_save_as_keeps_the_project_and_removes_the_copy(
    opened, qtbot, monkeypatch, tmp_path
):
    window, path = opened
    s1 = window._state.project.sections[0]
    thumbnail = s1.thumbnail_path
    _answer_save_as(monkeypatch, "Copy", tmp_path / "elsewhere")
    reported = _errors_shown(monkeypatch)
    _fail_project_writes(monkeypatch)
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    _save_as(qtbot, window)

    assert reported == ["Cannot save project"]
    assert window._state.project.name == "p" and s1.thumbnail_path == thumbnail
    assert not (tmp_path / "elsewhere" / "Copy").exists()
    assert window._state.project_path == path
    # The file that failed was the copy's: the project's own file lacks nothing.
    assert window.confirm_discard_active_draft() is True and asked == []


# ----------------------------------------------------------------------
# Discard all
# ----------------------------------------------------------------------


def test_discard_all_reloads_the_last_saved_project_on_the_same_view_and_section(opened):
    window, path = opened
    state = window._state
    before = state.project
    s1, s2, _s3 = before.sections
    _show(window, menus.VIEW_ALIGN, 1)
    _edit_plane(window, s1)
    s2.warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    state.mark_dirty(s2.id, "warp")
    state.set_working(s2.id, "prep", np.ones((80, 100), dtype=bool))  # an unsaved mask
    state.mark_dirty(s2.id, "prep")

    assert window._project.discard_all() is True

    assert state.project is not before
    assert state.project_path == path
    assert not state.any_dirty()
    assert state.get_working(s2.id, "prep") is None
    r1, r2, _r3 = state.project.sections
    assert r1.alignment.current_anchoring == SMALL_CORONAL
    assert r1.alignment.stored_anchoring == SMALL_CORONAL
    assert r2.warp.control_points == []
    assert window._current_mode == "align" and state.section_index == 1
    assert window._panel.section is r2


def _unreadable(path, monkeypatch) -> list[str]:
    """Make the project file unreadable; returns the titles of the errors shown."""
    path.write_text("not a project", encoding="utf-8")
    return _errors_shown(monkeypatch)


def test_discard_at_the_prompt_stops_the_caller_when_the_file_cannot_be_read(opened, monkeypatch):
    """Nothing is dropped: the edits stay, unsaved, instead of being taken as saved."""
    window, path = opened
    before = window._state.project
    edited = _edit_plane(window, before.sections[1])
    shown = _unreadable(path, monkeypatch)
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Discard)

    assert window.confirm_discard_active_draft() is False

    assert shown == ["Cannot open project"]
    assert window._state.project is before
    assert before.sections[1].alignment.current_anchoring == edited
    assert window._state.is_dirty("s002", "align")


def test_discard_when_closing_closes_without_reading_the_file(opened, monkeypatch):
    """So a window whose project file can no longer be read can still be closed."""
    window, path = opened
    _edit_plane(window, window._state.project.sections[0])
    window.show()
    shown = _unreadable(path, monkeypatch)
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Discard)

    assert window.close() is True

    assert shown == [] and not window.isVisible()


# ----------------------------------------------------------------------
# File > Revert to saved
# ----------------------------------------------------------------------


def _revert_to_saved(window, monkeypatch, button) -> list[str]:
    """Run File > Revert to saved, answering its question with ``button``.

    Returns the titles of the questions asked.
    """
    asked: list[str] = []

    def question(_parent, title, *_args):
        asked.append(title)
        return button

    monkeypatch.setattr(project_controller.QMessageBox, "question", question)
    _action(window, "&Revert to saved…").trigger()
    return asked


def test_revert_to_saved_brings_back_the_alignments_deepslice_replaced(opened, monkeypatch):
    """Issue #149: what was saved before DeepSlice comes back, plane and control points."""
    window, path = opened
    point = _saved_point_on_s1(window)
    saved_file = path.read_bytes()
    _run_deepslice_on_s1(window, monkeypatch)
    _show(window, menus.VIEW_ALIGN, 1)

    asked = _revert_to_saved(window, monkeypatch, QMessageBox.StandardButton.Yes)

    assert asked == ["Revert to saved"]
    r1, r2, _r3 = window._state.project.sections
    assert r1.alignment.registered_anchoring == SMALL_CORONAL
    assert r1.alignment.current_anchoring == SMALL_CORONAL
    assert r1.warp.control_points == [point]
    assert r2.alignment.has_current_anchoring and not r2.alignment.is_registered
    assert not window._state.any_dirty()
    assert path.read_bytes() == saved_file
    assert window._current_mode == "align" and window._state.section_index == 1


def test_no_at_revert_to_saved_changes_nothing(opened, monkeypatch):
    window, path = opened
    before = window._state.project
    edited = _edit_plane(window, before.sections[1])
    saved_file = path.read_bytes()

    _revert_to_saved(window, monkeypatch, QMessageBox.StandardButton.No)

    assert window._state.project is before
    assert before.sections[1].alignment.current_anchoring == edited
    assert window._state.is_dirty("s002", "align")
    assert path.read_bytes() == saved_file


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


def test_the_prompt_says_its_buttons_act_on_everything(opened, monkeypatch):
    window, _path = opened
    _edit_plane(window, window._state.project.sections[0])
    labels: list[str] = []

    def exec_(box) -> int:
        labels.extend(b.text() for b in box.buttons())
        return QMessageBox.StandardButton.Cancel.value

    monkeypatch.setattr(main_window_module.QMessageBox, "exec", exec_)

    window.confirm_discard_active_draft()

    assert {"Save all", "Discard all"} <= set(labels)


def test_discard_at_the_prompt_reloads_the_project_and_lets_the_caller_proceed(opened, monkeypatch):
    window, path = opened
    before = window._state.project
    _edit_plane(window, before.sections[0])
    window._annotations.new_point_series()
    saved_file = path.read_text(encoding="utf-8")
    _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Discard)

    assert window.confirm_discard_active_draft() is True

    assert window._state.project is not before
    assert window._state.project.sections[0].alignment.current_anchoring == SMALL_CORONAL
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


def test_an_error_in_the_save_at_the_close_prompt_keeps_the_window_open(opened, monkeypatch, qtbot):
    """Issue #107: the window must not close on edits a failed save did not write."""
    window, path = opened
    edited = _edit_plane(window, window._state.project.sections[1])
    window.show()
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Save)

    def fail() -> None:
        raise RuntimeError("a bug inside Save all")

    with monkeypatch.context() as patch, qtbot.capture_exceptions() as exceptions:
        patch.setattr(window._project, "seed_default_proposals", fail)
        assert window.close() is False

    assert window.isVisible() and len(exceptions) == 1

    assert window.close() is True  # that Save all did not finish: asked again, and now it works

    assert len(asked) == 2
    assert _in_file(path, 1).alignment.stored_anchoring == edited


# ----------------------------------------------------------------------
# A failed write of the project file (issue #107)
# ----------------------------------------------------------------------


def test_a_failed_project_write_is_asked_about_until_the_file_is_written(opened, monkeypatch):
    """The edits are saved in memory only, so they still need a Save all."""
    window, path = opened
    edited = _edit_plane(window, window._state.project.sections[1])
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Save)
    shown = _errors_shown(monkeypatch)

    with monkeypatch.context() as patch:
        _fail_project_writes(patch)
        assert window.confirm_discard_active_draft() is False
    assert shown == ["Cannot save project"]

    assert window.confirm_discard_active_draft() is True  # the file can be written again

    assert len(asked) == 2 and "the project file" in asked[1]
    assert _in_file(path, 1).alignment.stored_anchoring == edited
    assert window.confirm_discard_active_draft() is True and len(asked) == 2


def test_a_failed_write_behind_a_view_save_is_asked_about_at_close(opened, monkeypatch):
    window, path = opened
    _show(window, menus.VIEW_ALIGN, 1)
    edited = _edit_plane(window, window._state.project.sections[1])
    _errors_shown(monkeypatch)
    with monkeypatch.context() as patch:
        _fail_project_writes(patch)
        window._saves.on_save("align")
    window.show()
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Cancel)

    assert window.close() is False

    assert len(asked) == 1 and window.isVisible()

    window._on_channels_committed([ChannelSpec("DAPI")])  # any write of the file holds it all

    assert window.confirm_discard_active_draft() is True and len(asked) == 1
    assert _in_file(path, 1).alignment.stored_anchoring == edited


def test_discard_at_the_prompt_after_a_failed_write_goes_back_to_the_file(opened, monkeypatch):
    window, _path = opened
    _edit_plane(window, window._state.project.sections[1])
    _errors_shown(monkeypatch)
    with monkeypatch.context() as patch:
        _fail_project_writes(patch)
        assert window._project.save_all() is False
    asked = _answer_unsaved_prompt(monkeypatch, QMessageBox.StandardButton.Discard)

    assert window.confirm_discard_active_draft() is True

    assert len(asked) == 1
    assert not window._state.project.sections[1].alignment.is_registered  # as the file has it
    assert window.confirm_discard_active_draft() is True and len(asked) == 1


# ----------------------------------------------------------------------
# A slice mask that cannot be written (issue #107)
# ----------------------------------------------------------------------


def _fail_mask_writes(monkeypatch) -> None:
    """Every write of a slice mask fails, as when its file is open in another program."""

    def fail(_mask, path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(drafts, "save_mask", fail)


@pytest.mark.parametrize("shown_in_prep", [False, True], ids=["another section", "on screen"])
def test_save_all_saves_the_rest_when_a_slice_mask_cannot_be_written(
    opened, monkeypatch, shown_in_prep
):
    window, path = opened
    state = window._state
    s1, s2, _s3 = state.project.sections
    edited = _edit_plane(window, s1)
    if shown_in_prep:
        _show(window, menus.VIEW_PREP, 1)
        window._prep.autodetect_mask()
    else:
        state.set_working(s2.id, "prep", np.ones((80, 100), bool))
        state.mark_dirty(s2.id, "prep")
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda _p, title, text: shown.append((title, text))
    )

    with monkeypatch.context() as patch:
        _fail_mask_writes(patch)
        assert window._project.save_all() is False

    assert [title for title, _text in shown] == ["Cannot save slice masks"]
    assert "s002.tif" in shown[0][1]
    assert state.is_dirty(s2.id, "prep") and not state.is_dirty(s1.id, "align")
    assert _in_file(path, 0).alignment.stored_anchoring == edited

    assert window._project.save_all() is True  # the mask can be written again

    assert (path.parent / "masks" / "s002-slice-mask.png").is_file()
    assert not state.any_dirty()


def test_prep_takes_the_mask_save_all_wrote_at_its_second_try(opened, monkeypatch):
    """Prep's own save fails, Save all's retry goes through: Prep must not keep the old mask."""
    window, _path = opened
    prep = window._prep
    s2 = window._state.project.sections[1]
    _show(window, menus.VIEW_PREP, 1)
    _paint_in_prep(window, 20.0, 20.0)
    window._saves.on_save("prep")
    _paint_in_prep(window, 60.0, 50.0)  # an unsaved edit of the saved mask
    edited = prep._current_mask.copy()
    save_mask = drafts.save_mask
    calls: list[Path] = []

    def fail_once(mask, path):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError(13, "Permission denied", str(path))
        save_mask(mask, path)

    monkeypatch.setattr(drafts, "save_mask", fail_once)

    assert window._project.save_all() is True
    prep.undo()  # Ctrl+Z: nothing from before the save to go back to

    assert len(calls) == 2
    np.testing.assert_array_equal(prep._current_mask, edited)
    np.testing.assert_array_equal(load_mask(s2.preprocessing.slice_mask_path, (80, 100)), edited)
    assert not window._state.any_dirty()


def test_the_prep_save_button_keeps_a_mask_it_cannot_write_unsaved(opened, monkeypatch):
    window, path = opened
    _show(window, menus.VIEW_PREP, 1)
    window._prep.autodetect_mask()
    shown = _errors_shown(monkeypatch)
    writes = _count_project_writes(monkeypatch)

    with monkeypatch.context() as patch:
        _fail_mask_writes(patch)
        window._saves.on_save("prep")

    assert shown == ["Cannot save"] and writes == []
    assert window._state.is_dirty("s002", "prep")

    window._saves.on_save("prep")

    assert (path.parent / "masks" / "s002-slice-mask.png").is_file()
    assert not window._state.any_dirty()
