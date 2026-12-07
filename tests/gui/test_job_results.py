"""What JobController does with a finished job's results, and the batch clear of control points.

Batch results are unsaved edits: they are parked as drafts (the detected mask in
the draft store, proposals and control points on the section), the last-saved
state is stashed so "Clear edits" can go back to it, and the section is marked
unsaved. Nothing is written to the project file.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from fakes import CORONAL_25UM, fake_atlas, make_section
from verso.engine import deepslice
from verso.engine.auto_points import DroppedPoints
from verso.engine.elastix import AutoCPResult, RegistrationInfo
from verso.engine.io import image_io
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import AtlasRef, ChannelSpec, Project, Section
from verso.gui import menus
from verso.gui import utils as gui_utils
from verso.gui.controllers import job_controller
from verso.gui.controllers.job_controller import JobController
from verso.gui.state import AppState

_PLANE = CORONAL_25UM
_MANUAL = ControlPoint(1, 2, 3, 4, auto=False)
_OLD_AUTO = ControlPoint(5, 6, 7, 8, auto=True)
_NEW_AUTO = [ControlPoint(10, 20, 30, 40, auto=True), ControlPoint(11, 21, 31, 41, auto=True)]


def _found(points: list[ControlPoint]) -> AutoCPResult:
    """What a registration returns for one section."""
    return AutoCPResult(points, RegistrationInfo())


def _section(sid: str, index: int, *, cps=(), saved: bool = True, **kwargs) -> Section:
    return make_section(
        sid,
        index,
        plane=_PLANE,
        saved=saved,
        cps=copy.deepcopy(list(cps)),
        work=(100, 80),
        **kwargs,
    )


class _Harness:
    """A JobController on a stand-in window with a real AppState.

    Records the status texts, how often the dependent UI was asked to refresh,
    the project writes and the warnings shown.
    """

    def __init__(self, monkeypatch, *sections: Section) -> None:
        monkeypatch.setattr(job_controller, "ElastixWorker", lambda: None)
        self.state = AppState()
        self.state._project = Project(
            name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=list(sections)
        )
        self.state._atlas = fake_atlas()
        self.statuses: list[str] = []
        self.refreshes: list[None] = []
        self.writes: list[None] = []
        self.synced: list[list[Section]] = []
        self.warnings: list[tuple[str, str]] = []
        self.state.status_message.connect(self.statuses.append)
        self.state.sections_changed.connect(lambda: self.refreshes.append(None))
        monkeypatch.setattr(
            gui_utils.QMessageBox,
            "warning",
            lambda _parent, title, text: self.warnings.append((title, text)),
        )
        self.warp_view = SimpleNamespace(applied=[])
        self.warp_view.apply_auto_control_points = self.warp_view.applied.append
        window = SimpleNamespace(
            _state=self.state,
            _project=SimpleNamespace(
                interpolation_axis=1,
                sync_position_mm=self.synced.append,
                write_project=lambda: self.writes.append(None),
            ),
            _warp=self.warp_view,
            confirm_discard_active_draft=lambda: True,
        )
        self.controller = JobController(window)

    def finished_job(self, results: dict) -> SimpleNamespace:
        """A job whose worker holds ``results``, as when its ``done`` arrives."""
        return SimpleNamespace(worker=SimpleNamespace(results=results))


# ----------------------------------------------------------------------
# Batch slice masks
# ----------------------------------------------------------------------


def test_detected_masks_become_unsaved_prep_drafts(monkeypatch):
    s1, s2 = _section("s1", 1, mask_path="masks/s1-slice-mask.png"), _section("s2", 2)
    h = _Harness(monkeypatch, s1, s2)
    saved_prep = copy.deepcopy(s1.preprocessing)
    mask = np.ones((80, 100), bool)
    h.controller._batch_mask_job = h.finished_job({"s1": mask, "removed-meanwhile": mask})

    h.controller._on_batch_masks_done(1, [])

    assert h.state.get_working("s1", "prep") is mask
    assert h.state.is_dirty("s1", "prep")
    baseline = h.state.get_baseline("s1", "prep")
    assert baseline == saved_prep and baseline is not s1.preprocessing
    assert s1.preprocessing == saved_prep  # the saved mask stays until the user saves
    assert not h.state.is_dirty("s2", "prep") and not h.state.has_working("s2", "prep")
    assert h.state.dirty_sections() == [(s1, {"prep"})]
    assert h.refreshes == [None] and h.writes == []
    assert h.statuses == ["Auto-detected 1 slice masks"]
    assert h.warnings == []


def test_a_detected_mask_keeps_the_baseline_of_a_section_already_being_edited(monkeypatch):
    s1 = _section("s1", 1)
    h = _Harness(monkeypatch, s1)
    last_saved = copy.deepcopy(s1.preprocessing)
    h.state.set_baseline("s1", "prep", last_saved)
    h.state.mark_dirty("s1", "prep")
    s1.preprocessing.flip_horizontal = True  # the unsaved edit
    h.controller._batch_mask_job = h.finished_job({"s1": np.ones((80, 100), bool)})

    h.controller._on_batch_masks_done(1, [])

    assert h.state.get_baseline("s1", "prep") is last_saved


def test_mask_detection_errors_are_listed(monkeypatch):
    h = _Harness(monkeypatch, _section("s1", 1))
    h.controller._batch_mask_job = h.finished_job({})

    h.controller._on_batch_masks_done(0, ["s1.tif: no readable image"])

    assert len(h.warnings) == 1
    title, text = h.warnings[0]
    assert title == "Some masks failed" and "s1.tif: no readable image" in text
    assert not h.state.any_dirty()


# ----------------------------------------------------------------------
# DeepSlice
# ----------------------------------------------------------------------


def _apply_proposal_to(monkeypatch, *section_ids: str) -> list:
    """Stand in for the engine: propose a plane for ``section_ids``; returns the calls."""
    calls: list = []

    def apply_deepslice_suggestions(project, result, *, reverse_axis):
        calls.append((result, reverse_axis))
        for section in project.sections:
            if section.id in section_ids:
                section.alignment.set_auto_proposal([v + 5.0 for v in _PLANE], source="deepslice")
        return set(section_ids)

    monkeypatch.setattr(deepslice, "apply_deepslice_suggestions", apply_deepslice_suggestions)
    return calls


def test_deepslice_proposals_become_unsaved_align_drafts(monkeypatch):
    s1, s2 = _section("s1", 1), _section("s2", 2, saved=False)
    h = _Harness(monkeypatch, s1, s2)
    before = copy.deepcopy(s1.alignment)
    calls = _apply_proposal_to(monkeypatch, "s1")
    h.controller._deepslice_reverse_axis = True
    result = object()

    h.controller._on_deepslice_done(result)

    assert calls == [(result, True)]
    assert s1.alignment.source == "deepslice"
    assert h.state.is_dirty("s1", "align")
    # "Clear edits" goes back to the alignment as it was before DeepSlice.
    assert h.state.get_baseline("s1", "align") == before
    assert not h.state.is_dirty("s2", "align") and h.state.get_baseline("s2", "align") is None
    assert h.synced == [[s1, s2]]
    assert h.refreshes == [None] and h.writes == []
    assert h.statuses == ["Applied 1 DeepSlice suggestions"]


def test_deepslice_results_are_not_applied_to_sections_without_an_image_size(monkeypatch):
    sized, unsized = _section("s1", 1), make_section("s2", 2)
    h = _Harness(monkeypatch, sized, unsized)
    calls = _apply_proposal_to(monkeypatch, "s1")
    refused: list[str] = []
    monkeypatch.setattr(
        gui_utils.QMessageBox, "critical", lambda _parent, title, _text: refused.append(title)
    )

    h.controller._on_deepslice_done(object())

    assert refused == ["Project may be corrupt"]
    assert calls == [] and not h.state.any_dirty() and h.refreshes == []


def test_a_deepslice_failure_is_shown(monkeypatch):
    h = _Harness(monkeypatch, _section("s1", 1))
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        job_controller.QMessageBox,
        "warning",
        lambda _parent, title, text: shown.append((title, text)),
    )

    h.controller._on_deepslice_error("model missing")

    assert shown == [("DeepSlice failed", "model missing")]
    assert h.statuses == ["DeepSlice failed"]


# ----------------------------------------------------------------------
# Automatic control points: batch
# ----------------------------------------------------------------------


def test_batch_auto_points_replace_the_automatic_ones_and_keep_the_manual(monkeypatch):
    s1 = _section("s1", 1, cps=[_MANUAL, _OLD_AUTO])
    s1.warp.status = AlignmentStatus.COMPLETE
    s2 = _section("s2", 2, cps=[_MANUAL])
    h = _Harness(monkeypatch, s1, s2)
    saved_warp = copy.deepcopy(s1.warp)
    h.controller._auto_cp_job = h.finished_job(
        {"s1": _found(_NEW_AUTO), "removed-meanwhile": _found(_NEW_AUTO)}
    )

    h.controller._on_batch_auto_cp_done(1, [])

    assert s1.warp.control_points == [_MANUAL, *_NEW_AUTO]
    assert h.state.is_dirty("s1", "warp")
    assert h.state.get_baseline("s1", "warp") == saved_warp  # with the old automatic point
    assert s2.warp.control_points == [_MANUAL] and not h.state.is_dirty("s2", "warp")
    assert h.refreshes == [None] and h.writes == []
    assert h.statuses == ["Generated 2 control points across 1 sections"]
    assert h.warnings == []


def test_a_section_left_without_any_point_is_not_a_draft(monkeypatch):
    s1 = _section("s1", 1)
    h = _Harness(monkeypatch, s1)
    h.controller._auto_cp_job = h.finished_job({"s1": _found([])})

    h.controller._on_batch_auto_cp_done(1, ["s1.tif: registration failed"])

    assert not h.state.is_dirty("s1", "warp")
    assert h.state.get_baseline("s1", "warp") is None
    assert [title for title, _text in h.warnings] == ["Some sections failed"]


# ----------------------------------------------------------------------
# Automatic control points: the Warp view's button
# ----------------------------------------------------------------------


def test_a_section_that_loses_its_last_points_is_a_draft(monkeypatch):
    """Its automatic points are gone from memory but still on disk until saved."""
    s1 = _section("s1", 1, cps=[copy.deepcopy(_OLD_AUTO)])
    saved_warp = copy.deepcopy(s1.warp)
    h = _Harness(monkeypatch, s1)
    h.controller._auto_cp_job = h.finished_job({"s1": _found([])})

    h.controller._on_batch_auto_cp_done(1, [])

    assert s1.warp.control_points == []
    assert h.state.is_dirty("s1", "warp")
    assert h.state.get_baseline("s1", "warp") == saved_warp


def test_the_status_says_what_the_registration_left_out(monkeypatch):
    s1, s2 = _section("s1", 1), _section("s2", 2)
    h = _Harness(monkeypatch, s1, s2)
    near_manual = RegistrationInfo(dropped=DroppedPoints(same_crossing=1, excluded=2, fold=1))
    template_only = RegistrationInfo(fell_back=True, dropped=DroppedPoints(too_far=1))
    h.controller._auto_cp_job = h.finished_job(
        {
            "s1": AutoCPResult(_NEW_AUTO, near_manual),
            "s2": AutoCPResult([], template_only),
            "removed-meanwhile": AutoCPResult([], RegistrationInfo(skipped="empty tissue mask")),
        }
    )

    h.controller._on_batch_auto_cp_done(2, [])

    assert h.statuses == [
        "Generated 2 control points across 2 sections (2 skipped near manual points, "
        "1 removed to avoid folds, 1 dropped as implausible, "
        "1 section(s) registered to the template only)"
    ]


def test_a_section_that_was_not_registered_keeps_its_points(monkeypatch):
    """An empty tissue mask must not wipe the automatic points the section has."""
    s1 = _section("s1", 1, cps=[_MANUAL, _OLD_AUTO])
    saved_warp = copy.deepcopy(s1.warp)
    h = _Harness(monkeypatch, s1)
    not_registered = {"s1": AutoCPResult([], RegistrationInfo(skipped="empty tissue mask"))}
    expected_note = "(1 section(s) not registered: empty tissue mask)"

    h.controller._auto_cp_job = h.finished_job(not_registered)
    h.controller._on_single_auto_cp_done(1, [])
    h.controller._auto_cp_job = h.finished_job(not_registered)
    h.controller._on_batch_auto_cp_done(1, [])

    assert h.warp_view.applied == []
    assert s1.warp == saved_warp and not h.state.any_dirty()
    assert h.statuses == [
        f"Generated 0 control points {expected_note}",
        f"Generated 0 control points across 1 sections {expected_note}",
    ]


def test_the_run_hands_its_sections_settings_and_unsaved_masks_to_the_worker(monkeypatch):
    s1 = _section("s1", 1)
    h = _Harness(monkeypatch, s1)
    h.state._project.channels = [ChannelSpec("DAPI"), ChannelSpec("GFP")]
    h.state._project.elastix_params = ElastixParams(similarity="labels")
    workers: list[SimpleNamespace] = []

    def auto_cp_worker(elastix_worker, sections, atlas, working_scale, params, **kwargs):
        workers.append(SimpleNamespace(sections=sections, atlas=atlas, params=params, **kwargs))

    monkeypatch.setattr(job_controller, "AutoCPWorker", auto_cp_worker)
    monkeypatch.setattr(
        job_controller,
        "BackgroundJob",
        lambda *_args, **_kw: SimpleNamespace(start=lambda *_callbacks: None),
    )
    masks = {"s1": np.ones((80, 100), dtype=bool)}

    h.controller._run_auto_cp([s1], "Generating…", lambda *_: None, masks=masks)

    (worker,) = workers
    assert worker.sections == [s1] and worker.atlas is h.state.atlas
    assert worker.params == ElastixParams(similarity="labels")
    assert worker.channel_names == ["DAPI", "GFP"]
    assert worker.masks is masks


def test_a_batch_that_changes_nothing_leaves_no_draft(monkeypatch):
    s1 = _section("s1", 1, cps=[_MANUAL, _OLD_AUTO])
    s2 = _section("s2", 2, cps=[_MANUAL])
    h = _Harness(monkeypatch, s1, s2)
    h.controller._auto_cp_job = h.finished_job(
        {"s1": _found([copy.deepcopy(_OLD_AUTO)]), "s2": _found([])}
    )

    h.controller._on_batch_auto_cp_done(2, [])

    assert not h.state.any_dirty()
    assert h.state.get_baseline("s1", "warp") is None


def test_single_section_points_go_to_the_warp_view(monkeypatch):
    s1, s2 = _section("s1", 1), _section("s2", 2)
    h = _Harness(monkeypatch, s1, s2)
    h.state._section_index = 1
    h.controller._auto_cp_job = h.finished_job({"s2": _found(_NEW_AUTO)})

    h.controller._on_single_auto_cp_done(1, [])

    assert h.warp_view.applied == [_NEW_AUTO]
    assert h.statuses == ["Generated 2 control points"]
    # The view owns the edit (undo step, unsaved flag); the controller adds none.
    assert not h.state.any_dirty()


def test_single_section_run_without_a_result_applies_nothing(monkeypatch):
    s1 = _section("s1", 1)
    h = _Harness(monkeypatch, s1)
    h.controller._auto_cp_job = h.finished_job({})

    h.controller._on_single_auto_cp_done(0, ["s1.tif: registration failed"])

    assert h.warp_view.applied == []
    assert h.statuses == ["Generated 0 control points"]
    assert [title for title, _text in h.warnings] == ["Some sections failed"]


def test_generated_points_land_in_the_real_warp_view_as_an_undoable_draft(main_window, monkeypatch):
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((80, 100, 3), np.uint8)
    )
    shape = (40, 30, 20)
    atlas = fake_atlas(
        np.ones(shape, np.int32),
        reference=np.full(shape, 100, np.uint8),
        color_dict={1: (200, 50, 50)},
    )
    atlas.atlas_name = "allen_mouse_25um"
    atlas.resolution_um = 25.0
    main_window._state._atlas = atlas  # already loaded, so no atlas download starts
    section = make_section(
        "s001",
        plane=[0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0],
        cps=[copy.deepcopy(_MANUAL), copy.deepcopy(_OLD_AUTO)],
        work=(100, 80),
    )
    project = Project(
        name="p",
        atlas=AtlasRef(name="allen_mouse_25um"),
        channels=[ChannelSpec("c0")],
        sections=[section],
    )
    main_window._state.load_project(project)
    main_window._switch_view(menus.VIEW_WARP)
    jobs = main_window._jobs
    jobs._auto_cp_job = SimpleNamespace(worker=SimpleNamespace(results={"s001": _found(_NEW_AUTO)}))

    jobs._on_single_auto_cp_done(1, [])

    assert section.warp.control_points == [_MANUAL, *_NEW_AUTO]
    assert main_window._state.is_dirty("s001", "warp")

    main_window._warp.undo()
    assert section.warp.control_points == [_MANUAL, _OLD_AUTO]
    assert not main_window._state.is_dirty("s001", "warp")


# ----------------------------------------------------------------------
# Batch clear of control points: the warp status that is left
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cps", "clear_auto", "kept", "status"),
    [
        ([_MANUAL, _OLD_AUTO], True, [_MANUAL], AlignmentStatus.COMPLETE),
        ([_MANUAL, _OLD_AUTO], False, [_OLD_AUTO], AlignmentStatus.IN_PROGRESS),
        ([_OLD_AUTO], True, [], AlignmentStatus.NOT_STARTED),
        ([_MANUAL], False, [], AlignmentStatus.NOT_STARTED),
    ],
    ids=["manual left", "automatic left", "no automatic left", "no manual left"],
)
def test_clearing_control_points_sets_the_warp_status_from_what_is_left(
    monkeypatch, cps, clear_auto, kept, status
):
    section = _section("s1", 1, cps=cps)
    section.warp.status = AlignmentStatus.COMPLETE
    untouched = _section("s2", 2)
    h = _Harness(monkeypatch, section, untouched)
    asked: list[str] = []

    def question(_parent, title, *_args):
        asked.append(title)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(job_controller.QMessageBox, "question", question)

    if clear_auto:
        h.controller.clear_all_auto_cps()
    else:
        h.controller.clear_all_manual_cps()

    kind = "automatic" if clear_auto else "manual"
    assert asked == [f"Clear all {kind} control points"]
    assert section.warp.control_points == kept
    assert section.warp.status == status
    assert untouched.warp.status == AlignmentStatus.NOT_STARTED
    assert h.writes == [None] and h.refreshes == [None]
    assert h.statuses == [f"Cleared {kind} control points on 1 sections"]
