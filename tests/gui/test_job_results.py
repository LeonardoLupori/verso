"""What JobController does with a finished job's results, and the batch clear of control points.

Batch results are unsaved edits: they are parked as drafts (the detected mask in
the draft store, proposals and control points on the section) and the section is
marked unsaved. The saved steps, which "Clear edits" goes back to, are left as
they were, and nothing is written to the project file.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QMessageBox

from fakes import CORONAL_25UM, SMALL_CORONAL, fake_atlas, make_project, make_section
from verso.engine import deepslice
from verso.engine.auto_points import DroppedPoints
from verso.engine.elastix import AutoCPResult, RegistrationInfo
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import ChannelSpec, Section
from verso.gui import menus
from verso.gui import utils as gui_utils
from verso.gui.controllers import job_controller
from verso.gui.controllers.job_controller import JobController
from verso.gui.dialogs import bad_sections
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
        self.state.load_project(make_project(*sections))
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
    assert s1.preprocessing == saved_prep  # the saved mask stays until the user saves
    assert not h.state.is_dirty("s2", "prep") and not h.state.has_working("s2", "prep")
    assert h.state.dirty_sections() == [(s1, {"prep"})]
    assert h.refreshes == [None] and h.writes == []
    assert h.statuses == ["Auto-detected 1 slice masks"]
    assert h.warnings == []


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
    saved_plane = list(s1.alignment.stored_anchoring)
    h.state.mark_dirty("s1", "warp")  # DeepSlice empties the points of a plane it replaces
    calls = _apply_proposal_to(monkeypatch, "s1")
    h.controller._deepslice_reverse_axis = True
    result = object()

    h.controller._on_deepslice_done(result)

    assert calls == [(result, True)]
    assert h.state.is_dirty("s1", "align") and not h.state.is_dirty("s1", "warp")
    # "Clear edits" goes back to the alignment as it was before DeepSlice.
    assert h.state.saved_steps.alignment(s1).stored_anchoring == saved_plane
    assert not h.state.is_dirty("s2", "align")
    assert h.synced == [[s1, s2]]
    assert h.refreshes == [None] and h.writes == []
    assert h.statuses == ["Applied 1 DeepSlice suggestions"]


def test_deepslice_results_are_not_applied_to_sections_without_an_image_size(monkeypatch):
    sized, unsized = _section("s1", 1), make_section("s2", 2, work=(0, 0))
    h = _Harness(monkeypatch, sized, unsized)
    calls = _apply_proposal_to(monkeypatch, "s1")
    refused: list[str] = []
    monkeypatch.setattr(
        gui_utils.QMessageBox, "critical", lambda _parent, title, _text: refused.append(title)
    )

    h.controller._on_deepslice_done(object())

    assert refused == ["Project may be corrupt"]
    assert calls == [] and not h.state.any_dirty() and h.refreshes == []


class _AcceptedDialog:
    """The DeepSlice dialog, accepted with no section excluded."""

    DialogCode = QDialog.DialogCode

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def exec(self) -> QDialog.DialogCode:
        return QDialog.DialogCode.Accepted

    def bad_section_ids(self) -> list[str]:
        return []

    def reverse_section_order(self) -> bool:
        return False


class _JobOnThisThread:
    """A BackgroundJob that runs its worker at once, wired as the real one wires it."""

    def __init__(self, _parent, worker, **_kwargs) -> None:
        self.worker = worker

    def start(self, on_done, on_finished, on_error=None) -> None:
        self.worker.done.connect(on_done)
        if on_error is not None:
            self.worker.error.connect(on_error)
        self.worker.run()
        on_finished()


def test_a_deepslice_failure_is_shown(monkeypatch):
    h = _Harness(monkeypatch, _section("s1", 1))
    monkeypatch.setattr(bad_sections, "BadSectionsDialog", _AcceptedDialog)
    monkeypatch.setattr(job_controller, "BackgroundJob", _JobOnThisThread)

    def run_deepslice_suggestions(*_args, **_kwargs):
        raise RuntimeError("model missing")

    monkeypatch.setattr(deepslice, "run_deepslice_suggestions", run_deepslice_suggestions)

    h.controller.run_deepslice()

    assert h.warnings == [("DeepSlice failed", "model missing")]
    assert h.statuses[-1] == "DeepSlice failed"
    assert not h.state.any_dirty()


# ----------------------------------------------------------------------
# Batch > Align > Default proposal
# ----------------------------------------------------------------------

# Coronal planes over the whole ML x DV face of fake_atlas (ML 10, AP 8, DV 6
# voxels), at AP 1 and AP 7, for 100 x 80 sections.
_AT_AP1 = [0.0, 1.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 6.0]
_AT_AP7 = [0.0, 7.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 6.0]


def test_default_proposal_reguesses_only_the_sections_without_a_saved_alignment(monkeypatch):
    """Saved sections keep everything; the others get a new proposal and lose their points.

    The proposal is interpolated between the saved planes. It is not an edit:
    it is not marked unsaved and nothing is written.
    """
    first = make_section("s1", 1, plane=_AT_AP1, cps=[_MANUAL], work=(100, 80))
    old_guess = [2.0, 2.0, 2.0, 8.0, 1.0, 0.0, 0.0, 0.0, 5.0]
    guessed = make_section("s2", 2, plane=old_guess, saved=False, work=(100, 80))
    last = make_section("s3", 4, plane=_AT_AP7, work=(100, 80))
    h = _Harness(monkeypatch, first, guessed, last)
    saved_guess = h.state.saved_steps.alignment(guessed)
    # Unsaved edits: the saved plane of slice 1 moved, a point on the old proposal.
    edited = [0.0, 1.5, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 6.0]
    first.alignment.current_anchoring = list(edited)
    h.state.mark_dirty("s1", "align")
    guessed.warp.control_points = [copy.deepcopy(_OLD_AUTO)]
    h.state.mark_dirty("s2", "warp")

    h.controller.revert_to_default_proposal()

    # Slice 2 lies a third of the way from slice 1 to slice 4: AP 1 + (7 - 1) / 3.
    # The unsaved move of slice 1 does not steer it.
    assert guessed.alignment.current_anchoring == pytest.approx(
        [0.0, 3.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 6.0]
    )
    assert guessed.alignment.source == "series_interpolation"
    assert not guessed.alignment.is_registered
    assert guessed.warp.control_points == []  # they were placed on the old plane
    # The saved sections keep their planes, their points and the unsaved edit.
    assert first.alignment.stored_anchoring == _AT_AP1
    assert first.alignment.current_anchoring == edited
    assert first.warp.control_points == [_MANUAL]
    assert last.alignment.is_registered and last.alignment.current_anchoring == _AT_AP7
    assert h.state.is_dirty("s1", "align")
    assert not h.state.is_dirty("s2", "align") and not h.state.is_dirty("s3", "align")
    # The file and "Clear edits" still have what was saved.
    assert h.writes == []
    assert h.state.saved_steps.alignment(guessed) == saved_guess
    assert h.state.saved_steps.alignment(first).stored_anchoring == _AT_AP1
    assert h.synced == [[first, guessed, last]] and h.refreshes == [None]
    assert h.statuses == ["Restored 1 default proposals"]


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
    assert h.state.saved_steps.warp(s1) == saved_warp  # with the old automatic point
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
    assert h.state.saved_steps.warp(s1) == saved_warp  # what "Clear edits" goes back to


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


def test_generated_points_land_in_the_real_warp_view_as_a_draft(open_project):
    """Undoing them is the Warp view's own (``test_warp_view_editing``)."""
    section = make_section(
        "s001",
        plane=SMALL_CORONAL,
        cps=[copy.deepcopy(_MANUAL), copy.deepcopy(_OLD_AUTO)],
        work=(100, 80),
    )
    main_window = open_project(make_project(section, channels=[ChannelSpec("c0")]))
    main_window._switch_view(menus.VIEW_WARP)
    jobs = main_window._jobs
    jobs._auto_cp_job = SimpleNamespace(worker=SimpleNamespace(results={"s001": _found(_NEW_AUTO)}))

    jobs._on_single_auto_cp_done(1, [])

    assert section.warp.control_points == [_MANUAL, *_NEW_AUTO]
    assert main_window._state.is_dirty("s001", "warp")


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
    # Has only points of the other kind, so nothing of it is cleared.
    other = _MANUAL if clear_auto else _OLD_AUTO
    other_status = AlignmentStatus.COMPLETE if clear_auto else AlignmentStatus.IN_PROGRESS
    untouched = _section("s2", 2, cps=[other])
    untouched.warp.status = other_status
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
    assert untouched.warp.control_points == [other]
    assert untouched.warp.status == other_status
    # Taken as saved, so the file written next holds the clear.
    assert h.state.saved_steps.warp(section) == section.warp
    assert h.writes == [None] and h.refreshes == [None]
    assert h.statuses == [f"Cleared {kind} control points on 1 sections"]
