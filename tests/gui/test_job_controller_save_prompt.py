"""Job-controller actions read what they act on only after the save prompt.

Discard all reloads the project from disk (new project and section objects), so
anything a batch action changes is read after the Save/Discard prompt, from the
current project. Save can turn edited sections into saved alignments, so the
batch automatic control points also list their sections only afterwards. The
single-section button never asks: it registers with the unsaved control points
and slice mask, and refuses a section whose alignment has unsaved edits.

The save prompt itself is answered by a stand-in here (the real one is covered
on a real window in ``test_save_policy.py``). Answering No to an action's own
question, or Cancel at the save prompt, must leave everything as it was.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from fakes import CORONAL_25UM, fake_atlas, make_project, make_section
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import Project, Section
from verso.gui.controllers import job_controller
from verso.gui.controllers.job_controller import JobController

_PLANE = CORONAL_25UM


def _section(sid: str, *, saved: bool, **kwargs) -> Section:
    return make_section(
        sid,
        original_path=f"{sid}.png",
        thumbnail_path=f"{sid}.png",
        plane=_PLANE,
        saved=saved,
        work=(100, 80),
        **kwargs,
    )


def _discard_to(reloaded: Project):
    """An ``on_prompt`` answering Discard all: the project is reloaded from disk.

    The reload makes new section objects; the current section stays at its
    position, the first in these tests.
    """

    def discard(state):
        state.project = reloaded
        state.current_section = reloaded.sections[0]

    return discard


def _controller(
    monkeypatch,
    project,
    *,
    current_section=None,
    on_prompt=None,
    answer=QMessageBox.StandardButton.Yes,
    proceed=True,
):
    """A JobController on a fake window. ``on_prompt(state)`` runs at the save prompt.

    ``answer`` is the reply to the action's own question; ``proceed`` is what the
    save prompt returns (False: the user cancelled it). ``messages.persisted``
    lists, in order, the calls that put the project on disk: seeding the
    default proposals, taking everything as saved, and writing the project
    file (which writes the saved steps).
    """
    monkeypatch.setattr(job_controller, "ElastixWorker", lambda: None)
    messages = SimpleNamespace(questions=[], infos=[], save_prompts=0, persisted=[], masks=[])
    state = SimpleNamespace(
        project=project,
        atlas=fake_atlas(),
        current_section=current_section,
        notify_sections_changed=lambda: None,
        show_status=lambda _message: None,
        # Unsaved draft payloads by (section id, step), e.g. an edited slice mask.
        working={},
        record_all_saved=lambda: messages.persisted.append("record_all_saved"),
    )
    state.get_working = lambda section_id, step: state.working.get((section_id, step))

    class _Box:
        StandardButton = QMessageBox.StandardButton

        @staticmethod
        def question(_parent, _title, text, *_args):
            messages.questions.append(text)
            return answer

        @staticmethod
        def information(_parent, title, _text):
            messages.infos.append(title)

    monkeypatch.setattr(job_controller, "QMessageBox", _Box)

    def confirm_discard_active_draft():
        messages.save_prompts += 1
        if on_prompt is not None:
            on_prompt(state)
        return proceed

    project_controller = SimpleNamespace(
        seed_default_proposals=lambda: messages.persisted.append("seed"),
        write_project=lambda: messages.persisted.append("write_project"),
    )
    window = SimpleNamespace(
        _state=state,
        _project=project_controller,
        confirm_discard_active_draft=confirm_discard_active_draft,
    )
    controller = JobController(window)
    runs: list[list[Section]] = []

    def run_auto_cp(sections, *_args, masks=None):
        runs.append(sections)
        messages.masks.append(masks)

    monkeypatch.setattr(controller, "_run_auto_cp", run_auto_cp)
    return controller, messages, runs


# ----------------------------------------------------------------------
# Batch clears and batch masks
# ----------------------------------------------------------------------

# A batch clear is not a draft: it is taken as saved, then the project file is
# written. The file holds the saved steps, so the other order would write the
# project as it was before the clear.
_SAVED_THEN_WRITTEN = ["record_all_saved", "write_project"]


def test_clear_all_slice_masks_clears_the_project_reloaded_by_discard(monkeypatch, tmp_path):
    mask = tmp_path / "s1-slice-mask.png"
    mask.write_bytes(b"png")
    old = make_project(_section("s1", saved=True, mask_path=str(mask)))
    reloaded = make_project(_section("s1", saved=True, mask_path=str(mask)))
    controller, messages, _runs = _controller(monkeypatch, old, on_prompt=_discard_to(reloaded))

    controller.clear_all_slice_masks()

    assert not mask.exists()
    assert reloaded.sections[0].preprocessing.slice_mask_path is None
    assert messages.persisted == _SAVED_THEN_WRITTEN


def test_clear_all_alignments_clears_the_project_reloaded_by_discard(monkeypatch):
    cps = [ControlPoint(1, 2, 3, 4)]
    old = make_project(_section("s1", saved=True, cps=cps))
    reloaded = make_project(_section("s1", saved=True, cps=cps), _section("s2", saved=False))
    controller, messages, _runs = _controller(monkeypatch, old, on_prompt=_discard_to(reloaded))

    controller.clear_all_alignments()

    for section in reloaded.sections:
        assert not section.alignment.is_registered
        assert section.warp.control_points == []
    # The proposals are seeded before the clear is taken as saved and written.
    assert messages.persisted == ["seed", *_SAVED_THEN_WRITTEN]


@pytest.mark.parametrize("auto", [False, True], ids=["manual", "auto"])
def test_clear_all_cps_clears_the_project_reloaded_by_discard(monkeypatch, auto):
    def project() -> Project:
        cps = [ControlPoint(1, 2, 3, 4, auto=False), ControlPoint(5, 6, 7, 8, auto=True)]
        return make_project(_section("s1", saved=True, cps=cps))

    reloaded = project()
    controller, messages, _runs = _controller(
        monkeypatch, project(), on_prompt=_discard_to(reloaded)
    )

    if auto:
        controller.clear_all_auto_cps()
    else:
        controller.clear_all_manual_cps()

    assert [cp.auto for cp in reloaded.sections[0].warp.control_points] == [not auto]
    assert messages.persisted == _SAVED_THEN_WRITTEN


def test_batch_masks_detect_on_the_project_reloaded_by_discard(monkeypatch):
    reloaded = make_project(_section("s1", saved=True))
    detected: list[list[Section]] = []
    monkeypatch.setattr(
        job_controller, "BatchMaskWorker", lambda sections, _scale: detected.append(sections)
    )
    monkeypatch.setattr(
        job_controller,
        "BackgroundJob",
        lambda *_args, **_kw: SimpleNamespace(start=lambda *_callbacks: None),
    )
    controller, _messages, _runs = _controller(
        monkeypatch, make_project(_section("s1", saved=True)), on_prompt=_discard_to(reloaded)
    )

    controller.batch_autodetect_masks()

    assert len(detected) == 1 and detected[0][0] is reloaded.sections[0]


# ----------------------------------------------------------------------
# Automatic control points
# ----------------------------------------------------------------------


def test_batch_runs_only_on_saved_alignments(monkeypatch):
    saved, proposal = _section("s1", saved=True), _section("s2", saved=False)
    controller, messages, runs = _controller(monkeypatch, make_project(saved, proposal))

    controller.batch_auto_generate_warps()

    assert runs == [[saved]]
    assert "1 section(s) without a saved alignment will be skipped" in messages.questions[0]


def test_batch_lists_sections_from_the_project_reloaded_by_discard(monkeypatch):
    reloaded = make_project(_section("s1", saved=True))
    controller, _messages, runs = _controller(
        monkeypatch, make_project(_section("s1", saved=True)), on_prompt=_discard_to(reloaded)
    )

    controller.batch_auto_generate_warps()

    assert len(runs) == 1 and runs[0][0] is reloaded.sections[0]


def test_batch_with_no_saved_alignment_explains_and_does_not_run(monkeypatch):
    controller, messages, runs = _controller(monkeypatch, make_project(_section("s1", saved=False)))

    controller.batch_auto_generate_warps()

    assert runs == []
    assert messages.infos == ["No saved alignments"]


@pytest.mark.parametrize("unsaved_mask", [True, False], ids=["unsaved mask", "saved mask"])
def test_single_section_uses_unsaved_edits_without_asking_to_save(monkeypatch, unsaved_mask):
    """The run gets the section itself (its live control points) and the unsaved mask.

    No mask is passed when the saved one is current.
    """
    saved = _section("s1", saved=True)
    controller, messages, runs = _controller(
        monkeypatch, make_project(saved), current_section=saved
    )
    mask = np.ones((4, 6), dtype=bool)
    if unsaved_mask:
        controller._state.working = {("s1", "prep"): mask}

    controller.auto_generate_warp_cps()

    assert len(runs) == 1 and runs[0][0] is saved
    if unsaved_mask:
        assert list(messages.masks[0]) == ["s1"] and messages.masks[0]["s1"] is mask
    else:
        assert messages.masks == [None]
    assert messages.save_prompts == 0


def test_single_section_refuses_unsaved_alignment_edits(monkeypatch):
    """Registration runs on the saved plane, which is not what the user is looking at."""
    edited = _section("s1", saved=True)
    controller, messages, runs = _controller(
        monkeypatch, make_project(edited), current_section=edited
    )
    edited.alignment.current_anchoring = [v + 1.0 for v in _PLANE]

    controller.auto_generate_warp_cps()

    assert runs == []
    assert messages.infos == ["Unsaved alignment"]
    assert messages.save_prompts == 0


def test_single_section_refuses_a_proposal(monkeypatch):
    proposal = _section("s1", saved=False)
    controller, messages, runs = _controller(
        monkeypatch, make_project(proposal), current_section=proposal
    )

    controller.auto_generate_warp_cps()

    assert runs == []
    assert messages.infos == ["No saved alignment"]


# ----------------------------------------------------------------------
# Backing out: No at the action's question, Cancel at the save prompt
# ----------------------------------------------------------------------

_ACTIONS = [
    "clear_all_slice_masks",
    "clear_all_alignments",
    "clear_all_manual_cps",
    "clear_all_auto_cps",
    "batch_autodetect_masks",
    "batch_auto_generate_warps",
]


def _backed_out_of(monkeypatch, tmp_path, action, **controller_kwargs):
    """Run ``action`` on a fully worked section; returns what could have changed."""
    mask = tmp_path / "s1-slice-mask.png"
    mask.write_bytes(b"png")
    cps = [ControlPoint(1, 2, 3, 4, auto=False), ControlPoint(5, 6, 7, 8, auto=True)]
    section = _section("s1", saved=True, mask_path=str(mask), cps=cps)
    before = copy.deepcopy(section)
    mask_jobs: list = []
    monkeypatch.setattr(job_controller, "BatchMaskWorker", lambda *args: mask_jobs.append(args))
    monkeypatch.setattr(
        job_controller,
        "BackgroundJob",
        lambda *_args, **_kw: SimpleNamespace(start=lambda *_callbacks: None),
    )
    controller, messages, runs = _controller(
        monkeypatch, make_project(section), current_section=section, **controller_kwargs
    )

    getattr(controller, action)()

    unchanged = section == before and mask.exists()
    return SimpleNamespace(unchanged=unchanged, messages=messages, started=bool(runs or mask_jobs))


@pytest.mark.parametrize("action", _ACTIONS)
def test_cancel_at_the_save_prompt_changes_nothing(monkeypatch, tmp_path, action):
    result = _backed_out_of(monkeypatch, tmp_path, action, proceed=False)

    assert result.messages.save_prompts == 1
    assert result.unchanged
    assert not result.started
    assert result.messages.persisted == []


@pytest.mark.parametrize("action", _ACTIONS)
def test_no_at_the_question_changes_nothing(monkeypatch, tmp_path, action):
    result = _backed_out_of(monkeypatch, tmp_path, action, answer=QMessageBox.StandardButton.No)

    assert len(result.messages.questions) == 1
    assert result.unchanged
    assert not result.started
    assert result.messages.persisted == []
    # The batch run lists its sections after the save prompt, so it has asked by
    # then; the others ask their own question first and never reach the prompt.
    expected_prompts = 1 if action == "batch_auto_generate_warps" else 0
    assert result.messages.save_prompts == expected_prompts
