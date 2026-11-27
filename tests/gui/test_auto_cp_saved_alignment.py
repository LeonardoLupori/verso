"""Automatic control points run only on saved alignments, listed after the save prompt.

The Save/Discard prompt comes first because Discard reloads the project (new
section objects) and Save can turn edited sections into saved alignments; the
sections to register are listed only afterwards, from the current project.
"""

from types import SimpleNamespace

from PyQt6.QtWidgets import QMessageBox

from verso.engine.model.alignment import Alignment
from verso.engine.model.project import AtlasRef, Project, Section
from verso.gui.controllers import job_controller
from verso.gui.controllers.job_controller import JobController

_PLANE = [0.0, 264.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]


def _section(sid: str, *, saved: bool) -> Section:
    if saved:
        alignment = Alignment.from_plane(_PLANE)
    else:
        alignment = Alignment()
        alignment.set_auto_proposal(list(_PLANE), source="series_interpolation")
    return Section(
        id=sid,
        slice_index=1,
        original_path=f"{sid}.png",
        thumbnail_path=f"{sid}.png",
        alignment=alignment,
    )


def _project(*sections: Section) -> Project:
    return Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=list(sections))


def _controller(monkeypatch, project, *, current_section=None, on_prompt=None):
    """A JobController on a fake window. ``on_prompt(state)`` runs at the save prompt."""
    monkeypatch.setattr(job_controller, "ElastixWorker", lambda: None)
    state = SimpleNamespace(project=project, atlas=object(), current_section=current_section)
    messages = SimpleNamespace(questions=[], infos=[])

    class _Box:
        StandardButton = QMessageBox.StandardButton

        @staticmethod
        def question(_parent, _title, text, *_args):
            messages.questions.append(text)
            return QMessageBox.StandardButton.Yes

        @staticmethod
        def information(_parent, title, _text):
            messages.infos.append(title)

    monkeypatch.setattr(job_controller, "QMessageBox", _Box)

    def confirm_discard_active_draft():
        if on_prompt is not None:
            on_prompt(state)
        return True

    window = SimpleNamespace(
        _state=state, _project=None, confirm_discard_active_draft=confirm_discard_active_draft
    )
    controller = JobController(window)
    runs: list[list[Section]] = []
    monkeypatch.setattr(controller, "_run_auto_cp", lambda sections, *_: runs.append(sections))
    return controller, messages, runs


def test_batch_runs_only_on_saved_alignments(monkeypatch):
    saved, proposal = _section("s1", saved=True), _section("s2", saved=False)
    controller, messages, runs = _controller(monkeypatch, _project(saved, proposal))

    controller.batch_auto_generate_warps()

    assert runs == [[saved]]
    assert "1 section(s) without a saved alignment will be skipped" in messages.questions[0]


def test_batch_lists_sections_from_the_project_reloaded_by_discard(monkeypatch):
    old = _section("s1", saved=True)
    reloaded = _section("s1", saved=True)

    def discard(state):
        state.project = _project(reloaded)  # Discard all reloads the project from disk

    controller, _messages, runs = _controller(monkeypatch, _project(old), on_prompt=discard)

    controller.batch_auto_generate_warps()

    assert len(runs) == 1 and runs[0][0] is reloaded


def test_batch_with_no_saved_alignment_explains_and_does_not_run(monkeypatch):
    controller, messages, runs = _controller(monkeypatch, _project(_section("s1", saved=False)))

    controller.batch_auto_generate_warps()

    assert runs == []
    assert messages.infos == ["No saved alignments"]


def test_single_section_refuses_a_proposal(monkeypatch):
    proposal = _section("s1", saved=False)
    controller, messages, runs = _controller(
        monkeypatch, _project(proposal), current_section=proposal
    )

    controller.auto_generate_warp_cps()

    assert runs == []
    assert messages.infos == ["No saved alignment"]
