"""Flip-invalidates-alignment behaviour under the persistent-edits model.

Toggling a flip changes the image coordinate frame, so the alignment + warp are
wiped the instant the flip is toggled (``ProjectController.invalidate_alignment_for_flip``)
rather than deferred to prep save.  Doing it at toggle time keeps a re-alignment
performed in the new orientation from being clobbered when the flip is later
saved.  (That prep save itself never touches the alignment is covered at the
engine level by ``test_commit_prep_draft_preserves_alignment_through_flip``.)
"""

import copy
from types import SimpleNamespace

from verso.engine.drafts import reset_alignment
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint, WarpState
from verso.engine.model.project import DialogPrefs, Section
from verso.gui.controllers.project_controller import ProjectController


class _FakeState:
    """Minimal AppState stand-in for the dirty registry / baselines."""

    section_index = 0
    atlas = None  # keeps seed_alignment_to_default_proposal a no-op

    def __init__(self, *, project=None, dirty_steps=(), project_path=None):
        self.project = project
        self.project_path = project_path
        self._dirty = {("*", s) for s in dirty_steps}  # "*": any section
        self._baselines: dict[tuple[str, str], object] = {}

    def mark_dirty(self, section_id, step):
        self._dirty.add((section_id, step))

    def clear_dirty(self, section_id, step):
        self._dirty.discard((section_id, step))
        self._dirty.discard(("*", step))

    def is_dirty(self, section_id, step):
        return (section_id, step) in self._dirty or ("*", step) in self._dirty

    def set_baseline(self, section_id, step, snapshot):
        self._baselines.setdefault((section_id, step), snapshot)

    def get_baseline(self, section_id, step):
        return self._baselines.get((section_id, step))

    def pop_baseline(self, section_id, step):
        return self._baselines.pop((section_id, step), None)

    def show_status(self, _message):
        pass


def _controller(state: _FakeState | None = None) -> ProjectController:
    """A ProjectController wired to a fake window carrying only the state.

    ``__init__`` only stashes ``window`` (dialog parent) and ``window._state``, so
    no QApplication/widgets are needed for the flip-domain methods under test.
    """
    window = SimpleNamespace(_state=state if state is not None else _FakeState())
    return ProjectController(window)


def _stored_anchoring_section() -> Section:
    anchoring = [10.0, 20.0, 30.0, 100.0, 12.0, 0.0, 0.0, 0.0, 80.0]
    return Section(
        id="s001",
        slice_index=1,
        original_path="s001.png",
        thumbnail_path="s001.png",
        alignment=Alignment(
            current_anchoring=list(anchoring),
            stored_anchoring=list(anchoring),
            status=AlignmentStatus.COMPLETE,
            source="manual",
        ),
        warp=WarpState(control_points=[ControlPoint(0, 0, 0, 0)], status=AlignmentStatus.COMPLETE),
    )


def test_flip_toggle_invalidates_alignment_and_warp():
    section = _stored_anchoring_section()
    project = _controller()

    assert project.invalidate_alignment_for_flip(section) is True

    assert section.alignment.current_anchoring == [0.0] * 9
    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.stored_anchoring is None
    assert section.alignment.source is None
    assert section.warp.control_points == []
    assert section.warp.status == AlignmentStatus.NOT_STARTED


def test_flip_toggle_noop_when_nothing_aligned():
    section = Section(id="s002", slice_index=2, original_path="s.png", thumbnail_path="s.png")
    project = _controller()

    # No alignment to wipe — must not raise, fabricate state, or report a wipe.
    assert project.invalidate_alignment_for_flip(section) is False

    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.current_anchoring == [0.0] * 9


def _project_with_dialog_enabled():
    return SimpleNamespace(dialog_prefs=DialogPrefs(show_align_deletion=True))


def test_confirm_flip_skips_dialog_for_auto_interpolated_alignment(monkeypatch):
    """A section only carrying ``interpolate_anchorings``'s default guess.

    ``status`` is IN_PROGRESS and ``anchoring`` is non-zero, but nothing was ever
    saved (``stored_anchoring`` is None) and there is no unsaved edit — so the
    flip must proceed silently, matching "no alignment at all" from the user's
    perspective.
    """
    section = Section(
        id="s003",
        slice_index=3,
        original_path="s.png",
        thumbnail_path="s.png",
        alignment=Alignment(
            current_anchoring=[10.0, 20.0, 30.0, 100.0, 12.0, 0.0, 0.0, 0.0, 80.0],
            status=AlignmentStatus.IN_PROGRESS,
            source="series_interpolation",
        ),
    )
    project = _controller(_FakeState(project=_project_with_dialog_enabled()))

    called = False

    def _fake_dialog(_parent):
        nonlocal called
        called = True
        return True, False

    monkeypatch.setattr(
        "verso.gui.dialogs.flip_warning.confirm_flip_deletes_alignment", _fake_dialog
    )

    assert project.confirm_flip(section) is True
    assert called is False


def test_confirm_flip_shows_dialog_for_saved_alignment(monkeypatch):
    section = _stored_anchoring_section()
    project = _controller(_FakeState(project=_project_with_dialog_enabled()))

    called = False

    def _fake_dialog(_parent):
        nonlocal called
        called = True
        return True, False

    monkeypatch.setattr(
        "verso.gui.dialogs.flip_warning.confirm_flip_deletes_alignment", _fake_dialog
    )

    assert project.confirm_flip(section) is True
    assert called is True


def test_confirm_flip_shows_dialog_for_dirty_unsaved_alignment(monkeypatch):
    """No saved alignment yet, but the align step has an in-progress unsaved edit."""
    section = Section(id="s004", slice_index=4, original_path="s.png", thumbnail_path="s.png")
    project = _controller(_FakeState(project=_project_with_dialog_enabled(), dirty_steps={"align"}))

    called = False

    def _fake_dialog(_parent):
        nonlocal called
        called = True
        return True, False

    monkeypatch.setattr(
        "verso.gui.dialogs.flip_warning.confirm_flip_deletes_alignment", _fake_dialog
    )

    assert project.confirm_flip(section) is True
    assert called is True


# ---------------------------------------------------------------------------
# Flipping back restores the alignment (issue #53)
# ---------------------------------------------------------------------------


def _toggle(project: ProjectController, section: Section, *, horizontal: bool) -> bool:
    """Toggle one flip the way MainWindow._on_flip_changed does."""
    prep = section.preprocessing
    previous = (prep.flip_horizontal, prep.flip_vertical)
    if horizontal:
        prep.flip_horizontal = not prep.flip_horizontal
    else:
        prep.flip_vertical = not prep.flip_vertical
    return project.invalidate_alignment_for_flip(section, previous)


def test_flip_and_back_restores_alignment_and_warp():
    section = _stored_anchoring_section()
    before = (copy.deepcopy(section.alignment), copy.deepcopy(section.warp))
    project = _controller()

    assert _toggle(project, section, horizontal=True) is True
    assert section.alignment.stored_anchoring is None  # wiped while flipped
    assert _toggle(project, section, horizontal=True) is True

    assert (section.alignment, section.warp) == before


def test_flip_and_back_restores_unsaved_edit_flags_and_baselines():
    section = _stored_anchoring_section()
    state = _FakeState()
    state.mark_dirty(section.id, "warp")
    state.set_baseline(section.id, "warp", "warp-baseline")
    state.set_baseline(section.id, "align", "align-baseline")
    project = _controller(state)

    _toggle(project, section, horizontal=False)
    assert not state.is_dirty(section.id, "warp")
    assert state.get_baseline(section.id, "warp") is None
    _toggle(project, section, horizontal=False)

    assert state.is_dirty(section.id, "warp")
    assert not state.is_dirty(section.id, "align")
    assert state.get_baseline(section.id, "warp") == "warp-baseline"
    assert state.get_baseline(section.id, "align") == "align-baseline"


def test_alignment_returns_only_in_its_original_orientation():
    section = _stored_anchoring_section()
    before = copy.deepcopy(section.alignment)
    project = _controller()

    _toggle(project, section, horizontal=True)  # (T, F)
    _toggle(project, section, horizontal=False)  # (T, T)
    _toggle(project, section, horizontal=True)  # (F, T): still not the original
    assert section.alignment.stored_anchoring is None
    _toggle(project, section, horizontal=False)  # (F, F): original orientation

    assert section.alignment == before


def test_no_restore_after_realigning_in_the_new_orientation():
    section = _stored_anchoring_section()
    project = _controller()

    _toggle(project, section, horizontal=True)
    section.warp.control_points.append(ControlPoint(1, 2, 3, 4))  # new work while flipped
    _toggle(project, section, horizontal=True)

    # Flipping back invalidates the new work as usual; the old alignment stays gone.
    assert section.alignment.stored_anchoring is None
    assert section.warp.control_points == []


def test_no_restore_once_the_wipe_was_written(tmp_path):
    section = _stored_anchoring_section()
    saved = []
    state = _FakeState(
        project=SimpleNamespace(sections=[section], save=saved.append),
        project_path=tmp_path / "project-verso.json",
    )
    project = _controller(state)

    _toggle(project, section, horizontal=True)
    project.write_project()  # e.g. saving another section writes the wipe
    _toggle(project, section, horizontal=True)

    assert saved, "write_project did not write"
    assert section.alignment.stored_anchoring is None


def test_no_restore_onto_a_reloaded_section():
    section = _stored_anchoring_section()
    project = _controller()
    _toggle(project, section, horizontal=True)

    reloaded = _stored_anchoring_section()  # same id, new object (project reopened)
    reloaded.preprocessing.flip_horizontal = True
    reset_alignment(reloaded)
    _toggle(project, reloaded, horizontal=True)

    assert reloaded.alignment.stored_anchoring is None
