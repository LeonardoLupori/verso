"""Flip-invalidates-alignment behaviour under the persistent-edits model.

Toggling a flip changes the image coordinate frame, so the alignment + warp are
wiped the instant the flip is toggled (``ProjectController.invalidate_alignment_for_flip``)
rather than deferred to prep save.  Doing it at toggle time keeps a re-alignment
performed in the new orientation from being clobbered when the flip is later
saved.  (That prep save itself never touches the alignment is covered at the
engine level by ``test_commit_prep_draft_writes_the_mask_and_leaves_the_alignment``.)
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import fake_atlas, make_section
from verso.engine.drafts import reset_alignment
from verso.engine.io import image_io
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint, WarpState
from verso.engine.model.project import AtlasRef, ChannelSpec, DialogPrefs, Project, Section
from verso.gui import menus
from verso.gui.controllers.project_controller import ProjectController
from verso.gui.state import AppState


def _state(*, project=None, project_path=None) -> AppState:
    """A real AppState (no atlas, so no default proposal is re-seeded after a wipe)."""
    state = AppState()
    state._project = project
    state._project_path = project_path
    return state


def _controller(state: AppState | None = None) -> ProjectController:
    """A ProjectController on a stand-in window carrying only the state.

    ``__init__`` only stashes ``window`` (dialog parent) and ``window._state``, so
    no widgets are needed for the flip-domain methods under test.
    """
    window = SimpleNamespace(_state=state if state is not None else _state())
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

    # What a reset leaves behind is covered by the engine's reset_alignment test.
    assert not section.alignment.is_registered
    assert not section.alignment.has_current_anchoring
    assert section.warp.control_points == []


def test_flip_toggle_noop_when_nothing_aligned():
    section = Section(id="s002", slice_index=2, original_path="s.png", thumbnail_path="s.png")
    project = _controller()

    # No alignment to wipe — must not raise, fabricate state, or report a wipe.
    assert project.invalidate_alignment_for_flip(section) is False

    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.current_anchoring == [0.0] * 9


def _flip_dialog(monkeypatch, *, confirmed: bool = True, suppress: bool = False) -> list:
    """Answer the flip warning; returns the list of times it was shown."""
    shown: list = []

    def dialog(parent):
        shown.append(parent)
        return confirmed, suppress

    monkeypatch.setattr("verso.gui.dialogs.flip_warning.confirm_flip_deletes_alignment", dialog)
    return shown


def _prefs_project(*, show: bool = True) -> SimpleNamespace:
    return SimpleNamespace(dialog_prefs=DialogPrefs(show_align_deletion=show))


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
    project = _controller(_state(project=_prefs_project()))
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(section) is True
    assert shown == []


def test_confirm_flip_shows_dialog_for_saved_alignment(monkeypatch):
    project = _controller(_state(project=_prefs_project()))
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert len(shown) == 1


@pytest.mark.parametrize("step", ["align", "warp"])
def test_confirm_flip_shows_dialog_for_dirty_unsaved_alignment(monkeypatch, step):
    """No saved alignment yet, but the step has an in-progress unsaved edit."""
    section = Section(id="s004", slice_index=4, original_path="s.png", thumbnail_path="s.png")
    state = _state(project=_prefs_project())
    state.mark_dirty(section.id, step)
    project = _controller(state)
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(section) is True
    assert len(shown) == 1


def test_confirm_flip_refuses_when_the_user_declines(monkeypatch):
    prefs_project = _prefs_project()
    project = _controller(_state(project=prefs_project))
    # Declining with "do not show again" ticked must not silence the warning.
    _flip_dialog(monkeypatch, confirmed=False, suppress=True)

    assert project.confirm_flip(_stored_anchoring_section()) is False
    assert prefs_project.dialog_prefs.show_align_deletion is True


def test_do_not_show_again_silences_the_next_flip_warning(monkeypatch):
    prefs_project = _prefs_project()
    project = _controller(_state(project=prefs_project))
    shown = _flip_dialog(monkeypatch, suppress=True)

    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert prefs_project.dialog_prefs.show_align_deletion is False

    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert len(shown) == 1  # the second flip went ahead unasked


# ---------------------------------------------------------------------------
# Flipping back restores the alignment (issue #53)
# ---------------------------------------------------------------------------


def _toggle(project: ProjectController, section: Section, *, horizontal: bool) -> bool:
    """Toggle one flip: set the flag, then invalidate with the orientation before it.

    ``MainWindow._on_flip_changed`` does the same; that it does is checked on a
    real window at the end of this file.
    """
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
    state = _state()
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
    state = _state(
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

    assert _toggle(project, reloaded, horizontal=True) is False  # nothing wiped or restored

    assert reloaded.alignment.stored_anchoring is None
    assert section.alignment.stored_anchoring is None  # nor is the stale object touched


# ---------------------------------------------------------------------------
# The Prep flip buttons on a real window (MainWindow._on_flip_changed)
# ---------------------------------------------------------------------------

_SHAPE = (40, 30, 20)  # (AP, DV, LR)
_PLANE = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]


@pytest.fixture
def prep_window(main_window, monkeypatch):
    """The window in Prep on a section with a saved alignment and one control point."""
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((80, 100, 3), np.uint8)
    )
    atlas = fake_atlas(np.ones(_SHAPE, np.int32))
    atlas.atlas_name = "allen_mouse_25um"
    atlas.resolution_um = 25.0
    main_window._state._atlas = atlas  # already loaded, so no atlas download starts
    section = make_section(
        "s001", plane=_PLANE, cps=[ControlPoint(1, 2, 3, 4)], work=(100, 80), full=(1000, 800)
    )
    project = Project(
        name="p",
        atlas=AtlasRef(name="allen_mouse_25um"),
        channels=[ChannelSpec("c0")],
        sections=[section],
    )
    main_window._state.load_project(project)
    main_window._switch_view(menus.VIEW_PREP)
    return main_window


@pytest.mark.parametrize("horizontal", [True, False], ids=["horizontal", "vertical"])
def test_a_declined_flip_changes_nothing_and_releases_the_button(
    prep_window, monkeypatch, horizontal
):
    section = prep_window._state.current_section
    shown = _flip_dialog(monkeypatch, confirmed=False)
    flip_box = prep_window._props.prep.flip
    button = flip_box._flip_h if horizontal else flip_box._flip_v

    button.click()

    assert len(shown) == 1
    assert not button.isChecked()
    prep = section.preprocessing
    assert (prep.flip_horizontal, prep.flip_vertical) == (False, False)
    assert section.alignment.is_registered and len(section.warp.control_points) == 1
    assert not prep_window._state.any_dirty()


@pytest.mark.parametrize("horizontal", [True, False], ids=["horizontal", "vertical"])
def test_a_flip_button_flips_the_section_and_wipes_its_alignment(
    prep_window, monkeypatch, horizontal
):
    section = prep_window._state.current_section
    _flip_dialog(monkeypatch)
    flip_box = prep_window._props.prep.flip

    (flip_box._flip_h if horizontal else flip_box._flip_v).click()

    prep = section.preprocessing
    assert (prep.flip_horizontal, prep.flip_vertical) == (horizontal, not horizontal)
    assert not section.alignment.is_registered
    assert section.warp.control_points == []
    assert prep_window._state.is_dirty(section.id, "prep")  # the flip is an unsaved Prep edit


def test_flipping_back_with_the_button_restores_the_alignment(prep_window, monkeypatch):
    # Only a wipe stashed with the orientation *before* the toggle is restored
    # by the toggle back (issue #53).
    section = prep_window._state.current_section
    saved_plane = list(section.alignment.stored_anchoring)
    saved_warp = copy.deepcopy(section.warp)
    shown = _flip_dialog(monkeypatch)
    button = prep_window._props.prep.flip._flip_h

    button.click()
    assert not section.alignment.is_registered
    button.click()

    assert len(shown) == 1  # nothing left to lose on the way back
    assert section.preprocessing.flip_horizontal is False
    assert section.alignment.is_registered
    assert section.alignment.stored_anchoring == saved_plane
    assert section.warp == saved_warp
    assert not prep_window._state.is_dirty(section.id, "prep")
