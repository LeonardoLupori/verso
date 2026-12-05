"""A confirmed flip is final.

Toggling a flip changes the image coordinate frame, so the section's alignment +
warp no longer fit the image. Once the warning is confirmed they are wiped
(``ProjectController.flip_changed``) and the window writes the project at once.
A flip is not a draft: flipping back restores nothing and Discard does not undo it.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from fakes import fake_atlas, make_section
from verso.engine.io import image_io
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint, WarpState
from verso.engine.model.project import AtlasRef, ChannelSpec, Project, Section
from verso.gui import menus
from verso.gui.controllers.project_controller import ProjectController
from verso.gui.state import AppState


def _state(*sections: Section) -> AppState:
    """A real AppState (no atlas, so no default proposal is re-seeded after a wipe)."""
    state = AppState()
    if sections:
        state.load_project(
            Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=list(sections))
        )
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


def test_a_flip_wipes_alignment_and_warp_and_their_unsaved_flags():
    section = _stored_anchoring_section()
    state = _state(section)
    state.mark_dirty(section.id, "align")
    state.mark_dirty(section.id, "warp")

    _controller(state).flip_changed(section)

    # What a reset leaves behind is covered by the engine's reset_alignment test.
    assert not section.alignment.is_registered
    assert not section.alignment.has_current_anchoring
    assert section.warp.control_points == []
    assert not state.any_dirty()
    # The wipe is the saved state: the next project write holds it.
    assert not state.saved_steps.alignment(section).is_registered
    assert state.saved_steps.warp(section).control_points == []


def test_a_flip_with_nothing_aligned_fabricates_no_state():
    section = Section(id="s002", slice_index=2, original_path="s.png", thumbnail_path="s.png")

    _controller(_state(section)).flip_changed(section)

    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.current_anchoring == [0.0] * 9


def _flip_dialog(monkeypatch, *, confirmed: bool = True) -> list:
    """Answer the flip warning; returns the list of times it was shown."""
    shown: list = []

    def dialog(parent):
        shown.append(parent)
        return confirmed

    monkeypatch.setattr("verso.gui.dialogs.flip_warning.confirm_flip_deletes_alignment", dialog)
    return shown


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
    project = _controller()
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(section) is True
    assert shown == []


def test_confirm_flip_shows_dialog_for_saved_alignment(monkeypatch):
    project = _controller()
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert len(shown) == 1


@pytest.mark.parametrize("step", ["align", "warp"])
def test_confirm_flip_shows_dialog_for_dirty_unsaved_alignment(monkeypatch, step):
    """No saved alignment yet, but the step has an in-progress unsaved edit."""
    section = Section(id="s004", slice_index=4, original_path="s.png", thumbnail_path="s.png")
    state = _state()
    state.mark_dirty(section.id, step)
    project = _controller(state)
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(section) is True
    assert len(shown) == 1


def test_confirm_flip_refuses_when_the_user_declines(monkeypatch):
    project = _controller()
    _flip_dialog(monkeypatch, confirmed=False)

    assert project.confirm_flip(_stored_anchoring_section()) is False


def test_the_flip_warning_is_asked_every_time(monkeypatch):
    """It announces the loss of the user's work, so it cannot be switched off."""
    project = _controller()
    shown = _flip_dialog(monkeypatch)

    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert project.confirm_flip(_stored_anchoring_section()) is True
    assert len(shown) == 2


# ---------------------------------------------------------------------------
# The Prep flip buttons on a real window (MainWindow._on_flip_changed)
# ---------------------------------------------------------------------------

_SHAPE = (40, 30, 20)  # (AP, DV, LR)
_PLANE = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]


@pytest.fixture
def prep_window(main_window, monkeypatch, tmp_path):
    """The window in Prep on a section with a saved alignment and one control point.

    The project has a file, holding that alignment and that point.
    """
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
    path = tmp_path / "p_verso.json"
    project.save(path)
    main_window._state.load_project(project, path)
    main_window._switch_view(menus.VIEW_PREP)
    return main_window


def _in_file(window) -> Section:
    """The window's only section as the project file holds it."""
    return Project.load(window._state.project_path).sections[0]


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
def test_a_flip_button_flips_the_section_and_wipes_its_alignment_in_the_file_too(
    prep_window, monkeypatch, horizontal
):
    section = prep_window._state.current_section
    _flip_dialog(monkeypatch)
    flip_box = prep_window._props.prep.flip

    (flip_box._flip_h if horizontal else flip_box._flip_v).click()

    for where in (section, _in_file(prep_window)):
        prep = where.preprocessing
        assert (prep.flip_horizontal, prep.flip_vertical) == (horizontal, not horizontal)
        assert not where.alignment.is_registered
        assert where.warp.control_points == []
    assert not prep_window._state.any_dirty()  # a flip is not a draft


def test_flipping_back_restores_nothing(prep_window, monkeypatch):
    section = prep_window._state.current_section
    shown = _flip_dialog(monkeypatch)
    button = prep_window._props.prep.flip._flip_h

    button.click()
    button.click()

    assert len(shown) == 1  # nothing left to lose on the way back
    for where in (section, _in_file(prep_window)):
        assert where.preprocessing.flip_horizontal is False
        assert not where.alignment.is_registered
        assert where.warp.control_points == []


def test_discard_does_not_undo_a_flip(prep_window, monkeypatch):
    _flip_dialog(monkeypatch)
    prep_window._props.prep.flip._flip_h.click()

    prep_window._project.discard_all()

    section = prep_window._state.current_section
    assert section.preprocessing.flip_horizontal is True
    assert not section.alignment.is_registered
    assert section.warp.control_points == []


def test_a_flip_leaves_an_unsaved_mask_unsaved_and_clear_edits_keeps_the_flip(
    prep_window, monkeypatch
):
    section = prep_window._state.current_section
    _flip_dialog(monkeypatch)
    prep_window._prep.autodetect_mask()  # an unsaved mask edit
    assert prep_window._state.is_dirty(section.id, "prep")

    prep_window._props.prep.flip._flip_h.click()

    assert prep_window._state.is_dirty(section.id, "prep")
    assert prep_window._state.has_working(section.id, "prep")
    in_file = _in_file(prep_window).preprocessing
    assert in_file.flip_horizontal is True
    assert in_file.slice_mask_path is None

    assert prep_window._prep.revert() is True  # "Clear edits"

    assert section.preprocessing.flip_horizontal is True
    assert not prep_window._state.any_dirty()


def test_a_flip_in_a_project_without_a_file_writes_nothing(prep_window, monkeypatch):
    section = prep_window._state.current_section
    path = prep_window._state.project_path
    before = path.read_bytes()
    prep_window._state._project_path = None
    _flip_dialog(monkeypatch)

    prep_window._props.prep.flip._flip_h.click()

    assert section.preprocessing.flip_horizontal is True
    assert not section.alignment.is_registered
    assert path.read_bytes() == before
