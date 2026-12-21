"""Moving the atlas plane in the Align view: pan, rotate, stretch.

Drives a real :class:`AlignView` on a real :class:`SectionCanvasPanel` through
the panel's gesture signals, as a canvas drag does. Each gesture changes the
section's plane as an unsaved edit, and a whole drag is one undo step.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakes import CORONAL_25UM, make_project, make_section, small_atlas
from verso.engine.model.project import Section
from verso.gui.state import AppState
from verso.gui.views.align_view import AlignView
from verso.gui.widgets.section_canvas_panel import SectionCanvasPanel

_W, _H = 100, 80  # working image size


@pytest.fixture
def align(qtbot, blank_images) -> tuple[AlignView, AppState, Section]:
    """An active AlignView showing a section with a saved coronal plane."""
    section = make_section("s0", plane=CORONAL_25UM, work=(_W, _H))
    state = AppState()
    state.load_project(make_project(section))
    panel = SectionCanvasPanel()
    view = AlignView(panel, state)
    qtbot.addWidget(view)
    view.activate()  # reparents the panel into the view
    panel.load_section(section)
    return view, state, section


def _plane(section: Section) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The plane's origin and its two in-plane edge vectors."""
    o, u, v = np.array(section.alignment.current_anchoring).reshape(3, 3)
    return o, u, v


def test_a_pan_shifts_the_plane_by_the_dragged_fraction_of_the_image(align):
    view, state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    view._panel.overlay_panned.emit(10.0, 8.0)  # a tenth of the width and of the height

    # The atlas follows the cursor, so the plane's origin moves the other way.
    assert section.alignment.current_anchoring == pytest.approx(
        [-45.6, 264.0, -32.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
    )
    assert state.is_dirty("s0", "align")
    view._end_pan_run()  # the drag ends: the move is reported
    assert emitted == [section.alignment.current_anchoring]
    assert section.alignment.stored_anchoring == CORONAL_25UM  # a draft until saved


def test_a_rotation_spins_the_plane_about_its_centre(align):
    view, state, section = align
    o, u, v = _plane(section)

    view._panel.overlay_rotated.emit(10.0)

    new_o, new_u, new_v = _plane(section)
    assert np.linalg.norm(new_u) == pytest.approx(np.linalg.norm(u))
    assert np.linalg.norm(new_v) == pytest.approx(np.linalg.norm(v))
    cos_angle = np.dot(u, new_u) / np.dot(u, u)
    assert np.degrees(np.arccos(cos_angle)) == pytest.approx(10.0)
    assert np.dot(new_u, v) < 0  # a positive angle turns u towards -v
    assert new_o + (new_u + new_v) / 2 == pytest.approx(o + (u + v) / 2)
    assert state.is_dirty("s0", "align")


def test_a_rotation_stops_at_the_in_plane_limit(align):
    view, _state, section = align
    _o, u, _v = _plane(section)

    view._panel.overlay_rotated.emit(40.0)
    view._panel.overlay_rotated.emit(40.0)  # only 5 more degrees are allowed
    limit = list(section.alignment.current_anchoring)
    view._panel.overlay_rotated.emit(40.0)  # at the limit: ignored

    _o, new_u, _v = _plane(section)
    cos_angle = np.dot(u, new_u) / np.dot(u, u)
    assert np.degrees(np.arccos(cos_angle)) == pytest.approx(45.0)
    assert section.alignment.current_anchoring == limit


@pytest.mark.parametrize("gesture", ["handle", "navigator"])
def test_a_stretch_scales_the_plane_about_its_centre(align, gesture):
    view, state, section = align
    o, u, v = _plane(section)

    if gesture == "handle":
        view._panel.overlay_scaled.emit(2.0, 0.5)
    else:
        view._navigator.scale_requested.emit(2.0, 0.5)

    new_o, new_u, new_v = _plane(section)
    assert new_u == pytest.approx(u * 2.0)
    assert new_v == pytest.approx(v * 0.5)
    assert new_o + (new_u + new_v) / 2 == pytest.approx(o + (u + v) / 2)
    assert state.is_dirty("s0", "align")


def test_a_whole_drag_is_one_undo_step_and_the_next_drag_is_another(align, qtbot):
    view, state, section = align
    for step in range(3):  # the move events of one drag
        view._panel.overlay_panned.emit(5.0, 0.0)
        if step == 1:
            qtbot.wait(350)  # the mouse rests with the button down: still the same drag
    view._panel.canvas_drag_ended.emit(0.0, 0.0)  # the release
    first_drag = list(section.alignment.current_anchoring)
    assert first_drag != CORONAL_25UM
    assert not view._panel._overlay_fast

    view._panel.overlay_panned.emit(5.0, 0.0)
    view._panel.canvas_drag_ended.emit(0.0, 0.0)

    view.undo()
    assert section.alignment.current_anchoring == first_drag
    view.undo()
    assert section.alignment.current_anchoring == CORONAL_25UM
    assert not state.is_dirty("s0", "align")


def test_a_navigator_drag_is_one_undo_step_and_a_click_is_its_own(align, qtbot):
    view, state, section = align
    view._navigator.set_atlas(small_atlas())
    view._navigator.set_anchoring(list(CORONAL_25UM))
    sagittal = view._navigator._sag
    sagittal._on_canvas_pressed(50.0, 40.0)
    for x in (60.0, 70.0, 80.0):  # the move events of one drag
        sagittal._on_canvas_moved(x, 40.0)
        if x == 70.0:  # the mouse rests with the button down
            qtbot.wait(350)
    sagittal._on_canvas_released()
    dragged = list(section.alignment.current_anchoring)
    assert dragged != CORONAL_25UM

    sagittal._translate_step(0, 5.0)  # an arrow button
    assert section.alignment.current_anchoring != dragged

    view.undo()
    assert section.alignment.current_anchoring == dragged
    view.undo()
    assert section.alignment.current_anchoring == CORONAL_25UM
    assert not state.is_dirty("s0", "align")


def test_a_navigator_drag_ends_when_the_navigator_is_hidden(align):
    """A hidden widget gets no mouse release; the drag must not stay open."""
    view, _state, _section = align
    view._navigator.set_atlas(small_atlas())
    view._navigator.set_anchoring(list(CORONAL_25UM))
    view.show()
    sagittal = view._navigator._sag
    sagittal._on_canvas_pressed(50.0, 40.0)
    sagittal._on_canvas_moved(60.0, 40.0)
    assert view._navigator.is_dragging and view._pan_run_active

    view.hide()

    assert not view._navigator.is_dragging
    assert not view._pan_run_active


@pytest.mark.usefixtures("blank_images")
def test_gestures_do_nothing_to_a_section_without_a_plane(qtbot):
    section = make_section("s0", work=(_W, _H))
    state = AppState()
    panel = SectionCanvasPanel()
    view = AlignView(panel, state)
    qtbot.addWidget(view)
    view.activate()
    panel.overlay_panned.emit(10.0, 8.0)  # no section at all
    panel.load_section(section)

    panel.overlay_panned.emit(10.0, 8.0)
    panel.overlay_rotated.emit(10.0)
    panel.overlay_scaled.emit(2.0, 0.5)
    view._navigator.scale_requested.emit(2.0, 0.5)

    assert not section.alignment.has_current_anchoring
    assert not state.is_dirty("s0", "align")


# ---------------------------------------------------------------------------
# Undo goes back to before the edit: the plane, where it came from, the flag
# ---------------------------------------------------------------------------


def _on_a_proposal(qtbot, source: str, *, flagged: bool) -> tuple[AlignView, AppState, Section]:
    """An active AlignView on a never-saved section that shows an automatic proposal."""
    section = make_section("s0", work=(_W, _H))
    section.alignment.set_auto_proposal(list(CORONAL_25UM), source=source)
    state = AppState()
    state.load_project(make_project(section))
    if flagged:
        state.mark_dirty("s0", "align")  # as the DeepSlice job leaves its proposals
    panel = SectionCanvasPanel()
    view = AlignView(panel, state)
    qtbot.addWidget(view)
    view.activate()
    panel.load_section(section)
    return view, state, section


@pytest.mark.usefixtures("blank_images")
@pytest.mark.parametrize(
    ("source", "flagged"),
    [("series_interpolation", False), ("deepslice", True)],
    ids=["default proposal", "DeepSlice proposal"],
)
def test_undoing_the_only_edit_gives_the_untouched_proposal_back(qtbot, source, flagged):
    """Issue #122: the plane came back tagged "manual", so it stopped following the series."""
    view, state, section = _on_a_proposal(qtbot, source, flagged=flagged)

    view._panel.overlay_panned.emit(10.0, 8.0)
    assert section.alignment.source == "manual" and state.is_dirty("s0", "align")
    view.undo()

    assert section.alignment.current_anchoring == CORONAL_25UM
    assert section.alignment.source == source
    assert state.is_dirty("s0", "align") is flagged  # as before the edit


@pytest.mark.usefixtures("blank_images")
def test_undoing_the_later_edit_leaves_the_proposal_hand_edited(qtbot):
    view, state, section = _on_a_proposal(qtbot, "series_interpolation", flagged=False)
    view._panel.overlay_panned.emit(10.0, 8.0)
    first = list(section.alignment.current_anchoring)
    view._navigator.scale_requested.emit(2.0, 0.5)

    view.undo()

    assert section.alignment.current_anchoring == first
    assert section.alignment.source == "manual"
    assert state.is_dirty("s0", "align")


# ---------------------------------------------------------------------------
# A drag renders at most once per frame, and always ends on its last plane
# ---------------------------------------------------------------------------


def test_a_drag_keeps_every_move_and_renders_the_latest_plane_once_per_frame(align, qtbot):
    view, _state, section = align
    view._panel.set_interpolation_axis(1)
    view._panel.set_atlas(small_atlas())  # the navigator and Save need one
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    for _ in range(5):  # move events arriving faster than a frame
        view._panel.overlay_panned.emit(1.0, 0.0)

    assert section.alignment.current_anchoring[0] == pytest.approx(-4.56 * 5)  # every move kept
    assert emitted == []  # none rendered yet
    qtbot.waitUntil(lambda: bool(emitted), timeout=1000)
    assert emitted == [section.alignment.current_anchoring]
    assert view._navigator._anchoring == section.alignment.current_anchoring


def test_the_end_of_a_drag_reports_a_move_still_held_back(align):
    view, _state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)
    view._panel.overlay_scaled.emit(1.1, 1.0)
    view._panel.overlay_scaled.emit(1.1, 1.0)

    view._panel.canvas_drag_ended.emit(0.0, 0.0)  # the release ends the drag

    assert emitted == [section.alignment.current_anchoring]


def test_undo_with_a_move_held_back_returns_to_the_plane_before_the_drag(align, qtbot):
    view, state, section = align
    view._panel.set_interpolation_axis(1)
    view._panel.set_atlas(small_atlas())  # the navigator and Save need one
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)
    for _ in range(3):
        view._panel.overlay_panned.emit(5.0, 0.0)

    view.undo()
    qtbot.wait(100)  # no render of the drag arrives later

    assert section.alignment.current_anchoring == CORONAL_25UM
    assert emitted[-1] == CORONAL_25UM
    assert view._navigator._anchoring == CORONAL_25UM
    assert not state.is_dirty("s0", "align")


@pytest.mark.parametrize("has_plane", [True, False])
def test_a_section_switch_with_a_move_held_back_leaves_the_new_section_alone(
    qtbot, blank_images, has_plane
):
    first = make_section("s0", plane=CORONAL_25UM, work=(_W, _H))
    second = make_section("s1", 1, plane=CORONAL_25UM if has_plane else None, work=(_W, _H))
    state = AppState()
    state.load_project(make_project(first, second))
    panel = SectionCanvasPanel()
    view = AlignView(panel, state)
    qtbot.addWidget(view)
    view.activate()
    panel.set_atlas(small_atlas())
    panel.set_interpolation_axis(1)
    panel.load_section(first)
    for _ in range(3):
        panel.overlay_panned.emit(5.0, 0.0)
    before = list(second.alignment.current_anchoring)
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    panel.load_section(second)
    qtbot.wait(100)

    assert second.alignment.current_anchoring == before
    assert not state.is_dirty("s1", "align")
    assert all(plane == before for plane in emitted)  # never the invalid or the old plane
    if not has_plane:
        assert emitted == []


@pytest.mark.parametrize("action", ["clear", "revert", "close"])
def test_clear_reset_and_close_with_a_move_held_back_report_no_invalid_plane(align, action):
    view, _state, _section = align
    for _ in range(3):
        view._panel.overlay_panned.emit(5.0, 0.0)
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    if action == "close":
        view._panel.load_section(None)
    else:
        getattr(view, action)()

    assert all(len(plane) == 9 and any(plane[3:]) for plane in emitted)
    assert not view._render_timer.isActive()


def test_leaving_the_view_ends_the_drag_and_shows_its_last_move(align, qtbot):
    view, _state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)
    for _ in range(3):
        view._panel.overlay_panned.emit(5.0, 0.0)

    view.deactivate()

    assert emitted == [section.alignment.current_anchoring]
    assert not view._panel._overlay_fast
    renders: list[int] = []
    view._panel.overlay_updated.connect(lambda *_a: renders.append(1))
    qtbot.wait(100)  # past the frame
    assert renders == []
