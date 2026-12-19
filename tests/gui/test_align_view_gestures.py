"""Moving the atlas plane in the Align view: pan, rotate, stretch.

Drives a real :class:`AlignView` on a real :class:`SectionCanvasPanel` through
the panel's gesture signals, as a canvas drag does. Each gesture changes the
section's plane as an unsaved edit, and a whole drag is one undo step.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakes import CORONAL_25UM, make_project, make_section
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
    assert emitted == [section.alignment.current_anchoring]
    assert state.is_dirty("s0", "align")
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


def test_a_whole_drag_is_one_undo_step(align):
    view, state, section = align
    for _ in range(3):  # the move events of one drag
        view._panel.overlay_panned.emit(5.0, 0.0)
    assert section.alignment.current_anchoring != CORONAL_25UM

    view.undo()

    assert section.alignment.current_anchoring == CORONAL_25UM
    assert not state.is_dirty("s0", "align")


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


def test_a_drag_renders_its_first_move_at_once_and_holds_back_the_rest(align):
    view, _state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    for _ in range(5):  # move events arriving faster than a frame
        view._panel.overlay_panned.emit(1.0, 0.0)

    assert len(emitted) == 1  # only the first move was rendered
    assert section.alignment.current_anchoring[0] == pytest.approx(-4.56 * 5)  # every move kept
    assert emitted[0] != section.alignment.current_anchoring  # the plane moved on


def test_a_drag_catches_up_with_its_latest_plane_after_a_frame(align, qtbot):
    view, _state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)

    for _ in range(3):
        view._panel.overlay_rotated.emit(2.0)

    qtbot.waitUntil(lambda: emitted[-1] == section.alignment.current_anchoring, timeout=1000)
    assert len(emitted) == 2  # the first move, then one render for the other two


def test_the_end_of_a_drag_reports_a_move_still_held_back(align):
    view, _state, section = align
    emitted: list[list[float]] = []
    view.anchoring_changed.connect(emitted.append)
    view._panel.overlay_scaled.emit(1.1, 1.0)
    view._panel.overlay_scaled.emit(1.1, 1.0)  # held back

    view._end_pan_run()  # the idle timer ends the drag

    assert emitted[-1] == section.alignment.current_anchoring
    assert len(emitted) == 2


def test_the_navigator_follows_the_plane_only_while_align_is_shown(align):
    view, _state, _section = align
    navigator = view._navigator
    shown = list(CORONAL_25UM)
    view._panel.overlay_updated.emit(shown, _W, _H)
    assert navigator._anchoring == shown
    moved = [v + 1.0 for v in shown]

    view.deactivate()  # e.g. the Warp view now owns the shared panel
    view._panel.overlay_updated.emit(moved, _W, _H)
    assert navigator._anchoring == shown  # hidden: not re-rendered

    view.activate()  # shown again: it follows the plane
    view._panel.overlay_updated.emit(moved, _W, _H)
    assert navigator._anchoring == moved
