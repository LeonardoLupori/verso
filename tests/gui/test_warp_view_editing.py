"""Editing control points in the Warp view.

Drives a real :class:`WarpView` on a real :class:`SectionCanvasPanel` through
the panel's canvas signals, as the mouse does: click empty canvas to place a
point, drag a point to move it, Delete / Backspace to remove the hovered one,
Ctrl+Z to undo. Edits are drafts until Save; Clear edits goes back to the last
saved points and Reset wipes them (see ``.claude/ui-design.md``).
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut

from fakes import CORONAL_25UM, make_project, make_section, small_atlas
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import Section
from verso.gui.state import AppState
from verso.gui.views.warp_view import WarpView
from verso.gui.widgets.section_canvas_panel import SectionCanvasPanel

_W, _H = 100, 80  # working image size


@pytest.fixture
def warp(qtbot, blank_images) -> tuple[WarpView, AppState, Section]:
    """An active WarpView showing a section with a saved plane and no control points."""
    section = make_section("s0", plane=CORONAL_25UM, work=(_W, _H))
    state = AppState()
    state.load_project(make_project(section))
    panel = SectionCanvasPanel()
    view = WarpView(panel, state)
    qtbot.addWidget(view)
    panel.load_section(section)
    view.activate()  # reparents the panel into the view
    return view, state, section


def _cps(section: Section) -> list[tuple[float, float, float, float]]:
    return [(cp.src_x, cp.src_y, cp.dst_x, cp.dst_y) for cp in section.warp.control_points]


def _changes(view: WarpView) -> list[None]:
    """One entry per ``cp_changed`` the view emits from now on."""
    seen: list[None] = []
    view.cp_changed.connect(lambda: seen.append(None))
    return seen


def _drag(view: WarpView, start: tuple[float, float], *to: tuple[float, float]) -> None:
    panel = view._panel
    panel.canvas_drag_started.emit(*start)
    for point in to[:-1]:
        panel.canvas_dragged.emit(*point)
    panel.canvas_drag_ended.emit(*to[-1])


def _press(view: WarpView, key: Qt.Key | QKeySequence.StandardKey) -> None:
    """Fire the view's shortcut bound to ``key`` (key events need a focused window)."""
    (shortcut,) = [s for s in view.findChildren(QShortcut) if s.key() == QKeySequence(key)]
    shortcut.activated.emit()


# ---------------------------------------------------------------------------
# Click to add
# ---------------------------------------------------------------------------


def test_click_on_empty_canvas_places_a_point_there(warp):
    view, state, section = warp
    changes = _changes(view)

    view._panel.canvas_clicked.emit(30.0, 20.0)

    # Nothing is warped yet, so the atlas feature under the click is at the click.
    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0)]
    assert section.warp.control_points[0].auto is False
    assert state.is_dirty("s0", "warp")
    assert len(changes) == 1


def test_click_outside_the_image_places_nothing(warp):
    view, state, section = warp
    changes = _changes(view)

    view._panel.canvas_clicked.emit(-1.0, 20.0)
    view._panel.canvas_clicked.emit(30.0, float(_H))

    assert _cps(section) == []
    assert not state.is_dirty("s0", "warp")
    assert changes == []


def test_click_on_an_existing_point_does_not_stack_a_second_one(warp):
    view, _state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)

    view._panel.canvas_clicked.emit(33.0, 22.0)  # within the pick radius of the first

    assert len(section.warp.control_points) == 1


def test_a_point_placed_on_a_warped_overlay_keeps_the_atlas_feature_under_the_cursor(warp):
    """With a warp in place, the new point's source is where that atlas feature came from."""
    view, _state, section = warp
    view._panel.canvas_clicked.emit(50.0, 40.0)
    _drag(view, (50.0, 40.0), (70.0, 40.0))  # pull the centre 20 px to the right

    view._panel.canvas_clicked.emit(70.0, 60.0)

    new = section.warp.control_points[1]
    assert (new.dst_x, new.dst_y) == (70.0, 60.0)
    assert new.src_x < 70.0  # the overlay there was dragged in from the left
    assert new.src_y == pytest.approx(60.0, abs=1.0)


# ---------------------------------------------------------------------------
# Drag to move
# ---------------------------------------------------------------------------


def test_dragging_a_point_moves_its_target_and_keeps_its_source(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()
    assert not state.is_dirty("s0", "warp")

    # Grabbed 2 px off-centre: the point moves by the drag, it does not jump to the cursor.
    _drag(view, (32.0, 21.0), (40.0, 30.0), (52.0, 41.0))

    assert _cps(section) == [(30.0, 20.0, 50.0, 40.0)]
    assert state.is_dirty("s0", "warp")
    assert not view._warp_timer.isActive()  # the live re-warp stops with the drag


def test_a_dragged_point_stays_inside_the_image(warp):
    view, _state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)

    _drag(view, (30.0, 20.0), (500.0, -300.0))

    assert _cps(section) == [(30.0, 20.0, float(_W), 0.0)]


def test_a_drag_that_starts_on_no_point_changes_nothing(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()

    _drag(view, (80.0, 70.0), (60.0, 50.0))

    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0)]
    assert not state.is_dirty("s0", "warp")


# ---------------------------------------------------------------------------
# Delete / Backspace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace], ids=["Delete", "Backspace"]
)
def test_delete_removes_the_hovered_point(warp, key):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view._panel.canvas_clicked.emit(70.0, 60.0)
    view.save()
    changes = _changes(view)

    view._panel.mouse_position_changed.emit(31.0, 21.0)  # hover the first point
    _press(view, key)

    assert _cps(section) == [(70.0, 60.0, 70.0, 60.0)]
    assert state.is_dirty("s0", "warp")
    assert len(changes) == 1


def test_delete_with_no_point_under_the_cursor_removes_nothing(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()
    changes = _changes(view)

    view._panel.mouse_position_changed.emit(31.0, 21.0)  # hover the point...
    view._panel.mouse_position_changed.emit(90.0, 70.0)  # ...then move away from it
    _press(view, Qt.Key.Key_Delete)

    assert len(section.warp.control_points) == 1
    assert not state.is_dirty("s0", "warp")
    assert changes == []


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


def test_undo_takes_back_one_edit_at_a_time(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    _drag(view, (30.0, 20.0), (40.0, 25.0), (50.0, 40.0))  # one undo step for the whole drag
    view._panel.mouse_position_changed.emit(50.0, 40.0)
    _press(view, Qt.Key.Key_Delete)
    assert _cps(section) == []
    changes = _changes(view)

    _press(view, QKeySequence.StandardKey.Undo)  # the delete
    assert _cps(section) == [(30.0, 20.0, 50.0, 40.0)]
    assert state.is_dirty("s0", "warp")

    view.undo()  # the drag
    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0)]
    assert state.is_dirty("s0", "warp")

    view.undo()  # the click: back at the saved (empty) warp, so nothing is left to save
    assert _cps(section) == []
    assert not state.is_dirty("s0", "warp")
    assert len(changes) == 3  # the view announced each restored point set

    view.undo()  # nothing left to undo
    assert _cps(section) == []
    assert len(changes) == 3


def test_undo_does_not_reach_back_past_a_save(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()

    view.undo()

    assert len(section.warp.control_points) == 1
    assert not state.is_dirty("s0", "warp")


# ---------------------------------------------------------------------------
# Automatic control points
# ---------------------------------------------------------------------------


def test_automatic_points_replace_the_automatic_ones_and_keep_the_manual(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)  # manual
    view.apply_auto_control_points([ControlPoint(1, 1, 2, 2, auto=True)])
    view.save()
    changes = _changes(view)

    fresh = [ControlPoint(60, 60, 61, 62, auto=True), ControlPoint(80, 10, 79, 12, auto=True)]
    view.apply_auto_control_points(fresh)

    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0), (60, 60, 61, 62), (80, 10, 79, 12)]
    assert [cp.auto for cp in section.warp.control_points] == [False, True, True]
    assert state.is_dirty("s0", "warp")  # a draft until saved
    assert len(changes) == 1

    view.undo()
    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0), (1, 1, 2, 2)]
    assert not state.is_dirty("s0", "warp")


def test_dragging_an_automatic_point_makes_it_manual(warp):
    """The user's correction is kept by the next automatic run; undo takes it back."""
    view, _state, section = warp
    view.apply_auto_control_points(
        [ControlPoint(30, 20, 30, 20, auto=True), ControlPoint(70, 60, 70, 60, auto=True)]
    )

    changes = _changes(view)

    _drag(view, (30.0, 20.0), (40.0, 25.0))

    assert [cp.auto for cp in section.warp.control_points] == [False, True]
    assert len(changes) == 1  # the Batch menu's "clear manual / automatic" entries follow
    view.apply_auto_control_points([ControlPoint(80, 10, 79, 12, auto=True)])
    assert _cps(section) == [(30, 20, 40.0, 25.0), (80, 10, 79, 12)]

    view.undo()  # the automatic run
    view.undo()  # the drag
    assert [cp.auto for cp in section.warp.control_points] == [True, True]


def test_hovering_or_missing_a_point_leaves_automatic_points_automatic(warp):
    view, _state, section = warp
    view.apply_auto_control_points([ControlPoint(30, 20, 30, 20, auto=True)])

    view._panel.mouse_position_changed.emit(30.0, 20.0)  # hover
    view._panel.canvas_clicked.emit(30.0, 20.0)  # a click on it, without a drag
    _drag(view, (80.0, 70.0), (60.0, 50.0))  # a drag that starts on no point

    assert [cp.auto for cp in section.warp.control_points] == [True]


# ---------------------------------------------------------------------------
# Save / Clear edits / Reset
# ---------------------------------------------------------------------------


def test_save_accepts_the_points_and_reset_becomes_available(warp):
    view, state, section = warp
    assert not view.has_persisted_state()
    view._panel.canvas_clicked.emit(30.0, 20.0)

    assert view.save() is True

    assert section.warp.status == AlignmentStatus.COMPLETE
    assert not state.is_dirty("s0", "warp")
    assert view.has_persisted_state()


def test_clear_edits_goes_back_to_the_last_saved_points(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()
    view._panel.canvas_clicked.emit(70.0, 60.0)
    _drag(view, (30.0, 20.0), (10.0, 10.0))

    assert view.revert() is True

    assert _cps(section) == [(30.0, 20.0, 30.0, 20.0)]
    assert section.warp.status == AlignmentStatus.COMPLETE
    assert not state.is_dirty("s0", "warp")


def test_clear_edits_discards_points_after_leaving_the_view_and_coming_back(warp):
    """Coming back to a dirty slice must not take the edited points for the saved ones.

    Re-entering the view used to re-snapshot the baseline from the edited
    section, so Clear edits restored the edits and turned the slice "saved".
    """
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)

    view.deactivate()  # Align or Prep takes the shared panel
    view.activate()
    assert state.is_dirty("s0", "warp")

    assert view.revert() is True
    assert _cps(section) == []
    assert not state.is_dirty("s0", "warp")


def test_reset_wipes_saved_and_unsaved_points(warp):
    view, state, section = warp
    view._panel.canvas_clicked.emit(30.0, 20.0)
    view.save()
    view._panel.canvas_clicked.emit(70.0, 60.0)  # unsaved, on top of the saved one

    assert view.clear() is True

    assert _cps(section) == []
    assert section.warp.status == AlignmentStatus.NOT_STARTED
    assert not state.is_dirty("s0", "warp")
    assert not view.has_persisted_state()
    assert section.alignment.is_registered  # the plane under the warp is kept


# ---------------------------------------------------------------------------
# No work when nothing changed
# ---------------------------------------------------------------------------


def test_a_point_held_still_is_not_rewarped_on_every_tick(warp, monkeypatch):
    view, _state, _section = warp
    panel = view._panel
    panel.canvas_clicked.emit(30.0, 20.0)
    updates: list[None] = []
    monkeypatch.setattr(panel, "update_overlay", lambda: updates.append(None))

    panel.canvas_drag_started.emit(30.0, 20.0)
    panel.canvas_dragged.emit(40.0, 25.0)
    for _ in range(3):  # the mouse rests while the 33 ms timer keeps firing
        view._warp_timer.timeout.emit()
    assert len(updates) == 1

    panel.canvas_dragged.emit(45.0, 25.0)
    view._warp_timer.timeout.emit()
    assert len(updates) == 2
    panel.canvas_drag_ended.emit(45.0, 25.0)


def test_a_pan_does_not_render_the_outline_again_and_a_new_sample_size_does(warp, monkeypatch):
    view, _state, _section = warp
    panel = view._panel
    panel.set_overlay_mode("outline")
    panel.set_atlas(small_atlas())  # renders the outline once, at the size it reports
    size = [(50, 40)]
    monkeypatch.setattr(panel, "_outline_sample_size", lambda _w, _h: size[0])
    panel.update_overlay()
    updates: list[None] = []
    monkeypatch.setattr(panel, "update_overlay", lambda: updates.append(None))

    panel._refresh_outline_overlay()  # what a settled pan triggers
    assert updates == []

    size[0] = (100, 80)  # a zoom changes the on-screen size of the section
    panel._refresh_outline_overlay()
    assert len(updates) == 1


def test_the_slice_shown_before_a_drag_is_not_sampled_again_on_release(warp, monkeypatch):
    view, _state, _section = warp
    panel = view._panel
    panel.set_overlay_mode("outline")
    panel.set_atlas(small_atlas())
    size = {False: (100, 80), True: (50, 40)}  # settled size, drag size
    monkeypatch.setattr(panel, "_outline_sample_size", lambda _w, _h: size[panel._overlay_fast])
    panel.update_overlay()
    atlas = panel.atlas
    sampled: list[tuple[int, int]] = []
    real = atlas.slice_outline

    def slice_outline(anchoring, out_w, out_h, color):
        sampled.append((out_w, out_h))
        return real(anchoring, out_w, out_h, color)

    monkeypatch.setattr(atlas, "slice_outline", slice_outline)

    panel.set_overlay_fast(True)  # a drag
    panel.update_overlay()
    panel.update_overlay()
    panel.set_overlay_fast(False)  # the release
    panel.update_overlay()

    assert sampled == [(50, 40)]
