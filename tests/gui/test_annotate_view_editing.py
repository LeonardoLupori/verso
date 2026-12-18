"""Editing annotations in the Annotate view: the lasso, and painting area masks.

Drives a real :class:`AnnotateView` through its canvas handlers, as the mouse
does. Points go out as intents in original pixels (the controller owns the
series); an area's mask is painted in place, at working resolution, between
``area_edit_started`` and ``area_edit_committed``.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut

from fakes import make_project, make_section
from verso.engine.model.annotation import AnnotationPoint, AreaAnnotation, PointSeries
from verso.gui.state import AppState
from verso.gui.views.annotate_view import AnnotateView

_W, _H = 40, 30  # working image; the original is twice as large
_KEY = "s1.tif"  # the section's image key


@pytest.fixture
def make_view(qtbot, blank_images):
    """Build a real AnnotateView showing one section, with ``annotation`` active."""

    def make(annotation, *, flip_h: bool = False) -> AnnotateView:
        section = make_section("s1", flip_h=flip_h, work=(_W, _H), full=(2 * _W, 2 * _H))
        state = AppState()
        state.load_project(make_project(section))
        view = AnnotateView(state)
        qtbot.addWidget(view)
        view.load_section(section)
        view.set_annotations([annotation], active_index=0)
        return view

    return make


def _record(signal) -> list:
    """Every emission of ``signal`` from now on (its argument, or None)."""
    seen: list = []
    signal.connect(lambda *args: seen.append(args[0] if args else None))
    return seen


def _show(view: AnnotateView) -> None:
    """Make the view visible, as its shortcuts require, without painting it on screen.

    Painted on its own, outside the window, the view can crash pyqtgraph.
    """
    view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    view.show()


def _press(view: AnnotateView, key: Qt.Key) -> None:
    """Fire the view's shortcut bound to ``key`` (key events need a focused window)."""
    (shortcut,) = [s for s in view.findChildren(QShortcut) if s.key() == QKeySequence(key)]
    shortcut.activated.emit()


def _drag(view: AnnotateView, start: tuple[float, float], *to: tuple[float, float]) -> None:
    view._on_drag_started(*start)
    for point in to[:-1]:
        view._on_dragged(*point)
    view._on_drag_ended(*to[-1])


# ---------------------------------------------------------------------------
# Point series: lasso to remove, click to add
# ---------------------------------------------------------------------------


def test_a_lasso_hands_over_its_polygon_in_original_pixels(make_view):
    view = make_view(PointSeries(title="t"))
    view.set_tool("remove")
    lassoed = _record(view.points_lassoed)

    _drag(view, (0.0, 0.0), (10.0, 0.0), (10.0, 5.0))

    assert lassoed == [[(0.0, 0.0), (20.0, 0.0), (20.0, 10.0)]]


def test_a_lasso_of_two_points_removes_nothing(make_view):
    view = make_view(PointSeries(title="t"))
    view.set_tool("remove")
    lassoed = _record(view.points_lassoed)

    _drag(view, (0.0, 0.0), (10.0, 5.0))

    assert lassoed == []


def test_a_jittery_click_in_add_mode_lands_a_point_where_it_was_pressed(make_view):
    """Qt reports a press that moved a few pixels as a drag; it is still a click."""
    view = make_view(PointSeries(title="t"))
    added: list[tuple[float, float]] = []
    view.point_added.connect(lambda x, y: added.append((x, y)))

    _drag(view, (10.0, 5.0), (11.0, 5.0), (12.0, 6.0))

    assert added == [(20.0, 10.0)]


def test_switching_tool_abandons_the_stroke_in_progress(make_view):
    view = make_view(PointSeries(title="t"))
    view.set_tool("remove")
    lassoed = _record(view.points_lassoed)
    view._on_drag_started(0.0, 0.0)
    view._on_dragged(10.0, 0.0)

    view.set_tool("add")
    view._on_drag_ended(10.0, 5.0)

    assert lassoed == []


def test_a_tool_shortcut_tells_the_page_only_when_the_tool_changes(make_view):
    view = make_view(PointSeries(title="t"))
    _show(view)
    tools = _record(view.tool_changed)
    area_tools = _record(view.area_tool_changed)

    for key in (Qt.Key.Key_R, Qt.Key.Key_R, Qt.Key.Key_A):
        _press(view, key)
    _press(view, Qt.Key.Key_F)  # no area is active

    assert tools == ["remove", "add"]
    assert area_tools == []


def test_shortcuts_do_nothing_while_the_view_is_hidden(make_view):
    view = make_view(AreaAnnotation(title="a"))  # never shown
    tools = _record(view.tool_changed)
    area_tools = _record(view.area_tool_changed)
    undos = _record(view.undo_requested)

    for key in (Qt.Key.Key_R, Qt.Key.Key_F, Qt.Key.Key_U):
        _press(view, key)

    assert tools == area_tools == undos == []


def test_points_added_to_a_series_are_drawn_without_regrouping_it(make_view):
    series = PointSeries(title="t", points=[AnnotationPoint(20.0, 10.0, _KEY)])
    view = make_view(series)
    drawn: list[list[dict]] = []
    view._canvas.set_annotations = drawn.append  # record what reaches the canvas

    series.points.append(AnnotationPoint(40.0, 20.0, _KEY))
    series.points.append(AnnotationPoint(1.0, 1.0, "another-section.tif"))
    view.set_annotations([series], active_index=0)

    (layer,) = drawn[-1]
    assert (list(layer["xs"]), list(layer["ys"])) == ([10.0, 20.0], [5.0, 10.0])


def test_added_points_are_drawn_as_after_regrouping_the_series(make_view):
    """Also a point that names the section's image in another spelling."""
    series = PointSeries(title="t", points=[AnnotationPoint(20.0, 10.0, _KEY)])
    view = make_view(series)
    drawn: list[list[dict]] = []
    view._canvas.set_annotations = drawn.append

    series.points.extend(
        [AnnotationPoint(40.0, 20.0, "/data/S1.TIF"), AnnotationPoint(1.0, 1.0, "other.tif")]
    )
    view.set_annotations([series], active_index=0)
    (added,) = drawn[-1]
    view._point_bucket_cache.clear()  # group the whole series again
    view.set_annotations([series], active_index=0)
    (regrouped,) = drawn[-1]

    def pairs(layer: dict) -> list[tuple[float, float]]:
        return sorted(zip(layer["xs"].tolist(), layer["ys"].tolist(), strict=True))

    assert pairs(added) == pairs(regrouped) == [(10.0, 5.0), (20.0, 10.0)]


# ---------------------------------------------------------------------------
# Areas: brush and freehand
# ---------------------------------------------------------------------------


def test_a_brush_click_stamps_one_dab_as_one_edit(make_view):
    area = AreaAnnotation(title="a")
    view = make_view(area)
    view.set_brush_size(3)
    started, committed = _record(view.area_edit_started), _record(view.area_edit_committed)

    view._on_canvas_clicked(20.0, 15.0)

    mask = area.masks[_KEY]
    assert mask.shape == (_H, _W)
    assert mask[15, 20] and mask[15, 22] and not mask[15, 24]
    assert (len(started), len(committed)) == (1, 1)


def test_a_brush_drag_paints_along_the_stroke_as_one_edit(make_view):
    area = AreaAnnotation(title="a")
    view = make_view(area)
    view.set_brush_size(2)
    started, committed = _record(view.area_edit_started), _record(view.area_edit_committed)

    _drag(view, (5.0, 15.0), (20.0, 15.0), (35.0, 15.0))

    mask = area.masks[_KEY]
    assert mask[15, 5:36].all()  # no gap between the drag samples
    assert not mask[5].any() and not mask[25].any()
    assert (len(started), len(committed)) == (1, 1)


def test_a_brush_on_a_flipped_section_paints_the_unflipped_mask(make_view):
    area = AreaAnnotation(title="a")
    view = make_view(area, flip_h=True)
    view.set_brush_size(1)  # a dab of one pixel

    view._on_canvas_clicked(5.5, 15.5)  # the centre of displayed pixel (row 15, col 5)

    expected = np.zeros((_H, _W), dtype=bool)
    expected[15, _W - 1 - 5] = True
    np.testing.assert_array_equal(area.masks[_KEY], expected)


def test_shift_erases(make_view, monkeypatch):
    area = AreaAnnotation(title="a", masks={_KEY: np.ones((_H, _W), bool)})
    view = make_view(area)
    view.set_brush_size(3)
    monkeypatch.setattr(AnnotateView, "_shift_held", staticmethod(lambda: True))

    view._on_canvas_clicked(20.0, 15.0)

    mask = area.masks[_KEY]
    assert not mask[15, 20] and mask[15, 30]


def test_a_freehand_stroke_fills_its_outline_on_release(make_view):
    area = AreaAnnotation(title="a")
    view = make_view(area)
    view.set_area_tool("freehand")
    started, committed = _record(view.area_edit_started), _record(view.area_edit_committed)

    view._on_canvas_clicked(20.0, 15.0)  # a click draws nothing with this tool
    _drag(view, (5.0, 5.0), (30.0, 5.0))  # two points enclose nothing
    assert _KEY not in area.masks and started == []

    # Out past the right edge: the part on the image fills the pixels whose centres
    # are inside, and the rest is cut. The edges lie off the pixel borders, where
    # the fill can differ by one pixel.
    _drag(view, (5.2, 5.2), (45.0, 5.2), (45.0, 24.8), (5.2, 24.8))

    expected = np.zeros((_H, _W), dtype=bool)
    expected[5:25, 5:] = True
    np.testing.assert_array_equal(area.masks[_KEY], expected)
    assert (len(started), len(committed)) == (1, 1)


def test_alt_wheel_resizes_the_brush_within_its_limits(make_view):
    view = make_view(AreaAnnotation(title="a"))
    sizes = _record(view.brush_size_changed)

    view._on_alt_wheel(240)  # two notches up from 20
    view._on_alt_wheel(-120 * 100)  # far below the minimum
    view._on_alt_wheel(-120)  # already at the minimum
    view.set_area_tool("freehand")
    view._on_alt_wheel(120)  # no brush to resize

    assert sizes == [30, 5]


def test_an_area_tool_shortcut_tells_the_page_only_when_the_tool_changes(make_view):
    view = make_view(AreaAnnotation(title="a"))
    _show(view)
    area_tools = _record(view.area_tool_changed)

    for key in (Qt.Key.Key_F, Qt.Key.Key_F, Qt.Key.Key_B):
        _press(view, key)

    assert area_tools == ["freehand", "brush"]
