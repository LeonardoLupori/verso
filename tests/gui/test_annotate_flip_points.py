"""Annotate stores a click where the engine reads it back.

A point is clicked in display (canvas scene) coordinates, stored in original
pixels, and later mapped to the atlas by ``VersoRegistration``. All three must
agree on two conversions:

* the flip, in continuous coordinates (``W - x``). The view used to use the
  pixel-index formula ``(W - 1) - x`` and stored every point on a flipped
  section one working pixel off (#87);
* working <-> original resolution, by the per-axis ratio ``work_w / full_w``.
  The view used the uniform ``working_scale``, which differs from that ratio
  because the working image size is rounded.

The view and the engine share the ``engine.frames`` helpers, so these tests
catch the view drifting from the engine; the helpers themselves are tested in
``tests/engine``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fakes import make_section
from verso.engine.io import image_io
from verso.engine.model.annotation import AnnotationPoint, PointSeries
from verso.engine.model.project import AtlasRef, Project
from verso.engine.registration import VersoRegistration
from verso.gui.state import AppState
from verso.gui.views.annotate_view import AnnotateView

# The working size is round(full * scale), so work / full != scale on both axes.
_FULL_W, _FULL_H, _SCALE = 162, 118, 0.25
_W, _H = 40, 30  # round(40.5), round(29.5)


@pytest.fixture
def make_view(qtbot, monkeypatch):
    """Build a real AnnotateView showing one ``_W`` x ``_H`` section with a point series."""
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((_H, _W, 1), np.uint8)
    )

    def make(flip_h: bool, flip_v: bool, original_wh=(_FULL_W, _FULL_H)) -> AnnotateView:
        section = make_section("s1", flip_h=flip_h, flip_v=flip_v, full=original_wh)
        state = AppState()
        state.load_project(
            Project(
                name="p",
                atlas=AtlasRef(name="allen_mouse_25um"),
                working_scale=_SCALE,
                sections=[section],
            )
        )
        view = AnnotateView(state)
        qtbot.addWidget(view)
        view.load_section(section)
        view.set_annotations([PointSeries(title="t")], active_index=0)
        return view

    return make


def _click(view: AnnotateView, x: float, y: float) -> tuple[float, float]:
    """Click the canvas at display ``(x, y)``; return the original-pixel point added."""
    added: list[tuple[float, float]] = []
    view.point_added.connect(lambda ox, oy: added.append((ox, oy)))
    view._on_canvas_clicked(x, y)
    (point,) = added
    return point


def _engine_display_position(ox: float, oy: float, flip_h: bool, flip_v: bool) -> np.ndarray:
    snap = SimpleNamespace(
        work_w=_W, work_h=_H, full_w=_FULL_W, full_h=_FULL_H, flip_h=flip_h, flip_v=flip_v
    )
    st = VersoRegistration._image_px_to_st(snap, np.array([[ox, oy]]), "full")
    return st[0] * [_W, _H]


@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("click", [(12.75, 3.5), (39.5, 29.0)])
def test_clicked_point_maps_back_to_the_clicked_display_position(make_view, flip_h, flip_v, click):
    ox, oy = _click(make_view(flip_h, flip_v), *click)
    np.testing.assert_allclose(_engine_display_position(ox, oy, flip_h, flip_v), click)


def test_clicked_point_is_stored_in_original_pixels_of_the_unflipped_image(make_view):
    """Independent of the engine: 10 of 40 working px from the right edge, flipped back."""
    ox, oy = _click(make_view(True, False), 30.0, 15.0)
    assert (ox, oy) == pytest.approx((10.0 / 40.0 * 162.0, 15.0 / 30.0 * 118.0))


def test_rendered_point_lands_where_the_engine_reads_it(make_view):
    view = make_view(True, False)
    drawn: list[list[dict]] = []
    view._canvas.set_annotations = drawn.append  # record what reaches the canvas
    series = PointSeries(title="t", points=[AnnotationPoint(150.0, 100.0, view._section.image_key)])

    view.set_annotations([series], active_index=0)

    (layer,) = drawn[-1]
    np.testing.assert_allclose(
        [layer["xs"][0], layer["ys"][0]], _engine_display_position(150.0, 100.0, True, False)
    )


def test_unrecorded_original_size_falls_back_to_working_scale(make_view):
    view = make_view(False, False, original_wh=(0, 0))
    # 40 x 30 working pixels at scale 0.25 stand for a 160 x 120 original.
    assert _click(view, 20.0, 15.0) == pytest.approx((80.0, 60.0))


def test_click_on_the_far_edge_is_kept_inside_the_frame(make_view):
    view = make_view(True, False)
    ox, _ = view._display_to_original(_W + 5.0, 0.0)
    assert ox == 0.0
    ox, _ = view._display_to_original(-5.0, 0.0)
    assert ox == pytest.approx(_FULL_W)
