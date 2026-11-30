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
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from verso.engine.model.annotation import PointSeries
from verso.engine.model.project import Preprocessing
from verso.engine.registration import VersoRegistration
from verso.gui.views.annotate_view import AnnotateView

# The working size is round(full * scale), so work / full != scale on both axes.
_FULL_W, _FULL_H, _SCALE = 162, 118, 0.25
_W, _H = round(_FULL_W * _SCALE), round(_FULL_H * _SCALE)  # 40 (not 40.5), 30 (not 29.5)


def _view(flip_h: bool, flip_v: bool, original_wh=(_FULL_W, _FULL_H)) -> SimpleNamespace:
    """Quacks like AnnotateView for the coordinate helpers; no widgets."""
    section = SimpleNamespace(
        preprocessing=Preprocessing(flip_horizontal=flip_h, flip_vertical=flip_v),
        resolution_original_wh=original_wh,
    )
    view = SimpleNamespace(
        _raw_image=np.zeros((_H, _W), dtype=np.uint8),
        _section=section,
        _state=SimpleNamespace(project=SimpleNamespace(working_scale=_SCALE)),
    )
    view._original_wh = lambda: AnnotateView._original_wh(view)
    return view


def _engine_display_position(ox: float, oy: float, flip_h: bool, flip_v: bool) -> np.ndarray:
    snap = SimpleNamespace(
        work_w=_W, work_h=_H, full_w=_FULL_W, full_h=_FULL_H, flip_h=flip_h, flip_v=flip_v
    )
    st = VersoRegistration._image_px_to_st(snap, np.array([[ox, oy]]), "full")
    return st[0] * [_W, _H]


@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("click", [(12.75, 3.5), (39.5, 29.0)])
def test_clicked_point_maps_back_to_the_clicked_display_position(flip_h, flip_v, click):
    view = _view(flip_h, flip_v)
    ox, oy = AnnotateView._display_to_original(view, *click)
    np.testing.assert_allclose(_engine_display_position(ox, oy, flip_h, flip_v), click)


def test_rendered_point_lands_where_the_engine_reads_it():
    view = _view(True, False)
    view._annotations = [PointSeries(title="t")]
    view._series_buckets = lambda series: {"img": (np.array([150.0]), np.array([100.0]))}
    ctx = ("img", _W, _H, AnnotateView._original_wh(view), True, False)
    (layer,) = AnnotateView._build_point_layers(view, ctx)
    np.testing.assert_allclose(
        [layer["xs"][0], layer["ys"][0]], _engine_display_position(150.0, 100.0, True, False)
    )


def test_unrecorded_original_size_falls_back_to_working_scale():
    view = _view(False, False, original_wh=(0, 0))
    assert AnnotateView._original_wh(view) == (_W / _SCALE, _H / _SCALE)


def test_click_on_the_far_edge_is_kept_inside_the_frame():
    view = _view(True, False)
    ox, _ = AnnotateView._display_to_original(view, _W + 5.0, 0.0)
    assert ox == 0.0
    ox, _ = AnnotateView._display_to_original(view, -5.0, 0.0)
    assert ox == pytest.approx(_FULL_W)
