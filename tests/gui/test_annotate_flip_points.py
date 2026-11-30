"""Annotate stores a click on a flipped section where the engine reads it back (#87).

A point is clicked in display (canvas scene) coordinates, stored in original
pixels, and later mapped to the atlas by ``VersoRegistration``. All three must
use the same continuous-coordinate flip (``W - x``); the view used to use the
pixel-index formula ``(W - 1) - x`` and stored every point on a flipped section
one working pixel off.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from verso.engine.model.project import Preprocessing
from verso.engine.registration import VersoRegistration
from verso.gui.views.annotate_view import AnnotateView

_W, _H, _SCALE = 40, 30, 0.25


def _view(flip_h: bool, flip_v: bool) -> SimpleNamespace:
    """Quacks like AnnotateView for the coordinate helpers; no widgets."""
    section = SimpleNamespace(
        preprocessing=Preprocessing(flip_horizontal=flip_h, flip_vertical=flip_v)
    )
    return SimpleNamespace(
        _raw_image=np.zeros((_H, _W), dtype=np.uint8),
        _section=section,
        _state=SimpleNamespace(project=SimpleNamespace(working_scale=_SCALE)),
    )


@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (True, True)])
def test_clicked_point_maps_back_to_the_clicked_display_position(flip_h, flip_v):
    view = _view(flip_h, flip_v)
    click = (12.75, 3.5)
    ox, oy = AnnotateView._display_to_original(view, *click)

    snap = SimpleNamespace(
        work_w=_W,
        work_h=_H,
        full_w=_W / _SCALE,
        full_h=_H / _SCALE,
        flip_h=flip_h,
        flip_v=flip_v,
    )
    st = VersoRegistration._image_px_to_st(snap, np.array([[ox, oy]]), "full")
    np.testing.assert_allclose(st[0] * [_W, _H], click)


def test_click_on_the_far_edge_is_kept_inside_the_frame():
    view = _view(True, False)
    ox, _ = AnnotateView._display_to_original(view, _W + 5.0, 0.0)
    assert ox == 0.0
    ox, _ = AnnotateView._display_to_original(view, -5.0, 0.0)
    assert ox == pytest.approx(_W / _SCALE)
