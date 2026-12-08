"""Prep paints under the brush, into a mask kept in the unflipped image frame.

Masks are stored in the frame of the image on disk and flipped only for display
(``.claude/prep-view.md``, section 1). A dab at a display position of a flipped
section therefore sets the mask pixel at the mirrored index.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakes import make_project, make_section
from verso.gui.state import AppState
from verso.gui.views.prep_view import PrepView

_W, _H = 30, 20  # working image size; not square, so a swapped axis shows
_DAB = (4.5, 7.5)  # display (x, y): the centre of pixel (row 7, col 4), off centre on both axes


def _prep_view(qtbot, section) -> tuple[AppState, PrepView]:
    state = AppState()
    state.load_project(make_project(section))
    view = PrepView(state)
    qtbot.addWidget(view)
    view.load_section(section)
    view.set_draw_mode("brush")
    view.set_brush_size(1)  # a dab of one pixel
    return state, view


@pytest.mark.usefixtures("blank_images")
@pytest.mark.parametrize(
    ("flip_h", "flip_v", "stored_row_col"),
    [
        (False, False, (7, 4)),
        (True, False, (7, 25)),  # column 30 - 1 - 4
        (False, True, (12, 4)),  # row 20 - 1 - 7
        (True, True, (12, 25)),
    ],
    ids=["unflipped", "horizontal", "vertical", "both"],
)
def test_a_dab_on_a_flipped_section_lands_at_the_unflipped_mask_index(
    qtbot, flip_h, flip_v, stored_row_col
):
    section = make_section("s0", flip_h=flip_h, flip_v=flip_v, work=(_W, _H))
    state, view = _prep_view(qtbot, section)

    view.canvas.canvas_clicked.emit(*_DAB)  # as the canvas reports a click

    stored = np.zeros((_H, _W), dtype=bool)
    stored[stored_row_col] = True
    np.testing.assert_array_equal(state.get_working("s0", "prep"), stored)  # what Save writes
    shown = np.zeros((_H, _W), dtype=bool)
    shown[7, 4] = True
    np.testing.assert_array_equal(view._mask_for_display(), shown)  # under the brush


@pytest.mark.usefixtures("blank_images")
def test_a_dab_off_the_image_paints_nothing_and_is_not_an_edit(qtbot):
    section = make_section("s0", work=(_W, _H))
    state, view = _prep_view(qtbot, section)

    view.canvas.canvas_clicked.emit(-5.0, 7.5)  # left of the image, beyond the brush

    assert state.get_working("s0", "prep") is None
    assert not state.is_dirty("s0", "prep")
