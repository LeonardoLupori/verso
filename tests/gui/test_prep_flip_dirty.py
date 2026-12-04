"""Prep's dirty flag tracks the flips against the baseline, it doesn't latch.

Toggling a flip twice puts the image back in its last-saved orientation, so the
slice has nothing left to save and its filmstrip dot must go back to the saved
colour instead of staying yellow.

A flip is toggled as the window does it: set the flag on the section, then call
``PrepView.mark_flip_changed``.
"""

from __future__ import annotations

import numpy as np
import pytest

from fakes import make_section
from verso.engine.io import image_io
from verso.engine.model.project import AtlasRef, Project, Section
from verso.gui.state import AppState
from verso.gui.views.prep_view import PrepView


@pytest.fixture
def prep(qtbot, monkeypatch) -> tuple[PrepView, AppState, Section]:
    """A real PrepView showing one saved, unflipped section."""
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((8, 10, 1), np.uint8)
    )
    section = make_section("s0", 0, original_path="s0.png")
    state = AppState()
    state.load_project(
        Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[section])
    )
    view = PrepView(state)
    qtbot.addWidget(view)
    view.load_section(section)  # stashes the last-saved Preprocessing as the baseline
    return view, state, section


def test_flipping_back_clears_the_dirty_flag(prep):
    view, state, section = prep

    section.preprocessing.flip_horizontal = True
    view.mark_flip_changed()
    assert state.is_dirty(section.id, "prep") is True

    section.preprocessing.flip_horizontal = False
    view.mark_flip_changed()
    assert state.is_dirty(section.id, "prep") is False


def test_flipping_back_stays_dirty_while_a_mask_edit_is_pending(prep):
    """The two prep sub-edits are one dirty flag — an unsaved mask still counts."""
    view, state, section = prep

    view.clear_mask()  # a mask edit, parked as the working payload
    section.preprocessing.flip_vertical = True
    view.mark_flip_changed()
    section.preprocessing.flip_vertical = False
    view.mark_flip_changed()

    assert state.is_dirty(section.id, "prep") is True


def test_flip_with_no_baseline_is_dirty(prep):
    """Before a baseline is stashed there is nothing to compare to — treat the
    flip as an edit rather than silently dropping it."""
    view, state, section = prep
    state.pop_baseline(section.id, "prep")

    section.preprocessing.flip_horizontal = True
    view.mark_flip_changed()

    assert state.is_dirty(section.id, "prep") is True


def test_second_flip_axis_keeps_it_dirty(prep):
    """H then V is not a revert — both differ from the baseline."""
    view, state, section = prep

    section.preprocessing.flip_horizontal = True
    view.mark_flip_changed()
    section.preprocessing.flip_vertical = True
    view.mark_flip_changed()

    assert state.is_dirty(section.id, "prep") is True


def test_a_saved_flip_is_the_new_baseline(prep):
    """After Save the flipped orientation is the saved one: flipping back is the edit."""
    view, state, section = prep
    section.preprocessing.flip_horizontal = True
    view.mark_flip_changed()
    assert view.save() is True
    assert state.is_dirty(section.id, "prep") is False

    section.preprocessing.flip_horizontal = False
    view.mark_flip_changed()

    assert state.is_dirty(section.id, "prep") is True
