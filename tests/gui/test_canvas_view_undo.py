"""The draft flow every canvas view shares: undo, and the "Local changes" bar.

Per ``CLAUDE.md`` ("Save policy") and ``.claude/ui-design.md`` (SaveBarBox):

* **Save** commits the current slice/view only;
* **Clear edits** goes back to the last saved version (or to the default if the
  slice was never saved) and does not touch the disk;
* **Reset** wipes saved and unsaved changes back to the default;
* undo is a short per-view history that ends at a save, revert, reset or slice change.

Run on a real :class:`PrepView` (the flow lives in ``BaseCanvasView``; Warp's
side of it is in ``test_warp_view_editing.py``), a real ``SaveBarBox`` and a
real ``SaveController``. Only the window is a stand-in: a MainWindow costs
about 0.4 s per test, and all the controller needs from it are three callbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import CORONAL_25UM, make_project, make_section
from verso.engine.drafts import slice_mask_path_for
from verso.engine.model.project import Preprocessing, Section
from verso.engine.preprocessing import load_mask
from verso.gui.controllers.save_controller import SaveController
from verso.gui.state import AppState
from verso.gui.views.prep_view import PrepView
from verso.gui.widgets.properties.sections.save_bar import SaveBarBox

_W, _H = 30, 20  # working image size
_SHAPE = (_H, _W)  # working image as an array


@dataclass
class _Rig:
    view: PrepView
    state: AppState
    bar: SaveBarBox
    saves: SaveController
    s0: Section
    s1: Section
    window_calls: list[str] = field(default_factory=list)

    def buttons(self) -> tuple[bool, bool, bool]:
        """Enabled state of ``(Save, Clear edits, Reset)``."""
        bar = self.bar
        return bar._save_btn.isEnabled(), bar._revert_btn.isEnabled(), bar._reset_btn.isEnabled()

    def mask(self) -> np.ndarray:
        """The mask the view shows."""
        assert self.view._current_mask is not None
        return self.view._current_mask

    def dirty(self, section: Section | None = None) -> bool:
        return self.state.is_dirty((section or self.s0).id, "prep")


@pytest.fixture
def rig(qtbot, tmp_path: Path, blank_images) -> _Rig:
    """Prep showing ``s0`` of a two-section project, wired to its save bar as the window does."""
    thumbs = tmp_path / "thumbnails"
    s0 = make_section(
        "s0", 0, thumbnail_path=str(thumbs / "s0.ome.tif"), plane=CORONAL_25UM, work=(_W, _H)
    )
    s1 = make_section("s1", 1, thumbnail_path=str(thumbs / "s1.ome.tif"), work=(_W, _H))
    state = AppState()
    state.load_project(make_project(s0, s1))
    view = PrepView(state)
    bar = SaveBarBox()
    qtbot.addWidget(view)
    qtbot.addWidget(bar)

    calls: list[str] = []

    def window_callback(name: str):
        def callback() -> None:
            calls.append(name)
            saves.refresh_all()  # part of what the window's dependent-UI refresh does

        return callback

    window = SimpleNamespace(
        _state=state,
        after_view_save=window_callback("save"),
        after_view_revert=window_callback("revert"),
        after_view_clear=window_callback("clear"),
    )
    saves = SaveController(window)
    saves.register("prep", view, bar)
    bar.save_requested.connect(lambda: saves.on_save("prep"))
    bar.revert_requested.connect(lambda: saves.on_revert("prep"))
    bar.reset_requested.connect(lambda: saves.on_clear("prep"))

    view.load_section(s0)
    saves.refresh_all()
    return _Rig(view, state, bar, saves, s0, s1, calls)


def _paint(view: PrepView, x: float = 5.0, y: float = 5.0) -> None:
    """One small brush dab at ``(x, y)``, through the canvas as a click arrives."""
    view.set_draw_mode("brush")
    view.set_brush_size(2)
    view.canvas.canvas_clicked.emit(x, y)


def _flip(rig: _Rig) -> None:
    """Toggle the horizontal flip. The window writes it at once; the view takes no part."""
    rig.s0.preprocessing.flip_horizontal = not rig.s0.preprocessing.flip_horizontal
    rig.saves.refresh_all()


def _saved_mask(section: Section) -> np.ndarray:
    return load_mask(slice_mask_path_for(section), _SHAPE)


# ---------------------------------------------------------------------------
# The bar follows the current slice's unsaved edits
# ---------------------------------------------------------------------------


def test_an_edit_offers_save_clear_edits_and_reset(rig):
    assert rig.buttons() == (False, False, False)  # idle for an untouched slice

    _paint(rig.view)

    assert rig.mask().any()
    assert rig.buttons() == (True, True, True)


def test_edits_elsewhere_do_not_light_this_bar(rig):
    rig.state.mark_dirty("s1", "prep")  # another slice
    rig.state.mark_dirty("s0", "warp")  # another view's step of this slice

    assert rig.buttons() == (False, False, False)


def test_the_bar_follows_the_slice_being_shown(rig):
    _paint(rig.view)

    rig.state.set_section(1)
    rig.view.load_section(rig.s1)
    rig.saves.refresh_all()  # the window does this on every slice change
    assert rig.buttons() == (False, False, False)

    rig.state.set_section(0)
    rig.view.load_section(rig.s0)
    rig.saves.refresh_all()
    assert rig.buttons() == (True, True, True)
    assert rig.mask().any()  # the unsaved mask came back with the slice


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def test_save_writes_this_slices_mask_and_leaves_other_slices_drafts(rig):
    _paint(rig.view)
    painted = rig.mask().copy()
    other_draft = np.ones(_SHAPE, dtype=bool)
    rig.state.set_working("s1", "prep", other_draft)
    rig.state.mark_dirty("s1", "prep")

    rig.bar._save_btn.click()

    assert rig.window_calls == ["save"]
    np.testing.assert_array_equal(_saved_mask(rig.s0), painted)
    assert rig.s0.preprocessing.slice_mask_path == str(slice_mask_path_for(rig.s0))
    assert not rig.dirty()
    assert rig.state.get_working("s0", "prep") is None
    # Only the current slice was saved.
    assert rig.dirty(rig.s1)
    assert rig.state.get_working("s1", "prep") is other_draft
    assert not slice_mask_path_for(rig.s1).exists()
    # Nothing left to save or revert; the saved mask can be reset.
    assert rig.buttons() == (False, False, True)


def test_save_with_nothing_to_save_reports_nothing_saved(rig):
    rig.saves.on_save("prep")

    assert rig.window_calls == []  # so the window does not write the project
    assert rig.s0.preprocessing == Preprocessing()


# ---------------------------------------------------------------------------
# Clear edits
# ---------------------------------------------------------------------------


def test_clear_edits_goes_back_to_the_last_save_without_touching_the_disk(rig):
    _paint(rig.view)
    rig.bar._save_btn.click()
    saved = rig.mask().copy()
    on_disk = slice_mask_path_for(rig.s0).read_bytes()
    _paint(rig.view, 20.0, 12.0)
    _flip(rig)
    assert not np.array_equal(rig.mask(), saved)

    rig.bar._revert_btn.click()

    assert rig.window_calls == ["save", "revert"]
    np.testing.assert_array_equal(rig.mask(), saved)
    assert rig.s0.preprocessing.flip_horizontal is True  # a flip is not an unsaved edit
    assert rig.state.get_working("s0", "prep") is None
    assert not rig.dirty()
    assert slice_mask_path_for(rig.s0).read_bytes() == on_disk
    assert rig.buttons() == (False, False, True)


def test_clear_edits_on_a_never_saved_slice_goes_back_to_the_default(rig, tmp_path):
    _paint(rig.view)

    rig.bar._revert_btn.click()

    assert not rig.mask().any()
    assert rig.s0.preprocessing == Preprocessing()
    assert not rig.dirty()
    assert not (tmp_path / "masks").exists()
    assert rig.buttons() == (False, False, False)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("saved_first", [True, False], ids=["saved and unsaved", "unsaved only"])
def test_reset_wipes_saved_and_unsaved_changes(rig, saved_first):
    _paint(rig.view)
    if saved_first:
        rig.bar._save_btn.click()
        _paint(rig.view, 20.0, 12.0)  # unsaved, on top of the saved mask
    assert rig.buttons() == (True, True, True)

    rig.bar._reset_btn.click()

    assert rig.window_calls == (["save", "clear"] if saved_first else ["clear"])
    assert not slice_mask_path_for(rig.s0).exists()
    assert rig.s0.preprocessing == Preprocessing()
    assert not rig.mask().any()
    assert rig.state.get_working("s0", "prep") is None
    assert not rig.dirty()
    assert rig.buttons() == (False, False, False)
    # Nothing saved is left for Clear edits to bring back.
    rig.view.revert()
    assert not rig.mask().any()


def test_reset_deletes_the_mask_and_keeps_the_flip_and_the_alignment_made_on_it(rig):
    """Only the flip buttons remove a flip, and they warn first."""
    _flip(rig)
    _paint(rig.view)
    rig.bar._save_btn.click()

    rig.bar._reset_btn.click()

    assert rig.s0.preprocessing == Preprocessing(flip_horizontal=True)
    assert not slice_mask_path_for(rig.s0).exists()
    assert rig.s0.alignment.is_registered


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


def test_undo_back_to_the_saved_mask_leaves_nothing_to_save(rig):
    _paint(rig.view)
    rig.bar._save_btn.click()
    saved = rig.mask().copy()
    rig.view.clear_mask()
    assert rig.dirty() and not rig.mask().any()

    rig.view.undo()

    np.testing.assert_array_equal(rig.mask(), saved)
    assert not rig.dirty()
    assert rig.state.get_working("s0", "prep") is None
    assert rig.buttons() == (False, False, True)


def test_undo_of_the_later_edit_keeps_the_earlier_one_unsaved(rig):
    _paint(rig.view)
    first = rig.mask().copy()
    _paint(rig.view, 20.0, 12.0)

    rig.view.undo()

    np.testing.assert_array_equal(rig.mask(), first)
    assert rig.dirty()
    np.testing.assert_array_equal(rig.state.get_working("s0", "prep"), first)


def test_undo_history_holds_the_last_ten_edits(rig):
    rig.view.undo()  # no history yet: does nothing
    assert not rig.mask().any() and not rig.dirty()

    masks = []
    for i in range(12):
        _paint(rig.view, 2.0 + 2 * i, 5.0)
        masks.append(rig.mask().copy())

    for _ in range(12):  # two more than the history holds
        rig.view.undo()

    np.testing.assert_array_equal(rig.mask(), masks[1])
    assert rig.dirty()


@pytest.mark.parametrize("ending", ["save", "revert", "clear"])
def test_undo_does_not_reach_back_past_a_save_revert_or_reset(rig, ending):
    _paint(rig.view)
    _paint(rig.view, 20.0, 12.0)  # so the history holds a painted mask
    getattr(rig.view, ending)()
    after = rig.mask().copy()

    rig.view.undo()

    np.testing.assert_array_equal(rig.mask(), after)
    assert not rig.dirty()


def test_undo_does_not_carry_over_to_another_slice(rig):
    _paint(rig.view)
    _paint(rig.view, 20.0, 12.0)  # so the history holds a painted mask
    draft = rig.mask().copy()

    rig.view.load_section(rig.s1)
    rig.view.undo()

    assert not rig.mask().any()  # s1 untouched
    np.testing.assert_array_equal(rig.state.get_working("s0", "prep"), draft)  # s0's draft kept
    assert rig.dirty(rig.s0)


# ---------------------------------------------------------------------------
# Coming back to Prep (the window calls reload_mask on every return)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["draft parked", "saved mask deleted"])
def test_reload_mask_takes_what_changed_while_prep_was_hidden(rig, change):
    """Batch auto-detect parks a draft; Clear all slice masks deletes the file (issue #151)."""
    _paint(rig.view)
    rig.bar._save_btn.click()
    if change == "draft parked":
        expected = np.ones(_SHAPE, bool)
        rig.state.set_working("s0", "prep", expected)
        rig.state.mark_dirty("s0", "prep")
    else:
        expected = np.zeros(_SHAPE, bool)
        slice_mask_path_for(rig.s0).unlink()
        rig.s0.preprocessing.slice_mask_path = None

    rig.view.reload_mask()

    np.testing.assert_array_equal(rig.mask(), expected)
    # An edit and its undo come back to that mask, not to the one from before.
    _paint(rig.view, 20.0, 12.0)
    rig.view.undo()
    rig.view.undo()  # the history from before is gone
    np.testing.assert_array_equal(rig.mask(), expected)
    assert rig.dirty() == (change == "draft parked")
