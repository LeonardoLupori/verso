"""A section without a plane is drawn, and saved, in the project's slicing orientation (#91)."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from fakes import fake_atlas, make_section
from verso.engine.anchoring import infer_interpolation_axis
from verso.engine.io import image_io
from verso.engine.model.project import AtlasRef, ChannelSpec, Project
from verso.gui import menus
from verso.gui.widgets.section_canvas_panel import SectionCanvasPanel

_SHAPE = (40, 30, 20)  # (AP, DV, LR)


def _atlas():
    """A fake atlas with one coloured region, so the overlay really renders."""
    atlas = fake_atlas(
        np.ones(_SHAPE, np.int32),
        reference=np.full(_SHAPE, 100, np.uint8),
        color_dict={1: (200, 50, 50)},
    )
    atlas.atlas_name = "allen_mouse_25um"
    atlas.resolution_um = 25.0
    return atlas


def _slicing_axis(plane: list[float]) -> int:
    """The anchoring voxel axis ``plane`` is perpendicular to."""
    return infer_interpolation_axis([plane], default=-1)


@pytest.fixture(autouse=True)
def _working_image(monkeypatch):
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((80, 100, 3), np.uint8)
    )


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["ML", "AP", "DV"])
def test_the_panel_draws_a_section_without_a_plane_across_the_slicing_axis(qtbot, axis):
    panel = SectionCanvasPanel()
    qtbot.addWidget(panel)
    drawn: list[list[float]] = []
    panel.overlay_updated.connect(lambda plane, _w, _h: drawn.append(plane))
    panel.set_interpolation_axis(axis)
    panel.set_atlas(_atlas())

    panel.load_section(make_section())

    assert _slicing_axis(drawn[-1]) == axis


@pytest.mark.parametrize("nudge", [True, False], ids=["nudged", "untouched"])
@pytest.mark.parametrize(("axis_name", "axis"), [("ML", 0), ("DV", 2)])
def test_a_section_without_a_plane_is_drawn_and_saved_across_the_slicing_axis(
    main_window, monkeypatch, axis_name, axis, nudge
):
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args, **_kwargs: None)
    main_window._state._atlas = _atlas()  # already loaded, as for an earlier project
    drawn: list[list[float]] = []
    main_window._panel.overlay_updated.connect(lambda plane, _w, _h: drawn.append(plane))
    # s002 has no image size, so no proposals are seeded for the series.
    project = Project(
        name="p",
        atlas=AtlasRef(name="allen_mouse_25um"),
        interpolation_axis=axis_name,
        channels=[ChannelSpec("c0")],
        sections=[make_section("s001", 1, work=(100, 80)), make_section("s002", 2)],
    )
    main_window._state.load_project(project)
    main_window._switch_view(menus.VIEW_ALIGN)
    section = main_window._state.current_section
    assert not section.alignment.has_current_anchoring

    assert _slicing_axis(drawn[-1]) == axis

    # A navigator nudge starts from the drawn plane; Save stores what is drawn.
    if nudge:
        main_window._align._navigator._cor._btn_right.click()
    shown = list(drawn[-1])  # before Save, which redraws the stored plane
    main_window._saves.on_save("align")
    assert section.alignment.is_registered
    assert section.alignment.stored_anchoring == shown
    assert _slicing_axis(shown) == axis
