"""A section without a plane is drawn, and saved, in the project's slicing orientation (#91)."""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QMessageBox

from fakes import make_project, make_section, small_atlas
from verso.engine.anchoring import infer_interpolation_axis
from verso.engine.model.project import ChannelSpec
from verso.gui import menus
from verso.gui.widgets.section_canvas_panel import SectionCanvasPanel

pytestmark = pytest.mark.usefixtures("blank_images")


def _slicing_axis(plane: list[float]) -> int:
    """The anchoring voxel axis ``plane`` is perpendicular to."""
    return infer_interpolation_axis([plane], default=-1)


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["ML", "AP", "DV"])
def test_the_panel_draws_a_section_without_a_plane_across_the_slicing_axis(qtbot, axis):
    panel = SectionCanvasPanel()
    qtbot.addWidget(panel)
    drawn: list[list[float]] = []
    panel.overlay_updated.connect(lambda plane, _w, _h: drawn.append(plane))
    panel.set_interpolation_axis(axis)
    panel.set_atlas(small_atlas())

    panel.load_section(make_section())

    assert _slicing_axis(drawn[-1]) == axis


@pytest.mark.parametrize("nudge", [True, False], ids=["nudged", "untouched"])
@pytest.mark.parametrize(("axis_name", "axis"), [("ML", 0), ("DV", 2)])
def test_a_section_without_a_plane_is_drawn_and_saved_across_the_slicing_axis(
    main_window, open_project, monkeypatch, axis_name, axis, nudge
):
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args, **_kwargs: None)
    drawn: list[list[float]] = []
    main_window._panel.overlay_updated.connect(lambda plane, _w, _h: drawn.append(plane))
    # s002 has no image size, so no proposals are seeded for the series.
    project = make_project(
        make_section("s001", 1, work=(100, 80)),
        make_section("s002", 2, work=(0, 0)),
        interpolation_axis=axis_name,
        channels=[ChannelSpec("c0")],
    )
    open_project(project)  # the atlas is already loaded, as for an earlier project
    main_window._switch_view(menus.VIEW_ALIGN)
    section = main_window._state.current_section
    assert not section.alignment.has_current_anchoring

    assert _slicing_axis(drawn[-1]) == axis
    fallback = list(drawn[-1])

    # A navigator nudge starts from the drawn plane; Save stores what is drawn.
    if nudge:
        main_window._align._navigator._cor._btn_right.click()
    shown = list(drawn[-1])  # before Save, which redraws the stored plane
    assert (shown != fallback) is nudge
    main_window._saves.on_save("align")
    assert section.alignment.is_registered
    assert section.alignment.stored_anchoring == shown
    assert _slicing_axis(shown) == axis
