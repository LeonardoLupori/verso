"""QuantifyDialog: the options it hands to the run, and where grouping is offered."""

from __future__ import annotations

import pytest

from verso.engine.quantification import QuantifyOptions
from verso.gui.dialogs.quantify_dialog import QuantifyDialog


def _dialog(qtbot, kind: str = "intensity", **kwargs) -> QuantifyDialog:
    dlg = QuantifyDialog(kind, channel_names=["DAPI", "GFP", "Cy5"], **kwargs)
    qtbot.addWidget(dlg)
    return dlg


def test_grouping_is_offered_by_default(qtbot):
    dlg = _dialog(qtbot)
    assert dlg._cb_mid.isEnabled() and dlg._cb_coarse.isEnabled()


def test_grouping_is_disabled_with_the_reason(qtbot):
    dlg = _dialog(qtbot, grouping_unsupported_reason="why")
    for cb in (dlg._cb_mid, dlg._cb_coarse):
        assert not cb.isEnabled()
        assert cb.toolTip() == "why"


def test_untouched_dialog_gives_the_default_options(qtbot):
    """Every channel ticked means "all", which the engine spells None."""
    assert _dialog(qtbot).quant_options() == QuantifyOptions()


def test_deselecting_a_channel_narrows_the_channels(qtbot):
    dlg = _dialog(qtbot)
    dlg._channel_checks[1].setChecked(False)

    assert dlg.quant_options().channels == ["DAPI", "Cy5"]
    assert dlg.validate() is None


def test_no_channel_selected_is_refused(qtbot):
    dlg = _dialog(qtbot)
    for cb in dlg._channel_checks:
        cb.setChecked(False)

    assert dlg.validate() == "Select at least one channel to quantify."


def test_output_boxes_reach_the_options(qtbot):
    dlg = _dialog(qtbot)
    dlg._cb_coarse.setChecked(True)
    dlg._cb_per_slice.setChecked(True)
    dlg._cb_hemispheres.setChecked(True)

    options = dlg.quant_options()

    assert options.aggregate == ("coarse",)
    assert options.per_slice is True
    assert options.split_hemispheres is True

    dlg._cb_mid.setChecked(True)
    assert dlg.quant_options().aggregate == ("mid", "coarse")


def test_dots_quantify_no_channels_and_name_the_point_series(qtbot):
    dlg = _dialog(qtbot, "dots", annotation_titles=["cells", "fibres"])
    dlg._annotation_combo.setCurrentIndex(1)

    assert dlg.quant_options().channels is None  # dots have no channel list
    assert dlg.annotation() == "fibres"
    assert dlg.intensity_channels() is None  # dot intensity is off by default
    assert dlg.validate() is None


def test_dot_intensity_needs_a_channel_and_reports_the_ticked_ones(qtbot):
    dlg = _dialog(qtbot, "dots", annotation_titles=["cells"])
    dlg._dot_intensity_check.setChecked(True)
    assert dlg.validate() == "Select at least one channel for dot intensity, or turn it off."

    dlg._dot_channel_checks[2].setChecked(True)
    dlg._diameter_spin.setValue(7)

    assert dlg.validate() is None
    assert dlg.intensity_channels() == ["Cy5"]
    assert dlg.dot_diameter() == 7.0


@pytest.mark.parametrize("kind", ["area", "dots"])
def test_a_project_without_that_annotation_is_refused(qtbot, kind):
    dlg = _dialog(qtbot, kind, annotation_titles=[])

    assert dlg.validate() == "No annotation of this type exists in the project."
