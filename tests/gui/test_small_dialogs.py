"""The small dialogs: what each shows and the values it hands back.

The dialogs that run themselves (``show_*``, ``confirm_*``) are answered by the
``answer`` fixture in place of a user.
"""

from __future__ import annotations

import pytest
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
)

from verso import __version__
from verso.engine.export_rules import ExportRules, Step
from verso.engine.io.export_images import ExportOptions
from verso.engine.io.export_stack import ExportStackOptions
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import ChannelSpec
from verso.gui.dialogs.about import show_about_dialog
from verso.gui.dialogs.annotation_csv import AnnotationCsvDialog
from verso.gui.dialogs.brightness import BrightnessDialog
from verso.gui.dialogs.elastix_params import ElastixParamsDialog
from verso.gui.dialogs.export_images import ExportImagesDialog
from verso.gui.dialogs.export_rules import RulesSummary
from verso.gui.dialogs.export_stack import ExportStackDialog
from verso.gui.dialogs.flip_warning import confirm_flip_deletes_alignment
from verso.gui.dialogs.info import show_info_dialog


@pytest.fixture
def answer(monkeypatch):
    """Answer the next ``QDialog.exec()``: ``answer(code, act)`` runs ``act(dialog)`` first."""

    def _answer(code: QDialog.DialogCode, act=lambda dialog: None) -> None:
        def _exec(dialog: QDialog) -> int:
            act(dialog)
            return code.value

        monkeypatch.setattr(QDialog, "exec", _exec)

    return _answer


def _texts(dialog: QDialog) -> str:
    return "\n".join(label.text() for label in dialog.findChildren(QLabel))


# ---------------------------------------------------------------------------
# Export images with atlas overlay
# ---------------------------------------------------------------------------


def test_untouched_export_images_dialog_gives_the_default_options(qtbot):
    dlg = ExportImagesDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)

    assert dlg.options() == ExportOptions()
    assert not dlg.export_all()  # a selection is exported by default


@pytest.mark.parametrize("dialog_class", [ExportImagesDialog, ExportStackDialog])
def test_no_selection_exports_all_sections(qtbot, dialog_class):
    dlg = dialog_class(n_selected=0, n_total=5)
    qtbot.addWidget(dlg)

    assert dlg.export_all()
    assert not dlg._radio_selected.isEnabled()


def test_export_images_widgets_reach_the_options(qtbot, monkeypatch):
    dlg = ExportImagesDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_: QColor(10, 20, 30))

    dlg._radio_all.setChecked(True)
    dlg._radio_separate.setChecked(True)
    dlg._color_button.click()
    dlg._opacity_slider.setValue(50)
    dlg._thickness_spin.setValue(3)
    dlg._smoothing_slider.setValue(0)
    dlg._scale_spin.setValue(2.0)

    assert dlg.export_all()
    assert dlg.options() == ExportOptions(
        burn_overlay=False,
        overlay_color=(10, 20, 30),
        overlay_opacity=0.5,
        scale=2.0,
        smoothing=0.0,
        outline_thickness=3,
    )
    assert (dlg._opacity_value.text(), dlg._smoothing_value.text()) == ("50%", "0")


def test_a_cancelled_color_pick_keeps_the_color(qtbot, monkeypatch):
    dlg = ExportImagesDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_: QColor())  # invalid = cancelled

    dlg._color_button.click()

    assert dlg.options().overlay_color == (255, 255, 255)


def test_filled_regions_disable_the_outline_only_controls(qtbot):
    dlg = ExportImagesDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)

    dlg._radio_filled.setChecked(True)

    assert dlg.options().overlay_style == "filled"
    assert not dlg._color_button.isEnabled()
    assert not dlg._thickness_spin.isEnabled()


# ---------------------------------------------------------------------------
# Export aligned section stack
# ---------------------------------------------------------------------------


def test_untouched_export_stack_dialog_gives_the_default_options(qtbot):
    dlg = ExportStackDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)

    assert dlg.options() == ExportStackOptions()
    assert not dlg.export_all()


def test_export_stack_widgets_reach_the_options(qtbot):
    dlg = ExportStackDialog(n_selected=2, n_total=5)
    qtbot.addWidget(dlg)

    dlg._radio_bg_white.setChecked(True)
    dlg._merge_check.setChecked(True)
    dlg._scale_spin.setValue(2.0)

    assert dlg.options() == ExportStackOptions(
        scale=2.0, background="white", merge_by_slice_index=True
    )


def test_a_background_colour_brings_the_mask_rule_into_the_summary(qtbot):
    """The slice mask matters to a stack only when it is used to paint the background."""
    summary = RulesSummary(ExportRules(), {Step.ALIGNMENT, Step.CONTROL_POINTS}, lambda: None)
    dlg = ExportStackDialog(n_selected=2, n_total=5, rules_summary=summary)
    qtbot.addWidget(dlg)
    assert Step.MASK not in summary._uses

    dlg._radio_bg_black.setChecked(True)

    assert dlg.options().background == "black"
    assert Step.MASK in summary._uses


# ---------------------------------------------------------------------------
# Automatic registration parameters
# ---------------------------------------------------------------------------


def test_elastix_dialog_starts_from_the_defaults(qtbot):
    dlg = ElastixParamsDialog()
    qtbot.addWidget(dlg)

    assert dlg.get_params() == ElastixParams()


def test_elastix_dialog_round_trips_params_and_restores_defaults(qtbot):
    params = ElastixParams(
        similarity="labels",
        labels_weight=0.5,
        contrast="none",
        registration_channel="GFP",
        registration_um=20.0,
        grid_spacing_um=900.0,
        n_resolutions=3,
        max_iterations=500,
        max_step=1.5,
        n_samples=4096,
        mask_dilation_register_um=100.0,
        mask_dilation_cp_um=200.0,
        manual_points_weight=0.0,
        exclusion_radius_um=250.0,
        fold_guard=False,
    )
    dlg = ElastixParamsDialog(params, channel_names=["DAPI", "GFP"])
    qtbot.addWidget(dlg)
    assert dlg.get_params() == params

    buttons = dlg.findChild(QDialogButtonBox)
    buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()

    assert dlg.get_params() == ElastixParams()


@pytest.mark.parametrize(
    ("typed", "expected"),
    [("1", 1), (" DAPI ", "DAPI"), ("mean", "mean"), ("", "auto")],
    ids=["a number is a channel index", "a name", "a mode", "empty is automatic"],
)
def test_elastix_dialog_reads_the_registration_channel(qtbot, typed, expected):
    dlg = ElastixParamsDialog(channel_names=["DAPI", "GFP"])
    qtbot.addWidget(dlg)
    (channel,) = [box for box in dlg.findChildren(QComboBox) if box.isEditable()]
    assert [channel.itemText(i) for i in range(channel.count())] == ["auto", "mean", "DAPI", "GFP"]

    channel.setCurrentText(typed)

    assert dlg.get_params().registration_channel == expected


# ---------------------------------------------------------------------------
# Import points from CSV
# ---------------------------------------------------------------------------


def test_csv_dialog_preselects_the_guessed_columns(qtbot):
    dlg = AnnotationCsvDialog(["file", "col", "row"], {"x": "col", "y": "row", "image": "file"})
    qtbot.addWidget(dlg)

    assert dlg.result_columns() == ("col", "row", "file")


def test_csv_dialog_without_a_guess_uses_the_current_section(qtbot):
    """An unknown guess is ignored; no image column means the open section."""
    dlg = AnnotationCsvDialog(["a", "b"], {"x": None, "y": "missing", "image": None})
    qtbot.addWidget(dlg)

    assert dlg.result_columns() == ("a", "a", None)


# ---------------------------------------------------------------------------
# Channel settings
# ---------------------------------------------------------------------------


def test_brightness_dialog_forwards_its_controls_signals(qtbot):
    dlg = BrightnessDialog()
    qtbot.addWidget(dlg)
    dlg.set_channels([ChannelSpec(name="DAPI")])

    with qtbot.waitSignal(dlg.channels_changed) as changed:
        dlg._controls.channels_changed.emit(["changed"])
    with qtbot.waitSignal(dlg.channels_committed) as committed:
        dlg._controls.channels_committed.emit(["committed"])

    assert changed.args == [["changed"]]
    assert committed.args == [["committed"]]
    assert not dlg.isModal()


# ---------------------------------------------------------------------------
# Dialogs that run themselves
# ---------------------------------------------------------------------------


def test_about_dialog_shows_the_version_and_credits(qtbot, answer):
    shown: list[str] = []
    answer(QDialog.DialogCode.Accepted, lambda dialog: shown.append(_texts(dialog)))

    show_about_dialog(None)

    assert f"v{__version__}" in shown[0]
    assert "QuickNII" in shown[0] and "BrainGlobe" in shown[0]


def test_info_dialog_lists_its_rows(qtbot, answer):
    shown: list[str] = []
    answer(QDialog.DialogCode.Accepted, lambda dialog: shown.append(_texts(dialog)))

    show_info_dialog(None, "Atlas", [("Name", "allen_mouse_25um"), ("Voxel", "25 µm")])

    assert shown[0].split("\n") == ["Atlas", "Name:", "allen_mouse_25um", "Voxel:", "25 µm"]


@pytest.mark.parametrize(
    ("code", "tick", "expected"),
    [
        (QDialog.DialogCode.Accepted, True, (True, True)),
        (QDialog.DialogCode.Accepted, False, (True, False)),
        (QDialog.DialogCode.Rejected, False, (False, False)),
    ],
)
def test_flip_warning_reports_the_answer_and_the_checkbox(qtbot, answer, code, tick, expected):
    answer(code, lambda dialog: dialog.findChild(QCheckBox).setChecked(tick))

    assert confirm_flip_deletes_alignment(None) == expected
