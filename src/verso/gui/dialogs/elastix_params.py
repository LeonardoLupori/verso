"""Dialog for editing automatic (elastix) control-point parameters."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from verso.engine.model.elastix import ElastixParams
from verso.gui.utils import require

# Stored value -> what the user reads.
_SIMILARITY_LABELS = {
    "atlas+labels": "Template + region map",
    "atlas": "Template only",
    "labels": "Region map only",
}
_CONTRAST_LABELS = {"clahe": "CLAHE", "none": "None"}
# Registration-channel choices that are not a channel of the project.
_CHANNEL_MODES = ("auto", "mean")


def _um_spin_box(maximum: float, step: float, tooltip: str) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(0.0, maximum)
    box.setSingleStep(step)
    box.setDecimals(1)
    box.setSuffix(" µm")
    box.setToolTip(tooltip)
    return box


def _choice_box(labels: dict[str, str], tooltip: str) -> QComboBox:
    box = QComboBox()
    for value, label in labels.items():
        box.addItem(label, value)
    box.setToolTip(tooltip)
    return box


class ElastixParamsDialog(QDialog):
    """Edit the per-project :class:`ElastixParams` used for auto control points."""

    def __init__(
        self,
        params: ElastixParams | None = None,
        channel_names: Sequence[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        """Create the dialog.

        Args:
            params: The parameters to start from; the defaults when None.
            channel_names: The project's channel names, offered as registration
                channels.
            parent: Parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Automatic registration parameters")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # --- Similarity -------------------------------------------------
        similarity_box = QGroupBox("Similarity")
        similarity_form = QFormLayout(similarity_box)

        self._similarity = _choice_box(
            _SIMILARITY_LABELS,
            "What the section is matched to. The region map is the atlas annotation "
            "filled with the section's own median intensity in each region.",
        )
        similarity_form.addRow("Match to:", self._similarity)

        self._labels_weight = QDoubleSpinBox()
        self._labels_weight.setRange(0.0, 10.0)
        self._labels_weight.setSingleStep(0.1)
        self._labels_weight.setDecimals(2)
        self._labels_weight.setToolTip("Weight of the region map relative to the template.")
        similarity_form.addRow("Region-map weight:", self._labels_weight)

        self._contrast = _choice_box(
            _CONTRAST_LABELS,
            "CLAHE equalises the contrast of section and template, which makes the "
            "registration robust to uneven staining, debris and sparse markers.",
        )
        similarity_form.addRow("Contrast:", self._contrast)

        self._channel = QComboBox()
        self._channel.setEditable(True)
        self._channel.addItems([*_CHANNEL_MODES, *(name for name in channel_names if name)])
        self._channel.setToolTip(
            "Channel to register: auto (a nuclear stain such as DAPI by name, else the "
            "channel that best matches the atlas), mean (average of all channels), a "
            "channel name, or a channel number starting at 0."
        )
        similarity_form.addRow("Channel:", self._channel)

        layout.addWidget(similarity_box)

        # --- Deformation ------------------------------------------------
        deformation_box = QGroupBox("Deformation")
        deformation_form = QFormLayout(deformation_box)

        self._grid_spacing = _um_spin_box(
            10000.0, 50.0, "B-spline control-point spacing. Smaller = more local/flexible warp."
        )
        self._grid_spacing.setMinimum(50.0)
        deformation_form.addRow("Grid spacing:", self._grid_spacing)

        self._n_resolutions = QSpinBox()
        self._n_resolutions.setRange(1, 6)
        self._n_resolutions.setToolTip("Coarse-to-fine pyramid levels.")
        deformation_form.addRow("Resolutions:", self._n_resolutions)

        self._max_iterations = QSpinBox()
        self._max_iterations.setRange(5, 2000)
        self._max_iterations.setSingleStep(5)
        self._max_iterations.setToolTip("Optimizer iterations per resolution level.")
        deformation_form.addRow("Iterations per level:", self._max_iterations)

        self._max_step = QDoubleSpinBox()
        self._max_step.setRange(0.1, 20.0)
        self._max_step.setSingleStep(0.5)
        self._max_step.setDecimals(1)
        self._max_step.setToolTip("Maximum optimizer step length, in working-resolution pixels.")
        deformation_form.addRow("Maximum step length:", self._max_step)

        layout.addWidget(deformation_box)

        # --- Sampling ---------------------------------------------------
        sampling_box = QGroupBox("Sampling")
        sampling_form = QFormLayout(sampling_box)

        self._n_samples = QSpinBox()
        self._n_samples.setRange(128, 16384)
        self._n_samples.setSingleStep(128)
        self._n_samples.setToolTip("Random spatial samples per iteration.")
        sampling_form.addRow("Spatial samples:", self._n_samples)

        self._registration_um = _um_spin_box(
            200.0,
            0.5,
            "Pixel size the images are registered at, whatever the working resolution. "
            "Coarser than about 15 µm loses accuracy.",
        )
        self._registration_um.setMinimum(1.0)
        sampling_form.addRow("Registration pixel size:", self._registration_um)

        layout.addWidget(sampling_box)

        # --- Mask -------------------------------------------------------
        mask_box = QGroupBox("Tissue mask")
        mask_form = QFormLayout(mask_box)

        self._mask_dilation_register = _um_spin_box(
            5000.0,
            25.0,
            "Dilate the tissue mask by this radius before using it to gate the "
            "registration, so edge tissue still contributes.",
        )
        mask_form.addRow("Registration dilation:", self._mask_dilation_register)

        self._mask_dilation_cp = _um_spin_box(
            5000.0,
            25.0,
            "Dilate the tissue mask by this (larger) radius to decide where new "
            "control points may be created.",
        )
        mask_form.addRow("Control-point dilation:", self._mask_dilation_cp)

        layout.addWidget(mask_box)

        # --- Manual control points ---------------------------------------
        manual_box = QGroupBox("Manual control points")
        manual_form = QFormLayout(manual_box)

        self._manual_points_weight = QDoubleSpinBox()
        self._manual_points_weight.setRange(0.0, 5.0)
        self._manual_points_weight.setSingleStep(0.1)
        self._manual_points_weight.setDecimals(2)
        self._manual_points_weight.setToolTip(
            "How strongly the registration is pulled toward your manual points, "
            "relative to the images. 0 = not at all: the manual points then only keep "
            "automatic points away, and the rest of the section does not change "
            "between runs."
        )
        manual_form.addRow("Pull toward manual points:", self._manual_points_weight)

        self._exclusion_radius = _um_spin_box(
            5000.0, 50.0, "No automatic point is created this close to a manual point."
        )
        manual_form.addRow("Exclusion radius:", self._exclusion_radius)

        self._fold_guard = QCheckBox("Remove automatic points that would fold the warp")
        manual_form.addRow(self._fold_guard)

        layout.addWidget(manual_box)
        layout.addStretch()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        require(buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)).clicked.connect(
            self._restore_defaults
        )
        layout.addWidget(buttons)

        self._set_values(params or ElastixParams())

    def _set_values(self, params: ElastixParams) -> None:
        """Populate all widgets from ``params``."""
        self._similarity.setCurrentIndex(self._similarity.findData(params.similarity))
        self._labels_weight.setValue(params.labels_weight)
        self._contrast.setCurrentIndex(self._contrast.findData(params.contrast))
        self._channel.setCurrentText(str(params.registration_channel))
        self._grid_spacing.setValue(params.grid_spacing_um)
        self._n_resolutions.setValue(params.n_resolutions)
        self._max_iterations.setValue(params.max_iterations)
        self._max_step.setValue(params.max_step)
        self._n_samples.setValue(params.n_samples)
        self._registration_um.setValue(params.registration_um)
        self._mask_dilation_register.setValue(params.mask_dilation_register_um)
        self._mask_dilation_cp.setValue(params.mask_dilation_cp_um)
        self._manual_points_weight.setValue(params.manual_points_weight)
        self._exclusion_radius.setValue(params.exclusion_radius_um)
        self._fold_guard.setChecked(params.fold_guard)

    def _restore_defaults(self) -> None:
        """Reset all fields to the built-in :class:`ElastixParams` defaults."""
        self._set_values(ElastixParams())

    def _registration_channel(self) -> str | int:
        """The channel field: a whole number is a channel index, anything else text."""
        text = self._channel.currentText().strip()
        if text.isdecimal():
            return int(text)
        return text or "auto"

    def get_params(self) -> ElastixParams:
        return ElastixParams(
            similarity=self._similarity.currentData(),
            labels_weight=self._labels_weight.value(),
            contrast=self._contrast.currentData(),
            registration_channel=self._registration_channel(),
            registration_um=self._registration_um.value(),
            grid_spacing_um=self._grid_spacing.value(),
            n_resolutions=self._n_resolutions.value(),
            max_iterations=self._max_iterations.value(),
            max_step=self._max_step.value(),
            n_samples=self._n_samples.value(),
            mask_dilation_register_um=self._mask_dilation_register.value(),
            mask_dilation_cp_um=self._mask_dilation_cp.value(),
            manual_points_weight=self._manual_points_weight.value(),
            exclusion_radius_um=self._exclusion_radius.value(),
            fold_guard=self._fold_guard.isChecked(),
        )
