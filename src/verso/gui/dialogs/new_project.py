"""New Project dialog.

Collects:
  - Project name
  - Project file path
  - Atlas selection
  - One or more section image files (TIFF / PNG / JPEG)

On accept, call result() to get the configured Project object.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from verso.engine import constants
from verso.engine.cancel import CancelCallback
from verso.engine.io.image_io import SUPPORTED_IMAGE_EXTENSIONS, enumerate_scenes
from verso.engine.io.project_metadata import AtlasUnavailableError
from verso.engine.model.project import SLICING_ORIENTATION_TO_AXIS, Project, Section
from verso.engine.project_setup import (
    ProgressCallback,
    create_project,
    folder_is_free,
    generate_working_copies,
    project_paths,
    seed_slice_indices,
)
from verso.engine.sections import ImageNameConflictError, natural_name_key, unique_new_images
from verso.engine.settings import DIR_IMAGES, DIR_PROJECT
from verso.gui import file_dialogs
from verso.gui.jobs import BackgroundJob, FunctionWorker
from verso.gui.utils import require, warn_images_not_added

_log = logging.getLogger(__name__)

_IMAGE_FILTER = (
    "Images (" + " ".join(f"*{ext}" for ext in SUPPORTED_IMAGE_EXTENSIONS) + ");;All files (*)"
)

# Columns of the section-image preview table.
_FILE_COL = 0
_IDX_COL = 1

# Table styling mirrored from OverviewView so the two tables read as a family:
# flat, gridline-free rows, a quiet uppercase header with a soft accent rule.
# Cell padding is trimmed (vs. the overview's 6px 10px) because this dialog
# table has far less horizontal room to spend.
_TABLE_STYLE = """
QTableWidget {
    background: #1e1e1e;
    alternate-background-color: #242424;
    gridline-color: transparent;
    border: 1px solid #383838;
    border-radius: 8px;
    color: #d6d6d6;
    font-size: 12px;
    outline: none;
}
QTableWidget::item {
    padding: 4px 8px;
    border: none;
}
QTableWidget::item:selected {
    background: #1e5a8a;
    color: #ffffff;
}
QHeaderView::section {
    background: #262626;
    color: #9aa0a6;
    padding: 7px 8px;
    border: none;
    border-bottom: 2px solid #1e5a8a;
    font-size: 11px;
    font-weight: 600;
}
QTableCornerButton::section {
    background: #262626;
    border: none;
}
"""


class _SliceIndexDelegate(QStyledItemDelegate):
    """Renders the slice-index cells as a subtle, editable input chip.

    Matches the affordance used in OverviewView: a faint rounded outline at
    rest that fills and brightens on hover, hinting the value can be edited
    without drawing the eye. Selected rows defer to the default highlight.
    The chip inset is a touch tighter than the overview's to suit this
    dialog's shorter rows.
    """

    _BORDER = QColor("#3f3f3f")
    _BORDER_HOVER = QColor("#3a6d99")
    _FILL_HOVER = QColor("#27414f")
    _TEXT = QColor("#d6d6d6")
    _TEXT_HOVER = QColor("#9fd0f2")

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        super().paint(painter, option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            return

        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        chip = QRectF(option.rect).adjusted(5, 4, -5, -4)
        painter.setPen(QPen(self._BORDER_HOVER if hovered else self._BORDER, 1))
        painter.setBrush(self._FILL_HOVER if hovered else Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(chip, 5, 5)

        painter.setPen(self._TEXT_HOVER if hovered else self._TEXT)
        painter.drawText(option.rect, Qt.AlignmentFlag.AlignCenter, index.data() or "")
        painter.restore()


def show_creation_error(parent: QWidget, title: str, exc: Exception) -> None:
    """Explain why :func:`create_project` (or its QuickNII variant) failed.

    The worker that ran the creation has already logged it with its traceback.
    """
    if isinstance(exc, AtlasUnavailableError):
        QMessageBox.critical(
            parent,
            "Atlas download failed",
            "Could not download the reference atlas. An internet connection is "
            f"required the first time an atlas is used.\n\nDetails: {exc}",
        )
        return
    QMessageBox.critical(parent, title, f"Failed to create the project.\n\nDetails: {exc}")


class ProjectPlaceDialog(QDialog):
    """A dialog that asks where a new project folder goes: a name and a location.

    Subclasses add the two rows to their form with :meth:`_add_place_rows` and
    read the answer with :meth:`_chosen_place`.
    """

    def _add_place_rows(self, form: QFormLayout, name: str) -> None:
        """Add the Name and Location rows, and the preview of the folder they give."""
        self._name_edit = QLineEdit(name)
        form.addRow("Name:", self._name_edit)

        location_row = QWidget()
        h = QHBoxLayout(location_row)
        h.setContentsMargins(0, 0, 0, 0)
        self._location_edit = QLineEdit()
        self._location_edit.setPlaceholderText("Choose a folder to create the project in…")
        browse_btn = QPushButton("Browse…")
        browse_btn.setFixedWidth(80)
        browse_btn.clicked.connect(self._browse_location)
        h.addWidget(self._location_edit)
        h.addWidget(browse_btn)
        form.addRow("Location:", location_row)

        # Live preview of the self-contained folder VERSO will create from the
        # Name + Location above, so the auto-created subfolder is never a
        # surprise. Updates as either field changes.
        self._path_preview = QLabel()
        self._path_preview.setWordWrap(True)
        self._path_preview.setStyleSheet("color: #888; font-size: 11px;")
        form.addRow(self._path_preview)
        self._name_edit.textChanged.connect(self._update_path_preview)
        self._location_edit.textChanged.connect(self._update_path_preview)

    def _browse_location(self) -> None:
        current = self._location_edit.text().strip()
        directory = file_dialogs.choose_dir(
            self,
            "Choose Project Location",
            kind=DIR_PROJECT,
            fallback=str(Path.home()),
            current=current,
        )
        if directory:
            self._location_edit.setText(directory)

    def _update_path_preview(self) -> None:
        """Refresh the preview showing the folder that will be created."""
        location = self._location_edit.text().strip()
        if not location:
            self._path_preview.setText("")
            return
        folder, _ = project_paths(location, self._name_edit.text())
        self._path_preview.setText(f"Creates:  {folder}{os.sep}")

    def _chosen_place(self) -> tuple[str, str] | None:
        """Return ``(name, location)``, or None after telling the user what is wrong.

        A project is a folder named after the project, inside the chosen
        location; it must not exist yet, or be empty.
        """
        name = self._name_edit.text().strip()
        location = self._location_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Missing field", "Please enter a project name.")
            return None
        if not location:
            QMessageBox.warning(self, "Missing field", "Please choose a project location.")
            return None
        folder, _ = project_paths(location, name)
        if not folder_is_free(folder):
            QMessageBox.warning(
                self,
                "Folder already exists",
                f"A non-empty folder named “{folder.name}” already exists in this "
                "location.\n\nChoose a different name or location so the new project "
                "does not overwrite existing files.",
            )
            return None
        return name, location


class SaveProjectAsDialog(ProjectPlaceDialog):
    """Asks for the name and location of the copy "Save project as" makes."""

    def __init__(self, parent: QWidget | None, name: str, location: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Project As")
        self.setMinimumWidth(480)
        self.place: tuple[str, str] | None = None  # (name, location) once accepted

        layout = QVBoxLayout(self)
        note = QLabel(
            "Saves a copy of this project in a new folder, with its thumbnails, slice "
            "masks and annotations, and continues in the copy. The original images "
            "stay where they are, and exports are not copied."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self._add_place_rows(form, name)
        self._location_edit.setText(location)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self) -> None:
        self.place = self._chosen_place()
        if self.place is not None:
            self.accept()


class ProjectCreationDialog(ProjectPlaceDialog):
    """A dialog whose OK creates a project, off the UI thread.

    Creating a project reads the atlas metadata (downloaded on first use) and
    writes a working copy of every image, which can take minutes; on the UI
    thread that froze the window (#66). Subclasses build their inputs and a
    ``self._buttons`` box, and call :meth:`_create` from their OK handler. While
    the creation runs, its modal progress dialog blocks this one, so it can be
    neither accepted nor cancelled.
    """

    def __init__(self, parent: QWidget | None) -> None:
        super().__init__(parent)
        self._buttons: QDialogButtonBox  # built by the subclass
        self._project: Project | None = None
        self._project_path: Path | None = None
        self._job: BackgroundJob[FunctionWorker] | None = None

    def result_project(self) -> Project | None:
        return self._project

    def result_project_path(self) -> Path | None:
        return self._project_path

    def _create(
        self,
        create: Callable[[ProgressCallback], tuple[Project, Path]],
        *,
        title: str,
        error_title: str,
    ) -> None:
        """Run ``create`` in a worker thread and accept the dialog once it succeeds.

        ``create`` receives the progress callback to pass as ``on_progress``. It
        runs on the worker thread, so it must use only values read from the
        widgets beforehand, never the widgets themselves.
        """

        def run(progress: ProgressCallback, _should_cancel: CancelCallback) -> tuple[Project, Path]:
            # Not cancellable: stopping would leave a half-built project folder.
            # The engine reads the atlas metadata first, then writes the working copies.
            progress(0, 0, "Reading the atlas metadata…")
            return create(
                lambda done, total, name: progress(done, total, f"Generating thumbnails…\n{name}")
            )

        self._job = BackgroundJob(self, FunctionWorker(run), title=title, min_width=320)
        self._job.start(
            on_done=self._on_created,
            on_finished=self._on_creation_finished,
            on_error=lambda exc: show_creation_error(self, error_title, exc),
        )

    def _on_created(self, result: tuple[Project, Path]) -> None:
        self._project, self._project_path = result

    def _on_creation_finished(self) -> None:
        # Accept only once the worker thread has stopped, so it never outlives the dialog.
        self._job = None
        if self._project is not None:
            self.accept()


class ThumbnailProgress:
    """Modal, skippable progress dialog for :func:`generate_working_copies`.

    Pass :meth:`tick` as ``on_progress`` and :meth:`skipped` as
    ``should_cancel``; call :meth:`close` when the engine call returns.
    """

    def __init__(self, total: int, parent: QWidget | None, title: str) -> None:
        self._dialog = QProgressDialog("Generating thumbnails…", "Skip", 0, total, parent)
        self._dialog.setWindowTitle(title)
        self._dialog.setMinimumWidth(300)
        self._dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._dialog.setMinimumDuration(0)
        self._dialog.setValue(0)

    def tick(self, done: int, total: int, name: str) -> None:
        self._dialog.setLabelText(f"Generating thumbnails… ({done + 1}/{total})\n{name}")
        self._dialog.setValue(done)
        QApplication.processEvents()

    def skipped(self) -> bool:
        return self._dialog.wasCanceled()

    def close(self) -> None:
        self._dialog.setValue(self._dialog.maximum())
        self._dialog.close()


def generate_thumbnails(
    sections: list[Section],
    scale: float,
    parent: QWidget | None = None,
    title: str = "VERSO",
) -> None:
    """Generate working-resolution thumbnails behind a skippable progress dialog.

    Runs :func:`~verso.engine.project_setup.generate_working_copies`; failed or
    skipped thumbnails are generated lazily on first view. Used by Add images.
    """
    progress = ThumbnailProgress(len(sections), parent, title)
    try:
        generate_working_copies(
            sections, scale, on_progress=progress.tick, should_cancel=progress.skipped
        )
    finally:
        progress.close()


class NewProjectDialog(ProjectCreationDialog):
    def __init__(
        self, parent: QWidget | None = None, initial_paths: list[str] | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Project")
        self.setMinimumWidth(560)
        self._build_ui()
        if initial_paths:
            self._add_paths(initial_paths)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # ── Project info ──────────────────────────────────────────────
        info_box = QGroupBox("Project")
        form = QFormLayout(info_box)

        self._add_place_rows(form, "My Experiment")

        # Only supported atlases can be picked; the default comes first.
        self._atlas_combo = QComboBox()
        for atlas in constants.SUPPORTED_ATLASES:
            self._atlas_combo.addItem(atlas.label, atlas.name)
        form.addRow("Atlas:", self._atlas_combo)

        # Slicing orientation determines which atlas axis the series runs
        # along and is the axis VERSO interpolates anchorings across.
        self._orientation_combo = QComboBox()
        self._orientation_combo.addItem("Coronal", "coronal")
        self._orientation_combo.addItem("Sagittal", "sagittal")
        self._orientation_combo.addItem("Horizontal", "horizontal")
        self._orientation_combo.setCurrentIndex(0)
        form.addRow("Slicing orientation:", self._orientation_combo)

        layout.addWidget(info_box)

        # ── Section images ────────────────────────────────────────────
        sections_box = QGroupBox("Section images")
        sv = QVBoxLayout(sections_box)

        self._file_table = QTableWidget(0, 2)
        self._file_table.setHorizontalHeaderLabels(["File", "Slice index"])
        self._file_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._file_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._file_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        v_header = require(self._file_table.verticalHeader())
        v_header.setVisible(False)
        v_header.setDefaultSectionSize(30)
        self._file_table.setMinimumHeight(160)
        self._file_table.setAlternatingRowColors(True)
        self._file_table.setShowGrid(False)
        self._file_table.setStyleSheet(_TABLE_STYLE)
        header = require(self._file_table.horizontalHeader())
        header.setHighlightSections(False)
        header.setSectionResizeMode(_FILE_COL, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(_IDX_COL, QHeaderView.ResizeMode.ResizeToContents)
        # Slice index is the only editable column — render it as an input chip
        # with a hover affordance so users see it can be changed (mirrors the
        # overview table).
        self._file_table.setMouseTracking(True)
        self._file_table.setItemDelegateForColumn(_IDX_COL, _SliceIndexDelegate(self._file_table))
        self._file_table.itemChanged.connect(self._on_index_edited)
        sv.addWidget(self._file_table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add images…")
        add_btn.clicked.connect(self._add_images)
        remove_btn = QPushButton("Remove selected")
        remove_btn.clicked.connect(self._remove_selected)
        renumber_btn = QPushButton("Auto-number from names")
        renumber_btn.clicked.connect(self._auto_number)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(remove_btn)
        btn_row.addWidget(renumber_btn)
        btn_row.addStretch()
        sv.addLayout(btn_row)

        self._count_label = QLabel("0 images selected")
        self._count_label.setStyleSheet("color: #888; font-size: 11px;")
        sv.addWidget(self._count_label)

        layout.addWidget(sections_box)

        # ── Buttons ───────────────────────────────────────────────────
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _current_entries(self) -> list[tuple[str, int, str, int]]:
        """Return ``(path, scene_index, display_name, slice_index)`` per table row."""
        entries: list[tuple[str, int, str, int]] = []
        for row in range(self._file_table.rowCount()):
            file_item = require(self._file_table.item(row, _FILE_COL))
            idx_item = require(self._file_table.item(row, _IDX_COL))
            path, scene_index, display = file_item.data(Qt.ItemDataRole.UserRole)
            slice_index = int(idx_item.data(Qt.ItemDataRole.UserRole))
            entries.append((path, int(scene_index), display, slice_index))
        return entries

    def _set_entries(self, entries: list[tuple[str, int, str, int]]) -> None:
        """Rebuild the table from entries, sorted by slice index then file/scene."""
        ordered = sorted(entries, key=lambda e: (e[3], natural_name_key(e[0]), e[1]))
        self._file_table.blockSignals(True)
        self._file_table.setRowCount(len(ordered))
        for row, (path, scene_index, display, index) in enumerate(ordered):
            file_item = QTableWidgetItem(display)
            file_item.setData(Qt.ItemDataRole.UserRole, (path, scene_index, display))
            file_item.setToolTip(path if scene_index == 0 else f"{path}  ·  scene {scene_index}")
            file_item.setFlags(file_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            idx_item = QTableWidgetItem(str(index))
            idx_item.setData(Qt.ItemDataRole.UserRole, int(index))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            idx_item.setToolTip("Double-click to edit")
            self._file_table.setItem(row, _FILE_COL, file_item)
            self._file_table.setItem(row, _IDX_COL, idx_item)
        self._file_table.blockSignals(False)
        self._update_count()

    def _add_images(self) -> None:
        paths = file_dialogs.open_files(self, "Add Section Images", _IMAGE_FILTER, kind=DIR_IMAGES)
        if paths:
            self._add_paths(paths)

    def _expand_scenes(self, paths: list[str]) -> list[tuple[str, int, str]]:
        """Expand paths into ``(path, scene_index, display_name)``.

        Container files (CZI) contribute one entry per scene; other files a
        single entry. Files whose scenes cannot be read are reported and skipped.
        """
        out: list[tuple[str, int, str]] = []
        failed: list[str] = []
        for path in paths:
            try:
                scenes = enumerate_scenes(path)
            except Exception:
                failed.append(path)
                continue
            multi = len(scenes) > 1
            for scene in scenes:
                display = scene.name if (scene.scene_index or multi) else os.path.basename(path)
                out.append((path, scene.scene_index, display))
        if failed:
            names = "\n".join(f"  • {os.path.basename(p)}" for p in failed)
            QMessageBox.warning(
                self,
                "Some files could not be read",
                f"{len(failed)} file(s) were skipped because their scenes could not "
                f"be read:\n\n{names}",
            )
        return out

    def _add_paths(self, paths: list[str]) -> None:
        """Merge ``paths`` (expanded into scenes) into the table, skipping duplicates.

        Nothing is added when one of them has the name of another image.
        """
        current = [(p, s, d) for p, s, d, _ in self._current_entries()]
        display = {(p, s): d for p, s, d in self._expand_scenes(paths)}
        try:
            new, _duplicates = unique_new_images(list(display), [(p, s) for p, s, _ in current])
        except ImageNameConflictError as exc:
            warn_images_not_added(self, exc)
            return
        self._set_seeded(current + [(p, s, display[p, s]) for p, s in new])

    def _set_seeded(self, entries: list[tuple[str, int, str]]) -> None:
        """Seed slice indices for scene entries and rebuild the table."""
        indices = seed_slice_indices([(p, s) for p, s, _ in entries])
        self._set_entries([(p, s, d, idx) for (p, s, d), idx in zip(entries, indices, strict=True)])

    def _remove_selected(self) -> None:
        selected = {idx.row() for idx in self._file_table.selectedIndexes()}
        if not selected:
            return
        entries = self._current_entries()
        kept = [(p, s, d) for row, (p, s, d, _) in enumerate(entries) if row not in selected]
        self._set_seeded(kept)

    def _auto_number(self) -> None:
        """Re-run the filename heuristic, discarding any manual edits."""
        entries = [(p, s, d) for p, s, d, _ in self._current_entries()]
        self._set_seeded(entries)

    def _on_index_edited(self, item: QTableWidgetItem) -> None:
        """Validate an edited slice-index cell; revert non-integer input."""
        if item.column() != _IDX_COL:
            return
        text = item.text().strip()
        self._file_table.blockSignals(True)
        if text.isdigit():
            item.setData(Qt.ItemDataRole.UserRole, int(text))
            item.setText(text)
        else:
            prev = item.data(Qt.ItemDataRole.UserRole)
            item.setText(str(prev if prev is not None else 1))
        self._file_table.blockSignals(False)

    def _update_count(self) -> None:
        n = self._file_table.rowCount()
        self._count_label.setText(f"{n} image{'s' if n != 1 else ''} selected")

    def _on_accept(self) -> None:
        atlas = self._atlas_combo.currentData()
        orientation = self._orientation_combo.currentData() or "coronal"
        interpolation_axis = SLICING_ORIENTATION_TO_AXIS[orientation]

        place = self._chosen_place()
        if place is None:
            return
        name, location = place
        if self._file_table.rowCount() == 0:
            QMessageBox.warning(self, "No images", "Please add at least one section image.")
            return

        images = [(path, scene, index) for path, scene, _display, index in self._current_entries()]
        self._create(
            lambda on_progress: create_project(
                name,
                location,
                images,
                atlas_name=atlas,
                interpolation_axis=interpolation_axis,
                on_progress=on_progress,
            ),
            title="New Project",
            error_title="Could not create project",
        )
