"""Owns project persistence and QuickNII series-anchoring orchestration.

Extracted from ``MainWindow`` so the plane-proposal math (default anchorings,
``position_mm`` sync) and the ``project.json`` write live in one cohesive place
that both the window and the background-job controller can call. All *computation*
already lives in :mod:`verso.engine.anchoring`; this controller only orchestrates
it against the current :class:`AppState` and reports progress through the state's
``status_message`` signal rather than poking the status bar.

Dependent-UI refreshes are *not* done here: callers mutate the model, then emit
``AppState.sections_changed`` (via :meth:`AppState.notify_sections_changed`) so the
window re-renders. The window reference is kept only to parent modal dialogs.
"""

from __future__ import annotations

import contextlib
import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PyQt6.QtWidgets import QMessageBox

from verso.engine.anchoring import anchoring_center
from verso.engine.constants import THUMBNAILS_DIRNAME
from verso.engine.model.project import Project
from verso.engine.settings import DIR_IMAGES, DIR_PROJECT
from verso.gui import file_dialogs
from verso.gui.dialogs.new_project import NewProjectDialog, SaveProjectAsDialog
from verso.gui.jobs import BackgroundJob, FunctionWorker
from verso.gui.utils import require, warn_if_missing_dimensions, warn_images_not_added

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np

    from verso.engine.model.project import Section
    from verso.gui.main_window import MainWindow


class ProjectController:
    """Series-anchoring proposals + project persistence for the current project."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        self._save_as_job: BackgroundJob[FunctionWorker] | None = None
        self._add_images_job: BackgroundJob[FunctionWorker] | None = None
        self._state = window._state

    # ------------------------------------------------------------------
    # Series anchoring proposals (thin orchestration over engine.anchoring)
    # ------------------------------------------------------------------

    @property
    def interpolation_axis(self) -> int:
        """The anchoring voxel axis index of the open project (one must be open)."""
        return require(self._state.project).interpolation_axis_index

    def anchoring_position_mm(self, anchoring: list[float]) -> float:
        """Millimetre position of a plane along the interpolation axis."""
        atlas = self._state.atlas
        if atlas is None:
            return 0.0
        center = anchoring_center(anchoring)
        return atlas.voxel_to_mm(center[self.interpolation_axis])

    def sync_position_mm(self, sections: list[Section]) -> None:
        """Populate ``position_mm`` for every section that has a valid anchoring."""
        atlas = self._state.atlas
        if atlas is None:
            return
        for section in sections:
            if section.alignment.has_current_anchoring:
                section.alignment.position_mm = self.anchoring_position_mm(
                    section.alignment.current_anchoring
                )

    def seed_default_proposals(self) -> None:
        """Give every section without a plane of its own the default proposal.

        Runs :func:`verso.engine.anchoring.initialize_default_anchorings` over the
        project, then recomputes every section's ``position_mm``, since re-seeding
        a proposal clears it. Does nothing without an atlas, or after warning
        when a section's image size is unknown.
        """
        project = self._state.project
        atlas = self._state.atlas
        if project is None or atlas is None:
            return
        if not warn_if_missing_dimensions(self._window, project.sections):
            return

        from verso.engine.anchoring import initialize_default_anchorings

        initialize_default_anchorings(
            project.sections,
            atlas_shape=atlas.shape,
            interpolation_axis=self.interpolation_axis,
        )
        self.sync_position_mm(project.sections)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def write_project(self, path: Path | None = None) -> bool:
        """Write ``project.json`` to ``path`` (default: the current project path).

        Each section's alignment and warp are written as last saved, not as they
        are on screen, so a write never puts unsaved edits in the file; settings
        and the rest of the project are written as they are.

        Returns True when the file was written; a failure is reported to the user.
        A write of the project's own file sets or clears
        ``AppState.project_file_outdated``.
        """
        project = self._state.project
        path = path or self._state.project_path
        if project is None or path is None:
            return False
        # Save project as first writes the copy's file, while the project is still the original.
        own_file = path == self._state.project_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._state.saved_steps.save(project, path)
            _log.info("Project saved: %s (%d section(s))", path, len(project.sections))
            self._state.show_status(f"Saved project to {path}")
        except Exception as exc:
            _log.exception("Cannot save project to %s", path)
            message = str(exc)
            if own_file:
                self._state.project_file_outdated = True
                message += (
                    "\n\nYour changes are kept in memory. Fix the problem, then press "
                    "Ctrl+S (Save all) to write the project file."
                )
            QMessageBox.critical(self._window, "Cannot save project", message)
            return False
        if own_file:
            self._state.project_file_outdated = False
        return True

    def import_settings_from_project(self) -> None:
        """Copy channel colors and control-point styling from another project."""
        project = self._state.project
        if project is None:
            QMessageBox.information(
                self._window,
                "No project loaded",
                "Open or create a project before importing settings.",
            )
            return

        path = file_dialogs.open_file(
            self._window,
            "Import settings from project",
            "VERSO project (*.json);;JSON files (*.json);;All files (*)",
            kind=DIR_PROJECT,
        )
        if not path:
            return

        try:
            source = Project.load(Path(path))
        except Exception as exc:
            _log.exception("Cannot read project %s for settings import", path)
            QMessageBox.critical(self._window, "Cannot read project", str(exc))
            return

        from verso.engine.io.project_metadata import import_project_styling

        import_project_styling(project, source)

        # Refresh widgets that depend on channel display or CP styling.
        window = self._window
        window._panel.set_channels(project.channels)
        window._prep.set_channels(project.channels)
        if window._brightness_dialog is not None:
            window._brightness_dialog.set_channels(project.channels)
        window._filmstrip.populate(project.sections, project.working_scale)
        window._props.warp.cp.apply_style(project.cp_size, project.cp_shape, project.cp_color)
        window._warp.set_cp_style(project.cp_size, project.cp_shape, project.cp_color)

        self.write_project()
        self._state.show_status(f"Imported settings from {Path(path).name}")

    # ------------------------------------------------------------------
    # Opening / creating projects (each guarded by the unsaved-edits prompt)
    # ------------------------------------------------------------------

    def open_project(self) -> None:
        if not self._window.confirm_discard_active_draft():
            return
        path = file_dialogs.open_file(
            self._window,
            "Open VERSO Project",
            "VERSO project (*.json);;JSON files (*.json);;All files (*)",
            kind=DIR_PROJECT,
            remember=False,  # open_project_path records it, once the project loaded
        )
        if path:
            self.open_project_path(Path(path))

    def open_project_path(self, project_path: Path) -> bool:
        """Load a project from ``project_path`` (also used by drag-drop and Discard all).

        Returns True when it loaded; a failure is reported to the user.
        """
        from verso.engine.settings import set_last_project_dir

        try:
            project = Project.load(project_path)
            self._state.load_project(project, project_path)
        except Exception as exc:
            _log.exception("Cannot open project %s", project_path)
            QMessageBox.critical(self._window, "Cannot open project", str(exc))
            return False
        # Only remember folders a project actually loaded from, so a failed
        # open cannot leave the next Open dialog pointing somewhere useless.
        set_last_project_dir(project_path)
        return True

    def new_project(self) -> None:
        self._open_new_project_dialog()

    def on_images_dropped(self, paths: list[str]) -> None:
        """Drag-and-drop onto the empty overview → New Project, pre-filled."""
        self._open_new_project_dialog(paths)

    def _open_new_project_dialog(self, initial_paths: list[str] | None = None) -> None:
        if not self._window.confirm_discard_active_draft():
            return
        dlg = NewProjectDialog(self._window, initial_paths=initial_paths)
        if dlg.exec() == NewProjectDialog.DialogCode.Accepted:
            project = dlg.result_project()
            if project is not None:
                self._state.load_project(project, dlg.result_project_path())

    def import_quint_project(self) -> None:
        """Import a QuickNII/VisuAlign JSON + its images as a new, saved project."""
        if not self._window.confirm_discard_active_draft():
            return
        from verso.gui.dialogs.import_quint import ImportQuintDialog

        dlg = ImportQuintDialog(self._window)
        if dlg.exec() == ImportQuintDialog.DialogCode.Accepted:
            project = dlg.result_project()
            if project is not None:
                self._state.load_project(project, dlg.result_project_path())

    # ------------------------------------------------------------------
    # Settings (not drafts: written when the user changes them)
    # ------------------------------------------------------------------

    def set_channels(self, channels: list) -> None:
        """Store the channel settings (name, colour, contrast, visibility) and write them."""
        project = self._state.project
        if project is None:
            return
        project.channels = list(channels)
        self.write_project()

    def set_cp_style(self, size: int, shape: str, color: str) -> None:
        """Store the control-point style and write it."""
        project = self._state.project
        if project is None:
            return
        project.cp_size = size
        project.cp_shape = shape
        project.cp_color = color
        self.write_project()

    # ------------------------------------------------------------------
    # Saving / discarding
    # ------------------------------------------------------------------

    def save_all(self) -> bool:
        """Persist every unsaved edit across all slices/steps (Ctrl+S / menu).

        Everything that can be saved is saved: a slice mask that cannot be
        written stays an unsaved draft and does not stop the rest.

        Returns True if everything was saved; False if there's no project, or
        the project file, a slice mask or the annotations could not be written
        (each failure is reported to the user).
        """
        from verso.engine.drafts import commit_alignment, commit_prep_draft, commit_warp

        if self._state.project is None or self._state.project_path is None:
            return False
        # Outdated until the write below succeeds: if anything on the way raises,
        # the prompt still asks, and the next Save all writes it all.
        self._state.project_file_outdated = True

        # 1. The active view saves itself first. Only when it has unsaved
        #    edits: Save all never accepts the untouched automatic proposal of
        #    the section on screen (that takes the view's own Save button).
        active = self._window.active_view()
        if active is not None and active.is_dirty():
            # Prep's mask may fail to write: it stays a draft, and step 2 tries
            # it again and reports it.
            with contextlib.suppress(OSError):
                active.save()

        # 2. Every remaining dirty (section, step).
        pending = self._state.dirty_sections()
        _log.info("Save all: flushing %d dirty section(s)", len(pending))
        unwritten_masks: list[str] = []  # images whose slice mask could not be written
        for section, steps in pending:
            if "prep" in steps:
                # The draft store is step-agnostic (returns ``object | None``);
                # the prep payload is always the slice mask array.
                mask = cast("np.ndarray | None", self._state.get_working(section.id, "prep"))
                try:
                    commit_prep_draft(section, mask)
                except OSError:
                    _log.exception("Cannot write the slice mask of %s", section.id)
                    unwritten_masks.append(Path(section.original_path).name)
                else:  # dropped from memory only once it is on disk
                    self._state.pop_working(section.id, "prep")
                    self._state.clear_dirty(section.id, "prep")
            if "align" in steps and self._state.is_dirty(section.id, "align"):
                commit_alignment(section)
                self._state.clear_dirty(section.id, "align")
            if "warp" in steps and self._state.is_dirty(section.id, "warp"):
                commit_warp(section)
                self._state.clear_dirty(section.id, "warp")
        if active is not None:
            # Step 2 may have saved what the view on screen could not save itself
            # in step 1; either way its undo must not reach back past this save.
            active.reset_undo()
        if unwritten_masks:
            QMessageBox.critical(
                self._window,
                "Cannot save slice masks",
                "The slice mask of these images could not be written and is still unsaved:\n\n"
                + "\n".join(unwritten_masks),
            )

        # 3. Re-seed the proposals now that the saved planes may have changed.
        self.seed_default_proposals()

        # 4. Take everything committed as saved, then write the project file
        #    once (it is written from the saved steps).
        self._state.record_all_saved()
        file_written = self.write_project()

        # 5. Flush unsaved annotations (a project-global resource with its own
        #    folder). Guarded on dirty so untouched projects don't grow an empty
        #    annotations/ folder on every save. A failure has been reported.
        annotations = self._window._annotations
        annotations_saved = not annotations.is_dirty() or annotations.save()

        self._window.sync_dependent_ui()
        return file_written and annotations_saved and not unwritten_masks

    def save_project_as(self) -> None:
        """Save a copy of the project in a new folder and continue in the copy.

        The copy is a project of its own: its thumbnails, slice masks and
        annotations are copied (behind a progress dialog; not the exports, and
        not the original images), so it shares no file with the project it was
        saved from. Unsaved edits are saved into the copy only; the original
        keeps its last saved state.
        """
        from verso.engine.project_setup import copy_project_files

        project = self._state.project
        source = self._state.project_path
        if project is None or source is None:
            return
        dlg = SaveProjectAsDialog(self._window, f"{project.name} copy", str(source.parent.parent))
        if dlg.exec() != SaveProjectAsDialog.DialogCode.Accepted or dlg.place is None:
            return
        name, location = dlg.place

        def copy(progress, should_cancel) -> tuple[Path, Path]:
            return copy_project_files(
                source.parent,
                name,
                location,
                on_progress=lambda done, total, file: progress(
                    done, total, f"Copying project files…\n{file}"
                ),
                should_cancel=should_cancel,
            )

        self._save_as_job = BackgroundJob(
            self._window,
            FunctionWorker(copy),
            title="Save Project As",
            message="Copying project files…",
            min_width=320,
            cancellable=True,
        )
        self._save_as_job.start(
            on_done=lambda place: self._continue_in_copy(name, *place),
            on_finished=lambda: setattr(self, "_save_as_job", None),
            on_error=lambda exc: QMessageBox.critical(
                self._window, "Cannot save project", str(exc)
            ),
        )

    def _continue_in_copy(self, name: str, folder: Path, project_file: Path) -> None:
        """Make the copied folder the project: write its file, then save all into it.

        The file is written first, with the project as last saved. Only when
        that worked does the project move to the new folder, so a failed write
        leaves the open project as it was and removes the copy.
        """
        project = self._state.project
        if project is None:
            return
        old_name = project.name
        project.name = name
        if not self.write_project(project_file):
            project.name = old_name
            shutil.rmtree(folder, ignore_errors=True)
            return
        project.use_folder(folder)
        self._state.set_project_path(project_file)
        self._window._project_label.setText(name)
        self.save_all()

    def discard_all(self) -> bool:
        """Drop every unsaved edit by reloading the project as last saved.

        The window stays on the same view and section. Returns False when the
        project has no file or its file cannot be read (the user is told); then
        nothing is dropped.
        """
        path = self._state.project_path
        if path is None:
            return False
        view = self._window._stack.currentIndex()
        index = self._state.section_index
        if not self.open_project_path(path):
            return False
        # Section first, so that switching to the view loads that section once.
        self._state.set_section(index)
        self._window._switch_view(view)
        return True

    def revert_to_saved(self) -> None:
        """File ▸ Revert to saved: drop every unsaved edit, after asking, and reload the project."""
        if self._state.project is None:
            return
        reply = QMessageBox.question(
            self._window,
            "Revert to saved",
            "Discard every unsaved edit and go back to the project as last saved?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.discard_all()

    # ------------------------------------------------------------------
    # Flip invalidation (the alignment is tied to the image coordinate frame)
    # ------------------------------------------------------------------

    def confirm_flip(self, section) -> bool:
        """Return True when a flip may proceed.

        Shows a warning dialog when the section has an alignment that is
        genuinely saved or has unsaved edits. The warning cannot be switched
        off: what it announces is the loss of the user's own work.

        A live plane alone isn't enough: every not-yet-aligned section carries
        an automatic proposal, which isn't something the user did and isn't
        what flipping would actually destroy. So check for a saved alignment
        (``is_registered``) plus the per-step dirty flags for unsaved edits.
        """
        has_alignment = (
            section.alignment.is_registered
            or bool(section.warp.control_points)
            or self._state.is_dirty(section.id, "align")
            or self._state.is_dirty(section.id, "warp")
        )
        if not has_alignment:
            return True

        from verso.gui.dialogs.flip_warning import confirm_flip_deletes_alignment

        return confirm_flip_deletes_alignment(self._window)

    def flip_changed(self, section) -> None:
        """A flip was toggled: wipe the section's alignment and warp.

        They were made on the image as it was before the flip and no longer fit
        it. A flip is not a draft and flipping back restores nothing; the caller
        writes the project.
        """
        from verso.engine.drafts import reset_alignment

        reset_alignment(section)
        self._state.record_saved(section, "align", "warp")
        # The wiped section needs a plane to be dragged in Align.
        self.seed_default_proposals()

    # ------------------------------------------------------------------
    # Section list edits (add / remove / reorder)
    # ------------------------------------------------------------------

    def on_sections_reordered(self) -> None:
        """Every edit of the section list ends here (add, remove, new slice index, reorder).

        Sorts the sections and keeps the current one selected. The untouched
        proposals are re-seeded for the new order; planes moved by hand,
        DeepSlice's and proposals carrying control points are kept. The window
        shows the new list from its ``structure_changed`` slot (which reloads the
        view on screen), emitted before the project is written once.
        """
        project = self._state.project
        if project is None:
            return
        current = self._state.current_section
        project.sort_sections()
        self._state.reselect(current)
        self.seed_default_proposals()
        self._state.structure_changed.emit()
        self.write_project()

    def reorder_by_filename(self) -> None:
        """Re-derive every slice index from the image filenames.

        Runs the same heuristic used to seed indices at import
        (:func:`guess_slice_indices`) over the current sections, overwriting any
        manual edits, then re-sorts and recomputes like an overview edit.
        """
        from verso.engine.io.image_io import guess_slice_indices

        project = self._state.project
        if project is None or not project.sections:
            return

        resp = QMessageBox.question(
            self._window,
            "Reorder slices based on filename",
            "Re-derive every slice index from the image filenames?\n\n"
            "This overwrites any manual slice-index edits.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if resp != QMessageBox.StandardButton.Ok:
            return

        indices = guess_slice_indices([s.original_path for s in project.sections])
        for section, index in zip(project.sections, indices, strict=False):
            section.slice_index = index
        self.on_sections_reordered()

    def add_images(self) -> None:
        """Add new section images to the current project (Image menu).

        New images are appended after the current series with provisional slice
        indices (``max + 1``…); the user corrects them in the Overview table.
        ``working_scale`` is never recomputed — new thumbnails are generated at
        the project's existing scale so all working-resolution geometry stays valid.
        """
        from verso.engine.sections import ImageNameConflictError, make_added_sections
        from verso.gui.dialogs.new_project import _IMAGE_FILTER

        if self._state.project is None:
            QMessageBox.information(self._window, "No project", "Open or create a project first.")
            return
        if self._state.project_path is None:
            QMessageBox.information(
                self._window,
                "Save project first",
                "Save the project before adding images so the new thumbnails have a home on disk.",
            )
            return
        if not self._window.confirm_discard_active_draft():
            return

        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        project_path = self._state.project_path
        if project is None or project_path is None:
            return

        paths = file_dialogs.open_files(
            self._window, "Add Section Images", _IMAGE_FILTER, kind=DIR_IMAGES
        )
        if not paths:
            return

        thumbnails_dir = project_path.parent / THUMBNAILS_DIRNAME
        thumbnails_dir.mkdir(parents=True, exist_ok=True)
        try:
            new_sections, skipped = make_added_sections(project.sections, paths, thumbnails_dir)
        except ImageNameConflictError as exc:
            warn_images_not_added(self._window, exc)
            return

        if skipped:
            names = "\n".join(f"  • {Path(p).name}" for p in skipped)
            QMessageBox.warning(
                self._window,
                "Some images skipped",
                f"{len(skipped)} image(s) were skipped because they are already in "
                f"the project or could not be read:\n\n{names}",
            )
        if not new_sections:
            return

        self._warn_channel_mismatch(new_sections, project)

        from verso.engine.cancel import Cancelled
        from verso.engine.io.project_metadata import fill_section_dimensions
        from verso.engine.project_setup import generate_working_copies

        scale = project.working_scale

        def prepare(on_progress, should_cancel) -> list[str]:
            """Make the thumbnails of the new sections, which are not in the project yet.

            Returns the ids of the sections whose image could not be read.
            """
            generate_working_copies(
                new_sections, scale, on_progress=on_progress, should_cancel=should_cancel
            )
            if should_cancel():
                raise Cancelled
            # Registration needs each image's size; project creation records it, and
            # Add images here (#75).
            return fill_section_dimensions(new_sections, project_path.parent, scale)

        def add(failed: list[str]) -> None:
            unreadable = [s for s in new_sections if s.id in failed]
            added = [s for s in new_sections if s.id not in failed]
            if unreadable:
                names = "\n".join(f"  • {Path(s.original_path).name}" for s in unreadable)
                QMessageBox.warning(
                    self._window,
                    "Some images skipped",
                    f"{len(unreadable)} image(s) were not added because they could not "
                    f"be read:\n\n{names}",
                )
            if not added:
                return
            project.sections.extend(added)  # at the end: the selection stays valid
            for section in added:
                self._state.saved_steps.record(section, "align", "warp")
            self.on_sections_reordered()
            self._state.show_status(f"Added {len(added)} image(s) to the project")

        # Cancel adds no image; the thumbnails already made stay on disk, as cache.
        self._add_images_job = BackgroundJob(
            self._window,
            FunctionWorker(prepare),
            title="Add images",
            message="Generating thumbnails…",
            min_width=320,
            cancellable=True,
        )
        self._add_images_job.start(
            on_done=add,
            on_finished=lambda: setattr(self, "_add_images_job", None),
            on_error=lambda exc: QMessageBox.warning(self._window, "Cannot add images", str(exc)),
        )

    def _warn_channel_mismatch(self, new_sections: list, project) -> None:
        """Warn (do not block) if added images differ in channel count."""
        from verso.engine.io.image_io import probe_channels

        expected = len(project.channels)
        if expected == 0:
            return
        mismatched: list[str] = []
        for s in new_sections:
            try:
                n = len(probe_channels(s.original_path, s.scene_index))
            except Exception:
                continue
            if n != expected:
                mismatched.append(f"  • {Path(s.original_path).name}: {n} channel(s)")
        if mismatched:
            lines = "\n".join(mismatched)
            QMessageBox.warning(
                self._window,
                "Channel count differs",
                f"The project expects {expected} channel(s), but some added images "
                f"differ:\n\n{lines}\n\nThey may not display correctly, and Quantify "
                "will refuse a project whose images have different channel counts.",
            )

    def remove_sections(self, section_ids: list[str]) -> None:
        """Remove sections from the project (Overview context menu).

        Surviving ``slice_index`` values are left untouched. Each removed
        section's thumbnail, slice mask and annotated points and areas are
        deleted; originals are kept. When a file cannot be deleted, no section
        is removed.
        """
        from verso.engine.sections import delete_section_files

        if self._state.project is None or not section_ids:
            return

        ids = set(section_ids)
        surviving = [s for s in self._state.project.sections if s.id not in ids]
        to_remove = [s for s in self._state.project.sections if s.id in ids]
        if not to_remove:
            return
        if not surviving:
            QMessageBox.information(
                self._window,
                "Cannot remove",
                "A project must keep at least one image. Removing these would empty it.",
            )
            return

        n = len(to_remove)
        resp = QMessageBox.question(
            self._window,
            "Remove from project",
            f"Remove {n} image{'s' if n != 1 else ''} from the project?\n\n"
            "Their thumbnails, slice masks and the points and areas annotated on "
            "them will be deleted. The original image files are kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if resp != QMessageBox.StandardButton.Yes:
            return
        if not self._window.confirm_discard_active_draft():
            return

        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        project_path = self._state.project_path
        if project is None or project_path is None:
            return
        surviving = [s for s in project.sections if s.id not in ids]
        to_remove = [s for s in project.sections if s.id in ids]
        if not to_remove or not surviving:
            return

        self._window._filmstrip.shutdown()  # its loader reads, and rebuilds, these thumbnails
        error = None
        try:
            delete_section_files(project_path.parent, to_remove)
        except OSError as exc:
            error = exc
        self._window._annotations.load_for_project_async()  # memory follows the disk
        if error is not None:
            _log.error("Cannot remove images", exc_info=error)
            project.use_folder(project_path.parent)  # a deleted slice mask is no longer saved
            self._state.structure_changed.emit()  # restarts the filmstrip
            QMessageBox.critical(
                self._window,
                "Cannot remove images",
                f"{error}\n\nThe images were not removed, but some of their files may "
                "already be deleted. Close any program using the project's files and "
                "try again.",
            )
            return

        current = self._state.current_section

        for section in to_remove:
            self._state.forget_section(section.id)
            self._state.saved_steps.forget(section.id)  # the id can be given out again

        project.sections = surviving
        self._state.reselect(current)  # at once: the old index may be past the end
        self.on_sections_reordered()
        self._state.show_status(f"Removed {n} image{'s' if n != 1 else ''} from the project")
