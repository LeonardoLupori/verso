"""Owns the background-job lifecycle and the batch project operations.

The job *workers* live in :mod:`verso.gui.jobs`; this controller owns their
orchestration — DeepSlice, batch slice-mask detection, and automatic (elastix)
control-point generation — plus the batch clear/reverse operations and the warm
elastix child process. It holds the job references and exposes :meth:`is_busy`
and :meth:`shutdown` for the window's close handling.

Dependent-UI refreshes are requested by emitting ``AppState.sections_changed``
(the window's single ``sync_dependent_ui`` slot reacts); status text goes through
``AppState.status_message``. The window reference is kept only to parent modal
dialogs, so this controller no longer reaches into window widgets.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QDialog, QMessageBox

from verso.engine.elastix import ElastixWorker
from verso.engine.model.alignment import AlignmentStatus
from verso.engine.model.elastix import ElastixParams
from verso.gui.jobs import AutoCPWorker, BackgroundJob, BatchMaskWorker, DeepSliceWorker
from verso.gui.utils import warn_errors, warn_if_missing_dimensions

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from verso.gui.main_window import MainWindow


class JobController:
    """Runs DeepSlice / batch-mask / auto-CP jobs and the batch clear operations."""

    def __init__(self, window: MainWindow) -> None:
        # ``_window`` is used only to parent modal dialogs and to prompt for
        # discard. Refresh/status/anchoring/persistence all go through ``_state``
        # (emit ``sections_changed`` / ``status_message``) and ``_project``.
        self._window = window
        self._state = window._state
        self._project = window._project
        self._deepslice_job: BackgroundJob[DeepSliceWorker] | None = None
        self._batch_mask_job: BackgroundJob[BatchMaskWorker] | None = None
        self._auto_cp_job: BackgroundJob[AutoCPWorker] | None = None
        self._auto_cp_batch = False
        # Last "sections ordered anterior -> posterior" checkbox value from the
        # DeepSlice dialog, remembered only to pre-fill the dialog and to
        # reorient that same run's results (see apply_deepslice_suggestions).
        self._deepslice_reverse_axis = False
        # Persistent warm child process for elastix registrations (see ElastixWorker).
        self._elastix_worker = ElastixWorker()

    # ------------------------------------------------------------------
    # Lifecycle / close handling
    # ------------------------------------------------------------------

    @property
    def auto_cp_busy(self) -> bool:
        return self._auto_cp_job is not None

    def warn_if_busy(self) -> bool:
        """Show an info box and return True if a job blocks closing the window."""
        if self._deepslice_job and self._deepslice_job.is_running():
            QMessageBox.information(
                self._window,
                "DeepSlice is running",
                "Wait for the DeepSlice proposal run to finish before closing VERSO.",
            )
            return True
        if self._batch_mask_job and self._batch_mask_job.is_running():
            QMessageBox.information(
                self._window,
                "Batch masks are running",
                "Wait for batch mask auto-detection to finish before closing VERSO.",
            )
            return True
        return False

    def warm_elastix_if_supported(self) -> None:
        """Spawn + warm the elastix child process so the first run isn't cold."""
        if self.auto_cp_unsupported_reason() is None:
            self._elastix_worker.start()

    def shutdown(self) -> None:
        self._elastix_worker.shutdown()

    # ------------------------------------------------------------------
    # Batch slice-mask detection
    # ------------------------------------------------------------------

    def batch_autodetect_masks(self) -> None:
        if self._state.project is None or not self._state.project.sections:
            return
        if self._batch_mask_job and self._batch_mask_job.is_running():
            return

        reply = QMessageBox.question(
            self._window,
            "Auto-detect slice masks",
            "Run slice-mask auto-detection for all sections? "
            "Existing slice masks will be replaced.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._window.confirm_discard_active_draft():
            return
        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        if project is None:
            return

        _log.info("Starting batch mask autodetect on %d section(s)", len(project.sections))
        self._batch_mask_job = BackgroundJob(
            self._window,
            BatchMaskWorker(list(project.sections), project.working_scale),
            title="Batch masks",
            message="Auto-detecting slice masks...",
            min_width=300,
        )
        self._batch_mask_job.start(self._on_batch_masks_done, self._on_batch_masks_finished)

    def _on_batch_masks_done(self, completed: int, errors: list[str]) -> None:
        # Drain the detected masks into the resident prep-draft store as unsaved
        # edits (kept in RAM, shown yellow until the user saves).
        worker = self._batch_mask_job.worker if self._batch_mask_job is not None else None
        project = self._state.project
        if worker is not None and project is not None:
            import copy

            by_id = {s.id: s for s in project.sections}
            for sid, mask in worker.results.items():
                section = by_id.get(sid)
                if section is None:
                    continue
                # The detected mask is an unsaved edit: park it in the draft
                # store's "prep" working payload (kept in RAM, shown yellow until
                # the user saves).
                self._state.set_working(sid, "prep", mask)
                # Stash the last-saved baseline before dirtying so "Clear edits"
                # can revert — the mask edit lives in the working payload, so the
                # section's current preprocessing is still the last-saved state.
                # Mirrors the DeepSlice flow; sync_baseline on load is a no-op
                # while dirty.
                self._state.set_baseline(sid, "prep", copy.deepcopy(section.preprocessing))
                self._state.mark_dirty(sid, "prep")

        self._state.notify_sections_changed()
        self._state.show_status(f"Auto-detected {completed} slice masks")
        warn_errors(
            self._window,
            "Some masks failed",
            errors,
            f"{len(errors)} sections could not be processed:",
        )

    def _on_batch_masks_finished(self) -> None:
        self._batch_mask_job = None

    # ------------------------------------------------------------------
    # DeepSlice
    # ------------------------------------------------------------------

    def run_deepslice(self) -> None:
        project = self._state.project
        if project is None:
            return
        if self._deepslice_job and self._deepslice_job.is_running():
            return

        from verso.gui.dialogs.bad_sections import BadSectionsDialog

        dlg = BadSectionsDialog(
            project.sections,
            channels=project.channels,
            reverse_order=self._deepslice_reverse_axis,
            parent=self._window,
        )
        if dlg.exec() != BadSectionsDialog.DialogCode.Accepted:
            return
        bad_ids = dlg.bad_section_ids()
        self._deepslice_reverse_axis = dlg.reverse_section_order()

        self._state.deepslice_running_changed.emit(True)
        self._state.show_status("Running DeepSlice suggestions...")
        _log.info(
            "Starting DeepSlice on %d section(s) (reverse=%s, excluded=%d)",
            len(project.sections),
            self._deepslice_reverse_axis,
            len(bad_ids),
        )

        self._deepslice_job = BackgroundJob(
            self._window,
            DeepSliceWorker(
                project,
                reverse_section_order=self._deepslice_reverse_axis,
                bad_section_ids=bad_ids,
            ),
            title="DeepSlice",
            message="Running DeepSlice prediction...",
            min_width=350,
        )
        self._deepslice_job.start(
            self._on_deepslice_done,
            self._on_deepslice_finished,
            on_error=self._on_deepslice_error,
        )

    def _on_deepslice_done(self, result) -> None:
        import copy

        project = self._state.project
        if project is None:
            return
        if not warn_if_missing_dimensions(self._window, project.sections):
            return
        from verso.engine.deepslice import apply_deepslice_suggestions

        # Snapshot last-saved alignments before applying so dirtied sections can
        # revert to their genuine baseline via "Clear edits".
        baselines = {s.id: copy.deepcopy(s.alignment) for s in project.sections}

        touched = apply_deepslice_suggestions(
            project, result, reverse_axis=self._deepslice_reverse_axis
        )
        self._project.sync_position_mm(project.sections)

        # DeepSlice proposals are unsaved edits: flag the sections it touched as
        # dirty so the Overview table and filmstrip show them yellow until the
        # user saves (mirroring the batch-mask flow).
        for section_id in touched:
            self._state.set_baseline(section_id, "align", baselines[section_id])
            self._state.mark_dirty(section_id, "align")

        # Emitting reloads the active view (so the align SaveBar reflects the new
        # dirty state), re-renders the panel, and refreshes overview/filmstrip.
        self._state.notify_sections_changed()
        self._state.show_status(f"Applied {len(touched)} DeepSlice suggestions")

    def _on_deepslice_error(self, message: str) -> None:
        _log.error("DeepSlice failed: %s", message)
        QMessageBox.warning(self._window, "DeepSlice failed", message)
        self._state.show_status("DeepSlice failed")

    def _on_deepslice_finished(self) -> None:
        self._deepslice_job = None
        self._state.deepslice_running_changed.emit(False)

    def revert_to_default_proposal(self) -> None:
        project = self._state.project
        atlas = self._state.atlas
        if project is None or atlas is None:
            return
        if not warn_if_missing_dimensions(self._window, project.sections):
            return
        from verso.engine.anchoring import reset_in_progress_to_default_proposals

        changed = reset_in_progress_to_default_proposals(
            project.sections,
            atlas.shape,
            interpolation_axis=self._project.interpolation_axis,
        )
        self._project.sync_position_mm(project.sections)
        self._state.notify_sections_changed()
        self._state.show_status(f"Restored {changed} default proposals")

    # ------------------------------------------------------------------
    # Batch clears
    # ------------------------------------------------------------------

    def clear_all_alignments(self) -> None:
        if self._state.project is None or self._state.atlas is None:
            return

        reply = QMessageBox.question(
            self._window,
            "Clear all alignments",
            "Clear every stored alignment, warp control point, and editable proposal, "
            "then restore VERSO's default proposal for all sections?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._window.confirm_discard_active_draft():
            return
        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        atlas = self._state.atlas
        if project is None or atlas is None:
            return
        if not warn_if_missing_dimensions(self._window, project.sections):
            return

        from verso.engine.anchoring import reset_in_progress_to_default_proposals

        changed = reset_in_progress_to_default_proposals(
            project.sections,
            atlas.shape,
            interpolation_axis=self._project.interpolation_axis,
            include_complete=True,
        )
        self._project.sync_position_mm(project.sections)
        self._project.write_project()
        self._state.notify_sections_changed()
        self._state.show_status(f"Cleared all alignments and restored {changed} default proposals")

    def clear_all_slice_masks(self) -> None:
        if self._state.project is None or not self._state.project.sections:
            return
        n = len(self._state.project.sections)
        reply = QMessageBox.question(
            self._window,
            "Clear all slice masks",
            f"Delete the slice mask for all {n} sections? This removes the PNG files from disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._window.confirm_discard_active_draft():
            return
        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        if project is None:
            return
        removed = 0
        for section in project.sections:
            old = section.preprocessing.slice_mask_path
            if old:
                with contextlib.suppress(OSError):
                    Path(old).unlink(missing_ok=True)
                removed += 1
            section.preprocessing.slice_mask_path = None
        self._project.write_project()
        self._state.notify_sections_changed()
        self._state.show_status(f"Cleared {removed} slice masks")

    def clear_all_manual_cps(self) -> None:
        """Batch: drop every hand-placed control point, keeping auto ones."""
        self._clear_all_cps(auto=False)

    def clear_all_auto_cps(self) -> None:
        """Batch: drop every auto-generated control point, keeping manual ones."""
        self._clear_all_cps(auto=True)

    def _clear_all_cps(self, *, auto: bool) -> None:
        if self._state.project is None or not self._state.project.sections:
            return
        n = len(self._state.project.sections)
        kind = "automatic" if auto else "manual"
        reply = QMessageBox.question(
            self._window,
            f"Clear all {kind} control points",
            f"Remove every {kind} warp control point from all {n} sections?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._window.confirm_discard_active_draft():
            return
        # Re-fetch after the confirm gate: a "Discard" reloads the project object.
        project = self._state.project
        if project is None:
            return
        cleared = 0
        for section in project.sections:
            cps = section.warp.control_points
            kept = [cp for cp in cps if cp.auto != auto]
            if len(kept) != len(cps):
                cleared += 1
            section.warp.control_points = kept
            if not kept:
                section.warp.status = AlignmentStatus.NOT_STARTED
            elif any(not cp.auto for cp in kept):
                section.warp.status = AlignmentStatus.COMPLETE
            else:
                section.warp.status = AlignmentStatus.IN_PROGRESS
        self._project.write_project()
        self._state.notify_sections_changed()
        self._state.show_status(f"Cleared {kind} control points on {cleared} sections")

    # ------------------------------------------------------------------
    # Automatic (elastix) control points
    # ------------------------------------------------------------------

    def auto_cp_unsupported_reason(self) -> str | None:
        """Why automatic control points are unavailable now, or None if they can run."""
        from verso.engine.elastix import auto_cp_unsupported_reason

        project = self._state.project
        if project is None:
            return "No project is open."
        return auto_cp_unsupported_reason(project.atlas.name)

    def _resolve_elastix_params(self) -> ElastixParams:
        project = self._state.project
        if project is not None and project.elastix_params is not None:
            return project.elastix_params
        return ElastixParams()

    def edit_elastix_params(self) -> None:
        from verso.gui.dialogs.elastix_params import ElastixParamsDialog

        project = self._state.project
        if project is None:
            return
        dialog = ElastixParamsDialog(self._resolve_elastix_params(), self._window)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            project.elastix_params = dialog.get_params()
            self._project.write_project()
            self._state.show_status("Saved automatic registration parameters")

    def auto_generate_warp_cps(self) -> None:
        """Generate control points for the current section (Warp view button)."""
        if self._state.project is None or self._state.atlas is None:
            return
        if not self._check_auto_cp_atlas():
            return
        section = self._state.current_section
        if section is None:
            return
        # Registration reads the section's mask + manual points from disk and
        # only uses the saved alignment, so unsaved edits are saved or discarded
        # first.
        if not self._window.confirm_discard_active_draft():
            return
        # Discard reloads the project (new section objects) and switches to
        # Overview, so there is no Warp editing session left to put the points into.
        if self._state.current_section is not section:
            return
        if not section.alignment.is_registered:
            QMessageBox.information(
                self._window,
                "No saved alignment",
                "Save this section's alignment in the Align view first. Automatic "
                "control points are only generated on a saved alignment.",
            )
            return
        self._auto_cp_batch = False
        self._run_auto_cp([section], "Generating control points…", self._on_single_auto_cp_done)

    def batch_auto_generate_warps(self) -> None:
        """Generate control points for every section with a saved alignment (Batch menu)."""
        if self._state.project is None or self._state.atlas is None:
            return
        if not self._check_auto_cp_atlas():
            return
        # Save or discard first, then list the sections: Discard reloads the
        # project, and Save can turn edited sections into saved alignments.
        if not self._window.confirm_discard_active_draft():
            return
        project = self._state.project
        if project is None or not project.sections:
            return
        registered = [s for s in project.sections if s.alignment.is_registered]
        if not registered:
            QMessageBox.information(
                self._window,
                "No saved alignments",
                "Save at least one section's alignment before generating control points.",
            )
            return
        skipped = len(project.sections) - len(registered)
        skipped_note = (
            f"\n\n{skipped} section(s) without a saved alignment will be skipped."
            if skipped
            else ""
        )
        reply = QMessageBox.question(
            self._window,
            "Auto-generate control points",
            f"Generate control points for {len(registered)} section(s) with a saved "
            "alignment? Existing automatic control points will be replaced; manual "
            f"points are kept.{skipped_note}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._auto_cp_batch = True
        self._run_auto_cp(
            registered,
            "Generating control points for all slices…",
            self._on_batch_auto_cp_done,
        )

    def _check_auto_cp_atlas(self) -> bool:
        """Return True if the atlas supports auto control points, else explain why not."""
        reason = self.auto_cp_unsupported_reason()
        if reason is None:
            return True
        QMessageBox.information(self._window, "Atlas not supported", reason)
        return False

    def _run_auto_cp(self, sections: list, message: str, on_done) -> None:
        project = self._state.project
        atlas = self._state.atlas
        if project is None or atlas is None:
            return
        self._auto_cp_job = BackgroundJob(
            self._window,
            AutoCPWorker(
                self._elastix_worker,
                list(sections),
                atlas,
                project.working_scale,
                self._resolve_elastix_params(),
            ),
            title="Automatic control points",
            message=message,
            modal=True,
            min_width=350,
        )
        # Recompute batch-action availability (auto_cp_busy is now True → disabled)
        # without a full refresh; running=False since DeepSlice is not running.
        self._state.deepslice_running_changed.emit(False)
        self._auto_cp_job.start(on_done, self._on_auto_cp_finished)

    def _on_single_auto_cp_done(self, completed: int, errors: list[str]) -> None:
        worker = self._auto_cp_job.worker if self._auto_cp_job is not None else None
        section = self._state.current_section
        n = 0
        if worker is not None and section is not None:
            cps = worker.results.get(section.id)
            if cps is not None:
                n = len(cps)
                # Deliver the result into the active Warp view's editing session
                # (undo stack + dirty draft): the one place this controller drives
                # a view directly, since it's a per-section edit, not a refresh.
                self._window._warp.apply_auto_control_points(cps)
        self._state.show_status(f"Generated {n} control points")
        warn_errors(
            self._window,
            "Some sections failed",
            errors,
            f"{len(errors)} sections could not be processed:",
        )

    def _on_batch_auto_cp_done(self, completed: int, errors: list[str]) -> None:
        import copy

        worker = self._auto_cp_job.worker if self._auto_cp_job is not None else None
        project = self._state.project
        total = 0
        if worker is not None and project is not None:
            by_id = {s.id: s for s in project.sections}
            for sid, cps in worker.results.items():
                section = by_id.get(sid)
                if section is None:
                    continue
                # Snapshot the last-saved warp before mutating so "Clear edits" /
                # "Discard all" can revert to the genuine baseline - this should work
                # as with the DeepSlice/batch worflows
                self._state.set_baseline(sid, "warp", copy.deepcopy(section.warp))
                manual = [cpy for cpy in section.warp.control_points if not cpy.auto]
                section.warp.control_points = manual + list(cps)
                total += len(cps)
                # Batch-generated control points are unsaved edits: flag each
                # section dirty again - same behaviour as batch wflows
                if section.warp.control_points:
                    self._state.mark_dirty(sid, "warp")
                else:
                    # No points at all: not a draft — drop the baseline we stashed.
                    self._state.pop_baseline(sid, "warp")
        self._state.notify_sections_changed()
        self._state.show_status(f"Generated {total} control points across {completed} sections")
        warn_errors(
            self._window,
            "Some sections failed",
            errors,
            f"{len(errors)} sections could not be processed:",
        )

    def _on_auto_cp_finished(self) -> None:
        self._auto_cp_job = None
        # Recompute batch-action availability now that the job is done.
        self._state.deepslice_running_changed.emit(False)
