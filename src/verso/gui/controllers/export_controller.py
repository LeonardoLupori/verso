"""Owns the five export flows and their shared pre-flight/completion glue.

The heavy lifting lives in ``engine/io/export_images``, ``engine/io/export_stack``
and ``engine/io/quint_io``; this controller only drives the dialogs, progress
reporting and section selection. It reaches the loaded project/atlas and the
draft-discard prompt through the owning :class:`MainWindow`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QMessageBox, QProgressDialog

from verso.engine.constants import EXPORTS_DIRNAME
from verso.engine.settings import DIR_EXPORT
from verso.gui import file_dialogs
from verso.gui.utils import warn_errors

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    from verso.gui.main_window import MainWindow


class ExportController:
    """Drives QuickNII/VisuAlign, images-with-overlay and aligned-stack exports."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        self._state = window._state
        self._quant_job = None  # type: ignore[var-annotated]  # BackgroundJob[FunctionWorker]

    # ------------------------------------------------------------------
    # QuickNII / VisuAlign
    # ------------------------------------------------------------------

    def export_quicknii_xml(self) -> None:
        from verso.engine.io.quint_io import save_quicknii_xml

        self._export_quint(
            "Export QuickNII XML", "quicknii.xml", "XML files (*.xml)", save_quicknii_xml
        )

    def export_quicknii(self) -> None:
        from verso.engine.io.quint_io import save_quicknii

        self._export_quint(
            "Export QuickNII JSON", "quicknii.json", "JSON files (*.json)", save_quicknii
        )

    def export_visualign(self) -> None:
        from verso.engine.io.quint_io import save_visualign, visualign_unsupported_reason

        title = "Export VisuAlign JSON"
        project = self._state.project
        # Checked before the file dialog so no path is picked for nothing;
        # save_visualign enforces the same rule.
        reason = visualign_unsupported_reason(project.atlas.name) if project else None
        if reason is not None:
            QMessageBox.warning(self._window, title, reason)
            return
        self._export_quint(title, "visualign.json", "JSON files (*.json)", save_visualign)

    def _export_quint(
        self, title: str, default_suffix: str, file_filter: str, save_fn: Callable
    ) -> None:
        """Shared QuickNII/VisuAlign exporter: confirm, pick a path, write, offer PNGs.

        ``save_fn`` is one of the ``quint_io`` writers; they all share the
        ``(project, path)`` signature.
        """
        if not self._window.confirm_discard_active_draft():
            return
        project = self._state.project
        if project is None:
            return
        path = file_dialogs.save_file(
            self._window,
            title,
            f"{project.name}-{default_suffix}",
            file_filter,
            kind=DIR_EXPORT,
        )
        if not path:
            return
        save_fn(project, Path(path))
        _log.info("%s: wrote %d section(s) to %s", title, len(project.sections), path)
        self._maybe_create_pngs(path)

    def _maybe_create_pngs(self, export_path: str) -> None:
        """Offer to write the PNG copies QuickNII/VisuAlign read next to the export.

        Existing PNGs may predate a flip or channel change, so the offer is made
        even when none is missing, and writing replaces them.
        """
        project = self._state.project
        if project is None:
            return
        out_dir = Path(export_path).resolve().parent
        from verso.engine.io.quint_io import export_image_filename

        missing = [s for s in project.sections if not (out_dir / export_image_filename(s)).exists()]
        total = len(project.sections)
        if missing:
            title = "PNG images required"
            text = (
                f"QuickNII and VisuAlign require PNG image files.\n\n"
                f"{len(missing)} of {total} section images are not present as PNG "
                f"in the export folder.\n\n"
                f"Create PNG copies now? Existing copies are replaced."
            )
        else:
            title = "Update PNG images"
            text = (
                f"PNG copies of all {total} section images are already in the "
                f"export folder. They may be out of date if flips or channel "
                f"settings changed since they were written.\n\n"
                f"Replace them with fresh copies?"
            )
        reply = QMessageBox.question(
            self._window,
            title,
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            from verso.engine.io.quint_io import write_section_pngs
            from verso.gui.jobs import JobProgressDialog

            # Not cancellable: the PNGs are overwritten in place next to the JSON
            # just written, so a partial run would mix fresh and stale copies.
            progress = JobProgressDialog(
                "Creating PNG copies…",
                "PNG export",
                self._window,
                maximum=len(project.sections),
                min_width=320,
            )
            progress.show()
            try:
                write_section_pngs(project, out_dir, on_progress=self._progress_tick(progress))
            finally:
                progress.finish()

    # ------------------------------------------------------------------
    # Images with overlay / aligned stack
    # ------------------------------------------------------------------

    def export_images_with_overlay(self) -> None:
        """Open the export dialog and write the requested PNGs to disk."""
        from verso.engine.io.export_images import OVERLAY_USES, export_images_with_overlay
        from verso.gui.dialogs.export_images import ExportImagesDialog

        preflight = self._export_preflight()
        if preflight is None:
            return
        project, atlas, project_path = preflight

        dlg = ExportImagesDialog(
            n_selected=len(self._window._overview.selected_rows()),
            n_total=len(project.sections),
            rules_summary=self._rules_summary(project, OVERLAY_USES),
            parent=self._window,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        sections = self._select_export_sections(dlg, project)
        if sections is None or self._check_rules(project, sections, OVERLAY_USES) is None:
            return
        options = dlg.options()

        run = self._run_export(
            lambda tick, cancelled: export_images_with_overlay(
                sections,
                project,
                atlas,
                options,
                project_path.parent / EXPORTS_DIRNAME,
                on_progress=tick,
                should_cancel=cancelled,
            ),
            "Exporting images...",
            "Export images with atlas overlay",
            len(sections),
        )
        if run is not None:
            self._report_run(run, "Wrote the images to:")

    def export_aligned_stack(self) -> None:
        """Open the aligned-stack dialog and write the un-warped TIFF stack."""
        from verso.engine.io.export_stack import (
            ExportStackOptions,
            export_aligned_stack,
            stack_uses,
        )
        from verso.gui.dialogs.export_stack import ExportStackDialog

        preflight = self._export_preflight()
        if preflight is None:
            return
        project, atlas, project_path = preflight

        dlg = ExportStackDialog(
            n_selected=len(self._window._overview.selected_rows()),
            n_total=len(project.sections),
            rules_summary=self._rules_summary(project, stack_uses(ExportStackOptions())),
            parent=self._window,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        sections = self._select_export_sections(dlg, project)
        options = dlg.options()
        if sections is None or self._check_rules(project, sections, stack_uses(options)) is None:
            return

        run = self._run_export(
            lambda tick, cancelled: export_aligned_stack(
                sections,
                project,
                atlas,
                options,
                project_path.parent / EXPORTS_DIRNAME,
                on_progress=tick,
                should_cancel=cancelled,
            ),
            "Resampling sections...",
            "Export aligned section stack",
            len(sections),
        )
        if run is not None:
            self._report_run(run, "Wrote the aligned stack to:")

    # ------------------------------------------------------------------
    # Export rules
    # ------------------------------------------------------------------

    def edit_export_rules(self):
        """Open the export-rules editor and save the project if the rules changed.

        Returns the new :class:`~verso.engine.export_rules.ExportRules`, or None
        when nothing changed.
        """
        from verso.gui.dialogs.export_rules import ExportRulesDialog

        project = self._state.project
        if project is None:
            return None
        dlg = ExportRulesDialog(project.export_rules, self._window)
        if dlg.exec() != dlg.DialogCode.Accepted or dlg.rules() == project.export_rules:
            return None
        # Writing project.json also writes unsaved edits that live on the project
        # (warp points, flips), so they are saved or discarded first. Discard
        # reloads the project, so it is read again afterwards.
        if not self._window.confirm_discard_active_draft():
            return None
        project = self._state.project
        if project is None:
            return None
        project.export_rules = dlg.rules()
        self._window.sync_dependent_ui(write=True)
        return project.export_rules

    def _rules_summary(self, project, uses):
        """The one-line rules summary (with Change…) shown in an export dialog."""
        from verso.gui.dialogs.export_rules import RulesSummary

        return RulesSummary(project.export_rules, uses, self.edit_export_rules)

    def _check_rules(self, project, sections, uses):
        """Check the export rules before starting; explain and offer a way out if they stop it.

        Returns the :class:`~verso.engine.export_rules.ExportPlan`, or None when
        the export should not run. The engine export repeats this check; doing it
        here first shows the reason at once, before any progress dialog or job.
        The rules can be changed from the prompt and are then checked again.
        Every export saves or discards unsaved edits before this point, so
        changing the rules here never reloads the project.
        """
        from verso.engine.export_rules import ExportStopped, check_sections
        from verso.gui.dialogs.export_rules import (
            CHANGE_RULES,
            SHOW_SECTIONS,
            ask_after_export_stopped,
        )

        while True:
            try:
                return check_sections(sections, project.export_rules, uses)
            except ExportStopped as stopped:
                choice = ask_after_export_stopped(self._window, stopped)
                if choice == SHOW_SECTIONS:
                    self._window.show_sections_in_overview({s.id for s in stopped.sections})
                if choice != CHANGE_RULES or self.edit_export_rules() is None:
                    return None

    def _run_export(self, export, message: str, title: str, total: int):
        """Run an engine export behind a cancellable progress dialog.

        ``export(on_progress, should_cancel)`` calls the engine driver. Returns its
        :class:`~verso.engine.export_rules.ExportRun`, or None when it was
        cancelled or failed (after saying why).
        """
        from verso.engine.cancel import Cancelled

        progress = self._make_progress(message, title, total)
        try:
            return export(self._progress_tick(progress), progress.wasCanceled)
        except Cancelled:
            return None
        except Exception as exc:
            _log.exception("%s failed", title)
            QMessageBox.warning(self._window, title, f"The export failed:\n{exc}")
            return None
        finally:
            progress.close()

    def _report_run(self, run, done_message: str) -> None:
        """Tell the user how an export went: where it was written, errors, fallbacks."""
        if run.out_dir is None and not run.errors:
            QMessageBox.information(
                self._window,
                "Nothing exported",
                "Every section was skipped by the export rules, so nothing was written.",
            )
            return
        if run.errors:
            where = f"Wrote the other sections to:\n{run.out_dir}" if run.out_dir else ""
            warn_errors(
                self._window, "Export finished with errors", run.errors, f"{where}\n\nErrors:"
            )
            return
        message = f"{done_message}\n{run.out_dir}"
        notes = run.plan.fallback_notes()
        if notes:
            message += "\n\n" + "\n".join(notes)
        self._show_export_done(run.out_dir, message)

    # ------------------------------------------------------------------
    # Shared progress dialogs
    # ------------------------------------------------------------------

    def _make_progress(self, message: str, title: str, total: int) -> QProgressDialog:
        """A modal, cancellable 0..``total`` dialog, shown immediately."""
        from PyQt6.QtWidgets import QApplication

        progress = QProgressDialog(message, "Cancel", 0, total, self._window)
        progress.setWindowTitle(title)
        progress.setMinimumWidth(320)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setModal(True)
        progress.show()
        QApplication.processEvents()
        return progress

    @staticmethod
    def _progress_tick(progress: QProgressDialog) -> Callable[[int, int, str], None]:
        """A ``(done, total, name)`` callback that advances ``progress``.

        The label names only the section being worked on — the bar itself shows
        how far along the run is. The work runs on the UI thread here, so each
        tick pumps the event loop to keep the dialog painting.
        """
        from PyQt6.QtWidgets import QApplication

        message = progress.labelText()

        def tick(done: int, total: int, name: str) -> None:
            progress.setMaximum(total)
            progress.setValue(min(done, total))
            if name:
                progress.setLabelText(f"{message}\n{name}")
            QApplication.processEvents()

        return tick

    # ------------------------------------------------------------------
    # Shared pre-flight / selection / completion
    # ------------------------------------------------------------------

    def _export_preflight(self):
        """Confirm drafts and validate project/atlas/path before an export.

        Returns ``(project, atlas, project_path)`` when the export may proceed,
        or ``None`` (after showing the relevant warning) when it cannot.
        """
        if not self._window.confirm_discard_active_draft():
            return None
        project = self._state.project
        if project is None or not project.sections:
            QMessageBox.warning(self._window, "Export", "No project is loaded.")
            return None
        atlas = self._state.atlas
        if atlas is None:
            QMessageBox.warning(
                self._window, "Export", "The atlas is still loading. Try again in a moment."
            )
            return None
        if self._state.project_path is None:
            QMessageBox.warning(
                self._window,
                "Export",
                "Save the project to disk before exporting so VERSO knows where to "
                "write the exports folder.",
            )
            return None
        return project, atlas, self._state.project_path

    def _select_export_sections(self, dlg, project) -> list | None:
        """Map an export dialog's all/selected choice to a list of sections."""
        if dlg.export_all():
            sections = list(project.sections)
        else:
            sections = [project.sections[i] for i in self._window._overview.selected_rows()]
        if not sections:
            QMessageBox.warning(self._window, "Export", "No sections selected.")
            return None
        return sections

    # ------------------------------------------------------------------
    # Quantification (Export ▸ Quantify)
    # ------------------------------------------------------------------

    def quantify_intensity(self) -> None:
        """Open the intensity-quantification dialog and run it in the background."""
        self._quantify("intensity")

    def quantify_dots(self) -> None:
        self._quantify("dots")

    def quantify_area(self) -> None:
        self._quantify("area")

    def _quantify(self, kind: str) -> None:
        from verso.engine import quantify_area, quantify_dots, quantify_intensity
        from verso.engine.quantification import QUANTIFY_USES
        from verso.engine.quantification.aggregate import region_grouping_unsupported_reason
        from verso.gui.dialogs.quantify_dialog import QuantifyDialog

        preflight = self._export_preflight()
        if preflight is None:
            return
        project, atlas, project_path = preflight
        project_dir = project_path.parent

        titles = None
        if kind in ("area", "dots"):
            titles = self._annotation_titles(project_dir, kind)
            if not titles:
                label = "area annotations" if kind == "area" else "point series"
                QMessageBox.information(
                    self._window,
                    "Quantify",
                    f"This project has no {label} to quantify.\n\n"
                    "Create one in the Annotate view first.",
                )
                return

        dlg = QuantifyDialog(
            kind,
            channel_names=[c.name for c in project.channels],
            annotation_titles=titles,
            rules_summary=self._rules_summary(project, QUANTIFY_USES),
            grouping_unsupported_reason=region_grouping_unsupported_reason(project.atlas.name),
            parent=self._window,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        problem = dlg.validate()
        if problem:
            QMessageBox.warning(self._window, "Quantify", problem)
            return
        plan = self._check_rules(project, project.sections, QUANTIFY_USES)
        if plan is None:
            return

        out_base = project_dir / EXPORTS_DIRNAME
        options = dlg.quant_options()
        options.out_dir = str(out_base)

        # ``on_progress`` is the worker's progress signal: the engine calls it
        # once per section so the dialog can name the section being quantified.
        # ``should_cancel`` is the job's Cancel: the engine stops before the next
        # section, and writes nothing.
        if kind == "intensity":

            def run_fn(on_progress, should_cancel):
                return quantify_intensity(
                    project,
                    project_dir=project_dir,
                    atlas=atlas,
                    options=options,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )
        elif kind == "area":
            annotation = dlg.annotation()

            def run_fn(on_progress, should_cancel):
                return quantify_area(
                    project,
                    annotation,
                    project_dir=project_dir,
                    atlas=atlas,
                    options=options,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )
        else:  # dots
            annotation = dlg.annotation()
            intensity_channels = dlg.intensity_channels()
            diameter = dlg.dot_diameter()

            def run_fn(on_progress, should_cancel):
                return quantify_dots(
                    project,
                    annotation,
                    intensity_channels=intensity_channels,
                    dot_diameter_px=diameter,
                    project_dir=project_dir,
                    atlas=atlas,
                    options=options,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )

        self._launch_quantify(run_fn, out_base, kind, plan.fallback_notes())

    def _launch_quantify(self, run_fn, out_base: Path, kind: str, notes: list[str]) -> None:
        from verso.gui.jobs import BackgroundJob, FunctionWorker

        _log.info("Starting %s quantification → %s", kind, out_base)
        self._quant_job = BackgroundJob(
            self._window,
            FunctionWorker(run_fn),
            title="Quantification",
            message=f"Running {kind} quantification…",
            # BackgroundJob wires FunctionWorker.progress into the dialog: the bar
            # advances per section and the label names the one being quantified.
            min_width=320,
            cancellable=True,
        )
        self._quant_job.start(
            lambda _result: self._show_export_done(
                out_base,
                f"{kind.capitalize()} quantification complete.\n\n"
                f"CSV files were written under:\n{out_base}"
                + "".join(f"\n\n{note}" for note in notes),
            ),
            self._on_quantify_finished,
            self._on_quantify_error,
        )

    def _on_quantify_finished(self) -> None:
        self._quant_job = None

    def _on_quantify_error(self, exc: Exception) -> None:
        QMessageBox.warning(self._window, "Quantification could not run", str(exc))

    @staticmethod
    def _annotation_titles(project_dir: Path, kind: str) -> list[str]:
        """Titles of annotations of ``kind`` (``"area"``/``"dots"``) without loading points."""
        import json

        from verso.engine.io.annotation_io import annotations_dir
        from verso.engine.model.annotation import AREA, POINT_SERIES

        want = AREA if kind == "area" else POINT_SERIES
        root = annotations_dir(project_dir)
        titles: list[str] = []
        if not root.exists():
            return titles
        for child in sorted(root.iterdir()):
            meta_path = child / "annotation.json"
            if not (child.is_dir() and meta_path.exists()):
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if str(meta.get("type", POINT_SERIES)) == want and meta.get("title"):
                titles.append(str(meta["title"]))
        return titles

    def _show_export_done(self, out_dir: Path, message: str) -> None:
        """Completion box with an "Open folder" shortcut to the export dir.

        ``exports/`` is created by whichever writer produces the first file, so a
        run that wrote nothing (a quantification with no tables) leaves it
        absent. The button is offered only when the folder really exists, rather
        than opening a path that is not there.
        """
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices

        box = QMessageBox(self._window)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Export complete")
        box.setText(message)
        open_btn = (
            box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
            if out_dir.exists()
            else None
        )
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if open_btn is not None and box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))
