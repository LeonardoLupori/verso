"""Shared application state passed between MainWindow and views."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from verso.engine.drafts import SavedSteps
from verso.gui.draft_store import DraftStore
from verso.gui.utils import require

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from verso.engine.atlas import AtlasVolume
    from verso.engine.model.project import Project, Section


class _AtlasLoader(QThread):
    """Builds one :class:`AtlasVolume` on its own thread (downloading it on first use).

    The result is left in ``atlas`` (or ``error``) for whoever handles
    ``finished``, which Qt delivers on the UI thread once ``run`` has returned.
    """

    def __init__(self, atlas_name: str, parent: QObject) -> None:
        super().__init__(parent)
        self.atlas_name = atlas_name
        self.atlas: AtlasVolume | None = None
        self.error = ""

    def run(self) -> None:
        try:
            from verso.engine.atlas import AtlasVolume

            self.atlas = AtlasVolume(self.atlas_name)
        except Exception as exc:
            _log.exception("Atlas load failed for %r", self.atlas_name)
            self.error = str(exc)


class AppState(QObject):
    """Observable container for the currently loaded project and selection."""

    project_changed = pyqtSignal()
    section_changed = pyqtSignal(int)
    # The project's atlas: atlas_loading(name) when a load starts, then
    # atlas_changed when it is ready or atlas_error(message) if it failed.
    # A request for the atlas already loaded emits only atlas_changed,
    # synchronously from inside load_atlas.
    atlas_loading = pyqtSignal(str)
    atlas_changed = pyqtSignal()
    atlas_error = pyqtSignal(str)
    dirty_changed = pyqtSignal(str, str)  # (section_id, step) — edit registry change
    # "Series content/status changed across one or more sections; re-render
    # dependent UI." Distinct from section_changed(int), which is selection.
    # Controllers emit this after mutating the model instead of poking the window.
    sections_changed = pyqtSignal()
    status_message = pyqtSignal(str)  # transient status-bar text
    # The section *list* changed (add/remove/reorder): on top of what
    # sections_changed asks for, the filmstrip tiles must be rebuilt.
    structure_changed = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._project_path: Path | None = None
        self._section_index: int = 0
        self._atlas: AtlasVolume | None = None
        # The atlas the open project needs, and the one load running (possibly
        # still for an earlier project); see load_atlas.
        self._wanted_atlas: str | None = None
        self._atlas_loader: _AtlasLoader | None = None
        # Persistent unsaved-edit bookkeeping (dirty flags, resident prep-mask
        # drafts) lives in one store keyed by (id, step). Its dirty_changed is
        # forwarded as this object's own signal.
        self._drafts = DraftStore(self)
        # What the project file holds for each section's alignment and warp
        # (unless project_file_outdated); taken whenever a project is loaded.
        self._saved_steps: SavedSteps | None = None
        # True while the project file may lack changes saved in memory (a write
        # of it failed, or a Save all did not finish); a successful write of it
        # clears it.
        self.project_file_outdated = False
        self._drafts.dirty_changed.connect(self.dirty_changed)

    # ------------------------------------------------------------------
    # Project
    # ------------------------------------------------------------------

    @property
    def project(self) -> Project | None:
        return self._project

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    def load_project(self, project: Project, path: Path | None = None) -> None:
        _log.info(
            "Project loaded: %s (%d section(s), atlas=%s, working_scale=%.4f)",
            path,
            len(project.sections),
            project.atlas.name,
            project.working_scale,
        )
        self._project = project
        self._project_path = path.absolute() if path is not None else None
        self._section_index = 0
        self._drafts.clear_all()
        self._saved_steps = SavedSteps(project)
        self.project_file_outdated = False
        self.project_changed.emit()
        self.section_changed.emit(0)

    def set_project_path(self, path: Path | None) -> None:
        self._project_path = path.absolute() if path is not None else None

    # ------------------------------------------------------------------
    # UI notifications (let controllers signal the window without a back-ref)
    # ------------------------------------------------------------------

    def notify_sections_changed(self) -> None:
        """Signal that series content/status changed; dependent UI should refresh."""
        self.sections_changed.emit()

    def show_status(self, message: str) -> None:
        """Post transient text to the status bar."""
        self.status_message.emit(message)

    # ------------------------------------------------------------------
    # Edit registry (persistent unsaved-edit tracking) — delegates to DraftStore
    # ------------------------------------------------------------------

    def mark_dirty(self, section_id: str, step: str) -> None:
        """Flag a section/step as having unsaved edits."""
        self._drafts.mark_dirty(section_id, step)

    def clear_dirty(self, section_id: str, step: str) -> None:
        """Clear the unsaved-edit flag for a section/step (e.g. after save)."""
        self._drafts.clear_dirty(section_id, step)

    def is_dirty(self, section_id: str, step: str) -> bool:
        return self._drafts.is_dirty(section_id, step)

    def any_dirty(self) -> bool:
        return self._drafts.any_dirty()

    def forget_section(self, section_id: str) -> None:
        """Drop all edit bookkeeping for a section being removed from the project."""
        self._drafts.forget_section(section_id)

    def dirty_sections(self) -> list[tuple[Section, set[str]]]:
        """Return (section, {dirty steps}) for every section with unsaved edits."""
        if self._project is None:
            return []
        by_id = {s.id: s for s in self._project.sections}
        grouped: dict[str, set[str]] = {}
        for section_id, step in self._drafts.dirty_keys():
            if section_id in by_id:
                grouped.setdefault(section_id, set()).add(step)
        return [(by_id[sid], steps) for sid, steps in grouped.items()]

    # ------------------------------------------------------------------
    # Saved steps (what the project file holds; "Clear edits" returns to them)
    # ------------------------------------------------------------------

    @property
    def saved_steps(self) -> SavedSteps:
        """The last-saved alignment and warp of every section (a project must be open)."""
        return require(self._saved_steps)

    def record_saved(self, section: Section, *steps: str) -> None:
        """Take the live ``steps`` ("align", "warp") of ``section`` as its saved ones."""
        self.saved_steps.record(section, *steps)
        for step in steps:
            self._drafts.clear_dirty(section.id, step)

    def record_view_saved(self, section: Section, step: str, *, reset: bool = False) -> None:
        """Record what a Save (or Reset) pressed in the ``step`` view just saved for ``section``."""
        if step == "align":
            # A plane replaced by a proposal had its points emptied with it, and
            # Reset wipes both, so a warp without unsaved edits is saved with
            # the plane. Unsaved control points stay unsaved.
            both = reset or not self.is_dirty(section.id, "warp")
            self.record_saved(section, *(("align", "warp") if both else ("align",)))
        elif step == "warp":
            # Saving points saves the plane under them, if one is really saved.
            alignment = section.alignment
            plane_saved = (
                not reset and alignment.is_registered and not alignment.has_unsaved_plane_edits
            )
            self.record_saved(section, *(("warp", "align") if plane_saved else ("warp",)))
        # "prep": nothing to record; preprocessing is written as it is.

    def record_all_saved(self) -> None:
        """Everything on screen is saved (Save all, batch clears): take it all as saved."""
        self._saved_steps = SavedSteps(require(self._project))

    # ------------------------------------------------------------------
    # Working payloads (resident in RAM until saved) — Prep's slice mask
    # ------------------------------------------------------------------

    def get_working(self, section_id: str, step: str) -> object | None:
        return self._drafts.get_working(section_id, step)

    def set_working(self, section_id: str, step: str, payload: object) -> None:
        self._drafts.set_working(section_id, step, payload)

    def pop_working(self, section_id: str, step: str) -> object | None:
        return self._drafts.pop_working(section_id, step)

    # ------------------------------------------------------------------
    # Section selection
    # ------------------------------------------------------------------

    @property
    def section_index(self) -> int:
        return self._section_index

    @property
    def current_section(self) -> Section | None:
        if self._project is None or not self._project.sections:
            return None
        return self._project.sections[self._section_index]

    def set_section(self, index: int) -> None:
        if self._project is None:
            return
        index = max(0, min(index, len(self._project.sections) - 1))
        if index != self._section_index:
            self._section_index = index
            self.section_changed.emit(index)

    def reselect(self, section: Section | None) -> None:
        """Keep ``section`` current after the section list changed.

        Points the current index at its row in the list as it is now, or keeps
        the old index (clamped to the list) when the section is gone. Emits
        nothing: the caller announces the new list with ``structure_changed``,
        whose slot shows the current section.
        """
        if self._project is None:
            return
        sections = self._project.sections
        for index, candidate in enumerate(sections):
            if candidate is section:
                self._section_index = index
                return
        self._section_index = max(0, min(self._section_index, len(sections) - 1))

    # ------------------------------------------------------------------
    # Atlas
    # ------------------------------------------------------------------

    @property
    def atlas(self) -> AtlasVolume | None:
        return self._atlas

    @property
    def is_loading_atlas(self) -> bool:
        return self._atlas_loader is not None

    def load_atlas(self, atlas_name: str) -> None:
        """Load the project's atlas in a background thread so the UI stays responsive.

        One load runs at a time and is never interrupted: BrainGlobe would take
        a partly downloaded atlas for a complete one. A request made while
        another load runs waits for it to finish; only the latest request is
        kept, and the result of a load nobody wants any more is dropped.

        The atlas already loaded is kept (e.g. when Discard reloads the project,
        or another project on the same atlas is opened): ``atlas_changed`` is
        emitted at once so the new project's atlas setup runs.
        """
        # A loaded atlas is the one last asked for, and no load is running or
        # queued (each request clears it; it is set only when the wanted load
        # finishes), so there is nothing to start or supersede.
        if self._atlas is not None and self._atlas.atlas_name == atlas_name:
            self.atlas_changed.emit()
            return
        self._atlas = None
        self._wanted_atlas = atlas_name
        self.atlas_loading.emit(atlas_name)
        if self._atlas_loader is None:
            self._start_atlas_load(atlas_name)

    def _start_atlas_load(self, atlas_name: str) -> None:
        loader = _AtlasLoader(atlas_name, self)
        loader.finished.connect(self._on_atlas_load_finished)
        self._atlas_loader = loader
        loader.start()

    def _on_atlas_load_finished(self) -> None:
        """Hand over the finished load if it is still wanted, else load the wanted atlas.

        Deciding only here, once the thread has stopped, means a request made
        at any moment of a load is honoured: by its result or by the next load.
        """
        loader = self._atlas_loader
        self._atlas_loader = None
        loader.deleteLater()
        if loader.atlas_name == self._wanted_atlas:
            if loader.atlas is not None:
                self._atlas = loader.atlas
                self.atlas_changed.emit()
            else:
                self.atlas_error.emit(loader.error)
        elif self._wanted_atlas is not None:
            self._start_atlas_load(self._wanted_atlas)

    def shutdown(self) -> None:
        """Wait for a running atlas load to finish. Must be called before destruction.

        The load is not interrupted (see :meth:`load_atlas`), and no queued
        request starts after it.
        """
        self._wanted_atlas = None
        if self._atlas_loader is not None:
            self._atlas_loader.wait()
