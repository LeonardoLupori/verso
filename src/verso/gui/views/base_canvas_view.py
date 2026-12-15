"""Shared base for the editable canvas views (Prep / Align / Warp).

Owns the parts that were copy-pasted across the three views: the shallow undo
stack, the dirty-flag plumbing into AppState, and the save / revert / clear
skeletons.  Each view supplies the small view-specific pieces through the hook
methods below, so the "unsaved edits that survive navigation and revert to
last-saved" contract lives in exactly one place.  (The read-only Overview table
is not a canvas view and does not derive from this.)

Two concepts meet here; keep them distinct:

* The **undo stack** is transient per-view session history holding
  ``_capture_edit()`` values (an alignment, a control-point list, or a mask
  array).  It is reset on save/revert/clear, on section load and on entering
  the view, and never leaves the view.  (Unrelated to ``registration._SectionSnapshot``.)
  Each entry also holds whether the step was unsaved, and undo restores that as
  is: code that changes a step's unsaved flag or saved state while its view is
  shown must drop the history (``reset_undo``, or reload the section).
* The **saved steps** (``AppState.saved_steps``) are what the project file
  holds for a section's alignment and warp.  Save and Reset record into them;
  "Clear edits" returns to them (``_revert_to_saved()``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PyQt6.QtWidgets import QWidget

if TYPE_CHECKING:
    from verso.engine.model.project import Section
    from verso.gui.state import AppState


class BaseCanvasView(QWidget):
    """Base class for a canvas view whose edits are unsaved drafts.

    Subclasses set :attr:`STEP` (``"prep"`` / ``"align"`` / ``"warp"``) and
    implement the ``_``-prefixed hooks.  Everything else — the undo stack, the
    ``is_dirty`` / ``_set_dirty`` bridge to AppState, and the save/revert/clear
    flow — is provided here.
    """

    #: The draft step this view owns; used as the DraftStore key's second field.
    STEP: str = ""
    #: Shallow undo depth — a handful of steps is plenty for canvas editing.
    _UNDO_LIMIT: int = 10

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._undo_stack: list[tuple[Any, bool]] = []  # (edit, was it unsaved)

    # ------------------------------------------------------------------
    # Dirty flag (single source of truth is AppState / DraftStore)
    # ------------------------------------------------------------------

    def is_dirty(self) -> bool:
        section = self._current_section()
        return section is not None and self._state.is_dirty(section.id, self.STEP)

    def _set_dirty(self, dirty: bool) -> None:
        """Flip the current section's dirty flag for this step in AppState.

        ``mark_dirty`` / ``clear_dirty`` are idempotent and emit
        ``dirty_changed`` only on a real transition, which drives the save bar
        and filmstrip dot.
        """
        section = self._current_section()
        if section is None:
            return
        if dirty:
            self._state.mark_dirty(section.id, self.STEP)
        else:
            self._state.clear_dirty(section.id, self.STEP)

    # ------------------------------------------------------------------
    # Undo stack (transient per-view session history)
    # ------------------------------------------------------------------

    def undo(self) -> None:
        """Go back to before the last edit (Ctrl+Z): its state, and whether it was unsaved."""
        section = self._current_section()
        if section is None or not self._undo_stack:
            return
        self._end_edit_gesture()
        previous, was_dirty = self._undo_stack.pop()
        self._restore(previous)
        self._set_dirty(was_dirty)
        self._after_undo_restore()

    def _push_undo(self) -> None:
        """Snapshot the current edit, and whether it is unsaved, before a mutating change."""
        if self._current_section() is None:
            return
        self._undo_stack.append((self._capture_edit(), self.is_dirty()))
        if len(self._undo_stack) > self._UNDO_LIMIT:
            self._undo_stack.pop(0)

    def reset_undo(self) -> None:
        """Clear the undo history (save, Save all, revert, clear, section load, view entry)."""
        self._end_edit_gesture()
        self._undo_stack.clear()

    # ------------------------------------------------------------------
    # Save / revert / clear (identical flow; view-specific pieces are hooks)
    # ------------------------------------------------------------------

    def save(self) -> bool:
        """Commit the current draft to the section, marking it saved.

        Raises OSError when the draft cannot be written to disk; nothing is
        marked saved then.
        """
        section = self._current_section()
        if section is None:
            return False
        if not self._commit():
            return False
        self.reset_undo()
        self._set_dirty(False)
        self._state.record_view_saved(section, self.STEP)
        self._after_save()
        return True

    def revert(self) -> bool:
        """Discard unsaved edits, returning to what was last saved."""
        if self._current_section() is None:
            return False
        self._revert_to_saved()
        self.reset_undo()
        self._set_dirty(False)
        self._after_revert()
        return True

    def clear(self) -> bool:
        """Wipe this step's state back to default (and persist that wipe)."""
        section = self._current_section()
        if section is None:
            return False
        self._wipe()
        self.reset_undo()
        self._set_dirty(False)
        self._state.record_view_saved(section, self.STEP, reset=True)
        self._after_clear()
        return True

    # ------------------------------------------------------------------
    # Required hooks — each view implements these
    # ------------------------------------------------------------------

    def _current_section(self) -> Section | None:
        """The section this view is currently editing."""
        raise NotImplementedError

    def _capture_edit(self) -> Any:
        """Snapshot the current editable value for the undo stack."""
        raise NotImplementedError

    def _restore(self, snapshot: Any) -> None:
        """Apply an undo snapshot back onto the section and refresh the display."""
        raise NotImplementedError

    def _revert_to_saved(self) -> None:
        """Put what was last saved back into the section and refresh the display."""
        raise NotImplementedError

    def _commit(self) -> bool:
        """Persist the draft to the section/disk; return False to abort the save."""
        raise NotImplementedError

    def _wipe(self) -> None:
        """Reset this step's state to default (clear)."""
        raise NotImplementedError

    def has_persisted_state(self) -> bool:
        """Whether Clear has saved/non-default state to wipe (enables Reset).

        Public because :class:`~verso.gui.controllers.save_controller.SaveController`
        reads it to drive each save bar's Reset button.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Optional hooks — default no-ops
    # ------------------------------------------------------------------

    def has_unsaved_proposal(self) -> bool:
        """Whether the section shows an automatic proposal that Save would accept.

        Such a section has no unsaved edits, so only this view's Save button
        saves it; Save all leaves it a proposal.
        """
        return False

    def _end_edit_gesture(self) -> None:
        """Close any in-progress drag gesture before an undo / reset."""

    def _after_undo_restore(self) -> None:
        """Emit view signals after an undo restores a snapshot."""

    def _after_save(self) -> None:
        """Emit view signals after a successful save."""

    def _after_revert(self) -> None:
        """Emit view signals after a successful revert."""

    def _after_clear(self) -> None:
        """Emit view signals after a successful clear."""
