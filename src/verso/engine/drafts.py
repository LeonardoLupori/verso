"""Unsaved-edit (draft) data and the operations that persist them.

This module holds the pure-engine side of the persistent unsaved-edits model:

- :func:`commit_prep_draft` — write an unsaved slice mask to disk.
- :func:`commit_alignment` / :func:`commit_warp` — promote in-memory align/warp
  edits to their saved state.
- :func:`reset_alignment` — reset a section's alignment + warp to default.
- :class:`SavedSteps` — the last-saved alignment and warp of every section,
  which is what the project file holds while the live ones carry unsaved edits.
- mask path helpers shared by the GUI and the save path.

None of this imports Qt, so it stays usable from scripts and tests.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np

from verso.engine.constants import MASKS_DIRNAME
from verso.engine.model.alignment import Alignment, AlignmentStatus, WarpState
from verso.engine.model.project import Project, Section, write_project_json
from verso.engine.preprocessing import save_mask

_log = logging.getLogger(__name__)

# Step name (as in the GUI's edit registry) -> the Section attribute and JSON key.
_STEP_KEYS = {"align": "alignment", "warp": "warp"}


def slice_mask_path_for(section: Section) -> Path:
    """Canonical on-disk path for a section's slice mask PNG.

    ``masks/{file_stem}-slice-mask.png`` (see :attr:`Section.file_stem`).
    """
    masks_dir = Path(section.thumbnail_path).parent.parent / MASKS_DIRNAME
    return masks_dir / f"{section.file_stem}-slice-mask.png"


def reset_alignment(section: Section) -> None:
    """Reset a section's alignment + warp back to the un-registered default.

    Clears both the live and saved planes and the dependent warp. Used wherever
    a registration must be discarded: a flip changing the image coordinate frame
    (so the old plane no longer applies), the Align view's Reset, and reversing
    the proposal series before any alignment is stored.
    """
    section.alignment.current_anchoring = [0.0] * 9
    section.alignment.position_mm = None
    section.alignment.status = AlignmentStatus.NOT_STARTED
    section.alignment.source = None
    section.alignment.stored_anchoring = None
    section.warp.control_points.clear()
    section.warp.status = AlignmentStatus.NOT_STARTED


def commit_prep_draft(section: Section, mask: np.ndarray | None) -> None:
    """Write an unsaved slice *mask* to disk and update the preprocessing path.

    ``mask`` is the section's in-progress slice mask (``None`` when only flips
    changed, in which case there is nothing to write — flips live on
    ``section.preprocessing`` and are persisted with the project).

    A flip invalidates the alignment **at the moment the user toggles it** (the
    GUI wipes the alignment + warp then), not here — so committing a prep draft
    only writes the mask and never touches the alignment.  This keeps an
    alignment the user (re)did *after* a flip from being clobbered when the flip
    is later saved.
    """
    if mask is not None:
        path = slice_mask_path_for(section)
        save_mask(mask, path)
        section.preprocessing.slice_mask_path = str(path)


def commit_alignment(section: Section) -> bool:
    """Promote the live anchoring to the saved plane (status COMPLETE).

    No-op (returns False) when the section has no usable anchoring yet.
    """
    if not section.alignment.has_current_anchoring:
        return False
    section.alignment.stored_anchoring = list(section.alignment.current_anchoring)
    section.alignment.status = AlignmentStatus.COMPLETE
    return True


def commit_warp(section: Section) -> bool:
    """Mark the section's warp saved, committing its alignment plane too.

    An **empty** warp (no control points) is not a finished warp, so it resets to
    NOT_STARTED (matching the per-view Warp save) and returns False.

    Placing control points means the user accepted the section's affine plane,
    so the plane is saved via :func:`commit_alignment` unless the section already
    has a saved one (``is_registered``).  Without this the next save's
    auto-interpolation would treat the plane as unfinished, re-guess it, and
    leave the warp sitting on a different plane.  Returns False without
    promoting to COMPLETE when there are no control points, or when there is no
    usable plane to commit (a zero/empty anchoring).
    """
    if not section.warp.control_points:
        section.warp.status = AlignmentStatus.NOT_STARTED
        return False
    if not section.alignment.is_registered and not commit_alignment(section):
        return False
    section.warp.status = AlignmentStatus.COMPLETE
    return True


def _live_steps(section: Section) -> dict[str, Any]:
    """The section's alignment and warp as they are now, as independent JSON dicts."""
    return {key: copy.deepcopy(getattr(section, key).to_dict()) for key in _STEP_KEYS.values()}


class SavedSteps:
    """The last-saved alignment and warp of every section of a project.

    The GUI edits sections in place, so the alignment or warp of a section can
    hold unsaved edits, or a wipe of saved work that was not saved itself. This
    keeps what was last saved for each section: it is what the project file
    contains for them (:meth:`save`) and what "Clear edits" returns to
    (:meth:`alignment`, :meth:`warp`).

    A step is ``"align"`` or ``"warp"``, as in the GUI's edit registry. A
    section's preprocessing is not kept here: flips and the mask path are
    written whenever they change, so the live value is always the saved one.

    Args:
        project: The project as loaded or just written; every section's
            alignment and warp are taken as saved.
    """

    def __init__(self, project: Project) -> None:
        self._steps: dict[str, dict[str, Any]] = {
            section.id: _live_steps(section) for section in project.sections
        }

    def record(self, section: Section, *steps: str) -> None:
        """Take the section's live ``steps`` as its saved ones.

        Args:
            section: The section whose steps were just saved. A section added
                to the project is recorded once with both steps.
            steps: ``"align"`` and/or ``"warp"``; at least one.

        Raises:
            ValueError: If no step is given.
        """
        if not steps:
            raise ValueError("record() needs at least one step")
        live = _live_steps(section)
        saved = self._steps.setdefault(section.id, live)
        for step in steps:
            key = _STEP_KEYS[step]
            saved[key] = live[key]

    def forget(self, section_id: str) -> None:
        """Drop a section that was removed from the project (its id may be reused)."""
        self._steps.pop(section_id, None)

    def alignment(self, section: Section) -> Alignment:
        """A new :class:`Alignment` equal to the section's saved one."""
        return Alignment.from_dict(copy.deepcopy(self._saved(section)["alignment"]))

    def warp(self, section: Section) -> WarpState:
        """A new :class:`WarpState` equal to the section's saved one."""
        return WarpState.from_dict(self._saved(section)["warp"])

    def to_dict(self, project: Project) -> dict[str, Any]:
        """``project.to_dict()`` with each section's alignment and warp as last saved.

        The returned dict shares the saved step dicts; treat it as read-only.
        """
        data = project.to_dict()
        for section, section_data in zip(project.sections, data["sections"], strict=True):
            section_data.update(self._saved(section))
        return data

    def save(self, project: Project, path: Path) -> None:
        """Write the project file: live settings and metadata, saved alignment and warp."""
        write_project_json(self.to_dict(project), path)

    def _saved(self, section: Section) -> dict[str, Any]:
        saved = self._steps.get(section.id)
        if saved is None:
            # Never blocks a save: a section nobody recorded is written as it is.
            _log.warning("Section %s has no saved steps on record; writing it live", section.id)
            return _live_steps(section)
        return saved


__all__ = [
    "SavedSteps",
    "commit_alignment",
    "commit_prep_draft",
    "commit_warp",
    "reset_alignment",
    "slice_mask_path_for",
]
