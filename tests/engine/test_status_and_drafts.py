"""Unit tests for the per-step status helper and draft persistence ops."""

from __future__ import annotations

import numpy as np
import pytest

from fakes import make_section
from verso.engine.drafts import (
    commit_alignment,
    commit_prep_draft,
    commit_warp,
    reset_alignment,
)
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.status import section_step_color, section_step_status
from verso.engine.preprocessing import load_mask

# A valid (non-degenerate) anchoring for sections that need a plane.
_PLANE = [1.0, 2.0, 3.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0]

_GRAY = AlignmentStatus.NOT_STARTED
_YELLOW = AlignmentStatus.IN_PROGRESS
_GREEN = AlignmentStatus.COMPLETE


def _cp(auto: bool = False) -> ControlPoint:
    return ControlPoint(0, 0, 0, 0, auto=auto)


# ---------------------------------------------------------------------------
# section_step_status
# ---------------------------------------------------------------------------


def test_dirty_is_in_progress_for_prep_and_align_whatever_is_saved():
    blank = make_section()
    saved = make_section(plane=_PLANE, mask_path="m.png")
    for section in (blank, saved):
        for step in ("prep", "align"):
            assert section_step_status(section, step, dirty=True) == _YELLOW


def test_warp_empty_is_gray_even_when_dirty():
    # Removing the last control point keeps the step dirty but it must read gray.
    assert section_step_status(make_section(), "warp", dirty=True) == _GRAY
    assert section_step_status(make_section(cps=[_cp()]), "warp", dirty=True) == _YELLOW


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, _GRAY),
        ({"mask_path": "m.png"}, _GREEN),
        # A flip is a state, not a task: it does not make Prep done.
        ({"flip_h": True, "flip_v": True}, _GRAY),
    ],
)
def test_prep_status_from_saved_state(kwargs, expected):
    assert section_step_status(make_section(**kwargs), "prep", dirty=False) == expected


def test_align_status_green_only_when_saved():
    # An interpolated/proposed plane is not a user save → gray, not green.
    proposal = make_section(plane=_PLANE, saved=False)
    assert section_step_status(proposal, "align", dirty=False) == _GRAY
    assert section_step_status(make_section(plane=_PLANE), "align", dirty=False) == _GREEN


def test_warp_status_green_with_control_points():
    assert section_step_status(make_section(cps=[_cp()]), "warp", dirty=False) == _GREEN
    assert section_step_status(make_section(), "warp", dirty=False) == _GRAY


def test_warp_auto_only_is_yellow_until_accepted():
    # A purely auto-generated (elastix) warp is a proposal awaiting review.
    auto = make_section(cps=[_cp(auto=True)])
    assert section_step_status(auto, "warp", dirty=False) == _YELLOW

    # Saving accepts the proposal (status → COMPLETE) → green.
    auto.warp.status = AlignmentStatus.COMPLETE
    assert section_step_status(auto, "warp", dirty=False) == _GREEN

    # One hand-placed point makes the warp user-owned → green.
    mixed = make_section(cps=[_cp(auto=True), _cp(auto=False)])
    assert section_step_status(mixed, "warp", dirty=False) == _GREEN


def test_unknown_step_is_gray():
    section = make_section(plane=_PLANE, mask_path="m.png", cps=[_cp()])
    assert section_step_status(section, "export", dirty=False) == _GRAY


def test_step_color_is_the_traffic_light_of_the_status():
    section = make_section(plane=_PLANE)
    assert section_step_color(section, "align", dirty=False) == "#4CAF50"
    assert section_step_color(section, "align", dirty=True) == "#E6A817"
    assert section_step_color(section, "warp", dirty=False) == "#888888"


# ---------------------------------------------------------------------------
# commit_alignment / commit_warp / reset_alignment
# ---------------------------------------------------------------------------


def test_commit_alignment_promotes_the_live_plane_to_saved():
    section = make_section(plane=_PLANE, saved=False)
    assert commit_alignment(section) is True
    assert section.alignment.status == AlignmentStatus.COMPLETE
    assert section.alignment.stored_anchoring == _PLANE
    assert section.alignment.current_anchoring == _PLANE
    assert section.alignment.is_registered
    # The saved plane is its own list: a later edit does not change it.
    section.alignment.current_anchoring[0] = 99.0
    assert section.alignment.stored_anchoring == _PLANE


def test_commit_alignment_noop_on_zero_plane():
    section = make_section()
    assert commit_alignment(section) is False
    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.stored_anchoring is None


def test_commit_warp_empty_resets_to_not_started():
    # A warp with no control points is not a finished warp: it resets to
    # NOT_STARTED even when a usable plane exists, matching the per-view save.
    section = make_section(plane=_PLANE)
    section.warp.status = AlignmentStatus.COMPLETE
    assert commit_warp(section) is False
    assert section.warp.status == AlignmentStatus.NOT_STARTED


def test_commit_warp_requires_usable_plane():
    section = make_section(cps=[_cp()])
    assert commit_warp(section) is False
    assert section.warp.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.stored_anchoring is None

    # A status flag is not a plane: only a saved, valid one counts.
    section.alignment.status = AlignmentStatus.COMPLETE
    assert commit_warp(section) is False
    assert section.warp.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.stored_anchoring is None

    section = make_section(plane=_PLANE, cps=[_cp()])
    assert commit_warp(section) is True
    assert section.warp.status == AlignmentStatus.COMPLETE


def test_commit_warp_promotes_proposal_plane():
    # A warp placed on an uncommitted (e.g. series_interpolation) plane must promote
    # that plane to COMPLETE so the next save's interpolation can't overwrite it.
    section = make_section(plane=_PLANE, saved=False, cps=[_cp()])
    assert commit_warp(section) is True
    assert section.warp.status == AlignmentStatus.COMPLETE
    assert section.alignment.status == AlignmentStatus.COMPLETE
    assert section.alignment.stored_anchoring == _PLANE


def test_commit_warp_saves_an_unsaved_edit_of_a_saved_plane():
    # The points were placed on the edited plane, so it is saved with them (#120).
    section = make_section(plane=_PLANE, cps=[_cp()])
    edited = [v + 1.0 for v in _PLANE]
    section.alignment.current_anchoring = list(edited)
    assert commit_warp(section) is True
    assert section.warp.status == AlignmentStatus.COMPLETE
    assert section.alignment.stored_anchoring == edited
    assert not section.alignment.has_unsaved_plane_edits


def test_reset_alignment_resets_everything():
    section = make_section(plane=_PLANE, cps=[_cp()])
    section.alignment.source = "manual"
    section.alignment.position_mm = -1.5
    section.warp.status = AlignmentStatus.COMPLETE

    reset_alignment(section)

    assert section.alignment.current_anchoring == [0.0] * 9
    assert section.alignment.stored_anchoring is None
    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert section.alignment.source is None
    assert section.alignment.position_mm is None
    assert section.warp.control_points == []
    assert section.warp.status == AlignmentStatus.NOT_STARTED


# ---------------------------------------------------------------------------
# commit_prep_draft
# ---------------------------------------------------------------------------


def test_commit_prep_draft_writes_the_mask_and_leaves_the_alignment(tmp_path):
    """Flips wipe the alignment when they are toggled, not when the draft is saved:
    saving a mask must keep an alignment the user (re)did after flipping."""
    section = make_section(
        original_path=str(tmp_path / "img.png"),
        thumbnail_path=str(tmp_path / "thumbnails" / "img.tif"),
        plane=_PLANE,
        cps=[_cp()],
        flip_h=True,
    )
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 1:4] = True

    commit_prep_draft(section, mask)

    written = tmp_path / "masks" / "img-slice-mask.png"
    assert section.preprocessing.slice_mask_path == str(written)
    np.testing.assert_array_equal(load_mask(written, shape=(4, 6)), mask)
    assert section.alignment.registered_anchoring == _PLANE
    assert len(section.warp.control_points) == 1
    assert section.preprocessing.flip_horizontal is True


def test_commit_prep_draft_none_mask_writes_nothing(tmp_path):
    """A flip-only save passes mask=None: no file, no folder, path untouched."""
    section = make_section(
        original_path=str(tmp_path / "img.png"),
        thumbnail_path=str(tmp_path / "thumbnails" / "img.tif"),
        plane=_PLANE,
    )
    commit_prep_draft(section, None)
    assert section.preprocessing.slice_mask_path is None
    assert not (tmp_path / "masks").exists()
    assert section.alignment.registered_anchoring == _PLANE
