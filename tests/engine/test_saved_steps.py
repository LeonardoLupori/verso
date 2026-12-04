"""``SavedSteps``: the project file holds the last-saved alignment and warp.

The GUI edits sections in place. ``SavedSteps`` keeps what was last saved for
each section, so a project write never carries an unsaved edit of another
section or step, nor an unsaved wipe of saved work (issue #77).
"""

from __future__ import annotations

import logging

import pytest

from fakes import CORONAL_25UM, make_section
from verso.engine.drafts import SavedSteps, commit_alignment, reset_alignment
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, Project

_OTHER_PLANE = [0.0, 300.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]


def _project() -> Project:
    """``a`` has a saved plane and one saved point; ``b`` carries only a proposal."""
    a = make_section("a", 1, plane=CORONAL_25UM, cps=[ControlPoint(5.0, 5.0, 7.0, 7.0)])
    a.warp.status = AlignmentStatus.COMPLETE
    b = make_section("b", 2, plane=_OTHER_PLANE, saved=False)
    return Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=[a, b])


def _section_data(data: dict, section_id: str) -> dict:
    return next(s for s in data["sections"] if s["id"] == section_id)


def test_unsaved_alignment_and_warp_edits_stay_out_of_the_file():
    project = _project()
    a, b = project.sections
    saved = SavedSteps(project)
    before = project.to_dict()

    a.warp.control_points[0].dst_x = 123.0  # an unsaved drag
    a.warp.control_points.append(ControlPoint(1.0, 2.0, 3.0, 4.0))
    commit_alignment(b)  # promoted in memory, never recorded

    data = saved.to_dict(project)
    assert _section_data(data, "a")["warp"] == _section_data(before, "a")["warp"]
    assert _section_data(data, "b")["alignment"] == _section_data(before, "b")["alignment"]
    assert "anchoring" not in _section_data(data, "b")["alignment"]


def test_an_unsaved_wipe_of_saved_work_stays_out_of_the_file():
    project = _project()
    a = project.sections[0]
    saved = SavedSteps(project)

    reset_alignment(a)  # what a flip or a proposal does to the live section

    section_data = _section_data(saved.to_dict(project), "a")
    assert section_data["alignment"]["anchoring"] == CORONAL_25UM
    assert len(section_data["warp"]["control_points"]) == 1


def test_settings_metadata_and_preprocessing_are_written_as_they_are():
    project = _project()
    a = project.sections[0]
    saved = SavedSteps(project)

    project.cp_size = 3
    a.slice_index = 7
    a.preprocessing.flip_horizontal = True

    data = saved.to_dict(project)
    assert data["cp_size"] == 3
    assert _section_data(data, "a")["slice_index"] == 7
    assert _section_data(data, "a")["preprocessing"]["flip_horizontal"] is True


def test_record_takes_only_the_named_steps_of_that_section():
    project = _project()
    a, b = project.sections
    saved = SavedSteps(project)
    a.warp.control_points[0].dst_x = 123.0
    reset_alignment(b)

    saved.record(a, "warp")

    data = saved.to_dict(project)
    assert _section_data(data, "a")["warp"]["control_points"][0]["dst_x"] == 123.0
    assert _section_data(data, "a")["alignment"]["anchoring"] == CORONAL_25UM
    assert _section_data(data, "b")["alignment"]["status"] == "in_progress"  # b not recorded


def test_record_needs_a_step():
    project = _project()
    with pytest.raises(ValueError, match="at least one step"):
        SavedSteps(project).record(project.sections[0])


def test_saved_steps_do_not_follow_later_edits_of_the_live_section():
    project = _project()
    a = project.sections[0]
    saved = SavedSteps(project)
    commit_alignment(a)
    saved.record(a, "align", "warp")

    a.alignment.stored_anchoring[0] = 99.0  # the live list, edited in place
    a.warp.control_points[0].dst_y = 99.0

    assert saved.alignment(a).stored_anchoring == CORONAL_25UM
    assert saved.warp(a).control_points == [ControlPoint(5.0, 5.0, 7.0, 7.0)]


def test_alignment_and_warp_return_independent_copies():
    project = _project()
    a = project.sections[0]
    saved = SavedSteps(project)

    saved.alignment(a).stored_anchoring[0] = 99.0
    saved.warp(a).control_points.clear()

    assert saved.alignment(a) == a.alignment
    assert saved.warp(a) == a.warp


def test_a_section_never_recorded_is_written_as_it_is(caplog):
    project = _project()
    saved = SavedSteps(project)
    added = make_section("c", 3, plane=_OTHER_PLANE)
    project.sections.append(added)

    with caplog.at_level(logging.WARNING, logger="verso.engine.drafts"):
        data = saved.to_dict(project)

    assert _section_data(data, "c")["alignment"]["anchoring"] == _OTHER_PLANE
    assert "c" in caplog.text


def test_a_reused_id_gets_the_new_sections_own_steps():
    project = _project()
    saved = SavedSteps(project)
    removed = project.sections.pop(0)
    saved.forget(removed.id)

    replacement = make_section("a", 1)  # same id, nothing aligned
    project.sections.insert(0, replacement)
    saved.record(replacement, "align", "warp")

    section_data = _section_data(saved.to_dict(project), "a")
    assert "anchoring" not in section_data["alignment"]
    assert section_data["warp"]["control_points"] == []


def test_save_writes_a_file_the_project_loads_from(tmp_path):
    project = _project()
    a = project.sections[0]
    saved = SavedSteps(project)
    expected = [s.to_dict() for s in project.sections]
    a.warp.control_points[0].dst_x = 123.0  # unsaved

    path = tmp_path / "project-verso.json"
    saved.save(project, path)

    assert [s.to_dict() for s in Project.load(path).sections] == expected
