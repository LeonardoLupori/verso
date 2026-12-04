"""What AppState adds to the edit registry.

The registry itself is :class:`~verso.gui.draft_store.DraftStore`, tested in
``test_draft_store.py``; AppState only delegates to it. These tests cover what
AppState does on top: forwarding ``dirty_changed``, grouping the dirty steps by
section of the open project, and dropping every draft when a project is loaded.
"""

from __future__ import annotations

import numpy as np

from fakes import make_section
from verso.engine.model.project import AtlasRef, Project
from verso.gui.state import AppState


def _project() -> Project:
    sections = [make_section(f"s{i}", i) for i in range(3)]
    return Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=sections)


def test_the_store_dirty_signal_is_forwarded_once_per_transition():
    state = AppState()
    state.load_project(_project())
    events: list[tuple[str, str]] = []
    state.dirty_changed.connect(lambda sid, step: events.append((sid, step)))

    state.mark_dirty("s0", "align")
    state.mark_dirty("s0", "align")  # already dirty: no second emit
    assert events == [("s0", "align")]

    state.clear_dirty("s0", "align")
    state.clear_dirty("s0", "align")  # already clean
    assert events == [("s0", "align"), ("s0", "align")]


def test_dirty_sections_groups_steps_of_the_projects_sections():
    state = AppState()
    project = _project()
    state.load_project(project)
    state.mark_dirty("s0", "align")
    state.mark_dirty("s0", "warp")
    state.mark_dirty("s2", "prep")
    state.mark_dirty("removed", "align")  # not a section of the project: left out

    dirty = state.dirty_sections()

    assert {section.id: steps for section, steps in dirty} == {
        "s0": {"align", "warp"},
        "s2": {"prep"},
    }
    assert all(section in project.sections for section, _steps in dirty)


def test_dirty_sections_is_empty_without_a_project():
    state = AppState()
    state.mark_dirty("s0", "align")

    assert state.dirty_sections() == []


def test_load_project_clears_registry_and_drafts():
    state = AppState()
    state.load_project(_project())
    state.mark_dirty("s0", "align")
    state.set_baseline("s0", "align", "saved")
    state.set_working("s1", "prep", np.ones((2, 2), dtype=bool))

    state.load_project(_project())  # fresh load wipes unsaved edits

    assert not state.any_dirty()
    assert state.get_baseline("s0", "align") is None
    assert not state.has_working("s1", "prep")
