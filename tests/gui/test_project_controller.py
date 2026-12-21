"""ProjectController's section-list edits and project writes.

Remove, add, reorder by filename, Save As and Import settings: what each does to
the project, to the files on disk and to the project file. The user's answers
(message boxes, file pickers) are given by the ``harness``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PyQt6.QtWidgets import QMessageBox, QWidget

from fakes import make_project, make_section
from verso.engine import drafts
from verso.engine.io.annotation_io import annotations_dir, load_annotations, save_annotations
from verso.engine.model.alignment import Alignment
from verso.engine.model.annotation import AnnotationPoint, AreaAnnotation, PointSeries
from verso.engine.model.project import ChannelSpec, Project
from verso.gui import file_dialogs
from verso.gui.controllers import project_controller
from verso.gui.controllers.project_controller import ProjectController
from verso.gui.state import AppState

_Button = QMessageBox.StandardButton


class _Harness:
    """A ProjectController on a bare window with a real AppState and a saved project.

    The project has three sections (``s1``..``s3``) whose thumbnails exist on
    disk. ``answer`` is what the user clicks in a question box, ``picked`` what
    the file pickers return; ``boxes`` collects the title of every box shown.
    ``thumbnails_when_filmstrip_stopped`` lists the thumbnails on disk each time
    the filmstrip's loader is stopped; ``annotation_reloads`` counts reloads.
    """

    def __init__(self, qtbot, monkeypatch, tmp_path: Path) -> None:
        self.dir = tmp_path / "project"
        thumbnails = self.dir / "thumbnails"
        thumbnails.mkdir(parents=True)
        sections = []
        for index in (1, 2, 3):
            thumbnail = thumbnails / f"s{index}.ome.tif"
            thumbnail.touch()
            sections.append(
                make_section(
                    f"s{index}",
                    index,
                    original_path=str(tmp_path / f"brain_s{4 - index:03d}.tif"),
                    thumbnail_path=str(thumbnail),
                )
            )
        self.project = make_project(*sections, channels=[ChannelSpec("c0"), ChannelSpec("c1")])
        self.path = self.dir / "project-verso.json"
        self.project.save(self.path)

        self.state = AppState()
        self.state.load_project(self.project, self.path)
        self.structure_changes: list[None] = []
        self.statuses: list[str] = []
        self.state.structure_changed.connect(lambda: self.structure_changes.append(None))
        self.state.status_message.connect(self.statuses.append)

        self.thumbnails_when_filmstrip_stopped: list[list[str]] = []
        self.annotation_reloads = 0

        def stop_filmstrip() -> None:
            names = sorted(p.name for p in thumbnails.iterdir())
            self.thumbnails_when_filmstrip_stopped.append(names)

        def reload_annotations() -> None:
            self.annotation_reloads += 1

        self.window = QWidget()
        qtbot.addWidget(self.window)
        self.window._state = self.state
        self.window.confirm_discard_active_draft = lambda: True
        self.window.active_view = lambda: None
        self.window._annotations = SimpleNamespace(
            is_dirty=lambda: False, load_for_project_async=reload_annotations
        )
        self.window._filmstrip = SimpleNamespace(shutdown=stop_filmstrip)
        self.window.sync_dependent_ui = lambda: None
        self.controller = ProjectController(self.window)

        self.answer = _Button.Yes
        self.picked: str | list[str] = ""
        self.boxes: list[str] = []

        def box(_parent, title, *_args):
            self.boxes.append(title)
            return self.answer

        for kind in ("question", "information", "warning", "critical"):
            monkeypatch.setattr(project_controller.QMessageBox, kind, box)
        for picker in ("open_file", "open_files", "save_file"):
            monkeypatch.setattr(file_dialogs, picker, lambda *_a, **_k: self.picked)

        self._qtbot = qtbot

    def add_images(self) -> None:
        """Run Add images and wait for its background job to end."""
        self.controller.add_images()
        self._qtbot.waitUntil(lambda: self.controller._add_images_job is None)

    def ids(self) -> list[str]:
        return [s.id for s in self.project.sections]

    def saved_ids(self) -> list[str]:
        return [s.id for s in Project.load(self.path).sections]


@pytest.fixture
def harness(qtbot, monkeypatch, tmp_path) -> _Harness:
    return _Harness(qtbot, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------
# Remove sections
# ---------------------------------------------------------------------------


def test_removing_a_section_deletes_its_thumbnail_and_saves(harness):
    harness.state.set_section(2)  # on s3, which survives
    harness.state.mark_dirty("s2", "align")

    harness.controller.remove_sections(["s2"])

    assert harness.ids() == ["s1", "s3"] == harness.saved_ids()
    assert not (harness.dir / "thumbnails" / "s2.ome.tif").exists()
    assert (harness.dir / "thumbnails" / "s1.ome.tif").exists()
    # The filmstrip stopped reading thumbnails before one was deleted.
    assert harness.thumbnails_when_filmstrip_stopped == [["s1.ome.tif", "s2.ome.tif", "s3.ome.tif"]]
    assert harness.annotation_reloads == 1
    assert harness.state.current_section.id == "s3"  # still on the same section
    assert not harness.state.any_dirty()  # the removed section's edits went with it
    assert harness.structure_changes == [None]
    assert harness.statuses[-1] == "Removed 1 image from the project"


def test_removing_the_current_section_makes_the_one_that_takes_its_row_current(harness):
    selections: list[int] = []
    harness.state.section_changed.connect(selections.append)
    assert harness.state.current_section.id == "s1"

    harness.controller.remove_sections(["s1", "s2"])

    assert harness.ids() == ["s3"]
    assert harness.state.section_index == 0 and harness.state.current_section.id == "s3"
    # Same row, another section: the new list is announced once, and the window
    # shows its current section from that (no separate selection change).
    assert harness.structure_changes == [None] and selections == []
    assert harness.statuses[-1] == "Removed 2 images from the project"


def test_removing_sections_before_the_current_one_keeps_it_current(harness):
    harness.state.set_section(2)  # on s3

    harness.controller.remove_sections(["s1"])

    assert harness.ids() == ["s2", "s3"]
    assert harness.state.section_index == 1 and harness.state.current_section.id == "s3"


def test_removing_the_last_section_while_on_it_moves_to_the_new_last_one(harness):
    harness.state.set_section(2)  # on s3

    harness.controller.remove_sections(["s3"])

    assert harness.state.section_index == 1 and harness.state.current_section.id == "s2"


def test_a_project_keeps_at_least_one_section(harness):
    harness.controller.remove_sections(["s1", "s2", "s3"])

    assert harness.boxes == ["Cannot remove"]
    assert harness.ids() == ["s1", "s2", "s3"]


def test_a_declined_removal_changes_nothing(harness):
    harness.answer = _Button.No

    harness.controller.remove_sections(["s2"])
    harness.controller.remove_sections(["not-in-the-project"])  # asks nothing

    assert harness.boxes == ["Remove from project"]
    assert harness.ids() == ["s1", "s2", "s3"]
    assert (harness.dir / "thumbnails" / "s2.ome.tif").exists()


def test_a_removal_that_cannot_delete_a_file_removes_no_image(harness):
    save_annotations(harness.dir, [PointSeries(title="cells")])
    points = annotations_dir(harness.dir) / "cells" / "points.csv"
    points.unlink()
    points.mkdir()  # a points file that cannot be read

    harness.controller.remove_sections(["s2"])

    assert harness.boxes == ["Remove from project", "Cannot remove images"]
    assert harness.ids() == harness.saved_ids() == ["s1", "s2", "s3"]
    assert (harness.dir / "thumbnails" / "s2.ome.tif").exists()  # annotations go first
    assert harness.annotation_reloads == 1  # memory follows whatever was deleted
    assert harness.structure_changes == [None]  # which restarts the filmstrip


# ---------------------------------------------------------------------------
# Reorder by filename
# ---------------------------------------------------------------------------


def test_reorder_by_filename_takes_the_indices_from_the_names(harness):
    """The files are named in reverse: s1 is brain_s003, s3 is brain_s001."""
    harness.answer = _Button.Ok
    harness.state.set_section(0)  # on s1

    harness.controller.reorder_by_filename()

    assert harness.ids() == ["s3", "s2", "s1"] == harness.saved_ids()
    assert [s.slice_index for s in harness.project.sections] == [1, 2, 3]
    assert harness.state.current_section.id == "s1"  # followed to its new row
    assert harness.structure_changes == [None]


def test_a_declined_reorder_changes_nothing(harness):
    harness.answer = _Button.Cancel

    harness.controller.reorder_by_filename()

    assert harness.ids() == ["s1", "s2", "s3"]
    assert harness.structure_changes == []


# ---------------------------------------------------------------------------
# Add images
# ---------------------------------------------------------------------------


def test_added_images_join_the_end_of_the_series_with_their_thumbnails(harness, tmp_path):
    new_image = tmp_path / "brain_s010.tif"
    tifffile.imwrite(new_image, np.full((20, 30), 7, np.uint8))
    already_there = harness.project.sections[0].original_path
    Path(already_there).touch()
    harness.picked = [str(new_image), already_there]

    harness.add_images()

    added = harness.project.sections[-1]
    assert len(harness.project.sections) == 4 == len(harness.saved_ids())
    assert added.original_path == str(new_image)
    assert added.slice_index == 4  # after the last one; the user corrects it
    assert Path(added.thumbnail_path).exists()
    assert added.resolution_original_wh == (30, 20)
    # The duplicate is reported, and so is the one-channel image in a two-channel project.
    assert harness.boxes == ["Some images skipped", "Channel count differs"]
    assert harness.statuses[-1] == "Added 1 image(s) to the project"


def test_an_added_section_does_not_inherit_what_a_removed_one_had_saved(harness, tmp_path):
    """Section ids are given out again after a removal, and annotations find
    their image by its name (#143)."""
    last = harness.project.sections[-1]
    last.id = "s003"  # the id the next added image gets once this section is gone
    last.alignment = Alignment.from_plane([0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0])
    harness.state.record_all_saved()
    name = Path(last.original_path).name
    save_annotations(
        harness.dir,
        [
            PointSeries("cells", points=[AnnotationPoint(1, 2, name), AnnotationPoint(3, 4, "b")]),
            AreaAnnotation("injection", masks={name: np.ones((4, 4), dtype=bool)}),
        ],
    )
    harness.controller.remove_sections([last.id])
    new_image = tmp_path / "elsewhere" / name
    new_image.parent.mkdir()
    tifffile.imwrite(new_image, np.full((20, 30), 7, np.uint8))
    harness.picked = [str(new_image)]

    harness.add_images()

    added = harness.project.sections[-1]
    assert added.id == last.id and added is not last
    in_file = Project.load(harness.path).sections[-1]
    assert in_file.original_path == str(new_image)
    assert not in_file.alignment.is_registered
    cells, injection = load_annotations(harness.dir)
    assert [p.image for p in cells.points] == ["b"]
    assert injection.masks == {}


def test_an_added_image_whose_pixels_cannot_be_read_is_reported_and_left_out(harness, tmp_path):
    good = tmp_path / "brain_s010.tif"
    cut_short = tmp_path / "brain_s011.tif"  # its size reads, its pixels do not
    for path in (good, cut_short):
        tifffile.imwrite(path, np.full((200, 300), 7, np.uint8))
    with open(cut_short, "r+b") as f:
        f.truncate(cut_short.stat().st_size - 30000)
    harness.picked = [str(good), str(cut_short)]

    harness.add_images()

    assert [s.original_path for s in harness.project.sections[3:]] == [str(good)]
    assert len(harness.saved_ids()) == 4
    assert "Some images skipped" in harness.boxes
    assert harness.statuses[-1] == "Added 1 image(s) to the project"


def test_cancelling_add_images_adds_none_of_them(harness, tmp_path, qtbot, monkeypatch):
    import threading

    from verso.engine import project_setup

    new_image = tmp_path / "brain_s010.tif"
    tifffile.imwrite(new_image, np.full((20, 30), 7, np.uint8))
    harness.picked = [str(new_image)]
    started, cancelled = threading.Event(), threading.Event()

    def slow_copies(_sections, _scale, *, on_progress, should_cancel):
        started.set()
        cancelled.wait(5)  # the thumbnails are being made when Cancel is pressed

    monkeypatch.setattr(project_setup, "generate_working_copies", slow_copies)

    harness.controller.add_images()
    qtbot.waitUntil(started.is_set)
    assert harness.ids() == ["s1", "s2", "s3"]  # not in the project while the job runs
    harness.controller._add_images_job.cancel()  # what the Cancel button does
    cancelled.set()
    qtbot.waitUntil(lambda: harness.controller._add_images_job is None)

    assert harness.ids() == harness.saved_ids() == ["s1", "s2", "s3"]
    assert harness.structure_changes == [] and harness.statuses == []


def test_adding_images_with_a_name_conflict_adds_none_of_them(harness, tmp_path):
    """Not even the images that are fine: the user renames or leaves out, then adds again."""
    original = Path(harness.project.sections[0].original_path)
    clash = tmp_path / "other" / original.name
    clash.parent.mkdir()
    fine = tmp_path / "brain_s010.tif"
    for image in (clash, fine):
        tifffile.imwrite(image, np.zeros((8, 8), dtype=np.uint8))
    harness.picked = [str(fine), str(clash)]

    harness.add_images()

    assert harness.boxes == ["No images were added"]
    assert harness.ids() == harness.saved_ids() == ["s1", "s2", "s3"]


def test_adding_images_needs_a_saved_project(harness):
    harness.picked = ["never-read.tif"]
    harness.state._project_path = None

    harness.add_images()
    harness.state._project = None
    harness.add_images()

    assert harness.boxes == ["Save project first", "No project"]
    assert harness.ids() == ["s1", "s2", "s3"]


def test_a_cancelled_file_picker_adds_nothing(harness):
    harness.picked = []

    harness.add_images()

    assert harness.ids() == ["s1", "s2", "s3"]
    assert harness.boxes == [] and harness.structure_changes == []


# ---------------------------------------------------------------------------
# Writing the project file (Save project as is in test_save_policy.py)
# ---------------------------------------------------------------------------


def test_a_failed_write_is_reported(harness, monkeypatch):
    def fail(_data, _path):
        raise OSError("disk full")

    monkeypatch.setattr(drafts, "write_project_json", fail)

    assert harness.controller.write_project() is False

    assert harness.boxes == ["Cannot save project"]


def test_save_all_fails_when_the_annotations_cannot_be_saved(harness):
    """A close or an open-other-project then keeps the window and the edits."""
    harness.window._annotations = SimpleNamespace(is_dirty=lambda: True, save=lambda: False)

    assert harness.controller.save_all() is False


# ---------------------------------------------------------------------------
# Import settings from another project
# ---------------------------------------------------------------------------


def test_import_settings_refuses_without_a_project_or_a_readable_file(harness, tmp_path):
    unreadable = tmp_path / "broken.json"
    unreadable.write_text("not json")
    harness.picked = str(unreadable)

    harness.controller.import_settings_from_project()
    harness.state._project = None
    harness.controller.import_settings_from_project()

    assert harness.boxes == ["Cannot read project", "No project loaded"]


def test_import_settings_copies_the_styling_into_the_open_project(
    open_project, monkeypatch, tmp_path
):
    source = make_project(
        name="source",
        channels=[ChannelSpec("other", color=(1, 2, 3))],
        cp_size=17,
        cp_shape="Square",
        cp_color="#00ff00",
    )
    source.save(tmp_path / "source.json")
    project = make_project(channels=[ChannelSpec("c0")])
    path = tmp_path / "project-verso.json"
    main_window = open_project(project, path)
    monkeypatch.setattr(file_dialogs, "open_file", lambda *_a, **_k: str(tmp_path / "source.json"))

    main_window._project.import_settings_from_project()

    assert (project.channels[0].name, project.channels[0].color) == ("c0", (1, 2, 3))
    assert project.cp_size == 17
    saved = Project.load(path)
    assert saved.channels[0].color == (1, 2, 3) and saved.cp_size == 17
    # The Warp view and its control-point panel show the imported style at once.
    warp = main_window._warp
    assert (warp._cp_size, warp._cp_shape, warp._cp_color) == (17, "Square", "#00ff00")
    panel = main_window._props.warp.cp
    assert (panel._size_spin.value(), panel._shape_combo.currentText()) == (17, "Square")
    assert panel._color_rgb == (0, 255, 0)
