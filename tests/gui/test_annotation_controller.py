"""Tests for AnnotationController's create/edit/delete/save/load flow.

Uses lightweight fakes for the window/state/page/view so the controller logic is
exercised without constructing real widgets. Interactive dialogs (delete confirm,
save-without-path notice) are monkeypatched.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QMessageBox, QWidget

from fakes import make_section
from verso.engine.io import annotation_io
from verso.engine.io.annotation_io import load_annotations, save_annotations
from verso.engine.model.annotation import AnnotationPoint, AreaAnnotation, PointSeries
from verso.engine.model.project import Section
from verso.gui import file_dialogs
from verso.gui.controllers.annotation_controller import AnnotationController


def _section(path: str, scene_index: int = 0) -> Section:
    """A real Section so ``image_key`` (used for annotation identity) is genuine."""
    return make_section(
        f"s{scene_index:03d}", scene_index, original_path=path, scene_index=scene_index
    )


class _FakePage:
    def __init__(self) -> None:
        self.annotations: list = []
        self.active = -1
        self.dirty = False

    def set_annotations(self, annotations, active_index) -> None:
        self.annotations = annotations
        self.active = active_index

    def set_dirty(self, dirty) -> None:
        self.dirty = dirty


class _FakeView:
    def __init__(self) -> None:
        self.annotations: list = []
        self.active = -1

    def set_annotations(self, annotations, active_index) -> None:
        self.annotations = annotations
        self.active = active_index


class _FakeFilmstrip:
    def __init__(self) -> None:
        self.colors: list | None = None
        self.shape: str | None = None
        self.calls = 0

    def set_statuses(self, colors, shape="dot") -> None:
        self.colors = list(colors)
        self.shape = shape
        self.calls += 1


def _make_controller(
    tmp_path: Path,
    section_name: str | None = None,
    mode: str = "overview",
    project=None,
) -> AnnotationController:
    section = None
    if section_name is not None:
        section = _section(str(tmp_path / section_name))
    state = SimpleNamespace(
        project=object() if project is None else project,
        project_path=tmp_path / "project-verso.json",
        current_section=section,
        show_status=lambda _msg: None,
    )
    window = SimpleNamespace(
        _state=state,
        _props=SimpleNamespace(annotate=_FakePage()),
        _annotate=_FakeView(),
        _filmstrip=_FakeFilmstrip(),
        _current_mode=mode,
    )
    return AnnotationController(window)  # type: ignore[arg-type]


def test_new_annotation_marks_dirty_and_refreshes(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    assert ctrl.is_dirty()
    page = ctrl._window._props.annotate  # type: ignore[attr-defined]
    assert len(page.annotations) == 1
    assert page.active == 0
    assert page.dirty is True
    # View got the same list pushed for rendering.
    assert len(ctrl._window._annotate.annotations) == 1  # type: ignore[attr-defined]


def test_new_annotations_get_distinct_titles_and_colors(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.new_point_series()
    titles = [a.title for a in ctrl._annotations]
    colors = [a.color for a in ctrl._annotations]
    assert len(set(titles)) == 2
    assert colors[0] != colors[1]


def test_new_area_creates_area_annotation(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_area()
    assert len(ctrl._annotations) == 1
    assert isinstance(ctrl._annotations[0], AreaAnnotation)
    assert ctrl.is_dirty()


def test_edit_active_updates_model(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.set_color((1, 2, 3))
    ctrl.set_visibility(0, False)
    ctrl.rename_active("my cells")
    ann = ctrl._annotations[0]
    assert ann.color == (1, 2, 3)
    assert ann.visible is False
    assert ann.title == "my cells"


def test_opacity_is_area_only(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    # Point series have no opacity: setting it is a harmless no-op.
    ctrl.new_point_series()
    ctrl.set_opacity(0.25)
    assert not hasattr(ctrl._annotations[0], "opacity")
    # Areas keep an editable opacity.
    ctrl.new_area()
    ctrl.set_opacity(0.25)
    assert ctrl._annotations[1].opacity == 0.25


def test_rename_dedupes_against_other_titles(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()  # "points"
    ctrl.new_point_series()  # "points 2", active
    ctrl.rename_active("cells")
    ctrl.new_point_series()  # "points 2" again, active
    ctrl.rename_active("cells")  # collides with the second
    assert [a.title for a in ctrl._annotations] == ["points", "cells", "cells 2"]


def test_titles_are_unique_whatever_the_letter_case(tmp_path: Path):
    """Titles name folders, and ``Cells`` and ``cells`` are one folder on Windows (#112)."""
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.rename_active("cells")
    ctrl.new_point_series()
    ctrl.rename_active("Cells")  # another annotation has it in lower case
    assert [a.title for a in ctrl._annotations] == ["cells", "Cells 2"]
    ctrl.set_active(0)
    ctrl.rename_active("CELLS")  # its own title in another case: allowed
    assert [a.title for a in ctrl._annotations] == ["CELLS", "Cells 2"]


def _answer_delete_prompt(monkeypatch, button) -> list[str]:
    """Answer the delete confirmation with ``button``; returns the texts asked."""
    asked: list[str] = []

    def question(_parent, _title, text, *_args):
        asked.append(text)
        return button

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def test_delete_active_asks_then_removes_the_active_annotation(tmp_path: Path, monkeypatch):
    asked = _answer_delete_prompt(monkeypatch, QMessageBox.StandardButton.Yes)
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.new_point_series()
    ctrl.save()
    ctrl.set_active(0)

    ctrl.delete_active()

    assert len(asked) == 1 and "points" in asked[0] and "points 2" not in asked[0]
    assert [a.title for a in ctrl._annotations] == ["points 2"]
    assert ctrl._active == 0
    assert ctrl.is_dirty()


def test_delete_active_declined_keeps_everything(tmp_path: Path, monkeypatch):
    asked = _answer_delete_prompt(monkeypatch, QMessageBox.StandardButton.No)
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.save()

    ctrl.delete_active()

    assert len(asked) == 1
    assert [a.title for a in ctrl._annotations] == ["points"]
    assert not ctrl.is_dirty()


def test_delete_without_an_annotation_does_not_ask(tmp_path: Path, monkeypatch):
    asked = _answer_delete_prompt(monkeypatch, QMessageBox.StandardButton.Yes)
    _make_controller(tmp_path).delete_active()
    assert asked == []


def test_set_active_does_not_dirty(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.save()  # clears dirty (path exists)
    assert not ctrl.is_dirty()
    ctrl.new_point_series()
    ctrl.save()
    ctrl.set_active(0)
    assert not ctrl.is_dirty()


def test_save_and_reload_round_trip(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.new_point_series()
    ctrl.rename_active("cells")
    ctrl.set_color((10, 20, 30))
    assert ctrl.save() is True
    assert not ctrl.is_dirty()

    # On disk under annotations/, and re-loadable.
    on_disk = load_annotations(tmp_path)
    assert [a.title for a in on_disk] == ["cells"]
    assert on_disk[0].color == (10, 20, 30)

    # A fresh controller loads the same set.
    ctrl2 = _make_controller(tmp_path)
    ctrl2.load_for_project()
    assert [a.title for a in ctrl2._annotations] == ["cells"]
    assert not ctrl2.is_dirty()


def test_save_without_project_path_is_noop(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    ctrl = _make_controller(tmp_path)
    ctrl._state.project_path = None  # type: ignore[attr-defined]
    ctrl.new_point_series()
    assert ctrl.save() is False
    # Still dirty (nothing was written).
    assert ctrl.is_dirty()


def test_load_for_project_drops_unsaved_annotations_when_none_are_on_disk(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.add_point(1.0, 2.0)  # dirty, with an undo step

    ctrl.load_for_project()

    assert ctrl._annotations == []
    assert ctrl._active == -1
    assert not ctrl.is_dirty()
    assert ctrl._undo_stack == []
    page = ctrl._window._props.annotate  # type: ignore[attr-defined]
    assert (page.annotations, page.active, page.dirty) == ([], -1, False)


# ---------------------------------------------------------------------------
# Which folders a save may touch (issue #82)
# ---------------------------------------------------------------------------


def _titles_on_disk(project_dir: Path) -> list[str]:
    return sorted(a.title for a in load_annotations(project_dir))


def test_saving_after_a_delete_removes_the_loaded_annotation_from_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    save_annotations(tmp_path, [PointSeries(title="cells"), PointSeries(title="fibres")])
    ctrl = _make_controller(tmp_path)
    ctrl.load_for_project()

    ctrl.delete_active()  # "cells"
    assert ctrl.save() is True

    assert _titles_on_disk(tmp_path) == ["fibres"]


def test_a_save_leaves_annotations_it_never_loaded(tmp_path: Path):
    ctrl = _make_controller(tmp_path)
    ctrl.load_for_project()  # nothing on disk yet
    # Written meanwhile by something else (or not loaded: a failed or unfinished load).
    save_annotations(tmp_path, [PointSeries(title="other")])

    ctrl.new_point_series()
    assert ctrl.save() is True
    assert _titles_on_disk(tmp_path) == ["other", "points"]

    # What this controller saved is its own from then on: a rename replaces it.
    ctrl.rename_active("renamed")
    assert ctrl.save() is True
    assert _titles_on_disk(tmp_path) == ["other", "renamed"]


# ---------------------------------------------------------------------------
# Import from CSV
# ---------------------------------------------------------------------------


def _choose_file(monkeypatch, path: Path | None) -> None:
    monkeypatch.setattr(
        file_dialogs, "open_file", lambda *_args, **_kw: "" if path is None else str(path)
    )


def test_import_csv_adds_a_point_series_named_after_the_file(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "counts.csv"
    csv_path.write_text("X,Y,Image\n1.5,2.5,a.tif\n3,4,\nnot,a number,a.tif\n", encoding="utf-8")
    _choose_file(monkeypatch, csv_path)
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.save()

    ctrl.import_csv()

    assert [a.title for a in ctrl._annotations] == ["points", "counts"]
    assert ctrl._active == 1 and ctrl.is_dirty()
    imported = ctrl._annotations[1]
    # A row without an image goes to the section on screen; an unparsable row is skipped.
    assert [(p.x, p.y, p.image) for p in imported.points] == [
        (1.5, 2.5, "a.tif"),
        (3.0, 4.0, "sec.tif"),
    ]
    assert imported.color != ctrl._annotations[0].color


def test_import_csv_cancelled_adds_nothing(tmp_path: Path, monkeypatch):
    _choose_file(monkeypatch, None)
    ctrl = _make_controller(tmp_path)

    ctrl.import_csv()

    assert ctrl._annotations == [] and not ctrl.is_dirty()


def test_import_csv_reports_an_unreadable_file(tmp_path: Path, monkeypatch):
    _choose_file(monkeypatch, tmp_path / "missing.csv")
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, title, _text: errors.append(title))
    ctrl = _make_controller(tmp_path)

    ctrl.import_csv()

    assert errors == ["Cannot read CSV"]
    assert ctrl._annotations == [] and not ctrl.is_dirty()


def test_import_csv_asks_for_the_columns_it_cannot_guess(tmp_path: Path, monkeypatch):
    from verso.gui.dialogs import annotation_csv

    csv_path = tmp_path / "odd.csv"
    csv_path.write_text("across,down\n7,8\n", encoding="utf-8")
    _choose_file(monkeypatch, csv_path)
    offered: list[list[str]] = []

    class _Dialog:
        DialogCode = annotation_csv.AnnotationCsvDialog.DialogCode

        def __init__(self, headers, _guess, _parent) -> None:
            offered.append(list(headers))

        def exec(self):
            return self.DialogCode.Accepted

        def result_columns(self):
            return "across", "down", None

    monkeypatch.setattr(annotation_csv, "AnnotationCsvDialog", _Dialog)
    ctrl = _make_controller(tmp_path, "sec.tif")

    ctrl.import_csv()

    assert offered == [["across", "down"]]
    assert [(p.x, p.y, p.image) for p in ctrl._annotations[0].points] == [(7.0, 8.0, "sec.tif")]


# ---------------------------------------------------------------------------
# Loading in the background on project open
# ---------------------------------------------------------------------------


@pytest.fixture
def async_controller(tmp_path: Path, monkeypatch):
    """A controller whose window is a real widget, as its background job needs a parent.

    ``arrived`` lists the generation of every background result handed back.
    """
    window = QWidget()
    fake = _make_controller(tmp_path)._window
    for name, value in vars(fake).items():
        setattr(window, name, value)
    ctrl = AnnotationController(window)  # type: ignore[arg-type]
    ctrl.arrived = []  # type: ignore[attr-defined]
    install = ctrl._on_async_loaded

    def on_async_loaded(annotations, gen) -> None:
        install(annotations, gen)
        ctrl.arrived.append(gen)  # type: ignore[attr-defined]

    monkeypatch.setattr(ctrl, "_on_async_loaded", on_async_loaded)
    yield ctrl
    ctrl.shutdown()  # waits for any load still running
    sip.delete(window)


def test_async_load_shows_nothing_at_once_then_installs_what_is_on_disk(
    qtbot, async_controller, tmp_path
):
    ctrl = async_controller
    save_annotations(tmp_path, [PointSeries(title="cells"), PointSeries(title="fibres")])
    ctrl._annotations = [PointSeries(title="from the previous project")]
    ctrl._active = 0

    ctrl.load_for_project_async()

    assert ctrl._annotations == []  # the previous project's set is gone immediately
    assert ctrl._window._props.annotate.annotations == []
    qtbot.waitUntil(lambda: ctrl.arrived == [ctrl._load_gen])
    assert [a.title for a in ctrl._annotations] == ["cells", "fibres"]
    assert ctrl._active == 0 and not ctrl.is_dirty()
    assert ctrl._owned_folders == {a.folder for a in ctrl._annotations}
    assert len(ctrl._window._props.annotate.annotations) == 2


def test_async_load_superseded_before_it_started_never_runs(
    qtbot, async_controller, tmp_path, monkeypatch
):
    ctrl = async_controller
    first = tmp_path / "first"
    second = tmp_path / "second"
    save_annotations(first, [PointSeries(title="from first")])
    save_annotations(second, [PointSeries(title="from second")])
    parsed: list[Path] = []

    def recording_load(project_dir):
        parsed.append(Path(project_dir))
        return load_annotations(project_dir)

    monkeypatch.setattr(annotation_io, "load_annotations", recording_load)

    ctrl._state.project_path = first / "project-verso.json"
    ctrl.load_for_project_async()
    ctrl._state.project_path = second / "project-verso.json"
    ctrl.load_for_project_async()  # the other project was opened before the first load began

    qtbot.waitUntil(lambda: ctrl._load_gen in ctrl.arrived)
    assert [a.title for a in ctrl._annotations] == ["from second"]
    assert parsed == [second] and ctrl.arrived == [ctrl._load_gen]


def test_a_result_of_a_superseded_load_is_dropped(qtbot, async_controller, tmp_path, monkeypatch):
    ctrl = async_controller
    first = tmp_path / "first"
    second = tmp_path / "second"  # a project without annotations
    save_annotations(first, [PointSeries(title="from first")])
    second.mkdir()
    parsing_first = threading.Event()
    release_first = threading.Event()

    def gated_load(project_dir):
        if Path(project_dir) == first:
            parsing_first.set()
            assert release_first.wait(10)
        return load_annotations(project_dir)

    monkeypatch.setattr(annotation_io, "load_annotations", gated_load)

    ctrl._state.project_path = first / "project-verso.json"
    ctrl.load_for_project_async()
    stale_gen = ctrl._load_gen
    qtbot.waitUntil(parsing_first.is_set)  # the first load is running on its thread
    ctrl._state.project_path = second / "project-verso.json"
    ctrl.load_for_project_async()
    release_first.set()

    qtbot.waitUntil(lambda: sorted(ctrl.arrived) == [stale_gen, ctrl._load_gen])
    assert ctrl._annotations == []  # the second project's, not "from first"
    assert ctrl._owned_folders == set()


def test_async_load_keeps_annotations_made_while_it_ran(qtbot, async_controller, tmp_path):
    ctrl = async_controller
    save_annotations(tmp_path, [PointSeries(title="cells")])

    ctrl.load_for_project_async()
    ctrl.new_point_series()  # the user is quicker than the load
    qtbot.waitUntil(lambda: ctrl.arrived == [ctrl._load_gen])

    assert [a.title for a in ctrl._annotations] == ["points"]
    assert ctrl.is_dirty()
    # Saving then must not delete what was never loaded.
    assert ctrl.save() is True
    assert _titles_on_disk(tmp_path) == ["cells", "points"]


def test_async_load_without_a_project_file_starts_nothing(async_controller, monkeypatch):
    from verso.gui.controllers import annotation_controller

    scheduled: list = []
    monkeypatch.setattr(
        annotation_controller.QTimer, "singleShot", lambda *args: scheduled.append(args)
    )
    ctrl = async_controller
    ctrl._state.project_path = None
    ctrl._annotations = [PointSeries(title="left over")]

    ctrl.load_for_project_async()

    assert ctrl._annotations == []
    assert scheduled == []


# ---------------------------------------------------------------------------
# The Annotate properties page drives the controller
# ---------------------------------------------------------------------------


def test_the_annotate_page_signals_reach_the_controller(tmp_path: Path, qtbot):
    from verso.gui.widgets.properties.annotate_page import AnnotatePage

    page = AnnotatePage()
    qtbot.addWidget(page)
    ctrl = _make_controller(tmp_path)
    ctrl._window._props.annotate = page  # the real page instead of the fake
    ctrl.connect_page(page)

    page.manager.new_point_requested.emit()
    page.manager.new_area_requested.emit()
    assert [type(a) for a in ctrl._annotations] == [PointSeries, AreaAnnotation]

    page.manager.active_changed.emit(0)
    page.selected.rename_requested.emit("cells")
    page.selected.color_changed.emit((1, 2, 3))
    page.selected.point_size_changed.emit(17)
    page.manager.visibility_changed.emit(1, False)
    page.manager.active_changed.emit(1)
    page.selected.opacity_changed.emit(0.25)
    cells, area = ctrl._annotations
    assert (cells.title, cells.color, cells.point_size) == ("cells", (1, 2, 3), 17)
    assert (area.visible, area.opacity) == (False, 0.25)

    page.save_requested.emit()
    assert not ctrl.is_dirty()
    assert _titles_on_disk(tmp_path) == ["area", "cells"]


# ---------------------------------------------------------------------------
# Point editing (add / lasso-remove / undo)
# ---------------------------------------------------------------------------

_SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_add_point_appends_to_active_with_section_filename(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.add_point(100.0, 200.0)
    pts = ctrl._annotations[0].points
    assert len(pts) == 1
    assert (pts[0].x, pts[0].y, pts[0].image) == (100.0, 200.0, "sec.tif")


def test_add_point_without_active_is_noop(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.add_point(1.0, 2.0)
    assert ctrl._annotations == []


def test_remove_in_polygon_removes_enclosed(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.add_point(5.0, 5.0)  # inside the square
    ctrl.add_point(50.0, 50.0)  # outside
    ctrl.remove_in_polygon(_SQUARE)
    pts = ctrl._annotations[0].points
    assert [(p.x, p.y) for p in pts] == [(50.0, 50.0)]


def test_multiscene_container_points_do_not_collide(tmp_path: Path):
    # Two sections from one CZI share original_path and differ only by
    # scene_index. Points added on one scene must not appear on the other
    # (regression: identity was the shared basename, so every scene collided).
    czi = str(tmp_path / "stack.czi")
    ctrl = _make_controller(tmp_path)
    ctrl._state.current_section = _section(czi, scene_index=0)  # type: ignore[attr-defined]
    ctrl.new_point_series()
    ctrl.add_point(1.0, 1.0)  # lands on scene 0
    ctrl._state.current_section = _section(czi, scene_index=1)  # type: ignore[attr-defined]
    ctrl.add_point(2.0, 2.0)  # lands on scene 1

    images = {p.image for p in ctrl._annotations[0].points}
    assert images == {"stack.czi", "stack-scene01"}


def test_remove_only_affects_current_section(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    # A point on a *different* image, inside the polygon, must survive.
    ctrl._annotations[0].points.append(AnnotationPoint(5.0, 5.0, "other.tif"))
    ctrl.add_point(5.0, 5.0)  # on sec.tif, inside
    ctrl.remove_in_polygon(_SQUARE)
    assert [p.image for p in ctrl._annotations[0].points] == ["other.tif"]


def test_undo_restores_previous_points(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.add_point(1.0, 1.0)
    ctrl.add_point(2.0, 2.0)
    ctrl.undo()
    assert [(p.x, p.y) for p in ctrl._annotations[0].points] == [(1.0, 1.0)]
    ctrl.undo()
    assert ctrl._annotations[0].points == []


# ---------------------------------------------------------------------------
# Area editing (begin/commit brackets + closure-based undo)
# ---------------------------------------------------------------------------


def test_active_area_only_for_area(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    assert ctrl.active_area() is None
    ctrl.new_area()
    assert isinstance(ctrl.active_area(), AreaAnnotation)


def test_area_edit_undo_restores_absent_mask(tmp_path: Path):
    import numpy as np

    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_area()
    area = ctrl._annotations[0]
    ctrl.begin_area_edit()  # snapshot: no mask for sec.tif yet
    area.masks["sec.tif"] = np.ones((4, 4), dtype=bool)  # view paints in place
    ctrl.commit_area_edit()
    assert "sec.tif" in area.masks
    ctrl.undo()
    assert "sec.tif" not in area.masks  # restored to absent


def test_area_edit_undo_restores_previous_mask(tmp_path: Path):
    import numpy as np

    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_area()
    area = ctrl._annotations[0]
    first = np.zeros((4, 4), dtype=bool)
    first[0, 0] = True
    area.masks["sec.tif"] = first
    ctrl.begin_area_edit()  # snapshot: first
    area.masks["sec.tif"] = np.ones((4, 4), dtype=bool)  # view repaints
    ctrl.commit_area_edit()
    ctrl.undo()
    assert np.array_equal(area.masks["sec.tif"], first)


def test_begin_area_edit_noop_for_point_series(tmp_path: Path):
    ctrl = _make_controller(tmp_path, "sec.tif")
    ctrl.new_point_series()
    ctrl.save()
    ctrl.begin_area_edit()  # active isn't an area → nothing snapshotted
    assert ctrl._undo_stack == []
    ctrl.commit_area_edit()
    ctrl.undo()  # nothing to undo
    assert not ctrl.is_dirty()


def test_filmstrip_markers_flag_sections_with_active_annotation(tmp_path: Path):
    project = SimpleNamespace(
        sections=[
            _section(str(tmp_path / "a.tif")),
            _section(str(tmp_path / "b.tif")),
            _section(str(tmp_path / "c.tif")),
        ]
    )
    ctrl = _make_controller(tmp_path, mode="annotate", project=project)
    ctrl._annotations = [
        PointSeries(
            title="pts",
            color=(10, 20, 30),
            points=[AnnotationPoint(1.0, 1.0, "A.TIF")],  # section a, other casing
        )
    ]
    ctrl._active = 0
    ctrl.refresh_filmstrip_markers()

    fs = ctrl._window._filmstrip  # type: ignore[attr-defined]
    assert fs.shape == "square"
    assert fs.colors == ["#0a141e", None, None]


def test_filmstrip_markers_skipped_outside_annotate_view(tmp_path: Path):
    ctrl = _make_controller(tmp_path, mode="prep")
    ctrl._annotations = [PointSeries(title="pts", points=[AnnotationPoint(0, 0, "x.tif")])]
    ctrl._active = 0
    ctrl.refresh_filmstrip_markers()  # must not touch the filmstrip in other views
    assert ctrl._window._filmstrip.colors is None  # type: ignore[attr-defined]


def test_cosmetic_edits_do_not_repaint_filmstrip_markers(tmp_path: Path):
    # Point-size and (for areas) opacity slider drags fire on every tick; they
    # change neither coverage nor colour, so they must not repaint (and rescan)
    # the markers.
    project = SimpleNamespace(sections=[_section(str(tmp_path / "a.tif"))])
    ctrl = _make_controller(tmp_path, mode="annotate", project=project)
    ctrl.new_area()
    ctrl.new_point_series()  # structural changes → marker repaints; this one is active
    fs = ctrl._window._filmstrip  # type: ignore[attr-defined]
    baseline = fs.calls

    ctrl.set_point_size(15)
    ctrl.rename_active("renamed")
    ctrl.set_visibility(0, False)
    ctrl._active = 0  # the area, without set_active's repaint
    ctrl.set_opacity(0.3)
    assert ctrl._annotations[0].opacity == 0.3
    assert fs.calls == baseline  # no marker repaint from cosmetic edits

    ctrl.set_color((1, 2, 3))  # colour, on the other hand, must repaint
    assert fs.calls == baseline + 1
