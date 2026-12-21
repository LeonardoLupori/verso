"""The Overview's summary line counts the sections by their Warp status."""

from fakes import SMALL_CORONAL, make_project, make_section
from verso.engine.model.alignment import ControlPoint
from verso.gui.state import AppState
from verso.gui.views.overview_view import _COL_SERIAL, OverviewView


def test_the_summary_counts_warp_statuses_after_a_rebuild_and_a_status_refresh():
    project = make_project(
        make_section("done", 1, plane=SMALL_CORONAL, cps=[ControlPoint(1, 2, 3, 4)]),
        make_section("proposal", 2, plane=SMALL_CORONAL, cps=[ControlPoint(1, 2, 3, 4, auto=True)]),
        make_section("blank", 3),
    )
    state = AppState()
    state.load_project(project)
    view = OverviewView(state)
    view.show()  # the table is only filled while shown

    view.load_project(project)  # a new project: every row is rebuilt
    assert view._summary.text().strip() == "3 sections  ·  1 complete  ·  1 in progress"

    state.mark_dirty("done", "warp")
    view.refresh()  # same rows: only the statuses are refreshed
    assert view._summary.text().strip() == "3 sections  ·  0 complete  ·  2 in progress"
    view.close()


def test_a_slice_index_that_int_cannot_parse_is_rejected():
    """A superscript two is a digit for ``str.isdigit`` but not for ``int``."""
    project = make_project(make_section("a", 1), make_section("b", 2))
    state = AppState()
    state.load_project(project)
    view = OverviewView(state)
    view.show()
    view.load_project(project)

    item = view._table.item(0, _COL_SERIAL)
    item.setText("1²")

    assert item.text() == "1"
    assert project.sections[0].slice_index == 1
    view.close()
