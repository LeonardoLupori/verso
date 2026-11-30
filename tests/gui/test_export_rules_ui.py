"""Export rules in the GUI: the editor, the summary line, the stop prompt, the Ready column."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication, QGroupBox

from verso.engine.export_rules import RULES, ExportRules, Step
from verso.engine.model.alignment import Alignment, ControlPoint, WarpState
from verso.engine.model.project import AtlasRef, Preprocessing, Project, Section
from verso.engine.quantification import QUANTIFY_USES
from verso.gui.controllers.export_controller import ExportController
from verso.gui.dialogs import export_rules as rules_ui
from verso.gui.dialogs.export_rules import ExportRulesDialog, RulesSummary
from verso.gui.views.overview_view import _ICON_ROLE, _ready_cell

_PLANE = [0.0, 264.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]


@pytest.fixture(scope="module")
def _qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _section(sid: str, *, saved: bool = True, cps: bool = True, mask: bool = True) -> Section:
    alignment = Alignment.from_plane(_PLANE) if saved else Alignment()
    return Section(
        id=sid,
        slice_index=1,
        original_path=f"{sid}.tif",
        thumbnail_path=f"{sid}.tif",
        preprocessing=Preprocessing(slice_mask_path=f"{sid}-mask.png" if mask else None),
        alignment=alignment,
        warp=WarpState(control_points=[ControlPoint(1.0, 2.0, 3.0, 4.0)] if cps else []),
    )


# --- the editor --------------------------------------------------------------


def test_rules_dialog_has_one_box_per_rule_and_round_trips(_qapp):
    rules = ExportRules(no_alignment="skip", no_mask="whole_image")
    dlg = ExportRulesDialog(rules)

    titles = [box.title() for box in dlg.findChildren(QGroupBox)]
    assert titles == [rule.title for rule in RULES]
    assert dlg.rules() == rules

    dlg._fallback_buttons["no_control_points"].setChecked(True)
    assert dlg.rules().no_control_points == "alignment_only"


# --- the summary line --------------------------------------------------------


def test_summary_shows_only_the_rules_the_export_uses_and_follows_changes(_qapp):
    new_rules = ExportRules(no_control_points="alignment_only")
    summary = RulesSummary(
        ExportRules(), {Step.ALIGNMENT, Step.CONTROL_POINTS}, edit_rules=lambda: new_rules
    )
    text = summary._text.text()
    assert "no saved alignment → stop" in text and "no warp control points → stop" in text
    assert "slice mask" not in text

    summary._on_change()
    assert "no warp control points → alignment only" in summary._text.text()

    summary.set_uses(QUANTIFY_USES)
    assert "no slice mask → stop" in summary._text.text()


# --- the stop prompt ---------------------------------------------------------


def _controller(monkeypatch, project, choices, new_rules=None):
    """An ExportController on a fake window; ``choices`` are the stop-prompt answers."""
    shown: list[set[str]] = []
    window = SimpleNamespace(
        _state=SimpleNamespace(project=project),
        show_sections_in_overview=shown.append,
    )
    controller = ExportController(window)
    answers = iter(choices)
    monkeypatch.setattr(rules_ui, "ask_after_export_stopped", lambda *_: next(answers))

    def edit():
        if new_rules is None:
            return None
        project.export_rules = new_rules
        return new_rules

    monkeypatch.setattr(controller, "edit_export_rules", edit)
    return controller, shown


def test_changing_the_rules_from_the_stop_prompt_lets_the_export_continue(monkeypatch, _qapp):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a", cps=False)])
    controller, _shown = _controller(
        monkeypatch,
        project,
        [rules_ui.CHANGE_RULES],
        new_rules=ExportRules(no_control_points="alignment_only"),
    )

    plan = controller._check_rules(project, project.sections, {Step.ALIGNMENT, Step.CONTROL_POINTS})

    assert plan is not None and [s.id for s in plan.sections] == ["a"]


def test_show_sections_selects_the_sections_that_stop_the_export(monkeypatch, _qapp):
    sections = [_section("ok"), _section("guess", saved=False)]
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=sections)
    controller, shown = _controller(monkeypatch, project, [rules_ui.SHOW_SECTIONS])

    assert controller._check_rules(project, sections, {Step.ALIGNMENT}) is None
    assert shown == [{"guess"}]


# --- the Ready column --------------------------------------------------------


def test_overview_shows_a_ready_column_that_follows_the_rules(_qapp):
    from verso.gui.state import AppState
    from verso.gui.views.overview_view import _COL_READY, OverviewView

    project = Project(
        name="p",
        atlas=AtlasRef(name="a"),
        sections=[_section("a"), _section("b", saved=False)],
    )
    state = AppState()
    state.load_project(project)
    view = OverviewView(state)
    view.show()
    view.load_project(project)

    def ready_icons():
        return [view._table.item(row, _COL_READY).data(_ICON_ROLE) for row in range(2)]

    assert view._table.horizontalHeaderItem(_COL_READY).text() == "Ready"
    assert ready_icons() == ["check.svg", "x.svg"]

    project.export_rules = ExportRules(no_alignment="skip")
    view.refresh()
    assert ready_icons() == ["check.svg", "minus.svg"]
    # An icon column, as narrow as the other status columns.
    assert view._table.item(0, _COL_READY).text() == ""
    view.grab()  # paints every icon through the delegate
    view.close()


@pytest.mark.parametrize(
    ("section", "rules", "icon", "tip"),
    [
        (_section("a"), ExportRules(), "check.svg", "every step"),
        (_section("a", cps=False), ExportRules(), "x.svg", "no warp control points"),
        (_section("a", saved=False), ExportRules(no_alignment="skip"), "minus.svg", "left out"),
        (
            _section("a", cps=False, mask=False),
            ExportRules(no_control_points="alignment_only", no_mask="whole_image"),
            "triangle-alert.svg",
            "no warp control points → use the alignment only (no warp)\n"
            "no slice mask → use the whole image",
        ),
    ],
)
def test_ready_cell_follows_the_export_verdict(section, rules, icon, tip):
    cell_icon, _color, tooltip = _ready_cell(section, rules)
    assert cell_icon == icon
    assert tip in tooltip.lower()


def test_ready_cell_ignores_unsaved_alignment_edits():
    """The Align dot shows unsaved edits; saving or discarding them keeps this icon."""
    section = _section("a", cps=False)
    section.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    assert _ready_cell(section, ExportRules())[0] == "x.svg"
    assert _ready_cell(section, ExportRules(no_control_points="alignment_only"))[0] == (
        "triangle-alert.svg"
    )
