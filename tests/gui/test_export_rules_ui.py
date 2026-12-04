"""Export rules in the GUI: the editor, the summary line, the stop prompt, the Ready column."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QGroupBox

from fakes import CORONAL_25UM, fake_atlas, make_section
from verso.engine.export_rules import RULES, ExportRules, ExportStopped, Step, check_sections
from verso.engine.io import image_io
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project, Section
from verso.engine.quantification import QUANTIFY_USES
from verso.gui import menus
from verso.gui.controllers.export_controller import ExportController
from verso.gui.dialogs import export_rules as rules_ui
from verso.gui.dialogs.export_rules import ExportRulesDialog, RulesSummary
from verso.gui.views.overview_view import _ICON_ROLE, _ready_cell

_PLANE = CORONAL_25UM


def _section(sid: str, *, saved: bool = True, cps: bool = True, mask: bool = True) -> Section:
    return make_section(
        sid,
        thumbnail_path=f"{sid}.tif",
        mask_path=f"{sid}-mask.png" if mask else None,
        plane=_PLANE if saved else None,
        cps=[ControlPoint(1.0, 2.0, 3.0, 4.0)] if cps else [],
    )


# --- the editor --------------------------------------------------------------


def test_rules_dialog_has_one_box_per_rule_and_round_trips():
    rules = ExportRules(no_alignment="skip", no_mask="whole_image")
    dlg = ExportRulesDialog(rules)

    titles = [box.title() for box in dlg.findChildren(QGroupBox)]
    assert titles == [rule.title for rule in RULES]
    assert dlg.rules() == rules

    dlg._fallback_buttons["no_control_points"].setChecked(True)
    assert dlg.rules().no_control_points == "alignment_only"


# --- the summary line --------------------------------------------------------


def test_summary_shows_only_the_rules_the_export_uses_and_follows_changes():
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


def test_changing_the_rules_from_the_stop_prompt_lets_the_export_continue(monkeypatch):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a", cps=False)])
    controller, _shown = _controller(
        monkeypatch,
        project,
        [rules_ui.CHANGE_RULES],
        new_rules=ExportRules(no_control_points="alignment_only"),
    )

    plan = controller._check_rules(project, project.sections, {Step.ALIGNMENT, Step.CONTROL_POINTS})

    assert plan is not None and [s.id for s in plan.sections] == ["a"]


def test_show_sections_hands_the_window_the_sections_that_stop_the_export(monkeypatch):
    sections = [_section("ok"), _section("guess", saved=False)]
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=sections)
    controller, shown = _controller(monkeypatch, project, [rules_ui.SHOW_SECTIONS])

    assert controller._check_rules(project, sections, {Step.ALIGNMENT}) is None
    assert shown == [{"guess"}]


def test_show_sections_switches_to_the_overview_and_selects_them(main_window, monkeypatch):
    monkeypatch.setattr(
        image_io, "ensure_working_copy", lambda _section, _scale: np.zeros((80, 100, 3), np.uint8)
    )
    atlas = fake_atlas(np.ones((40, 30, 20), np.int32))
    atlas.atlas_name = "allen_mouse_25um"
    atlas.resolution_um = 25.0
    main_window._state._atlas = atlas  # already loaded, so no atlas download starts
    plane = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]
    sections = [
        make_section("s001", 1, plane=plane, work=(100, 80)),
        make_section("s002", 2, work=(100, 80)),
        make_section("s003", 3, plane=plane, work=(100, 80)),
        make_section("s004", 4, work=(100, 80)),
    ]
    project = Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=sections)
    main_window._state.load_project(project)
    main_window.show()
    main_window._switch_view(menus.VIEW_PREP)
    monkeypatch.setattr(rules_ui, "ask_after_export_stopped", lambda *_: rules_ui.SHOW_SECTIONS)

    plan = main_window._export._check_rules(project, sections, {Step.ALIGNMENT})

    assert plan is None
    assert main_window._current_mode == "overview"
    assert main_window._stack.currentWidget() is main_window._overview
    assert main_window._overview.selected_rows() == [1, 3]


@pytest.mark.parametrize(
    ("choices", "new_rules"),
    [([None], None), ([rules_ui.CHANGE_RULES], None)],
    ids=["cancel", "rules left unchanged"],
)
def test_the_export_does_not_run_when_the_stop_prompt_is_not_resolved(
    monkeypatch, choices, new_rules
):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a", cps=False)])
    controller, shown = _controller(monkeypatch, project, choices, new_rules=new_rules)

    plan = controller._check_rules(project, project.sections, {Step.ALIGNMENT, Step.CONTROL_POINTS})

    assert plan is None
    assert shown == []
    assert project.export_rules == ExportRules()


def _stopped(*, missing: bool) -> ExportStopped:
    """Why an export stopped: a missing step, or only unsaved alignment edits."""
    section = _section("a", cps=not missing)
    if not missing:
        section.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    with pytest.raises(ExportStopped) as stopped:
        check_sections([section], ExportRules(), {Step.ALIGNMENT, Step.CONTROL_POINTS})
    assert bool(stopped.value.missing) is missing
    return stopped.value


def _press_in_stop_prompt(monkeypatch, label: str) -> list[list[str]]:
    """Press the button named ``label`` when the prompt opens; returns the buttons offered."""
    offered: list[list[str]] = []

    def exec_(box) -> int:
        offered.append([button.text() for button in box.buttons()])
        next(button for button in box.buttons() if label in button.text()).click()
        return 0

    monkeypatch.setattr(rules_ui.QMessageBox, "exec", exec_)
    return offered


@pytest.mark.parametrize(
    ("label", "choice"),
    [
        ("Change rules", rules_ui.CHANGE_RULES),
        ("Show sections", rules_ui.SHOW_SECTIONS),
        ("Cancel", None),
    ],
)
def test_stop_prompt_buttons_map_to_their_choice(monkeypatch, label, choice):
    offered = _press_in_stop_prompt(monkeypatch, label)

    assert rules_ui.ask_after_export_stopped(None, _stopped(missing=True)) == choice
    assert len(offered) == 1


def test_stop_prompt_offers_no_rule_change_for_unsaved_edits_alone(monkeypatch):
    # No rule lets an export continue past unsaved alignment edits.
    offered = _press_in_stop_prompt(monkeypatch, "Show sections")

    assert (
        rules_ui.ask_after_export_stopped(None, _stopped(missing=False)) == rules_ui.SHOW_SECTIONS
    )
    assert any("Show sections" in text for text in offered[0])
    assert not any("Change rules" in text for text in offered[0])


# --- Export > Export rules… --------------------------------------------------


def _rules_editor(monkeypatch, project, *, choose_fallback=True, accept=True, on_prompt=None):
    """An ExportController whose rules dialog is answered without being shown.

    Returns ``(controller, state, seen)``; ``seen.prompts`` counts the save
    prompts and ``seen.syncs`` lists the ``sync_dependent_ui`` arguments.
    """
    state = SimpleNamespace(project=project)
    seen = SimpleNamespace(prompts=0, syncs=[], proceed=True)

    def confirm_discard_active_draft() -> bool:
        seen.prompts += 1
        if on_prompt is not None:
            on_prompt(state)
        return seen.proceed

    window = SimpleNamespace(
        _state=state,
        confirm_discard_active_draft=confirm_discard_active_draft,
        sync_dependent_ui=lambda **kwargs: seen.syncs.append(kwargs),
    )

    def exec_(dialog) -> ExportRulesDialog.DialogCode:
        dialog._fallback_buttons["no_control_points"].setChecked(choose_fallback)
        code = ExportRulesDialog.DialogCode
        return code.Accepted if accept else code.Rejected

    monkeypatch.setattr(ExportRulesDialog, "exec", exec_)
    controller = ExportController(window)
    # The stand-in window cannot parent a dialog: build the real one without a parent.
    monkeypatch.setattr(
        rules_ui,
        "ExportRulesDialog",
        lambda rules, _parent: ExportRulesDialog(rules),
    )
    return controller, state, seen


_CHANGED = ExportRules(no_control_points="alignment_only")


def test_saving_the_rules_dialog_stores_the_rules_and_writes_the_project(monkeypatch):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a")])
    controller, _state, seen = _rules_editor(monkeypatch, project)

    assert controller.edit_export_rules() == _CHANGED

    assert project.export_rules == _CHANGED
    assert seen.prompts == 1  # unsaved edits are saved or discarded before the write
    assert seen.syncs == [{"write": True}]


@pytest.mark.parametrize(
    "answer",
    [{"accept": False}, {"choose_fallback": False}],
    ids=["dialog cancelled", "nothing changed"],
)
def test_the_rules_dialog_without_a_change_writes_nothing(monkeypatch, answer):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a")])
    controller, _state, seen = _rules_editor(monkeypatch, project, **answer)

    assert controller.edit_export_rules() is None

    assert project.export_rules == ExportRules()
    assert seen.prompts == 0 and seen.syncs == []


def test_cancelling_the_save_prompt_keeps_the_old_rules(monkeypatch):
    project = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a")])
    controller, _state, seen = _rules_editor(monkeypatch, project)
    seen.proceed = False

    assert controller.edit_export_rules() is None

    assert project.export_rules == ExportRules()
    assert seen.syncs == []


def test_new_rules_go_to_the_project_reloaded_by_discard(monkeypatch):
    old = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a")])
    reloaded = Project(name="p", atlas=AtlasRef(name="a"), sections=[_section("a")])

    def discard(state) -> None:
        state.project = reloaded

    controller, _state, _seen = _rules_editor(monkeypatch, old, on_prompt=discard)

    assert controller.edit_export_rules() == _CHANGED

    assert reloaded.export_rules == _CHANGED
    assert old.export_rules == ExportRules()


# --- the Ready column --------------------------------------------------------


def test_overview_shows_a_ready_column_that_follows_the_rules():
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
