"""Tests for engine/export_rules.py — the one gate every export goes through."""

from __future__ import annotations

import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import pytest

from fakes import CORONAL_25UM, make_section
from verso.engine import export_rules
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import (
    RULE_FOR,
    RULES,
    ExportRules,
    ExportStopped,
    Step,
    check_sections,
    make_export_dir,
    rules_summary,
    run_per_section,
    section_verdict,
    write_export_info,
)
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project, Section

_PLANE = CORONAL_25UM
_ALL = frozenset(Step)


def _section(
    name: str,
    *,
    saved: bool = True,
    cps: bool = True,
    mask_path: str | None = None,
) -> Section:
    return make_section(
        name,
        thumbnail_path=f"{name}.tif",
        mask_path=mask_path,
        plane=_PLANE,
        saved=saved,
        cps=[ControlPoint(1.0, 2.0, 3.0, 4.0)] if cps else [],
    )


@pytest.fixture
def mask_file(tmp_path: Path) -> str:
    path = tmp_path / "mask.png"
    path.write_bytes(b"")
    return str(path)


# --- the rules ---------------------------------------------------------------


def test_rules_table_covers_every_step_and_setting():
    assert {rule.step for rule in RULES} == set(Step)
    assert {rule.setting for rule in RULES} == {f.name for f in fields(ExportRules)}
    assert all(RULE_FOR[rule.step] is rule for rule in RULES)


def test_default_rules_stop_on_everything():
    rules = ExportRules()
    assert all(rules.stops(step) for step in Step)


def test_rules_reject_unknown_values():
    with pytest.raises(ValueError, match="no_mask"):
        ExportRules(no_mask="skip")  # "skip" is the alignment fallback, not the mask's


def test_rules_round_trip_through_the_project_file():
    rules = ExportRules(no_alignment="skip", no_control_points="alignment_only")
    assert ExportRules.from_dict(rules.to_dict()) == rules

    project = Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), export_rules=rules)
    assert Project.from_dict(json.loads(json.dumps(project.to_dict()))).export_rules == rules


def test_rules_summary_lists_only_the_steps_the_export_uses():
    rules = ExportRules(no_control_points="alignment_only")
    assert (
        rules_summary(rules, {Step.ALIGNMENT, Step.CONTROL_POINTS})
        == "no saved alignment → stop · no warp control points → alignment only"
    )
    assert rules_summary(rules, _ALL).endswith(" · no slice mask → stop")


# --- section_verdict ---------------------------------------------------------


def test_complete_section_is_ready():
    verdict = section_verdict(_section("a"), ExportRules(), _ALL, has_mask=True)
    assert not verdict.stops_export and not verdict.fallbacks and not verdict.skipped


def test_unsaved_section_is_judged_on_its_alignment_alone():
    # A proposal usually has no control points either; only the alignment counts.
    section = _section("a", saved=False, cps=False)
    stop = section_verdict(section, ExportRules(), _ALL, has_mask=False)
    assert stop.stops == (Step.ALIGNMENT,) and stop.fallbacks == ()

    skip = section_verdict(section, ExportRules(no_alignment="skip"), _ALL, has_mask=False)
    assert skip.skipped and not skip.stops_export


def test_missing_steps_stop_or_fall_back_per_rule():
    section = _section("a", cps=False)
    rules = ExportRules(no_control_points="alignment_only")
    verdict = section_verdict(section, rules, _ALL, has_mask=False)
    assert verdict.fallbacks == (Step.CONTROL_POINTS,)
    assert verdict.stops == (Step.MASK,)


def test_steps_the_export_does_not_use_are_ignored():
    uses = {Step.ALIGNMENT, Step.CONTROL_POINTS}  # e.g. images with overlay
    verdict = section_verdict(_section("a"), ExportRules(), uses, has_mask=False)
    assert not verdict.stops_export


def test_unsaved_plane_edits_always_stop():
    section = _section("a")
    section.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    rules = ExportRules(no_alignment="skip", no_control_points="alignment_only")
    assert section_verdict(section, rules, _ALL, has_mask=True).unsaved_plane_edits


def test_unsaved_plane_edits_still_report_the_missing_steps():
    section = _section("a", cps=False)
    section.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    verdict = section_verdict(section, ExportRules(), _ALL, has_mask=True)
    assert verdict.unsaved_plane_edits
    assert verdict.stops == (Step.CONTROL_POINTS,)


# --- check_sections ----------------------------------------------------------


def test_check_sections_raises_with_sections_grouped_by_missing_step(mask_file):
    sections = [
        _section("ok", mask_path=mask_file),
        _section("guess", saved=False),
        _section("no_cps", cps=False, mask_path=mask_file),
    ]
    with pytest.raises(ExportStopped) as info:
        check_sections(sections, ExportRules(), _ALL)

    stopped = info.value
    assert [s.id for s in stopped.missing[Step.ALIGNMENT]] == ["guess"]
    assert [s.id for s in stopped.missing[Step.CONTROL_POINTS]] == ["no_cps"]
    message = str(stopped)
    assert "no saved alignment:\n  guess.tif" in message
    assert "no warp control points:\n  no_cps.tif" in message
    assert "Change the export rules" in message


def test_export_stopped_counts_each_reason_and_lists_each_section_once(mask_file):
    edited = _section("edited", cps=False, mask_path=mask_file)
    edited.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    sections = [
        _section("guess", saved=False),
        edited,  # stops twice: unsaved edits and no control points
        _section("no_cps", cps=False, mask_path=mask_file),
    ]
    with pytest.raises(ExportStopped) as info:
        check_sections(sections, ExportRules(), _ALL)

    stopped = info.value
    assert stopped.counts().splitlines() == [
        "1 section(s) have unsaved alignment edits.",
        "1 section(s) have no saved alignment.",
        "2 section(s) have no warp control points.",
    ]
    assert [s.id for s in stopped.sections] == ["edited", "guess", "no_cps"]


def test_check_sections_reports_unsaved_plane_edits(mask_file):
    edited = _section("edited", mask_path=mask_file)
    edited.alignment.current_anchoring = [v + 1.0 for v in _PLANE]
    with pytest.raises(ExportStopped, match="not saved") as info:
        check_sections([edited], ExportRules(), _ALL)
    assert info.value.unsaved == [edited]


def test_check_sections_applies_fallbacks_and_keeps_order():
    sections = [_section("b", cps=False), _section("guess", saved=False), _section("a")]
    rules = ExportRules(
        no_alignment="skip", no_control_points="alignment_only", no_mask="whole_image"
    )

    plan = check_sections(sections, rules, _ALL)

    assert [s.id for s in plan.sections] == ["b", "a"]
    assert [s.id for s in plan.skipped] == ["guess"]
    assert [s.id for s in plan.fallbacks[Step.CONTROL_POINTS]] == ["b"]
    assert [s.id for s in plan.fallbacks[Step.MASK]] == ["b", "a"]
    assert plan.fallback_notes() == [
        "1 section(s) with no saved alignment: skip",
        "1 section(s) with no warp control points: alignment only",
        "2 section(s) with no slice mask: whole image",
    ]


def test_mask_is_checked_on_disk(mask_file):
    missing_file = _section("a", mask_path=mask_file + ".gone")
    with pytest.raises(ExportStopped, match="no slice mask"):
        check_sections([missing_file], ExportRules(), _ALL)
    assert check_sections([_section("b", mask_path=mask_file)], ExportRules(), _ALL).sections


# --- running an export -------------------------------------------------------


def test_run_per_section_collects_errors_and_reports_progress():
    sections = [_section("a"), _section("b"), _section("c")]
    progress = []

    def work(section):
        if section.id == "b":
            raise OSError("unreadable")
        return section.id

    results, errors = run_per_section(
        sections, work, on_progress=lambda done, total, name: progress.append((done, total, name))
    )
    assert results == ["a", "c"]
    assert errors == ["b.tif: unreadable"]
    assert progress == [(0, 3, "a.tif"), (1, 3, "b.tif"), (2, 3, "c.tif")]


def test_run_per_section_stops_when_cancelled():
    calls = []
    with pytest.raises(Cancelled):
        run_per_section(
            [_section("a"), _section("b")],
            lambda s: calls.append(s.id),
            should_cancel=lambda: len(calls) == 1,
        )
    assert calls == ["a"]


def test_export_dirs_started_in_the_same_second_are_kept_apart(tmp_path, monkeypatch):
    class _SameSecond(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 10, 0, 0)

    monkeypatch.setattr(export_rules, "datetime", _SameSecond)

    names = [make_export_dir(tmp_path / "exports", "aligned_stack").name for _ in range(3)]

    assert names == [
        "aligned_stack_20261203-100000",
        "aligned_stack_20261203-100000-2",
        "aligned_stack_20261203-100000-3",
    ]


def test_export_info_records_rules_and_what_happened(tmp_path):
    rules = ExportRules(no_alignment="skip")
    plan = check_sections(
        [_section("a"), _section("guess", saved=False)],
        rules,
        {Step.ALIGNMENT, Step.CONTROL_POINTS},
    )
    out_dir = make_export_dir(tmp_path, "images_with_overlay")
    assert out_dir.name.startswith("images_with_overlay_")

    info = json.loads(write_export_info(out_dir, plan).read_text())

    assert info["exported"] == ["a.tif"]
    assert info["steps_used"] == ["alignment", "control_points"]
    assert info["no_alignment"] == {"rule": "skip", "sections": ["guess.tif"]}
    assert info["no_control_points"] == {"rule": "stop", "sections": []}
