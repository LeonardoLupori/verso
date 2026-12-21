"""Export rules — what every export does when a section is missing a step.

Every export (quantification, images with overlay, aligned stack) picks its
sections through one gate, :func:`check_sections`, driven by the project's
:class:`ExportRules` (saved in ``project.json``). QuickNII/VisuAlign exports are
a project format, not results, and ignore these rules.

Three steps can be missing from a section:

======================  ==================  ==========================
Missing step            Rule ``"stop"``     Fallback
======================  ==================  ==========================
saved alignment         stop the export     skip the section
warp control points     stop the export     use the alignment only
slice mask              stop the export     use the whole image
======================  ==================  ==========================

``"stop"`` is the default for all three. A section whose saved alignment was
edited after saving always stops the export: save or discard the edits first.

Everything describing a rule to people — dialog text, the summary line, error
messages — comes from the one :data:`RULES` table.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from verso.engine.cancel import CancelCallback, check_cancelled

if TYPE_CHECKING:
    from verso.engine.model.project import Section

_log = logging.getLogger(__name__)


STOP = "stop"
STOP_LABEL = "Stop the export and list them"


class Step(StrEnum):
    """A registration step an export can depend on."""

    ALIGNMENT = "alignment"
    CONTROL_POINTS = "control_points"
    MASK = "mask"


@dataclass(frozen=True)
class Rule:
    """How one missing step is described and handled. See :data:`RULES`."""

    step: Step
    setting: str  # the ExportRules attribute holding the choice
    fallback: str  # the choice other than "stop"
    missing: str  # "no saved alignment" — for messages and the summary line
    title: str  # rules-dialog heading
    fallback_label: str  # rules-dialog option for the fallback
    fallback_short: str  # summary line, e.g. "no control points → alignment only"
    description: str
    applies_to: str


RULES: tuple[Rule, ...] = (
    Rule(
        step=Step.ALIGNMENT,
        setting="no_alignment",
        fallback="skip",
        missing="no saved alignment",
        title="Sections without a saved alignment",
        fallback_label="Skip them",
        fallback_short="skip",
        description=(
            "A section counts as aligned only after its alignment has been saved "
            "(Save in the Align view, or Ctrl+S). The automatic guesses shown for "
            "unsaved sections are never used. Skipped sections are listed in the "
            "export's export_info.json."
        ),
        applies_to="quantification, images with overlay, aligned stack",
    ),
    Rule(
        step=Step.CONTROL_POINTS,
        setting="no_control_points",
        fallback="alignment_only",
        missing="no warp control points",
        title="Sections without warp control points",
        fallback_label="Use the alignment only (no warp)",
        fallback_short="alignment only",
        description=(
            "Control points (Warp view) correct local distortions such as tears or "
            "compression. Without them the atlas follows the straight alignment only, "
            "which is usually less accurate towards the edges of the section."
        ),
        applies_to="quantification, images with overlay, aligned stack",
    ),
    Rule(
        step=Step.MASK,
        setting="no_mask",
        fallback="whole_image",
        missing="no slice mask",
        title="Sections without a slice mask",
        fallback_label="Use the whole image",
        fallback_short="whole image",
        description=(
            "The slice mask (Prep view) marks which part of the image is tissue. "
            "Without it, quantification includes everything in the frame, background "
            "included, and the aligned stack does not blank the area around the tissue."
        ),
        applies_to="quantification; aligned stack when a background colour is chosen",
    ),
)

RULE_FOR: dict[Step, Rule] = {rule.step: rule for rule in RULES}


@dataclass
class ExportRules:
    """What every export does when a section is missing a step. Saved in project.json.

    Each field is ``"stop"`` (the default) or that step's fallback; see :data:`RULES`.
    """

    no_alignment: Literal["stop", "skip"] = STOP
    no_control_points: Literal["stop", "alignment_only"] = STOP
    no_mask: Literal["stop", "whole_image"] = STOP

    def __post_init__(self) -> None:
        for rule in RULES:
            value = getattr(self, rule.setting)
            if value not in (STOP, rule.fallback):
                raise ValueError(
                    f"{rule.setting} must be {STOP!r} or {rule.fallback!r}, got {value!r}"
                )

    def stops(self, step: Step) -> bool:
        """True when a section missing ``step`` stops the export."""
        return getattr(self, RULE_FOR[step].setting) == STOP

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, str]) -> ExportRules:
        return cls(**{rule.setting: d[rule.setting] for rule in RULES})


def has_slice_mask(section: Section) -> bool:
    """True when the section's slice-mask file exists on disk."""
    path = section.preprocessing.slice_mask_path
    return bool(path) and Path(path).exists()


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionVerdict:
    """What an export will do with one section under the rules."""

    stops: tuple[Step, ...] = ()  # missing steps whose rule is "stop"
    fallbacks: tuple[Step, ...] = ()  # missing steps handled by the rule's fallback
    unsaved_plane_edits: bool = False  # always stops, until the edits are saved or discarded

    @property
    def skipped(self) -> bool:
        return Step.ALIGNMENT in self.fallbacks


def section_verdict(
    section: Section, rules: ExportRules, uses: Iterable[Step], *, has_mask: bool
) -> SectionVerdict:
    """What an export depending on the steps in ``uses`` will do with ``section``.

    No disk access: ``has_mask`` says whether the slice-mask file exists (see
    :func:`has_slice_mask`). A section without a saved alignment is judged on
    that alone — its other steps don't matter if it isn't used. Unsaved edits to
    a saved alignment are flagged on their own: saving or discarding them leaves
    the missing steps unchanged.
    """
    uses = set(uses)
    alignment = section.alignment
    unsaved = False
    if Step.ALIGNMENT in uses and not alignment.is_registered:
        missing = [Step.ALIGNMENT]
    else:
        unsaved = alignment.has_unsaved_plane_edits
        present = {Step.CONTROL_POINTS: bool(section.warp.control_points), Step.MASK: has_mask}
        missing = [step for step, ok in present.items() if step in uses and not ok]
    return SectionVerdict(
        stops=tuple(step for step in missing if rules.stops(step)),
        fallbacks=tuple(step for step in missing if not rules.stops(step)),
        unsaved_plane_edits=unsaved,
    )


@dataclass
class ExportPlan:
    """What an export will process, and which fallbacks the rules applied."""

    rules: ExportRules
    uses: frozenset[Step]
    sections: list[Section]  # to process, in the given order
    fallbacks: dict[Step, list[Section]] = field(default_factory=dict)

    @property
    def skipped(self) -> list[Section]:
        """Sections left out because they have no saved alignment."""
        return self.fallbacks.get(Step.ALIGNMENT, [])

    def fallback_notes(self) -> list[str]:
        """One line per applied fallback.

        For example ``"2 section(s) with no slice mask: whole image"``.
        """
        return [
            f"{len(self.fallbacks[rule.step])} section(s) with {rule.missing}: "
            f"{rule.fallback_short}"
            for rule in RULES
            if self.fallbacks.get(rule.step)
        ]


class ExportStopped(RuntimeError):
    """The export rules stop this export.

    Attributes:
        missing: Sections per missing step whose rule is ``"stop"``.
        unsaved: Sections whose saved alignment has unsaved edits.
    """

    def __init__(self, missing: dict[Step, list[Section]], unsaved: list[Section]) -> None:
        self.missing = missing
        self.unsaved = unsaved
        super().__init__(self._message())

    def _message(self) -> str:
        parts = []
        if self.unsaved:
            parts.append(
                "These sections have alignment edits that are not saved; "
                "save or discard them first:" + _name_list(self.unsaved)
            )
        for rule in RULES:
            if self.missing.get(rule.step):
                parts.append(
                    f"These sections have {rule.missing}:" + _name_list(self.missing[rule.step])
                )
        if self.missing:
            parts.append("Change the export rules to continue without these steps.")
        return "\n\n".join(parts)

    @property
    def sections(self) -> list[Section]:
        """Every section that stops the export, each once, in first-seen order."""
        seen: dict[str, Section] = {}
        for section in [*self.unsaved, *(s for group in self.missing.values() for s in group)]:
            seen.setdefault(section.id, section)
        return list(seen.values())

    def counts(self) -> str:
        """One line per reason, e.g. ``"3 section(s) have no saved alignment."``."""
        lines = []
        if self.unsaved:
            lines.append(f"{len(self.unsaved)} section(s) have unsaved alignment edits.")
        for rule in RULES:
            if self.missing.get(rule.step):
                lines.append(f"{len(self.missing[rule.step])} section(s) have {rule.missing}.")
        return "\n".join(lines)


def _name_list(sections: list[Section]) -> str:
    return "".join(f"\n  {section.image_key}" for section in sections)


def rules_summary(rules: ExportRules, uses: Iterable[Step]) -> str:
    """The rules that apply to one export, on one line.

    For example ``"no saved alignment → stop · no warp control points → alignment only"``.
    """
    uses = set(uses)
    return " · ".join(
        f"{rule.missing} → {STOP if rules.stops(rule.step) else rule.fallback_short}"
        for rule in RULES
        if rule.step in uses
    )


def check_sections(
    sections: Iterable[Section], rules: ExportRules, uses: Iterable[Step]
) -> ExportPlan:
    """The one gate every export goes through.

    Args:
        sections: The sections the user asked to export, in output order.
        rules: The rules to apply (normally ``project.export_rules``).
        uses: The steps this export depends on.

    Returns:
        An :class:`ExportPlan` listing the sections to process and the fallbacks
        applied. Sections without a saved alignment are left out under the
        ``"skip"`` rule.

    Raises:
        ExportStopped: When a rule says stop, or a saved alignment has unsaved edits.
    """
    uses = frozenset(uses)
    missing: dict[Step, list[Section]] = {}
    fallbacks: dict[Step, list[Section]] = {}
    unsaved: list[Section] = []
    to_process: list[Section] = []
    for section in sections:
        has_mask = Step.MASK in uses and has_slice_mask(section)
        verdict = section_verdict(section, rules, uses, has_mask=has_mask)
        if verdict.unsaved_plane_edits:
            unsaved.append(section)
        for step in verdict.stops:
            missing.setdefault(step, []).append(section)
        for step in verdict.fallbacks:
            fallbacks.setdefault(step, []).append(section)
        if not verdict.skipped:
            to_process.append(section)
    if missing or unsaved:
        raise ExportStopped(missing, unsaved)
    plan = ExportPlan(rules=rules, uses=uses, sections=to_process, fallbacks=fallbacks)
    for note in plan.fallback_notes():
        _log.info("Export rules: %s", note)
    return plan


# ---------------------------------------------------------------------------
# Running an export
# ---------------------------------------------------------------------------


@dataclass
class ExportRun:
    """The outcome of an image export run (images with overlay, aligned stack)."""

    plan: ExportPlan
    out_dir: Path | None  # None when nothing was written
    written: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # one line per failed section


def run_per_section[T](
    sections: list[Section],
    work: Callable[[Section], T],
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: CancelCallback | None = None,
) -> tuple[list[T], list[str]]:
    """Call ``work(section)`` for each section, with progress, cancel and error collection.

    ``on_progress(done, total, name)`` is called before each section. A section
    whose ``work`` raises is reported in the returned errors and the run goes on.

    Returns:
        ``(results, errors)``.

    Raises:
        Cancelled: When ``should_cancel``, checked before each section, asks to stop.
    """
    results: list[T] = []
    errors: list[str] = []
    total = len(sections)
    for done, section in enumerate(sections):
        check_cancelled(should_cancel)
        if on_progress is not None:
            on_progress(done, total, section.image_key)
        try:
            results.append(work(section))
        except Exception as exc:
            _log.exception("Export failed for %s", section.image_key)
            errors.append(f"{section.image_key}: {exc}")
    return results, errors


def make_export_dir(base_dir: str | Path, kind: str) -> Path:
    """Create and return a new ``<base_dir>/<kind>_<YYYYMMDD-HHMMSS>/``.

    A run started in the same second as an earlier one gets ``-2``, ``-3``, …,
    so no two runs share a folder (or delete each other's on cancel).
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        out = base / (f"{kind}_{stamp}" if n == 1 else f"{kind}_{stamp}-{n}")
        try:
            out.mkdir()
        except FileExistsError:
            n += 1
            continue
        return out


def write_export_info(out_dir: Path, plan: ExportPlan, errors: list[str] | None = None) -> Path:
    """Write ``export_info.json``: the rules used and what happened to each section.

    Args:
        out_dir: The export's output folder.
        plan: The plan the export ran.
        errors: One line per section that failed during the run (as in
            ``ExportRun.errors``), written under ``"failed"``.
    """
    from verso import __version__

    info: dict = {
        "verso_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "steps_used": sorted(plan.uses),
        "exported": [section.image_key for section in plan.sections],
        "failed": list(errors or []),
    }
    for rule in RULES:
        info[rule.setting] = {
            "rule": getattr(plan.rules, rule.setting),
            "sections": [section.image_key for section in plan.fallbacks.get(rule.step, [])],
        }
    path = out_dir / "export_info.json"
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return path
