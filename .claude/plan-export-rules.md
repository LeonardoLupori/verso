# Plan: one definition of "aligned" and shared export rules

Status: **implemented** (Phases A–D, merged 2026-11-27). This file keeps the
plan as it was decided; "Implementation notes" at the end say where the code
differs from it. The current behaviour is described in
[data-model.md](data-model.md#when-is-a-section-aligned) (the definition and
the export rules), [quantification.md](quantification.md) and
[ui-design.md](ui-design.md). The "survey" bugs named below were items of a
November 2026 code survey that has since been removed.

## Goal

Every export — quantification, images with overlay, aligned stack — decides
which sections to use, and how, through **one** engine function driven by
**one** set of rules saved in the project. The GUI, Python scripts and MATLAB
then produce the same output from the same project file.

Today eight places decide "is this section aligned", with different answers
(live vs saved plane, status checked or not, three different degeneracy
tests). The GUI also quantifies sections whose plane is only an automatic
series-interpolation guess, because those guesses are filled into the live
plane on load.

## Decisions

1. **Automatic proposals never count.** A section is aligned only once its
   alignment is saved (per-view Save or Ctrl+S). Series-interpolation guesses,
   unsaved DeepSlice output and unsaved edits are never used by an export.
2. **Rules are project-level**, saved in `project.json`, edited in one dialog,
   summarised on one line in each export dialog, with "stop" as the default for
   every rule. When a rule stops an export, a dialog lists what is missing and
   offers to change the rules. No per-run override.
3. **Batch auto control points** run only on sections with a saved alignment,
   and the Save/Discard prompt comes *before* the section list is built.
4. **Ctrl+S saves everything**, with no exceptions (unchanged behaviour). Saving
   DeepSlice output therefore makes it a saved alignment.
5. **QuickNII / VisuAlign exports ignore the rules.** They are a project format
   for continuing work elsewhere: they always write every section, with an
   anchoring only for saved alignments (they already do this).
6. **No backwards compatibility.** VERSO is in early development: rename and
   remove directly, no deprecated aliases, no migration code. Old projects and
   scripts may break.
7. **The GUI must stay responsive.** No disk access while the Overview
   repaints or refreshes.

## The definition

```python
# engine/anchoring/core.py
def is_valid_plane(anchoring) -> bool:
    """9 values whose u and v span a plane (|u × v| > 0)."""

# engine/model/alignment.py
@property
def registered_anchoring(self) -> list[float] | None:
    """The saved plane if this section counts as aligned for exports, else None."""
    if self.status != AlignmentStatus.COMPLETE or not is_valid_plane(self.stored_anchoring):
        return None
    return self.stored_anchoring

@property
def is_registered(self) -> bool:
    return self.registered_anchoring is not None

@property
def has_unsaved_plane_edits(self) -> bool:
    """A saved plane exists and the live plane has been changed since."""

@property
def has_current_anchoring(self) -> bool:
    """The live plane exists (saved, edited or guessed). For editing and display only."""

@classmethod
def from_plane(cls, anchoring) -> Alignment:
    """A saved, COMPLETE alignment — the one way scripts and importers create one."""
```

Code that needs the plane reads `registered_anchoring` and handles `None`, so
the check and the read can never disagree. `has_current_anchoring` replaces
the old `is_anchored` property (renamed because it read like "aligned" but
looked at the live plane, which caused the divergence).

## The rules

```python
# engine/export_rules.py
@dataclass
class ExportRules:
    """What every export does when a section is missing a step. Saved in project.json."""
    no_alignment: Literal["stop", "skip"] = "stop"
    no_control_points: Literal["stop", "alignment_only"] = "stop"
    no_mask: Literal["stop", "whole_image"] = "stop"
```

Same module, kept small and readable:

- `Step` enum (`ALIGNMENT`, `CONTROL_POINTS`, `MASK`).
- `RULES`: **one table** describing each rule — title, the two choices,
  the long description, which exports it applies to. The rules dialog, the
  summary line, the "export stopped" dialog and the Ready tooltip are all built
  from it in a loop. No rule text is written twice.
- `section_verdict(section, rules, uses, *, has_mask) -> SectionVerdict` —
  pure, no disk access. Says what is missing and what the export will do
  (process / alignment only / whole image / skip / stop). Shared by the gate
  and the Overview column.
- `check_sections(sections, rules, uses, project_dir) -> ExportPlan` — the one
  gate. Checks mask files on disk, calls `section_verdict`, raises
  `ExportStopped` (listing sections per missing step, plus any with
  `has_unsaved_plane_edits`) or returns the sections to process and which
  fallbacks were applied.
- `write_export_info(path, rules, plan)` — writes `export_info.json` (rules
  used, skipped and fallback sections) next to every export.

Which steps each export uses (a constant next to each exporter):

| Export | Alignment | Control points | Mask |
|---|---|---|---|
| Quantification | ✓ | ✓ | ✓ |
| Images with overlay | ✓ | ✓ | – |
| Aligned stack | ✓ | ✓ | only with a background colour |
| QuickNII / VisuAlign | definition only, no rules | – | – |

## Simplicity rules for the implementation

1. One table for the rule texts, one verdict function, one gate.
2. The engine export entry points call the gate. The GUI calls the same
   gate once before starting, only to show the "export stopped" dialog
   immediately.
3. `QuantifyOptions.include_unwarped_affine` / `include_unmasked_wholeframe`
   are deleted, not kept alongside the rules.
4. Export loops live in the engine, with `on_progress` / `should_cancel`
   callbacks; the GUI only shows progress. This removes the GUI copies of the
   image and stack loops.
5. All three exports create their output folder with one helper
   (`quant_export.make_output_dir`), which removes the second timestamp format.
6. `Alignment.from_plane` replaces the `__post_init__` mirroring as the single
   way to create a saved alignment.

## Phases

Ship A–C in one release: after A alone, quantification stops on any guessed
section and the "skip" rule does not exist yet.

### Phase A — one definition of "aligned" (5 commits)

1. `is_valid_plane` in `anchoring/core.py`; replace
   `export_stack._has_usable_anchoring` and the snapshot check in
   `registration.py`.
2. `Alignment`: `registered_anchoring`, `is_registered`,
   `has_unsaved_plane_edits`, `from_plane`; rename `is_anchored` →
   `has_current_anchoring` (13 editing/display call sites); remove the
   `__post_init__` mirroring; rewrite the docstring. Fix the stale saved planes
   in `load_deepslice` ([quint_io.py:370](../src/verso/engine/io/quint_io.py#L370))
   and `interpolate_anchorings`
   ([series_interpolation.py:422-431](../src/verso/engine/anchoring/series_interpolation.py#L422-L431))
   by using `set_auto_proposal`.
3. Switch every output reader to `registered_anchoring`: `VersoRegistration`,
   `export_images`, `export_stack`, `elastix`, `quint_io`, series-interpolation
   keyframes, `status.py` (Align dot), flip warning.
4. MATLAB `loadProjectJson` checks `status == "complete"`; add a parity
   fixture with a section that has a plane but status `in_progress`.
5. Batch auto control points: Save/Discard prompt first, then list the
   registered sections ("38 of 50 sections have a saved alignment; 12 will be
   skipped"). Single-section button on a guessed section: "Save this section's
   alignment first". Fixes bug 10 of the survey.

Tests: replace `Alignment(current_anchoring=...)` with `from_plane` in the six
test helpers; add tests for guesses, DeepSlice-loaded files, degenerate planes,
and edited-since-save.

Size: ~18 files, about +200 / −80 lines including tests.

### Phase B — rules in the engine (4 commits)

1. `engine/export_rules.py` as above (~150 lines) with unit tests.
2. `Project.export_rules`, saved in `project.json`.
3. Quantification uses `check_sections`; delete the two `QuantifyOptions`
   flags; `rules=` parameter overrides the project's rules. The mask check now
   resolves relative paths (survey finding).
4. Engine export loops for images with overlay (moved from the GUI) and the
   aligned stack (progress/cancel added); both call `check_sections`; all
   three exports write `export_info.json`.

Size: 1 new module, ~8 files, about +450 / −200 lines including tests.

### Phase C — GUI (4 commits)

1. `gui/dialogs/export_rules.py`: rules dialog (built from `RULES`),
   one-line summary widget with **Change…**, and the "export stopped" dialog
   (**Change rules…** / **Show sections** selects the rows in the Overview /
   **Cancel**). Menu entry Export ▸ Export rules…. Saving the rules goes
   through the usual Save/Discard prompt when there are unsaved edits, so it
   does not add another path for bug 9 of the survey. *(Later: bug 9 is fixed
   and the prompt is removed; saving the rules writes only saved steps.)*
2. Summary line in the Quantify, Images and Stack dialogs (only the rules
   that apply); remove Quantify's "If a step is missing" box. The export
   controller drops its two loops and handles `ExportStopped` in one place.
3. Overview **Ready** column: green *Ready*, amber *Alignment only* /
   *Whole image*, gray *Skipped*, red *Stops export*; tooltip lists what is
   missing. Responsiveness: the column calls `section_verdict` with a cached
   "mask on disk" flag — filled on project load and updated wherever VERSO
   writes or deletes a mask (route these through one engine helper so the cache
   has one update point). Only the export gate touches the disk. Refreshes on
   the same triggers as the status dots; a rules change refreshes the column
   once.
4. GUI tests (offscreen): rules dialog round trip, summary text per export,
   Ready values, stopped dialog. None exist today for the export controller or
   the Overview.

Size: ~8 files, about +450 / −200 lines including tests.

### Phase D — docs (1 commit)

`data-model.md` (`export_rules`, the definition), `quantification.md` (gates →
rules), `ui-design.md` (rules dialog, summary line, Ready column),
`matlab-port.md` (status check), Alignment docstring.

**Total:** ~14 commits, ~35 files, 2 new modules, about +1,100 / −500 lines,
roughly half of the additions tests.

## Rules dialog wording (draft)

```
Export rules
These rules decide what happens when a section is missing a step. They are saved
with the project and apply to every export. Each export records the rules it used.

Sections without a saved alignment
  ● Stop the export and list them
  ○ Skip them
  A section counts as aligned only after its alignment has been saved (Save in the
  Align view, or Ctrl+S). The automatic guesses shown for unsaved sections are never
  used. Skipped sections are listed in the export's export_info.json.
  Applies to: quantification, images with overlay, aligned stack.

Sections without warp control points
  ● Stop the export and list them
  ○ Use the alignment only (no warp)
  Control points (Warp view) correct local distortions such as tears or compression.
  Without them the atlas follows the straight alignment only, which is usually less
  accurate towards the edges of the section.
  Applies to: quantification, images with overlay, aligned stack.

Sections without a slice mask
  ● Stop the export and list them
  ○ Use the whole image
  The slice mask (Prep view) marks which part of the image is tissue. Without it,
  quantification includes everything in the frame, background included, and the
  aligned stack does not blank the area around the tissue.
  Applies to: quantification; aligned stack when a background colour is chosen.

QuickNII and VisuAlign exports are not affected: they always write every section,
with an anchoring only for saved alignments.
                                                           [Cancel]  [Save]
```

Summary line in an export dialog:

```
If a step is missing: no saved alignment → stop · no control points → alignment only   [Change…]
```

## Breaking changes (accepted)

- `QuantifyOptions` loses `include_unwarped_affine` / `include_unmasked_wholeframe`
  → use `rules=ExportRules(...)` or the project's rules.
- `Alignment(current_anchoring=...)` is no longer aligned → `Alignment.from_plane(...)`.
- `Alignment.is_anchored` → `has_current_anchoring`.
- `VersoRegistration` and MATLAB reject sections without a saved, COMPLETE
  alignment.
- Project files gain `export_rules`; files from before the change may not load.

## Out of scope, recorded

- **Unsaved edits reach the disk on any project write** (survey bug 9). Not
  fixed here; Phase C only avoids adding another path for it. *(Fixed later
  with `SavedSteps`, issue #77.)*

## Implementation notes

Where the implementation differs from the plan above, and why:

- **One plane test everywhere.** The old vector check `is_anchored()` ("not all
  zeros") was replaced by `is_valid_plane()` in every caller, not only in the
  three geometry checks. A non-zero but degenerate plane (`u ∥ v`) is now
  rejected everywhere, including series interpolation and DeepSlice parsing.
- **Ready column without a cache.** The column uses the same signal as the
  Slice mask dot next to it (a mask path is saved) instead of a cached disk
  check, so it never touches the disk. Only the export gate checks that the
  mask file exists; the two disagree only if a mask is deleted outside VERSO,
  and then the export stops with "no slice mask".
- **Mask paths are not stored at all.** The gate uses the same existence
  check as the code that loads masks (`has_slice_mask`), so they always agree.
  Since #78 the slice-mask and thumbnail paths are derived from the project
  folder on load (`Project.use_folder`), so there is nothing left to resolve.
- **The aligned stack gets its own folder**
  (`exports/aligned_stack_<ts>/aligned_stack.ome.tif`), so every export is one
  folder with an `export_info.json`.
- **Quantification's rules check runs after its dialog**, like the other
  exports, so a change made with Change… in the dialog is the one checked.
- **MATLAB tests** were not run at the time (no licence on the development
  machine). They now run in the `matlab` job of the GitHub Actions workflow
  (`.github/workflows/tests.yml`).
- **The Ready column shows icons, not text** (decided after the first version):
  a green check, an amber warning for a fallback, a red cross for "stops", a
  gray dash for "skipped", as narrow as the status dots. There is no *Unsaved*
  state: the Align dot already shows unsaved edits, every export asks to save
  or discard them first, and either way the icon stays the same. For this,
  `section_verdict` now reports the missing steps also when the alignment has
  unsaved edits, flagged alongside.
- **Names that changed from the plan.** `check_sections(sections, rules, uses)`
  takes no project folder (the mask paths are already absolute); the output
  folder helper is `make_export_dir` in `engine/export_rules.py` (not
  `quant_export.make_output_dir`); `write_export_info(out_dir, plan)` takes the
  plan, which carries the rules. The image export loops share
  `run_per_section` and return an `ExportRun`.
