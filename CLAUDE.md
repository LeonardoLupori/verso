# CLAUDE.md

This file provides guidance to Claude Code when working on the VERSO codebase.

**VERSO** — Easy Registration of SectiOns. A desktop application for registering serial histological brain sections to 3D reference atlases, replacing the QuickNII → VisuAlign → PyNutil pipeline with a single tool.

## Quick reference

```bash
uv sync                              # install all dependencies
uv run python -m verso               # launch GUI
uv run pytest                        # run all tests but the slow ones
uv run pytest -m slow                # slow tests: real elastix (~40 s); run after changing engine/elastix.py
uv run pytest -m ""                  # every test
uv run pytest tests/engine/          # engine tests only (no display needed)
uv run pytest tests/test_file.py::test_name  # single test
uv run pytest --cov                  # tests with coverage report
uv run ruff check src/ tests/        # lint
uv run ruff format src/ tests/       # format
```

## Architecture

### Engine / GUI separation (strict)

This is the single most important architectural rule. **Every computation lives in `engine/`. The GUI only calls engine functions and displays results.**

```
user scripts ──→ verso.engine ←── verso.gui
```

- `engine/` is pure Python. It must **never** import from PyQt6, pyqtgraph, or `verso.gui` (ruff's banned-api rule, TID251 in `pyproject.toml`, refuses such an import anywhere outside `gui/`, `__main__.py` and `tests/gui/`).
- `gui/` consumes engine functions. All GUI code lives here.
- `engine/__init__.py` is the public API surface — it re-exports key functions so users can write `from verso.engine import VersoRegistration`.

If you are writing a function that does computation, image processing, file I/O, or data manipulation, it goes in `engine/`. If you are writing a function that creates widgets, handles mouse events, or updates the display, it goes in `gui/`.

### Package layout

```
src/verso/
├── engine/   # pure-Python computation, I/O, data model — public API in engine/__init__.py
└── gui/      # PyQt6 views, widgets, dialogs — depends on engine, never the reverse
```

### Non-destructive workflow

Original images are never modified. All preprocessing (flip, masks, contrast) is stored as parameters in `project.json` and applied on-the-fly. Copies are only created on export.

### Background jobs

Long GUI operations (DeepSlice, batch masks, automatic control points, quantification, the image and stack exports, the QuickNII/VisuAlign PNG copies, Add images, project creation, Save project as) run in a `BackgroundJob` (`gui/jobs.py`) behind a modal progress dialog. **Workers never modify the project**: they return results, and the job's `on_done` applies them on the UI thread. A cancelled job skips `on_done`, so it keeps nothing. Engine functions a job calls take `should_cancel` and raise `Cancelled` (`engine/cancel.py`). See [.claude/ui-design.md](.claude/ui-design.md#menu-bar) for the dialog's behaviour.

## Technology stack

- **Python 3.12**, managed by uv
- **PyQt6** — GUI framework
- **pyqtgraph** — image canvas (QGraphicsView, painted by Qt on the CPU; no OpenGL viewport)
- **numpy** — array computation
- **scipy** — Delaunay triangulation (`scipy.spatial.Delaunay`)
- **opencv-python-headless (cv2)** — image warping (`cv2.remap`)
- **tifffile** — TIFF/OME-TIFF I/O
- **scikit-image** — general image operations
- **brainglobe-atlasapi** — atlas volumes and metadata

## Key technical decisions

### Image resolution tiers

| Tier | Resolution | Purpose |
|---|---|---|
| Full resolution | Original (e.g., 20000×15000) | On disk, used only for final export |
| Working resolution | `Project.working_scale × original` | Interactive registration, masks, warping |
| Filmstrip thumbnail | ≤ `FILMSTRIP_MAX_SIDE` = 150 px on long side | Overview table, filmstrip nav |

Control points and masks are defined in working-resolution space. The ratio `Project.working_scale = working_long_side / original_long_side` is uniform across all sections — derived once at import from the largest image so its longest side fits within `THUMBNAIL_MAX_SIDE` (2000 px; see `compute_working_scale` in `engine/io/image_io.py`) — and is stored so full-resolution export can scale back up.

### Warping algorithm

**Delaunay triangulation (piecewise affine)**, matching VisuAlign's approach. Not TPS or RBF. See [.claude/warping.md](.claude/warping.md) for algorithm details and reference implementation.

Key points:
- Only the atlas overlay is warped per drag event, not the background
- The outline overlay is sampled at **display resolution** so its lines stay ~1 screen pixel wide (VisuAlign parity), capped at `_OUTLINE_MAX_SIDE` (`_OUTLINE_DRAG_MAX_SIDE` while dragging)
- The atlas slice is cached and only re-warped during a CP drag; `build_backward_remap` uses a per-triangle affine — `warp_overlay` takes ~23 ms at the 640 px drag cap, and a whole drag frame (warp, redraw, paint) ~40 ms (~25 fps)
- Four invisible corner anchors (src=dst) ensure full overlay coverage (convex hull constraint)

### QuickNII/VisuAlign compatibility

**Critical requirement.** VERSO must read and write the QuickNII/VisuAlign JSON alignment format natively. See [.claude/quint-compat.md](.claude/quint-compat.md) for format details.

### Aligned sections and export rules

**Critical requirement.** A section is aligned only when it has a saved, `complete` alignment. Every output (quantification, image exports, `VersoRegistration`, elastix, QuickNII/VisuAlign writers) reads it through `Alignment.registered_anchoring` / `is_registered`; `current_anchoring` / `has_current_anchoring` include automatic proposals and unsaved edits and are for editing and display only. Every export picks its sections through `check_sections` in `engine/export_rules.py`, driven by `project.export_rules` — don't add per-export checkboxes or gates. See [.claude/data-model.md](.claude/data-model.md#when-is-a-section-aligned).

### Supported atlases

**Critical requirement.** VERSO supports only the atlases in `SUPPORTED_ATLASES` (`engine/constants.py`); creating or opening a project, importing a QuickNII/VisuAlign/DeepSlice file and MATLAB's `VersoRegistration` refuse any other. A feature that depends on a property of the atlas checks that atlas's capability in the registry, never its name, through one engine function `<feature>_unsupported_reason(...)`, whose reason the GUI also uses to disable or explain the feature. See [.claude/data-model.md](.claude/data-model.md#supported-atlases).

### MATLAB parity for `registration.py`

**Critical requirement.** `engine/registration.py` (`VersoRegistration`) is VERSO's public entry point for non-GUI/scripting users, and has a MATLAB mirror in `matlab/+verso/VersoRegistration.m`. Whenever `registration.py`'s public API changes — a new public method, a signature change, a behavior change — the MATLAB class must be updated in the same change to keep numerical parity and a matching calling convention. See [.claude/matlab-port.md](.claude/matlab-port.md) for the axis-convention, atlas-cache, and Delaunay-warp parity notes the port depends on.

### pyqtgraph display

- Use `ImageItem` for numpy arrays: a uint8 plane plus a lookup table, with auto-downsample off (it re-averages the whole plane on every update)
- Stack the section's `ImageItem`s (one per channel, static, composited with `CompositionMode_Lighten`) under the atlas overlay `ImageItem` (updated on warp)
- `pg.setConfigOption('imageAxisOrder', 'row-major')` to match NumPy convention
- Built-in histogram widget for contrast adjustment

## Coding conventions

### Python style

- Use `ruff` for linting and formatting (configured in pyproject.toml)
- Type hints on all public functions
- Docstrings on all public functions (Google style)
- Dataclasses (or `@dataclass`) for data model types, not dicts
- Shared constants (atlas table, project folder names) live in
  `engine/constants.py`; don't hardcode them

### Testing

- Engine tests go in `tests/engine/` — these must run headless (no display server)
- GUI tests go in `tests/gui/` — these need a display
- Use `conftest.py` for shared fixtures (sample projects, test images); build fake
  atlases and sections with `tests/fakes.py` (`from fakes import fake_atlas,
  make_section`) instead of a per-file helper
- Every engine function gets a unit test before moving on
- A test that takes tens of seconds is marked `@pytest.mark.slow`; those are skipped by default
- CI: every push runs lint and `uv run pytest` on Linux (`.github/workflows/tests.yml`, with the
  MATLAB tests). The **Full tests** workflow (`full-tests.yml`) runs `uv run pytest -m "" --cov`
  on Linux, Windows and macOS once a week and when started by hand (Actions ▸ Full tests ▸ Run workflow)

### Git

- Commit messages: imperative mood, concise (`Add section serialization`, not `Added section serialization support`)
- One logical change per commit

## Project data model

User projects are folders, not single files:

```
my_experiment/
    project-verso.json   # all state, settings, metadata (DEFAULT_PROJECT_FILENAME)
    thumbnails/          # working-resolution OME-TIFFs
    masks/               # slice masks (1-bit PNG)
    annotations/         # point series + area masks, one folder each
    exports/             # export outputs (warped images, etc.)
```

Only the project folder and its JSON are created up front. **Every subfolder is created on demand by whatever writes the first file into it** — `thumbnails/` by `ensure_working_copy`, `masks/` by `save_mask`, `annotations/` by `save_annotations`, `exports/` by the export writers. Never scaffold them eagerly: a project should not carry an empty folder for a step the user has not reached. Correspondingly, every reader must guard with `.exists()`.

Original images are referenced by path in `section.original_path`, not copied. Thumbnail and slice-mask paths are **not stored**: a project owns the files in its folder, and `Project.load` derives both from where the project file is (`Project.use_folder`), so a project folder can be moved or copied. See [.claude/data-model.md](.claude/data-model.md) for the JSON schema.

## Save policy

Edits in Prep / Align / Warp are **drafts** — they live in memory only until the user persists them. The per-view SaveBar **Save** button ("Local changes") saves only the current slice/view, whereas `Ctrl+S` (File → Save all) is global: it saves every dirty section/step, the active view first, before writing `project.json` once, and never accepts an untouched automatic proposal (only the Align view's own Save does); **Save project as** makes an independent copy: it asks for a name and a location, copies the project's `thumbnails/`, `masks/` and `annotations/` into a new project folder (`copy_project_files`; not `exports/`, not the original images), saves everything into it and continues in the copy, leaving the original as last saved. The same bar offers **Clear edits** (revert unsaved changes to the last-saved version, or default if never saved) and **Reset** (wipe both saved and unsaved changes back to default). Drafts survive slice/view navigation; close, open-other-project, import, batch, and export operations prompt **Save all / Discard all / Cancel** if anything is dirty. **Discard all** reloads the project as last saved, on the same view and section; when the file cannot be read the operation is cancelled with the edits kept (on close it reloads nothing and the window closes). **File ▸ Revert to saved** does the same reload after a Yes / No question. See [.claude/ui-design.md](.claude/ui-design.md#properties-panel-right-dock) for the full SaveBar semantics.

Whatever writes `project.json` (a per-view Save, a settings change, a section-list edit, a flip), the file holds each section's alignment and warp as **last saved**, never an unsaved edit: `ProjectController.write_project` writes through `AppState.saved_steps` (`SavedSteps` in `engine/drafts.py`), which Save, Reset, Save all, a flip and the batch clears record into. **Clear edits** returns to those same saved steps. Code that changes a section's `alignment` or `warp` in place must either flag the step unsaved or record it as saved; otherwise the change reaches the file only with the next Save all. Undo restores the unsaved flag an edit started from, so code that changes a step's flag or saved state must also drop the undo history of the view showing it (`reset_undo`, or reload the section). A write of `project.json` that fails leaves the edits saved in memory and sets `AppState.project_file_outdated` until a write succeeds; while it is set the unsaved-changes prompt asks, and **Discard all** reloads the file as last written (so it also drops a flip or setting whose write failed). A slice mask that Save all cannot write stays an unsaved draft and is reported; the rest is saved.

**Settings** are not drafts: channel settings (name, colour, contrast, visibility) and the control-point style are written when the change is committed (slider release or a discrete edit), through `ProjectController.set_channels` / `set_cp_style`. Discard does not revert them.

A **flip** is not a draft. A flip that would delete a saved alignment, control points or unsaved Align / Warp edits asks first, and that warning cannot be switched off. Once confirmed, the flip is written to `project.json` at once, together with the wipe of that section's alignment and warp: flipping back restores nothing and Discard does not undo it. Prep's Save, Clear edits and Reset act on the slice mask only and leave the flip alone.

## GUI structure

Five application views (modes), switchable via toolbar:

1. **Overview** — table of all sections with progress tracking, batch operations
2. **Prep** — canvas for preprocessing (masks, flipping) with drawing tools
3. **Align** — canvas for atlas affine registration
4. **Warp** — canvas for nonlinear control-point warping
5. **Annotate** — canvas for point series and area annotations, a project-global set with its own Save (also saved by `Ctrl+S`)

Filmstrip (horizontal thumbnail strip) appears at the bottom of every view but the Overview. Panels use locked `QDockWidget` (no undocking, resize only).

See [.claude/ui-design.md](.claude/ui-design.md) for detailed view specifications.

## Reference docs

Detailed specifications that are too long for this file:

- [.claude/warping.md](.claude/warping.md) — Delaunay triangulation warping algorithm, reference code, performance budget
- [.claude/data-model.md](.claude/data-model.md) — project.json schema, Section fields, supported atlases and their capabilities, coordinate conventions
- [.claude/ui-design.md](.claude/ui-design.md) — detailed view layouts, navigation flow, widget specs
- [.claude/prep-view.md](.claude/prep-view.md) — Prep view specification
- [.claude/quint-compat.md](.claude/quint-compat.md) — QuickNII/VisuAlign JSON format, compatibility requirements
- [.claude/matlab-port.md](.claude/matlab-port.md) — MATLAB mirror of `registration.py`: BrainGlobe atlas cache/download format, axis conventions, Delaunay-warp parity notes
- [.claude/auto-registration.md](.claude/auto-registration.md) — automatic control points (elastix): pipeline, `ElastixParams`, how manual and automatic points interact, and the benchmark behind the defaults
- [.claude/quantification.md](.claude/quantification.md) — region quantification (intensity / area / dots) in `engine/quantification/`, Export ▸ Quantify GUI, and mid/coarse aggregation. The bundled `src/verso/resources/region_sets.json` (Allen structure-set membership) is regenerated by `scripts/generate_region_sets.py`.
- [.claude/plan-export-rules.md](.claude/plan-export-rules.md) — the plan behind the single definition of "aligned" and the shared export rules, with the decisions taken.
