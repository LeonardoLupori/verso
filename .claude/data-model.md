# Data Model Reference

Source of truth: `src/verso/engine/model/project.py` and
`src/verso/engine/model/alignment.py`.

## Project folder layout

A user project is a folder containing one JSON file plus generated assets.
The JSON filename defaults to `project-verso.json`
(`DEFAULT_PROJECT_FILENAME` in `engine/model/project.py`).

```
my_experiment/
    project-verso.json     # all project state, settings, metadata
    thumbnails/            # working-resolution OME-TIFFs
    masks/                 # slice masks as 1-bit PNGs
    annotations/           # point series (points.csv) + area masks, one folder each
    exports/               # export outputs, one timestamped folder per run
        quantification_<YYYYMMDD-HHMMSS>/   # one folder per Export ▸ Quantify run
            intensity.csv / area.csv / dots.csv / dots_regions.csv   # pooled tables
            <image-slug>/  # only when "Separate output per slice" is on: same files per section
            export_info.json   # rules used, sections exported / skipped / with a fallback / failed
        images_with_overlay_<YYYYMMDD-HHMMSS>/   # PNGs + export_info.json
        aligned_stack_<YYYYMMDD-HHMMSS>/         # aligned_stack.ome.tif + export_info.json
```

Every export folder (quantification, images with overlay, aligned stack) is
created by `make_export_dir` and gets an `export_info.json` written by
`write_export_info` (`engine/export_rules.py`): the VERSO version, the steps the
export used, the sections exported, the sections that failed during the run
(`"failed"`, one line each, as in `ExportRun.errors`), and for each rule its setting
and the sections it applied to. QuickNII/VisuAlign exports are single files and have
none. The aligned stack writes its pages one at a time and keeps one page per
planned section (per slice index when merging): a page whose sections all failed
is left blank in the background colour, so page N is still entry N of `"exported"`
(without merge).

**Subfolders are created lazily.** Project creation makes only the folder and the
JSON; each subfolder appears when something first writes into it — `thumbnails/`
via `ensure_working_copy` (`engine/io/image_io.py`), `masks/` via `save_mask`
(`engine/preprocessing.py`), `annotations/` via `save_annotations`
(`engine/io/annotation_io.py`), `exports/` via the export writers
(`engine/io/export_stack.py`, `quant_export.py`, `export_images.py`). A new writer
must `mkdir(parents=True, exist_ok=True)` its own parent, and every reader must
tolerate the folder being absent (`.exists()` guard).

In practice `thumbnails/` always exists once a project is successfully created:
both the New Project and Import QUINT dialogs call `engine/project_setup.py`
(`create_project` / `create_project_from_quint`), which runs
`generate_working_copies`, and the
`fill_section_dimensions` pass that follows regenerates any thumbnail still
missing because it needs `resolution_thumbnail_wh`. Add images runs the same
generation as a background job, and its Cancel adds no image. Missing thumbnails
are never fatal regardless — every consumer goes through `ensure_working_copy`,
which regenerates from the original on demand.

Quantification CSVs are written by `engine/io/quant_export.py`; each run gets its
own timestamped folder. Pooled runs write the tables at the top level; per-slice
runs write one `<slugified-image-stem>/` subfolder per section instead. Aggregated
levels add `*_mid.csv` / `*_coarse.csv` companions. See
[quantification.md](quantification.md).

Original full-resolution images are **not copied**. `project.json` stores
their absolute paths in `section.original_path`. Of the images, only the
working copies (see "Resolution tiers" below) live in the project folder.

**Removing an image deletes what the project holds for it.** An annotation
entry (a point in `points.csv`, an area's `masks/<image>.png`) belongs to a
section by name alone: `image_match_key` (`engine/model/annotation.py`) is the
basename, ignoring letter case, compared with `Section.image_key`. So Remove
from project deletes, through `delete_section_files` (`engine/sections.py`), the
section's thumbnail and slice mask and its entries in every annotation folder,
including one that does not load (`delete_annotation_entries`); otherwise the
next image added with the same name would inherit them. A file that cannot be
deleted stops the removal: no section is removed, though some files may
already be gone.

## project.json schema

Top level:

```json
{
  "version": "1.0",
  "name": "My Experiment",
  "atlas": {
    "name": "allen_mouse_25um",
    "source": "brainglobe",
    "resolution_um": 25.0,
    "shape": [528, 320, 456]
  },
  "interpolation_axis": "AP",
  "channels": [ ... ],
  "cp_size": 10,
  "cp_shape": "Circle",
  "cp_color": "#fff500",
  "working_scale": 0.2,
  "elastix_params": null,
  "export_rules": {
    "no_alignment": "stop",
    "no_control_points": "stop",
    "no_mask": "stop"
  },
  "sections": [ ... ]
}
```

| Field | Type | Notes |
|---|---|---|
| `version` | str | Always `"1.0"`; written, never read — see "Schema versioning" below. **Early development: no migration / backward-compatibility support.** |
| `name` | str | Project display name. |
| `atlas` | `AtlasRef` | `{name, source, resolution_um, shape}`. `source` defaults to `"brainglobe"`. `resolution_um` is the isotropic atlas voxel size (microns); `shape` is the atlas voxel grid `[AP, DV, LR]` in BrainGlobe order. Both are cached so the project file is self-contained for pixel ↔ atlas voxel mapping without re-fetching the atlas; `0.0` / `[0, 0, 0]` until populated. `name` must be a supported atlas (see "Supported atlases" below). |
| `interpolation_axis` | str | Brain axis the cutting series runs along: `"AP"` (coronal, default), `"ML"` (sagittal), or `"DV"` (horizontal). Set at project creation; drives the anchoring voxel axis used by `propagate_series_anchorings`. See "Interpolation axis" below. |
| `channels` | `list[ChannelSpec]` | Project-wide channel display settings (shared across all sections). |
| `cp_size` / `cp_shape` / `cp_color` | int / str / hex | Warp control-point drawing style, project-wide. |
| `working_scale` | float | Ratio `working_long_side / original_long_side`, **uniform across all sections**. Derived once at import from the largest image so its longest side fits within `THUMBNAIL_MAX_SIDE` (2000 px); see `compute_working_scale` in `engine/io/image_io.py`. Full-resolution export scales back up by this factor. `0.2` (`WORKING_SCALE` in `engine/constants.py`) only when no image size could be read. |
| `elastix_params` | `ElastixParams` \| `null` | Parameters of the automatic control points (`engine/model/elastix.py`), edited in the Warp view's parameter dialog. `null` = the built-in defaults, until the user edits them. See [auto-registration.md](auto-registration.md#parameters-elastixparams). |
| `export_rules` | `ExportRules` | What every export does when a section is missing a step: `no_alignment` = `"stop"` \| `"skip"`, `no_control_points` = `"stop"` \| `"alignment_only"`, `no_mask` = `"stop"` \| `"whole_image"`. All `"stop"` by default. Edited in Export ▸ Export rules…; see "Export rules" below. |
| `sections` | `list[Section]` | Sections in the cutting series. |

### Schema versioning

VERSO is in **early development: there is no schema migration or backward-compatibility
support.** The `version` field is stamped on every saved file (always `"1.0"`) but
nothing reads it. Every other key that `to_dict` writes is required: `from_dict` reads
each one with `d[key]`, so a file that lacks one does not load (only `Alignment.source`
and `Alignment.anchoring`, written when set, may be missing; `elastix_params` must be
present but may be `null`; unknown keys are ignored).
When the schema changes, expect to recreate projects rather than migrate them.

Derived metadata is filled at project creation (`engine/io/project_metadata.py`), so
the saved file is self-contained: the atlas `resolution_um`/`shape` by `atlas_ref`,
before anything is written, from the atlas's BrainGlobe manifest (its volumes are not
downloaded); the per-section pixel dimensions by `fill_section_dimensions`, from the image
files. Reading the manifest needs internet the first time an atlas is used; creation then
fails loudly, leaving no folder behind.

### Supported atlases

`SUPPORTED_ATLASES` in `engine/constants.py` lists every atlas VERSO supports, default
first: today the Allen mouse CCFv3 atlas at 25, 10 and 50 µm (one annotation, template and
terminology at three resolutions). Each entry records its BrainGlobe `name`, the picker
`label`, the voxel `shape` (known without loading the atlas) and its capabilities:

| Capability | Used by | Why |
|---|---|---|
| `ccf_space` | DeepSlice, elastix auto control points | DeepSlice's mouse model predicts on the CCFv3 25 µm grid, and the curated anchor lines are traced on it; both map onto the atlas by a per-axis shape ratio. |
| `allen_terminology` | mid/coarse region grouping | Grouping walks the Allen structure hierarchy to the Allen structure sets in `resources/region_sets.json`. The finest level works on any atlas. |
| `visualign_target` | VisuAlign export | VisuAlign names atlases by its bundled `.cutlas` files; `None` = no VisuAlign export. |

Rules:

- **Only supported atlases.** `atlas_ref` (project creation) refuses any other name before
  fetching anything, and refuses a BrainGlobe shape that differs from the registry's;
  `Project.load` refuses a project file on another atlas; the QuickNII/VisuAlign/DeepSlice
  loaders refuse a file whose target is not supported (`document_atlas`). MATLAB's
  `loadProjectJson` mirrors the refusal. The New Project picker lists only these atlases;
  the Import dialog shows the file's atlas, read-only.
- **Capabilities, not names.** Each atlas-dependent feature asks the registry through one
  engine function, `<feature>_unsupported_reason(...) -> str | None`:
  `auto_cp_unsupported_reason`, `deepslice_unsupported_reason`,
  `region_grouping_unsupported_reason`, `visualign_unsupported_reason`. Entry points raise
  with the reason (`run_deepslice_suggestions`, `save_visualign`, quantification with
  mid/coarse grouping), and the GUI uses it to disable the feature or explain why. Auto
  control points are checked in the GUI only: `register_section` takes no atlas name.
  Every supported atlas has every capability today; each check's test registers an atlas
  with only that capability turned off (`register_atlas` in `tests/fakes.py`).
- **Reading the registry.** Through `supported_atlas(name)` or `constants.SUPPORTED_ATLASES`
  at call time, never `from ... import SUPPORTED_ATLASES`, so a test can replace it.
- **Adding an atlas.** Check its BrainGlobe manifest (space, template, terminology, shape,
  orientation, symmetry), set its capabilities honestly, extend the MATLAB list in
  `supportedAtlases.m` and regenerate the parity fixture (`tParity` checks the two lists
  match), and add tests. Features that assume Allen without a capability yet: the QuickNII
  axis conversion (verified against the Allen atlas only; QuickNII export is not gated),
  the elastix parameters (tuned on the Allen two-photon template; see
  [auto-registration.md](auto-registration.md)), the dots output columns
  `x_ccf`/`y_ccf`/`z_ccf`, and the L/R labels (BrainGlobe `asr`).

### `ChannelSpec`

```json
{ "name": "DAPI", "color": [0, 0, 255], "scale": 1.0, "gamma": 1.0, "visible": true }
```

- `color`: RGB triple in `[0..255]`.
- `scale`: brightness multiplier and `gamma`: display gamma, both set in the
  Image ▸ Channels… dialog.
- `visible`: per-channel visibility.

All four keys are required in the file. These are display settings only; exports
composite the channels with them (`composite_channels`), quantification reads the
raw pixels.

### `Section`

```json
{
  "id": "s001",
  "slice_index": 17,
  "original_path": "/data/raw/IMG_0234.tif",
  "scene_index": 0,
  "resolution_original_wh": [20000, 15000],
  "resolution_thumbnail_wh": [1200, 900],
  "preprocessing": { ... },
  "alignment": { ... },
  "warp": { ... }
}
```

| Field | Type | Notes |
|---|---|---|
| `id` | str | Stable identifier (used internally; not user-edited). Breaks ties when two sections share a `slice_index`. |
| `slice_index` | int | Section's physical position along the project's interpolation axis (e.g. AP). Ground truth for ordering everywhere (overview / filmstrip / interpolation). **Need not be contiguous** (1, 2, 18, 19 encodes a gap) and **may repeat** (a slice that broke into several images shares one index). Guessed from filenames on import via `guess_slice_indices` and editable afterwards in the overview `#` column. |
| `original_path` | str | Absolute path to the full-resolution source image. For multi-scene container formats (CZI) several sections share one path, distinguished by `scene_index`. |
| `scene_index` | int | Index of the scene/image within a multi-scene container file (CZI). `0` for single-image formats and the first scene of a container. Required in the file. A non-zero index adds `-scene{NN}` to every file name derived from the section (thumbnail, slice mask, QuickNII/VisuAlign PNG, overlay export, quantification folder) through `image_file_stem` / `Section.file_stem`, so scenes of one file never share a name. |
| `resolution_original_wh` | `[int, int]` | Pixel dimensions `[width, height]` of the original (full-resolution) image. Cached so the file alone maps pixels ↔ atlas voxels; `[0, 0]` until populated. |
| `resolution_thumbnail_wh` | `[int, int]` | Pixel dimensions `[width, height]` of the working-resolution thumbnail. `[0, 0]` until populated. |

### `Preprocessing`

```json
{
  "flip_horizontal": false,
  "flip_vertical": false
}
```

- Mask PNGs are at working resolution and stored in the **unflipped**
  frame.

### Thumbnail and slice-mask paths are not stored

A project owns the files in its folder. `Section.thumbnail_path` and
`Preprocessing.slice_mask_path` exist in memory only: `Project.load` sets them
from the folder the project file is in (`Project.use_folder`), to
`thumbnails/{stem}-thumb.ome.tif` and `masks/{stem}-slice-mask.png`
(`thumbnail_filename`, `slice_mask_filename`; the stem is `Section.file_stem`).
A section has a saved mask exactly when that file exists; a missing thumbnail
is made again from the original. A project folder can therefore be moved or
copied, and never reads or writes another project's files.

### `Alignment`

```json
{
  "anchoring": [ox, oy, oz, ux, uy, uz, vx, vy, vz],
  "status": "complete",
  "source": "manual"
}
```

The **saved plane is the only plane persisted**, under the key `"anchoring"`.
It is emitted only when a saved plane exists (i.e. `stored_anchoring` is set —
`complete` sections). In memory the `Alignment` dataclass holds two planes:

| Field (in memory) | Persisted? | Notes |
|---|---|---|
| `stored_anchoring` | **yes**, as JSON `"anchoring"` | The plane the user saved (set by `commit_alignment` — per-view Save or Ctrl+S — always together with status `complete`). The only plane written to disk. |
| `current_anchoring` | no | The live plane shown and edited in Align/Warp. Seeded from `stored_anchoring` on load; for never-saved sections it holds the automatic proposal (series interpolation or DeepSlice). Transient. |
| `position_mm` | no | Section position in mm along the project's `interpolation_axis`. A derived display cache, recomputed from the plane via the atlas on load; never persisted. |
| `status` | yes | `not_started`, `in_progress`, or `complete`. `complete` ⇔ the alignment was saved. |
| `source` | yes (when set) | Origin of the current plane: `series_interpolation`, `deepslice`, `manual`, or `null`. An Align edit of a section that is not saved sets `manual`, and undoing the edit brings the earlier value back. Only a `series_interpolation` proposal is replaced when the default proposals are seeded again. |

`in_progress` proposal planes are **not** persisted — they are regenerated on
load by `initialize_default_anchorings` from the saved keyframes (GUI), so a
section without a saved plane carries no `"anchoring"` on disk. Every automatic
proposal goes through `Alignment.set_auto_proposal`, which clears the saved
plane, so a section that is not `complete` never keeps one.

#### When is a section aligned?

There is **one definition**, on the model:

| Property | Meaning | Used by |
|---|---|---|
| `registered_anchoring` / `is_registered` | The saved plane of a `complete` section that spans a real plane (`is_valid_plane`), else `None` / `False`. **Automatic proposals and unsaved edits never count.** | Every output: `VersoRegistration` (and so quantification), images with overlay, aligned stack, elastix, QuickNII/VisuAlign writers, series-interpolation keyframes, the Overview Align dot, the flip warning, and the MATLAB port (`loadProjectJson` checks `status == "complete"`). |
| `has_current_anchoring` | The live plane is a real plane (saved, edited or proposed). | Editing and display only. |
| `has_unsaved_plane_edits` | A saved plane exists and the live plane differs from it. | The export gate and elastix, which stop rather than silently use the saved plane. |

`is_valid_plane(anchoring)` (`engine/anchoring/core.py`) is the only plane test:
9 values whose `u × v ≠ 0`. Scripts build a saved alignment with
`Alignment.from_plane(anchoring)`; `Alignment(current_anchoring=...)` alone is
**not** aligned.

### Export rules

`ExportRules` and everything that applies them live in `engine/export_rules.py`.
Every export (quantification, images with overlay, aligned stack) chooses its
sections with one gate, `check_sections(sections, rules, uses)`, where `uses` is
the set of steps that export depends on (`QUANTIFY_USES` = every step,
`OVERLAY_USES` = alignment + control points, `stack_uses(options)` = alignment +
control points, plus the mask when a background colour is set). For each section
the gate either processes it, applies a fallback (`skip`, `alignment_only`,
`whole_image`), or raises `ExportStopped` listing the sections per missing step.
A saved alignment with unsaved edits always stops. QuickNII/VisuAlign exports
ignore the rules. All rule texts (dialog, summary line, messages) come from the
single `RULES` table.

### `WarpState`

```json
{
  "control_points": [
    {"src_x": 120.0, "src_y": 84.0, "dst_x": 128.0, "dst_y": 80.0, "auto": false},
    {"src_x": 300.0, "src_y": 150.0, "dst_x": 297.5, "dst_y": 152.0, "auto": true}
  ],
  "status": "in_progress"
}
```

`status` follows the same enum as `Alignment.status`. `"auto"` is true for a point
generated by the automatic registration, false for a manual one. A run replaces
the automatic points and keeps the manual ones; dragging an automatic point makes it
manual. See [auto-registration.md](auto-registration.md).

### Anchoring format

`anchoring` is a 9-element array matching the QuickNII JSON layout:

```
[ox, oy, oz, ux, uy, uz, vx, vy, vz]
```

All values are atlas voxel coordinates. For a normalised section point
`(s, t)` with both in `[0, 1]` (s = horizontal, t = vertical):

```
atlas_voxel = [ox, oy, oz] + s * [ux, uy, uz] + t * [vx, vy, vz]
```

- `(ox, oy, oz)` — atlas voxel at the section's top-left corner.
- `(ux, uy, uz)` — atlas displacement across the full section width.
- `(vx, vy, vz)` — atlas displacement across the full section height.

The coordinates are BrainGlobe's, in (LR, AP, DV) order: voxel `j` covers
`[j, j + 1)` on every axis, so the voxel at `(x, y, z)` is
`annotation[floor(y), floor(z), floor(x)]`. The layout is QuickNII's, but
QuickNII's AP and DV axes run the other way, so the reader and writer convert
(see [quint-compat.md](quint-compat.md#anchoring-semantics)).

### Control point format

Control points (`ControlPoint` in `engine/model/alignment.py`) are stored in
**working-resolution pixel coordinates**, in both source (atlas overlay) and
destination (section image) spaces — *not* normalised. `warping.py`'s warp
functions divide by the section's working width/height to normalise
internally; `to_dict`/`from_dict` pass the pixel values straight through.

| Field | Meaning |
|---|---|
| `src_x`, `src_y` | Atlas-overlay pixel position of the pin (working resolution) — fixed when the point is created. |
| `dst_x`, `dst_y` | Section-image pixel position of the pin (working resolution) — updated as the user drags it. |

VisuAlign's own JSON stores the same values as `markers`, one
`[src_x, src_y, dst_x, dst_y]` array per point (see [quint-compat.md](quint-compat.md));
`engine/io/quint_io.py` converts between the two without scaling.

### Status enum (`AlignmentStatus`)

Used for both `Alignment.status` and `WarpState.status`.

| Value | Meaning |
|---|---|
| `not_started` | No work done. |
| `in_progress` | Partially done (e.g. proposal applied, manual edits in flight, control points placed). |
| `complete` | User explicitly saved this step for the slice. |

## Python data model

All model types are `@dataclass`es in `engine/model/`:

| Class | File | Notes |
|---|---|---|
| `Project` | `model/project.py` | Top-level container; `save(path)` / `load(path)` round-trip JSON. |
| `AtlasRef` | `model/project.py` | `{name, source, resolution_um, shape}`. |
| `ChannelSpec` | `model/project.py` | Per-project channel display config. |
| `Section` | `model/project.py` | One histological section. |
| `Preprocessing` | `model/project.py` | Flips + slice-mask path. |
| `Alignment` | `model/alignment.py` | Saved + live 9-float planes (`stored_anchoring` / `current_anchoring`) + status. Only the saved plane persists. |
| `WarpState` | `model/alignment.py` | List of `ControlPoint`s + status. |
| `ControlPoint` | `model/alignment.py` | `(src_x, src_y, dst_x, dst_y)` in working-resolution pixels. |

Each class implements `to_dict()` / `from_dict()` for JSON round-trip.
`Project.save(path)` writes formatted JSON; `Project.load(path)`
reconstructs. The `tests/engine/test_model.py` suite covers the
round-trip.

## Resolution tiers

Three tiers exist; transforms must be explicit at the boundaries.

| Tier | Where | Notes |
|---|---|---|
| Full resolution | Original on disk (e.g. 20000 × 15000). | Loaded only for export. |
| Working resolution | `Project.working_scale × full`. | All interactive operations — masks, anchoring, control points — happen here. Cached as a multichannel OME-TIFF in `thumbnails/<stem>-thumb.ome.tif`. |
| Filmstrip thumbnail | Long side ≤ `FILMSTRIP_MAX_SIDE` (150 px). | Grey tile made on demand from the working copy (the brightest channel at each pixel), never written to disk (`load_filmstrip_thumbnail`). |

Scaling factor `Project.working_scale = working_long_side / original_long_side`
is uniform across all sections (derived at import from the largest image, so
its longest side fits within `THUMBNAIL_MAX_SIDE` = 2000 px) so full-resolution
export can scale back up. Control points in normalised `[0, 1]` need no rescaling.

### Transform chain

```
full resolution ──→ working resolution ──→ normalised [0, 1] ──→ atlas voxel space
        (scale)                (pixel / dimension)              (anchoring)
```

## Section ordering

`Section.slice_index` is the **only** ordering signal. `Project.sections`
is kept **canonically sorted by `(slice_index, id)`** — `Project.sort_sections()`
re-sorts in place and is called on load (`from_dict`), after import, and after
every edit of the list (`ProjectController.on_sections_reordered`). The overview table, filmstrip, and navigation all just
iterate the list, so they follow increasing `slice_index` with `id` (import
order) breaking ties for duplicates.

`slice_index` is:
- An **int**, mutable.
- **Need not be contiguous** — `1, 2, 18, 19` encodes two adjacent slices, a
  gap, then two more.
- **Allowed to repeat** — a physical slice that broke into several images
  shares one index. Interpolation collapses equal indices to the same position
  (the `denom == 0 → t = 0` guard in `propagate_series_anchorings`); no separate
  `replicate` field exists.
- Guessed from filenames on import by `guess_slice_indices`
  (`engine/io/image_io.py`): every filename stem is tokenised into its numeric
  runs and the **token position with the widest range / most distinct values /
  most monotonic order** is chosen, falling back to `1..N` by natural-sorted
  name when no fully-covered numeric field exists. The New Project dialog shows
  the guesses in an editable `File | Slice index` preview table. Adding or
  removing images there guesses again from all the names, but an index the
  user typed is kept; only *Auto-number from names* replaces it.
- Editable after import via the overview `#` column (double-click; rows re-sort
  on commit). Drag-to-reorder is intentionally not implemented.

Whenever the list changes (add, remove, a new slice index, *Image ▸ Reorder
slices based on filename*), proposals nobody touched are computed again for the
new order and the view on screen is reloaded. Unsaved edits and their flags are
kept; Ctrl+Z no longer reaches edits made before the change, and the zoom is
reset.

## Interpolation axis

The project-level `interpolation_axis` field declares which atlas axis
the cutting series runs along. It is one of:

| Value | Slicing orientation (UI label) | Anchoring voxel axis |
|---|---|---|
| `"AP"` (default) | Coronal | 1 |
| `"ML"` | Sagittal | 0 |
| `"DV"` | Horizontal | 2 |

The user picks the orientation at project creation (the New Project
dialog shows the friendly slicing-orientation labels; the JSON stores
the axis name). Currently read-only after creation. The key is required in
the file.

`Project.interpolation_axis_index` returns the matching integer for
engine math. Mappings live in `engine/model/project.py` as
`AXIS_NAME_TO_INDEX` and `SLICING_ORIENTATION_TO_AXIS`.

DeepSlice is coronal-only and needs an atlas in CCFv3 space: both rules live in
`deepslice_unsupported_reason`, which disables the UI action (with the reason as its
tooltip) and makes `run_deepslice_suggestions` refuse.

## Alignment interpolation

When some sections are aligned and others are not, VERSO fills the
unaligned ones with linearly-interpolated proposals so the user starts
each section near the right pose. Implementation:
`engine/anchoring/series_interpolation.py` (`propagate_series_anchorings`,
`initialize_default_anchorings`); ported from QuickNII's `MgmtPanel.dointerpolate`
algorithm (see [quint-compat.md](quint-compat.md)).

The 9-float anchoring is unpacked into 11 components (midpoint xyz,
unit u-vector xyz, unit v-vector xyz, u-stretch, v-stretch) for
component-wise interpolation between the nearest stored neighbours
sorted by `slice_index`. After interpolation:

| Component | Interpolated? |
|---|---|
| Position along the slicing axis (`interpolation_axis`) | ✅ yes |
| Plane tilt (slicing-axis component of each unit vector) | ✅ yes |
| Stretch / scale | ✅ yes |
| In-plane rotation (rotation around the slicing axis) | ❌ stripped after interpolation |
| Position on the two in-plane axes | ❌ reset to atlas midpoint |

The two non-slicing axes vary erratically and are quicker to fix by
hand than to clean up from a bad interpolation.

There is no command to re-guess the proposals: they are re-seeded whenever the
saved planes or the section order change, and File ▸ *Revert to saved* drops
any proposal DeepSlice made since the last save.

### Future spec (not yet implemented)

Filename-based variance-driven index seeding (`guess_slice_indices`) and
physical-distance-proportional lerp using raw `slice_index` differences are now
implemented. Split-slice handling that *combines* sections sharing a
`slice_index` (e.g. by median anchoring during interpolation) is still on the
roadmap — today duplicate indices simply collapse to the same interpolated
position rather than being merged.

## Persistence rules

- The project file is written only when the user explicitly saves a
  view's draft, runs Save all / Save project as, runs a batch action,
  toggles a flip, changes a setting (channels, control-point
  style, export rules, elastix parameters) or edits the section list.
- Whatever triggers the write, each section's `alignment` and `warp` are
  written as last saved (`SavedSteps` in `engine/drafts.py`, held by
  `AppState.saved_steps`), never as edited on screen. Everything else is
  written as it is in memory.
- Mask PNGs are written only when a Prep draft is saved (Prep's Save or
  Save all, through `commit_prep_draft` in `engine/drafts.py`), and deleted
  only by Prep's Reset, Remove from project or *Clear all slice masks*.
- Control points, anchorings, statuses live entirely in `Section`. The GUI
  persists them through `ProjectController.write_project` (the saved steps
  above); a script persists them with `Project.save(path)`.

See [ui-design.md](ui-design.md) for the SaveBar / Clear / discard flow
and the confirmation prompts on destructive transitions.
