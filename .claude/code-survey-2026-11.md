# VERSO code survey — November 2026

Read-only survey of the repository, focused on simplicity, readability,
duplicated logic, and whether the GUI, scripting API and quantification share
one pipeline. Nothing in the code was changed while writing it.

**Method.** The core pipeline (`registration.py`, `warping.py`,
`quantification/`, export, GUI wiring) was read directly. Five parallel
reviewers covered engine core, engine I/O, GUI views, GUI controllers, and
MATLAB/tests. Findings marked ✓ were re-checked in the code by hand; the rest
come from reviewer reading with file and line references.

> **Status update (30 Nov 2026).** Several findings were fixed after the
> survey was written; each is marked **Solved** where it appears below.
> - PR #67 (single definition of aligned, export rules): section 1 gap 1,
>   bug 10, the aligned-stack loop in `export_controller`, and step 1 of the
>   suggested order. `Alignment.registered_anchoring` / `is_registered` is now
>   read by `VersoRegistration`, quantification, both image exports, elastix
>   and the QuickNII/VisuAlign writers, and every export picks sections through
>   `check_sections` (`engine/export_rules.py`).
> - PR #70 (`fix-matlab-image-parity`): bugs 8 and 12, plus whole-image
>   `image_to_atlas` parity cases (`b2f8f94`; flipped sections not yet
>   covered).
> - PR #68 (`fix-matlab-tests`): MATLAB `image_to_atlas` now mirrors pixel
>   indices for flipped sections, as Python does.
> - `f53b86f` (branch `fix-flip-restores-alignment`): toggling a flip back
>   restores the alignment it wiped, as long as no project write happened in
>   between. This is part of bug 9 / issue #53; the rest of bug 9 is open.
>   **Superseded by the fix of bug 9:** a confirmed flip is now final and
>   written at once, and this flip-back restore is removed.
> - PR #93 (`unify-frame-conversions`): every section flip goes through
>   `engine/frames.py` (`flip_array`, `flip_points` for continuous coordinates,
>   `flip_pixel_indices` for array indices). Fixes bugs 3 and 4 and the
>   flipped-points gap in section 1 (#87), and most of the flip duplicates in
>   section 3. This is the flip half of step 3 of the suggested order.
> - PR #94 (`unify-working-full-scale`): the working↔full point
>   conversion also lives in `engine/frames.py`; Annotate no longer uses the
>   uniform `working_scale` for points (section 4). Step 3 is done.
> - Branch `unify-warp-projection`: one warp evaluator
>   (`warping._piecewise_affine`) for the point warps and the overlay remap,
>   no `[0, 1]` clipping anywhere (#88, also in MATLAB), and one atlas → plane
>   inverse (`anchoring.project_onto_plane`). Step 4 of the suggested order.
> - Branch `constants-module`: `engine/constants.py` holds the atlas table,
>   default atlas, folder names and the fallback working scale;
>   `tests/fakes.py` holds the shared fake atlas and section builders; CI runs
>   the MATLAB tests. Step 6 is done except step names and GUI constants.
> - Branch `engine-create-project`: `engine/project_setup.py`
>   (`create_project`, `create_project_from_quint`) builds and writes a new
>   project; New Project and Import only collect input and show progress.
>   Channel seeding, slugify and the natural-sort key have one copy each.
>   Step 5 is done.
> - Dead-code cleanup (`8a938ab`, `45c24da`, `246dde9`, `34a2d6a`): the quint_io
>   copy of the anchoring flip helpers and `ExportStackOptions.all_sections`.
>
> The bugs that are still open were re-checked against the code on the same
> date and each confirmed one is tracked as a GitHub issue (see the bugs
> table).

## Short answer

- **Quantification is in good shape.** The GUI calls exactly the same
  `quantify_intensity`, `quantify_area` and `quantify_dots` functions a script
  would. All three go through one backbone:
  `region_map` → `VersoRegistration.image_to_atlas`.
- **The rest of the code is not on one pipeline.** There are three or four
  parallel ways to map section pixels to the atlas. They disagree on which
  plane counts as aligned, on flips, and on the frame edges.
- **There are real bugs in the export and auto-registration paths** (section 2).

## 1. Are GUI, scripting and quantification on the same pipeline?

> **Solved in part (PR #67).** The "Plane it reads" column below is out of
> date: every row now reads the saved, `complete` plane
> (`registered_anchoring`), so gap 1 is solved. The flip differences are
> solved too (PR #93), and so are the clipping and frame-edge differences
> (branch `unify-warp-projection`, #88).

| Path | Section→atlas mapping | Plane it reads | Flips |
|---|---|---|---|
| **Quantification and scripting** (`VersoRegistration`) | per-point warp, result clipped to [0,1] | live `current_anchoring` | `W − x` |
| **GUI display** (Align/Warp) | `warp_overlay` → `build_backward_remap`, not clipped | live | `(w−1) − x` for points; array flips re-implemented in 4 places |
| **Images-with-overlay export** | its own `build_backward_remap` call | live | `apply_flip` |
| **Aligned-stack export** | its own inverse projection (copy of `registration.py:317-337`) | live | `apply_flip` |
| **QuickNII/VisuAlign export** | writes anchoring and markers | **saved and COMPLETE only** | images **not** flipped |
| **Elastix auto control points** | unflipped image against a template in display space | live | **none** |

Ways the GUI and a script on the same saved JSON produce different output:

1. **Solved (PR #67, `91727e8`, `d8a9b91`).** Quantification and
   `VersoRegistration` now read `registered_anchoring`, so interpolated guess
   planes no longer reach any output. Original finding:
   **The GUI quantifies and exports sections the user never aligned (✓).**
   - On project load and after every Save all, the GUI fills each
     not-yet-saved section with an interpolated guess plane
     ([main_window.py:500](../src/verso/gui/main_window.py#L500)).
   - The quantification check `alignment.is_anchored`
     ([quantification/\_\_init\_\_.py:156](../src/verso/engine/quantification/__init__.py#L156))
     and `VersoRegistration`
     ([registration.py:165](../src/verso/engine/registration.py#L165)) both
     read that live plane.
   - A script loading the saved JSON gets no plane for those sections and stops
     with "no alignment".
   - So in the GUI the "alignment is mandatory" check never fires. The
     `Alignment` docstring
     ([alignment.py:97](../src/verso/engine/model/alignment.py#L97)) claims
     exports read only the saved plane; only the QuickNII export actually does.
2. [#81](https://github.com/LeonardoLupori/verso/issues/81) · **Channel edits are never tracked as unsaved.** Renaming a channel changes
   the CSV column names in a GUI run, but the edit may never reach the JSON.
   ✓ **Fixed:** channel edits and the control-point style are written when
   committed (`ProjectController.set_channels` / `set_cp_style`).
3. [#79](https://github.com/LeonardoLupori/verso/issues/79) · **QuickNII export for non-Allen-mouse atlases.** The GUI passes the loaded
   atlas shape; a script falls back to a hardcoded Allen-mouse table and skips
   the axis conversion for rat or Kim atlases.
   **Solved (branch `atlas-registry`):** VERSO supports only the atlases in the
   `SUPPORTED_ATLASES` registry; the loaders take the atlas from the file
   (`document_atlas`) and the writers take the shape from the registry, so the
   conversion always applies and a script writes the same file as the GUI.
4. **What the user sees vs what gets quantified:** clipping [#88](https://github.com/LeonardoLupori/verso/issues/88); flipped points [#87](https://github.com/LeonardoLupori/verso/issues/87) (re-check: only annotation *points* are off; whole-image label maps are consistent).
   **Flipped points solved (PR #93):** Annotate now uses `frames.flip_points`
   (`W − x`), the same flip as `VersoRegistration`.
   **Clipping solved (branch `unify-warp-projection`):** the point warps and
   the display remap share one evaluator and nothing is clipped; near the edge
   every path extrapolates, and pixels that land outside the atlas get label 0
   instead of the clamped edge label.
   - The point warp clips to [0,1]
     ([warping.py:128-140](../src/verso/engine/warping.py#L128-L140)); the
     display warp doesn't. Near the frame edges the display shows nothing,
     while quantification samples the clamped edge voxel.
   - On flipped sections, points and label maps are quantified one working
     pixel away from where they are drawn: `W − x` at
     [registration.py:498](../src/verso/engine/registration.py#L498) versus
     `(w−1) − x` in
     [annotate_view.py:320](../src/verso/gui/views/annotate_view.py#L320) (✓).
     That is about 5 full-resolution pixels at scale 0.2.

## 2. Confirmed bugs (independent of standardization)

| # | Bug | Where |
|---|---|---|
| 1 | [#71](https://github.com/LeonardoLupori/verso/issues/71) · **Exported overlay warp is in the wrong place.** Control points (working-resolution pixels) are divided by the export size instead of the working size. Found independently four times. The test misses it because its fixture uses the same size for both. ✓ **Fixed:** `render_overlay_rgba` normalises by `section.resolution_thumbnail_wh`, as the Warp view and `VersoRegistration` do, and raises if it is missing; a test checks the warp lands at the control point for export sizes below and above the working size. The cause was `bd923ae`, which turned the old `aspect=out_w/out_h` argument into `out_w, out_h` when control points became pixels; `warping.md` still described that old API and is updated. | [export_images.py:255](../src/verso/engine/io/export_images.py#L255) |
| 2 | [#72](https://github.com/LeonardoLupori/verso/issues/72) · **Large region IDs are corrupted in exports.** Labels are remapped as `float32`, which cannot hold Allen IDs above 2²⁴ (e.g. 312782574), so those regions get the wrong colour. ✓ **Fixed:** the export no longer remaps a sampled label map; `export_images._overlay_labels` maps each base-grid pixel through the warp and the anchoring as `image_to_atlas` does and samples the atlas there, so IDs stay exact and the labels equal quantification's (a test compares them pixel for pixel). Re-check found it worse than described: any control point triggered it (even one that moves nothing), and in Allen 76 structures collapse onto 19 values (all VISa layers and VISli into one; VISrl4–6a and VISpor–VISpor2/3 become VISrl6b). The cast existed because `cv2.remap` rejects BrainGlobe's `uint32`. The remap also rounded to a neighbouring voxel instead of VERSO's floor/ceil choice, so even with exact IDs about 8% of brain pixels on a real Allen slice disagreed with quantification; sampling directly removes that too. | [export_images.py:257](../src/verso/engine/io/export_images.py#L257) |
| 3 | [#73](https://github.com/LeonardoLupori/verso/issues/73) · **Elastix auto control points ignore flips:** no flip is applied anywhere in `elastix.py`. ✓ **Fixed (PR #93):** `prepare_registration_inputs` flips the image and mask into the displayed frame. | [elastix.py:372](../src/verso/engine/elastix.py#L372) |
| 4 | [#74](https://github.com/LeonardoLupori/verso/issues/74) · **QuickNII/VisuAlign PNGs are written unflipped**, although the comments say flips are "baked into the exported images". PNGs that already exist are skipped, so they go stale after edits. ✓ **Fixed (PR #93):** PNGs are written flipped and always rewritten; the export offers a refresh even when none is missing. | [quint_io.py:439](../src/verso/engine/io/quint_io.py#L439) |
| 5 | [#75](https://github.com/LeonardoLupori/verso/issues/75) · **Add images never records image dimensions.** `populate_metadata` runs only in New/Import, so added sections stay at (0,0). `VersoRegistration` then rejects the **whole project**, so quantification fails for everything. ✓ **Fixed:** Add images calls `project_metadata.fill_section_dimensions`, and so does every project load, which repairs projects already affected. | [project_controller.py:469](../src/verso/gui/controllers/project_controller.py#L469) |
| 6 | [#76](https://github.com/LeonardoLupori/verso/issues/76) · **Batch actions use the old project after "Discard".** For example, Clear all masks deletes the PNGs, but the reloaded project still points to them. ✓ **Fixed:** the three clears and batch masks read the project after the save prompt, as `remove_sections` does. Discard also no longer reloads the atlas when it is already loaded (`AppState.load_atlas`), so Clear all alignments, exports and automatic control points work right after it; the single-section automatic control points no longer ask to save at all (they use the unsaved control points and mask). | [job_controller.py:314](../src/verso/gui/controllers/job_controller.py#L314), [state.py:232](../src/verso/gui/state.py#L232) |
| 7 | **The project file name contradicts the docs:** `{slug}_verso.json` is written, but `DEFAULT_PROJECT_FILENAME` and CLAUDE.md say `project-verso.json`. ✓ **Re-checked 30 Nov: not a functional bug.** `DEFAULT_PROJECT_FILENAME` is only the Save As suggestion; Open filters on `*.json` and every loader takes an explicit path, so only the docs (CLAUDE.md, docstrings, MATLAB examples) disagree. Not filed as an issue. | [new_project.py:567](../src/verso/gui/dialogs/new_project.py#L567) |
| 8 | **MATLAB template gray values are off by one:** Python truncates, MATLAB rounds. ✓ **Fixed:** MATLAB now multiplies in single precision and truncates, as Python does; on a real 100 µm atlas this was about a third of `image_to_atlas` template pixels. The parity fixture now covers every gray value (`sample_reference_at` cases). | `atlas.py:479`, `sampleReferenceAt.m:26` |
| 9 | [#77](https://github.com/LeonardoLupori/verso/issues/77) · **Unsaved edits reach the disk on any project write — marked to fix later.** Only the alignment plane and slice masks keep a separate saved copy. Warp control points, flips, and the alignment wipe a flip triggers are edited in place on the project, so anything that writes `project.json` saves them: the per-view Save of a *different* section, a slice-index edit, Import settings, the elastix-parameters dialog. A later Discard all then reloads those "unsaved" edits from disk, and an unsaved flip can permanently remove a saved alignment. (Flip-and-back no longer loses it: the flip's wipe is undone when the section returns to its original orientation, unless the project was written in between -- issue #53.) Fix direction: give warp points and flips the same saved/live split as the alignment, or make `to_dict` write only saved values. ✓ **Fixed:** `ProjectController.write_project` writes each section's alignment and warp as last saved (`SavedSteps` in `engine/drafts.py`, held by `AppState.saved_steps`), and "Clear edits" returns to the same saved steps. A confirmed flip is final and written at once; the flip-back restore of #53 is removed. The line references in the next column predate the fix. | [warp_view.py:365](../src/verso/gui/views/warp_view.py#L365), [main_window.py:617-623](../src/verso/gui/main_window.py#L617-L623), [main_window.py:325](../src/verso/gui/main_window.py#L325), [project_controller.py:150](../src/verso/gui/controllers/project_controller.py#L150), [project_controller.py:429](../src/verso/gui/controllers/project_controller.py#L429), [job_controller.py:407](../src/verso/gui/controllers/job_controller.py#L407) |
| 10 | **Batch auto control points run on discarded planes.** The section list is built before the Save/Discard prompt; after Discard the project is reloaded, but elastix runs on the old in-memory sections and the points are written onto the reloaded ones by id. Fixed by Phase A of [plan-export-rules.md](plan-export-rules.md); before #76's fix, Discard also unloaded the atlas, so the batch then did nothing. ✓ | [job_controller.py:450](../src/verso/gui/controllers/job_controller.py#L450), [job_controller.py:547](../src/verso/gui/controllers/job_controller.py#L547) |
| 11 | [#78](https://github.com/LeonardoLupori/verso/issues/78) · **Thumbnail and mask paths are stored absolute, so a project folder can't be moved or copied — marked to fix later.** New project, Add images and QuickNII import write `thumbnail_path` as an absolute path into the project's `thumbnails/`. `slice_mask_path` is derived from it (`masks/` next to `thumbnails/`) and is absolute too. Every reader uses the stored path as-is; only `project_metadata._fill_dimensions` resolves relative paths. After **moving** the folder: each thumbnail is regenerated from the original when first needed, and written back into the *old* folder (`ensure_working_copy` takes the canonical path from the stored one and runs `mkdir(parents=True)`). If the original can't be reached either, the section has no image. Saved masks are no longer found, so Prep shows none and exports treat them as missing, while the Overview still shows them as done. New masks also go into the old folder. A **copied** project is worse: it reads and writes the source project's thumbnails and masks, and Clear mask, Clear all masks or Remove sections in the copy delete the source project's files. Originals can stay absolute, since they usually live outside the project. Fix direction: store thumbnail and mask paths relative to the project folder and resolve them in one helper, or don't store them at all and derive them from the project folder (both file names are already canonical: `thumbnail_filename`, `slice_mask_path_for`). ✓ **Fixed:** the two paths are no longer stored; `Project.load` derives them from the folder the project file is in (`Project.use_folder`), and a section has a saved mask exactly when its file exists. The line references in the next column predate the fix. | [new_project.py:584](../src/verso/gui/dialogs/new_project.py#L584), [sections.py:136](../src/verso/engine/sections.py#L136), [quint_import.py:314](../src/verso/engine/io/quint_import.py#L314), [drafts.py:32](../src/verso/engine/drafts.py#L32), [image_io.py:437-450](../src/verso/engine/io/image_io.py#L437-L450), [image_io.py:552-555](../src/verso/engine/io/image_io.py#L552-L555), [sections.py:164-168](../src/verso/engine/sections.py#L164-L168), [prep_view.py:383](../src/verso/gui/views/prep_view.py#L383), [job_controller.py:334](../src/verso/gui/controllers/job_controller.py#L334), [project_metadata.py:24-31](../src/verso/engine/io/project_metadata.py#L24-L31) |
| 12 | **Points exactly on a voxel boundary pick a random neighbouring voxel, differently in Python and MATLAB** (found after the survey, comparing `image_to_atlas` on a real atlas). A warped coordinate that is mathematically an integer, i.e. a voxel boundary, arrives a few ulps off it — below in one language, above in the other (e.g. 32.999999999999993 vs 33) — so `floor`/`ceil` select different voxels. On a real 100 µm atlas with control points, 7 annotation and 25 template pixels of 145,920 differed. ✓ **Fixed:** both `_sample_voxel_indices` and `sampleVoxelIndices.m` snap coordinates within 1e-9 voxel of an integer before `floor`/`ceil`; Python and MATLAB `image_to_atlas` are now identical on that atlas. Python's own output changes only at such boundary points. Since [#118](https://github.com/LeonardoLupori/verso/issues/118) both take `floor` on every axis, counting a coordinate within 1e-9 below an integer as on it. | [atlas.py:21](../src/verso/engine/atlas.py#L21), `sampleVoxelIndices.m` |

Reported by reviewers; all re-checked by hand on 30 Nov 2026 and confirmed (✓):

- [#82](https://github.com/LeonardoLupori/verso/issues/82) ✓ **Fixed:** each annotation records its `folder`; `save_annotations(owned=...)` only removes or overwrites folders the session loaded, and never removes an unreadable one. **Annotations can be deleted:** saving runs `rmtree` on any annotation folder
  that isn't in memory, including folders that failed to load or a set dropped
  during a background load.
- [#83](https://github.com/LeonardoLupori/verso/issues/83) ✓ **DeepSlice matches results by slice index,** so duplicate indices collide on
  one section.
  **Solved (branch `survey-fixes`):** staging returns each staged file's section
  id, every prediction carries the section whose file it came from, and apply
  looks it up by id; the stem, slice-index, id-prefix and `nr` fallbacks are
  gone. A row for a file VERSO didn't stage is dropped and logged, and a run
  whose rows match no staged file fails with "no usable suggestions".
- [#84](https://github.com/LeonardoLupori/verso/issues/84) ✓ **DeepSlice always uses the mouse model,** even for rat projects.
  **Solved (branch `atlas-registry`):** only supported atlases can be used, and
  `deepslice_unsupported_reason` refuses non-coronal projects and atlases
  without `ccf_space`.
- [#85](https://github.com/LeonardoLupori/verso/issues/85) ✓ **Running-job results can land in another project** (DeepSlice and batch masks ran non-modally; Esc lifted the "modal" jobs' dialog too) if one is opened mid-job.
  **Solved (branch `survey-fixes`):** every job runs behind a modal
  `JobProgressDialog` that Esc and the close button can't dismiss, so nothing
  can change the project under it; Cancel (or Esc / close) stops the job and
  keeps nothing. The engine calls a job runs stop through `should_cancel` →
  `Cancelled` (`engine/cancel.py`), exports included. The busy checks the
  non-modal design needed (`warn_if_busy`, the DeepSlice "running" state) are
  gone.
- [#86](https://github.com/LeonardoLupori/verso/issues/86) ✓ **Python warnings never reach the log file,** because `logconf` captures them
  to a logger outside `verso`.
  **Solved (branch `survey-fixes`):** the handlers sit on the root logger, so
  warnings and other libraries' warnings and errors are logged too (root at
  WARNING or the chosen level, whichever is higher; VERSO at the chosen level).
  They had been lost even from stderr: `captureWarnings` gives `py.warnings` a
  `NullHandler`, which disables logging's last-resort output.

## 3. Duplicate functions

**Geometry and pipeline duplicates (the ones behind the inconsistencies above):**

- ~~**Delaunay warp, twice:** `_barycentric_map` and the per-triangle path inside
  `build_backward_remap`, with different clipping and empty-control-point
  handling.~~ **Solved (branch `unify-warp-projection`):** both use
  `warping._piecewise_affine`; the remap is bit-identical to before.
- ~~**Inverse projection, three times:** `registration.coord_atlas_to_image`
  (pinv), `export_stack` (pinv), `anchoring.atlas_to_normalized` (lstsq).~~
  **Solved (same branch):** all three call `anchoring.project_onto_plane`.
- **Flips:** **Mostly solved (PR #93):** array, point and pixel-index flips
  live in `engine/frames.py` and every engine and GUI call site uses it.
  Still left:
  - ~~`preprocessing.apply_flip` is re-implemented in `channel_display`,
    `prep_view`, `annotate_view`, `deepslice` and `filmstrip`.~~ Only the
    filmstrip still mirrors its tiles itself, with a Qt transform (display only).
  - ~~Point flips exist in two versions with different formulas.~~
  - ~~The stroke→mask conversion (clamp, then flip) is still copied between Prep
    and Annotate.~~ **Solved (#150):** strokes are continuous coordinates, so
    each view converts them with one `flip_points` call and no clamp.
- **Boundary mask:** `atlas.boundary_mask` and `export_images._boundary_mask`
  are identical.
- **Voxel-sampling block:** copied three times in `atlas.py`, plus a fourth
  scalar copy in `get_region_info`. The copies disagree on zeroing
  out-of-bounds labels.
- **Smaller repeats:**
  - ~~Plane centre `o+(u+v)/2`: 7 places.~~ **Solved:** every place calls
    `anchoring_center`.
  - Control points → array: 6 copies.
  - ~~`_to_units` and `_scale_distance` in `registration.py` are the same
    function.~~ **Solved:** `_scale_distance` is gone.

**Paths and naming:**

- `project_metadata._resolve` and `quantification._resolve_original` are the
  same helper. Five other readers (`export_images`, `export_stack`, `elastix`,
  `slice_scope`, `drafts`) don't resolve relative paths at all.
- ~~[#80](https://github.com/LeonardoLupori/verso/issues/80) · `-scene{NN}` naming is coded three times. Three places ignore
  `scene_index`, so sections from one multi-scene CZI can overwrite each
  other's output files.~~ **Solved:** `image_file_stem` / `Section.file_stem`
  is the one definition; thumbnails, slice masks, `image_key`, QuickNII/VisuAlign
  PNGs, overlay exports and quantification folders all use it. Images with
  the same file stem are now refused when they are added
  ([#99](https://github.com/LeonardoLupori/verso/issues/99), **solved:**
  `unique_new_images` in `engine/sections.py`). Left open: GUI labels don't
  show the scene ([#100](https://github.com/LeonardoLupori/verso/issues/100)),
  "Reorder slices based on filename" and import guess slice indices differently
  for multi-scene files, and QuickNII/VisuAlign re-import against the original
  CZI matches only one scene.
- ~~`slugify` and the natural-sort key are copied into the GUI.~~ **Solved
  (branch `engine-create-project`):** `project_setup.slugify_project_name` wraps
  `annotation_io.slugify`; the GUI uses `sections.natural_name_key`. The "slices
  or sections" JSON parsing still appears four times.

**Inside quantification:**

- Fine-level and aggregated row builders are near-copies:
  `intensity_rows`/`regroup_intensity`,
  `dots_region_rows`/`regroup_dots_region`,
  [tables.py:37](../src/verso/engine/quantification/tables.py#L37) /
  [aggregate.py:103](../src/verso/engine/quantification/aggregate.py#L103).
- ~~The split-by-hemisphere bincount is written twice (`intensity.py`,
  `dots.py`).~~ Fixed: the dots footprint is a `RegionAccumulator` with no
  channels.
- The pooled/per-slice driver loop is duplicated between
  `_run_pixel_analysis` and `quantify_dots`.

**GUI re-implementing engine drivers:**

- ~~The aligned-stack export loop is re-written in `export_controller`.~~
  **Solved (`34a2d6a`):** `export_aligned_stack` and the new
  `export_images_with_overlay` own their loops (progress, cancel, per-section
  errors); the controller only runs them.
- ~~New Project and Import each build the project themselves.~~ **Solved
  (branch `engine-create-project`):** both call `engine/project_setup.py`
  (`create_project`, `create_project_from_quint`).
- ~~Channel seeding appears three times~~ (**solved:** `project_setup.seed_channels`).
  There are still three progress-dialog setups: `JobProgressDialog` (every
  background job, and the QuickNII PNG copies), the export controller's
  cancellable `_make_progress`, and `ThumbnailProgress`, which since #66 only
  Add images uses (New Project and Import run in a `BackgroundJob`).

## 4. Hardcoded values

- ~~**Allen 25 µm shape `(528, 320, 456)`:** hardcoded in `quint_io`,
  `deepslice`, `_elastix_worker` and `navigator`.~~ **Solved (branch
  `constants-module`):** one `ALLEN_MOUSE_25UM_SHAPE` in `engine/constants.py`.
  DeepSlice's grid and the elastix prewarm really are Allen 25 µm; the
  navigator's placeholder (until `set_atlas` passes the real shape) now reads
  the default atlas's registry entry. The QuickNII writers and readers take the
  shape from the atlas registry, not `project.atlas.shape`, so export and
  import always convert with the same shape.
- ~~**Atlas lists:** three separate copies (`_KNOWN_ATLASES`, `_BG_ATLAS_SHAPE`,
  `startswith("allen_mouse")`).~~ **Solved:** one registry,
  `SUPPORTED_ATLASES` in `engine/constants.py`, with each atlas's shape,
  VisuAlign target and capabilities (see
  [data-model.md](data-model.md#supported-atlases)).
- ~~**Model defaults written twice,** in the field and again in `from_dict`:
  `0.2`, `"#fff500"`, `10`, `"AP"`, and others.~~ **Solved:** `Project`,
  `AtlasRef` and `ChannelSpec.from_dict` read the field defaults; the
  `working_scale` default is `constants.WORKING_SCALE`. The control-point colour
  still has four GUI-side representations (`"#fff500"`, `(255,245,0)`,
  `"Yellow"`, `"Orange"`).
- ~~[#91](https://github.com/LeonardoLupori/verso/issues/91) · **Hidden coronal default (`axis=1`)** in five signatures. The fallback plane
  in `section_canvas_panel` therefore shows a coronal plane in sagittal
  projects.~~ **Solved (branch `survey-fixes`):** the canvas panel knows the
  project's slicing axis and has one `plane()` that it draws and Align's Save
  stores; `AtlasVolume.default_anchoring`, `interpolate_anchorings`,
  `initialize_default_anchorings` and `reset_in_progress_to_default_proposals`
  take the axis without a default. `infer_interpolation_axis(default=1)` keeps
  its default on purpose: it infers the axis from data, coronal when there is
  none.
- ~~**Two working↔full conversions:** a uniform `working_scale` in the GUI versus
  per-axis `work_w/full_w` in registration.~~ **Solved:** point coordinates go
  through `frames.original_to_working` / `working_to_original` (per-axis ratio)
  in both registration and Annotate. The working size is `round(full × scale)`,
  so the uniform scale put Annotate points up to half a working pixel off at the
  far edge. Registration numerics are unchanged. (`working_scale` itself is still
  what sizes the working copy, and the overlay export's own scale is part of
  #71.)
- **GUI constants scattered across files:** brush limits (7 places), z-values,
  step names as bare strings. ~~Folder names `"thumbnails"`/`"exports"`/`"masks"`.~~
  **Folder names solved:** `constants.THUMBNAILS_DIRNAME` and friends.
- **Two timestamp formats:** `%Y-%m-%d_%H%M%S` in the GUI, `%Y%m%d-%H%M%S` in
  quantification.
- **Channel-axis heuristics disagree:** threshold 4 in one place, 8 in two
  others.

## 5. Strange or unclear logic

- **Private atlas injection:** `region_map` writes the private
  `reg._atlas_volume`
  ([region_map.py:48](../src/verso/engine/quantification/region_map.py#L48))
  because there is no public way to pass an atlas.
- **Hemisphere split doubles the work:** it runs the full-resolution warp twice
  per section.
- **One bad section blocks everything:** `VersoRegistration` validates every
  section up front.
- ~~**Extrapolation depends on control points:** `coord_image_to_atlas`
  extrapolates past the frame when a section has no control points, but clamps
  when it has any.~~ **Solved (#88):** it always extrapolates.
- **`units` only half-applies:** `coord_atlas_to_image(units=)` scales the
  output distance only; the input must always be voxels.
- **Fragile mask path:** `slice_mask_path_for` finds the project folder via
  `thumbnail_path.parent.parent`.
- **Out-of-volume pixels in the overlay export** (found with #72): the export
  keeps the label `sample_labels_at` clamps them to (the nearest edge voxel),
  while `image_to_atlas` and the GUI overlay treat them as background. No effect
  on Allen mouse 25 µm, whose volume faces are all unlabelled (checked), but an
  atlas whose brain reaches the volume edge would paint regions outside the
  atlas in exports only. **Solved:** `render_overlay_rgba` makes out-of-volume
  pixels transparent with the base-grid `in_bounds` mask, as the GUI does,
  keeping the clamped labels so no outline appears along the volume edge
  (zeroing the labels would draw one there; the volume edge is not an
  anatomical boundary). Allen output is byte-identical. Still different:
  `image_to_atlas(kind="boundary")` zeroes the labels and so marks that edge;
  quantification counts are unaffected.
- [#90](https://github.com/LeonardoLupori/verso/issues/90) · **Working copy re-stretched on reload — fixed:** `ensure_working_copy` re-stretched
  the cached thumbnail, and copies with more than 8 channels came back with the
  wrong layout. The cached copy is now returned as saved, its layout read from
  the file's axes (`_load_working_copy`).
- **Silent `except` blocks** in about 15 places (Prep mask case: [#89](https://github.com/LeonardoLupori/verso/issues/89), **fixed:** Prep now logs, warns and turns mask editing off for that section). Risky example:
  [prep_view.py:459](../src/verso/gui/views/prep_view.py#L459) shows an
  unreadable mask as empty, and the next Save overwrites the file.
- **Docs out of date:**
  - ~~`warping.md` documents an old API, which is the likely origin of bug 1.~~
    **Solved** with bug 1: signatures, control-point units and the working-size
    rule are current.
  - `prep-view.md` and `ui-design.md` cite methods and sizes that no longer
    exist.
  - `matlab-port.md`; `quantification.md` (wrong `region_map` signature).
  - CLAUDE.md cites `slice_volume`, which doesn't exist.

## 6. Readability

- **Long classes and functions:**
  - `MainWindow` (~740 lines), `AnnotateView` (606), `ImportQuintDialog`
    (~630), `PrepView` (585).
  - `propagate_series_anchorings` (~190 lines), `image_to_atlas` (~115).
- **Dead code:** the anchoring flip helpers,
  `pixel_to_normalized`/`normalized_to_pixel`, `apply_mask`,
  `series_default_anchoring`, the never-connected `overlay_mode_changed`
  signal, the never-read `ExportStackOptions.all_sections`.
  **Solved:** `ExportStackOptions.all_sections` and the quint_io copy of the
  flip helpers went first (`34a2d6a`, `8a938ab`); the anchoring flip helpers,
  `pixel_to_normalized`/`normalized_to_pixel`, `apply_mask` and
  `overlay_mode_changed` are removed too. `series_default_anchoring` stays: the
  anchoring tests use it as an independent reference for the default plane
  that `propagate_series_anchorings` builds.
- **Private names used across modules:** `_to_quicknii_convention`,
  `_stretch_per_channel`, `atlas._annotation`. Controllers also reach into
  window internals.

## 7. MATLAB parity and tests

- **Parity gaps:**
  - The parity test only checks that the committed fixture projects exist, not
    that they match.
  - ~~`image_to_atlas` is not parity-tested at all.~~ **Fixed:** the parity
    fixture now runs whole-image `image_to_atlas` (annotation, template,
    boundary; with and without control points) on a fake atlas, and MATLAB
    must match pixel for pixel. It would have caught bugs 8 and 12. Flipped
    sections are not covered yet.
  - MATLAB never checks that its atlas shape matches the project, and keeps
    sections in JSON order while Python sorts them.
  - ~~MATLAB tests are not in CI.~~ **Solved:** a `matlab` job in
    `.github/workflows/tests.yml` runs `matlab/tests` on R2025b.
- **Untested:**
  - `save_controller`, `export_controller`, `job_controller`,
    `quantify_dialog`.
  - `export_section` and `render_section_rgb`.
  - The Python `image_to_atlas` multi-chunk path and its flip handling.
- ~~**Test helpers duplicated:** `_qapp` ×9, `_fake_atlas` ×4, `_make_section` in
  about 13 files.~~ **Solved:** one session `QApplication` in
  `tests/gui/conftest.py`; `tests/fakes.py` (`fake_atlas`, `make_section`,
  `CORONAL_25UM`) replaces six fake-atlas constructions and the section builders
  of ten files. A few one-line `_section` helpers with positional signatures
  remain.
- **TODO/FIXME:** none anywhere in the repo.

## Suggested order of work

1. ~~**Define "aligned" once** (saved plane and COMPLETE) and use it in
   quantification, exports and `VersoRegistration`.~~ **Done (PR #67).**
2. **Fix export bugs 1–2.** Better: route the overlay export through the same
   mapping as quantification.
3. **Put all frame conversions in one engine module** (point and array flips,
   working↔full scale), used by both registration and the GUI. That settles
   `W − x` vs `(w−1) − x` and fixes bugs 3–4.
   **Done.** Flips in PR #93 (`engine/frames.py`; bugs 3–4 and #87 fixed);
   working↔full point conversion in PR #94 (per-axis ratio
   everywhere, registration and MATLAB numerics unchanged).
4. **One warp implementation and one inverse projection,** with the same edge
   behaviour everywhere.
   **Done (branch `unify-warp-projection`):** `warping._piecewise_affine`,
   `anchoring.project_onto_plane`, no clipping (#88); MATLAB updated and the
   parity fixture regenerated.
5. **Engine batch functions with progress and cancel** (overlay export, aligned
   stack, `create_project`), so the GUI makes exactly the calls a script makes.
   **Done:** overlay export and aligned stack (`34a2d6a`); `create_project` and
   `create_project_from_quint` in `engine/project_setup.py` (branch
   `engine-create-project`).
6. **One constants module** (atlas shape from the project, folder names, step
   names, defaults), shared test fixtures, and MATLAB in CI.
   **Done (branch `constants-module`)** except step names and the GUI constants
   (brush limits, z-values, control-point colour), which are left for later.
