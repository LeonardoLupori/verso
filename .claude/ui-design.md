# UI Design Reference

## Framework

- **PyQt6** with **QDockWidget** panels (locked, no undocking):
  `panel.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)`
- Central widget: `QStackedWidget` with one entry per view.
- **pyqtgraph** for image display, painted by Qt on the CPU (no OpenGL viewport).
- Surrounding panels are resizable via splitters.

## Application views

Five views are wired into the central stack and switched via the top toolbar
(`VIEW_*` indices in `gui/menus.py`):

1. **Overview** (`OverviewView`) — table of all sections with progress badges.
2. **Prep** (`PrepView`) — canvas for flips and slice-mask editing.
3. **Align** (`AlignView`) — canvas for affine atlas registration.
4. **Warp** (`WarpView`) — canvas for nonlinear control-point refinement.
5. **Annotate** (`AnnotateView`) — canvas for point series and area annotations.

`AlignView` and `WarpView` share one `SectionCanvasPanel` instance that is
re-parented into whichever view is active. The shared panel preserves zoom,
pan, and the channel planes across mode switches.

The Prep and Annotate views each have their own `ImageCanvas` (independent of
the shared panel).

### Status bar (top of each canvas view)

`Prep`, `Align`, `Warp` and `Annotate` all share the same chrome via
`widgets/view_chrome.make_view_status_bar(label)`: a 36 px-high dark
(`#252525`) bar with a left-aligned filename label (color `#aaa`, 11 px,
vertically centered) and a 1 px bottom border. No buttons live in this bar.

### 1. Overview

Hub for organizing sections and tracking progress. Implemented in
`src/verso/gui/views/overview_view.py`.

- Table columns: slice index, filename, dimensions, position along the
  interpolation axis (mm), flip label, status dots for Slice mask / Align /
  Warp, and **Ready**.
- The Slice mask dot is green for a saved mask, yellow for an unsaved mask edit
  and gray without one; a flip does not change it.
- The Align dot is green only for a saved alignment (`Alignment.is_registered`);
  automatic proposals stay gray.
- **Ready** shows what the exports will do with each section under the export
  rules, from the exports' own verdict (`section_verdict`, with every step as
  for quantification), as one icon as narrow as the status dots: green check
  (every step in place), amber warning (exported, but with a step missing),
  red cross (stops the export), gray dash (skipped, no saved alignment). The
  cell tooltip names what is missing and, for the amber warning, the option
  chosen in the rules dialog ("no slice mask → use the whole image"); the
  header tooltip is the legend. Unsaved alignment edits are
  shown only by the Align dot: every export asks to save or discard them first,
  and either way the icon stays the same. No disk access: a mask counts as
  present when one is saved, like the Slice mask dot; the export itself checks
  the file. Icons are Lucide SVGs in `gui/icons/` (`check`, `triangle-alert`,
  `x`, `minus`, with stroke 3 instead of 2 so they weigh as much as the dots at
  15 px), rendered once per size and colour by `_StatusDelegate`, which also
  paints the dots.
- Double-click a row → switch to Prep on that section.
- Single-click sets the current section in the shared `AppState`.

### 2. Prep

Implemented in `src/verso/gui/views/prep_view.py`. See [prep-view.md](prep-view.md)
for the full specification.

- Single canvas with the section and slice-mask overlay.
- Mask edits (paint, autodetect, erode / expand) are drafts that only
  persist on **Save**.
- A flip is not a draft. It is written to `project.json` when toggled, after
  a warning if it deletes an alignment or control points, and it cannot be
  undone by flipping back or by Discard. **Reset** deletes the mask and
  keeps the flip.

### 3. Align

Implemented in `src/verso/gui/views/align_view.py`.

- Shared canvas with the atlas overlay (outline or fill, picked from the
  Overlay properties group).
- Left rail: `NavigatorPanel` with translate / rotate / tilt buttons next to
  each axis label, driven by the atlas dimensions.
- A drag on the canvas moves the overlay by the handle zone it starts in:
  the ring rotates, an arrowhead grip stretches, anywhere else translates.
  Space + drag pans the view instead. The navigator's scale buttons stretch.
- The move events of one drag, on the canvas or in the navigator, are one
  undo step, ended by the release of the mouse (`_on_drag_move` /
  `_end_drag`). During a drag the outline is sampled at the drag cap and
  drawn at most once per `_DRAG_RENDER_MS`, always with the latest plane.
- A project with no saved alignment proposes planes spread along the slicing
  axis, the first and last section `SERIES_END_MARGIN` (10 %) of the axis
  inside the volume, so every proposal shows atlas tissue to drag.
- Anchoring edits are drafts; **Save** commits `current_anchoring →
  stored_anchoring` and sets the slice's alignment status to `COMPLETE` — the
  only way a section becomes aligned for exports (the view's Save button is also enabled on an untouched proposal and
  accepts it; Save all does not). **Clear edits** reverts
  unsaved anchoring back to the last-saved plane (the default proposal on a
  section that was never saved) and brings back the saved control points
  that DeepSlice emptied with the plane. **Reset** wipes the
  alignment + the slice's warp control points (since they were anchored to
  the old plane). **Undo** (`Ctrl+Z`) goes back to before the edit in full:
  with every edit of an automatic proposal undone it is an untouched proposal
  again (the default one follows the saved planes and is not saved by Save
  all). Save all ends the undo history of the view on screen.

### 4. Warp

Implemented in `src/verso/gui/views/warp_view.py`.

- Same shared canvas, but in `warp` interaction mode.
- Click empty canvas to place a control point; drag an existing point to
  move it; **Delete** / **Backspace** removes the hovered point.
- A `_warp_timer` (33 ms) throttles overlay re-warps to ~30 fps during a
  drag, and a tick re-warps only when the point moved since the last one.
- **Auto-generate** (Control points box of the properties panel) replaces the
  slice's automatic points and keeps the manual ones, as one undo step. Dragging
  an automatic point makes it manual, so the next run keeps it and registers
  toward it. The run uses the unsaved control points and slice mask without
  asking to save; it is refused when the slice's alignment has unsaved edits
  (registration runs on the saved plane). The status bar says how many points
  were generated and how many were left out. See
  [auto-registration.md](auto-registration.md).
- Control-point edits are drafts; **Save** persists, **Clear edits** reverts
  to the last-saved control points, **Reset** wipes the slice's control points.

### 5. Annotate

Implemented in `src/verso/gui/views/annotate_view.py` (canvas),
`gui/controllers/annotation_controller.py` (state and saving) and
`widgets/properties/annotate_page.py` (manager). Storage format:
`engine/io/annotation_io.py`.

- Annotations are **project-global**, not per section: a point series
  (`PointSeries`, points in original-resolution pixels with the image's
  file name) or an area (`AreaAnnotation`, one working-resolution mask per
  image). Each lives in `annotations/<slug>/`. They match a section by file
  name (`image_match_key`), not by section id.
- So the view is not a `BaseCanvasView` and has no SaveBar: the controller
  holds one dirty flag for the whole set and one undo stack
  (`AnnotationController._UNDO_LIMIT`). The page's **Save** button and Save
  all (`Ctrl+S`) write the set; the unsaved-changes prompt counts it; Revert
  to saved drops its edits. The set loads in the background when a project
  opens (`load_for_project_async`).
- Manager (`ManageAnnotationsBox`): **New ▸ Area** or **New ▸ Point series ▸
  New empty / From CSV…** (`AnnotationCsvDialog` picks the x, y and image
  columns), **Delete**, and a table to select one and toggle visibility.
  `EditAnnotationsBox` edits the selected one: name, colour, opacity, point
  size or brush size.
- Points: tool **Add** (click places a point) or **Remove** (lasso removes
  the points inside). Areas: **Brush** or **Freehand** fill, Shift erases;
  the same engine strokes as Prep (`apply_brush_stroke`,
  `apply_freehand_stroke`).
- Shortcuts: **A** / **R** add / remove tool, **B** / **F** brush /
  freehand, **U** or **Ctrl+Z** undo.
- In the filmstrip a square marker flags the sections that carry the
  selected annotation.

## Properties panel (right dock)

`PropertiesPanel` (in `widgets/properties/panel.py`) is a `QStackedWidget`
with one page per mode:

| Page | File | Sections (`QGroupBox`) |
|---|---|---|
| OverviewPage | `properties/overview_page.py` | overview-specific summary |
| PrepPage     | `properties/prep_page.py`     | `FlipBox`, `MaskBox`, `SaveBarBox` |
| AlignPage    | `properties/align_page.py`    | `OverlayBox`, `SlicingPositionBox`, `SaveBarBox` |
| WarpPage     | `properties/warp_page.py`     | `OverlayBox`, `ControlPointsBox`, `SaveBarBox` |
| AnnotatePage | `properties/annotate_page.py` | `ManageAnnotationsBox`, `EditAnnotationsBox`, a Save button |

Each `*Box` lives in its own file under `widgets/properties/sections/`. The
sub-panels are exposed as plain public attributes (`panel.prep.mask`, etc.)
so MainWindow wires signals to them directly — `PropertiesPanel` itself
does not re-export them.

On Prep / Align / Warp pages the section list scrolls inside a
`QScrollArea`, but `SaveBarBox` is pinned **outside** the scroll area so
the Save / Clear edits / Reset buttons are always visible.

### SaveBarBox

`widgets/properties/sections/save_bar.py`. Titled **"Local changes"**,
with three buttons:

- **Save** — enabled when the view has unsaved draft edits, and in Align
  also on a section that shows an untouched automatic proposal
  (`has_unsaved_proposal()`), which it accepts as shown; commits them
  to the in-memory `Section` and triggers a `project.json` write. The write
  holds only what was saved: unsaved edits of other sections and of the
  other steps of this section stay out of the file.
- **Clear edits** — enabled when the view has unsaved edits; reverts those
  edits back to the last-saved version (or to default if this slice/view
  was never saved). The on-disk project is **not** touched.
- **Reset** — enabled when the slice has persisted state **or** unsaved
  edits; wipes both saved and unsaved changes back to default and writes
  `project.json`.

Each view exposes `save()`, `revert()`, `clear()`, `is_dirty()` and
`has_persisted_state()` (from `BaseCanvasView`). `SaveController`
(`gui/controllers/save_controller.py`) runs the three buttons and keeps
them in step: a change of a section's dirty flag emits
`AppState.dirty_changed(section_id, step)`, which it turns into
`SaveBarBox.set_dirty` (the Save + Clear-edits buttons and one half of
Reset); on a section or view change it also calls `set_reset_enabled` with
`has_persisted_state()` (the other half of Reset).

**Draft semantics.** All in-canvas edits mutate `Section` in memory. What
was last saved for each section's alignment and warp is kept in
`AppState.saved_steps` (`SavedSteps` in `engine/drafts.py`), and every
`project.json` write goes through it, so the file never holds an unsaved
edit. `save()` commits the draft and records it as saved; `revert()` puts
the saved step back into the in-memory `Section` (the per-view **Clear
edits**); `clear()` wipes the slice's view-specific state, records the
wipe and writes it (the per-view **Reset**). Prep's only draft is the
slice mask, held in the draft store until it is saved. Edits survive
slice/view navigation. Close,
open-other-project, import, batch, and export all route through
`MainWindow.confirm_discard_active_draft()` which offers
**Save all / Discard all / Cancel** across every dirty section. It also
asks while the project file is outdated by a failed write
(`AppState.project_file_outdated`), until a write of it succeeds.
**Discard all** reloads the project as last saved and keeps the view and
section on screen; if the project file cannot be read, it says so and the
operation is cancelled with every edit kept. When the window is closing,
Discard all reloads nothing and the window closes.

`Ctrl+S` (File → **Save all**) is global, not view-scoped. It calls the
active view's `save()` first if that view has unsaved edits, then persists every remaining dirty
`(section, step)` across all slices (prep / align / warp), and finally
writes `project.json` once, then saves the annotations if they have unsaved
edits. The per-view SaveBar button is the narrower
option — it saves only the current slice/view. Warp's Save also saves the
plane its control points were placed on (a proposal or an unsaved Align
edit), so the two always match in the file. Save all saves unsaved
edits only: it never accepts an untouched automatic proposal, not even the
one on screen; that takes the Align view's own Save button. A slice mask
that cannot be written stays an unsaved draft: Save all saves the rest,
names the images whose mask failed and reports failure, so a close is
refused.

## Filmstrip

`widgets/filmstrip.py`, bottom dock. Visible in every view but the
Overview.

- Horizontal strip of section thumbnails (`FILMSTRIP_MAX_SIDE = 150 px`,
  see `engine/io/image_io.py`).
- Click a thumbnail to set the current section.
- In Prep / Align / Warp each thumbnail has a status dot for that view's step,
  the same dot as that step's Overview column (`section_step_status`). In
  Annotate a square marks the sections that carry the selected annotation.
- Changing the selection restyles only the two tiles whose selection
  changed; a tile's thumbnail is the working copy's brightest channel, resized
  once (`load_filmstrip_thumbnail`).

## Top toolbar

Five view-switch buttons (Overview, Preprocess, Align, Warp, Annotate),
styled as checkable pill buttons. Right-aligned: the current project name.

## Menu bar

- **File** — New Project… / Open Project… / Import ▸ (QuickNII / VisuAlign
  project…, Settings from VERSO project file…) / Save all / Save project as… /
  Revert to saved… / Quit.
  - **New Project…** (and Import ▸ QuickNII / VisuAlign project…, and Save
    project as…) asks for a name and a location and previews the folder it
    will make. The location must be a full path (a leading `~` is the home
    folder); a relative one is refused, since it would land in whatever folder
    VERSO was started from. An image that cannot be read is reported and left
    out when it is picked, not at the end.
  - **Revert to saved…** asks Yes / No, then drops every unsaved edit, the
    annotations' included, by reloading the project as last saved (the same
    reload as Discard all), on the same view and section. It is how to undo a
    DeepSlice run before saving it.
  - **Save project as…** asks for a name and a location (`SaveProjectAsDialog`,
    the same fields and folder preview as New Project; a non-empty folder is
    refused) and makes an independent copy: the project's thumbnails, slice
    masks and annotations are copied behind a cancellable progress dialog,
    every unsaved edit is saved into the copy, and VERSO continues in it. The
    original keeps its last saved state. Exports and original images are not
    copied. A cancelled or failed copy leaves no folder behind.
- **Image**
  - Channels… (opens the global Channel settings dialog: per-channel
    visibility, name, color, and brightness; all project-wide, not
    per-section).
  - Reorder slices based on filename… (after an OK / Cancel question, takes
    every slice index from the filenames again, overwriting indices typed by
    hand; unsaved edits are kept, see "Section ordering" in
    [data-model.md](data-model.md#section-ordering)).
  - Add images to project… (an image whose size or pixels cannot be read is
    reported and not added; the others are).
- **Batch**
  - **Preprocess**: Autodetect slice masks; *Clear all slice masks*.
  - **Align**: Run DeepSlice; *Clear all alignments*.
  - **Warp**: Auto-generate control points for all slices; *Clear all manual
    control points*; *Clear all automatic control points* (each enabled only
    when control points of that kind exist in the project).
- **Export** — Images with atlas overlay; Aligned section stack; For QUINT
  (QuickNII XML / JSON, VisuAlign JSON); Quantify (Intensity / Dots / Area);
  **Export rules…**.
  - **Export rules…** edits `project.export_rules`: for each missing step
    (saved alignment, warp control points, slice mask), *stop the export* or
    its fallback (*skip*, *alignment only*, *whole image*), with a description
    and the exports it applies to — all text from `RULES` in
    `engine/export_rules.py`. Saving writes `project.json` at once, without a
    Save/Discard prompt: unsaved edits stay out of the file.
  - The Quantify, Images and Aligned-stack dialogs show the rules that apply to
    them on one line (`RulesSummary`) with **Change…**.
  - When the rules stop an export, a prompt gives the counts per reason (full
    list under details) and offers **Change rules…** (then re-checks) or **Show
    sections** (switches to the Overview and selects them).
  - QuickNII / VisuAlign exports ignore the rules.
- **Help** — Atlas info; Project info; Open log folder; About VERSO (version, repo link, issue
  tracker link, and credits for QuickNII/VisuAlign/DeepSlice/Elastix/
  BrainGlobe/Allen Atlas API).

All "Clear all …" entries prompt for confirmation and are handled by
`JobController` (`clear_all_alignments`, `clear_all_slice_masks`,
`clear_all_manual_cps` / `clear_all_auto_cps`): each records the result as
saved, writes `project.json` and refreshes the views.

**Background jobs** (DeepSlice, batch masks, automatic control points,
quantification, the image and stack exports, the QuickNII/VisuAlign PNG
copies, Add images, project creation, Save project as) run behind a modal
progress dialog
(`JobProgressDialog`) that blocks the whole window until the job ends, so
nothing can change the project under a running job. Its **Cancel** button,
Esc and the close button stop the job: the dialog says "Stopping…" until
the work has stopped, and the cancelled job keeps nothing (no drafts, no
files; working thumbnails it regenerated stay, as cache). Project creation
and the PNG copies can't be cancelled. Quitting VERSO during a job is refused; a cancellable
job is asked to stop.

## Navigation flow

```
Overview (hub) ──→ Prep / Align / Warp / Annotate (canvas views)
        ▲                │
        └──── toolbar ───┘
```

The filmstrip (or **← / →** keys at the main window) walks through
sections without leaving the canvas. Unsaved drafts survive switching slice
or view; destructive transitions (close, open another project, import, batch,
export) prompt **Save all / Discard all / Cancel**.

## pyqtgraph canvas setup

```python
import pyqtgraph as pg
pg.setConfigOption('imageAxisOrder', 'row-major')  # match NumPy
```

The shared `SectionCanvasPanel.canvas` stacks one `ImageItem` per channel
plus overlay `ImageItem`s (mask, atlas outline / fill). There is no OpenGL
viewport: Qt's raster painter scales and blends the items.

## Panel layout sketch

```
┌──────────────────────────────────────────────────────────┐
│  [Overview] [Preprocess] [Align] [Warp] [Annotate]        │
├──────────────────────────────────────────┬────────────────┤
│                                          │                │
│  central QStackedWidget                  │  properties    │
│  (one page per view)                     │  panel         │
│                                          │  (right dock)  │
│                                          │                │
│                                          │ [Save][Clr edt]│  ← pinned bottom
│                                          │ [   Reset    ] │
├──────────────────────────────────────────┴────────────────┤
│  filmstrip (bottom dock; hidden in Overview)              │
└──────────────────────────────────────────────────────────┘
```
