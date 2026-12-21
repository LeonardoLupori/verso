# Prep View — Specification

Canvas view for section preprocessing: flipping and slice-mask editing.
Implementation source of truth:
`src/verso/gui/views/prep_view.py` and the page / sub-panels under
`src/verso/gui/widgets/properties/`.

---

## 1. Data model

Persisted on `section.preprocessing` (see [data-model.md](data-model.md)):

- `flip_horizontal`, `flip_vertical` — booleans
- `slice_mask_path` — PNG, bool H×W in working-resolution

Display / draft state, held in `PrepView` (never persisted directly):

```python
_current_mask: np.ndarray | None       # H×W bool, working-res, storage frame
_mask_visible: bool                    # eye toggle + M shortcut
_negative_mask: bool                   # N shortcut + checkbox
_mask_opacity: float
_mask_color: (r, g, b)
_draw_mode: "freehand" | "brush"       # default "freehand"
_brush_radius: int                     # mask pixels (Alt+wheel to adjust)
_undo_stack: list[tuple[np.ndarray, bool]]  # (slice mask, was it unsaved), shallow (base _UNDO_LIMIT)
```

`PrepView` derives from `gui/views/base_canvas_view.py::BaseCanvasView` (shared
with Align/Warp): the dirty flag and the save/revert/clear/undo flow live there.
The unsaved mask is the draft store's `"prep"` **working** payload (so it
survives navigation). Prep is "dirty" when a mask edit is pending. A flip is not a draft (see section 5).

Masks are stored in the **unflipped** (storage) frame; flips are applied at
display time via `np.fliplr` / `np.flipud`. Mouse coordinates from the canvas
are in the display frame and converted back to storage frame before being
written into the mask.

---

## 2. Engine functions (`engine/preprocessing.py`)

Pure / headless-safe. Public API used by `PrepView`:

| Function | Purpose |
|---|---|
| `channel_lut(spec)` | Build per-channel 256-entry uint8 LUT for display |
| `load_mask(path, shape)` | Load slice-mask PNG, resize to working-res bool |
| `save_mask(mask, path)` | Write bool mask as 1-channel PNG |
| `mask_to_rgba(mask, negative, opacity, color)` | Bool → RGBA overlay |
| `apply_freehand_stroke(mask, polygon_xy, add)` | Polygon fill (on drag-release, `cv2.fillPoly`): the pixels whose centres are inside, within one pixel along the outline |
| `apply_brush_stroke(mask, points_xy, radius, add)` | Disk stamps along a segment: the pixels whose centres are within `radius` |
| `detect_foreground(image)` | Auto-segment tissue (Otsu + largest CC + close) |
| `morph_mask(mask, pixels, operation)` | Erode / dilate |

Both stroke functions take continuous coordinates (pixel `i` covers `[i, i + 1)`,
see `engine/frames.py`), so a stroke paints exactly under the cursor. Prep and
Annotate convert canvas points with `flip_points` and do not clamp them: the
part of a stroke off the image paints nothing. In Prep, a stroke that leaves the
mask unchanged is not an edit.

---

## 3. GUI layout

### 3.1 Canvas (central widget)

- A single `ImageCanvas` in `interaction_mode="prep"`.
- A 36 px status bar (built via `widgets/view_chrome.make_view_status_bar`)
  shows the current section filename, matching Align / Warp exactly.
- Two overlay layers managed by `ImageCanvas`:
  1. Background — per-channel uint8 planes with per-channel LUT + visibility.
  2. Slice-mask overlay — RGBA, controlled by `_mask_color` /
     `_mask_opacity` / `_negative_mask`.
- Drag emits `canvas_drag_started` / `canvas_dragged` / `canvas_drag_ended`.
- Alt + wheel emits `alt_wheel_scrolled` (brush-size adjust in brush mode).
- The canvas swaps cursors (draw vs erase) based on Shift state.

### 3.2 Right panel — `PrepPage`

Lives in `widgets/properties/prep_page.py`. Sub-panels (each its own
`QGroupBox` file under `widgets/properties/sections/`):

1. **`FlipBox`** (`flip.py`) — horizontal + vertical flip toggles.
2. **`MaskBox`** (`mask.py`) — slice-mask visibility, opacity, color,
   negative, draw-mode selector, brush size, erode / expand, autodetect,
   clear.
3. **`SaveBarBox`** (`save_bar.py`) — *Save* / *Clear edits* / *Reset*
   buttons, pinned to the bottom of the page (outside the scroll area).

Each sub-panel is a public attribute (`page.flip`, `page.mask`,
`page.save_bar`) so `MainWindow` wires signals to them directly — there is
no signal re-export on `PropertiesPanel`.

> **Not in the panel**: per-channel brightness sliders. Channel
> brightness is project-wide and edited through the floating
> `dialogs/brightness.py` dialog (opened from Image → Channels…).

---

## 4. Canvas interaction

### 4.1 Slice-mask drawing

Two draw modes, toggled from the right panel:

**Freehand** (default):
- On drag, points accumulate and a `PlotCurveItem` previews the stroke in
  blue (draw) or red (erase) based on Shift state at drag-start.
- On release, the polygon is baked into the mask via `apply_freehand_stroke`.
- Strokes with < 3 points are dropped.
- One undo snapshot per stroke.

**Brush**:
- Single click or drag stamps disks along the cursor path via
  `apply_brush_stroke` (live, no preview-then-bake).
- Brush size: slider in `MaskBox`, or **Alt + mouse wheel** while hovering
  the canvas (step 5, clamped 5–200).
- Cursor is replaced with a circle-outline pixmap sized to the brush
  radius.
- One undo snapshot per stroke (snapshot taken on drag-start / click).

**Add vs erase**: hold **Shift** to erase. The mode is latched at the
start of a stroke — releasing Shift mid-stroke does not flip add/erase.

---

## 5. Draft / save / clear / discard

PrepView never writes to disk implicitly. The shared draft methods
(from `BaseCanvasView`) are:

| Method | Effect |
|---|---|
| `save()` | Write the dirty slice-mask PNG, sync `section.preprocessing.slice_mask_path`. It never touches the flips or the alignment. |
| `clear()` | Delete the slice-mask PNG from disk, set `slice_mask_path` to `None`, drop in-memory buffers (the per-view **Reset**). The flips and the alignment are kept. |
| `revert()` | Drop the unsaved mask and reload the saved mask from disk (the per-view **Clear edits**). The flips are kept. |
| `is_dirty()` | True iff any draft change is pending. Drives `SaveBarBox.set_dirty`. |
| `has_persisted_state()` | True iff there's anything saved on disk to clear. Drives `SaveBarBox.set_reset_enabled`. |

A flip is not part of this flow. `MainWindow._on_flip_changed` asks for
confirmation when the flip would delete a saved alignment, control points
or unsaved Align / Warp edits (`ProjectController.confirm_flip`; the
warning cannot be switched off). It then sets the flag, wipes the section's
alignment + warp and records the wipe as saved
(`ProjectController.flip_changed`), and writes `project.json` at once.
Flipping back restores nothing, and Discard does not undo a flip.

The dirty flags live in the draft store; a real change of one emits
`AppState.dirty_changed(section_id, step)`, and `SaveController`
(`gui/controllers/save_controller.py`) turns it into
`props.prep.save_bar.set_dirty` for the section on screen.

---

## 6. Undo stack

- The undo stack (`_undo_stack`) and `undo()` are provided by `BaseCanvasView`;
  Prep's snapshots are slice-mask copies (`_capture_edit` / `_restore`).
- Snapshot pushed before every stroke (freehand or brush), autodetect,
  clear, or erode/expand.
- Shallow depth (base `_UNDO_LIMIT`); oldest popped on overflow.
- `undo()` (bound to **U** and `Ctrl+Z`) pops and restores the mask and the
  dirty flag as they were before the edit, so undoing the first unsaved edit
  leaves nothing to save.
- The undo stack is cleared on `load_section`, save, Save all, revert, clear,
  and on every return to Prep from another view (`reload_mask`).

---

## 7. Persistence

- On `load_section`: read the PNG from `slice_mask_path` if set; otherwise
  start with an empty slice mask. An unsaved mask held in the draft store
  is shown instead.
- On slice change or view switch: an unsaved mask stays in the draft store
  and is shown again when the slice is reopened.
- On **Save** (via `SaveBarBox` and `SaveController.on_save`): write the
  slice-mask PNG (`commit_prep_draft`), then `MainWindow.after_view_save`
  writes `project.json`. A mask that cannot be written stays a draft and the
  error is shown.
  The SaveBar button is scoped to the current slice/view. `Ctrl+S` is
  global instead — it saves the active view plus every other dirty
  section/step (see below).
- On **Reset**: delete the mask PNG, set `slice_mask_path` to `None`, then
  `project.json` is written. The flips are kept.
- Slice masks live at `<project>/masks/<stem>-slice-mask.png`.

---

## 8. Keyboard shortcuts

All registered as `WindowShortcut` on `PrepView` and gated so they no-op
when the view is not visible.

| Key | Action |
|---|---|
| **M** | Toggle slice-mask visibility |
| **N** | Toggle "show negative" |
| **U** or **Ctrl+Z** | Undo last slice-mask edit |
| **B** / **F** | Brush / freehand draw mode |
| **Shift** (held during drag/click) | Erase instead of draw |
| **Alt + wheel** (over canvas, brush mode) | Adjust brush size |
| **Ctrl+S** | Save **all** unsaved edits across every slice/step + write `project.json` (global, not Prep-only) |
| **← / →** (from main window) | Previous / next section |

---

## 9. Deferred / out of scope

- Polygon and bucket-fill drawing tools.
- Mask import from external PNG (no menu action yet).
- Per-channel brightness controls inside the prep panel (handled by the
  global brightness dialog).
