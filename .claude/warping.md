# Warping Algorithm Reference

Implementation: `src/verso/engine/warping.py`. Public API:

```python
from verso.engine.warping import warp_overlay, warp_points_section_to_atlas
```

## Algorithm: Delaunay piecewise affine, backward warp

This matches VisuAlign's `sample(x, y)` approach. Not TPS or RBF.

### Warping scenario

- Background: histological section at working resolution (~1000–4000 px) — **static**, never recomputed during interaction.
- Overlay: atlas image with transparency, sampled at **display resolution** (so its outline stays ~1 screen pixel wide — see [Overlay sampling resolution](#overlay-sampling-resolution--line-thickness)) and **warped in real time** on every control-point drag. Capped at `_OUTLINE_MAX_SIDE = 1280` px settled, `_OUTLINE_DRAG_MAX_SIDE = 640` px while actively dragging.
- Control points: 20–30 user-placed markers.

### How it works

Each control point holds two positions in **working-resolution pixels**:
- `src_x, src_y` — position in the **atlas overlay** (where the feature lives in the atlas plane).
- `dst_x, dst_y` — position in the **section image** (where the user dragged the feature to).

The warp functions normalise both to `[0, 1]` by dividing by the working size
(`work_w`, `work_h`); all the math below runs in those normalised coordinates.

The warp uses a **backward remap** (needed by `cv2.remap`):

1. Add four invisible corner anchors at `(-0.1,-0.1), (1.1,-0.1), (-0.1,1.1), (1.1,1.1)` (10% outside the image on every side) with `src = dst`, matching VisuAlign's `Slice.triangulate()`, so the convex hull covers the full overlay with margin and border pixels are interpolated rather than clamped.
2. Build a Delaunay triangulation on the **destination** (section-space) points.
3. Collapse each triangle to a single affine map `atlas = coef · p + bias`
   (atlas-space output from a section-space pixel). The warp is piecewise
   affine, so one affine per triangle is exact. `build_backward_remap`
   precomputes these affines by reusing qhull's barycentric `tri.transform`
   (no per-triangle solve), then for every output pixel:
   1. Normalise its pixel coords to `[0, 1]` (section-space fractions).
   2. Find the enclosing Delaunay triangle in **dst** space
      (`find_simplex`).
   3. Apply that triangle's affine — a handful of flat multiplies — to get
      the **src** (atlas-space) coords.
   4. Convert back to pixel coords and record in the remap arrays.
4. Apply the remap with `cv2.remap`. RGBA atlas overlays use
   `cv2.INTER_NEAREST` so outline / fill opacity stays constant; opaque
   overlays use `cv2.INTER_LINEAR`.

> **Implementation note.** The per-triangle affine is mathematically
> identical to a barycentric blend of the triangle's `src` vertices, but
> avoids the large per-pixel `(M,2,2)` / `(M,3)` temporaries a literal
> barycentric pass builds — those dominated the cost during live drags.
> It lives in `warping._piecewise_affine`, the forward warp evaluator:
> `warp_points_section_to_atlas` (used by `VersoRegistration`, quantification
> and the images-with-overlay export) calls it too, so the overlay and the point
> mapping agree at every pixel. `warp_points_atlas_to_section` (used by
> `VersoRegistration` and the aligned-stack export) is its inverse on the same
> triangles (`_inverse_piecewise_affine`); where the warp folds it returns the
> section position nearest the atlas point (#116). Results are not clipped to
> `[0, 1]`; near the frame edge the warp extrapolates (#88).

### Why backward (and Delaunay) and not TPS/RBF

- `cv2.remap` requires "where did this output pixel come from?" maps, so
  the natural direction is dst → src.
- Each triangle is a local affine map — trivially cheap to evaluate.
- Dragging one point only affects neighbouring triangles, so the
  triangulation can be rebuilt every frame.
- TPS requires re-solving an `(N+3)×(N+3)` linear system on every drag
  *and* evaluating `N` kernel terms per pixel.
- Delaunay: one triangle lookup + a 3-coefficient barycentric blend per
  pixel.

### Convex hull constraint

`scipy.spatial.Delaunay.find_simplex` returns `-1` for pixels outside
the convex hull of the input points. The four `(-0.1,-0.1) / (1.1,-0.1)
/ (-0.1,1.1) / (1.1,1.1)` corner anchors (`_CORNERS` in `warping.py`,
prepended by `_mesh_points`) sit 10% outside the image on every side
— matching VisuAlign's `Slice.triangulate()` — so the hull covers the
whole `[0,1]²` overlay square with margin and every in-image pixel is
interpolated rather than clamped. These anchors are invisible and not
draggable.

### Triangulation space — aspect ratio (VisuAlign parity)

**Critical for VisuAlign parity.** VisuAlign builds its Delaunay
triangulation in raw section **pixel** space (`width`×`height`, see
`data/Slice.java` + `nonlin/Triangle.java`), but VERSO stores control points
**normalised** to `[0,1]²` (x ÷ width, y ÷ height). A Delaunay triangulation is
invariant under *similarity* transforms but **not** under the anisotropic
`(x/W, y/H)` scaling that normalisation applies when `W ≠ H` — so triangulating
the normalised points directly produces a *different triangle topology*, and
thus a visibly different interior warp, from VisuAlign. (Measured: at aspect
1.425 the topology differs in ~75% of random control-point sets, displacing
interior points by up to ~11% of the image width.)

The warp functions therefore triangulate in `[aspect, 1]`-scaled space
(`_mesh_points`, with `aspect = work_w / work_h`), restoring the section's true
pixel aspect up to a uniform factor Delaunay *is* invariant to. Barycentric
interpolation is affine-invariant, so only *which* triangle a point falls in
changes — the interpolated coordinates are unchanged in value. This is what
makes exported VisuAlign markers reproduce VERSO's warp (and vice versa)
exactly inside the frame.

`work_w`, `work_h` must be the **working size the control points were placed
in**, never the size of the grid being warped: they both normalise the control
points and set the aspect. The Warp view passes `panel.raw_image`'s shape;
`VersoRegistration` and the overlay export pass `section.resolution_thumbnail_wh`;
the aligned-stack export passes the working copy's shape. The grid being
mapped — the display overlay, the export's atlas-voxel base grid — can be any
size and only sets how finely the warp is sampled. Passing that grid's size
instead put the exported overlay's warp in the wrong place (#71).

### Public functions

| Function | Purpose |
|---|---|
| `warp_overlay(overlay, src_px, dst_px, work_w, work_h)` | Compute the backward remap and apply `cv2.remap`; returns the warped overlay (same shape/dtype). Do **not** pass corner anchors — they are added internally. |
| `warp_points_section_to_atlas` / `warp_points_atlas_to_section(points_norm, src_px, dst_px, work_w, work_h)` | Batch point mapping in either direction; used by `VersoRegistration`, quantification, both image exports and the Warp view's atlas region label under the cursor. |
| `folded_triangles(src_px, dst_px, work_w, work_h)` | Triangles of the warp mesh that the control points fold over; the automatic control points' fold guard uses it (see [auto-registration.md](auto-registration.md)). |

`build_backward_remap(h, w, src_px, dst_px, work_w, work_h)` produces the
`(map_x, map_y)` arrays consumed by `warp_overlay`. All of these take the
working size the same way (see [Triangulation space](#triangulation-space--aspect-ratio-visualign-parity)).

Whether an atlas point is on a section is tested on its position **after**
`warp_points_atlas_to_section`, with `inside_frame` (#153):
`coord_atlas_to_image` and the aligned-stack export both do, so they agree with
the section → atlas direction. Limits: where the warp folds, the nearest position
may be off the image while another is on it; and a point in no warped triangle
passes through unchanged, so markers imported more than 10% outside the image can
make some points count as on it.

### Performance budget

Per-drag-event cost is dominated by `build_backward_remap` and scales with
the warped overlay's pixel count, so the drag cap (`_OUTLINE_DRAG_MAX_SIDE
= 640` px) keeps it interactive. Measured in December 2026 (30 control points,
4:3 overlay, 4 cores):

| Step | 640 px (drag) | 1280 px (settled) |
|---|---|---|
| `build_backward_remap` (Delaunay, `find_simplex`, affine apply) | ~ 23 ms | ~ 86 ms |
| **`warp_overlay` total** | **~ 23 ms** | **~ 84 ms** |

A whole drag frame (warp, redrawing the control points, painting) takes about
40 ms at the drag cap, so the overlay follows the mouse at about 25 updates
per second. At the earlier 820 px cap it was about 14.

Two things keep a CP drag responsive on top of this:

- **The atlas slice is cached.** `slice_outline` (the affine atlas slice,
  ~15 ms at 640 px / ~54 ms at 1280 px) does *not* change while only the
  control points move, so `SectionCanvasPanel` caches it (keyed on mode /
  plane / colour / sample size / atlas) and re-warps the cached slice each
  frame. Only `warp_overlay` runs per tick — the table above. The panel also
  keeps the slice shown before the current one (`_previous_slice`), so the
  release of a drag finds the settled-size slice again instead of sampling it
  anew. A pan, or a zoom that leaves the outline's sample size unchanged,
  redraws nothing (`_refresh_outline_overlay`).
- **The drag cap.** While a CP is held the outline samples at
  `_OUTLINE_DRAG_MAX_SIDE` instead of the settled `_OUTLINE_MAX_SIDE`, then
  snaps back to full resolution on release. The Warp view toggles this via
  `SectionCanvasPanel.set_overlay_fast()` in its drag start/end handlers
  (Align does the same from the first move of a drag to its release).

`WarpView._warp_timer` (33 ms interval, ~30 fps) throttles the
`update_overlay` calls during a CP drag so we don't saturate the sampler; a
tick re-warps only when the point moved since the previous one, so a point
held still costs nothing.

### cv2.remap notes

- Works natively on RGB `(H, W, 3)` and RGBA `(H, W, 4)` — no
  per-channel loop.
- `map_x` and `map_y` must be `float32`.
- Channel-order agnostic (BGR vs RGB doesn't matter for `cv2.remap`).
- Pass `np.ascontiguousarray(img)` to avoid an internal copy.

### Full-resolution export

The images-with-overlay export (`engine/io/export_images.py`) does **not**
remap a sampled overlay. `_overlay_labels` maps every pixel of an atlas-voxel
base grid (`round(out / scale)`) section → atlas the way quantification does
(`warp_points_section_to_atlas`, then the anchoring) and samples the atlas
there with `sample_labels_at`; SDF smoothing then upscales the labels to the
export size. So the region IDs are the atlas's own and the voxel choice is
exactly quantification's. Remapping an already-sampled label map instead
rounds to a neighbouring voxel (about 8% of brain pixels on a real Allen
slice), and `cv2.remap`, which has no `uint32`, needed a float cast that
corrupted Allen IDs above 2²⁴ (#72). Sampling and warping the base grid take
~60 ms for a 456 × 320 grid with 25 control points. Pixels outside the atlas
volume are left transparent, as in the GUI overlay; their clamped edge labels
are kept rather than zeroed, so no outline is drawn where the volume edge cuts
the brain.

### GUI integration

- Background section: one (or more, per channel) pyqtgraph `ImageItem`s,
  set once per section load.
- Atlas overlay: a separate `ImageItem` updated via
  `SectionCanvasPanel.update_overlay()` — which calls
  `warp_overlay` if the active view set a `overlay_post_processor` (Warp
  does; Align does not).
- `pg.setConfigOption('imageAxisOrder', 'row-major')` for NumPy
  conventions.

### Overlay sampling resolution & line thickness

The overlay is sampled small and stretched to fill the section via
`ImageItem.setRect`, so the *sample* resolution sets line thickness, not
placement. The two overlay families size that sample differently
(`SectionCanvasPanel`):

- **Filled** (annotation / reference): sampled at a fixed
  `_FILLED_MAX_SIDE = 512` cap and stretched by the painter. Fill quality is
  resolution-independent, so a small map is plenty.
- **Outline**: sampled at the **on-screen size** of the section
  (`ImageCanvas.image_to_screen_scale()` → image px per screen px), so the
  region-boundary lines are ~1 *screen* pixel wide regardless of the
  section's pixel dimensions or how much of the frame the brain fills. This
  matches VisuAlign, which traces edges in screen space. Sampling at a fixed
  image-proportional cap and stretching (as the filled modes do) instead
  makes line width scale with image dimensions — the bug this replaced.

Because the outline is tied to *display* resolution, it is re-rendered when
the view zooms/pans: `ImageCanvas` emits `view_range_changed`, and the panel
re-samples on a short debounce (`_OUTLINE_REFRESH_MS`). Past the
`_OUTLINE_MAX_SIDE` cap the line simply thickens on deep zoom-in (as
VisuAlign's does past native scale) rather than sampling the atlas ever
finer.
