# Automatic control points (elastix)

Implementation:

- `src/verso/engine/elastix.py` — registration, `register_section`, the worker's parent side
- `src/verso/engine/registration_images.py` — registration grid, atlas slicing, channel choice, CLAHE, region map
- `src/verso/engine/auto_points.py` — anchor-line points, inversion of the transform, the point filter
- `src/verso/engine/_elastix_worker.py` — persistent child process
- `src/verso/engine/model/elastix.py` — `ElastixParams`, stored per project
- `src/verso/gui/dialogs/elastix_params.py` — parameter dialog
- `src/verso/gui/controllers/job_controller.py` (`auto_generate_warp_cps`, status text) and
  `src/verso/gui/views/warp_view.py` (dragging, applying the points) — the interactive behaviour

## Pipeline

1. **Host side** (`prepare_registration_inputs`, worker thread): load the working
   image and mask; slice the atlas reference **and annotation** directly on the
   registration grid (`slice_registration_atlas`). The grid has a fixed pixel size
   (`registration_um`, 13.5 µm), so cost and stiffness do not depend on the
   project's working resolution. It never upsamples, except to keep each side
   at least `_MIN_REGISTRATION_SIDE` (16) pixels. Pixel `i` samples the plane
   at `(i + offset)/n`, `offset = (1 - n/N)/2`: the centre of the block of
   VisuAlign-style (`j/N`) working pixels it replaces (no offset on a side the
   minimum made finer than the image).
2. **Child process** (`register_section`):
   - empty tissue mask → not registered (`RegistrationInfo.skipped`); the GUI
     then leaves the section's control points as they are;
   - channel: `select_registration_channel` — a channel named like a nuclear stain
     (DAPI, Hoechst, DRAQ5, …) unless blank; otherwise the channel whose
     structure best matches the template; `"mean"`, an index or a name override it;
   - CLAHE (`contrast="clahe"`) on section and template;
   - similarity `"atlas+labels"`: one elastix run with **two** Mattes-MI terms —
     section vs atlas template, and section vs the *region map* (the annotation
     painted with the section's own median intensity per region, estimated on the
     affine plane). The second term adapts to any stain and its edges are the
     region borders users align to;
   - B-spline `grid_spacing_um` (1300 µm), `n_resolutions` × `max_iterations`
     (2 × 75) with `MaximumStepLength` 2, no result image; the tissue mask dilated
     by `mask_dilation_register_um` gates the metric;
   - manual control points add a `CorrespondingPointsEuclideanDistanceMetric`
     term (see *Manual + automatic points* below). With several image pairs
     elastix maps metric *k* to image pair *k* and wants one
     sampler/interpolator/pyramid per metric, so the first pair is repeated for
     the points term;
   - if a run with the region map fails inside elastix, retry with the template
     only (`RegistrationInfo.fell_back`).
3. **Control points**: curated anchor-line crossings (`anchor_source_points`)
   inside the mask dilated by `mask_dilation_cp_um`. The transform maps section →
   atlas; it is evaluated analytically at the points (`_BSplineDisplacement`, no
   transformix) and inverted by fixed-point iteration (`d = s - u(d)`).
   `filter_auto_points` then drops candidates (rules below). `register_section`
   returns an `AutoCPResult`: the points and a `RegistrationInfo` (grid size,
   channel, similarity used, timings, `DroppedPoints` counts).

The elastix optimizer segfaults inside a host worker thread and under pytest's
output capture, so it runs in a warm child process (`ElastixWorker`); the tests
replace `_register` by a known deformation, and `tests/engine/test_elastix_native.py`
runs the real library in a subprocess (marked `slow`: `uv run pytest -m slow`).

## Parameters (`ElastixParams`)

All lengths are in µm, except `max_step`.

| Field | Default | Meaning |
|---|---|---|
| `similarity` | `atlas+labels` | `atlas` = template only, `labels` = region map only (fewest failures, slightly less accurate) |
| `labels_weight` | 1.0 | weight of the region-map term |
| `contrast` | `clahe` | `none` disables CLAHE |
| `registration_channel` | `auto` | `auto`, `mean`, index or channel name |
| `registration_um` | 13.5 | registration pixel size |
| `grid_spacing_um` | 1300 | B-spline spacing |
| `n_resolutions` / `max_iterations` | 2 / 75 | pyramid levels / iterations per level |
| `max_step` | 2.0 | elastix `MaximumStepLength`, in working-resolution pixels |
| `n_samples` | 2048 | MI samples per iteration |
| `mask_dilation_register_um` / `mask_dilation_cp_um` | 675 / 1080 | metric gate / point gate |
| `manual_points_weight` | 0.5 | pull toward manual points relative to the image terms; 0 = exclusion only |
| `exclusion_radius_um` | 500 | no automatic point this close to a manual one |
| `fold_guard` | on | remove automatic points that fold the warp mesh |

## Manual + automatic points (interactive workflow)

The user can place a few manual points, run the automatic registration, adjust
or delete some of the results and run it again, any number of times.

- **Manual points are ground truth.** `auto=False` points are never moved,
  removed or returned by the engine. Dragging an automatic point makes it manual
  (Warp view), so later runs keep it; undoing the drag makes it automatic again.
- **Deleting an automatic point just removes it.** A later run may place it
  again; to correct a point, drag it. Remembering deletions was tried and
  dropped as not worth the extra state (≤ 1 µm in the benchmark).
- **Re-running replaces only automatic points**
  (`WarpView.apply_auto_control_points`), as one undo step. A single-section run
  uses the live, possibly unsaved control points and slice mask. It is refused,
  with a message pointing to the Align view, when the section's *alignment
  plane* has unsaved edits, because registration runs on the saved plane.
- **In elastix** the manual points enter with `UseRelativeWeights`: elastix
  rescales the points term's gradient to `manual_points_weight` (0.5) times the
  image terms'. Absolute weights depend on the working resolution, because the
  points term is measured in working pixels and the image terms are not: a fixed
  weight of 0.01 was as good as 0.5-relative on thumbnails but 2.4 µm [1.6, 3.3]
  worse at 2×. Without manual points the image terms keep absolute weights
  (`1`, `labels_weight`). `manual_points_weight = 0` keeps the points out of
  elastix, so the rest of the section never changes between runs, at a cost of
  4–7 µm in accuracy.
- **After registration** `filter_auto_points` drops candidates, counted in
  `DroppedPoints`:
  1. `left_image` — the destination is outside the image, or the inversion did
     not converge;
  2. `too_far` — moved more than 1.5 mm (`MAX_DISPLACEMENT_UM`);
  3. `same_crossing` — on the same anchor crossing as a manual point, i.e. an
     automatic point the user dragged (within 10 µm);
  4. `excluded` — within `exclusion_radius_um` of a manual point in the section;
  5. `fold` — on folded triangles of the final Delaunay mesh (`fold_guard`,
     `folded_triangles` in `engine/warping.py`), one at a time, most-involved
     first. When the manual points fold among themselves, every folded
     triangle with a manual vertex is left alone.

  The manual points are written to elastix with four decimals, like the
  benchmark: the optimisation amplifies any difference in them (a change in the
  sixth decimal moves the result by about a pixel).

  The status bar shows the counts after a run (not `same_crossing`: that point
  is still there, as the manual one).

## Benchmark behind the defaults

Ground truth: 322 VisuAlign-aligned sections from 8 brains (DAPI-like
thumbnails, ~13.5 µm/px, manual markers). Tuned on 5 brains (211 sections),
evaluated once on 3 held-out brains (111 sections). Errors in 3D atlas µm:
*dense* = tissue-grid points vs the interpolated manual warp; *landmark* = at
the manual markers. "Worse by >25 µm" = sections whose dense error exceeds the
affine-only error by 25 µm. "Old" is the pixel-based, template-only pipeline
this one replaced.

| Held-out (111 sections) | Old | New | Paired difference (95 % CI) |
|---|---|---|---|
| Dense error, thumbnail res | 88.8 µm | 79.9 µm | −8.9 (−12.9, −4.7) |
| Landmark error, thumbnail res | 102.5 µm | 95.0 µm | −7.5 (−10.7, −4.1) |
| Dense error, 2× res | 85.9 µm | 82.2 µm | −3.7 (−6.3, −1.3) |
| Worse by >25 µm (1× / 2×) | 10.8 % / 1.8 % | 1.8 % / 0 % | |
| Time per section, 1 thread (1× / 2×) | 4.8 s / 11.3 s | 3.1 s / 3.1 s | |

The empty-mask rule was added after the held-out run (6 sections of one brain
have empty masks); the table includes it.

Under 9 simulated stains/acquisition problems (inverted, gamma, non-monotonic
LUT, illumination bias, noise, debris, sparse marker, blur, torn tissue) dense
error improves by 5.9–12.3 µm (all CIs exclude 0) and ≤ 2.7 % of sections end
>25 µm worse (old: 9.9–14.4 %). **Known weakness:** with a poor affine start
(in-plane jitter up to 150 µm / 4° / 5 %), dense error is 7.0 µm worse than the
old pipeline (CI 2.2–12.0); the region map is estimated on the affine plane. A
similarity pre-stage helped under jitter in exploration but hurt well-aligned
sections, so it was not implemented.

Why the region map: started *at* the manual alignment, elastix with the template
alone drifts 66 µm (mean) away from it — the DAPI-vs-template mutual-information
optimum disagrees with how users align — versus 42 µm with the region map.

### Manual points (simulated user)

Manual points are exact VisuAlign markers; each case scores the error at the
markers the simulated user never placed. On 211 development sections, averaged
over all rounds after a user edit, compared with the old behaviour (absolute
weight 1, drags lost on rerun, no exclusion): error at unplaced markers
−44.3 µm [−48.0, −40.7]; over the tissue −28.1 µm [−31.4, −24.9]. The old
behaviour made the automatic points *worse* when manual points were added
(88 → 129 µm); the default now gives 88 → 82 → 72 µm. Rerunning moves the warp
16–33 µm more than 2 mm away from the edits, the price of using the points
globally; with exclusion only (`manual_points_weight = 0`) it moves < 1.1 µm.

Did not help (71-section screen, 28 variants): absolute weights ≥ 0.03;
per-resolution weight schedules; `TransformBendingEnergyPenalty`; warm-starting
reruns from the previous transform; points-driven affine, similarity or
thin-plate-spline pre-stages (+33 to +82 µm). The exclusion radius barely
changes accuracy once elastix uses the points (0 → 500 µm: +0.3 µm); it
prevents crowding and, with the fold guard, folds.

The benchmark harness, per-section results and exploration reports live outside
the repo (`verso_optimization/`).
