# MATLAB Port Reference

## Why this exists

`engine/registration.py` (`VersoRegistration`) is VERSO's public entry point
for scripting/quantification users. Many of those users work in MATLAB, so
`matlab/+verso/VersoRegistration.m` is a native MATLAB port of its three
public operations:

- `coord_image_to_atlas` — pixel(s) on a section -> atlas voxel coordinate(s)
- `coord_atlas_to_image` — atlas voxel(s) -> nearest section pixel(s)
- `image_to_atlas` — resample a whole atlas volume (`annotation` /
  `template` / `boundary`) onto a section's own pixel grid

> **Intentional divergence — `image_to_atlas(kind="hemisphere")`.** The Python
> `image_to_atlas` gained a `"hemisphere"` kind (samples BrainGlobe's
> `hemispheres` volume through the same warp to produce a per-pixel L/R map). It
> is **not** mirrored in `VersoRegistration.m`: its only consumer is
> per-hemisphere quantification, and quantification is deliberately not ported to
> MATLAB (see `.claude/quantification.md` §7). This is the documented exception to
> the parity rule below — the three original kinds remain in strict parity.

The MATLAB class is a from-scratch reimplementation (no Python interop, no
`py.*` bridge) so it works on a machine with only base MATLAB installed (no
toolboxes). This doc records the facts that reimplementation depends
on, so future changes to `registration.py` can be ported correctly.

**Critical requirement:** whenever `registration.py`'s public API changes,
`matlab/+verso/VersoRegistration.m` must change with it in the same commit —
same method names, same calling semantics, same numeric results.

## Atlas data: brainglobe-atlasapi v3's cache, read and filled natively

VERSO's Python side gets the annotation/template volumes from
`brainglobe_atlasapi.BrainGlobeAtlas(atlas_name, check_latest=False)` (v3). The
MATLAB port cannot call that library, so it reads -- and when needed fills --
the **same on-disk cache** itself. Either language can download an atlas and
the other then uses it as is.

### Cache layout (v3)

v3 splits an atlas into separately versioned parts that atlases can share, all
under `{brainglobe_dir}/brainglobe-atlasapi/` (the cache of the default remote
`s3://brainglobe/atlas`):

```
brainglobe-atlasapi/
├── remote.txt                         "s3://brainglobe/atlas" (which remote this mirrors)
├── atlases/{atlas_name}/{X_Y}/manifest.json   resolution, shape, orientation,
│                                              symmetric + locations of the parts below
├── templates/{name}/{X_Y}/template.ome.zarr/              grayscale template (uint16)
├── annotation-sets/{name}/{X_Y}/
│   ├── annotations_compressed.ome.zarr/   region-ID volume (uint32) -- what VERSO reads
│   ├── annotations.ome.zarr/              one-hot region masks (not used by VERSO)
│   ├── hemispheres.ome.zarr/              asymmetric atlases only (not used by MATLAB)
│   └── annotations.precomputed/mesh/      meshes (not used by VERSO)
├── terminologies/{name}/{X_Y}/terminology.csv   region tree: annotation_value, color_hex_triplet, ...
└── coordinate-spaces/{name}/{X_Y}/              (not used by VERSO)
```

- `brainglobe_dir` defaults to `~/.brainglobe`; overridable via a
  `bg_config.conf` INI file (`[default_dirs] brainglobe_dir = ...`) under
  `$BRAINGLOBE_CONFIG_DIR` or `~/.config/brainglobe/`, or per call with the
  MATLAB constructor's `BrainglobeDir` option (like brainglobe's own
  `BrainGlobeAtlas(..., brainglobe_dir=)`; VERSO's Python `VersoRegistration`
  has no such option). The old `AtlasDir` option (a v2 atlas folder) now
  raises an error that points to `BrainglobeDir`.
- Several versions can be cached side by side; like Python, the port uses the
  **newest cached** version folder (compared as numeric tuples, `3_1` > `3_0`).
- Volumes are **OME-Zarr** (Zarr v3, OME-NGFF 0.5): chunked, **zstd**-compressed,
  with several resolution levels (`s0`, `s1`, ... -- e.g. the Allen template
  store holds 10/25/50/100 um and every Allen atlas shares it). The level used
  is the one whose `scale` coordinate transformation equals the manifest
  resolution in millimetres (Python's `core._determine_pyramid_level`).
- The store's axis order is `(z, y, x)` = `(AP, DV, LR)` for BrainGlobe's
  `asr` orientation, exactly Python's array order, so **no permute** is needed
  (the old v2 TIFF path needed one). A non-`asr` atlas raises a warning and is
  used as stored, as Python does.
- Region colours: `id = annotation_value`, colour = `color_hex_triplet`
  (left zero-padded to 6 hex digits), same as Python's
  `load_structures_from_csv` -> `AtlasVolume._color_dict`.

### Reading Zarr v3 / zstd without toolboxes

MATLAB has no built-in zstd decoder and no Zarr v3 reader (MathWorks' Zarr
add-on reads only Zarr v2 and needs Python), so the port carries its own, in
plain MATLAB -- no add-ons, Java or MEX:

- `zstdDecompress.m` -- Zstandard decoder (RFC 8878): raw/RLE/compressed
  blocks, Huffman literals, FSE sequences, repeat offsets, skippable and
  concatenated frames. No dictionaries; content checksums are skipped. For
  speed, backward bitstreams are expanded into a 32-bit window lookup with
  vector operations, and blocks of many short sequences are executed with
  cumsum + pointer doubling instead of a per-sequence loop.
- `readZarrArray.m` -- regular chunk grid, `default`/`v2` chunk keys, the
  `bytes` codec (either endianness) optionally followed by `zstd`, padded edge
  chunks, unwritten chunks = fill value. Anything else (sharding, transpose,
  other codecs) raises `verso:zarr:unsupported` rather than misreading.

Load times (first `image_to_atlas` in a session, data already cached): about
0.6 s for 100 um and 12-30 s for 25 um, almost all of it zstd decoding of the
template.

### Download when the atlas is not cached

`resolveAtlasManifest` -> `downloadBrainglobeAtlas` mirror
`BrainGlobeAtlas.download()` **file for file** (verified: an atlas downloaded
by MATLAB and by Python gives byte-identical caches), over anonymous HTTPS to
the public bucket (`https://brainglobe.s3.us-west-2.amazonaws.com/atlas/`;
folder listings via the S3 `ListObjectsV2` API, `s3ListKeys.m`):

1. Read the released version from `atlases/last_versions.conf` (`[atlases]`
   section, `{atlas_name} = X.Y`; the folder name is `X_Y`).
2. Fetch `atlases/{atlas_name}/{X_Y}/manifest.json`.
3. Fetch, each only if its local folder does not exist yet: the terminology
   and coordinate-space folders; every `.json` of `annotations_compressed.ome.zarr`
   and `annotations.ome.zarr`, plus `annotations.ome.zarr/annotation_values/`;
   for asymmetric atlases the `hemispheres.ome.zarr` `.json`s; the template's
   `.json`s; and those of any `additional_references`. Create the empty
   `annotations.precomputed/mesh/` folder.
4. On any failure, delete the manifest so the next run retries (Python does
   the same). Write `remote.txt` once the atlas is in the cache.

Volume **chunks** are not part of the download: like Python, a resolution
level's chunks are fetched the first time that level is read, and a level is
considered present when its `c/` folder exists. `fetchZarrLevel.m` downloads
into a temporary sibling folder renamed to `c/` only once complete -- Python
writes `c/` directly, so an interrupted Python download can leave a partial
level that both sides would then treat as complete.

Only the default BrainGlobe remote is supported (Python can also search other
configured remotes).

## Coordinate conventions (shared with the Python side)

These are unchanged from Python — see [quint-compat.md](quint-compat.md) and
[warping.md](warping.md) for the full derivations. Summary for the MATLAB
port:

- **Anchoring plane**: `atlas_voxel = o + s*u + t*v` for normalized section
  coordinates `(s, t) ∈ [0, 1]²`, where `anchoring = [ox,oy,oz,ux,uy,uz,vx,vy,vz]`
  (9-element vector, exactly as stored in `project-verso.json`).
- **Which sections are aligned**: only a section whose `alignment.status` is
  `"complete"` and whose saved `"anchoring"` spans a real plane (`u × v ≠ 0`).
  `loadProjectJson` treats anything else as unaligned — mirroring
  `Alignment.registered_anchoring` on the Python side (see
  [data-model.md](data-model.md#when-is-a-section-aligned)). The parity fixture
  case `only_complete_alignments` pins this.
- **Supported atlases**: `loadProjectJson` refuses a project whose atlas is not in
  `private/supportedAtlases.m`, as `Project.load` does (see
  [data-model.md](data-model.md#supported-atlases)). The parity fixture writes
  `SUPPORTED_ATLASES` into `parity.json` and `tParity` checks the MATLAB list
  against it. The test project files therefore name a real atlas
  (`allen_mouse_25um`): a test that calls `image_to_atlas` without
  `setAtlasVolumeForTesting` would download it instead of failing fast.
- **Voxel indexing convention** (`_sample_voxel_indices` in
  `engine/atlas.py`, `private/sampleVoxelIndices.m`): BrainGlobe's frame, so the
  voxel at a continuous coordinate is `floor` on every axis, 0-based. Add `1`
  only when turning it into a MATLAB array subscript.
- **Nonlinear warp** (`engine/warping.py`): piecewise-affine Delaunay warp,
  VisuAlign-compatible.
  - Control points are stored in **working-resolution pixels**
    (`ControlPoint.src_x/y`, `dst_x/y` in `project-verso.json`) and are
    normalized to `[0,1]²` internally (divided by `work_w`/`work_h` in
    `prepareWarp`); they then get **four invisible corner anchors** prepended
    before triangulating: `[-0.1,-0.1], [1.1,-0.1], [-0.1,1.1], [1.1,1.1]`
    (identity, src==dst).
  - Before triangulating, points are scaled by `[aspect, 1]` where
    `aspect = work_w / work_h` (the section's working-resolution aspect
    ratio) — Delaunay triangulation is invariant to uniform scaling but not
    to this anisotropic normalization, so this scale must be applied to
    reproduce VisuAlign's triangle topology exactly (see
    `warping.py::_mesh_points`).
  - `warp_points_section_to_atlas` triangulates on the **dst** (section)
    points and interpolates the **src** (atlas) coordinate; the reverse
    direction inverts it on the same triangles, each placed at its **src**
    corners, and where the warp folds returns the position nearest the query
    point (`_inverse_piecewise_affine` / `inverseBarycentricMap.m`: every
    triangle is tested; Python first splits the points into tiles, for speed,
    #116). Both fall back to identity when there are no control points, or when
    a query point falls outside the triangles. Nothing is clipped to `[0,1]`:
    near the frame edge the warp extrapolates, like the affine anchoring (#88).
  - **MATLAB equivalent**: `DT = delaunayTriangulation(scaledPoints);
    [triId, bary] = pointLocation(DT, scaledQueryPoints);` — `pointLocation`
    on a 2-D `delaunayTriangulation` returns barycentric coordinates
    directly as the second output (`NaN` row when `triId` is `NaN`, i.e.
    outside the hull), which replaces `scipy.spatial.Delaunay` +
    `tri.transform` in one call. No toolbox required (base MATLAB).
  - **Repeated points**: `delaunayTriangulation` drops a repeated point and
    numbers the remaining ones again; scipy keeps the input numbering and
    leaves the repeat out of every triangle. `barycentricMap.m` and
    `inverseBarycentricMap.m` therefore triangulate `unique(..., "rows", "stable")`
    and translate the triangles back to input rows (#154). Two control points on
    one position with *different* targets have no defined winner: MATLAB takes
    the first, qhull either.
- **Nearest-section search** (`coord_atlas_to_image`'s reverse direction):
  for each section, project the query voxel onto the section's plane via
  `pinv([u v])` (`anchoring.project_onto_plane`; MATLAB's `pinv` is
  equivalent to `numpy.linalg.pinv`), apply the inverse warp, and check that
  the result is on the section image: in `[0,1]²` with a tolerance of `1e-9`
  (`warping.py::inside_frame`), because a point on the image border comes back
  a rounding error outside it. Among the sections whose image contains the
  point, take the plane with the smallest perpendicular distance
  (`|dot(rel, normalize(cross(u,v)))|`). Testing before the warp would drop
  points the control points pull onto the image, and keep ones they push off
  it (#153).

## Cross-language numerical parity

The MATLAB port is kept in numerical lockstep with the Python engine by a
**golden-fixture contract** rather than by eye:

- `tests/engine/test_matlab_parity.py` (Python) runs the live engine over a fixed
  set of inputs and writes the outputs to `matlab/tests/fixtures/parity.json`
  (plus one project file per coord case under `fixtures/projects/`). In normal
  mode it re-derives those outputs and asserts they still equal the committed
  fixture, so any Python numeric change fails CI until the fixture is regenerated
  on purpose. This runs in the existing GitHub Actions job.
- `matlab/tests/tParity.m` (MATLAB) reads the *same* JSON, runs the MATLAB
  implementation over the identical inputs, and asserts equality within
  `AbsTol = 1e-9`. It runs in the `matlab` CI job, and locally with
  `runtests('matlab/tests')`.

JSON is the language-neutral boundary — MATLAB never runs Python. Transitively
`python == fixture` and `matlab == fixture` give `python == matlab`.

Coverage: both warp directions, `anchoringToVectors`, `sampleVoxelIndices`
(floor, including coordinates a few ulps below a voxel face, which both sides
snap to the integer), `sampleReferenceAt` (template
gray levels: float32 product, truncated), the public `coord_image_to_atlas` /
`coord_atlas_to_image` end-to-end, and whole-image `image_to_atlas` (all three
kinds, with and without control points, on a fake atlas stored in the fixture;
compared exactly, not within `AbsTol`). The private numeric primitives are
reached from the test via `Hidden, Static` `*ForTesting` forwarders on
`VersoRegistration` (same pattern as `setAtlasVolumeForTesting`) — they are not
public API. Flipped sections are not yet covered by the `image_to_atlas` cases.

The atlas-reading stack has its own golden fixtures, written by Python's
reference libraries and regenerated the same way (`UPDATE_PARITY_FIXTURES=1`):

| Python writer | MATLAB test | Checks |
|---|---|---|
| `test_matlab_zstd_fixtures.py` -> `fixtures/zstd/` | `tZstd.m` | zstd frames from the reference library decode byte for byte (payloads come from deterministic generators implemented in both languages) |
| `test_matlab_zarr_fixtures.py` -> `fixtures/zarr/` | `tZarr.m` | small Zarr v3 stores written by `zarr` read back exactly |
| `test_matlab_atlas_fixture.py` -> `fixtures/brainglobe/` | `tAtlasLoading.m` | a tiny fake v3 atlas cache, which the real `brainglobe_atlasapi` loads offline, loads with the same volumes and colours |

These fixtures are binary and must not get line-ending conversion
(`.gitattributes`).

**Workflow after an intentional numeric change** (either language):

```bash
UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_parity.py  # regenerate
runtests('matlab/tests')                                                   # confirm MATLAB
# commit matlab/tests/fixtures/ together with the code change
```

## File layout

```
matlab/
├── +verso/
│   ├── VersoRegistration.m      public API (classdef, handle)
│   │                            + Hidden Static *ForTesting forwarders (warp, anchoring,
│   │                              voxel indices, zstd, Zarr, atlas loading)
│   └── private/                  helpers, package-internal only
│       ├── loadProjectJson.m
│       ├── asCellOfStructs.m            jsondecode'd arrays -> cell of structs
│       ├── supportedAtlases.m           the supported atlases (checked by tParity)
│       ├── anchoringToVectors.m
│       ├── warpPointsSectionToAtlas.m   thin wrapper over barycentricMap
│       ├── warpPointsAtlasToSection.m   thin wrapper over inverseBarycentricMap
│       ├── prepareWarp.m                shared normalise + [aspect,1] scale
│       ├── withCorners.m                prepend the four corner anchors
│       ├── barycentricMap.m             triangulate + interpolate (section -> atlas)
│       ├── inverseBarycentricMap.m      its inverse on the same triangles
│       ├── sampleVoxelIndices.m
│       ├── sampleLabelsAt.m             mirror of AtlasVolume.sample_labels_at
│       ├── sampleReferenceAt.m          mirror of AtlasVolume.sample_reference_at
│       ├── npAllClose.m                 numpy.allclose with its default tolerances
│       ├── boundaryMask.m
│       ├── resolveAtlasManifest.m       find the cached v3 atlas (or download it)
│       ├── downloadBrainglobeAtlas.m    mirror of BrainGlobeAtlas.download()
│       ├── fetchZarrLevel.m             fetch one resolution level's chunks
│       ├── brainglobeRemote.m           remote URLs / cache folder name
│       ├── s3ListKeys.m                 S3 folder listing over HTTPS
│       ├── s3Download.m                 one-file download (atomic rename)
│       ├── loadAtlasVolume.m            manifest -> volumes + colour table
│       ├── readZarrArray.m              Zarr v3 reader
│       └── zstdDecompress.m             zstd decoder
├── tests/
│   ├── tVersoRegistration.m      matlab.unittest, offline (fake in-memory atlas)
│   ├── tParity.m                 cross-language parity vs the Python golden fixture
│   ├── tZstd.m, tZarr.m, tAtlasLoading.m   atlas-reading stack (see above)
│   └── fixtures/                 parity.json, projects/, zstd/, zarr/, brainglobe/
│                                 (all generated by Python)
└── README.md
```

`+verso` is a MATLAB package folder, so usage is:

```matlab
r = verso.VersoRegistration("my_experiment/project-verso.json");
xyz = r.coord_image_to_atlas("s001", [[1200, 3400]; [1500, 3600]]);
res = r.coord_atlas_to_image(xyz);
labels = r.image_to_atlas("s001", "Kind", "annotation");
```

Requires base MATLAB only (no toolboxes) and, to download an atlas that is not
cached yet, internet access.
