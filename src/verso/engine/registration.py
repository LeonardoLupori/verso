"""High-level pixel <-> atlas mapping façade for a VERSO project.

:class:`VersoRegistration` packages the engine's coordinate math into one object
that converts any pixel of an original section image into an Allen CCFv3 atlas
voxel (and back), reading only the native ``project-verso.json`` — which is
self-contained for coordinate work since it stores per-section pixel dimensions
and atlas resolution/shape.

The heavy lifting is delegated to the low-level primitives in
:mod:`verso.engine.anchoring` (affine anchoring math) and
:mod:`verso.engine.warping` (piecewise-affine Delaunay warp); this module only
composes them and applies the per-section preprocessing flips.

Coordinate conventions
----------------------
- Image points default to **full-resolution original pixels** (``space="full"``),
  i.e. pixels of the un-flipped image on disk. ``space="working"`` uses
  working-resolution (thumbnail) pixels instead.
- Preprocessing flips are applied internally: control points, masks and the
  anchoring all live in *displayed* (flipped) section space, while the image on
  disk is un-flipped, so an on-disk pixel is mirrored by the section's flips
  before the transform (and un-mirrored on the way back).
- Atlas output defaults to **voxels** (``units="voxel"``); ``"um"`` scales by the
  atlas ``resolution_um`` and ``"mm"`` by ``resolution_um / 1000``.
- Atlas coordinates are BrainGlobe's: voxel ``j`` covers ``[j, j + 1)`` on every
  axis. They are returned in (LR, AP, DV) order, so for a point ``p`` in microns
  ``bg.structure_from_coords(p[[1, 2, 0]], microns=True)`` names the voxel VERSO
  sampled.

This module is pure Python — no PyQt/pyqtgraph — per the engine/GUI split.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verso.engine.anchoring import anchoring_to_vectors, project_onto_plane
from verso.engine.atlas import AtlasVolume, boundary_mask
from verso.engine.frames import (
    flip_pixel_indices,
    flip_points,
    original_to_working,
    working_to_original,
)
from verso.engine.model.project import Project, Section
from verso.engine.warping import (
    warp_points_atlas_to_section,
    warp_points_section_to_atlas,
)

_SPACES = ("full", "working")
_UNITS = ("voxel", "um", "mm")
_KINDS = ("annotation", "template", "boundary", "hemisphere")

# Row-chunk size (in output pixels) used when resampling a whole atlas volume
# onto a section's own pixel grid, so full-resolution images (which can be
# tens of thousands of pixels per side) don't require an all-at-once
# (H*W, 2)-shaped buffer for the warp lookup.
_IMAGE_TO_ATLAS_CHUNK_PIXELS = 500_000

# Row chunks mapped at the same time. Each one holds about 100 MB of
# temporary arrays at the chunk size above, so the count is kept small.
_IMAGE_TO_ATLAS_WORKERS = min(4, os.cpu_count() or 1)


@dataclass(frozen=True)
class _SectionSnapshot:
    """Per-section numeric state needed for coordinate math, resolved once."""

    id: str
    original_path: str
    work_w: int
    work_h: int
    full_w: int
    full_h: int
    o: np.ndarray  # (3,) anchoring origin, atlas voxels
    u: np.ndarray  # (3,) anchoring right vector
    v: np.ndarray  # (3,) anchoring down vector
    src_px: np.ndarray  # (N, 2) control-point atlas positions, working-res px
    dst_px: np.ndarray  # (N, 2) control-point section positions, working-res px
    flip_h: bool
    flip_v: bool
    aligned: bool  # the section has a saved, valid alignment


@dataclass
class AtlasToImageResult:
    """Result of :meth:`VersoRegistration.coord_atlas_to_image`, arrays aligned by row.

    Attributes:
        section_id: (N,) object array of the matched section id, ``""`` where no
            section footprint covers the voxel.
        xy: (N, 2) float array of image pixels on the matched section (in the
            requested ``space``); ``nan`` where uncovered.
        distance: (N,) float array of off-plane perpendicular distance in the
            requested ``units``; ``inf`` where uncovered.
        valid: (N,) bool array — inside a section footprint and, when
            ``max_distance`` is given, within it.
    """

    section_id: np.ndarray
    xy: np.ndarray
    distance: np.ndarray
    valid: np.ndarray


class VersoRegistration:
    """Convert pixels to Allen CCFv3 atlas coordinates for a VERSO project.

    Construct from the native project file::

        r = VersoRegistration("my_experiment/project-verso.json")
        xyz = r.coord_image_to_atlas("s001", [[1200, 3400], [1500, 3600]])
        res = r.coord_atlas_to_image(xyz)
        labels = r.image_to_atlas("s001", kind="annotation")  # (H, W) int32, full-res

    A slice is addressed by :attr:`Section.id`, or by the original image's file
    stem or basename.
    """

    def __init__(self, path: str | Path) -> None:
        """Load a project from its native JSON and build the coordinate snapshot.


        Args:
            path: Path to a ``project-verso.json`` file.
        """
        project = Project.load(Path(path))
        self._init_from_project(project)

    @classmethod
    def from_project(cls, project: Project) -> VersoRegistration:
        """Build a registration from an in-memory, fully-populated project.

        Args:
            project: A project whose section dimensions and atlas metadata are
                already populated.

        Returns:
            A ready-to-use :class:`VersoRegistration`.
        """
        self = object.__new__(cls)
        self._init_from_project(project)
        return self

    # -- construction ------------------------------------------------------

    def _init_from_project(self, project: Project) -> None:
        atlas = project.atlas
        if atlas.resolution_um <= 0 or any(d <= 0 for d in atlas.shape):
            raise ValueError(
                "Project atlas metadata is incomplete (resolution_um / shape); "
                "the project file is not self-contained for coordinate math."
            )
        self._resolution_um = float(atlas.resolution_um)
        self._atlas_shape = tuple(int(d) for d in atlas.shape)
        self._atlas_name = atlas.name
        self._atlas_volume: AtlasVolume | None = None

        self._snapshots: dict[str, _SectionSnapshot] = {}
        self._ids: list[str] = []
        for section in project.sections:
            snap = self._build_snapshot(section)
            self._snapshots[snap.id] = snap
            self._ids.append(snap.id)

    @staticmethod
    def _build_snapshot(section: Section) -> _SectionSnapshot:
        work_w, work_h = section.resolution_thumbnail_wh
        full_w, full_h = section.resolution_original_wh
        if min(work_w, work_h, full_w, full_h) <= 0:
            raise ValueError(
                f"Section {section.id!r} has unpopulated pixel dimensions; the "
                f"project file is not self-contained for coordinate math."
            )
        # Only a saved alignment is used; proposals and unsaved edits are not.
        plane = section.alignment.registered_anchoring
        o, u, v = anchoring_to_vectors(plane if plane is not None else [0.0] * 9)
        cps = section.warp.control_points
        if cps:
            src_px = np.array([[cp.src_x, cp.src_y] for cp in cps], dtype=np.float64)
            dst_px = np.array([[cp.dst_x, cp.dst_y] for cp in cps], dtype=np.float64)
        else:
            src_px = np.empty((0, 2), dtype=np.float64)
            dst_px = np.empty((0, 2), dtype=np.float64)
        aligned = plane is not None
        return _SectionSnapshot(
            id=section.id,
            original_path=section.original_path,
            work_w=int(work_w),
            work_h=int(work_h),
            full_w=int(full_w),
            full_h=int(full_h),
            o=o,
            u=u,
            v=v,
            src_px=src_px,
            dst_px=dst_px,
            flip_h=bool(section.preprocessing.flip_horizontal),
            flip_v=bool(section.preprocessing.flip_vertical),
            aligned=aligned,
        )

    # -- container protocol ------------------------------------------------

    def ids(self) -> list[str]:
        """Return the section ids in project order."""
        return list(self._ids)

    def __contains__(self, key: object) -> bool:
        try:
            self._resolve_slice(str(key))
        except (KeyError, ValueError):
            return False
        return True

    def __len__(self) -> int:
        return len(self._ids)

    # -- slice resolution --------------------------------------------------

    def _resolve_slice(self, key: str) -> str:
        """Resolve a slice key (id, file stem, or basename) to a section id."""
        key = str(key)
        if key in self._snapshots:
            return key
        by_stem = [s.id for s in self._snapshots.values() if Path(s.original_path).stem == key]
        by_name = [s.id for s in self._snapshots.values() if Path(s.original_path).name == key]
        matches = by_stem or by_name
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"No section matches {key!r}. Available ids: {self._ids}")
        raise KeyError(f"Slice {key!r} is ambiguous; candidate ids: {matches}")

    # -- forward: image -> atlas ------------------------------------------

    def coord_image_to_atlas(
        self,
        slice: str,
        xy: np.ndarray | list,
        *,
        space: str = "full",
        units: str = "voxel",
        return_valid: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Map image pixels on ``slice`` to atlas coordinates.

        Args:
            slice: Section id, original-image file stem, or basename.
            xy: A single ``(2,)`` point or an ``(N, 2)`` array of image pixels.
            space: ``"full"`` (original full-resolution pixels, default) or
                ``"working"`` (working/thumbnail-resolution pixels).
            units: ``"voxel"`` (default), ``"um"`` or ``"mm"``.
            return_valid: If True, also return an ``(N,)`` boolean mask that is
                True where the pixel falls within the section frame.

        Returns:
            An ``(N, 3)`` array of atlas coordinates, or ``(coords, inside)``
            when ``return_valid`` is True.
        """
        if space not in _SPACES:
            raise ValueError(f"space must be one of {_SPACES}, got {space!r}")
        if units not in _UNITS:
            raise ValueError(f"units must be one of {_UNITS}, got {units!r}")
        snap = self._snapshots[self._resolve_slice(slice)]
        if not snap.aligned:
            raise ValueError(f"Section {snap.id!r} has no saved alignment; cannot map pixels.")

        pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        st = self._image_px_to_st(snap, pts, space)
        # Not clipped: points the warp moves past the frame edge extrapolate,
        # as they do without control points (#88).
        uv = warp_points_section_to_atlas(st, snap.src_px, snap.dst_px, snap.work_w, snap.work_h)

        voxel = self._st_to_voxel(snap, uv)
        coords = self._to_units(voxel, units)
        if return_valid:
            s, t = st[:, 0], st[:, 1]
            inside = (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
            return coords, inside
        return coords

    # -- reverse: atlas -> image ------------------------------------------

    def coord_atlas_to_image(
        self,
        xyz: np.ndarray | list,
        *,
        space: str = "full",
        units: str = "voxel",
        max_distance: float | None = None,
    ) -> AtlasToImageResult:
        """Back-project atlas voxels to image pixels via nearest-section search.

        Sections sparsely sample the atlas, so a voxel usually lies *between*
        planes. Each voxel is matched to the nearest section whose footprint
        covers it; the matched section id is an output.

        Args:
            xyz: A single ``(3,)`` point or an ``(N, 3)`` array of atlas voxel
                coordinates.
            space: Image space of the returned pixels — ``"full"`` (default) or
                ``"working"``.
            units: Units for the reported ``distance`` (and ``max_distance``):
                ``"voxel"`` (default), ``"um"`` or ``"mm"``.
            max_distance: If given, voxels farther than this (in ``units``) from
                the matched plane are marked invalid.

        Returns:
            An :class:`AtlasToImageResult` with per-voxel arrays.
        """
        if space not in _SPACES:
            raise ValueError(f"space must be one of {_SPACES}, got {space!r}")
        if units not in _UNITS:
            raise ValueError(f"units must be one of {_UNITS}, got {units!r}")

        pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        best_dist = np.full(n, np.inf)
        section_id = np.full(n, "", dtype=object)
        xy = np.full((n, 2), np.nan, dtype=np.float64)

        for snap in self._snapshots.values():
            if not snap.aligned:
                continue
            normal = np.cross(snap.u, snap.v)
            norm = np.linalg.norm(normal)
            if norm == 0.0:
                continue
            normal = normal / norm

            rel = pts - snap.o[None, :]
            dist = np.abs(rel @ normal)  # perpendicular distance, voxels

            # Affine inverse onto the section plane -> atlas-overlay (u, v).
            uv = project_onto_plane(pts, snap.o, snap.u, snap.v)  # (N, 2)
            inside = (uv[:, 0] >= 0.0) & (uv[:, 0] <= 1.0) & (uv[:, 1] >= 0.0) & (uv[:, 1] <= 1.0)

            better = inside & (dist < best_dist)
            if not np.any(better):
                continue

            st = warp_points_atlas_to_section(
                uv[better], snap.src_px, snap.dst_px, snap.work_w, snap.work_h
            )
            px, py = self._st_to_image_px(snap, st, space)

            best_dist[better] = dist[better]
            section_id[better] = snap.id
            xy[better, 0] = px
            xy[better, 1] = py

        covered = np.isfinite(best_dist)
        distance = self._to_units(best_dist, units)
        valid = covered.copy()
        if max_distance is not None:
            valid &= distance <= max_distance
        return AtlasToImageResult(section_id=section_id, xy=xy, distance=distance, valid=valid)

    # -- whole-image atlas resampling ---------------------------------------

    def _get_atlas_volume(self) -> AtlasVolume:
        """Lazily construct (and cache) the atlas volume this project references."""
        if self._atlas_volume is None:
            self._atlas_volume = AtlasVolume(self._atlas_name)
        return self._atlas_volume

    def image_to_atlas(
        self,
        slice: str,
        kind: str = "annotation",
        *,
        space: str = "full",
        return_valid: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Resample an atlas volume onto ``slice``'s own image pixel grid.

        Unlike :meth:`coord_image_to_atlas` (which maps individual pixel
        *coordinates*), this maps a whole image: for every pixel of the section
        image it looks up the corresponding atlas voxel — accounting for the
        section's affine anchoring, nonlinear (Delaunay) warp, and
        preprocessing flips — and samples the requested atlas volume there.
        The result is pixel-matched 1:1 to the section image, suitable for
        per-pixel quantification (as VisuAlign/PyNutil would produce).

        Args:
            slice: Section id, original-image file stem, or basename.
            kind: ``"annotation"`` (region-ID labels, default), ``"template"``
                (reference/Nissl grayscale intensity), ``"boundary"``
                (region-boundary edge mask), or ``"hemisphere"`` (per-pixel L/R
                hemisphere value, ``1``/``2`` in-brain, ``0`` out-of-atlas).

        Note:
            The ``"hemisphere"`` kind is an intentional Python-only extension used
            by per-hemisphere quantification; it has no MATLAB mirror in
            ``matlab/+verso/VersoRegistration.m`` because quantification (its only
            consumer) is not mirrored in MATLAB. See ``.claude/matlab-port.md``.
            space: ``"full"`` (original full-resolution pixels, default) or
                ``"working"`` (working/thumbnail-resolution pixels).
            return_valid: If True, also return an ``(H, W)`` boolean mask that
                is True where the pixel's atlas voxel lies inside the atlas
                volume.

        Returns:
            ``kind="annotation"``: ``(H, W)`` int32 region-ID array (``0`` for
            background/out-of-atlas pixels).
            ``kind="template"``: ``(H, W)`` uint8 grayscale array (``0``
            outside the atlas volume).
            ``kind="boundary"``: ``(H, W)`` bool edge mask.
            ``kind="hemisphere"``: ``(H, W)`` uint8 hemisphere map (``1``/``2``
            in-brain, ``0`` out-of-atlas).
            Or ``(array, in_bounds)`` when ``return_valid`` is True.
        """
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
        if space not in _SPACES:
            raise ValueError(f"space must be one of {_SPACES}, got {space!r}")
        snap = self._snapshots[self._resolve_slice(slice)]
        if not snap.aligned:
            raise ValueError(f"Section {snap.id!r} has no saved alignment; cannot map pixels.")

        sampled = "annotation" if kind == "boundary" else kind
        maps, in_bounds = self._atlas_maps(snap, (sampled,), space)
        result = boundary_mask(maps[sampled], in_bounds) if kind == "boundary" else maps[sampled]

        if return_valid:
            return result, in_bounds
        return result

    def _atlas_maps(
        self, snap: _SectionSnapshot, kinds: Sequence[str], space: str
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Sample several atlas volumes on a section's pixel grid in one pass.

        The warp and the pixel -> voxel mapping are the costly part and are the
        same for every volume, so they are computed once per row chunk and each
        requested volume is read from that one voxel grid. The chunks are
        independent and run on a thread pool (numpy and scipy release the GIL).

        Args:
            snap: The aligned section.
            kinds: Any of ``"annotation"``, ``"template"``, ``"hemisphere"``.
            space: ``"full"`` or ``"working"``.

        Returns:
            ``(maps, in_bounds)``: one ``(H, W)`` array per kind (as described in
            :meth:`image_to_atlas`) and the ``(H, W)`` bool mask of pixels whose
            voxel lies inside the atlas volume.
        """
        out_w, out_h = (snap.full_w, snap.full_h) if space == "full" else (snap.work_w, snap.work_h)
        atlas = self._get_atlas_volume()
        dtypes = {"annotation": np.int32, "template": np.uint8, "hemisphere": np.uint8}
        maps = {kind: np.zeros((out_h, out_w), dtype=dtypes[kind]) for kind in kinds}
        in_bounds = np.zeros((out_h, out_w), dtype=bool)

        # Pixel index -> normalized plane coord uses the ``i / N`` (pixel
        # left/top edge) convention — VisuAlign/QUINT's ``getInt32Slice`` — so
        # this per-pixel region map matches what VisuAlign/PyNutil reconstruct
        # from the exported anchoring, and matches VERSO's own display slice and
        # point-mapping (``_image_px_to_st`` also divides by ``work_w``). Not
        # ``(i + 0.5) / N``: pixel centers would bias every boundary half a pixel
        # off the downstream tools.
        #
        # Flips mirror pixel *indices* (on-disk pixel i is displayed pixel
        # N - 1 - i, as np.fliplr/flipud), and the i / N convention is then
        # applied in display space. Mirroring the coordinate (1 - i / N) instead
        # would sample each pixel's right/bottom edge: a one-pixel shift, with
        # the first column/row landing on s = 1.0, outside the atlas.
        cols = np.arange(out_w, dtype=np.float64)
        rows_per_chunk = max(1, _IMAGE_TO_ATLAS_CHUNK_PIXELS // out_w)

        def fill_rows(r0: int) -> None:
            """Fill rows ``r0`` to ``r0 + rows_per_chunk`` of every map."""
            r1 = min(out_h, r0 + rows_per_chunk)
            cc, rr = np.meshgrid(cols, np.arange(r0, r1, dtype=np.float64))  # (rows, out_w)
            idx = flip_pixel_indices(
                np.column_stack([cc.ravel(), rr.ravel()]), out_w, out_h, snap.flip_h, snap.flip_v
            )
            st = idx / np.array([out_w, out_h], dtype=np.float64)
            uv = warp_points_section_to_atlas(
                st, snap.src_px, snap.dst_px, snap.work_w, snap.work_h
            )
            voxel = self._st_to_voxel(snap, uv).reshape(r1 - r0, out_w, 3)

            for kind in kinds:
                if kind == "template":
                    chunk, inside = atlas.sample_reference_at(voxel)
                elif kind == "hemisphere":
                    chunk, inside = atlas.sample_hemispheres_at(voxel)
                else:
                    chunk, inside = atlas.sample_labels_at(voxel)
                    chunk = chunk.copy()
                    chunk[~inside] = 0
                maps[kind][r0:r1] = chunk
            in_bounds[r0:r1] = inside

        with ThreadPoolExecutor(max_workers=_IMAGE_TO_ATLAS_WORKERS) as pool:
            # list() waits for every chunk and re-raises an error from any of them.
            list(pool.map(fill_rows, range(0, out_h, rows_per_chunk)))
        return maps, in_bounds

    # -- coordinate plumbing -------------------------------------------------

    @staticmethod
    def _image_px_to_st(snap: _SectionSnapshot, pts: np.ndarray, space: str) -> np.ndarray:
        """Image pixels (full/working, on-disk orientation) -> normalized display st (N,2).

        Args:
            snap: Section snapshot providing working/full dimensions and flips.
            pts: ``(N, 2)`` array of image pixels in the requested ``space``.
            space: ``"full"`` (original full-resolution pixels) or ``"working"``
                (working/thumbnail-resolution pixels).

        Returns:
            An ``(N, 2)`` array of normalized display coordinates ``(s, t)``.
        """
        if space == "full":
            pts = original_to_working(pts, (snap.full_w, snap.full_h), (snap.work_w, snap.work_h))
        disp = flip_points(pts, snap.work_w, snap.work_h, snap.flip_h, snap.flip_v)
        return disp / np.array([snap.work_w, snap.work_h], dtype=np.float64)

    @staticmethod
    def _st_to_image_px(
        snap: _SectionSnapshot, st: np.ndarray, space: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalized display st -> image pixels (px, py) in the requested space.

        Args:
            snap: Section snapshot providing working/full dimensions and flips.
            st: ``(N, 2)`` array of normalized display coordinates ``(s, t)``.
            space: ``"full"`` (original full-resolution pixels) or ``"working"``
                (working/thumbnail-resolution pixels).

        Returns:
            A ``(px, py)`` tuple of ``(N,)`` arrays, image pixels in ``space``.
        """
        disp = st * np.array([snap.work_w, snap.work_h], dtype=np.float64)
        px = flip_points(disp, snap.work_w, snap.work_h, snap.flip_h, snap.flip_v)
        if space == "full":
            px = working_to_original(px, (snap.work_w, snap.work_h), (snap.full_w, snap.full_h))
        return px[:, 0], px[:, 1]

    @staticmethod
    def _st_to_voxel(snap: _SectionSnapshot, uv: np.ndarray) -> np.ndarray:
        """Normalized atlas-plane coords -> atlas voxel via the anchoring affine (N,3).

        Args:
            snap: Section snapshot providing the anchoring origin/right/down vectors.
            uv: ``(N, 2)`` array of normalized atlas-plane coordinates.

        Returns:
            An ``(N, 3)`` array of atlas voxel coordinates.
        """
        return snap.o[None, :] + uv[:, 0, None] * snap.u[None, :] + uv[:, 1, None] * snap.v[None, :]

    # -- units -------------------------------------------------------------

    def _to_units(self, voxel: np.ndarray, units: str) -> np.ndarray:
        if units == "voxel":
            return voxel
        if units == "um":
            return voxel * self._resolution_um
        return voxel * self._resolution_um / 1000.0  # "mm"
