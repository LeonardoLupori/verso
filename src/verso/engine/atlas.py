"""Atlas volume loading, slicing, and color mapping via brainglobe-atlasapi.

Coordinate mapping (anchoring voxel order → brainglobe Allen Mouse 25µm):
  anchoring order (x=LR, y=AP, z=DV)  →  annotation[ceil(y), ceil(z), floor(x)]
  Voxel selection matches VisuAlign/QUINT (floor in anchoring order); see
  ``_sample_voxel_indices`` for why AP/DV use ceil and LR uses floor.
  The annotation volume has shape (AP=528, DV=320, LR=456) for allen_mouse_25um.
"""

from __future__ import annotations

import logging

import numpy as np

from verso.engine.anchoring import make_atlas_sample_grid

_log = logging.getLogger(__name__)


# Coordinates this close to an integer are treated as exactly on that voxel
# boundary (1e-9 voxel is 1e-5 um even at 10 um), see _sample_voxel_indices.
_VOXEL_SNAP_TOL = 1e-9


def _snap_to_integer(c: np.ndarray) -> np.ndarray:
    """Return C with values within ``_VOXEL_SNAP_TOL`` of an integer set to it."""
    c = np.asarray(c, dtype=np.float64)
    r = np.rint(c)
    return np.where(np.abs(c - r) <= _VOXEL_SNAP_TOL, r, c)


def _sample_voxel_indices(
    lr_c: np.ndarray, ap_c: np.ndarray, dv_c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel indices matching VisuAlign/QUINT (and PyNutil) sampling exactly.

    VisuAlign's ``getInt32Slice`` truncates (``floor``) the voxel coordinate in
    anchoring axis order.  AP and DV are array-reversed there relative to
    BrainGlobe (see ``quint_io._to_quicknii_convention``), so flooring a
    reversed axis is equivalent to taking the **ceil** of the BrainGlobe
    coordinate::

        ann_ap = (ap_max - 1) - floor((ap_max - 1) - ap_bg) = ceil(ap_bg)

    LR is shared (not reversed), so it **floors** directly.  Sampling this way
    makes the atlas labels the user aligns against in VERSO identical (verified
    100% on the stock ABA cutlas) to what VisuAlign/PyNutil quantify, instead of
    the ~0.5-voxel boundary offset a plain ``round`` introduces.

    A coordinate that is mathematically on a voxel boundary (an integer) often
    arrives a few ulps off it after the warp's arithmetic, on either side, so
    ``floor``/``ceil`` would pick a neighbouring voxel at random -- and
    differently from the MATLAB port, whose arithmetic differs. Coordinates
    within ``_VOXEL_SNAP_TOL`` of an integer are therefore snapped to it first
    (``sampleVoxelIndices.m`` does the same).

    Returns the ``(lr, ap, dv)`` index arrays (still float; caller bounds-checks
    and casts).
    """
    return (
        np.floor(_snap_to_integer(lr_c)),
        np.ceil(_snap_to_integer(ap_c)),
        np.ceil(_snap_to_integer(dv_c)),
    )


def boundary_mask(labels: np.ndarray, in_bounds: np.ndarray) -> np.ndarray:
    """Bool edge mask between differing labels, keeping brain-adjacent edges only.

    A 1-pixel edge is marked where two neighbouring pixels carry different
    labels and at least one of them is annotated brain (``label > 0`` and
    in-bounds), so the empty-background frame is not outlined.

    Args:
        labels: (H, W) integer region-ID map.
        in_bounds: (H, W) bool — True where the corresponding voxel is inside
            the atlas volume.

    Returns:
        (H, W) bool array.
    """
    brain = (labels > 0) & in_bounds
    edges = np.zeros(labels.shape, dtype=bool)

    # Horizontal edges (between col i and i+1) — mark left pixel only (1px)
    diff_h = labels[:, :-1] != labels[:, 1:]
    edges[:, :-1] |= diff_h & (brain[:, :-1] | brain[:, 1:])

    # Vertical edges (between row i and i+1) — mark top pixel only (1px)
    diff_v = labels[:-1, :] != labels[1:, :]
    edges[:-1, :] |= diff_v & (brain[:-1, :] | brain[1:, :])

    return edges


# Anatomical words shown at the four canvas edges, keyed by interpolation axis.
# Convention (canvas shows row 0 at top, ``plot.invertY(True)``):
#   AP (coronal):  ML horizontal, DV vertical
#   ML (sagittal): AP horizontal, DV vertical  — Anterior on the left
#   DV (horizontal): ML horizontal, AP vertical — Anterior on top
_ORIENTATION_LABELS: dict[str, dict[str, str]] = {
    "AP": {"top": "Dorsal", "bottom": "Ventral", "left": "Left", "right": "Right"},
    "ML": {"top": "Dorsal", "bottom": "Ventral", "left": "Anterior", "right": "Posterior"},
    "DV": {"top": "Anterior", "bottom": "Posterior", "left": "Left", "right": "Right"},
}


def orientation_labels(interpolation_axis: str) -> dict[str, str]:
    """Anatomical edge labels for a slicing axis.

    Args:
        interpolation_axis: Project interpolation axis, one of ``"AP"`` (coronal),
            ``"ML"`` (sagittal), or ``"DV"`` (horizontal).

    Returns:
        Mapping with keys ``"top"``, ``"bottom"``, ``"left"``, ``"right"`` to the
        anatomical word displayed at that canvas edge.

    Raises:
        KeyError: If ``interpolation_axis`` is not a recognized axis name.
    """
    return dict(_ORIENTATION_LABELS[interpolation_axis])


def atlas_metadata(atlas_name: str) -> tuple[float, tuple[int, int, int]]:
    """Resolution and shape of a BrainGlobe atlas, without loading its volumes.

    BrainGlobe reads both from the atlas manifest. On first use this downloads
    only the manifest and metadata files (well under 1 MB); the volumes that
    :class:`AtlasVolume` loads are left alone, so this is the cheap way to make
    a project file self-contained.

    Args:
        atlas_name: BrainGlobe atlas name, e.g. ``"allen_mouse_25um"``.

    Returns:
        ``(resolution_um, shape)``: isotropic resolution in µm per voxel, and the
        volume shape in BrainGlobe's ``(AP, DV, LR)`` order.
    """
    from brainglobe_atlasapi import BrainGlobeAtlas

    atlas = BrainGlobeAtlas(atlas_name, check_latest=False)
    ap, dv, lr = (int(v) for v in atlas.shape)
    return float(atlas.resolution[0]), (ap, dv, lr)


class AtlasVolume:
    """Wraps a brainglobe atlas for 2D slicing and color mapping."""

    def __init__(self, atlas_name: str) -> None:
        from brainglobe_atlasapi import BrainGlobeAtlas

        # First use of an atlas downloads it (~40 MB for allen_mouse_25um) — can
        # take a while.
        _log.info("Loading atlas %r (downloads on first use)", atlas_name)
        self._bg = BrainGlobeAtlas(atlas_name, check_latest=False)
        self.atlas_name = atlas_name
        self.resolution_um: float = float(self._bg.resolution[0])
        self._annotation: np.ndarray = self._bg.annotation  # (AP, DV, LR)
        self._reference: np.ndarray = self._bg.template  # (AP, DV, LR)
        self._hemispheres: np.ndarray = self._bg.hemispheres  # (AP, DV, LR), 1=left 2=right
        self._left_val: int = int(getattr(self._bg, "left_hemisphere_value", 1))
        self._right_val: int = int(getattr(self._bg, "right_hemisphere_value", 2))
        ref_max = float(self._reference.max())
        self._reference_scale: float = 255.0 / ref_max if ref_max > 0 else 1.0
        self._color_dict: dict[int, tuple[int, int, int]] = self._build_color_dict()
        _log.info(
            "Atlas %r ready: shape=%s resolution=%.1fµm regions=%d",
            atlas_name,
            self._annotation.shape,
            self.resolution_um,
            len(self._color_dict) - 1,
        )

    def _build_color_dict(self) -> dict[int, tuple[int, int, int]]:
        d: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
        for label_id, info in self._bg.structures.items():
            rgb = info.get("rgb_triplet", [128, 128, 128])
            d[int(label_id)] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        return d

    # ------------------------------------------------------------------
    # Public slice methods

    def sample_labels_at(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample the annotation volume at arbitrary atlas voxel coordinates.

        Args:
            grid: (..., 3) array of atlas voxel (x=LR, y=AP, z=DV) coordinates,
                e.g. from :func:`make_atlas_sample_grid` or a warped per-pixel grid.

        Returns:
            labels:    same leading shape, int32 — annotation labels (in-bounds only)
            in_bounds: same leading shape, bool   — True where the voxel is inside the atlas volume
        """
        # Keep floats for bounds check — converting first can overflow int32 for extreme anchorings.
        # Use VisuAlign/QUINT-matching voxel selection (see _sample_voxel_indices).
        lr_f, ap_f, dv_f = _sample_voxel_indices(grid[..., 0], grid[..., 1], grid[..., 2])

        ap_max, dv_max, lr_max = self._annotation.shape
        in_bounds: np.ndarray = (
            (ap_f >= 0)
            & (ap_f < ap_max)
            & (dv_f >= 0)
            & (dv_f < dv_max)
            & (lr_f >= 0)
            & (lr_f < lr_max)
        )

        # Now safe to clip and cast — all values are within [0, dim-1]
        ap = np.clip(ap_f, 0, ap_max - 1).astype(np.int32)
        dv = np.clip(dv_f, 0, dv_max - 1).astype(np.int32)
        lr = np.clip(lr_f, 0, lr_max - 1).astype(np.int32)
        return self._annotation[ap, dv, lr], in_bounds

    def sample_hemispheres_at(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample the hemisphere volume at arbitrary atlas voxel coordinates.

        Uses the same VisuAlign/QUINT-matching voxel selection as
        :meth:`sample_labels_at`, so the per-pixel hemisphere map is aligned 1:1
        with the region-label map produced by the same warp.

        Args:
            grid: (..., 3) array of atlas voxel (x=LR, y=AP, z=DV) coordinates.

        Returns:
            hemi:      same leading shape, uint8 — brainglobe hemisphere value
                (``left_hemisphere_value`` / ``right_hemisphere_value``, typically
                ``1`` / ``2``); ``0`` where the voxel is outside the atlas volume.
            in_bounds: same leading shape, bool — True where the voxel is inside
                the atlas volume.
        """
        lr_f, ap_f, dv_f = _sample_voxel_indices(grid[..., 0], grid[..., 1], grid[..., 2])
        ap_max, dv_max, lr_max = self._hemispheres.shape
        in_bounds: np.ndarray = (
            (ap_f >= 0)
            & (ap_f < ap_max)
            & (dv_f >= 0)
            & (dv_f < dv_max)
            & (lr_f >= 0)
            & (lr_f < lr_max)
        )
        ap = np.clip(ap_f, 0, ap_max - 1).astype(np.int32)
        dv = np.clip(dv_f, 0, dv_max - 1).astype(np.int32)
        lr = np.clip(lr_f, 0, lr_max - 1).astype(np.int32)
        hemi = self._hemispheres[ap, dv, lr].astype(np.uint8)
        hemi[~in_bounds] = 0
        return hemi, in_bounds

    def hemisphere_label(self, value: int) -> str:
        """Map a brainglobe ``hemispheres`` value to VERSO's user-facing L/R code.

        VERSO's user-facing left/right follows the **display / QuickNII (RAS)**
        axis: the side shown on the left of the canvas — which is also exported to
        QuickNII ``LR = 0`` and quantified as "left" by PyNutil — is reported as
        ``"l"``. For the ``asr``-oriented Allen atlases VERSO supports,
        brainglobe's ``hemispheres`` volume marks that same (low-LR) side with its
        *right* value, i.e. its raw values run opposite to VERSO's display axis. We
        therefore map ``right_hemisphere_value -> "l"`` and
        ``left_hemisphere_value -> "r"`` so the quantified hemisphere agrees with
        what the user sees and with QuickNII/PyNutil (see issue #40). ``0``
        (out-of-atlas, hemisphere undefined) -> ``"none"``.
        """
        v = int(value)
        if v == self._right_val:
            return "l"
        if v == self._left_val:
            return "r"
        return "none"

    def sample_labels(
        self, anchoring: list[float], out_w: int, out_h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample the annotation along the (affine, unwarped) cut plane.

        Returns:
            labels:    (H, W) int32  — annotation labels (in-bounds pixels only)
            in_bounds: (H, W) bool   — True where the voxel is inside the atlas volume
        """
        grid = make_atlas_sample_grid(anchoring, out_w, out_h)  # (H, W, 3)
        return self.sample_labels_at(grid)

    # ------------------------------------------------------------------
    # Canonical (axis-aligned) plane construction
    #
    # Used by the aligned-stack export to define a clean atlas slice — a
    # straight coronal/sagittal/horizontal plane — that every section is
    # resampled onto, so the inverse-warped stack overlays the reference
    # atlas annotation directly.

    @property
    def shape(self) -> tuple[int, int, int]:
        """Annotation volume shape ``(AP, DV, LR)`` in voxels."""
        return tuple(self._annotation.shape)  # type: ignore[return-value]

    def axis_plane_dims(self, axis: int) -> tuple[int, int]:
        """Voxel ``(width, height)`` of the canonical plane orthogonal to ``axis``.

        Args:
            axis: Slicing axis in anchoring voxel order (0 = LR/ML, 1 = AP, 2 = DV).

        Returns:
            ``(width_vox, height_vox)`` — the two atlas extents in the plane,
            with width/height chosen to give a natural anatomical view
            (e.g. coronal = LR wide × DV tall).
        """
        ap_max, dv_max, lr_max = self._annotation.shape
        if axis == 0:  # sagittal plane: AP (width) × DV (height)
            return ap_max, dv_max
        if axis == 1:  # coronal plane: LR (width) × DV (height)
            return lr_max, dv_max
        if axis == 2:  # horizontal plane: LR (width) × AP (height)
            return lr_max, ap_max
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")

    def canonical_plane_anchoring(self, position: float, axis: int) -> list[float]:
        """Anchoring for an axis-aligned plane at ``position`` along ``axis``.

        The plane spans the full atlas extent in the two orthogonal axes, so
        sampling it yields the standard atlas section. Width/height directions
        match :meth:`axis_plane_dims`.

        Args:
            position: Voxel coordinate along ``axis`` (the slice location).
            axis: Slicing axis in anchoring voxel order (0 = LR, 1 = AP, 2 = DV).

        Returns:
            9-element anchoring ``[o, u, v]`` in atlas voxel space.
        """
        ap_max, dv_max, lr_max = self._annotation.shape
        if axis == 0:  # LR slice → AP (u) × DV (v)
            o = [float(position), 0.0, 0.0]
            u = [0.0, float(ap_max), 0.0]
            v = [0.0, 0.0, float(dv_max)]
        elif axis == 1:  # AP slice → LR (u) × DV (v)
            o = [0.0, float(position), 0.0]
            u = [float(lr_max), 0.0, 0.0]
            v = [0.0, 0.0, float(dv_max)]
        elif axis == 2:  # DV slice → LR (u) × AP (v)
            o = [0.0, 0.0, float(position)]
            u = [float(lr_max), 0.0, 0.0]
            v = [0.0, float(ap_max), 0.0]
        else:
            raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
        return [*o, *u, *v]

    def slice_annotation(self, anchoring: list[float], out_w: int, out_h: int) -> np.ndarray:
        """Slice the annotation volume → RGBA uint8 (H, W, 4).

        Alpha is:
          255 — within brain (labeled region)
            0 — outside the atlas volume entirely
           25 — within atlas volume but outside annotated brain
               (ensures the cut plane is always visible as a faint shape)
        """
        labels, in_bounds = self.sample_labels(anchoring, out_w, out_h)

        unique_ids, inverse = np.unique(labels, return_inverse=True)
        colors = np.array(
            [self._color_dict.get(int(uid), (128, 128, 128)) for uid in unique_ids],
            dtype=np.uint8,
        )
        rgb = colors[inverse].reshape(out_h, out_w, 3)
        # Give background-within-atlas pixels a neutral gray so they're visible
        rgb[in_bounds & (labels == 0)] = [80, 80, 80]

        alpha = np.where(~in_bounds, 0, np.where(labels == 0, 25, 255)).astype(np.uint8)

        return np.dstack([rgb, alpha])

    def colorize_labels(self, labels: np.ndarray) -> np.ndarray:
        """Map an integer label map → ``(H, W, 3)`` uint8 RGB using Allen colors.

        Each region ID is looked up in the structure colour table (unknown IDs
        fall back to neutral gray; label ``0`` is black). Vectorised via
        ``np.unique(return_inverse=True)`` so the lookup runs once per distinct
        ID rather than per pixel.

        Args:
            labels: Integer region-ID map of any shape ``(H, W)``.

        Returns:
            uint8 ``(H, W, 3)`` RGB array.
        """
        unique_ids, inverse = np.unique(labels, return_inverse=True)
        colors = np.array(
            [self._color_dict.get(int(uid), (128, 128, 128)) for uid in unique_ids],
            dtype=np.uint8,
        )
        return colors[inverse].reshape(*labels.shape, 3)

    def slice_outline(
        self,
        anchoring: list[float],
        out_w: int,
        out_h: int,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Slice the annotation as region-boundary outlines → RGBA (H, W, 4).

        Edges are detected between regions with different labels where at least
        one neighbour belongs to the annotated brain.  Out-of-atlas pixels are
        fully transparent.

        Args:
            color: RGB line color. Defaults to white ``(255, 255, 255)``.
        """
        labels, in_bounds = self.sample_labels(anchoring, out_w, out_h)
        edges = boundary_mask(labels, in_bounds)

        rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
        rgba[edges & in_bounds] = [*color, 220]
        return rgba

    # ------------------------------------------------------------------
    # Region lookup

    def get_region_info(
        self, anchoring: list[float], s: float, t: float
    ) -> tuple[str, tuple[int, int, int]]:
        """Return (name, rgb) for the atlas region at normalised section position (s, t).

        Returns:
            Tuple of human-readable region name and its RGB colour.
            Outside-atlas → ("Outside atlas", (20, 20, 20)).
            Outside-brain → ("Outside brain", (40, 40, 40)).
        """
        o = np.array(anchoring[:3])
        u = np.array(anchoring[3:6])
        v = np.array(anchoring[6:9])
        voxel = o + s * u + t * v

        # Match VisuAlign/QUINT voxel selection (see _sample_voxel_indices) so the
        # region named under the cursor is the one VisuAlign/PyNutil would report.
        lr_f, ap_f, dv_f = _sample_voxel_indices(voxel[0], voxel[1], voxel[2])
        ap, dv, lr = int(ap_f), int(dv_f), int(lr_f)

        ap_max, dv_max, lr_max = self._annotation.shape
        if not (0 <= ap < ap_max and 0 <= dv < dv_max and 0 <= lr < lr_max):
            return "Outside atlas", (20, 20, 20)

        label = int(self._annotation[ap, dv, lr])
        if label == 0:
            return "Outside brain", (40, 40, 40)

        info = self._bg.structures.get(label, {})
        name = str(info.get("name", f"Region {label}"))
        color = self._color_dict.get(label, (128, 128, 128))
        return name, color

    def region_meta(self, region_id: int) -> tuple[str, str]:
        """Return ``(acronym, name)`` for an atlas region ID.

        Region ``0`` (out-of-brain / out-of-atlas) maps to
        ``("background", "background")``. Unknown IDs fall back to the numeric ID.

        Args:
            region_id: Atlas annotation label.

        Returns:
            ``(acronym, name)`` strings.
        """
        rid = int(region_id)
        if rid == 0:
            return "background", "background"
        info = self._bg.structures.get(rid)
        if not info:
            return str(rid), str(rid)
        return str(info.get("acronym", rid)), str(info.get("name", rid))

    def structure_id_path(self, region_id: int) -> list[int]:
        """Return the ancestry path ``[root, …, region_id]`` for a region ID.

        Ordered from the root of the structure tree down to the region itself
        (brainglobe's ``structure_id_path``). Region ``0`` and unknown IDs return
        an empty list.

        Args:
            region_id: Atlas annotation label.

        Returns:
            List of ancestor region IDs, root first, ``region_id`` last.
        """
        rid = int(region_id)
        if rid == 0:
            return []
        info = self._bg.structures.get(rid)
        if not info:
            return []
        return [int(x) for x in info.get("structure_id_path", [])]

    # ------------------------------------------------------------------
    # Reference slice (navigator views)

    def slice_reference(self, anchoring: list[float], out_w: int, out_h: int) -> np.ndarray:
        """Slice the MRI/Nissl reference volume → RGB uint8 (H, W, 3)."""
        return self.slice_reference_rgba(anchoring, out_w, out_h)[:, :, :3]

    def sample_reference_at(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample the MRI/Nissl reference volume at arbitrary atlas voxel coordinates.

        Args:
            grid: (..., 3) array of atlas voxel (x=LR, y=AP, z=DV) coordinates.

        Returns:
            gray:      same leading shape, uint8 — reference intensity, ``0``
                outside the atlas volume.
            in_bounds: same leading shape, bool   — True where the voxel is
                inside the atlas volume.
        """
        lr_f, ap_f, dv_f = _sample_voxel_indices(grid[..., 0], grid[..., 1], grid[..., 2])
        ap_max, dv_max, lr_max = self._reference.shape
        in_bounds = (
            (ap_f >= 0)
            & (ap_f < ap_max)
            & (dv_f >= 0)
            & (dv_f < dv_max)
            & (lr_f >= 0)
            & (lr_f < lr_max)
        )
        ap = np.clip(ap_f, 0, ap_max - 1).astype(np.int32)
        dv = np.clip(dv_f, 0, dv_max - 1).astype(np.int32)
        lr = np.clip(lr_f, 0, lr_max - 1).astype(np.int32)
        gray = (
            (self._reference[ap, dv, lr].astype(np.float32) * self._reference_scale)
            .clip(0, 255)
            .astype(np.uint8)
        )
        gray[~in_bounds] = 0
        return gray, in_bounds

    def slice_reference_rgba(self, anchoring: list[float], out_w: int, out_h: int) -> np.ndarray:
        """Slice the MRI/Nissl reference volume → RGBA uint8 (H, W, 4).

        Alpha is 255 within the annotated brain, 0 everywhere else (outside the
        atlas bounds or within the bounding box but outside the labeled brain).
        """
        labels, in_bounds = self.sample_labels(anchoring, out_w, out_h)
        grid = make_atlas_sample_grid(anchoring, out_w, out_h)
        gray, _ = self.sample_reference_at(grid)
        rgb = np.stack([gray, gray, gray], axis=-1)
        alpha = np.where(in_bounds & (labels > 0), 255, 0).astype(np.uint8)
        return np.dstack([rgb, alpha])

    def default_anchoring(
        self,
        axis: int,
        aspect_ratio: float = 1.0,
    ) -> list[float]:
        """Return a centered anchoring perpendicular to ``axis`` for this atlas.

        The plane is constructed in the two in-plane axes (derived from
        :func:`verso.engine.anchoring._in_plane_axes`) with ``u`` spanning
        the full in-plane width and ``v`` sized to ``aspect_ratio``.

        Args:
            axis: Anchoring voxel axis the project is sliced along (0 = ML /
                sagittal, 1 = AP / coronal, 2 = DV / horizontal;
                ``Project.interpolation_axis_index``).
            aspect_ratio: Section width / height.
        """
        from verso.engine.anchoring import _in_plane_axes

        u_axis, v_axis = _in_plane_axes(axis)
        ap_dim, dv_dim, lr_dim = self._annotation.shape
        # BrainGlobe shape (AP, DV, LR) indexed by anchoring axis order (ML=0, AP=1, DV=2).
        dims = (lr_dim, ap_dim, dv_dim)
        u_dim = float(dims[u_axis])
        v_dim = float(dims[v_axis])

        u_span = u_dim
        v_span = u_span / aspect_ratio if aspect_ratio > 0 else v_dim
        v_span = min(v_span, v_dim)

        origin = [0.0, 0.0, 0.0]
        origin[axis] = float(dims[axis]) / 2.0
        origin[u_axis] = 0.0
        origin[v_axis] = (v_dim - v_span) / 2.0

        u_vec = [0.0, 0.0, 0.0]
        u_vec[u_axis] = u_span
        v_vec = [0.0, 0.0, 0.0]
        v_vec[v_axis] = v_span

        return [*origin, *u_vec, *v_vec]

    def voxel_to_mm(self, voxel: float) -> float:
        return voxel * self.resolution_um / 1000.0

    # ------------------------------------------------------------------
    # Orthogonal navigator views

    def get_orthogonal_slice(self, axis: int, idx: int) -> np.ndarray:
        """Return a uint8 RGB array for a navigator axis-aligned view."""
        ref = self._reference  # (AP=528, DV=320, LR=456)
        if axis == 0:
            idx = int(np.clip(idx, 0, ref.shape[2] - 1))
            gray = ref[:, :, idx].T.astype(np.float32)
        elif axis == 1:
            idx = int(np.clip(idx, 0, ref.shape[0] - 1))
            gray = ref[idx, :, :].astype(np.float32)
        else:
            idx = int(np.clip(idx, 0, ref.shape[1] - 1))
            gray = ref[:, idx, :].astype(np.float32)

        hi = float(gray.max())
        if hi > 0:
            gray = (gray / hi * 255).clip(0, 255)
        return np.stack([gray.astype(np.uint8)] * 3, axis=-1)

    def cut_center(self, anchoring: list[float]) -> np.ndarray:
        """Return the (LR, AP, DV) center of the cut plane in atlas voxels."""
        o = np.array(anchoring[:3])
        u = np.array(anchoring[3:6])
        v = np.array(anchoring[6:9])
        return o + u / 2.0 + v / 2.0
