"""Where automatic control points go, and which of them are kept.

The automatic registration (:mod:`verso.engine.elastix`) estimates a smooth
deformation of the whole section. This module turns it into control points:

* **Sources** (:func:`anchor_source_points`): the points of the section plane
  where a curated set of 3D anchor lines crosses it, so every point lands on a
  named structure (cortex, ventricles, hippocampus, midline, ...).
* **Destinations** (:func:`invert_displacement`): where the deformation puts
  those points in the section.
* **Filter** (:func:`filter_auto_points`): drops unreliable points and the ones
  that would crowd, contradict or fold over the user's manual points. Manual
  points are ground truth: they are read here and never changed.

No itk here, so everything is testable without elastix.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from verso.engine.anchoring import anchoring_to_vectors, project_onto_plane
from verso.engine.model.alignment import ControlPoint

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# resources/ lives at the package root (src/verso/resources), alongside gui/engine.
_ANCHOR_POINTS_FILE = Path(__file__).parent.parent / "resources" / "anchor_points.json"

# An automatic point that moves farther than this is discarded. Manual
# corrections in the benchmark never exceed ~0.6 mm.
MAX_DISPLACEMENT_UM = 1500.0

# A candidate this close to a manual point's source is the same anchor-line
# crossing: an automatic point the user dragged, which made it manual.
_SAME_CROSSING_UM = 10.0


@dataclass
class DroppedPoints:
    """How many candidate points each rule of :func:`filter_auto_points` dropped."""

    left_image: int = 0
    too_far: int = 0
    same_crossing: int = 0
    excluded: int = 0
    fold: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DroppedPoints:
        return cls(**{f.name: int(d.get(f.name, 0)) for f in fields(cls)})


@lru_cache(maxsize=1)
def load_anchor_lines() -> dict:
    """Load the packaged curated anchor-line resource (cached).

    Returns a dict with ``resolution_um``, ``shape`` ([AP, DV, ML]), and
    ``lines`` (name → dense polyline of ``[z=AP, y=DV, x=ML]`` voxel coords in
    25 µm space). Mirroring and smoothing are already baked in at build time
    (see ``scripts/build_anchor_points.py``).
    """
    return json.loads(_ANCHOR_POINTS_FILE.read_text(encoding="utf-8"))


def _anchor_segments(atlas_shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Start and end points of every anchor-line segment, in anchoring order.

    The curated voxel coordinates (axis order ``[AP, DV, ML]``) are scaled to
    the project atlas grid and reordered to the anchoring's ``[ML, AP, DV]``.

    Returns:
        ``(starts, ends)``, both ``(N, 3)``, in the order of the resource.
    """
    lines = load_anchor_lines()
    scale = np.asarray(atlas_shape, dtype=np.float64) / np.asarray(lines["shape"], dtype=np.float64)
    polylines = [
        (np.asarray(points, dtype=np.float64) * scale)[:, [2, 0, 1]]
        for points in lines["lines"].values()
        if len(points) >= 2
    ]
    if not polylines:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return (
        np.concatenate([line[:-1] for line in polylines]),
        np.concatenate([line[1:] for line in polylines]),
    )


def anchor_source_points(
    anchoring: Sequence[float],
    atlas_shape: Sequence[int],
    out_w: int,
    out_h: int,
    *,
    cp_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Atlas-space source control points where the curated lines cross the plane.

    Each curated anchor line is scaled from the 25 µm curation grid to the
    project atlas voxel grid and intersected with the section's cutting plane.
    Only crossings inside the section frame and (if given) inside ``cp_mask``
    are kept.

    Args:
        anchoring: 9-element section anchoring.
        atlas_shape: Project atlas annotation shape ``(AP, DV, LR)``.
        out_w: Working image width in pixels.
        out_h: Working image height in pixels.
        cp_mask: Optional bool mask of the section frame, at any resolution;
            crossings that fall on a False pixel are dropped.

    Returns:
        ``(K, 2)`` float64 array of working-resolution pixel ``(x, y)`` source
        positions, in the order of the resource.
    """
    starts, ends = _anchor_segments(atlas_shape)
    o, u, v = anchoring_to_vectors(anchoring)
    normal = np.cross(u, v)
    start_side = (starts - o) @ normal
    end_side = (ends - o) @ normal
    # A segment that ends on the plane crosses it; the next one, which starts
    # there, does not, so a line through one of its own vertices gives one point.
    crossing = (start_side < 0) != (end_side < 0)
    fraction = start_side[crossing] / (start_side[crossing] - end_side[crossing])
    points = starts[crossing] + fraction[:, None] * (ends[crossing] - starts[crossing])

    st = project_onto_plane(points, o, u, v)
    st = st[np.all((st >= 0.0) & (st <= 1.0), axis=1)]
    if cp_mask is not None:
        # The pixel each crossing lies in (st is in [0, 1]; 1 is in the last pixel).
        mask_h, mask_w = cp_mask.shape
        col = np.minimum((st[:, 0] * mask_w).astype(int), mask_w - 1)
        row = np.minimum((st[:, 1] * mask_h).astype(int), mask_h - 1)
        st = st[cp_mask[row, col]]
    return st * np.array([out_w, out_h], dtype=np.float64)


# invert_displacement: stop when a step moves no point more than this (pixels),
# and give up on a point still this far from its source after the last step.
_INVERSION_STEP_PX = 1e-4
_INVERSION_RESIDUAL_PX = 1e-2


def invert_displacement(
    displacement: Callable[[np.ndarray], np.ndarray], src: np.ndarray
) -> np.ndarray:
    """Where a section → atlas deformation puts atlas points in the section.

    The registration gives ``atlas = section + displacement(section)``. This
    solves ``dst + displacement(dst) = src`` for ``dst`` by fixed-point
    iteration, which converges for the smooth, small deformations elastix fits.

    Args:
        displacement: Maps ``(N, 2)`` section positions to their ``(N, 2)``
            displacement, both in working-resolution pixels.
        src: ``(N, 2)`` atlas-space positions in working-resolution pixels.

    Returns:
        ``(N, 2)`` section-space positions; NaN for a point the iteration did
        not converge on (:func:`filter_auto_points` drops those).
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0:
        return src
    dst = src - displacement(src)
    for _ in range(50):
        previous, dst = dst, src - displacement(dst)
        if float(np.abs(dst - previous).max()) < _INVERSION_STEP_PX:
            break
    residual = np.abs(dst + displacement(dst) - src).max(axis=1)
    dst[~(residual < _INVERSION_RESIDUAL_PX)] = np.nan
    return dst


def _without_folds(
    src: np.ndarray, dst: np.ndarray, manual: np.ndarray, w: int, h: int
) -> np.ndarray:
    """Indices of the automatic points left once none of them folds the warp.

    Removes one automatic point at a time, the one in the most folded triangles
    of the mesh of manual + automatic points (of several, the one that moved the
    most), until no folded triangle has an automatic point. Manual points (and
    the corner anchors) are never removed.

    When the manual points fold the warp among themselves, the automatic points
    around that fold are not to blame: folded triangles with a manual vertex
    are then left alone.
    """
    # Imported here: warping loads scipy.spatial and OpenCV, which importing this
    # module (at application start, through the elastix worker) must not.
    from verso.engine.warping import folded_triangles

    n_manual = len(manual)
    manual_fold = len(folded_triangles(manual[:, 0:2], manual[:, 2:4], w, h)) > 0
    moved = np.linalg.norm(dst - src, axis=1)
    kept = np.arange(len(src))
    while len(kept):
        folded = folded_triangles(
            np.vstack([manual[:, 0:2], src[kept]]), np.vstack([manual[:, 2:4], dst[kept]]), w, h
        )
        if manual_fold:
            has_manual_vertex = ((folded >= 0) & (folded < n_manual)).any(axis=1)
            folded = folded[~has_manual_vertex]
        automatic = folded[folded >= n_manual] - n_manual
        if len(automatic) == 0:
            break
        in_folds = np.bincount(automatic, minlength=len(kept))
        kept = np.delete(kept, np.lexsort((moved[kept], in_folds))[-1])
    return kept


def filter_auto_points(
    src: np.ndarray,
    dst: np.ndarray,
    manual_cps: Sequence[ControlPoint],
    *,
    pixel_um: float,
    w: int,
    h: int,
    exclusion_radius_um: float,
    fold_guard: bool,
) -> tuple[list[ControlPoint], DroppedPoints]:
    """Turn candidate points into automatic control points, dropping the bad ones.

    A candidate is dropped, in this order, when

    1. its destination left the image, or was not found;
    2. it moved more than :data:`MAX_DISPLACEMENT_UM`;
    3. it sits on the same anchor-line crossing as a manual point (the user
       dragged that automatic point, which made it manual);
    4. its destination is within ``exclusion_radius_um`` of a manual point's;
    5. with ``fold_guard``, it folds the final warp mesh (see
       :func:`~verso.engine.warping.folded_triangles`).

    Args:
        src: ``(N, 2)`` candidate atlas positions, working-resolution pixels.
        dst: ``(N, 2)`` candidate section positions, working-resolution pixels.
        manual_cps: The user's control points. Never changed and never returned.
        pixel_um: Size of one working pixel in µm.
        w: Working image width in pixels.
        h: Working image height in pixels.
        exclusion_radius_um: No automatic point this close to a manual one.
        fold_guard: Whether to apply rule 5.

    Returns:
        The kept points as ``auto=True`` control points, and how many each rule
        dropped.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    manual = np.array(
        [[cp.src_x, cp.src_y, cp.dst_x, cp.dst_y] for cp in manual_cps], dtype=np.float64
    ).reshape(-1, 4)
    dropped = DroppedPoints()

    def drop(bad: np.ndarray) -> int:
        nonlocal src, dst
        src, dst = src[~bad], dst[~bad]
        return int(bad.sum())

    def nearest_manual_um(points: np.ndarray, manual_points: np.ndarray) -> np.ndarray:
        if len(manual_points) == 0:
            return np.full(len(points), np.inf)
        distances = np.linalg.norm(points[:, None, :] - manual_points[None, :, :], axis=2)
        return distances.min(axis=1) * pixel_um

    # "Not inside", so that a destination that was not found (NaN) is dropped too.
    dropped.left_image = drop(~np.all((dst >= 0.0) & (dst <= [w, h]), axis=1))
    dropped.too_far = drop(np.linalg.norm(dst - src, axis=1) * pixel_um > MAX_DISPLACEMENT_UM)
    dropped.same_crossing = drop(nearest_manual_um(src, manual[:, 0:2]) <= _SAME_CROSSING_UM)
    dropped.excluded = drop(nearest_manual_um(dst, manual[:, 2:4]) <= exclusion_radius_um)
    if fold_guard and len(src):
        kept = _without_folds(src, dst, manual, w, h)
        dropped.fold = len(src) - len(kept)
        src, dst = src[kept], dst[kept]

    points = [
        ControlPoint(
            src_x=float(s[0]), src_y=float(s[1]), dst_x=float(d[0]), dst_y=float(d[1]), auto=True
        )
        for s, d in zip(src, dst, strict=True)
    ]
    return points, dropped
