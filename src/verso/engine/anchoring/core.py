"""Anchoring vector algebra — decomposition, transforms, and the sample grid.

Pure vector math on the 9-element anchoring vector, with no dependency on the
data model or any atlas library. See :mod:`verso.engine.anchoring` for the
vector-format spec.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Anchoring vector decomposition
# ---------------------------------------------------------------------------


def is_valid_plane(anchoring: Sequence[float] | None) -> bool:
    """Return True when ``anchoring`` is 9 values whose ``u`` and ``v`` span a plane.

    A missing, all-zero or degenerate (``u × v = 0``) anchoring has no usable
    plane. This is the only plane-validity test in VERSO, applied to live and
    saved anchorings alike. To ask whether a *section* is aligned, use the
    :class:`~verso.engine.model.alignment.Alignment` properties instead.
    """
    if anchoring is None or len(anchoring) != 9:
        return False
    _o, u, v = anchoring_to_vectors(list(anchoring))
    return bool(np.linalg.norm(np.cross(u, v)) > 0.0)


def anchoring_to_vectors(
    anchoring: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a 9-element anchoring list into origin and direction vectors.

    Args:
        anchoring: [ox, oy, oz, ux, uy, uz, vx, vy, vz]

    Returns:
        Tuple ``(o, u, v)`` each as shape-(3,) float64 arrays.
    """
    a = np.asarray(anchoring, dtype=np.float64)
    if a.shape != (9,):
        raise ValueError(f"anchoring must have 9 elements, got {len(anchoring)}")
    return a[0:3], a[3:6], a[6:9]


def vectors_to_anchoring(o: np.ndarray, u: np.ndarray, v: np.ndarray) -> list[float]:
    """Pack origin and direction vectors back into a 9-element anchoring list."""
    return np.concatenate([o, u, v]).tolist()


def infer_interpolation_axis(
    anchorings: Iterable[Sequence[float] | None],
    default: int = 1,
) -> int:
    """Infer the atlas voxel axis a section series is sliced along.

    The slicing axis is the atlas axis perpendicular to the section planes — the
    one the anchoring ``u``/``v`` vectors do *not* span. For each anchored section
    the plane normal ``u × v`` points along that axis; the axis with the largest
    absolute normal component, accumulated as unit normals across the series, wins.
    Returned in anchoring order: ``0`` = ML (sagittal), ``1`` = AP (coronal),
    ``2`` = DV (horizontal).

    QuickNII/VisuAlign do not record the cutting plane explicitly, so this recovers
    it from the anchoring geometry. It is convention-independent: the
    BrainGlobe↔QuickNII AP/DV sign flip negates normal components without changing
    which axis dominates (see :func:`~verso.engine.io.quint_io._to_quicknii_convention`).

    Args:
        anchorings: 9-element anchoring vectors. Unanchored (all-zero) or
            degenerate (zero-area) planes are ignored.
        default: Axis index returned when no usable plane is found (``1`` = AP,
            i.e. coronal — VERSO's default orientation).

    Returns:
        The slicing axis index ``0``, ``1``, or ``2``.
    """
    accum = np.zeros(3, dtype=np.float64)
    for anchoring in anchorings:
        if not is_valid_plane(anchoring):
            continue
        _o, u, v = anchoring_to_vectors(list(anchoring))
        normal = np.cross(u, v)
        accum += np.abs(normal) / np.linalg.norm(normal)
    if not accum.any():
        return default
    return int(np.argmax(accum))


# ---------------------------------------------------------------------------
# Coordinate transforms
# ---------------------------------------------------------------------------


def normalized_to_atlas(s: float, t: float, anchoring: list[float]) -> np.ndarray:
    """Map normalized section coords (s, t) → atlas voxel coords (x, y, z).

    Args:
        s: Normalized x-coordinate along section width, in [0, 1].
        t: Normalized y-coordinate along section height, in [0, 1].
        anchoring: 9-element anchoring vector.

    Returns:
        Shape-(3,) array of atlas voxel coordinates.
    """
    o, u, v = anchoring_to_vectors(anchoring)
    return o + s * u + t * v


def atlas_to_normalized(
    xyz: np.ndarray | list[float], anchoring: list[float]
) -> tuple[float, float]:
    """Map atlas voxel coords → normalized section coords (s, t).

    Solves the least-squares system  xyz − o = s·u + t·v (see
    :func:`project_onto_plane`).

    Args:
        xyz: Atlas voxel position, shape (3,).
        anchoring: 9-element anchoring vector.

    Returns:
        Tuple (s, t).  Values outside [0, 1] indicate the point is outside the
        section boundary.
    """
    o, u, v = anchoring_to_vectors(anchoring)
    st = project_onto_plane(xyz, o, u, v)
    return float(st[0]), float(st[1])


def project_onto_plane(
    xyz: np.ndarray | Sequence[float], o: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Map atlas voxel coords to normalized plane coords (s, t), vectorised.

    The inverse of :func:`normalized_to_atlas`: solves the least-squares system
    ``xyz − o = s·u + t·v`` for every point at once with the pseudo-inverse of
    ``[u v]``. Points off the plane are projected orthogonally onto it. This is
    the only atlas → plane inverse in VERSO; :func:`atlas_to_normalized`,
    ``VersoRegistration.coord_atlas_to_image`` and the aligned-stack export all
    use it (``matlab/+verso/VersoRegistration.m`` mirrors it with ``pinv``).

    Args:
        xyz: Atlas voxel coordinates, shape ``(..., 3)``.
        o: Plane origin, shape ``(3,)``.
        u: Plane right vector, shape ``(3,)``.
        v: Plane down vector, shape ``(3,)``.

    Returns:
        Array of shape ``(..., 2)`` holding ``(s, t)``; values outside
        ``[0, 1]`` are outside the section frame.
    """
    pinv = np.linalg.pinv(np.column_stack([u, v]))  # (2, 3)
    return (np.asarray(xyz, dtype=np.float64) - o) @ pinv.T


def anchoring_center(anchoring: list[float]) -> np.ndarray:
    """Return the center point of an anchoring plane in atlas voxel space."""
    o, u, v = anchoring_to_vectors(anchoring)
    return o + (u + v) / 2.0


# ---------------------------------------------------------------------------
# Pixel ↔ Normalised (convenience wrappers for the GUI)
# ---------------------------------------------------------------------------


def pixel_to_normalized(px: float, py: float, width: int, height: int) -> tuple[float, float]:
    """Convert working-resolution pixel coords to normalised section coords."""
    return px / width, py / height


def normalized_to_pixel(s: float, t: float, width: int, height: int) -> tuple[float, float]:
    """Convert normalised section coords to working-resolution pixel coords."""
    return s * width, t * height


# ---------------------------------------------------------------------------
# Atlas slice sampling grid
# ---------------------------------------------------------------------------


def make_atlas_sample_grid(
    anchoring: list[float],
    out_width: int,
    out_height: int,
) -> np.ndarray:
    """Build a (H, W, 3) array of atlas voxel coordinates for a 2D slice.

    The grid covers the full section plane at the given output resolution.
    Each cell ``grid[row, col]`` contains the atlas voxel (x, y, z) that
    corresponds to the normalized section coordinate ``(col / W, row / H)``.

    This ``i / N`` mapping (pixel *left/top edge*, so the far edge ``s = 1`` is
    never sampled) is VisuAlign/QUINT's ``getInt32Slice`` convention. It is the
    single pixel→plane convention used throughout VERSO — display slice,
    quantification (``registration.image_to_atlas``), and warp
    (``warping.build_backward_remap``) — so the atlas overlay the user sees and
    quantifies matches what VisuAlign/PyNutil reconstruct from an exported
    anchoring. (Do **not** use ``linspace(0, 1, N)`` here: that is ``i / (N-1)``,
    which stretches the plane so the last pixel reaches ``s = 1`` and diverges
    from VisuAlign by up to ~1 pixel at the far edge.)

    This grid is passed to the atlas volume sampler (in ``atlas.py``) to
    extract a 2D slice image.

    Args:
        anchoring: 9-element anchoring vector.
        out_width: Width of the desired output slice image in pixels.
        out_height: Height of the desired output slice image in pixels.

    Returns:
        Float64 array of shape (out_height, out_width, 3).
    """
    o, u, v = anchoring_to_vectors(anchoring)
    s = np.arange(out_width, dtype=np.float64) / out_width
    t = np.arange(out_height, dtype=np.float64) / out_height
    ss, tt = np.meshgrid(s, t)  # (H, W) each
    grid = o + ss[..., np.newaxis] * u + tt[..., np.newaxis] * v  # (H, W, 3)
    return grid
