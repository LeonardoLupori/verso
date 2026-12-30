"""Piecewise-affine Delaunay warp for atlas overlay refinement.

Algorithm (VisuAlign-compatible backward mapping)
-------------------------------------------------
Control points define pairs (src, dst) where:
  src_x/y : position in the *affine* atlas overlay (working-resolution pixels)
  dst_x/y : position in the section image (working-resolution pixels)

Warp steps:
  1. Normalise control-point pixel coords to [0, 1] using the working image
     dimensions so internal math is resolution-independent.
  2. Add four invisible corner anchors (src == dst, identity) positioned 10%
     outside the image on every side, matching VisuAlign's triangulation
     (data/Slice.java). The convex hull then covers the whole frame with a
     margin, so every in-image pixel falls strictly inside a triangle and is
     interpolated rather than clamped at the border.
  3. Build a Delaunay triangulation on the DST (section) points.
  4. For every pixel in the output (atlas overlay resolution):
       a. Normalise its pixel coords to [0, 1] — these are "section space"
          fractions since the overlay is displayed stretched to section size.
       b. Find the enclosing Delaunay triangle in DST space.
       c. Compute barycentric coordinates inside that triangle.
       d. Interpolate the corresponding SRC (atlas) normalised coords.
       e. Convert to pixel coords and record in the remap array.
  5. Apply the remap with cv2.remap to the affine atlas overlay.  RGBA atlas
     overlays use nearest-neighbour sampling so outline/fill opacity stays
     constant instead of being averaged with transparent pixels.

This matches VisuAlign's sample(x, y) approach: for each section pixel,
find its atlas location via barycentric interpolation, then sample the atlas.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import Delaunay

# Corner anchors in normalised section space — always identity (src == dst).
# Placed 10% outside the image on every side, mirroring VisuAlign's
# Slice.triangulate() (data/Slice.java), which seeds the triangulation with
# markers at (-0.1W, -0.1H), (1.1W, -0.1H), (-0.1W, 1.1H), (1.1W, 1.1H).
# Anchoring outside the frame (rather than at the image corners (0,0)…(1,1))
# keeps every in-image pixel strictly inside the convex hull, so border
# triangles are interpolated, not clamped — reproducing VisuAlign's warp
# exactly inside the frame.
_CORNERS = np.array([[-0.1, -0.1], [1.1, -0.1], [-0.1, 1.1], [1.1, 1.1]])


def _mesh_points(
    src_px: np.ndarray, dst_px: np.ndarray, work_w: int, work_h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Control points as the warp uses them: ``(src, dst, scale)``.

    ``src`` and ``dst`` are normalised to ``[0, 1]²`` by the working image size,
    with the four corner anchors first. ``scale`` is ``[aspect, 1]``: the
    triangulation is built on ``dst * scale``, the section's true pixel
    proportions, because a Delaunay triangulation changes under the uneven
    ``(x / W, y / H)`` scaling and must match VisuAlign's, which is built in
    section pixels (see ``.claude/warping.md``). Interpolating inside a
    triangle gives the same values with or without the scale.
    """
    wh = np.array([work_w, work_h], dtype=np.float64)
    src = np.vstack([_CORNERS, np.asarray(src_px, dtype=np.float64).reshape(-1, 2) / wh])
    dst = np.vstack([_CORNERS, np.asarray(dst_px, dtype=np.float64).reshape(-1, 2) / wh])
    return src, dst, np.array([work_w / work_h, 1.0])


def _piecewise_affine(
    tri_pts: np.ndarray,
    value_pts: np.ndarray,
    query: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Piecewise-affine map of ``query``: the forward warp evaluator.

    Triangulates ``tri_pts`` (scaled to VisuAlign's aspect via ``scale``) and,
    inside each triangle, interpolates ``value_pts`` linearly. The section ->
    atlas point warp and the overlay remap (:func:`build_backward_remap`) call
    this, so both map a point the same way, frame edges included;
    :func:`_inverse_piecewise_affine` is its inverse.

    Each triangle's barycentric interpolation is collapsed to one affine map
    ``value = coef · q_scaled + bias`` (reusing qhull's barycentric
    ``tri.transform``), so the per-point step is a few flat multiplies instead
    of (M, 2, 2) and (M, 3) barycentric temporaries, which dominated the cost
    during live warp drags.

    Results are **not** clipped: near the frame edge the warp extrapolates
    past ``[0, 1]`` like the affine anchoring does, and callers that need to
    know whether a point is inside the frame or the atlas test that
    themselves (#88). Query points outside the convex hull (more than 10% of
    the frame outside it, see :data:`_CORNERS`) pass through unchanged.

    Args:
        tri_pts: (N, 2) normalised points to triangulate (corner anchors included).
        value_pts: (N, 2) normalised values to interpolate, aligned with ``tri_pts``.
        query: (M, 2) normalised points to map.
        scale: (2,) anisotropy factor applied to the triangulation and queries.

    Returns:
        (M, 2) float64 mapped points.
    """
    tri = Delaunay(tri_pts * scale)

    bary_t = tri.transform[:, :2, :]  # (T, 2, 2) barycentric matrix
    offset = tri.transform[:, 2, :]  # (T, 2) triangle origin (scaled space)
    verts = tri.simplices  # (T, 3) vertex indices
    v2 = value_pts[verts[:, 2]]
    edges = np.stack(  # (T, 2, 2) value edge vectors
        [value_pts[verts[:, 0]] - v2, value_pts[verts[:, 1]] - v2], axis=2
    )
    coef = edges @ bary_t  # (T, 2, 2) maps scaled query -> value
    bias = v2 - np.einsum("tij,tj->ti", coef, offset)  # (T, 2)
    # Contiguous 1-D component arrays so the per-point gather stays cheap.
    a00 = np.ascontiguousarray(coef[:, 0, 0])
    a01 = np.ascontiguousarray(coef[:, 0, 1])
    a10 = np.ascontiguousarray(coef[:, 1, 0])
    a11 = np.ascontiguousarray(coef[:, 1, 1])
    b0 = np.ascontiguousarray(bias[:, 0])
    b1 = np.ascontiguousarray(bias[:, 1])

    query_scaled = query * scale
    simplices = tri.find_simplex(query_scaled)
    valid = simplices >= 0

    if valid.all():
        # Every query is inside the hull (always so for the overlay remap, thanks
        # to the corner anchors): the same sums without the boolean masks.
        qx = query_scaled[:, 0]
        qy = query_scaled[:, 1]
        out = np.empty((len(query), 2), dtype=np.float64)
        out[:, 0] = a00[simplices] * qx + a01[simplices] * qy + b0[simplices]
        out[:, 1] = a10[simplices] * qx + a11[simplices] * qy + b1[simplices]
        return out

    out = np.array(query, dtype=np.float64, copy=True)
    t = simplices[valid]
    qx = query_scaled[valid, 0]
    qy = query_scaled[valid, 1]
    out[valid, 0] = a00[t] * qx + a01[t] * qy + b0[t]
    out[valid, 1] = a10[t] * qx + a11[t] * qy + b1[t]
    return out


# _inverse_piecewise_affine locates the points in _TILES x _TILES tiles of the mesh.
_TILES = 8
# Barycentric slack, so a point on an edge shared by two triangles is not
# missed by both through rounding.
_INSIDE_TOL = 1e-9


def _inverse_piecewise_affine(
    tri_pts: np.ndarray,
    value_pts: np.ndarray,
    query: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Inverse of :func:`_piecewise_affine` for the same arguments.

    Uses the triangles :func:`_piecewise_affine` builds (Delaunay of
    ``tri_pts``), each placed at its ``value_pts`` corners: a query point
    inside one gets the ``tri_pts`` position with the same barycentric
    weights. Placed there the triangles are not a Delaunay triangulation, so
    ``find_simplex`` cannot locate the points and each triangle is tested.

    Where the warp folds, triangles overlap and a point lies in several: the
    position nearest the query point is returned, distances in working pixels
    (if two are equally near, either one). A point in no triangle passes
    through unchanged.

    Args:
        tri_pts: (N, 2) normalised points :func:`_piecewise_affine` triangulates.
        value_pts: (N, 2) normalised values it interpolates, aligned with ``tri_pts``.
        query: (M, 2) normalised points in the space of ``value_pts``.
        scale: (2,) anisotropy factor applied to the triangulation.

    Returns:
        (M, 2) float64 points in the space of ``tri_pts``.
    """
    triangles = Delaunay(tri_pts * scale).simplices
    # A triangle the warp squashes to a line holds no points.
    triangles = triangles[np.abs(_signed_areas(value_pts, triangles)) > 1e-15]
    # (T, 3, 2) each: every triangle where the queries are, and where it came from.
    corners, back = value_pts[triangles], tri_pts[triangles]
    low, high = corners.min(axis=1), corners.max(axis=1)

    # Split the mesh into tiles; a tile's points are tested only against the
    # triangles whose bounding box reaches it. The outer tiles are open: a
    # control point can lie beyond the corner anchors.
    edges = np.linspace(_CORNERS.min(), _CORNERS.max(), _TILES + 1)
    edges[[0, -1]] = -np.inf, np.inf
    col, row = np.searchsorted(edges[1:-1], query).T
    tile = (_TILES * row + col).astype(np.uint8)
    out = query.copy()
    for k in np.unique(tile):
        rows = np.flatnonzero(tile == k)
        q = query[rows]
        nearest = np.full(len(q), np.inf)
        at = np.array([k % _TILES, k // _TILES])  # the tile's column and row
        reach = (low <= edges[at + 1]) & (high >= edges[at])
        for t in np.flatnonzero(reach.all(axis=1)):
            to_weights = np.linalg.inv(corners[t, :2] - corners[t, 2])
            w0, w1 = ((q - corners[t, 2]) @ to_weights).T
            inside = np.flatnonzero(
                (w0 >= -_INSIDE_TOL) & (w1 >= -_INSIDE_TOL) & (w0 + w1 <= 1 + _INSIDE_TOL)
            )
            weights = np.column_stack([w0[inside], w1[inside]])
            mapped = weights @ (back[t, :2] - back[t, 2]) + back[t, 2]
            dist = (((mapped - q[inside]) * scale) ** 2).sum(axis=1)
            closer = dist < nearest[inside]
            nearest[inside[closer]] = dist[closer]
            out[rows[inside[closer]]] = mapped[closer]
    return out


def find_atlas_position(
    s: float,
    t: float,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> tuple[float, float]:
    """Given a section position (s, t) in [0,1], return the atlas (u, v) [0,1].

    Uses the current triangulation (with corner anchors) to map from section
    space into atlas overlay space. The result is not clipped to ``[0, 1]``.

    Args:
        s: Normalised section x (``[0, 1]`` inside the frame).
        t: Normalised section y (``[0, 1]`` inside the frame).
        src_px: (N, 2) control-point atlas positions in working-resolution pixels.
        dst_px: (N, 2) control-point section positions in working-resolution pixels.
        work_w: Working image width in pixels (used to normalise control points).
        work_h: Working image height in pixels.

    Returns:
        (u, v) atlas normalised position.
    """
    uv = warp_points_section_to_atlas(
        np.array([[s, t]], dtype=np.float64), src_px, dst_px, work_w, work_h
    )
    return float(uv[0, 0]), float(uv[0, 1])


def warp_points_section_to_atlas(
    points_norm: np.ndarray,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Map section-space points into atlas-space via the Delaunay warp.

    Batch (vectorised) form of :func:`find_atlas_position`. Triangulates on the
    *dst* (section) anchors and interpolates *src* (atlas) coords for each input
    point. :func:`warp_points_atlas_to_section` is its inverse. Results are not
    clipped to ``[0, 1]``; points outside the convex hull pass through unchanged.

    Args:
        points_norm: (M, 2) normalised section-space points (``[0, 1]`` inside
            the frame).
        src_px: (N, 2) atlas-space control points in working-resolution pixels.
        dst_px: (N, 2) section-space control points in working-resolution pixels.
        work_w: Working image width in pixels (used to normalise control points).
        work_h: Working image height in pixels.

    Returns:
        (M, 2) normalised atlas-space points.
    """
    pts = np.asarray(points_norm, dtype=np.float64).reshape(-1, 2)
    src, dst, scale = _mesh_points(src_px, dst_px, work_w, work_h)
    if np.allclose(src, dst):  # also without control points: only the corner anchors
        return pts.copy()
    # Triangulate the section (dst) anchors; interpolate the atlas (src) coords.
    return _piecewise_affine(dst, src, pts, scale)


def warp_points_atlas_to_section(
    points_norm: np.ndarray,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Map atlas-space points into section-space via the Delaunay warp.

    The inverse of :func:`warp_points_section_to_atlas` (see
    :func:`_inverse_piecewise_affine`): a section point mapped to the atlas
    and back returns to where it was. Where the control points fold the warp,
    several section positions share one atlas position and the one nearest to
    it is returned. Results are not clipped to ``[0, 1]``; points outside the
    warped triangles pass through unchanged.

    Args:
        points_norm: (M, 2) normalised atlas-space points (``[0, 1]`` inside
            the frame).
        src_px: (N, 2) atlas-space control points in working-resolution pixels.
        dst_px: (N, 2) section-space control points in working-resolution pixels.
        work_w: Working image width in pixels (used to normalise control points).
        work_h: Working image height in pixels.

    Returns:
        (M, 2) normalised section-space points.
    """
    pts = np.asarray(points_norm, dtype=np.float64).reshape(-1, 2)
    src, dst, scale = _mesh_points(src_px, dst_px, work_w, work_h)
    if np.allclose(src, dst):  # also without control points: only the corner anchors
        return pts.copy()
    # The section -> atlas triangles, followed backwards.
    return _inverse_piecewise_affine(dst, src, pts, scale)


def _signed_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Twice the signed area of each triangle; the sign gives its orientation."""
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def folded_triangles(
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Triangles of the warp mesh that the control points fold over.

    The warp triangulates the *dst* (section) points and maps each triangle onto
    its *src* (atlas) points. A triangle whose orientation differs between the
    two (or that collapses to a line in atlas space) maps part of the section
    onto the atlas mirrored: the warp folds there.

    Args:
        src_px: (N, 2) atlas-space control points in working-resolution pixels.
        dst_px: (N, 2) section-space control points in working-resolution pixels.
        work_w: Working image width in pixels.
        work_h: Working image height in pixels.

    Returns:
        (T, 3) int array, one row per folded triangle, of indices into the
        control points. The four corner anchors have the indices -4 to -1:
        keep only indices >= 0 before indexing the control points with them.
    """
    src, dst, scale = _mesh_points(src_px, dst_px, work_w, work_h)
    if len(dst) == len(_CORNERS):
        return np.zeros((0, 3), dtype=np.intp)
    # The triangulation _piecewise_affine builds for the section -> atlas warp.
    triangles = Delaunay(dst * scale).simplices
    folded = np.sign(_signed_areas(dst, triangles)) != np.sign(_signed_areas(src, triangles))
    return triangles[folded].astype(np.intp) - len(_CORNERS)


def build_backward_remap(
    h: int,
    w: int,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (map_x, map_y) float32 arrays for cv2.remap using the backward Delaunay warp.

    Triangulates on *dst* (section space) and interpolates *src* (atlas space),
    matching the warp direction used by :func:`warp_overlay`.  The returned
    arrays are ready to pass directly to ``cv2.remap`` with any interpolation
    mode.  Pixels outside the convex hull of *dst* default to identity (no warp).
    The per-pixel map is :func:`_piecewise_affine`, the evaluator
    :func:`warp_points_section_to_atlas` uses, so the overlay and the point
    mapping agree at every pixel.

    Args:
        h: Output image height in pixels.
        w: Output image width in pixels.
        src_px: (N, 2) float64 — atlas-space control points in working-resolution pixels.
        dst_px: (N, 2) float64 — section-space control points in working-resolution pixels.
        work_w: Working image width in pixels (used to normalise control points).
        work_h: Working image height in pixels.

    Returns:
        ``(map_x, map_y)`` each of shape ``(h, w)`` float32.
    """
    src, dst, scale = _mesh_points(src_px, dst_px, work_w, work_h)

    # ``i / N`` (pixel left/top edge), matching VisuAlign's sampling and VERSO's
    # atlas slice / quantification grids. With this convention an identity warp
    # maps output pixel i -> source coord ``(i / w) * w = i`` exactly (no
    # half-pixel drift); ``(i + 0.5) / w`` with the ``atlas_x * w`` output below
    # would shift the overlay half a source pixel.
    xs = np.arange(w, dtype=np.float64) / w
    ys = np.arange(h, dtype=np.float64) / h
    grid_x, grid_y = np.meshgrid(xs, ys)  # (H, W) each
    pixels = np.column_stack([grid_x.ravel(), grid_y.ravel()])  # (H*W, 2) normalised

    # Same evaluator as warp_points_section_to_atlas: triangulate the section
    # (dst) anchors in the section's true aspect ratio, interpolate the atlas
    # (src) coords.
    atlas = _piecewise_affine(dst, src, pixels, scale)
    map_x = (atlas[:, 0] * w).astype(np.float32)
    map_y = (atlas[:, 1] * h).astype(np.float32)
    return map_x.reshape(h, w), map_y.reshape(h, w)


def warp_overlay(
    overlay: np.ndarray,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Warp the affine atlas overlay using piecewise-affine Delaunay interpolation.

    Args:
        overlay: (H, W) or (H, W, C) uint8 array — the affine atlas overlay.
        src_px: (N, 2) float64 — control-point positions in atlas overlay
            working-resolution pixel space.  Do *not* include corner anchors.
        dst_px: (N, 2) float64 — control-point positions in section image
            working-resolution pixel space.  Do *not* include corner anchors.
        work_w: Working image width in pixels (used to normalise control points).
        work_h: Working image height in pixels.

    Returns:
        Warped overlay, same shape and dtype as ``overlay``.
    """
    h, w = overlay.shape[:2]
    src_px = np.asarray(src_px, dtype=np.float64).reshape(-1, 2)
    dst_px = np.asarray(dst_px, dtype=np.float64).reshape(-1, 2)
    if len(src_px) == 0 or np.allclose(src_px, dst_px):
        return overlay.copy()

    map_x, map_y = build_backward_remap(h, w, src_px, dst_px, work_w, work_h)

    interpolation = (
        cv2.INTER_NEAREST if overlay.ndim == 3 and overlay.shape[2] == 4 else cv2.INTER_LINEAR
    )

    return cv2.remap(
        np.ascontiguousarray(overlay),
        map_x,
        map_y,
        interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
