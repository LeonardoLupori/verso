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


def _with_corners(pts: np.ndarray) -> np.ndarray:
    """Prepend four corner anchors to a (N, 2) normalised point array."""
    return np.vstack([_CORNERS, pts])


def _tri_scale(aspect: float) -> np.ndarray:
    """Anisotropy factor that puts normalised points into VisuAlign's space.

    VERSO stores control points in normalised ``[0, 1]²`` (x divided by the
    section *width*, y by its *height*).  VisuAlign builds its Delaunay
    triangulation in raw section **pixel** space (``width``×``height``).  A
    Delaunay triangulation is invariant under *similarity* transforms but **not**
    under the anisotropic ``(x/W, y/H)`` scaling VERSO's normalisation applies
    when ``W != H`` — so triangulating the normalised points directly yields a
    different triangle topology, and thus a different piecewise-affine warp, from
    VisuAlign's inside the frame.

    Scaling x by ``aspect = W / H`` (leaving y) restores the section's true
    pixel aspect ratio up to a uniform factor (``[W, H] = H · [aspect, 1]``),
    which Delaunay *is* invariant to.  The triangulation then matches VisuAlign
    exactly.  Barycentric interpolation is affine-invariant, so the interpolated
    src/dst coordinates are unchanged in value — only *which* triangle a point
    falls in changes.  ``aspect = 1.0`` is the identity (square section).
    """
    return np.array([float(aspect), 1.0])


def _prepare_warp(
    points_norm: np.ndarray,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalise the query + control points and compute the triangulation scale.

    Shared front-end for the two point-mapping directions.

    Returns:
        ``(pts, src_norm, dst_norm, scale)`` — the query points (already in
        ``[0, 1]``), the control points normalised to ``[0, 1]²`` by the working
        image size, and the anisotropy factor from :func:`_tri_scale`.
    """
    pts = np.asarray(points_norm, dtype=np.float64).reshape(-1, 2)
    wh = np.array([work_w, work_h], dtype=np.float64)
    src_norm = np.asarray(src_px, dtype=np.float64).reshape(-1, 2) / wh
    dst_norm = np.asarray(dst_px, dtype=np.float64).reshape(-1, 2) / wh
    scale = _tri_scale(work_w / work_h)
    return pts, src_norm, dst_norm, scale


def _piecewise_affine(
    tri_pts: np.ndarray,
    value_pts: np.ndarray,
    query: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Piecewise-affine map of ``query``: the single warp evaluator.

    Triangulates ``tri_pts`` (scaled to VisuAlign's aspect via ``scale``) and,
    inside each triangle, interpolates ``value_pts`` linearly. Both point-warp
    directions and the overlay remap (:func:`build_backward_remap`) call this,
    so every path maps a point the same way, frame edges included.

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

    Batch (vectorised) form of :func:`find_atlas_position`, and the mirror of
    :func:`warp_points_atlas_to_section`: triangulates on the *dst* (section)
    anchors and interpolates *src* (atlas) coords for each input point. Results
    are not clipped to ``[0, 1]``; points outside the convex hull pass through
    unchanged.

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
    pts, src_norm, dst_norm, scale = _prepare_warp(points_norm, src_px, dst_px, work_w, work_h)
    if len(dst_norm) == 0 or np.allclose(src_norm, dst_norm):
        return pts.copy()
    # Triangulate the section (dst) anchors; interpolate the atlas (src) coords.
    return _piecewise_affine(_with_corners(dst_norm), _with_corners(src_norm), pts, scale)


def warp_points_atlas_to_section(
    points_norm: np.ndarray,
    src_px: np.ndarray,
    dst_px: np.ndarray,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Map atlas-space points into section-space via the Delaunay warp.

    Mirror of the backward map in :func:`warp_overlay`: triangulates on the
    *src* (atlas) anchors and interpolates *dst* (section) coords for each
    input point. Results are not clipped to ``[0, 1]``; points outside the
    convex hull pass through unchanged.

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
    pts, src_norm, dst_norm, scale = _prepare_warp(points_norm, src_px, dst_px, work_w, work_h)
    if len(src_norm) == 0 or np.allclose(src_norm, dst_norm):
        return pts.copy()
    # Triangulate the atlas (src) anchors; interpolate the section (dst) coords.
    return _piecewise_affine(_with_corners(src_norm), _with_corners(dst_norm), pts, scale)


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
    wh = np.array([work_w, work_h], dtype=np.float64)
    src = _with_corners(np.asarray(src_px, dtype=np.float64).reshape(-1, 2) / wh)
    dst = _with_corners(np.asarray(dst_px, dtype=np.float64).reshape(-1, 2) / wh)
    if len(dst) == len(_CORNERS):
        return np.zeros((0, 3), dtype=np.intp)
    # The triangulation _piecewise_affine builds for the section -> atlas warp.
    triangles = Delaunay(dst * _tri_scale(work_w / work_h)).simplices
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
    The per-pixel map is :func:`_piecewise_affine`, the evaluator the point
    warps use, so the overlay and the point mapping agree at every pixel.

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
    wh = np.array([work_w, work_h], dtype=np.float64)
    src_norm = np.asarray(src_px, dtype=np.float64).reshape(-1, 2) / wh
    dst_norm = np.asarray(dst_px, dtype=np.float64).reshape(-1, 2) / wh

    src_all = _with_corners(src_norm) if len(src_norm) else _CORNERS.copy()
    dst_all = _with_corners(dst_norm) if len(dst_norm) else _CORNERS.copy()

    # ``i / N`` (pixel left/top edge), matching VisuAlign's sampling and VERSO's
    # atlas slice / quantification grids. With this convention an identity warp
    # maps output pixel i -> source coord ``(i / w) * w = i`` exactly (no
    # half-pixel drift); ``(i + 0.5) / w`` with the ``atlas_x * w`` output below
    # would shift the overlay half a source pixel.
    xs = np.arange(w, dtype=np.float64) / w
    ys = np.arange(h, dtype=np.float64) / h
    grid_x, grid_y = np.meshgrid(xs, ys)  # (H, W) each
    pixels = np.column_stack([grid_x.ravel(), grid_y.ravel()])  # (H*W, 2) normalised

    # Same evaluator as the point warps: triangulate the section (dst) anchors
    # in the section's true aspect ratio, interpolate the atlas (src) coords.
    atlas = _piecewise_affine(dst_all, src_all, pixels, _tri_scale(work_w / work_h))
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
