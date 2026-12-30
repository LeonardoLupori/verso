"""Tests for engine/warping.py."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from verso.engine.warping import (
    build_backward_remap,
    find_atlas_position,
    folded_triangles,
    warp_overlay,
    warp_points_atlas_to_section,
    warp_points_section_to_atlas,
)


def _visualign_atlas_norm(s, t, src_norm, dst_norm, width, height):
    """Reference VisuAlign warp: section (s, t) → atlas (u, v), both normalised.

    Faithful port of ``data/Slice.java`` + ``nonlin/Triangle.java``: the
    triangulation is built in raw section **pixel** space on the marker's
    ``(nx, ny)`` (section) components with identity corner anchors 10% outside
    the frame, and ``transform`` barycentrically interpolates the ``(ox, oy)``
    (atlas) components. VERSO must reproduce this exactly inside the frame.
    """
    corners = np.array([[-0.1, -0.1], [1.1, -0.1], [-0.1, 1.1], [1.1, 1.1]])
    dst_px = np.vstack([corners, dst_norm]) * [width, height]  # (nx, ny)
    src_px = np.vstack([corners, src_norm]) * [width, height]  # (ox, oy)
    tri = Delaunay(dst_px)
    q = np.array([[s * width, t * height]])
    si = int(tri.find_simplex(q)[0])
    if si < 0:
        return float(np.clip(s, 0, 1)), float(np.clip(t, 0, 1))
    T = tri.transform[si, :2]
    r = q[0] - tri.transform[si, 2]
    b = T @ r
    bary = np.array([b[0], b[1], 1.0 - b[0] - b[1]])
    idx = tri.simplices[si]
    u = float(np.clip((bary * src_px[idx, 0]).sum() / width, 0.0, 1.0))
    v = float(np.clip((bary * src_px[idx, 1]).sum() / height, 0.0, 1.0))
    return u, v


def test_find_atlas_position_matches_visualign_when_aspect_set():
    """With correct work dimensions the warp must equal VisuAlign pixel-for-pixel.

    VisuAlign triangulates in section pixel space; the internal normalisation
    must preserve the pixel-space topology (aspect ratio). Passing the actual
    working dimensions achieves this; using square dimensions (aspect=1) diverges.
    """
    width, height = 1140, 800  # aspect 1.425 — the case that exposed the bug
    rng = np.random.default_rng(3)
    src = rng.uniform(0.15, 0.85, (10, 2))
    dst = src + rng.normal(0, 0.04, src.shape)
    src_px = src * [width, height]
    dst_px = dst * [width, height]
    queries = rng.uniform(0.08, 0.92, (60, 2))

    max_fixed = 0.0
    max_unfixed = 0.0
    for s, t in queries:
        ref_u, ref_v = _visualign_atlas_norm(s, t, src, dst, width, height)
        # Fixed path: pixel CPs with correct working dimensions match VisuAlign.
        fu, fv = find_atlas_position(float(s), float(t), src_px, dst_px, width, height)
        max_fixed = max(max_fixed, abs(fu - ref_u), abs(fv - ref_v))
        # Unfixed path: square dimensions (aspect=1) diverge from VisuAlign.
        uu, uv = find_atlas_position(float(s), float(t), src_px, dst_px, width, width)
        max_unfixed = max(max_unfixed, abs(uu - ref_u), abs(uv - ref_v))

    assert max_fixed < 1e-9, f"aspect-correct warp must match VisuAlign (got {max_fixed})"
    # Sanity: the square-aspect triangulation really does diverge (regression guard).
    assert max_unfixed > 1e-3, "expected square-aspect warp to diverge from VisuAlign"


def test_build_backward_remap_matches_visualign_when_aspect_set():
    """The dense remap (display/export path) must also match VisuAlign per pixel."""
    width, height = 1280, 720  # aspect 1.778
    h, w = 72, 128  # overlay grid at the same aspect
    rng = np.random.default_rng(7)
    src = rng.uniform(0.2, 0.8, (8, 2))
    dst = src + rng.normal(0, 0.05, src.shape)
    src_px = src * [width, height]
    dst_px = dst * [width, height]

    map_x, map_y = build_backward_remap(h, w, src_px, dst_px, width, height)

    # Spot-check pixels against the VisuAlign reference (atlas coords). The remap
    # samples at the pixel left/top edge (i/N), matching VisuAlign's grid.
    max_err = 0.0
    for j in range(2, h, 11):
        for i in range(2, w, 11):
            s = i / w
            t = j / h
            ref_u, ref_v = _visualign_atlas_norm(s, t, src, dst, width, height)
            max_err = max(max_err, abs(map_x[j, i] / w - ref_u), abs(map_y[j, i] / h - ref_v))
    assert max_err < 1e-5, f"backward remap must match VisuAlign (got {max_err})"


# --- warp_overlay ------------------------------------------------------------

# Four control points on a rectangle, each moved 5 px to the right on an 80x60
# working image. Inside the moved rectangle (x 15..75, y 10..50) the warp is
# that pure translation, so the warped overlay shows the atlas content of 5
# columns to the left.
_SHIFT_SRC = np.array([[10.0, 10.0], [70.0, 10.0], [10.0, 50.0], [70.0, 50.0]])
_SHIFT_DST = _SHIFT_SRC + np.array([5.0, 0.0])
_SHIFT_INSIDE = (slice(15, 45), slice(20, 70))  # rows, cols well inside the rectangle


def _bar_overlay(kind: str) -> np.ndarray:
    """60x80 overlay: a vertical bar at columns 35..44 and a dimmer row band."""
    gray = np.zeros((60, 80), dtype=np.uint8)
    gray[20:25, :] = 100
    gray[:, 35:45] = 255
    if kind == "gray":
        return gray
    if kind == "rgb":
        return np.dstack([gray, gray // 2, 255 - gray])
    if kind == "rgba":
        return np.dstack([gray, gray // 2, 255 - gray, gray])
    assert kind == "float32"
    return np.dstack([gray, gray // 2, 255 - gray]).astype(np.float32) / 255.0


@pytest.mark.parametrize("kind", ["gray", "rgb", "rgba", "float32"])
def test_warp_overlay_moves_content_with_the_control_points(kind):
    overlay = _bar_overlay(kind)

    warped = warp_overlay(overlay, _SHIFT_SRC, _SHIFT_DST, 80, 60)

    assert warped.shape == overlay.shape
    assert warped.dtype == overlay.dtype
    expected = np.roll(overlay, 5, axis=1)  # every column 5 px to the right
    np.testing.assert_allclose(warped[_SHIFT_INSIDE], expected[_SHIFT_INSIDE], atol=1e-4)
    # The bar really moved: it now starts at column 40, not 35.
    assert not np.array_equal(warped[_SHIFT_INSIDE], overlay[_SHIFT_INSIDE])


def test_warp_overlay_interpolates_linearly_except_rgba():
    # A half-pixel shift samples midway between the bar's edge pixels (0 and
    # 255). Gray and RGB overlays blend them; an RGBA atlas overlay must not,
    # or region colours and outline opacity would fade at every edge.
    dst = _SHIFT_SRC + np.array([0.5, 0.0])

    gray = warp_overlay(_bar_overlay("gray"), _SHIFT_SRC, dst, 80, 60)
    assert gray[30, 35] in (127, 128)
    assert gray[30, 40] == 255

    rgba = warp_overlay(_bar_overlay("rgba"), _SHIFT_SRC, dst, 80, 60)
    assert set(np.unique(rgba[30, 25:55, 0])) == {0, 255}  # colour
    assert set(np.unique(rgba[30, 25:55, 3])) == {0, 255}  # opacity


@pytest.mark.parametrize("cps", ["none", "src_equals_dst"])
def test_warp_overlay_without_displacement_returns_an_equal_copy(cps):
    overlay = _bar_overlay("rgb")
    src = np.zeros((0, 2)) if cps == "none" else _SHIFT_SRC

    warped = warp_overlay(overlay, src, src.copy(), 80, 60)

    np.testing.assert_array_equal(warped, overlay)
    assert warped is not overlay


# --- point warps -------------------------------------------------------------

_POINT_WARPS = [warp_points_atlas_to_section, warp_points_section_to_atlas]

# Three control points in working pixels of a 48x32 image.
_CP_SRC = np.array([[10.0, 8.0], [30.0, 20.0], [40.0, 12.0]])
_CP_DST = np.array([[14.0, 6.0], [26.0, 24.0], [38.0, 16.0]])


@pytest.mark.parametrize("warp", _POINT_WARPS)
@pytest.mark.parametrize("cps", ["none", "src_equals_dst"])
def test_point_warps_are_the_identity_without_displacement(warp, cps):
    """Also outside the frame: nothing is clipped (#88)."""
    src = np.empty((0, 2)) if cps == "none" else _CP_SRC
    pts = np.array([[0.25, 0.75], [0.5, 0.5], [1.05, -0.02]])
    np.testing.assert_array_equal(warp(pts, src, src.copy(), 48, 32), pts)


@pytest.mark.parametrize("warp", _POINT_WARPS)
def test_point_warps_pass_points_outside_the_convex_hull_through(warp):
    # The corner anchors sit 10% outside the frame; beyond them there is no
    # triangle, and the point is returned as it came.
    pts = np.array([[-0.4, 0.5], [1.5, 0.5], [0.5, 1.2]])
    np.testing.assert_array_equal(warp(pts, _CP_SRC, _CP_DST, 48, 32), pts)


@pytest.mark.parametrize("warp", [warp_points_atlas_to_section, warp_points_section_to_atlas])
def test_point_warps_map_a_point_the_same_with_or_without_outside_points(warp):
    # All points inside the hull take a shortcut in the evaluator; it must give
    # exactly what the general path gives when a point outside is mixed in.
    inside = np.random.default_rng(0).uniform(0.0, 1.0, (200, 2))
    mixed = np.vstack([inside, [[1.5, 0.5]]])

    alone = warp(inside, _CP_SRC, _CP_DST, 48, 32)
    together = warp(mixed, _CP_SRC, _CP_DST, 48, 32)

    np.testing.assert_array_equal(alone, together[:-1])


# Four anchors on a 48 x 32 frame, all moved by (4.8, -6.4) px: (0.1, -0.2) of the frame.
_SQUARE = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]) * [48.0, 32.0]
_MOVED = _SQUARE + np.array([4.8, -6.4])
_SHIFT = np.array([0.1, -0.2])


@pytest.mark.parametrize(
    ("warp", "pts", "sign"),
    [
        (warp_points_atlas_to_section, [[0.5, 0.5], [0.3, 0.4]], 1.0),
        (warp_points_section_to_atlas, [[0.5, 0.5], [0.4, 0.4]], -1.0),
    ],
    ids=["atlas_to_section", "section_to_atlas"],
)
def test_point_warps_follow_a_translation(warp, pts, sign):
    """A pure translation of the section anchors shifts atlas points by the same
    amount; the other direction moves section points back by it."""
    pts = np.array(pts)
    out = warp(pts, _SQUARE, _MOVED, 48, 32)
    np.testing.assert_allclose(out, pts + sign * _SHIFT, atol=1e-9)


def _grid(n_x: int, n_y: int) -> np.ndarray:
    """(n_x * n_y, 2) normalised points spread over the frame, none on its edge."""
    xs, ys = np.meshgrid((np.arange(n_x) + 0.5) / n_x, (np.arange(n_y) + 0.5) / n_y)
    return np.column_stack([xs.ravel(), ys.ravel()])


# Five control points on a 120x80 image. Their section and atlas positions
# triangulate differently, which is what #116 needs to show.
_MESH_SRC = np.array([[101.0, 41.0], [63.0, 61.0], [96.0, 31.0], [12.0, 68.0], [68.0, 39.0]])
_MESH_DST = np.array([[100.0, 33.0], [61.0, 58.0], [103.0, 20.0], [22.0, 62.0], [70.0, 43.0]])

# Three control points that fold the warp of a wide (240x80) image.
_FOLD_SRC = np.array([[41.0, 43.0], [43.0, 49.0], [87.0, 26.0]])
_FOLD_DST = np.array([[50.0, 40.0], [109.0, 32.0], [92.0, 55.0]])


def test_atlas_to_section_inverts_section_to_atlas():
    """#116: between the control points too, not only at them."""
    assert len(folded_triangles(_MESH_SRC, _MESH_DST, 120, 80)) == 0
    wh = np.array([120.0, 80.0])
    section = np.vstack([_grid(60, 40), _MESH_DST / wh])

    atlas = warp_points_section_to_atlas(section, _MESH_SRC, _MESH_DST, 120, 80)
    back = warp_points_atlas_to_section(atlas, _MESH_SRC, _MESH_DST, 120, 80)

    # A control point's section position maps to its atlas position...
    np.testing.assert_allclose(atlas[-len(_MESH_SRC) :], _MESH_SRC / wh, atol=1e-9)
    # ...and every point comes back to where it started.
    np.testing.assert_allclose(back, section, atol=1e-9)


def test_atlas_to_section_returns_the_nearest_position_in_a_fold():
    """In a fold several section positions map to one atlas point."""
    assert len(folded_triangles(_FOLD_SRC, _FOLD_DST, 240, 80)) > 0
    section = _grid(120, 40)

    atlas = warp_points_section_to_atlas(section, _FOLD_SRC, _FOLD_DST, 240, 80)
    back = warp_points_atlas_to_section(atlas, _FOLD_SRC, _FOLD_DST, 240, 80)

    # The position returned does map to the atlas point...
    again = warp_points_section_to_atlas(back, _FOLD_SRC, _FOLD_DST, 240, 80)
    np.testing.assert_allclose(again, atlas, atol=1e-9)
    # ...and is no farther from it, in working pixels, than the one it came from.
    px = np.array([240.0, 80.0])
    returned = np.linalg.norm((back - atlas) * px, axis=1)
    original = np.linalg.norm((section - atlas) * px, axis=1)
    assert (returned <= original + 1e-9).all()
    # In the fold that is another position than the original one.
    assert (returned < original - 1.0).any()


def test_atlas_to_section_follows_triangles_beyond_the_corner_anchors():
    """Imported markers can lie far outside the image; the mesh then reaches there."""
    src = np.array([[-96.0, 24.0], [-60.0, 64.0], [-48.0, 16.0]])
    dst = np.array([[-90.0, 20.0], [-54.0, 66.0], [-50.0, 10.0]])
    wh = np.array([120.0, 80.0])
    inside_the_triangle = dst.mean(axis=0, keepdims=True) / wh

    atlas = warp_points_section_to_atlas(inside_the_triangle, src, dst, 120, 80)
    np.testing.assert_allclose(atlas, src.mean(axis=0, keepdims=True) / wh, atol=1e-9)
    back = warp_points_atlas_to_section(atlas, src, dst, 120, 80)
    np.testing.assert_allclose(back, inside_the_triangle, atol=1e-9)


@pytest.mark.parametrize("warp", _POINT_WARPS)
def test_a_nan_point_passes_through_alone(warp):
    """It must not stop the points around it from being warped."""
    pts = _grid(12, 8)
    with_nan = np.insert(pts, 40, np.nan, axis=0)

    out = warp(with_nan, _MESH_SRC, _MESH_DST, 120, 80)

    assert np.isnan(out[40]).all()
    expected = warp(pts, _MESH_SRC, _MESH_DST, 120, 80)
    assert not np.allclose(expected, pts)
    np.testing.assert_array_equal(np.delete(out, 40, axis=0), expected)


def test_point_warp_extrapolates_past_the_frame_like_the_overlay():
    """#88: near the edge the point warp follows the overlay, not the clamped frame.

    Control point (95, 50) -> (85, 50) on a 100x100 section pulls atlas content
    from beyond the right edge into the frame. The overlay remap samples the
    atlas at x = 102.2 for s = 0.97; the point warp used to return u = 1.0.
    """
    src = np.array([[95.0, 50.0]])
    dst = np.array([[85.0, 50.0]])
    uv = warp_points_section_to_atlas(np.array([[0.97, 0.5]]), src, dst, 100, 100)
    map_x, _ = build_backward_remap(100, 100, src, dst, 100, 100)
    assert uv[0, 0] > 1.0
    assert uv[0, 0] * 100 == pytest.approx(float(map_x[50, 97]), abs=1e-4)


def test_point_warp_and_overlay_remap_agree_at_every_pixel():
    """One evaluator: the remap is the point warp sampled on the pixel grid."""
    rng = np.random.default_rng(7)
    work_w, work_h = 120, 80
    src = rng.uniform(0.05, 0.95, (8, 2)) * [work_w, work_h]
    dst = src + rng.normal(0, 6, src.shape)
    map_x, map_y = build_backward_remap(work_h, work_w, src, dst, work_w, work_h)
    cols, rows = np.meshgrid(np.arange(work_w) / work_w, np.arange(work_h) / work_h)
    st = np.column_stack([cols.ravel(), rows.ravel()])
    uv = warp_points_section_to_atlas(st, src, dst, work_w, work_h)
    np.testing.assert_allclose(map_x.ravel(), uv[:, 0] * work_w, atol=1e-3)
    np.testing.assert_allclose(map_y.ravel(), uv[:, 1] * work_h, atol=1e-3)


# ---------------------------------------------------------------------------
# folded_triangles
# ---------------------------------------------------------------------------


_STILL = np.array([[20.0, 20.0], [80.0, 20.0], [50.0, 80.0]])
_TRIANGLE = np.array([[40.0, 50.0], [60.0, 50.0], [50.0, 30.0]])


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        (np.zeros((0, 2)), np.zeros((0, 2))),
        (_STILL, _STILL),
        (_TRIANGLE + np.array([3.0, -2.0]), _TRIANGLE),
    ],
    ids=["no_control_points", "points_that_do_not_move", "a_small_shift"],
)
def test_nothing_folds_without_a_crossing(src, dst):
    assert folded_triangles(src, dst, 100, 100).shape == (0, 3)


def test_two_points_that_swap_sides_fold_the_triangles_between_them():
    # In the section the points are left/right; in the atlas they are right/left.
    dst = np.array([[40.0, 50.0], [60.0, 50.0]])
    src = dst[::-1]
    folded = folded_triangles(src, dst, 100, 100)
    assert len(folded) > 0
    # Every folded triangle uses both points; its third vertex is a corner anchor.
    for triangle in folded:
        assert {0, 1} <= set(triangle.tolist())
        assert (triangle < 0).sum() == 1


def _orientation_after_warp(src, dst, width, height, centre_norm) -> float:
    """Sign of the area of a small triangle at ``centre_norm`` once warped to the atlas."""
    small = np.array(centre_norm) + 1e-3 * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    a, b, c = warp_points_section_to_atlas(small, src, dst, width, height)
    return float(np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))


@pytest.mark.parametrize(("width", "height", "folds"), [(400, 100, True), (100, 100, False)])
def test_folds_are_found_on_the_mesh_the_warp_uses(width, height, folds):
    """The same points fold a wide frame and not a square one: the mesh differs."""
    wh = np.array([width, height], dtype=np.float64)
    dst_norm = np.array([[0.5, 0.3], [0.6, 0.5], [0.5, 0.7], [0.4, 0.5]])
    src_norm = dst_norm.copy()
    src_norm[1] = [0.47, 0.5]
    src, dst = src_norm * wh, dst_norm * wh

    folded = folded_triangles(src, dst, width, height)

    assert (len(folded) > 0) == folds
    # The warp itself mirrors the section there, or does not.
    centre = dst_norm[[0, 1, 2]].mean(axis=0)
    assert _orientation_after_warp(src, dst, width, height, centre) == (-1.0 if folds else 1.0)


def test_two_section_points_on_one_atlas_point_fold_the_warp():
    dst = np.array([[40.0, 50.0], [60.0, 50.0], [50.0, 30.0]])
    src = dst.copy()
    src[1] = src[0]
    folded = folded_triangles(src, dst, 100, 100)
    assert len(folded) > 0
    assert all({0, 1} <= set(triangle.tolist()) for triangle in folded)
