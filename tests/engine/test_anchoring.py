"""Tests for engine/anchoring.py."""

import math

import numpy as np
import pytest

from fakes import make_section
from verso.engine.anchoring import (
    anchoring_center,
    anchoring_to_vectors,
    atlas_to_normalized,
    clamp_inplane_rotation,
    clamp_rotation_to_max_tilt,
    infer_interpolation_axis,
    initialize_default_anchorings,
    is_valid_plane,
    make_atlas_sample_grid,
    normalized_to_atlas,
    pack_series_anchoring,
    plane_tilt_deg,
    propagate_series_anchorings,
    rotate_anchoring,
    scale_anchoring,
    series_default_anchoring,
    set_center_position_along_axis,
    set_position_along_axis,
    tilt_plane_about_atlas_axis,
    unpack_series_anchoring,
    vectors_to_anchoring,
)
from verso.engine.constants import SUPPORTED_ATLASES
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint

# Horizontal plane in the Allen Mouse 25 µm atlas (illustrative — not exact):
# u along LR, v along AP, so the normal is along DV.
SAMPLE_ANCHORING = [
    # origin: left-top corner of the section in voxel space
    0.0,
    160.0,
    228.0,
    # u: moves 456 voxels along x (LR)
    456.0,
    0.0,
    0.0,
    # v: moves 320 voxels along y (AP)
    0.0,
    320.0,
    0.0,
]

# Allen mouse 25 µm annotation shape (AP, DV, LR), and a working image size
# whose default coronal plane spans the atlas: u = 456 along LR, v = 320 along DV.
ATLAS_SHAPE = (528, 320, 456)
SIZE = (1000, 800)


def _coronal(ap: float) -> list[float]:
    """Upright coronal plane at AP ``ap``, spanning the atlas, centred in LR and DV."""
    return [0.0, ap, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]


def _centers(anchorings) -> np.ndarray:
    """Plane centres ``o + (u + v) / 2``, one row per anchoring."""
    a = np.asarray(anchorings, dtype=np.float64)
    return a[:, 0:3] + (a[:, 3:6] + a[:, 6:9]) / 2.0


def _sections(planes, *, slice_indices=None, sizes=None):
    """Sections ``s1..sN``; a ``None`` plane leaves that section unaligned."""
    n = len(planes)
    slice_indices = slice_indices or list(range(1, n + 1))
    sizes = sizes or [SIZE] * n
    return [
        make_section(f"s{i + 1}", slice_indices[i], plane=planes[i], work=sizes[i])
        for i in range(n)
    ]


def _set_manual_edit(section, plane) -> None:
    """Give ``section`` a hand-placed plane that was never saved."""
    section.alignment = Alignment(
        current_anchoring=list(plane), status=AlignmentStatus.IN_PROGRESS, source="manual"
    )


# ---------------------------------------------------------------------------
# anchoring_to_vectors / vectors_to_anchoring / anchoring_center
# ---------------------------------------------------------------------------


def test_anchoring_splits_into_origin_u_v_and_packs_back():
    o, u, v = anchoring_to_vectors(SAMPLE_ANCHORING)
    np.testing.assert_array_equal(o, [0.0, 160.0, 228.0])
    np.testing.assert_array_equal(u, [456.0, 0.0, 0.0])
    np.testing.assert_array_equal(v, [0.0, 320.0, 0.0])
    assert vectors_to_anchoring(o, u, v) == SAMPLE_ANCHORING


def test_anchoring_to_vectors_wrong_length():
    with pytest.raises(ValueError):
        anchoring_to_vectors([1.0] * 8)


def test_anchoring_center_is_the_middle_of_the_plane():
    np.testing.assert_allclose(anchoring_center(SAMPLE_ANCHORING), [228.0, 320.0, 228.0])


@pytest.mark.parametrize(
    "anchoring",
    [
        None,
        [],
        [0.0] * 9,
        [1.0] * 8,  # wrong length
        [5.0, 5.0, 5.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],  # u ∥ v: degenerate
        [5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # zero u: degenerate
        [0.0, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0, 1.0, 0.0],
    ],
)
def test_is_valid_plane_rejects_missing_or_degenerate(anchoring):
    assert not is_valid_plane(anchoring)


def test_is_valid_plane_accepts_a_real_plane():
    assert is_valid_plane(SAMPLE_ANCHORING)
    assert is_valid_plane(np.asarray(SAMPLE_ANCHORING))


def test_infer_interpolation_axis_recovers_plane():
    # u/v span the in-plane axes; the slicing axis is the perpendicular one.
    coronal = [10, 10, 10, 5, 0, 0, 0, 0, 5]  # u=ML, v=DV → normal AP (1)
    sagittal = [10, 10, 10, 0, 5, 0, 0, 0, 5]  # u=AP, v=DV → normal ML (0)
    horizontal = [10, 10, 10, 5, 0, 0, 0, 5, 0]  # u=ML, v=AP → normal DV (2)
    assert infer_interpolation_axis([coronal]) == 1
    assert infer_interpolation_axis([sagittal]) == 0
    assert infer_interpolation_axis([horizontal]) == 2
    # A whole series votes together; unanchored/degenerate planes are ignored.
    assert infer_interpolation_axis([sagittal, sagittal, [0.0] * 9]) == 0
    # Nothing usable → the default (coronal / AP).
    assert infer_interpolation_axis([[0.0] * 9]) == 1
    assert infer_interpolation_axis([], default=2) == 2


# ---------------------------------------------------------------------------
# normalized_to_atlas / atlas_to_normalized
# ---------------------------------------------------------------------------


def test_normalized_to_atlas_maps_the_frame_onto_the_plane():
    np.testing.assert_allclose(normalized_to_atlas(0.0, 0.0, SAMPLE_ANCHORING), [0, 160, 228])
    np.testing.assert_allclose(normalized_to_atlas(1.0, 1.0, SAMPLE_ANCHORING), [456, 480, 228])
    np.testing.assert_allclose(normalized_to_atlas(0.25, 0.5, SAMPLE_ANCHORING), [114, 320, 228])


def test_atlas_to_normalized_inverts_and_projects_off_plane_points():
    assert atlas_to_normalized([114.0, 320.0, 228.0], SAMPLE_ANCHORING) == pytest.approx(
        (0.25, 0.5)
    )
    # 50 voxels off the plane along its normal (DV): projected straight down.
    assert atlas_to_normalized([114.0, 320.0, 278.0], SAMPLE_ANCHORING) == pytest.approx(
        (0.25, 0.5)
    )


# ---------------------------------------------------------------------------
# set_position_along_axis
# ---------------------------------------------------------------------------


def test_set_position_along_axis_moves_only_that_origin_component():
    new_anch = set_position_along_axis(SAMPLE_ANCHORING, voxel=300.0, axis=2)
    np.testing.assert_allclose(new_anch, [0, 160, 300, 456, 0, 0, 0, 320, 0])


def test_set_center_position_along_axis_moves_midpoint_only():
    # Centre along AP is 20 + (12 + 18) / 2 = 35; moving it to 75 shifts o by 40.
    tilted = [10.0, 20.0, 30.0, 100.0, 12.0, 0.0, 0.0, 18.0, 80.0]
    new_anch = set_center_position_along_axis(tilted, voxel=75.0, axis=1)
    np.testing.assert_allclose(new_anch, [10, 60, 30, 100, 12, 0, 0, 18, 80])


# ---------------------------------------------------------------------------
# rotate_anchoring
# ---------------------------------------------------------------------------


def test_rotate_quarter_turn_spins_u_toward_minus_v_rigidly():
    # Documented direction: a positive angle spins u toward -v (and v toward +u).
    # Lengths are kept (|u| stays 456, |v| stays 320): a rigid spin, not a
    # rotation in the raw u/v basis, which would swap the two lengths.
    rotated = rotate_anchoring(SAMPLE_ANCHORING, math.pi / 2, pivot_s=0.0, pivot_t=0.0)
    np.testing.assert_allclose(rotated, [0, 160, 228, 0, -456, 0, 320, 0, 0], atol=1e-9)


@pytest.mark.parametrize("pivot", [(0.5, 0.5), (0.0, 0.0), (1.0, 0.25)])
def test_rotate_keeps_the_pivot_fixed_in_atlas_space(pivot):
    rotated = rotate_anchoring(SAMPLE_ANCHORING, math.pi / 4, *pivot)
    np.testing.assert_allclose(
        normalized_to_atlas(*pivot, rotated),
        normalized_to_atlas(*pivot, SAMPLE_ANCHORING),
        atol=1e-9,
    )


def test_rotate_default_pivot_is_the_plane_centre():
    rotated = rotate_anchoring(SAMPLE_ANCHORING, math.pi / 3)
    np.testing.assert_allclose(_centers([rotated])[0], [228.0, 320.0, 228.0], atol=1e-9)


# ---------------------------------------------------------------------------
# scale_anchoring
# ---------------------------------------------------------------------------


def test_scale_uniform_about_the_centre():
    # u and v double; the centre (228, 320, 228) stays put.
    scaled = scale_anchoring(SAMPLE_ANCHORING, 2.0)
    np.testing.assert_allclose(scaled, [-228, 0, 228, 912, 0, 0, 0, 640, 0])


def test_scale_per_axis_about_a_given_pivot():
    # Pivot (1, 0) is the top-right corner (456, 160, 228): u doubles away from
    # it, v halves, and the corner does not move.
    scaled = scale_anchoring(SAMPLE_ANCHORING, 2.0, 0.5, pivot_s=1.0, pivot_t=0.0)
    np.testing.assert_allclose(scaled, [-456, 160, 228, 912, 0, 0, 0, 160, 0])


# ---------------------------------------------------------------------------
# series_default_anchoring
# ---------------------------------------------------------------------------


def test_series_default_anchoring_uses_series_stretch():
    anchoring = series_default_anchoring(
        image_width=500,
        image_height=400,
        max_width=1000,
        max_height=800,
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
    )

    o, u, v = anchoring_to_vectors(anchoring)
    np.testing.assert_allclose(u, [228.0, 0.0, 0.0])
    np.testing.assert_allclose(v, [0.0, 0.0, 160.0])
    np.testing.assert_allclose(o, [114.0, 264.0, 80.0])


@pytest.mark.parametrize(
    "axis, expected",
    [
        (0, [228, 0, 0, 0, 528, 0, 0, 0, 320]),  # sagittal: u along AP, v along DV
        (1, [0, 264, 0, 456, 0, 0, 0, 0, 320]),  # coronal: u along ML, v along DV
        (2, [0, 0, 160, 456, 0, 0, 0, 528, 0]),  # horizontal: u along ML, v along AP
    ],
)
def test_series_default_anchoring_for_each_axis(axis, expected):
    anchoring = series_default_anchoring(
        image_width=1000,
        image_height=800,
        max_width=1000,
        max_height=800,
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=axis,
    )
    np.testing.assert_allclose(anchoring, expected)


def test_pack_unpack_series_anchoring():
    # Midpoint, unit u and v, and stretch per image pixel (456/1000, 320/800).
    unpacked = [456, 527, 160, 1, 0, 0, 0, 0, -1, 0.456, 0.4]
    anchoring = pack_series_anchoring(unpacked, image_width=1000, image_height=800)
    np.testing.assert_allclose(anchoring, [228, 527, 320, 456, 0, 0, 0, 0, -320])

    restored = unpack_series_anchoring(anchoring, image_width=1000, image_height=800)
    np.testing.assert_allclose(restored, unpacked)


# ---------------------------------------------------------------------------
# propagate_series_anchorings
# ---------------------------------------------------------------------------


def test_coronal_series_initializes_ap_endpoints():
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
    )
    # A tenth of the axis (SERIES_END_MARGIN) inside the volume at each end.
    np.testing.assert_allclose(anchorings, [_coronal(474.3), _coronal(263.5), _coronal(52.7)])


def test_coronal_series_can_reverse_ap_proposal():
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        reverse_axis=True,
    )
    np.testing.assert_allclose(_centers(anchorings)[:, 1], [52.7, 263.5, 474.3])


def test_coronal_series_uses_slice_indices_not_list_indices():
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[30, 10, 20],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
    )
    # Returned in input order: slice 30 is last in the series, slice 10 first.
    np.testing.assert_allclose(_centers(anchorings)[:, 1], [52.7, 474.3, 263.5])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_series_endpoints_span_the_slicing_axis_and_are_centred_in_plane(axis):
    qn_dims = np.array([456.0, 528.0, 320.0])  # (ML, AP, DV)
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 2,
        slice_indices=[1, 2],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=axis,
    )
    # First section near the far end of the slicing axis, second near 0, each a
    # tenth of the axis inside the volume; both at the atlas midpoint of the two
    # in-plane axes.
    expected = np.tile(qn_dims / 2.0, (2, 1))
    top = qn_dims[axis] - 1
    expected[:, axis] = [0.9 * top, 0.1 * top]
    np.testing.assert_allclose(_centers(anchorings), expected)


@pytest.mark.parametrize(
    "keyframe_at, reverse_axis, expected_ap",
    [
        (1, False, [474.3, 300.0, 52.7]),  # both series ends are synthesized
        (1, True, [52.7, 300.0, 474.3]),
        (0, False, [300.0, 176.35, 52.7]),  # the keyframe is the first control
        (2, False, [474.3, 387.15, 300.0]),  # the keyframe is the last control
    ],
)
def test_one_keyframe_series_runs_from_the_keyframe_to_the_series_ends(
    keyframe_at, reverse_axis, expected_ap
):
    stored = [None, None, None]
    stored[keyframe_at] = _coronal(300.0)
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=stored,
        reverse_axis=reverse_axis,
    )
    np.testing.assert_allclose(_centers(anchorings)[:, 1], expected_ap)


@pytest.mark.parametrize(
    "keyframe_ap, expected_ap", [(500.0, [527.0, 500.0, 52.7]), (20.0, [474.3, 20.0, 0.0])]
)
def test_a_keyframe_inside_an_end_margin_keeps_that_end_on_the_outermost_plane(
    keyframe_ap, expected_ap
):
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[None, _coronal(keyframe_ap), None],
    )
    np.testing.assert_allclose(_centers(anchorings)[:, 1], expected_ap)


def test_series_ends_beyond_the_keyframes_follow_their_regression_line():
    # Keyframes at slices 2, 3, 4 with AP 400, 310, 200: the least-squares line
    # is AP = 303.33 - 100 * (slice - 3), so the open ends land on 503.33 and
    # 103.33 (extending the nearest pair instead would give 490 and 90).
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 5,
        slice_indices=[1, 2, 3, 4, 5],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[None, _coronal(400.0), _coronal(310.0), _coronal(200.0), None],
    )
    np.testing.assert_allclose(
        anchorings,
        [
            _coronal(1510.0 / 3.0),
            _coronal(400.0),
            _coronal(310.0),
            _coronal(200.0),
            _coronal(310.0 / 3.0),
        ],
        atol=1e-9,
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("center_proposals", [True, False])
def test_series_ends_beyond_the_keyframes_keep_the_nearest_tilt_and_size(axis, center_proposals):
    # Neighbouring keyframes 3 and 6 degrees tilted, 100 % and 95 % in size.
    # Extending those differences to the series ends gave edge-on planes (#119).
    u_axis, v_axis = (i for i in range(3) if i != axis)

    def keyframe(position, tilt_deg, size):
        unpacked = [200.0] * 3 + [0.0] * 6 + [0.4 * size, 0.3 * size]
        unpacked[axis] = position
        unpacked[3 + u_axis] = 1.0
        unpacked[6 + v_axis] = np.cos(np.radians(tilt_deg))
        unpacked[6 + axis] = np.sin(np.radians(tilt_deg))
        return pack_series_anchoring(unpacked, *SIZE)

    stored = [None] * 40
    stored[18], stored[19] = keyframe(150.0, 3.0, 1.0), keyframe(148.0, 6.0, 0.95)
    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 40,
        slice_indices=list(range(40)),
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=axis,
        stored_anchorings=stored,
        center_proposals=center_proposals,
    )

    # u and v, so tilt and size, are those of the nearest keyframe...
    for i, anchoring in enumerate(anchorings):
        np.testing.assert_allclose(anchoring[3:], stored[18 if i <= 18 else 19][3:], atol=1e-9)
    # ...while the position keeps its step of -2 voxels per section.
    np.testing.assert_allclose(_centers(anchorings)[:, axis], 150.0 - 2.0 * (np.arange(40) - 18))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "atlas_shape",
    [a.shape for a in SUPPORTED_ATLASES] + [(700, 300, 200)],  # and one of other proportions
)
@pytest.mark.parametrize("direction", [1, -1])
def test_a_series_that_would_leave_the_atlas_ends_inside_it(axis, atlas_shape, direction):
    ap, dv, lr = atlas_shape
    dims = (lr, ap, dv)
    u_axis, v_axis = (i for i in range(3) if i != axis)
    top = dims[axis] - 1

    def keyframe(position):
        unpacked = [d / 2.0 for d in dims] + [0.0] * 6 + [dims[u_axis] / 1000, dims[v_axis] / 800]
        unpacked[axis], unpacked[3 + u_axis], unpacked[6 + v_axis] = position, 1.0, 1.0
        return pack_series_anchoring(unpacked, *SIZE)

    # A tenth of the axis apart: ten times too coarse for 40 sections.
    stored = [None] * 40
    stored[18], stored[19] = keyframe(0.5 * top), keyframe((0.5 + 0.1 * direction) * top)
    positions = _centers(
        propagate_series_anchorings(
            image_sizes=[SIZE] * 40,
            slice_indices=list(range(40)),
            atlas_shape=atlas_shape,
            interpolation_axis=axis,
            stored_anchorings=stored,
        )
    )[:, axis]

    ends = np.array([0.1, 0.9]) * top
    np.testing.assert_allclose(positions[[0, -1]], ends[::direction])
    # Spread evenly on each side: no two sections share a position.
    assert np.all(np.diff(positions) * direction > 0)
    np.testing.assert_allclose(np.diff(positions[:19]), np.diff(positions[:2])[0])
    np.testing.assert_allclose(np.diff(positions[19:]), np.diff(positions[-2:])[0])


def test_duplicate_serial_takes_the_keyframes_position_but_is_upright_and_centred():
    # Keyframe: off-centre (midpoint LR 120, DV 90), spun 20° in plane.
    c, s = math.cos(math.radians(20.0)), math.sin(math.radians(20.0))
    keyframe = pack_series_anchoring([120, 300, 90, c, 0, s, -s, 0, c, 0.456, 0.4], *SIZE)

    anchorings = propagate_series_anchorings(
        image_sizes=[(800, 600), SIZE, SIZE],
        slice_indices=[10, 10, 11],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[None, keyframe, None],
    )

    # The 800x600 sibling: AP 300 like the keyframe, same stretch per pixel
    # (u = 0.456 * 800, v = 0.4 * 600), but upright and centred on (228, 160).
    np.testing.assert_allclose(
        anchorings[0], [45.6, 300.0, 40.0, 364.8, 0, 0, 0, 0, 240.0], atol=1e-9
    )
    np.testing.assert_allclose(anchorings[1], keyframe)


def test_coronal_series_same_serial_same_ap_with_different_sizes():
    """Sections sharing a serial get the same AP position regardless of image size."""
    anchorings = propagate_series_anchorings(
        image_sizes=[(800, 600), (1000, 800), (600, 400)],
        slice_indices=[10, 10, 10],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
    )
    np.testing.assert_allclose(_centers(anchorings)[:, 1], [474.3, 474.3, 474.3])


def test_coronal_series_centers_generated_proposals_from_off_center_keyframes():
    off_center_left = pack_series_anchoring([120, 500, 90, 1, 0, 0, 0, 0, 1, 0.456, 0.4], *SIZE)
    off_center_right = pack_series_anchoring([340, 100, 250, 1, 0, 0, 0, 0, 1, 0.456, 0.4], *SIZE)

    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[off_center_left, None, off_center_right],
    )

    np.testing.assert_allclose(anchorings[1], _coronal(300.0))
    np.testing.assert_allclose(anchorings[0], off_center_left)
    np.testing.assert_allclose(anchorings[2], off_center_right)


def test_center_proposals_off_interpolates_the_in_plane_position_too():
    off_center_left = pack_series_anchoring([120, 500, 90, 1, 0, 0, 0, 0, 1, 0.456, 0.4], *SIZE)
    off_center_right = pack_series_anchoring([340, 100, 250, 1, 0, 0, 0, 0, 1, 0.456, 0.4], *SIZE)

    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[off_center_left, None, off_center_right],
        center_proposals=False,
    )
    np.testing.assert_allclose(_centers(anchorings)[1], [230.0, 300.0, 170.0])


@pytest.mark.parametrize(
    "axis, u_unit, v_unit",
    [
        (1, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),  # coronal
        (0, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),  # sagittal
    ],
)
def test_proposals_are_upright_even_when_a_keyframe_is_spun_in_plane(axis, u_unit, v_unit):
    def default(voxel):
        return series_default_anchoring(*SIZE, *SIZE, ATLAS_SHAPE, axis, voxel=voxel)

    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=axis,
        stored_anchorings=[
            default(400.0),
            None,
            rotate_anchoring(default(100.0), math.radians(15)),
        ],
    )

    middle = unpack_series_anchoring(anchorings[1], *SIZE)
    np.testing.assert_allclose(middle[3:6], u_unit, atol=1e-9)
    np.testing.assert_allclose(middle[6:9], v_unit, atol=1e-9)
    assert middle[axis] == pytest.approx(250.0)


def test_proposals_keep_the_keyframes_tilt():
    # Both keyframes are tilted 18° about DV: u leans out of the coronal plane
    # (an AP component of sin 18°). That tilt is not an in-plane spin, so the
    # proposal between them keeps it.
    angle = math.radians(18.0)
    tilted = [math.cos(angle), math.sin(angle), 0.0, 0.0, 0.0, 1.0, 0.456, 0.4]
    left = pack_series_anchoring([228.0, 500.0, 160.0, *tilted], *SIZE)
    right = pack_series_anchoring([228.0, 100.0, 160.0, *tilted], *SIZE)

    anchorings = propagate_series_anchorings(
        image_sizes=[SIZE] * 3,
        slice_indices=[1, 2, 3],
        atlas_shape=ATLAS_SHAPE,
        interpolation_axis=1,
        stored_anchorings=[left, None, right],
    )

    np.testing.assert_allclose(
        unpack_series_anchoring(anchorings[1], *SIZE), [228.0, 300.0, 160.0, *tilted], atol=1e-9
    )


# ---------------------------------------------------------------------------
# initialize_default_anchorings: the default proposals of a project's sections
# ---------------------------------------------------------------------------


def test_initialize_default_anchorings_fills_unsaved_sections_between_saved_keyframes():
    first, middle, last = _sections([_coronal(500.0), None, _coronal(100.0)])

    # Passed out of series order: the series runs by slice_index.
    initialize_default_anchorings(
        [last, first, middle], atlas_shape=ATLAS_SHAPE, interpolation_axis=1
    )

    np.testing.assert_allclose(middle.alignment.current_anchoring, _coronal(300.0))
    assert middle.alignment.status == AlignmentStatus.IN_PROGRESS
    assert middle.alignment.source == "series_interpolation"
    assert not middle.alignment.is_registered
    # The saved keyframes are left alone.
    assert first.alignment.registered_anchoring == _coronal(500.0)
    assert last.alignment.registered_anchoring == _coronal(100.0)


def test_initialize_default_anchorings_uses_each_sections_working_size():
    # The half-size section gets a half-size plane (same stretch per pixel).
    sections = _sections([_coronal(500.0), None], sizes=[SIZE, (500, 400)])

    initialize_default_anchorings(sections, atlas_shape=ATLAS_SHAPE, interpolation_axis=1)

    np.testing.assert_allclose(
        sections[1].alignment.current_anchoring, [114, 52.7, 80, 228, 0, 0, 0, 0, 160]
    )


def test_initialize_default_anchorings_preserves_manual_edits():
    manual = list(SAMPLE_ANCHORING)
    sections = _sections([None, None, None])
    _set_manual_edit(sections[1], manual)
    # A stale default proposal from an earlier run: regenerated.
    sections[2].alignment.set_auto_proposal(_coronal(77.0), source="series_interpolation")

    initialize_default_anchorings(sections, atlas_shape=ATLAS_SHAPE, interpolation_axis=1)

    # NOT_STARTED → the default proposal for the first section of the series.
    assert sections[0].alignment.status == AlignmentStatus.IN_PROGRESS
    assert sections[0].alignment.source == "series_interpolation"
    np.testing.assert_allclose(sections[0].alignment.current_anchoring, _coronal(474.3))

    assert sections[1].alignment.current_anchoring == manual
    assert sections[1].alignment.source == "manual"

    assert sections[2].alignment.source == "series_interpolation"
    np.testing.assert_allclose(sections[2].alignment.current_anchoring, _coronal(52.7))


def test_initialize_default_anchorings_keeps_a_proposal_that_carries_control_points():
    """Control points were placed on that plane: re-guessing it would move the warp."""
    sections = _sections([None, None, None])
    for section in sections[1:]:
        section.alignment.set_auto_proposal(_coronal(77.0), source="series_interpolation")
    sections[1].warp.control_points.append(ControlPoint(10.0, 10.0, 12.0, 11.0))

    initialize_default_anchorings(sections, atlas_shape=ATLAS_SHAPE, interpolation_axis=1)

    assert sections[1].alignment.current_anchoring == _coronal(77.0)
    # The same stale proposal without control points is regenerated.
    np.testing.assert_allclose(sections[2].alignment.current_anchoring, _coronal(52.7))


def test_initialize_default_anchorings_keeps_manual_edit_of_same_index_sibling():
    """A hand-placed, unsaved plane on a duplicate slice_index must survive.

    Regression: saving one section used to silently reset a same-index
    sibling's in-progress manual plane to mirror the stored one.
    """
    saved = _coronal(300.0)
    manual = rotate_anchoring(saved, math.radians(12.0))
    # Two sections share slice_index 5: one saved, one hand-edited but unsaved.
    sections = _sections([saved, None, None], slice_indices=[5, 5, 7])
    _set_manual_edit(sections[1], manual)

    initialize_default_anchorings(sections, atlas_shape=ATLAS_SHAPE, interpolation_axis=1)

    assert sections[0].alignment.registered_anchoring == saved
    # The hand-edited sibling keeps its own plane instead of mirroring the saved one.
    assert sections[1].alignment.current_anchoring == manual
    assert sections[1].alignment.source == "manual"
    # The untouched third section is seeded: one keyframe, so the end of the series.
    np.testing.assert_allclose(sections[2].alignment.current_anchoring, _coronal(52.7))


# ---------------------------------------------------------------------------
# make_atlas_sample_grid
# ---------------------------------------------------------------------------


def test_sample_grid_corners():
    w, h = 10, 8
    grid = make_atlas_sample_grid(SAMPLE_ANCHORING, out_width=w, out_height=h)
    assert grid.shape == (h, w, 3)

    # ``i / N`` convention (VisuAlign getInt32Slice): pixel i maps to fraction
    # i/N, so the first pixel sits at the origin and the last pixel stops one
    # step short of s=1 (the far edge is never sampled). NOT linspace's i/(N-1).
    # u = 456 over 10 columns → 45.6 per column; v = 320 over 8 rows → 40 per row.
    np.testing.assert_allclose(grid[0, 0], [0.0, 160.0, 228.0], atol=1e-9)
    np.testing.assert_allclose(grid[0, -1], [410.4, 160.0, 228.0], atol=1e-9)
    np.testing.assert_allclose(grid[-1, 0], [0.0, 440.0, 228.0], atol=1e-9)
    np.testing.assert_allclose(grid[-1, -1], [410.4, 440.0, 228.0], atol=1e-9)


def test_sample_grid_is_exactly_origin_plus_s_u_plus_t_v():
    # A tilted plane: the grid must match the plain formula to the last bit, so
    # the display slice, quantification and the warp keep sampling the same voxels.
    anchoring = [12.3, 160.7, 228.1, 440.2, -31.5, 12.9, 25.4, 8.6, -310.3]
    w, h = 13, 7
    o, u, v = (np.array(anchoring[i : i + 3]) for i in (0, 3, 6))
    ss, tt = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    expected = o + ss[..., np.newaxis] * u + tt[..., np.newaxis] * v

    grid = make_atlas_sample_grid(anchoring, out_width=w, out_height=h)

    np.testing.assert_array_equal(grid, expected)


# ---------------------------------------------------------------------------
# plane_tilt_deg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_plane_tilt_deg_zero_for_axis_aligned_plane(axis):
    anchoring = series_default_anchoring(*SIZE, *SIZE, ATLAS_SHAPE, axis)
    assert plane_tilt_deg(anchoring, axis) == pytest.approx(0.0, abs=1e-9)


def test_plane_tilt_deg_matches_rotation_angle():
    # Coronal default plane (axis=1): u along LR, v along DV, normal along AP.
    # Rotate v toward AP by 30° around LR; the plane should tilt by 30°.
    o = np.array([0.0, 264.0, 0.0])
    u = np.array([456.0, 0.0, 0.0])  # LR
    deg = 30.0
    a = math.radians(deg)
    v_tilted = np.array([0.0, math.sin(a) * 320.0, math.cos(a) * 320.0])
    anchoring = vectors_to_anchoring(o, u, v_tilted)
    assert plane_tilt_deg(anchoring, 1) == pytest.approx(deg, abs=1e-6)


def test_rotate_anchoring_is_in_plane_only():
    # In-plane rotation must not change the direction of the plane normal, so
    # the plane's tilt does not change (the basis for clamping tilt
    # independently of in-plane spin).
    anchoring = SAMPLE_ANCHORING
    rotated = rotate_anchoring(anchoring, math.radians(37.0))

    n0 = np.cross(*anchoring_to_vectors(anchoring)[1:])
    n1 = np.cross(*anchoring_to_vectors(rotated)[1:])
    cos = np.dot(n0, n1) / (np.linalg.norm(n0) * np.linalg.norm(n1))
    assert cos == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# tilt_plane_about_atlas_axis
# ---------------------------------------------------------------------------

# Axis-aligned coronal plane: u along LR (axis 0), v along DV (axis 2), so the
# plane normal is along AP (axis 1) → zero tilt relative to slicing axis 1.
_CORONAL_ALIGNED = _coronal(264.0)


def _spin_deg(anchoring, slicing_axis):
    """In-plane spin magnitude (deg) of ``u`` relative to axis-aligned."""
    u_axis, v_axis = sorted(i for i in (0, 1, 2) if i != slicing_axis)
    _o, u, _v = anchoring_to_vectors(anchoring)
    return abs(float(np.degrees(np.arctan2(u[v_axis], u[u_axis]))))


def test_tilt_plane_is_a_right_handed_rotation_about_the_plane_centre():
    # +90° about LR (x) takes DV (z) to -AP (-y): v = (0, 0, 320) → (0, -320, 0),
    # u (along the axis) is unchanged, and the centre (228, 264, 160) stays put.
    tilted = tilt_plane_about_atlas_axis(_CORONAL_ALIGNED, axis=0, deg=90.0)
    np.testing.assert_allclose(tilted, [0, 424, 160, 456, 0, 0, 0, -320, 0], atol=1e-9)

    # +90° about DV (z) takes LR (x) to AP (y): u = (456, 0, 0) → (0, 456, 0).
    tilted = tilt_plane_about_atlas_axis(_CORONAL_ALIGNED, axis=2, deg=90.0)
    np.testing.assert_allclose(tilted, [228, 36, 0, 0, 456, 0, 0, 0, 320], atol=1e-9)


# ---------------------------------------------------------------------------
# clamp_rotation_to_max_tilt
# ---------------------------------------------------------------------------


def test_clamp_tilt_under_limit_unchanged():
    deg = clamp_rotation_to_max_tilt(
        _CORONAL_ALIGNED, axis=0, deg=10.0, slicing_axis=1, max_tilt_deg=44.0
    )
    assert deg == pytest.approx(10.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_clamp_tilt_shortens_overshoot_to_limit(sign):
    deg = clamp_rotation_to_max_tilt(
        _CORONAL_ALIGNED, axis=0, deg=sign * 80.0, slicing_axis=1, max_tilt_deg=44.0
    )
    assert deg == pytest.approx(sign * 44.0, abs=1e-3)
    tilt = plane_tilt_deg(tilt_plane_about_atlas_axis(_CORONAL_ALIGNED, 0, deg), 1)
    assert tilt <= 44.0 + 1e-9  # never past the limit, only up to it


def test_clamp_tilt_caps_a_request_to_a_quarter_turn():
    # Tilt is only monotonic over 90°, so a larger request is cut to 90° first.
    deg = clamp_rotation_to_max_tilt(
        _CORONAL_ALIGNED, axis=0, deg=200.0, slicing_axis=1, max_tilt_deg=90.0
    )
    assert deg == pytest.approx(90.0)


def test_clamp_tilt_no_op_about_slicing_axis():
    # Rotation about the slicing axis leaves tilt unchanged, so nothing is clamped.
    deg = clamp_rotation_to_max_tilt(
        _CORONAL_ALIGNED, axis=1, deg=80.0, slicing_axis=1, max_tilt_deg=44.0
    )
    assert deg == pytest.approx(80.0)


def test_clamp_tilt_already_over_limit_only_reduces():
    over = tilt_plane_about_atlas_axis(_CORONAL_ALIGNED, axis=0, deg=60.0)
    assert plane_tilt_deg(over, 1) == pytest.approx(60.0, abs=1e-6)
    # A step that would increase tilt is rejected (→ 0); one that reduces is kept.
    assert clamp_rotation_to_max_tilt(over, 0, 10.0, 1, 44.0) == pytest.approx(0.0)
    assert clamp_rotation_to_max_tilt(over, 0, -10.0, 1, 44.0) == pytest.approx(-10.0)


# ---------------------------------------------------------------------------
# clamp_inplane_rotation
# ---------------------------------------------------------------------------

# SAMPLE_ANCHORING has u along LR, v along AP → normal along DV (slicing axis 2);
# the two in-plane axes are then (0, 1), where u is axis-aligned (spin 0).
_INPLANE_SLICING_AXIS = 2


def test_clamp_inplane_under_limit_unchanged():
    angle = math.radians(20.0)
    result = clamp_inplane_rotation(
        SAMPLE_ANCHORING, angle, _INPLANE_SLICING_AXIS, max_inplane_deg=45.0
    )
    assert result == pytest.approx(angle)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_clamp_inplane_shortens_overshoot_to_limit(sign):
    result = clamp_inplane_rotation(
        SAMPLE_ANCHORING, sign * math.radians(80.0), _INPLANE_SLICING_AXIS, max_inplane_deg=45.0
    )
    assert result == pytest.approx(sign * math.radians(45.0), abs=1e-3)
    spun = rotate_anchoring(SAMPLE_ANCHORING, result)
    assert _spin_deg(spun, _INPLANE_SLICING_AXIS) <= 45.0 + 1e-9


def test_clamp_inplane_caps_a_request_to_a_quarter_turn():
    # A fast flick must not leap across the ±180° branch cut.
    result = clamp_inplane_rotation(
        SAMPLE_ANCHORING, math.radians(200.0), _INPLANE_SLICING_AXIS, max_inplane_deg=180.0
    )
    assert result == pytest.approx(math.pi / 2.0)


def test_clamp_inplane_already_over_limit_only_reduces():
    over = rotate_anchoring(SAMPLE_ANCHORING, math.radians(60.0))
    assert _spin_deg(over, _INPLANE_SLICING_AXIS) == pytest.approx(60.0, abs=1e-6)
    # Increasing the spin is rejected (→ 0); reducing it is allowed.
    assert clamp_inplane_rotation(
        over, math.radians(10.0), _INPLANE_SLICING_AXIS, 45.0
    ) == pytest.approx(0.0)
    assert clamp_inplane_rotation(
        over, math.radians(-10.0), _INPLANE_SLICING_AXIS, 45.0
    ) == pytest.approx(math.radians(-10.0))
