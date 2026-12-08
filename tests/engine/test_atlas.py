"""Tests for engine/atlas.py: voxel selection, sampling, slices and region lookup."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import fake_atlas
from verso.engine.atlas import (
    AtlasVolume,
    _sample_voxel_indices,
    boundary_mask,
    orientation_labels,
)


def test_orientation_labels_coronal_ap():
    assert orientation_labels("AP") == {
        "top": "Dorsal",
        "bottom": "Ventral",
        "left": "Left",
        "right": "Right",
    }


def test_orientation_labels_sagittal_ml():
    assert orientation_labels("ML") == {
        "top": "Dorsal",
        "bottom": "Ventral",
        "left": "Anterior",
        "right": "Posterior",
    }


def test_orientation_labels_horizontal_dv():
    assert orientation_labels("DV") == {
        "top": "Anterior",
        "bottom": "Posterior",
        "left": "Left",
        "right": "Right",
    }


def test_orientation_labels_unknown_axis_raises():
    with pytest.raises(KeyError):
        orientation_labels("XX")


def test_orientation_labels_returns_independent_copy():
    """Callers may mutate the result without affecting later calls."""
    labels = orientation_labels("AP")
    labels["top"] = "MUTATED"
    assert orientation_labels("AP")["top"] == "Dorsal"


# --- voxel selection -----------------------------------------------------------


def test_sample_voxel_indices_ceils_ap_dv_and_floors_lr():
    """VisuAlign/QUINT floor the voxel in anchoring space; AP/DV are array-reversed
    there vs BrainGlobe, so they become ceil, while LR (shared) stays floor."""
    lr = np.array([3.2, 3.0, 3.9])
    ap = np.array([10.7, 10.0, 10.5])
    dv = np.array([5.5, 5.0, 5.1])

    lr_i, ap_i, dv_i = _sample_voxel_indices(lr, ap, dv)

    np.testing.assert_array_equal(lr_i, [3.0, 3.0, 3.0])  # floor (LR)
    np.testing.assert_array_equal(ap_i, [11.0, 10.0, 11.0])  # ceil (AP)
    np.testing.assert_array_equal(dv_i, [6.0, 5.0, 6.0])  # ceil (DV)


def test_sample_voxel_indices_snaps_float_noise_on_voxel_boundaries():
    """A coordinate a few ulps off an integer is on that voxel boundary.

    Without snapping, floor/ceil pick a neighbouring voxel depending on the
    side the warp's rounding error falls -- e.g. 32.999999999999993 instead of
    33 (seen on a real atlas, and differently in the MATLAB port).
    """
    lr = np.array([32.999999999999993, 51.000000000000007, 33.0 - 1e-6])
    ap = np.array([10.000000000000002, 9.9999999999999982, 10.0 + 1e-6])
    dv = np.array([52.000000000000014, 51.999999999999986, 52.0 - 1e-6])

    lr_i, ap_i, dv_i = _sample_voxel_indices(lr, ap, dv)

    # Noise-sized offsets snap to the integer; a real 1e-6 offset does not.
    np.testing.assert_array_equal(lr_i, [33.0, 51.0, 32.0])  # floor (LR)
    np.testing.assert_array_equal(ap_i, [10.0, 10.0, 11.0])  # ceil (AP)
    np.testing.assert_array_equal(dv_i, [52.0, 52.0, 52.0])  # ceil (DV)


# --- a small atlas for sampling, slices and region lookup -----------------------
#
# Shape (AP 4, DV 3, LR 5). On every AP slice the annotation is
#
#     DV 0:  0 0 0 0 0
#     DV 1:  7 7 0 9 9
#     DV 2:  7 7 0 9 9      (columns are LR 0..4)
#
# _WIDE_PLANE is the coronal plane at AP 2 widened by one voxel on each side
# (LR -1..6), so a 7x3 slice has one pixel per voxel, with column c reading LR
# c - 1: its first and last columns are outside the atlas.

_WIDE_PLANE = [-1.0, 2.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 3.0]


def _small_atlas():
    annotation = np.zeros((4, 3, 5), dtype=np.int32)
    annotation[:, 1:, :2] = 7
    annotation[:, 1:, 3:] = 9
    # Reference: 8 x the flat voxel index, except one odd value (to tell
    # truncation from rounding) and the maximum, 510, so the gray scale is 0.5.
    reference = (np.arange(60, dtype=np.uint16) * 8).reshape(4, 3, 5)
    reference[0, 0, 1] = 7
    reference[3, 2, 4] = 510
    return fake_atlas(
        annotation,
        reference=reference,
        hemispheres=np.broadcast_to(np.array([2, 2, 2, 1, 1], dtype=np.uint8), (4, 3, 5)),
        color_dict={0: (0, 0, 0), 7: (10, 20, 30), 9: (40, 50, 60)},
        structures={7: {"acronym": "S7", "name": "Seven", "structure_id_path": [1, 7]}},
    )


def test_sample_labels_at_floors_lr_ceils_ap_dv_and_flags_out_of_atlas():
    coords = np.array(
        [
            [1.9, 1.1, 0.1],  # LR 1, AP 2, DV 1
            [3.0, 0.0, 2.0],  # exactly on voxel (LR 3, AP 0, DV 2)
            [2.5, 3.0, 1.5],  # LR 2: the unlabelled column
            [-0.1, 1.0, 1.0],  # LR -1: outside
            [5.0, 1.0, 1.0],  # LR 5: outside
            [1.0, 3.1, 1.0],  # AP 4: outside
            [1.0, 1.0, 2.1],  # DV 3: outside
        ]
    )
    labels, in_bounds = _small_atlas().sample_labels_at(coords)

    np.testing.assert_array_equal(in_bounds, [True, True, True, False, False, False, False])
    np.testing.assert_array_equal(labels[:3], [7, 9, 0])


def test_sample_reference_at_scales_to_uint8_and_truncates():
    coords = np.array(
        [
            [1.5, 1.5, 0.2],  # voxel (AP 2, DV 1, LR 1) = 8 * 36 = 288 -> 144
            [0.0, 0.0, 0.0],  # voxel (0, 0, 0) = 0
            [1.2, 0.0, 0.0],  # voxel (0, 0, 1) = 7 -> 3.5, truncated to 3
            [4.9, 3.0, 2.0],  # voxel (3, 2, 4) = 510, the maximum -> 255
            [5.0, 1.0, 1.0],  # LR 5: outside
            [1.0, 3.1, 1.0],  # AP 4: outside
        ]
    )
    gray, in_bounds = _small_atlas().sample_reference_at(coords)

    assert gray.dtype == np.uint8
    np.testing.assert_array_equal(gray, [144, 0, 3, 255, 0, 0])
    np.testing.assert_array_equal(in_bounds, [True, True, True, True, False, False])


def test_sample_hemispheres_at_returns_the_raw_value_and_zero_outside():
    coords = np.array([[0.5, 1.0, 1.0], [2.9, 1.0, 1.0], [3.0, 1.0, 1.0], [5.0, 1.0, 1.0]])
    hemi, in_bounds = _small_atlas().sample_hemispheres_at(coords)

    assert hemi.dtype == np.uint8
    np.testing.assert_array_equal(hemi, [2, 2, 1, 0])
    np.testing.assert_array_equal(in_bounds, [True, True, True, False])


def test_slice_annotation_colours_regions_and_encodes_coverage_in_alpha():
    rgba = _small_atlas().slice_annotation(_WIDE_PLANE, 7, 3)

    assert rgba.shape == (3, 7, 4)
    assert rgba.dtype == np.uint8
    # 255 in a region, 25 inside the atlas but unlabelled, 0 outside the atlas.
    np.testing.assert_array_equal(
        rgba[..., 3],
        [
            [0, 25, 25, 25, 25, 25, 0],
            [0, 255, 255, 25, 255, 255, 0],
            [0, 255, 255, 25, 255, 255, 0],
        ],
    )
    np.testing.assert_array_equal(rgba[1, 1, :3], [10, 20, 30])  # region 7
    np.testing.assert_array_equal(rgba[2, 5, :3], [40, 50, 60])  # region 9
    np.testing.assert_array_equal(rgba[1, 3, :3], [80, 80, 80])  # unlabelled: gray
    np.testing.assert_array_equal(rgba[0, 1, :3], [80, 80, 80])


def test_slice_outline_draws_region_edges_inside_the_atlas_only():
    rgba = _small_atlas().slice_outline(_WIDE_PLANE, 7, 3, color=(1, 2, 3))

    # Edges sit on the left/top pixel of each differing pair that touches a
    # region. The atlas border (columns 0 and 6) is not outlined.
    np.testing.assert_array_equal(
        rgba[..., 3],
        [
            [0, 220, 220, 0, 220, 220, 0],
            [0, 0, 220, 220, 0, 0, 0],
            [0, 0, 220, 220, 0, 0, 0],
        ],
    )
    np.testing.assert_array_equal(rgba[0, 1, :3], [1, 2, 3])
    np.testing.assert_array_equal(rgba[0, 3], [0, 0, 0, 0])


def test_boundary_mask_marks_the_left_and_top_pixel_of_each_edge():
    labels = np.array([[1, 1, 2], [1, 1, 2], [0, 0, 0]])
    edges = boundary_mask(labels, np.ones((3, 3), dtype=bool))
    np.testing.assert_array_equal(
        edges, [[False, True, False], [True, True, True], [False, False, False]]
    )


def test_boundary_mask_ignores_edges_that_touch_no_brain():
    # The labelled row is outside the atlas, so its edge to background is not
    # a brain edge.
    labels = np.array([[0, 0], [5, 5]])
    in_bounds = np.array([[True, True], [False, False]])
    assert not boundary_mask(labels, in_bounds).any()


def test_get_region_info_names_the_region_under_a_normalised_position():
    atlas = _small_atlas()
    # s -> LR = 7 s - 1, t -> DV = 3 t, at AP 2.
    assert atlas.get_region_info(_WIDE_PLANE, 2.5 / 7, 0.5) == ("Seven", (10, 20, 30))  # LR 1
    assert atlas.get_region_info(_WIDE_PLANE, 4.5 / 7, 0.5) == ("Region 9", (40, 50, 60))  # LR 3
    assert atlas.get_region_info(_WIDE_PLANE, 3.5 / 7, 0.5) == ("Outside brain", (40, 40, 40))
    assert atlas.get_region_info(_WIDE_PLANE, 0.05, 0.5) == ("Outside atlas", (20, 20, 20))


def test_colorize_labels_uses_region_colours_with_gray_for_unknown_ids():
    rgb = _small_atlas().colorize_labels(np.array([[0, 7], [9, 99]]))

    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, [[[0, 0, 0], [10, 20, 30]], [[40, 50, 60], [128, 128, 128]]])


def test_region_meta_and_structure_id_path():
    atlas = _small_atlas()
    assert atlas.region_meta(7) == ("S7", "Seven")
    assert atlas.region_meta(0) == ("background", "background")
    assert atlas.region_meta(99) == ("99", "99")  # unknown id
    assert atlas.structure_id_path(7) == [1, 7]
    assert atlas.structure_id_path(0) == []
    assert atlas.structure_id_path(99) == []


def test_get_orthogonal_slice_cuts_the_reference_along_each_axis():
    atlas = _small_atlas()

    # Coronal (axis 1) slice at AP 2: (DV, LR), stretched so its maximum is 255.
    coronal = atlas.get_orthogonal_slice(1, 2)
    assert coronal.shape == (3, 5, 3)
    assert coronal.dtype == np.uint8
    # Voxel values 240..352 in steps of 8: 240 / 352 * 255 = 173.86 -> 173.
    np.testing.assert_array_equal(coronal[0, 0], [173, 173, 173])
    np.testing.assert_array_equal(coronal[2, 4], [255, 255, 255])

    # Sagittal (axis 0): (DV, AP); horizontal (axis 2): (AP, LR). An index past
    # the volume is clamped to the last slice.
    assert atlas.get_orthogonal_slice(0, 99).shape == (3, 4, 3)
    np.testing.assert_array_equal(atlas.get_orthogonal_slice(0, 99)[2, 3], [255, 255, 255])
    assert atlas.get_orthogonal_slice(2, 0).shape == (4, 5, 3)


# --- plane construction ----------------------------------------------------------


@pytest.mark.parametrize(
    "axis, expected",
    [
        (0, [7.0, 0, 0, 0, 40, 0, 0, 0, 30]),  # sagittal: AP wide, DV tall
        (1, [0, 7.0, 0, 20, 0, 0, 0, 0, 30]),  # coronal: LR wide, DV tall
        (2, [0, 0, 7.0, 20, 0, 0, 0, 40, 0]),  # horizontal: LR wide, AP tall
    ],
)
def test_canonical_plane_anchoring_spans_the_atlas_at_the_position(axis, expected):
    atlas = fake_atlas(shape=(40, 30, 20))  # (AP, DV, LR)
    assert atlas.canonical_plane_anchoring(7.0, axis) == expected
    # The plane's (width, height) in voxels are |u| and |v|.
    assert atlas.axis_plane_dims(axis) == (max(expected[3:6]), max(expected[6:9]))


def test_canonical_plane_rejects_an_unknown_axis():
    atlas = fake_atlas(shape=(40, 30, 20))
    with pytest.raises(ValueError, match="axis must be 0, 1 or 2"):
        atlas.canonical_plane_anchoring(7.0, 3)
    with pytest.raises(ValueError, match="axis must be 0, 1 or 2"):
        atlas.axis_plane_dims(3)


@pytest.mark.parametrize(
    "axis, expected",
    [
        # u spans the full first in-plane axis; v = u / 1.5, centred on the second.
        (0, [10, 0, 5 / 3, 0, 40, 0, 0, 0, 80 / 3]),  # ML: u along AP (40), v along DV
        (1, [0, 20, 25 / 3, 20, 0, 0, 0, 0, 40 / 3]),  # AP: u along ML (20), v along DV
        (2, [0, 40 / 3, 15, 20, 0, 0, 0, 40 / 3, 0]),  # DV: u along ML (20), v along AP
    ],
    ids=["ML", "AP", "DV"],
)
def test_default_anchoring_is_a_centred_plane_across_the_slicing_axis(axis, expected):
    atlas = fake_atlas(shape=(40, 30, 20))  # (AP, DV, LR)
    np.testing.assert_allclose(atlas.default_anchoring(axis, aspect_ratio=1.5), expected)


def test_default_anchoring_limits_a_tall_section_to_the_atlas_height():
    # Aspect 0.5 asks for v = 40 along DV, but the atlas is only 30 tall.
    atlas = fake_atlas(shape=(40, 30, 20))  # (AP, DV, LR)
    np.testing.assert_allclose(
        atlas.default_anchoring(1, aspect_ratio=0.5), [0, 20, 0, 20, 0, 0, 0, 0, 30]
    )


def test_voxel_to_mm_uses_the_atlas_resolution():
    atlas = fake_atlas()
    atlas.resolution_um = 25.0
    assert atlas.voxel_to_mm(40.0) == 1.0


def test_cut_center_is_the_middle_of_the_plane():
    np.testing.assert_allclose(_small_atlas().cut_center(_WIDE_PLANE), [2.5, 2.0, 1.5])


def test_slice_reference_is_gray_and_opaque_only_inside_the_brain():
    atlas = _small_atlas()
    # A plane across the whole (LR, DV) face at AP voxel 2.
    plane = [0.0, 1.5, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 3.0]

    rgba = atlas.slice_reference_rgba(plane, 5, 3)

    assert rgba.shape == (3, 5, 4) and rgba.dtype == np.uint8
    assert (rgba[..., 0] == rgba[..., 1]).all() and (rgba[..., 1] == rgba[..., 2]).all()
    labels, in_bounds = atlas.sample_labels(plane, 5, 3)
    assert ((rgba[..., 3] == 255) == (in_bounds & (labels > 0))).all()
    assert (rgba[..., 3] == 255).any() and (rgba[..., 3] == 0).any()
    assert (atlas.slice_reference(plane, 5, 3) == rgba[..., :3]).all()


def test_atlas_volume_is_built_from_the_brainglobe_atlas(monkeypatch):
    """Loads the volumes, the resolution, the hemisphere values and one colour per structure."""
    template = np.full((4, 3, 5), 510, np.uint16)
    template[0, 0, 0] = 102

    class FakeBrainGlobeAtlas:
        resolution = (25.0, 25.0, 25.0)
        annotation = np.zeros((4, 3, 5), np.int32)
        hemispheres = np.ones((4, 3, 5), np.uint8)
        left_hemisphere_value = 5
        right_hemisphere_value = 6

        def __init__(self, name: str, check_latest: bool) -> None:
            assert (name, check_latest) == ("some_atlas", False)
            self.template = template
            self.structures = {7: {"rgb_triplet": [10, 20, 30]}, 9: {}}

    monkeypatch.setitem(
        sys.modules, "brainglobe_atlasapi", SimpleNamespace(BrainGlobeAtlas=FakeBrainGlobeAtlas)
    )

    atlas = AtlasVolume("some_atlas")

    assert (atlas.atlas_name, atlas.resolution_um) == ("some_atlas", 25.0)
    assert atlas.shape == (4, 3, 5)
    gray, _ = atlas.sample_reference_at(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    assert gray.tolist() == [51, 255]  # the brightest voxel maps to 255
    # The displayed left is BrainGlobe's right (hemisphere_label).
    assert [atlas.hemisphere_label(v) for v in (6, 5, 1)] == ["l", "r", "none"]
    assert atlas.colorize_labels(np.array([0, 7, 9])).tolist() == [
        [0, 0, 0],
        [10, 20, 30],
        [128, 128, 128],
    ]
