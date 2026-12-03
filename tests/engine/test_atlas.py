"""Tests for engine/atlas.py voxel-selection convention."""

import numpy as np
import pytest

from fakes import fake_atlas
from verso.engine.atlas import _sample_voxel_indices, orientation_labels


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


def test_sample_voxel_indices_scalar():
    """Works on scalars too (the cursor region-lookup path)."""
    lr_i, ap_i, dv_i = _sample_voxel_indices(3.2, 10.7, 5.5)
    assert (float(lr_i), float(ap_i), float(dv_i)) == (3.0, 11.0, 6.0)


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


def test_ceil_equals_floor_in_reversed_axis():
    """The rationale: ceil(c) == (N-1) - floor((N-1) - c), i.e. ceiling a
    BrainGlobe coordinate equals flooring it in the reversed anchoring axis."""
    n = 528
    for c in (0.0, 10.0, 10.3, 10.49, 10.5, 10.51, 10.7, 527.0):
        assert np.ceil(c) == (n - 1) - np.floor((n - 1) - c)


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["ML", "AP", "DV"])
def test_default_anchoring_is_a_centred_plane_across_the_slicing_axis(axis):
    atlas = fake_atlas(shape=(40, 30, 20))  # (AP, DV, LR)
    dims = (20, 40, 30)  # the same extents in anchoring axis order (ML, AP, DV)

    anchoring = atlas.default_anchoring(axis, aspect_ratio=1.5)

    origin, u, v = (np.array(anchoring[k : k + 3]) for k in (0, 3, 6))
    normal = np.cross(u, v)
    assert np.flatnonzero(normal).tolist() == [axis]  # perpendicular to the slicing axis
    assert origin[axis] == dims[axis] / 2  # through the atlas centre along it
