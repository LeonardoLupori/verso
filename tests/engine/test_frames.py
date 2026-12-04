"""Tests for engine/frames.py: on-disk <-> displayed frame flips."""

from __future__ import annotations

import numpy as np
import pytest

from verso.engine.frames import flip_array, flip_pixel_indices, flip_points


@pytest.mark.parametrize(
    ("flip_h", "flip_v"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_flip_array_matches_numpy_and_is_involution(flip_h, flip_v):
    img = np.arange(4 * 6 * 2, dtype=np.uint8).reshape(4, 6, 2)
    expected = img
    if flip_h:
        expected = expected[:, ::-1]
    if flip_v:
        expected = expected[::-1]
    out = flip_array(img, flip_h, flip_v)
    np.testing.assert_array_equal(out, expected)
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(flip_array(out, flip_h, flip_v), img)


@pytest.mark.parametrize(
    ("flip_h", "flip_v", "expected"),
    [
        (False, False, [[0.0, 0.0], [2.5, 1.0], [10.0, 4.0]]),
        (True, False, [[10.0, 0.0], [7.5, 1.0], [0.0, 4.0]]),  # x -> 10 - x
        (False, True, [[0.0, 4.0], [2.5, 3.0], [10.0, 0.0]]),  # y -> 4 - y
        (True, True, [[10.0, 4.0], [7.5, 3.0], [0.0, 0.0]]),
    ],
)
def test_flip_points_is_continuous_and_involution(flip_h, flip_v, expected):
    xy = np.array([[0.0, 0.0], [2.5, 1.0], [10.0, 4.0]])
    out = flip_points(xy, 10, 4, flip_h, flip_v)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(flip_points(out, 10, 4, flip_h, flip_v), xy)
    # The input is never modified.
    np.testing.assert_allclose(xy, [[0.0, 0.0], [2.5, 1.0], [10.0, 4.0]])


def test_flip_points_keeps_content_under_the_point():
    """A point over a feature stays over that feature after the image is flipped."""
    w, h = 8, 5
    img = np.zeros((h, w), dtype=np.uint8)
    img[3, 6] = 1  # pixel covering x in [6, 7), y in [3, 4)
    point = np.array([[6.5, 3.5]])  # its centre, continuous coordinates
    disp_img = flip_array(img, True, True)
    disp_pt = flip_points(point, w, h, True, True)
    col, row = np.floor(disp_pt[0]).astype(int)
    assert disp_img[row, col] == 1


@pytest.mark.parametrize(
    ("flip_h", "flip_v", "expected"),
    [
        (True, False, [[6, 0], [0, 2], [3, 1]]),  # col -> 6 - col
        (False, True, [[0, 2], [6, 0], [3, 1]]),  # row -> 2 - row
        (True, True, [[6, 2], [0, 0], [3, 1]]),
    ],
)
def test_flip_pixel_indices_matches_array_flip(flip_h, flip_v, expected):
    w, h = 7, 3
    img = np.arange(w * h).reshape(h, w)
    disp = flip_array(img, flip_h, flip_v)
    idx = np.array([[0, 0], [6, 2], [3, 1]], dtype=float)
    flipped = flip_pixel_indices(idx, w, h, flip_h, flip_v).astype(int)
    assert flipped.tolist() == expected
    for (c, r), (fc, fr) in zip(idx.astype(int), flipped, strict=True):
        assert img[r, c] == disp[fr, fc]


def test_resolution_conversion_uses_per_axis_ratio():
    """Working size is rounded, so the ratio differs from working_scale per axis."""
    from verso.engine.frames import original_to_working, working_to_original

    full, work = (162, 118), (40, 30)  # round(162 * 0.25), round(118 * 0.25)
    xy = np.array([[162.0, 118.0], [81.0, 59.0], [0.0, 0.0]])
    w = original_to_working(xy, full, work)
    np.testing.assert_allclose(w, [[40.0, 30.0], [20.0, 15.0], [0.0, 0.0]])
    np.testing.assert_allclose(working_to_original(w, work, full), xy)


def test_resolution_conversion_keeps_registration_operation_order():
    """Bit-identical to ``x * work / full``, the order the MATLAB port mirrors."""
    from verso.engine.frames import original_to_working

    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 20000, size=(1000, 2))
    out = original_to_working(xy, (19999, 15001), (2000, 1500))
    assert np.array_equal(out[:, 0], xy[:, 0] * 2000 / 19999)
    assert np.array_equal(out[:, 1], xy[:, 1] * 1500 / 15001)
