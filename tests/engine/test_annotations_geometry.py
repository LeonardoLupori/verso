"""Tests for the lasso point-in-polygon hit test."""

from __future__ import annotations

import numpy as np

from verso.engine.annotations import points_in_polygon

# A square (0,0)-(10,10).
_SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_inside_and_outside():
    pts = [(5.0, 5.0), (15.0, 5.0), (-1.0, 5.0), (2.0, 8.0)]
    mask = points_in_polygon(pts, _SQUARE)
    assert mask.shape == (4,) and mask.dtype == bool
    assert list(mask) == [True, False, False, True]


def test_slanted_edge_separates_inside_from_outside():
    # Right triangle under the diagonal x + y = 10: points just either side of it.
    triangle = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]
    pts = [(4.0, 5.0), (5.0, 6.0), (8.0, 1.0), (9.0, 2.0), (1.0, 8.0), (2.0, 9.0)]
    assert list(points_in_polygon(pts, triangle)) == [True, False, True, False, True, False]


def test_empty_points_returns_empty_mask():
    mask = points_in_polygon(np.empty((0, 2)), _SQUARE)
    assert mask.shape == (0,)
    assert mask.dtype == bool


def test_degenerate_polygon_is_all_false():
    pts = [(5.0, 5.0), (1.0, 1.0)]
    mask = points_in_polygon(pts, [(0.0, 0.0), (10.0, 0.0)])  # 2 vertices
    assert list(mask) == [False, False]


def test_concave_polygon():
    # An arrow/chevron: the notch at the top excludes points near (5, 9).
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0, 4.0), (0.0, 10.0)]
    mask = points_in_polygon([(5.0, 9.0), (2.0, 2.0), (8.0, 2.0)], poly)
    assert list(mask) == [False, True, True]
