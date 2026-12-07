"""Tests for engine/auto_points.py: point destinations and the filter rules.

The anchor-line crossings (``anchor_source_points``) are tested in
``test_elastix.py`` together with the registration that uses them.
"""

from __future__ import annotations

import numpy as np
import pytest

from verso.engine.auto_points import (
    MAX_DISPLACEMENT_UM,
    DroppedPoints,
    filter_auto_points,
    invert_displacement,
)
from verso.engine.model.alignment import ControlPoint
from verso.engine.warping import folded_triangles

_W, _H = 400, 300
_PIXEL_UM = 10.0


def _filter(src, dst, manual=(), *, pixel_um=_PIXEL_UM, w=_W, h=_H, radius=0.0, fold_guard=False):
    return filter_auto_points(
        np.asarray(src, dtype=float),
        np.asarray(dst, dtype=float),
        list(manual),
        pixel_um=pixel_um,
        w=w,
        h=h,
        exclusion_radius_um=radius,
        fold_guard=fold_guard,
    )


def _dst(points: list[ControlPoint]) -> list[list[float]]:
    return [[cp.dst_x, cp.dst_y] for cp in points]


# ---------------------------------------------------------------------------
# invert_displacement
# ---------------------------------------------------------------------------


def test_a_constant_shift_is_undone():
    src = np.array([[100.0, 50.0], [200.0, 150.0]])
    dst = invert_displacement(lambda p: np.full_like(p, 7.0), src)
    np.testing.assert_allclose(dst, src - 7.0)


def test_the_destination_maps_back_onto_the_source():
    """For a deformation that varies in space: dst + u(dst) = src."""

    def displacement(p: np.ndarray) -> np.ndarray:
        return np.column_stack([8.0 * np.sin(p[:, 1] / 40.0), 0.05 * p[:, 0]])

    src = np.array([[100.0, 50.0], [200.0, 150.0], [320.0, 280.0]])
    dst = invert_displacement(displacement, src)

    np.testing.assert_allclose(dst + displacement(dst), src, atol=1e-3)
    assert not np.allclose(dst, src - displacement(src), atol=0.1)  # one step is not enough


def test_a_point_the_iteration_does_not_converge_on_has_no_destination():
    """A deformation steeper than 1 px per px has no stable inverse here."""

    def displacement(p: np.ndarray) -> np.ndarray:
        return -3.0 * (p - 100.0)

    dst = invert_displacement(displacement, np.array([[100.0, 100.0], [150.0, 100.0]]))

    np.testing.assert_allclose(dst[0], [100.0, 100.0])  # the fixed point itself
    assert np.isnan(dst[1]).all()


def test_no_points_invert_to_no_points():
    assert invert_displacement(lambda p: p, np.zeros((0, 2))).shape == (0, 2)


# ---------------------------------------------------------------------------
# filter_auto_points
# ---------------------------------------------------------------------------


def test_kept_candidates_become_automatic_control_points():
    points, dropped = _filter([[100.0, 100.0]], [[110.0, 95.0]])
    assert points == [ControlPoint(100.0, 100.0, 110.0, 95.0, auto=True)]
    assert dropped == DroppedPoints()


def test_points_that_left_the_image_are_dropped():
    src = [[10.0, 10.0], [390.0, 290.0], [395.0, 295.0]]
    dst = [[-1.0, 10.0], [390.0, 301.0], [400.0, 300.0]]  # the frame edge itself is inside
    points, dropped = _filter(src, dst)
    assert _dst(points) == [[400.0, 300.0]]
    assert dropped.left_image == 2


def test_a_point_without_a_destination_is_dropped():
    src = [[10.0, 10.0], [200.0, 150.0]]
    dst = [[np.nan, np.nan], [201.0, 150.0]]
    points, dropped = _filter(src, dst, fold_guard=True)
    assert _dst(points) == [[201.0, 150.0]]
    assert dropped.left_image == 1


def test_no_candidates_give_no_points():
    manual = ControlPoint(200.0, 150.0, 210.0, 150.0)
    points, dropped = _filter(np.zeros((0, 2)), np.zeros((0, 2)), [manual], fold_guard=True)
    assert points == []
    assert dropped == DroppedPoints()


def test_every_candidate_can_be_dropped():
    manual = ControlPoint(200.0, 150.0, 200.0, 150.0)
    near = [[205.0, 150.0], [195.0, 150.0]]
    points, dropped = _filter(near, near, [manual], radius=500.0, fold_guard=True)
    assert points == []
    assert dropped == DroppedPoints(excluded=2)


def test_points_that_moved_too_far_are_dropped():
    limit_px = MAX_DISPLACEMENT_UM / _PIXEL_UM
    src = [[10.0, 100.0], [10.0, 200.0]]
    dst = [[10.0 + limit_px, 100.0], [10.0 + limit_px + 1.0, 200.0]]
    points, dropped = _filter(src, dst)
    assert _dst(points) == [dst[0]]
    assert dropped.too_far == 1


def test_a_candidate_on_the_crossing_of_a_dragged_point_is_dropped():
    """A dragged automatic point is manual and keeps its source."""
    dragged = ControlPoint(100.0, 100.0, 150.0, 130.0)
    src = [[100.0, 100.0], [100.9, 100.0], [102.0, 100.0]]  # 0, 9 and 20 µm from it
    dst = [[105.0, 100.0], [110.0, 100.0], [112.0, 100.0]]
    points, dropped = _filter(src, dst, [dragged])
    assert _dst(points) == [[112.0, 100.0]]
    assert dropped.same_crossing == 2


def test_candidates_within_the_exclusion_radius_of_a_manual_point_are_dropped():
    manual = ControlPoint(200.0, 150.0, 200.0, 150.0)
    src = [[150.0, 150.0], [149.0, 150.0], [300.0, 150.0]]
    dst = [[150.0, 150.0], [149.0, 150.0], [300.0, 150.0]]  # 500, 510 and 1000 µm away
    points, dropped = _filter(src, dst, [manual], radius=500.0)
    assert _dst(points) == [[149.0, 150.0], [300.0, 150.0]]
    assert dropped.excluded == 1


def test_the_radius_is_measured_between_destinations():
    manual = ControlPoint(50.0, 50.0, 120.0, 50.0)  # dragged 700 µm from its source
    near_its_source = ([[60.0, 50.0]], [[60.0, 50.0]])
    near_its_destination = ([[60.0, 50.0]], [[130.0, 50.0]])
    assert _filter(*near_its_source, [manual], radius=500.0)[1].excluded == 0
    assert _filter(*near_its_destination, [manual], radius=500.0)[1].excluded == 1


@pytest.mark.parametrize("working_scale", [1, 2])
def test_the_rules_do_not_depend_on_the_working_resolution(working_scale):
    """The same anatomy at twice the working resolution keeps the same points."""
    k = working_scale
    manual = ControlPoint(200.0 * k, 150.0 * k, 200.0 * k, 150.0 * k)
    src = np.array([[160.0, 150.0], [100.0, 150.0], [200.9, 150.0], [20.0, 20.0]]) * k
    dst = np.array([[160.0, 150.0], [100.0, 150.0], [300.0, 150.0], [190.0, 20.0]]) * k
    points, dropped = _filter(
        src, dst, [manual], pixel_um=_PIXEL_UM / k, w=_W * k, h=_H * k, radius=500.0
    )
    # 400 µm from the manual point; kept; same crossing (9 µm); moved 1.7 mm.
    assert _dst(points) == [[100.0 * k, 150.0 * k]]
    assert dropped == DroppedPoints(too_far=1, same_crossing=1, excluded=1)


def _crossed_pair() -> tuple[list[list[float]], list[list[float]]]:
    """Two points side by side in the section whose sources have swapped sides."""
    dst = [[180.0, 150.0], [220.0, 150.0]]
    return dst[::-1], dst


def test_the_fold_guard_removes_points_until_the_warp_no_longer_folds():
    src, dst = _crossed_pair()
    assert len(folded_triangles(np.array(src), np.array(dst), _W, _H)) > 0

    points, dropped = _filter(src, dst, fold_guard=True)

    assert dropped.fold == 1
    kept_src = np.array([[cp.src_x, cp.src_y] for cp in points])
    kept_dst = np.array([[cp.dst_x, cp.dst_y] for cp in points])
    assert len(folded_triangles(kept_src, kept_dst, _W, _H)) == 0


def test_without_the_fold_guard_folding_points_are_kept():
    src, dst = _crossed_pair()
    points, dropped = _filter(src, dst, fold_guard=False)
    assert len(points) == 2
    assert dropped.fold == 0


def test_the_fold_guard_removes_the_point_that_moved_rather_than_its_neighbour():
    """One bad point among good ones: only that one goes."""
    good = [[100.0, 80.0], [300.0, 80.0], [100.0, 220.0], [300.0, 220.0], [200.0, 150.0]]
    src = [*good, [150.0, 150.0]]
    dst = [*good, [260.0, 150.0]]  # dragged across the centre point
    points, dropped = _filter(src, dst, fold_guard=True)
    assert dropped.fold == 1
    assert _dst(points) == good


def test_the_fold_guard_never_removes_a_manual_point():
    """An automatic point that crosses a manual one goes; the manual one stays."""
    (auto_src, manual_src), (auto_dst, manual_dst) = _crossed_pair()
    manual = ControlPoint(*manual_src, *manual_dst)

    points, dropped = _filter([auto_src], [auto_dst], [manual], fold_guard=True)

    assert points == []
    assert dropped.fold == 1


def test_automatic_points_are_not_blamed_for_a_fold_between_manual_points():
    (src_a, src_b), (dst_a, dst_b) = _crossed_pair()
    manual = [ControlPoint(*src_a, *dst_a), ControlPoint(*src_b, *dst_b)]
    # This point shares a (folded) triangle with the two manual points.
    neighbour = [[200.0, 100.0]]
    points, dropped = _filter(neighbour, neighbour, manual, fold_guard=True)
    assert _dst(points) == neighbour
    assert dropped.fold == 0


def test_a_fold_between_manual_points_does_not_hide_another_fold():
    """Far from the manual fold, an automatic point that folds the warp still goes."""
    (src_a, src_b), (dst_a, dst_b) = _crossed_pair()
    manual = [ControlPoint(*src_a, *dst_a), ControlPoint(*src_b, *dst_b)]
    good = [[40.0, 30.0], [100.0, 30.0], [40.0, 90.0], [100.0, 90.0], [70.0, 60.0]]
    src = [*good, [50.0, 60.0]]
    dst = [*good, [90.0, 60.0]]  # dragged across the point at (70, 60)

    points, dropped = _filter(src, dst, manual, fold_guard=True)

    assert _dst(points) == good
    assert dropped.fold == 1


def test_the_fold_guard_removes_as_many_points_as_it_takes():
    """Two separate crossed pairs: one point of each goes."""
    src = [[100.0, 80.0], [140.0, 80.0], [260.0, 220.0], [300.0, 220.0]]
    dst = [src[1], src[0], src[3], src[2]]
    points, dropped = _filter(src, dst, fold_guard=True)
    assert dropped.fold == 2
    kept_src = np.array([[cp.src_x, cp.src_y] for cp in points])
    kept_dst = np.array([[cp.dst_x, cp.dst_y] for cp in points])
    assert len(folded_triangles(kept_src, kept_dst, _W, _H)) == 0


def test_dropped_counts_round_trip():
    dropped = DroppedPoints(left_image=1, too_far=2, same_crossing=3, excluded=4, fold=5)
    assert DroppedPoints.from_dict(dropped.to_dict()) == dropped
    assert DroppedPoints.from_dict({}) == DroppedPoints()
