"""Tests for automatic (elastix) control-point generation.

These cover the pure-Python parts: anchor-line loading, plane crossings, the
elastix parameter map, the control points built from a deformation, input
preparation and the parent side of the worker protocol. The native elastix
registration is replaced by a known deformation here — it is slow, and the
optimizer segfaults under pytest's output capture (it runs in an isolated
subprocess in production; see ``verso.engine.elastix``). It is exercised for
real, in a subprocess, in ``test_elastix_native.py``. A fake child process
stands in for the worker; the child's own code is tested in
``test_elastix_worker.py``.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import CORONAL_25UM, fake_atlas, register_atlas
from verso.engine import auto_points, elastix
from verso.engine.auto_points import DroppedPoints, anchor_source_points, load_anchor_lines
from verso.engine.cancel import Cancelled
from verso.engine.elastix import AutoCPResult, auto_cp_unsupported_reason
from verso.engine.model.alignment import Alignment, ControlPoint
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import Preprocessing

_SHAPE_25UM = (528, 320, 456)


# ---------------------------------------------------------------------------
# Data-model round-trips
# ---------------------------------------------------------------------------


def test_elastix_params_round_trip():
    params = ElastixParams(
        similarity="labels",
        contrast="none",
        registration_channel=2,
        grid_spacing_um=900.0,
        n_resolutions=3,
        manual_points_weight=0.0,
        fold_guard=False,
    )
    assert ElastixParams.from_dict(json.loads(json.dumps(params.to_dict()))) == params


@pytest.mark.parametrize("channel", ["auto", "mean", "DAPI", 0, 3])
def test_the_registration_channel_is_a_name_or_an_index(channel):
    stored = json.loads(json.dumps(ElastixParams(registration_channel=channel).to_dict()))
    loaded = ElastixParams.from_dict(stored).registration_channel
    assert loaded == channel and type(loaded) is type(channel)


def test_unknown_similarity_or_contrast_is_refused():
    with pytest.raises(ValueError, match="similarity"):
        ElastixParams(similarity="template")
    with pytest.raises(ValueError, match="contrast"):
        ElastixParams(contrast="gamma")


# ---------------------------------------------------------------------------
# Atlas support gate
# ---------------------------------------------------------------------------


def test_auto_cp_available_on_ccf_atlases():
    assert auto_cp_unsupported_reason("allen_mouse_25um") is None
    assert auto_cp_unsupported_reason("allen_mouse_10um") is None


def test_auto_cp_unavailable_outside_ccf_space(monkeypatch):
    reason = auto_cp_unsupported_reason(register_atlas(monkeypatch, ccf_space=False).name)
    assert reason is not None and "CCFv3" in reason


# ---------------------------------------------------------------------------
# Curated anchor-line resource (the packaged data)
# ---------------------------------------------------------------------------


def test_anchor_lines_are_polylines_on_the_25um_grid():
    res = load_anchor_lines()
    assert res["shape"] == [528, 320, 456]
    assert res["lines"], "no anchor lines packaged"
    for name, points in res["lines"].items():
        assert np.asarray(points, dtype=float).shape[1:] == (3,), name
        assert len(points) >= 2, name

    # So they cross the same plane at any resolution: on a 10 µm plane 2.5× further out.
    at_25um = anchor_source_points(CORONAL_25UM, _SHAPE_25UM, 456, 320)
    coronal_10um = [0.0, 660.0, 0.0, 1140.0, 0.0, 0.0, 0.0, 0.0, 800.0]
    at_10um = anchor_source_points(coronal_10um, (1320, 800, 1140), 1140, 800)
    assert len(at_25um) > 0
    np.testing.assert_allclose(at_10um, 2.5 * at_25um, atol=1e-6)


def test_every_anchor_line_but_the_midline_ones_has_its_ml_mirror():
    res = load_anchor_lines()
    ml_max = res["shape"][2] - 1
    lines = res["lines"]
    base_names = [n for n in lines if not n.endswith("_mirror")]
    mirrored = [n for n in base_names if "mid" not in n.lower()]
    assert mirrored and len(mirrored) < len(base_names)  # both kinds are packaged

    for name in base_names:
        if name not in mirrored:
            assert f"{name}_mirror" not in lines
            continue
        base = np.asarray(lines[name])
        mirror = np.asarray(lines[f"{name}_mirror"])
        # Columns are [AP, DV, ML]: ML is reflected, AP and DV unchanged.
        np.testing.assert_allclose(mirror[:, 2], ml_max - base[:, 2], atol=1e-6, err_msg=name)
        np.testing.assert_allclose(mirror[:, :2], base[:, :2], atol=1e-6, err_msg=name)


# ---------------------------------------------------------------------------
# Plane crossing → source control points
# ---------------------------------------------------------------------------

# A coronal plane at AP 264 of the 25 µm atlas showing only ML 100..300 (and the
# full DV 0..320), so that s = (ML - 100) / 200 and t = DV / 320.
_WINDOW_25UM = [100.0, 264.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 320.0]
# The image the tests below register: s and t above land on these pixels.
_W, _H = 400, 200


@pytest.fixture
def three_lines(monkeypatch):
    """Replace the curated lines by three whose crossings are worked out by hand.

    Points are ``[AP, DV, ML]`` on the 25 µm grid. On ``_WINDOW_25UM`` drawn
    ``_W`` × ``_H``:

    - ``oblique`` crosses AP 264 halfway along, at DV 240, ML 150: s 0.25,
      t 0.75, pixel (100, 150).
    - ``straight`` runs along AP at DV 80, ML 250: s 0.75, t 0.25, pixel (300, 50).
    - ``outside`` runs along AP at ML 400: s 1.5, beyond the section.
    """
    lines = {
        "oblique": [[200.0, 200.0, 120.0], [328.0, 280.0, 180.0]],
        "straight": [[100.0, 80.0, 250.0], [500.0, 80.0, 250.0]],
        "outside": [[100.0, 160.0, 400.0], [500.0, 160.0, 400.0]],
    }
    resource = {"resolution_um": 25, "shape": [528, 320, 456], "lines": lines}
    monkeypatch.setattr(auto_points, "load_anchor_lines", lambda: resource)


@pytest.mark.parametrize(
    ("atlas_shape", "window"),
    [
        (_SHAPE_25UM, _WINDOW_25UM),
        # The same anatomical plane on other voxel grids: the lines are scaled
        # by the per-axis shape ratio. 10 µm is 2.5× on every axis ...
        ((1320, 800, 1140), [250.0, 660.0, 0.0, 500.0, 0.0, 0.0, 0.0, 0.0, 800.0]),
        # ... and a grid stretched along one axis only tells the axes apart.
        ((1056, 320, 456), [100.0, 528.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 320.0]),
        ((528, 640, 456), [100.0, 264.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 640.0]),
        ((528, 320, 912), [200.0, 264.0, 0.0, 400.0, 0.0, 0.0, 0.0, 0.0, 320.0]),
    ],
    ids=["25um", "10um", "ap_doubled", "dv_doubled", "ml_doubled"],
)
def test_source_points_are_the_pixels_where_the_lines_cross_the_plane(
    three_lines, atlas_shape, window
):
    src = anchor_source_points(window, atlas_shape, _W, _H)

    # x = s · width, y = t · height; the crossing outside the section is dropped.
    np.testing.assert_allclose(src, [[100.0, 150.0], [300.0, 50.0]], atol=1e-9)


def test_source_points_outside_the_mask_are_dropped(three_lines):
    mask = np.zeros((_H, _W), dtype=bool)
    mask[50, 300] = True  # row y, column x of the second crossing only

    gated = anchor_source_points(_WINDOW_25UM, _SHAPE_25UM, _W, _H, cp_mask=mask)

    np.testing.assert_allclose(gated, [[300.0, 50.0]], atol=1e-9)


def test_a_coarser_mask_is_looked_up_in_the_pixel_a_crossing_lies_in(three_lines):
    # 5 x 3 pixels over the 400 x 200 frame: the second crossing, at (300, 50),
    # is at (3.75, 0.75) in mask pixels, so inside the pixel at row 0, column 3.
    mask = np.zeros((3, 5), dtype=bool)
    mask[0, 3] = True

    gated = anchor_source_points(_WINDOW_25UM, _SHAPE_25UM, _W, _H, cp_mask=mask)

    np.testing.assert_allclose(gated, [[300.0, 50.0]], atol=1e-9)


# ---------------------------------------------------------------------------
# The elastix parameter map, on a fake itk
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_itk(monkeypatch):
    """A stand-in for ``itk`` that only builds parameter maps (plain dicts)."""

    class _ParameterObject:
        @staticmethod
        def New():
            return _ParameterObject()

        def GetDefaultParameterMap(self, name, n):
            return {"default": (name, n)}

        def AddParameterMap(self, m):
            self.map = m

    fake = types.ModuleType("itk")
    fake.ParameterObject = _ParameterObject
    monkeypatch.setitem(sys.modules, "itk", fake)
    return fake


_MI = "AdvancedMattesMutualInformation"
_POINTS = "CorrespondingPointsEuclideanDistanceMetric"


def test_the_parameters_reach_elastix(fake_itk):
    params = ElastixParams(n_resolutions=3, max_iterations=77, n_samples=999, max_step=1.5)

    m = elastix._make_parameter_map(params, 96.2963, n_images=1, with_points=False).map

    assert m["default"] == ("bspline", 3)
    assert m["FinalGridSpacingInPhysicalUnits"] == ["96.2963"]
    assert m["MaximumNumberOfIterations"] == ["77"]
    assert m["NumberOfSpatialSamples"] == ["999"]
    assert m["MaximumStepLength"] == ["1.5"]
    assert m["Metric"] == [_MI]
    assert "Registration" not in m  # one term: a plain registration


def test_two_references_are_two_terms_with_absolute_weights(fake_itk):
    params = ElastixParams(labels_weight=0.8)

    m = elastix._make_parameter_map(params, 100.0, n_images=2, with_points=False).map

    assert m["Registration"] == ["MultiMetricMultiResolutionRegistration"]
    assert m["Metric"] == [_MI, _MI]
    assert (m["Metric0Weight"], m["Metric1Weight"]) == (["1"], ["0.8"])
    assert "UseRelativeWeights" not in m
    # One sampler, interpolator and pyramid per image pair.
    for key in ("ImageSampler", "Interpolator", "FixedImagePyramid", "MovingImagePyramid"):
        assert len(m[key]) == 2, key


@pytest.mark.parametrize(
    ("n_images", "weights", "n_entries"),
    [(1, ["1", "0.25"], 1), (2, ["1", "0.8", "0.25"], 3)],
    ids=["one reference", "two references"],
)
def test_manual_points_are_a_term_weighted_relative_to_the_images(
    fake_itk, n_images, weights, n_entries
):
    params = ElastixParams(labels_weight=0.8, manual_points_weight=0.25)

    m = elastix._make_parameter_map(params, 100.0, n_images=n_images, with_points=True).map

    assert m["Metric"] == [_MI] * n_images + [_POINTS]
    assert m["UseRelativeWeights"] == ["true"]
    assert [m[f"Metric{i}RelativeWeight"] for i in range(len(weights))] == [[w] for w in weights]
    assert not any(key.endswith("Weight") and "Relative" not in key for key in m)
    for key in ("ImageSampler", "Interpolator", "FixedImagePyramid", "MovingImagePyramid"):
        assert len(m[key]) == n_entries, key


def test_the_point_file_has_four_decimals(tmp_path: Path):
    path = tmp_path / "points.txt"

    elastix._write_point_file(path, np.array([[1.0, 2.123456789], [300.5, 0.00004]]))

    assert path.read_text() == "point\n2\n1.0000 2.1235\n300.5000 0.0000\n"


# ---------------------------------------------------------------------------
# The fitted transform, read back without elastix
# ---------------------------------------------------------------------------


def test_one_bspline_coefficient_moves_points_along_its_axis_around_its_node():
    # An 8 x 6 grid with nodes 3 apart in x and 5 apart in y from (-10, 4). Its
    # one non-zero coefficient is 36, in the y block (x block first, x fastest)
    # at column 5, row 2: the node at (-10 + 5·3, 4 + 2·5) = (5, 14).
    nx, ny = 8, 6
    coefficients = np.zeros(2 * nx * ny)
    coefficients[nx * ny + 2 * nx + 5] = 36.0
    parameter_map = {
        "TransformParameters": [str(c) for c in coefficients],
        "GridSize": [str(nx), str(ny)],
        "GridOrigin": ["-10.0", "4.0"],
        "GridSpacing": ["3.0", "5.0"],
        "GridDirection": ["1", "0", "0", "1"],
    }
    # Cubic B-spline weights at a node: 1/6, 4/6, 1/6 for the nodes 1, 0, -1
    # spacing away, and 0 from 2 away; half a spacing away it is 23/48.
    points = [
        (5.0, 14.0),  # on the node: 36·(4/6)·(4/6)
        (2.0, 14.0),  # one x spacing left: 36·(1/6)·(4/6)
        (5.0, 19.0),  # one y spacing down: 36·(4/6)·(1/6)
        (2.0, 19.0),  # both: 36·(1/6)·(1/6)
        (3.5, 14.0),  # half an x spacing left: 36·(23/48)·(4/6)
        (6.5, 14.0),  # half an x spacing right
        (-1.0, 14.0),  # two x spacings left: outside the node's support
        (8.0, 14.0),  # one x spacing right: grid index 6 = nx - 2, outside the grid's support
    ]

    displacement = elastix._BSplineDisplacement(parameter_map)(np.array(points))

    expected_y = [16.0, 4.0, 4.0, 1.0, 11.5, 11.5, 0.0, 0.0]
    np.testing.assert_allclose(displacement, np.column_stack([np.zeros(8), expected_y]), atol=1e-12)


# ---------------------------------------------------------------------------
# register_section, with elastix replaced by a known deformation
# ---------------------------------------------------------------------------

# The plane of ``three_lines`` is 5000 x 8000 µm drawn 400 x 200: 12.5 and 40 µm
# pixels, 26.25 µm on average.
_PIXEL_UM = 26.25


@pytest.fixture
def registered(monkeypatch):
    """Replace ``_register`` by a uniform shift; records what it was asked to do.

    The fake transform maps a section point to ``point + shift`` in the atlas,
    so an atlas point ends ``shift`` pixels the other way in the section. Set
    ``registered.shift``; ``registered.fail_on`` names the numbers of reference
    images for which elastix "fails", for the first ``registered.calls_before_success``
    calls.
    """
    state = SimpleNamespace(calls=[], shift=0.0, fail_on=(), calls_before_success=99)

    def fake_register(
        section, references, metric_mask, params, spacing, grid_spacing_px, pull_points
    ):
        state.calls.append(
            SimpleNamespace(
                section=section,
                references=list(references),
                metric_mask=metric_mask,
                params=params,
                spacing=spacing,
                grid_spacing_px=grid_spacing_px,
                pull_points=list(pull_points),
            )
        )
        if len(references) in state.fail_on and len(state.calls) <= state.calls_before_success:
            raise RuntimeError("Internal elastix error")
        return lambda points: np.full_like(points, state.shift)

    monkeypatch.setattr(elastix, "_register", fake_register)
    return state


def _section_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(1.0, 200.0, size=(_H, _W)).astype(np.float32)


def _register_section(*, grid=(_H, _W), image=None, **kwargs):
    """Register the ``three_lines`` plane; template and labels on a ``grid``."""
    template = np.linspace(1.0, 255.0, grid[0] * grid[1], dtype=np.float32).reshape(grid)
    labels = np.ones(grid, dtype=np.int32)
    labels[:, grid[1] // 2 :] = 2
    return elastix.register_section(
        _section_image() if image is None else image,
        template,
        labels,
        _WINDOW_25UM,
        _SHAPE_25UM,
        25.0,
        **kwargs,
    )


def _auto(src_x, src_y, dst_x, dst_y) -> ControlPoint:
    return ControlPoint(src_x, src_y, dst_x, dst_y, auto=True)


@pytest.mark.parametrize(
    ("shift", "expected", "left_image"),
    [
        # No deformation: each point stays on its source.
        (0.0, [_auto(100.0, 150.0, 100.0, 150.0), _auto(300.0, 50.0, 300.0, 50.0)], 0),
        # The atlas is 3 px further: the points sit 3 px the other way.
        (3.0, [_auto(100.0, 150.0, 97.0, 147.0), _auto(300.0, 50.0, 297.0, 47.0)], 0),
        # 52 px up (1.4 mm): the second point leaves the image (y = -2).
        ((0.0, 52.0), [_auto(100.0, 150.0, 100.0, 98.0)], 1),
    ],
    ids=["identity", "shift_3px", "one_leaves_the_image"],
)
def test_auto_cps_sit_on_the_lines_and_follow_the_deformation(
    three_lines, registered, shift, expected, left_image
):
    registered.shift = shift

    result = _register_section()

    assert result.control_points == expected
    assert result.info.candidates == 2
    assert result.info.dropped == DroppedPoints(left_image=left_image)


def test_the_run_reports_how_it_registered(three_lines, registered):
    result = _register_section(grid=(_H // 2, _W // 2))

    info = result.info
    assert (info.grid_w, info.grid_h) == (_W // 2, _H // 2)
    assert info.pixel_um == pytest.approx(_PIXEL_UM)
    assert info.grid_pixel_um == pytest.approx(2 * _PIXEL_UM)
    assert (info.channel, info.channel_chosen_by) == (0, "single")
    assert (info.similarity, info.fell_back, info.skipped) == ("atlas+labels", False, "")
    assert info.total_s >= info.register_s >= 0.0
    assert AutoCPResult.from_dict(json.loads(json.dumps(result.to_dict()))) == result


def test_elastix_registers_on_the_grid_in_working_pixel_units(three_lines, registered):
    params = ElastixParams(grid_spacing_um=1050.0)

    result = _register_section(grid=(_H // 2, _W // 2), params=params)

    (call,) = registered.calls
    assert call.section.shape == (_H // 2, _W // 2)
    assert [r.shape for r in call.references] == [(_H // 2, _W // 2)] * 2
    assert call.spacing == (2.0, 2.0)  # working pixels per grid pixel
    assert call.grid_spacing_px == pytest.approx(1050.0 / _PIXEL_UM)  # in working pixels
    # The points come back at working resolution.
    assert result.control_points == [
        _auto(100.0, 150.0, 100.0, 150.0),
        _auto(300.0, 50.0, 300.0, 50.0),
    ]


@pytest.mark.parametrize(
    ("similarity", "n_references"), [("atlas+labels", 2), ("atlas", 1), ("labels", 1)]
)
def test_the_similarity_chooses_the_references(three_lines, registered, similarity, n_references):
    result = _register_section(params=ElastixParams(similarity=similarity, contrast="none"))

    (call,) = registered.calls
    assert len(call.references) == n_references
    # The region map has one value per region; the template has many.
    is_region_map = [len(np.unique(r)) == 2 for r in call.references]
    assert (
        is_region_map
        == {
            "atlas+labels": [False, True],
            "atlas": [False],
            "labels": [True],
        }[similarity]
    )
    assert result.info.similarity == similarity


@pytest.mark.parametrize(("similarity", "n_references"), [("atlas+labels", 2), ("labels", 1)])
def test_a_failed_run_is_retried_with_the_template_only(
    three_lines, registered, similarity, n_references
):
    registered.fail_on = (n_references,)
    registered.calls_before_success = 1
    manual = ControlPoint(200.0, 100.0, 203.0, 100.0)

    result = _register_section(params=ElastixParams(similarity=similarity), manual_cps=[manual])

    first, retry = registered.calls
    assert len(first.references) == n_references
    (reference,) = retry.references
    assert len(np.unique(reference)) > 2  # the template, not the two-region map
    assert [call.pull_points for call in registered.calls] == [[manual], [manual]]
    assert (result.info.similarity, result.info.fell_back) == ("atlas", True)
    assert len(result.control_points) == 2


def test_a_failed_template_only_run_is_an_error(three_lines, registered):
    registered.fail_on = (1,)

    with pytest.raises(RuntimeError, match="Internal elastix error"):
        _register_section(params=ElastixParams(similarity="atlas"))


def test_an_empty_tissue_mask_is_not_registered(three_lines, registered):
    result = _register_section(mask=np.zeros((_H, _W), dtype=bool))

    assert registered.calls == []
    assert result.control_points == []
    assert result.info.skipped == "empty tissue mask"


def test_the_tissue_mask_gates_the_metric_and_where_points_are_created(three_lines, registered):
    mask = np.zeros((_H, _W), dtype=bool)
    mask[45:55, 295:305] = True  # around the second crossing
    params = ElastixParams(mask_dilation_register_um=10 * _PIXEL_UM, mask_dilation_cp_um=130.0)

    result = _register_section(mask=mask, params=params)

    (call,) = registered.calls
    # The metric mask is the tissue dilated by 10 px ...
    assert call.metric_mask[50, 285] and call.metric_mask[50, 314]
    assert not call.metric_mask[50, 283] and not call.metric_mask[50, 316]
    # ... and only the crossing within 130 µm (5 px) of the tissue gets a point.
    assert result.control_points == [_auto(300.0, 50.0, 300.0, 50.0)]
    assert result.info.candidates == 1


def test_without_a_mask_the_whole_section_is_registered(three_lines, registered):
    result = _register_section()

    assert registered.calls[0].metric_mask is None
    assert len(result.control_points) == 2


def test_manual_points_pull_the_registration_and_automatic_ones_do_not(three_lines, registered):
    manual = ControlPoint(10.0, 20.0, 30.0, 40.0)
    stale_auto = _auto(1.0, 2.0, 3.0, 4.0)

    _register_section(manual_cps=[manual, stale_auto])

    assert registered.calls[0].pull_points == [manual]


def test_a_zero_weight_keeps_manual_points_out_of_elastix_but_not_out_of_the_filter(
    three_lines, registered
):
    near_second_crossing = ControlPoint(290.0, 50.0, 290.0, 50.0)  # 10 px = 262 µm away
    params = ElastixParams(manual_points_weight=0.0)

    result = _register_section(manual_cps=[near_second_crossing], params=params)

    assert registered.calls[0].pull_points == []
    assert result.control_points == [_auto(100.0, 150.0, 100.0, 150.0)]
    assert result.info.dropped == DroppedPoints(excluded=1)


def test_the_named_nuclear_channel_is_registered(three_lines, registered):
    image = np.dstack([np.full((_H, _W), 9.0, np.float32), _section_image()])

    result = _register_section(
        image=image, channel_names=["GFP", "DAPI"], params=ElastixParams(contrast="none")
    )

    assert (result.info.channel, result.info.channel_chosen_by) == (1, "nuclear name")
    np.testing.assert_allclose(registered.calls[0].section, image[..., 1] / image[..., 1].max())


# ---------------------------------------------------------------------------
# prepare_registration_inputs
# ---------------------------------------------------------------------------


def _unaligned(count: int) -> list[SimpleNamespace]:
    """Sections with no alignment: prepare reports each as an error, reading no image."""
    return [
        SimpleNamespace(id=f"s{i}", original_path=f"/tmp/slice_{i}.tif", alignment=Alignment())
        for i in range(count)
    ]


def test_prepare_registration_inputs_reports_progress_before_each_section():
    """``on_progress`` fires once per section, in order, also for sections that fail."""
    seen: list[tuple[int, str]] = []
    inputs, errors = elastix.prepare_registration_inputs(
        _unaligned(3),
        atlas=None,
        working_scale=1.0,
        on_progress=lambda done, section: seen.append((done, section.id)),
    )

    assert seen == [(0, "s0"), (1, "s1"), (2, "s2")]
    assert inputs == []
    assert errors == [f"slice_{i}.tif: no saved alignment" for i in range(3)]


def test_prepare_registration_inputs_refuses_proposals_and_unsaved_plane_edits():
    """Only a saved, unedited plane is registered; the rest fail loudly, per section."""
    proposal = Alignment()
    proposal.set_auto_proposal(list(CORONAL_25UM), source="series_interpolation")
    edited = Alignment.from_plane(CORONAL_25UM)
    edited.current_anchoring = [v + 1.0 for v in CORONAL_25UM]
    sections = [
        SimpleNamespace(id="p", original_path="/tmp/proposal.tif", alignment=proposal),
        SimpleNamespace(id="e", original_path="/tmp/edited.tif", alignment=edited),
    ]

    inputs, errors = elastix.prepare_registration_inputs(sections, atlas=None, working_scale=1.0)

    assert inputs == []
    assert errors == [
        "proposal.tif: no saved alignment",
        "edited.tif: the alignment has unsaved edits; save or discard them",
    ]


def _atlas():
    """A 25 µm atlas whose template grows along LR and whose labels are all 3."""
    shape = (528, 320, 456)
    reference = np.broadcast_to(np.arange(shape[2], dtype=np.uint16), shape)
    return fake_atlas(np.full(shape, 3, dtype=np.int32), reference=reference, resolution_um=25.0)


def _aligned_section(
    tmp_path: Path, monkeypatch, *, flip_h=False, flip_v=False, cps=(), size=(6, 4)
):
    """A saved section whose working image (6×4 by default) and mask are marked top-left."""
    from verso.engine.io import image_io
    from verso.engine.preprocessing import save_mask

    w, h = size
    image = np.zeros((h, w, 1), dtype=np.uint8)
    image[0, 0, 0] = 200
    mask = np.zeros((h, w), dtype=bool)
    mask[0, 0] = True
    mask_path = tmp_path / "m.png"
    save_mask(mask, mask_path)
    # prepare_registration_inputs looks the loader up in image_io when called.
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: image)
    return SimpleNamespace(
        id="s",
        original_path="/tmp/s.tif",
        alignment=Alignment.from_plane(CORONAL_25UM),
        preprocessing=Preprocessing(
            flip_horizontal=flip_h, flip_vertical=flip_v, slice_mask_path=str(mask_path)
        ),
        warp=SimpleNamespace(control_points=list(cps)),
    )


@pytest.mark.parametrize(
    ("flip_h", "flip_v", "marked"),
    [
        (False, False, (0, 0)),
        (True, False, (0, 5)),  # mirrored left-right: top-right
        (False, True, (3, 0)),  # mirrored top-bottom: bottom-left
        (True, True, (3, 5)),
    ],
)
def test_prepare_registration_inputs_uses_displayed_frame(
    monkeypatch, tmp_path: Path, flip_h, flip_v, marked
):
    """Elastix registers the flipped image and mask, the frame the template is in (#73)."""
    section = _aligned_section(tmp_path, monkeypatch, flip_h=flip_h, flip_v=flip_v)

    inputs, errors = elastix.prepare_registration_inputs([section], _atlas(), 1.0)

    assert errors == []
    (prepared,) = inputs
    assert np.argwhere(prepared["section"][:, :, 0] == 200).tolist() == [list(marked)]
    assert np.argwhere(prepared["mask"]).tolist() == [list(marked)]


def test_prepare_registration_inputs_slices_the_saved_plane_and_keeps_manual_points(
    monkeypatch, tmp_path: Path
):
    manual = ControlPoint(1.0, 2.0, 3.0, 4.0)
    stale_auto = ControlPoint(5.0, 6.0, 7.0, 8.0, auto=True)
    section = _aligned_section(tmp_path, monkeypatch, cps=[manual, stale_auto])

    inputs, errors = elastix.prepare_registration_inputs([section], _atlas(), 1.0)

    assert errors == []
    (prepared,) = inputs
    assert prepared["id"] == "s"
    assert prepared["anchoring"] == CORONAL_25UM
    assert prepared["manual_cps"] == [manual]
    # CORONAL_25UM spans the 456 LR voxels: the 6 columns are 76 voxels apart.
    assert prepared["template"].shape == prepared["labels"].shape == (4, 6)
    assert np.all(np.diff(prepared["template"][0]) > 0)
    assert np.all(prepared["labels"] == 3)


@pytest.mark.parametrize("working_scale", [1, 2])
def test_the_atlas_is_sliced_on_the_same_grid_at_any_working_resolution(
    monkeypatch, tmp_path: Path, working_scale
):
    """456 x 320 px of 25 µm, or 912 x 640 px of 12.5 µm: a 228 x 160 grid at 50 µm."""
    size = (456 * working_scale, 320 * working_scale)
    section = _aligned_section(tmp_path, monkeypatch, size=size)

    (prepared,), _errors = elastix.prepare_registration_inputs(
        [section], _atlas(), 1.0, params=ElastixParams(registration_um=50.0)
    )

    assert prepared["template"].shape == prepared["labels"].shape == (160, 228)
    assert prepared["section"].shape[:2] == size[::-1]  # the image stays at working resolution


def test_an_unsaved_mask_replaces_the_saved_one(monkeypatch, tmp_path: Path):
    section = _aligned_section(tmp_path, monkeypatch, flip_h=True)
    unsaved = np.zeros((4, 6), dtype=bool)
    unsaved[3, 0] = True  # bottom-left, in the same unflipped frame as the mask file

    (prepared,), _errors = elastix.prepare_registration_inputs(
        [section], _atlas(), 1.0, masks={"s": unsaved, "another": unsaved}
    )

    assert np.argwhere(prepared["mask"]).tolist() == [[3, 5]]  # mirrored like the image


def test_prepare_registration_inputs_reports_an_unreadable_image(monkeypatch, tmp_path: Path):
    from verso.engine.io import image_io

    section = _aligned_section(tmp_path, monkeypatch)
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: None)

    inputs, errors = elastix.prepare_registration_inputs([section], _atlas(), 1.0)

    assert inputs == []
    assert errors == ["s.tif: no readable image"]


def test_prepare_registration_inputs_stops_when_cancelled():
    seen: list[str] = []

    with pytest.raises(Cancelled):
        elastix.prepare_registration_inputs(
            _unaligned(3),
            atlas=None,
            working_scale=1.0,
            on_progress=lambda _done, section: seen.append(section.id),
            should_cancel=lambda: len(seen) == 2,
        )

    assert seen == ["s0", "s1"]


# ---------------------------------------------------------------------------
# ElastixWorker: the parent side of the child-process protocol
# ---------------------------------------------------------------------------

# A stand-in for the elastix child: the same line protocol, no registration.
# It answers every section with one control point whose ``src_x`` is the child's
# process id, so a test can tell whether two jobs ran in the same child. The
# section id selects a behaviour:
#   "slow"  sleeps for a minute (a job to cancel)
#   "crash" kills the child before the section is answered
#   "bad"   is reported as an error, as the real child reports a section that fails
_FAKE_CHILD = f"""
import json, os, sys, time
from pathlib import Path
print({elastix._WORKER_READY!r}, flush=True)
for line in sys.stdin:
    cmd = line.strip()
    if not cmd or cmd == {elastix._WORKER_QUIT!r}:
        break
    job_dir = Path(cmd)
    job = json.loads((job_dir / "job.json").read_text())
    out = {{"results": {{}}, "errors": []}}
    for done, s in enumerate(job["sections"]):
        progress = {{"done": done, "total": len(job["sections"]), "id": s["id"]}}
        print({elastix._WORKER_PROGRESS!r} + json.dumps(progress), flush=True)
        if s["id"] == "slow":
            time.sleep(60)
        if s["id"] == "crash":
            os._exit(1)
        if s["id"] == "bad":
            out["errors"].append("bad: cannot read the section image")
        else:
            point = {{"src_x": os.getpid(), "src_y": 0, "dst_x": 0, "dst_y": 0, "auto": True}}
            info = {{"similarity": "atlas", "candidates": 3, "dropped": {{"excluded": 2}}}}
            out["results"][s["id"]] = {{"control_points": [point], "info": info}}
        (job_dir / "result.json").write_text(json.dumps(out))
    print({elastix._WORKER_DONE!r}, flush=True)
"""

_ATLAS_SHAPE = (8, 6, 10)


@pytest.fixture
def fake_worker():
    """An ElastixWorker whose child is ``_FAKE_CHILD``."""
    worker = elastix.ElastixWorker([sys.executable, "-c", _FAKE_CHILD])
    yield worker
    worker.shutdown()


def _input(sid: str = "s1", **overrides) -> dict:
    prepared = {
        "id": sid,
        "anchoring": list(CORONAL_25UM),
        "manual_cps": [],
        "section": np.zeros((4, 4, 1)),
        "template": np.zeros((2, 2)),
        "labels": np.zeros((2, 2), dtype=np.int32),
        "mask": None,
    }
    return prepared | overrides


def _child_pid(worker, **kwargs) -> int:
    """Run a one-section job and return the process id of the child that did it."""
    results, errors = worker.generate([_input()], _ATLAS_SHAPE, 25.0, ElastixParams(), **kwargs)
    assert errors == []
    (point,) = results["s1"].control_points
    return point.src_x


def test_generate_returns_the_child_results_and_reuses_the_warm_child(fake_worker):
    results, errors = fake_worker.generate([_input()], _ATLAS_SHAPE, 25.0, ElastixParams())

    assert errors == []
    assert list(results) == ["s1"]
    (point,) = results["s1"].control_points
    assert isinstance(point, ControlPoint) and point.auto
    # The run's diagnostics come back with the points.
    info = results["s1"].info
    assert (info.similarity, info.candidates, info.dropped.excluded) == ("atlas", 3, 2)
    assert _child_pid(fake_worker) == point.src_x  # the same child ran the next job


def test_generate_writes_the_job_with_the_atlas_params_and_channels_it_is_given(
    fake_worker, monkeypatch
):
    write_job = elastix._write_job
    signature = inspect.signature(write_job)
    written: list[dict] = []

    def record(*args, **kwargs):
        written.append(dict(signature.bind(*args, **kwargs).arguments))
        write_job(*args, **kwargs)

    monkeypatch.setattr(elastix, "_write_job", record)
    params = ElastixParams(grid_spacing_um=900.0)

    results, errors = fake_worker.generate(
        [_input("s1"), _input("s2")], _ATLAS_SHAPE, 10.0, params, channel_names=["DAPI", "GFP"]
    )

    (job,) = written
    assert [section["id"] for section in job["inputs"]] == ["s1", "s2"]
    assert tuple(job["atlas_shape"]) == (8, 6, 10)
    assert job["atlas_resolution_um"] == 10.0
    assert job["params"] == params
    assert list(job["channel_names"]) == ["DAPI", "GFP"]
    assert (list(results), errors) == (["s1", "s2"], [])  # the child got the job written


def test_generate_reports_each_section_the_child_starts(fake_worker):
    seen: list[tuple[int, int, str]] = []

    fake_worker.generate(
        [_input("s1"), _input("s2")],
        _ATLAS_SHAPE,
        25.0,
        ElastixParams(),
        on_progress=lambda done, total, sid: seen.append((done, total, sid)),
    )

    assert seen == [(0, 2, "s1"), (1, 2, "s2")]


def test_generate_without_inputs_starts_no_child(fake_worker, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))

    assert fake_worker.generate([], _ATLAS_SHAPE, 25.0, ElastixParams()) == ({}, [])


def test_a_section_the_child_reports_as_failed_leaves_the_others_and_the_warm_child(fake_worker):
    first_pid = _child_pid(fake_worker)

    results, errors = fake_worker.generate(
        [_input("s1"), _input("bad"), _input("s3")], _ATLAS_SHAPE, 25.0, ElastixParams()
    )

    assert list(results) == ["s1", "s3"]
    assert errors == ["bad: cannot read the section image"]
    assert _child_pid(fake_worker) == first_pid  # a failed section is not a crash


def test_a_broken_pipe_to_the_child_is_reported_as_not_available(fake_worker):
    first_pid = _child_pid(fake_worker)
    checks = 0

    def child_dies_before_the_job_is_sent() -> bool:
        # The second check is the one after the job is written, before it is
        # sent: the child that is to take the job dies there. Its output ends
        # only once it is gone; on Windows the venv's python.exe is a launcher,
        # and the interpreter it started, which holds the pipe, dies after it.
        nonlocal checks
        checks += 1
        if checks == 2:
            fake_worker._proc.kill()
            fake_worker._proc.stdout.read()
        return False

    with pytest.raises(RuntimeError, match=r"^automatic-registration worker is not available$"):
        fake_worker.generate(
            [_input()],
            _ATLAS_SHAPE,
            25.0,
            ElastixParams(),
            should_cancel=child_dies_before_the_job_is_sent,
        )

    assert _child_pid(fake_worker) != first_pid  # the next job gets a new child


@pytest.mark.parametrize(
    ("section_ids", "finished", "expected_errors"),
    [
        (
            # The child's own error for "bad" is kept; "s4", never started, is
            # only covered by the crash message.
            ["s1", "bad", "crash", "s4"],
            ["s1"],
            [
                "bad: cannot read the section image",
                "automatic-registration worker crashed; partial results returned",
            ],
        ),
        (["crash"], [], ["automatic-registration worker crashed"]),
    ],
    ids=["mid_batch", "before_any_result"],
)
def test_a_child_crash_is_contained_and_the_next_job_gets_a_new_child(
    fake_worker, section_ids, finished, expected_errors
):
    first_pid = _child_pid(fake_worker)

    results, errors = fake_worker.generate(
        [_input(sid) for sid in section_ids], _ATLAS_SHAPE, 25.0, ElastixParams()
    )

    assert list(results) == finished  # what the child had written before it died
    assert errors == expected_errors
    assert _child_pid(fake_worker) != first_pid


def test_generate_kills_the_child_when_cancelled_mid_job(fake_worker):
    first_pid = _child_pid(fake_worker)
    running = threading.Event()  # set once the child reports the slow section
    start = time.monotonic()

    with pytest.raises(Cancelled):
        fake_worker.generate(
            [_input("slow")],
            _ATLAS_SHAPE,
            25.0,
            ElastixParams(),
            on_progress=lambda *_: running.set(),
            should_cancel=running.is_set,
        )

    assert time.monotonic() - start < 30  # not the minute the section takes
    assert _child_pid(fake_worker) != first_pid  # killed; a new child took the next job


def test_a_cancel_before_the_job_is_sent_keeps_the_warm_child(fake_worker):
    first_pid = _child_pid(fake_worker)
    answers = iter([False])  # passes the first check, cancels at the one before sending

    with pytest.raises(Cancelled):
        fake_worker.generate(
            [_input()],
            _ATLAS_SHAPE,
            25.0,
            ElastixParams(),
            should_cancel=lambda: next(answers, True),
        )

    assert _child_pid(fake_worker) == first_pid


def test_generate_starts_nothing_when_already_cancelled(fake_worker, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))

    with pytest.raises(Cancelled):
        fake_worker.generate(
            [_input()], _ATLAS_SHAPE, 25.0, ElastixParams(), should_cancel=lambda: True
        )


def test_a_late_cancel_does_not_touch_the_next_job(fake_worker):
    cancel = False
    first_pid = _child_pid(fake_worker, should_cancel=lambda: cancel)
    cancel = True  # e.g. a Cancel click landing as the first job returned

    # The job's watchdog is gone, so nothing is left to act on that cancel ...
    assert [t for t in threading.enumerate() if t.name == "kill-on-cancel"] == []
    # ... and the warm child runs the next job.
    assert _child_pid(fake_worker) == first_pid
