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
from verso.engine.model.project import AtlasRef, Preprocessing, Project

_SHAPE_25UM = (528, 320, 456)


# ---------------------------------------------------------------------------
# Data-model round-trips
# ---------------------------------------------------------------------------


def test_control_point_auto_round_trip():
    auto = ControlPoint(0.5, 0.5, 0.51, 0.49, auto=True)
    assert ControlPoint.from_dict(auto.to_dict()).auto is True
    # auto=False stays out of the serialized dict (legacy-compatible JSON).
    manual = ControlPoint(0.1, 0.2, 0.3, 0.4)
    assert "auto" not in manual.to_dict()
    assert ControlPoint.from_dict(manual.to_dict()).auto is False
    # Legacy dicts without the key default to manual.
    assert ControlPoint.from_dict({"src_x": 0, "src_y": 0, "dst_x": 0, "dst_y": 0}).auto is False


def test_elastix_params_round_trip_and_partial_defaults():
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
    # Missing keys fall back to defaults; unknown keys are ignored.
    partial = ElastixParams.from_dict({"grid_spacing_um": 800, "no_such_setting": 1})
    assert partial == ElastixParams(grid_spacing_um=800.0)
    assert isinstance(partial.grid_spacing_um, float)


@pytest.mark.parametrize("channel", ["auto", "mean", "DAPI", 0, 3])
def test_the_registration_channel_is_a_name_or_an_index(channel):
    stored = json.loads(json.dumps(ElastixParams(registration_channel=channel).to_dict()))
    loaded = ElastixParams.from_dict(stored).registration_channel
    assert loaded == channel and type(loaded) is type(channel)


def test_parameters_stored_in_pixels_are_replaced_by_the_defaults(caplog):
    """The previous schema cannot be converted without each section's pixel size."""
    stored = {
        "grid_spacing": 64,
        "n_resolutions": 4,
        "max_iterations": 250,
        "n_samples": 4096,
        "registration_scale": 0.5,
        "mask_dilation_register": 50,
        "mask_dilation_cp": 80,
    }
    with caplog.at_level("INFO", logger="verso.engine.model.elastix"):
        assert ElastixParams.from_dict(stored) == ElastixParams()
    assert "in pixels" in caplog.text


def test_unknown_similarity_or_contrast_is_refused():
    with pytest.raises(ValueError, match="similarity"):
        ElastixParams(similarity="template")
    with pytest.raises(ValueError, match="contrast"):
        ElastixParams(contrast="gamma")


def test_project_elastix_params_round_trip():
    p = Project(
        name="x",
        atlas=AtlasRef(name="allen_mouse_25um"),
        elastix_params=ElastixParams(n_samples=999),
    )
    assert Project.from_dict(p.to_dict()).elastix_params.n_samples == 999
    # Absent → None (use built-in defaults).
    p2 = Project(name="y", atlas=AtlasRef(name="allen_mouse_25um"))
    assert Project.from_dict(p2.to_dict()).elastix_params is None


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
    assert res["resolution_um"] == 25
    assert res["shape"] == [528, 320, 456]
    assert res["lines"], "no anchor lines packaged"
    for name, points in res["lines"].items():
        assert np.asarray(points, dtype=float).shape[1:] == (3,), name
        assert len(points) >= 2, name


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


def test_curated_lines_cross_the_same_plane_at_any_resolution():
    """The packaged lines on a 10 µm plane land 2.5× further out than on 25 µm."""
    at_25um = anchor_source_points(CORONAL_25UM, _SHAPE_25UM, 456, 320)
    coronal_10um = [0.0, 660.0, 0.0, 1140.0, 0.0, 0.0, 0.0, 0.0, 800.0]
    at_10um = anchor_source_points(coronal_10um, (1320, 800, 1140), 1140, 800)

    assert len(at_25um) > 0
    np.testing.assert_allclose(at_10um, 2.5 * at_25um, atol=1e-6)


def test_degenerate_anchoring_returns_empty():
    # u and v parallel → zero normal → no crossings.
    bad = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    assert len(anchor_source_points(bad, _SHAPE_25UM, 100, 100)) == 0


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
    assert m["NumberOfHistogramBins"] == ["32"]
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


def test_a_failed_two_reference_run_is_retried_with_the_template_only(three_lines, registered):
    registered.fail_on = (2,)

    manual = ControlPoint(200.0, 100.0, 203.0, 100.0)

    result = _register_section(manual_cps=[manual])

    assert [len(call.references) for call in registered.calls] == [2, 1]
    assert [call.pull_points for call in registered.calls] == [[manual], [manual]]
    assert (result.info.similarity, result.info.fell_back) == ("atlas", True)
    assert len(result.control_points) == 2


def test_a_failed_region_map_run_is_retried_with_the_template(three_lines, registered):
    registered.fail_on = (1,)
    registered.calls_before_success = 1

    result = _register_section(params=ElastixParams(similarity="labels"))

    assert len(registered.calls) == 2
    assert (result.info.similarity, result.info.fell_back) == ("atlas", True)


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


def test_the_point_of_a_dragged_automatic_point_is_not_created_again(three_lines, registered):
    dragged = ControlPoint(300.0, 50.0, 330.0, 90.0)  # the second crossing, moved 1.3 mm
    params = ElastixParams(exclusion_radius_um=0.0)

    result = _register_section(manual_cps=[dragged], params=params)

    assert result.control_points == [_auto(100.0, 150.0, 100.0, 150.0)]
    assert result.info.dropped == DroppedPoints(same_crossing=1)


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
#   "echo"  answers with what the child read from the job directory instead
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
        point = {{"src_x": os.getpid(), "src_y": 0, "dst_x": 0, "dst_y": 0, "auto": True}}
        if s["id"] == "echo":
            import numpy as np
            i = s["index"]
            mask = np.load(job_dir / f"mask_{{i}}.npy").sum() if s["has_mask"] else -1
            point = {{
                "src_x": float(np.load(job_dir / f"section_{{i}}.npy").sum()),
                "src_y": float(np.load(job_dir / f"template_{{i}}.npy").sum()),
                "dst_x": float(mask),
                "dst_y": float(np.load(job_dir / f"labels_{{i}}.npy").sum()),
            }}
            seen = {{k: s[k] for k in ("anchoring", "manual_cps")}}
            seen.update({{k: job[k] for k in job if k != "sections"}})
            out["errors"].append(json.dumps(seen))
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


def test_generate_hands_the_child_the_arrays_and_settings_to_register_with(fake_worker):
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, :3] = True
    prepared = _input(
        "echo",
        section=np.full((4, 4, 1), 2.0),
        template=np.full((2, 2), 12.0),
        labels=np.full((2, 2), 5, dtype=np.int32),
        mask=mask,
        manual_cps=[ControlPoint(1.0, 2.0, 3.0, 4.0)],
    )
    params = ElastixParams(grid_spacing_um=900.0)

    results, errors = fake_worker.generate(
        [_input(), prepared], _ATLAS_SHAPE, 10.0, params, channel_names=["DAPI", "GFP"]
    )

    # Sums of the arrays saved for *this* section (index 1): 16·2, 4·12, 3 True, 4·5.
    assert results["echo"].control_points == [ControlPoint(32.0, 48.0, 3.0, 20.0)]
    (echoed,) = errors
    seen = json.loads(echoed)
    assert seen["anchoring"] == CORONAL_25UM
    assert seen["manual_cps"] == [{"src_x": 1.0, "src_y": 2.0, "dst_x": 3.0, "dst_y": 4.0}]
    assert seen["atlas_shape"] == [8, 6, 10]
    assert seen["atlas_resolution_um"] == 10.0
    assert seen["channel_names"] == ["DAPI", "GFP"]
    assert ElastixParams(**seen["params"]) == params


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


@pytest.mark.parametrize(
    ("section_ids", "finished", "expected_errors"),
    [
        (
            ["s1", "crash"],
            ["s1"],
            ["automatic-registration worker crashed; partial results returned"],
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
