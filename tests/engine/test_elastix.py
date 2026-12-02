"""Tests for automatic (elastix) control-point generation.

These cover the pure-Python parts: anchor-line loading, mirroring, voxel
scaling, plane crossings, and the data-model round-trips. The native elastix
registration itself is not exercised here — it is slow, needs the atlas, and the
optimizer segfaults under pytest's output capture (it runs in an isolated
subprocess in production; see ``verso.engine.elastix``).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from verso.engine import elastix
from verso.engine.elastix import (
    anchor_source_points,
    auto_cp_unsupported_reason,
    load_anchor_lines,
)
from verso.engine.model.alignment import Alignment, ControlPoint
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import AtlasRef, Preprocessing, Project

# A centered coronal plane for the 25 µm Allen atlas (shape AP=528, DV=320, LR=456):
# origin at mid-AP, u spans the full ML width, v spans the full DV height.
_CORONAL_25UM = [0.0, 264.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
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
    params = ElastixParams(grid_spacing=64, n_resolutions=3, registration_scale=0.5)
    assert ElastixParams.from_dict(params.to_dict()) == params
    # Missing keys fall back to defaults.
    partial = ElastixParams.from_dict({"grid_spacing": 32})
    assert partial.grid_spacing == 32
    assert partial.n_resolutions == ElastixParams().n_resolutions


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


def test_auto_cp_unavailable_outside_ccf_space(atlas_without_capabilities):
    reason = auto_cp_unsupported_reason(atlas_without_capabilities.name)
    assert reason is not None and "CCFv3" in reason


# ---------------------------------------------------------------------------
# Curated anchor-line resource
# ---------------------------------------------------------------------------


def test_anchor_lines_loaded_and_mirrored():
    res = load_anchor_lines()
    assert res["resolution_um"] == 25
    assert res["shape"] == [528, 320, 456]
    lines = res["lines"]
    assert lines, "no anchor lines packaged"

    base_names = [n for n in lines if not n.endswith("_mirror")]
    for name in base_names:
        if "mid" in name.lower():
            # Midline lines are not mirrored.
            assert f"{name}_mirror" not in lines
        else:
            assert f"{name}_mirror" in lines, f"missing mirror for {name}"

    # Each polyline is a dense (N, 3) list of floats.
    sample = next(iter(lines.values()))
    assert len(sample) >= 2 and len(sample[0]) == 3


def test_anchor_lines_mirror_reflects_ml():
    res = load_anchor_lines()
    ml_max = res["shape"][2] - 1
    lines = res["lines"]
    name = next(n for n in lines if not n.endswith("_mirror") and "mid" not in n.lower())
    base = np.asarray(lines[name])
    mirror = np.asarray(lines[f"{name}_mirror"])
    # ML (x = column 2) is reflected; AP (z) and DV (y) unchanged.
    assert np.allclose(mirror[:, 2], ml_max - base[:, 2], atol=1e-6)
    assert np.allclose(mirror[:, 0], base[:, 0], atol=1e-6)
    assert np.allclose(mirror[:, 1], base[:, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# Plane crossing → source control points
# ---------------------------------------------------------------------------


def test_source_points_in_working_pixel_range():
    out_w, out_h = 456, 320
    src = anchor_source_points(_CORONAL_25UM, _SHAPE_25UM, out_w, out_h)
    assert src.ndim == 2 and src.shape[1] == 2
    assert len(src) > 0
    assert (src[:, 0] >= 0.0).all() and (src[:, 0] <= out_w).all()
    assert (src[:, 1] >= 0.0).all() and (src[:, 1] <= out_h).all()


def test_source_points_respect_mask_gate():
    full = anchor_source_points(_CORONAL_25UM, _SHAPE_25UM, 456, 320)
    mask = np.zeros((320, 456), dtype=bool)
    mask[120:200, 150:300] = True
    gated = anchor_source_points(_CORONAL_25UM, _SHAPE_25UM, 456, 320, cp_mask=mask)
    assert len(gated) <= len(full)
    # Every gated crossing lands inside the mask.
    for cx, cy in gated:
        rx = round(cx)
        ry = round(cy)
        assert mask[min(ry, 319), min(rx, 455)]


def test_source_points_scale_to_other_resolution():
    # The same anatomical plane on a 10 µm grid (2.5× finer) still yields points
    # in [0, 1]; the curated 25 µm coords are scaled by the atlas shape ratio.
    shape_10um = (1320, 800, 1140)
    coronal_10um = [0.0, 660.0, 0.0, 1140.0, 0.0, 0.0, 0.0, 0.0, 800.0]
    src = anchor_source_points(coronal_10um, shape_10um, 1140, 800)
    assert len(src) > 0
    assert (src[:, 0] >= 0.0).all() and (src[:, 0] <= 1140.0).all()
    assert (src[:, 1] >= 0.0).all() and (src[:, 1] <= 800.0).all()


def test_degenerate_anchoring_returns_empty():
    # u and v parallel → zero normal → no crossings.
    bad = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    assert len(anchor_source_points(bad, _SHAPE_25UM, 100, 100)) == 0


# ---------------------------------------------------------------------------
# auto_control_points: destination gating
# ---------------------------------------------------------------------------


def _make_fake_itk(offset: float) -> types.ModuleType:
    """A minimal stand-in for the native ``itk`` module.

    Models transformix on a coordinate ramp as a *uniform translation*: the
    resampled value at each pixel is the input value plus ``offset``. With
    ``offset == 0`` the recovered deformation is the identity (destinations land
    back on their sources); a large ``offset`` shifts every destination far off
    the section, which is what the real optimizer can do near tissue edges.
    """
    ns = types.ModuleType("itk")

    class _Img:
        def __init__(self, arr):
            self.array = np.asarray(arr, dtype=np.float32)

        def SetSpacing(self, spacing):
            pass

    class _ParamObj:
        @staticmethod
        def New():
            return _ParamObj()

        def GetDefaultParameterMap(self, name, n):
            return {}

        def AddParameterMap(self, m):
            pass

    class _Transform:
        def SetParameter(self, idx, key, val):
            pass

    ns.ParameterObject = _ParamObj
    ns.image_from_array = lambda arr: _Img(arr)
    ns.array_from_image = lambda img: img.array
    ns.transformix_filter = lambda image, tp: _Img(image.array + offset)
    ns.elastix_registration_method = lambda fixed, moving, parameter_object=None, **kw: (
        None,
        _Transform(),
    )
    return ns


def test_auto_cps_inside_image_are_kept(monkeypatch):
    # Identity deformation: every destination stays on the section, so all the
    # plane-crossing source points survive as auto control points.
    w, h = 120, 100
    section = np.zeros((h, w), dtype=np.float32)
    template = np.zeros((h, w), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "itk", _make_fake_itk(0.0))

    cps = elastix.auto_control_points(section, template, _CORONAL_25UM, _SHAPE_25UM)

    assert len(cps) > 0
    for cp in cps:
        assert cp.auto is True
        assert 0.0 <= cp.dst_x <= w and 0.0 <= cp.dst_y <= h


def test_auto_cps_outside_image_are_dropped(monkeypatch):
    # A large uniform displacement throws every destination far off-section; the
    # destination gate must discard them all rather than emit off-image points.
    w, h = 120, 100
    section = np.zeros((h, w), dtype=np.float32)
    template = np.zeros((h, w), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "itk", _make_fake_itk(10.0 * w))

    cps = elastix.auto_control_points(section, template, _CORONAL_25UM, _SHAPE_25UM)

    assert cps == []


def test_empty_mask_is_not_passed_to_elastix(monkeypatch):
    # An all-empty fixed mask makes the real elastix sampler abort with a generic
    # "Internal elastix error"; the guard must register without a mask instead of
    # attaching one. A non-empty mask is still attached.
    w, h = 120, 100
    section = np.zeros((h, w), dtype=np.float32)
    template = np.zeros((h, w), dtype=np.float32)
    captured: list[dict] = []

    class _Transform:
        def SetParameter(self, idx, key, val):
            pass

    def _record(fixed, moving, parameter_object=None, **kw):
        captured.append(kw)
        return None, _Transform()

    fake = _make_fake_itk(0.0)
    fake.elastix_registration_method = _record
    monkeypatch.setitem(sys.modules, "itk", fake)

    empty_mask = np.zeros((h, w), dtype=bool)
    elastix.auto_control_points(section, template, _CORONAL_25UM, _SHAPE_25UM, mask=empty_mask)
    assert captured and "fixed_mask" not in captured[-1]

    captured.clear()
    tissue_mask = np.zeros((h, w), dtype=bool)
    tissue_mask[40:60, 50:70] = True
    elastix.auto_control_points(section, template, _CORONAL_25UM, _SHAPE_25UM, mask=tissue_mask)
    assert captured and "fixed_mask" in captured[-1]


# ---------------------------------------------------------------------------
# Batch progress reporting
# ---------------------------------------------------------------------------


def test_prepare_registration_inputs_reports_progress_per_section():
    """``on_progress`` fires once per section, in order, even when one fails."""
    from types import SimpleNamespace

    from verso.engine.model.alignment import Alignment

    sections = [
        SimpleNamespace(
            id=f"s{i}",
            original_path=f"/tmp/slice_{i}.tif",
            # Unanchored: prepare records an error and skips the image load, so
            # this exercises the progress callback without touching the disk.
            alignment=Alignment(),
        )
        for i in range(3)
    ]

    seen: list[tuple[int, str]] = []
    inputs, errors = elastix.prepare_registration_inputs(
        sections,
        atlas=None,
        working_scale=1.0,
        on_progress=lambda done, section: seen.append((done, section.id)),
    )

    assert seen == [(0, "s0"), (1, "s1"), (2, "s2")]
    assert inputs == []
    assert len(errors) == 3


def test_prepare_registration_inputs_refuses_proposals_and_unsaved_plane_edits():
    """Only a saved, unedited plane is registered; the rest fail loudly, per section."""
    from types import SimpleNamespace

    from verso.engine.model.alignment import Alignment

    proposal = Alignment()
    proposal.set_auto_proposal(list(_CORONAL_25UM), source="series_interpolation")
    edited = Alignment.from_plane(_CORONAL_25UM)
    edited.current_anchoring = [v + 1.0 for v in _CORONAL_25UM]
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


# ---------------------------------------------------------------------------
# Flipped sections (issue #73)
# ---------------------------------------------------------------------------


class _FakeAtlas:
    def slice_reference(self, anchoring, w, h):
        return np.zeros((h, w, 3), dtype=np.uint8)


def test_prepare_registration_inputs_uses_displayed_frame(monkeypatch, tmp_path: Path):
    """Elastix registers the flipped image and mask, the frame the template is in."""
    from verso.engine import elastix
    from verso.engine.io import image_io
    from verso.engine.preprocessing import save_mask

    image = np.zeros((4, 6, 1), dtype=np.uint8)
    image[0, 0, 0] = 200  # top-left on disk
    mask = np.zeros((4, 6), dtype=bool)
    mask[0, 0] = True
    mask_path = tmp_path / "m.png"
    save_mask(mask, mask_path)
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: image)

    section = SimpleNamespace(
        id="s",
        original_path="/tmp/s.tif",
        alignment=Alignment.from_plane(_CORONAL_25UM),
        preprocessing=Preprocessing(
            flip_horizontal=True, flip_vertical=True, slice_mask_path=str(mask_path)
        ),
        warp=SimpleNamespace(control_points=[]),
    )
    inputs, errors = elastix.prepare_registration_inputs([section], _FakeAtlas(), 1.0)

    assert errors == []
    assert inputs[0]["section"][3, 5, 0] == 200  # bottom-right once displayed
    assert inputs[0]["section"][0, 0, 0] == 0
    assert inputs[0]["mask"][3, 5] and not inputs[0]["mask"][0, 0]
