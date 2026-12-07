"""Tests for automatic (elastix) control-point generation.

These cover the pure-Python parts: anchor-line loading, plane crossings, the
control points built from a deformation, input preparation and the parent side
of the worker protocol. The native elastix registration itself is not exercised
here — it is slow, needs the atlas, and the optimizer segfaults under pytest's
output capture (it runs in an isolated subprocess in production; see
``verso.engine.elastix``). A fake ``itk`` module and a fake child process stand
in for it; the child's own code is tested in ``test_elastix_worker.py``.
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

from fakes import CORONAL_25UM
from verso.engine import auto_points, elastix
from verso.engine.auto_points import anchor_source_points, load_anchor_lines
from verso.engine.cancel import Cancelled
from verso.engine.elastix import auto_cp_unsupported_reason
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
# auto_control_points, on a fake itk
# ---------------------------------------------------------------------------


def _make_fake_itk(offset: float = 0.0) -> types.ModuleType:
    """A minimal stand-in for the native ``itk`` module.

    Registration does nothing but record what it was given, in
    ``registrations``: one dict per call with the ``fixed`` and ``moving``
    images, the parameter ``map``, the keyword arguments and the text of the
    point files (read during the call; they are temporary).

    Transformix is a *uniform translation*: resampling a coordinate ramp gives
    the ramp plus ``offset``, i.e. T(p) = p + offset on both axes.
    """
    ns = types.ModuleType("itk")
    ns.registrations = []

    class _Img:
        def __init__(self, arr):
            self.array = np.asarray(arr)
            self.spacing = None

        def SetSpacing(self, spacing):
            self.spacing = spacing

    class _ParamObj:
        @staticmethod
        def New():
            return _ParamObj()

        def GetDefaultParameterMap(self, name, n):
            return {"default": (name, n)}

        def AddParameterMap(self, m):
            self.map = m

    class _Transform:
        def SetParameter(self, idx, key, val):
            pass

    def _register(fixed, moving, parameter_object=None, **kwargs):
        points = {
            key: Path(kwargs[key]).read_text()
            for key in ("fixed_point_set_file_name", "moving_point_set_file_name")
            if key in kwargs
        }
        ns.registrations.append(
            {
                "fixed": fixed,
                "moving": moving,
                "map": parameter_object.map,
                "kwargs": kwargs,
                "points": points,
            }
        )
        return None, _Transform()

    ns.ParameterObject = _ParamObj
    ns.image_from_array = lambda arr: _Img(arr)
    ns.array_from_image = lambda img: img.array
    ns.transformix_filter = lambda image, tp: _Img(image.array + offset)
    ns.elastix_registration_method = _register
    return ns


@pytest.fixture
def fake_itk(monkeypatch, request):
    """The fake ``itk`` installed as the module; its offset is the indirect parameter."""
    fake = _make_fake_itk(getattr(request, "param", 0.0))
    monkeypatch.setitem(sys.modules, "itk", fake)
    return fake


def _blank() -> np.ndarray:
    return np.zeros((_H, _W), dtype=np.float32)


def _auto(src_x, src_y, dst_x, dst_y) -> ControlPoint:
    return ControlPoint(src_x, src_y, dst_x, dst_y, auto=True)


@pytest.mark.parametrize(
    ("fake_itk", "expected"),
    [
        # No deformation: each point stays on its source.
        (0.0, [_auto(100.0, 150.0, 100.0, 150.0), _auto(300.0, 50.0, 300.0, 50.0)]),
        # T(src) = src + 3, and dst = 2·src − T(src) undoes it: 3 px the other way.
        (3.0, [_auto(100.0, 150.0, 97.0, 147.0), _auto(300.0, 50.0, 297.0, 47.0)]),
        # dst = src − 60 leaves the image for the second point only (y = −10).
        (60.0, [_auto(100.0, 150.0, 40.0, 90.0)]),
        # A displacement throwing every destination off the section drops them all.
        (4000.0, []),
    ],
    indirect=["fake_itk"],
    ids=["identity", "shift_3px", "one_leaves_the_image", "all_leave_the_image"],
)
def test_auto_cps_sit_on_the_lines_and_follow_the_deformation(three_lines, fake_itk, expected):
    cps = elastix.auto_control_points(_blank(), _blank(), _WINDOW_25UM, _SHAPE_25UM)

    assert cps == expected


def test_auto_cps_are_created_only_near_the_tissue_mask(three_lines, fake_itk):
    mask = np.zeros((_H, _W), dtype=bool)
    mask[45:55, 295:305] = True  # around the second crossing

    cps = elastix.auto_control_points(
        _blank(),
        _blank(),
        _WINDOW_25UM,
        _SHAPE_25UM,
        mask=mask,
        params=ElastixParams(mask_dilation_cp=5),
    )

    assert cps == [_auto(300.0, 50.0, 300.0, 50.0)]


def test_empty_mask_is_not_passed_to_elastix(fake_itk):
    # An all-empty fixed mask makes the real elastix sampler abort with a generic
    # "Internal elastix error"; the guard must register without a mask instead of
    # attaching one. A non-empty mask is still attached.
    empty_mask = np.zeros((_H, _W), dtype=bool)
    elastix.auto_control_points(_blank(), _blank(), CORONAL_25UM, _SHAPE_25UM, mask=empty_mask)
    assert "fixed_mask" not in fake_itk.registrations[-1]["kwargs"]

    tissue_mask = np.zeros((_H, _W), dtype=bool)
    tissue_mask[40:60, 50:70] = True
    elastix.auto_control_points(_blank(), _blank(), CORONAL_25UM, _SHAPE_25UM, mask=tissue_mask)
    assert fake_itk.registrations[-1]["kwargs"]["fixed_mask"].array.any()


def test_params_reach_elastix_and_points_stay_at_working_resolution(three_lines, fake_itk):
    params = ElastixParams(
        grid_spacing=64, n_resolutions=3, max_iterations=77, n_samples=999, registration_scale=0.5
    )

    cps = elastix.auto_control_points(_blank(), _blank(), _WINDOW_25UM, _SHAPE_25UM, params=params)

    (call,) = fake_itk.registrations
    assert call["map"]["default"] == ("bspline", 3)
    assert call["map"]["FinalGridSpacingInPhysicalUnits"] == ["64"]
    assert call["map"]["MaximumNumberOfIterations"] == ["77"]
    assert call["map"]["NumberOfSpatialSamples"] == ["999"]
    assert call["map"]["Metric"] == ["AdvancedMattesMutualInformation"]
    assert call["points"] == {}
    # Registered at half size, in working-resolution pixel units.
    for image in (call["fixed"], call["moving"]):
        assert image.array.shape == (_H // 2, _W // 2)
        assert image.spacing == (2.0, 2.0)
    assert cps == [_auto(100.0, 150.0, 100.0, 150.0), _auto(300.0, 50.0, 300.0, 50.0)]


def test_manual_points_constrain_the_registration_and_auto_ones_do_not(fake_itk):
    manual = ControlPoint(10.0, 20.0, 30.0, 40.0)
    stale_auto = _auto(1.0, 2.0, 3.0, 4.0)

    elastix.auto_control_points(
        _blank(), _blank(), CORONAL_25UM, _SHAPE_25UM, manual_cps=[manual, stale_auto]
    )

    (call,) = fake_itk.registrations
    # Fixed image = section (dst), moving image = template (src).
    assert call["points"] == {
        "fixed_point_set_file_name": "point\n1\n30.0 40.0\n",
        "moving_point_set_file_name": "point\n1\n10.0 20.0\n",
    }
    assert call["map"]["Registration"] == ["MultiMetricMultiResolutionRegistration"]
    assert call["map"]["Metric"] == [
        "AdvancedMattesMutualInformation",
        "CorrespondingPointsEuclideanDistanceMetric",
    ]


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


class _FakeAtlas:
    """Records what it was asked to slice and returns a recognisable template."""

    def __init__(self):
        self.sliced: list[tuple[list[float], int, int]] = []
        self.template = np.full((4, 6, 3), 7, dtype=np.uint8)

    def slice_reference(self, anchoring, w, h):
        self.sliced.append((list(anchoring), w, h))
        return self.template


def _aligned_section(tmp_path: Path, monkeypatch, *, flip_h=False, flip_v=False, cps=()):
    """A saved section whose 6×4 working image and mask are marked at the top-left."""
    from verso.engine.io import image_io
    from verso.engine.preprocessing import save_mask

    image = np.zeros((4, 6, 1), dtype=np.uint8)
    image[0, 0, 0] = 200
    mask = np.zeros((4, 6), dtype=bool)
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

    inputs, errors = elastix.prepare_registration_inputs([section], _FakeAtlas(), 1.0)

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
    atlas = _FakeAtlas()

    inputs, errors = elastix.prepare_registration_inputs([section], atlas, 1.0)

    assert errors == []
    (prepared,) = inputs
    assert prepared["id"] == "s"
    assert prepared["anchoring"] == CORONAL_25UM
    assert atlas.sliced == [(CORONAL_25UM, 6, 4)]  # the template is image-sized
    assert prepared["template"] is atlas.template
    assert prepared["manual_cps"] == [manual]


def test_prepare_registration_inputs_reports_an_unreadable_image(monkeypatch, tmp_path: Path):
    from verso.engine.io import image_io

    section = _aligned_section(tmp_path, monkeypatch)
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: None)

    inputs, errors = elastix.prepare_registration_inputs([section], _FakeAtlas(), 1.0)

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
                "dst_y": 0.0,
            }}
            seen = {{k: s[k] for k in ("anchoring", "manual_cps")}}
            seen.update(atlas_shape=job["atlas_shape"], params=job["params"])
            out["errors"].append(json.dumps(seen))
        out["results"][s["id"]] = [point]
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
        "template": np.zeros((4, 4, 3)),
        "mask": None,
    }
    return prepared | overrides


def _child_pid(worker, **kwargs) -> int:
    """Run a one-section job and return the process id of the child that did it."""
    results, errors = worker.generate([_input()], _ATLAS_SHAPE, ElastixParams(), **kwargs)
    assert errors == []
    (point,) = results["s1"]
    return point.src_x


def test_generate_returns_the_child_results_and_reuses_the_warm_child(fake_worker):
    results, errors = fake_worker.generate([_input()], _ATLAS_SHAPE, ElastixParams())

    assert errors == []
    assert list(results) == ["s1"]
    (point,) = results["s1"]
    assert isinstance(point, ControlPoint) and point.auto
    assert _child_pid(fake_worker) == point.src_x  # the same child ran the next job


def test_generate_hands_the_child_the_arrays_and_settings_to_register_with(fake_worker):
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, :3] = True
    prepared = _input(
        "echo",
        section=np.full((4, 4, 1), 2.0),
        template=np.ones((4, 4, 3)),
        mask=mask,
        manual_cps=[ControlPoint(1.0, 2.0, 3.0, 4.0)],
    )
    params = ElastixParams(grid_spacing=64)

    results, errors = fake_worker.generate([_input(), prepared], _ATLAS_SHAPE, params)

    # Sums of the arrays saved for *this* section (index 1): 16·2, 48·1, 3 True.
    assert results["echo"] == [ControlPoint(32.0, 48.0, 3.0, 0.0)]
    (echoed,) = errors
    seen = json.loads(echoed)
    assert seen["anchoring"] == CORONAL_25UM
    assert seen["manual_cps"] == [{"src_x": 1.0, "src_y": 2.0, "dst_x": 3.0, "dst_y": 4.0}]
    assert seen["atlas_shape"] == [8, 6, 10]
    assert ElastixParams(**seen["params"]) == params


def test_generate_reports_each_section_the_child_starts(fake_worker):
    seen: list[tuple[int, int, str]] = []

    fake_worker.generate(
        [_input("s1"), _input("s2")],
        _ATLAS_SHAPE,
        ElastixParams(),
        on_progress=lambda done, total, sid: seen.append((done, total, sid)),
    )

    assert seen == [(0, 2, "s1"), (1, 2, "s2")]


def test_generate_without_inputs_starts_no_child(fake_worker, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))

    assert fake_worker.generate([], _ATLAS_SHAPE, ElastixParams()) == ({}, [])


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
        [_input(sid) for sid in section_ids], _ATLAS_SHAPE, ElastixParams()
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
            [_input()], _ATLAS_SHAPE, ElastixParams(), should_cancel=lambda: next(answers, True)
        )

    assert _child_pid(fake_worker) == first_pid


def test_generate_starts_nothing_when_already_cancelled(fake_worker, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))

    with pytest.raises(Cancelled):
        fake_worker.generate([_input()], _ATLAS_SHAPE, ElastixParams(), should_cancel=lambda: True)


def test_a_late_cancel_does_not_touch_the_next_job(fake_worker):
    cancel = False
    first_pid = _child_pid(fake_worker, should_cancel=lambda: cancel)
    cancel = True  # e.g. a Cancel click landing as the first job returned

    # The job's watchdog is gone, so nothing is left to act on that cancel ...
    assert [t for t in threading.enumerate() if t.name == "kill-on-cancel"] == []
    # ... and the warm child runs the next job.
    assert _child_pid(fake_worker) == first_pid
