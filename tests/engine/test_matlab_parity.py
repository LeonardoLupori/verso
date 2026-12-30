"""Cross-language numerical parity between the Python engine and the MATLAB port.

The MATLAB port (``matlab/+verso``) re-implements the coordinate math by hand, so
the two engines can silently drift.  This module is the Python half of a
golden-fixture contract that pins them together:

- ``build_cases()`` runs the **live Python engine** over a fixed set of inputs and
  records the outputs.
- In normal mode this test asserts the freshly-computed cases equal the committed
  fixture ``matlab/tests/fixtures/parity.json`` — so any change to Python numerics
  turns CI red until the fixture is regenerated on purpose.
- The MATLAB suite (``matlab/tests/tParity.m``) reads the *same* JSON, runs the
  MATLAB implementation over the identical inputs, and asserts it matches the
  committed expected values.

Transitively ``python == fixture`` and ``matlab == fixture`` give ``python ==
matlab`` with no Python-in-MATLAB bridge: JSON is the language-neutral boundary.

Regenerate after an intentional numeric change::

    UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_parity.py

then re-run the MATLAB suite (``runtests('matlab/tests')``) and commit the JSON.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from fakes import fake_atlas, make_project, make_section
from verso.engine.anchoring import anchoring_to_vectors
from verso.engine.atlas import AtlasVolume, _sample_voxel_indices
from verso.engine.constants import SUPPORTED_ATLASES
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, Section
from verso.engine.registration import VersoRegistration
from verso.engine.warping import (
    warp_points_atlas_to_section,
    warp_points_section_to_atlas,
)

FIXTURE = Path(__file__).resolve().parents[2] / "matlab" / "tests" / "fixtures" / "parity.json"
TOL = 1e-9

# Small synthetic atlas geometry shared with tParity.m / tVersoRegistration.m.
_AP, _DV, _LR = 20, 16, 24
_RES_UM = 25.0


# ---------------------------------------------------------------------------
# Project builders (mirror matlab/tests helpers so both sides load identical JSON)
# ---------------------------------------------------------------------------


def _canonical_anchoring(position: float) -> list[float]:
    """Coronal (AP) plane spanning full LR x DV at the given AP position."""
    return [0.0, float(position), 0.0, float(_LR), 0.0, 0.0, 0.0, 0.0, float(_DV)]


def _section(
    sid: str,
    position: float,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    control_points: list[tuple[float, float, float, float]] = (),
    work: tuple[int, int] = (48, 32),
    full: tuple[int, int] = (96, 64),
    complete: bool = True,
) -> Section:
    """A section with a saved plane at ``position``; not ``complete``: the plane, not saved."""
    section = make_section(
        sid,
        int(position),
        flip_h=flip_h,
        flip_v=flip_v,
        plane=_canonical_anchoring(position),
        cps=[ControlPoint(*cp) for cp in control_points],
        work=work,
        full=full,
    )
    if not complete:
        section.alignment.status = AlignmentStatus.IN_PROGRESS
    return section


def _project(sections: list[Section]) -> dict:
    """The project file's content, as the MATLAB side reads it."""
    project = make_project(
        *sections,
        name="parity",
        atlas=AtlasRef(name="allen_mouse_25um", resolution_um=_RES_UM, shape=(_AP, _DV, _LR)),
        working_scale=0.5,
    )
    return json.loads(json.dumps(project.to_dict()))


def _reg(project: dict) -> VersoRegistration:
    # The registration reads the file once, so the folder can go straight away.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "project-verso.json"
        path.write_text(json.dumps(project))
        return VersoRegistration(path)


# ---------------------------------------------------------------------------
# Case inputs
# ---------------------------------------------------------------------------

# (name, points_norm, src_px, dst_px, work_w, work_h) — shared by both warp dirs.
_WARP_INPUTS = [
    ("empty", [[0.3, 0.4], [0.7, 0.2]], [], [], 48, 32),
    ("identity", [[0.3, 0.4], [0.9, 0.1]], [[10.0, 8.0]], [[10.0, 8.0]], 48, 32),
    (
        "three_cp_square",
        [[0.4, 0.5], [0.1, 0.1], [0.95, 0.95], [0.5, 0.5]],
        [[10.0, 8.0], [30.0, 20.0], [40.0, 12.0]],
        [[14.0, 6.0], [26.0, 24.0], [38.0, 16.0]],
        48,
        32,
    ),
    (
        # The first control point twice (#154): MATLAB's delaunayTriangulation
        # drops a repeated point and numbers the rest again. Same result as
        # three_cp_square.
        "repeated_control_point",
        [[0.4, 0.5], [0.1, 0.1], [0.95, 0.95], [0.5, 0.5]],
        [[10.0, 8.0], [10.0, 8.0], [30.0, 20.0], [40.0, 12.0]],
        [[14.0, 6.0], [14.0, 6.0], [26.0, 24.0], [38.0, 16.0]],
        48,
        32,
    ),
    (
        "aspect_wide",
        [[0.25, 0.75], [0.6, 0.3]],
        [[12.0, 8.0], [50.0, 10.0], [30.0, 28.0]],
        [[16.0, 6.0], [46.0, 14.0], [28.0, 26.0]],
        64,
        32,
    ),
    (
        "outside_hull",
        [[-0.4, 0.5], [1.5, 0.5], [0.5, 0.5]],
        [[10.0, 8.0], [30.0, 20.0], [40.0, 12.0]],
        [[14.0, 6.0], [26.0, 24.0], [38.0, 16.0]],
        48,
        32,
    ),
    # The three below are where the two warp directions differ (#116). Keep such
    # point sets generic: no four points on one circle (corner anchors
    # included) and no symmetric fold, because MATLAB and qhull break those
    # ties differently.
    (
        "differing_meshes",
        [[0.72, 0.31], [0.57, 0.23], [0.83, 0.2], [0.43, 0.15], [0.69, 0.13], [0.36, 0.57]],
        [[101.0, 41.0], [63.0, 61.0], [96.0, 31.0], [12.0, 68.0], [68.0, 39.0]],
        [[100.0, 33.0], [61.0, 58.0], [103.0, 20.0], [22.0, 62.0], [70.0, 43.0]],
        120,
        80,
    ),
    (
        "folded",
        [[0.5, 0.63], [0.53, 0.65], [0.56, 0.68], [0.27, 0.61], [0.31, 0.64]],
        [[41.0, 43.0], [43.0, 49.0], [87.0, 26.0]],
        [[50.0, 40.0], [109.0, 32.0], [92.0, 55.0]],
        240,
        80,
    ),
    (
        "single_point",
        [[0.66, 0.06]],
        [[101.0, 41.0], [63.0, 61.0], [96.0, 31.0], [12.0, 68.0], [68.0, 39.0]],
        [[100.0, 33.0], [61.0, 58.0], [103.0, 20.0], [22.0, 62.0], [70.0, 43.0]],
        120,
        80,
    ),
]

_ANCHORING_INPUTS = [
    ("canonical", _canonical_anchoring(10.0)),
    ("tilted", [1.0, 2.0, 3.0, 20.0, 1.0, 0.5, 0.0, -2.0, 15.0]),
]

_VOXEL_INPUTS = [
    ("boundaries", [[3.0, 4.0, 5.0], [3.5, 4.5, 5.5], [3.9, 4.1, 5.0]]),
    ("negatives", [[-0.5, -0.5, -0.5], [0.0, 0.0, 0.0], [11.2, 8.9, 7.1]]),
    # Warped coordinates that are exactly on a voxel boundary but arrive a few
    # ulps off it -- below in one language, above in the other (seen on a real
    # atlas). Both must snap to the integer; a real 1e-6 offset must not.
    (
        "boundary_float_noise",
        [
            [32.999999999999993, 52.000000000000014, 51.999999999999986],
            [33.0, 9.9999999999999982, 10.000000000000002],
            [51.000000000000007, 4.0, 4.0],
            [33.0 - 1e-6, 10.0 - 1e-6, 52.0 - 1e-6],
        ],
    ),
]


def _warp_cases(fn) -> list[dict]:
    cases = []
    for name, pts, src, dst, w, h in _WARP_INPUTS:
        out = fn(
            np.array(pts, dtype=np.float64).reshape(-1, 2),
            np.array(src, dtype=np.float64).reshape(-1, 2),
            np.array(dst, dtype=np.float64).reshape(-1, 2),
            w,
            h,
        )
        cases.append(
            {
                "name": name,
                "points_norm": pts,
                "src_px": src,
                "dst_px": dst,
                "work_w": w,
                "work_h": h,
                "expected": out.tolist(),
            }
        )
    return cases


def _anchoring_cases() -> list[dict]:
    cases = []
    for name, anch in _ANCHORING_INPUTS:
        o, u, v = anchoring_to_vectors(anch)
        cases.append({"name": name, "anchoring": anch, "ouv": np.vstack([o, u, v]).tolist()})
    return cases


def _voxel_cases() -> list[dict]:
    cases = []
    for name, coords in _VOXEL_INPUTS:
        arr = np.array(coords, dtype=np.float64)
        lr, ap, dv = _sample_voxel_indices(arr[:, 0], arr[:, 1], arr[:, 2])
        cases.append(
            {
                "name": name,
                "coords_lr_ap_dv": coords,
                "expected_idx": np.column_stack([lr, ap, dv]).tolist(),
            }
        )
    return cases


def _reference_cases() -> list[dict]:
    """Template gray levels: every value 0..516 (the Allen template's max).

    Python multiplies in float32 and truncates; rounding instead changes 256 of
    these 517 values, so every off-by-one gray level shows up. Also covers the
    maximum (255) and out-of-bounds points.
    """
    shape = (4, 11, 12)  # (AP, DV, LR): 528 voxels >= 517 values
    reference = (np.arange(np.prod(shape)) % 517).astype(np.uint16).reshape(shape)
    atlas = fake_atlas(reference=reference)

    # One point at the centre of each voxel: voxel j covers [j, j + 1).
    ap, dv, lr = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    coords = np.column_stack([lr.ravel(), ap.ravel(), dv.ravel()]) + 0.5
    coords = np.vstack([coords, [[-1.0, 1.0, 1.0], [5.0, 4.5, 1.0], [5.0, 1.0, 11.5]]])
    gray, inside = atlas.sample_reference_at(coords)
    return [
        {
            "name": "all_values_0_to_516",
            "shape": list(shape),
            "reference": reference.ravel().tolist(),  # flat, C order
            "ref_scale": atlas._reference_scale,
            "coords_lr_ap_dv": coords.tolist(),
            "expected_gray": gray.astype(int).tolist(),
            "expected_in_bounds": inside.tolist(),
        }
    ]


# Region ids for the image_to_atlas fake atlas, incl. one above 2^16.
_LABEL_TABLE = np.array([0, 997, 8, 567, 614454277, 1009, 315], dtype=np.uint32)


def _image_atlas() -> AtlasVolume:
    """Fake atlas for whole-image parity: regions change on integer voxel
    boundaries along every axis, and the template spans 0..516."""
    ap, dv, lr = np.meshgrid(np.arange(_AP), np.arange(_DV), np.arange(_LR), indexing="ij")
    return fake_atlas(
        _LABEL_TABLE[(lr // 3 + 2 * (dv // 2) + 3 * (ap // 5)) % 7],
        reference=(np.arange(_AP * _DV * _LR) % 517).astype(np.uint16).reshape(_AP, _DV, _LR),
        color_dict={int(v): (0, 0, 0) for v in _LABEL_TABLE},
    )


def _image_atlas_payload() -> dict:
    atlas = _image_atlas()
    return {
        "shape": [_AP, _DV, _LR],
        "annotation": atlas._annotation.ravel().tolist(),  # flat, C order
        "reference": atlas._reference.ravel().tolist(),
        "ref_scale": atlas._reference_scale,
    }


def _image_cases(projects: dict[str, dict]) -> list[dict]:
    """Whole-image ``image_to_atlas`` on the fake atlas, every kind.

    The section is 2 px per voxel, so pixel edges hit voxel boundaries, and
    the control points sit on round working pixels: many warped coordinates
    are integers up to float noise, which the two languages must resolve to
    the same voxel. Flipped sections are covered by the coordinate cases.
    """
    specs = [
        ("plain", _section("s1", 10.0, work=(48, 32), full=(48, 32))),
        (
            "warp_cps",
            _section(
                "s1",
                10.0,
                control_points=[
                    (12.0, 8.0, 16.0, 8.0),
                    (36.0, 24.0, 32.0, 20.0),
                    (24.0, 16.0, 24.0, 12.0),
                    (8.0, 28.0, 10.0, 26.0),
                ],
                work=(48, 32),
                full=(48, 32),
            ),
        ),
    ]
    cases = []
    for name, sec in specs:
        project = _project([sec])
        rel = f"projects/image_{name}.json"
        projects[rel] = project
        reg = _reg(project)
        reg._atlas_volume = _image_atlas()
        for kind in ("annotation", "template", "boundary"):
            img = reg.image_to_atlas("s1", kind=kind)
            expected = img.tolist() if kind == "boundary" else img.astype(int).tolist()
            cases.append(
                {
                    "name": f"{name}_{kind}",
                    "project_file": rel,
                    "slice": "s1",
                    "kind": kind,
                    "expected": expected,  # (H, W) rows
                }
            )
    return cases


def _image_to_atlas_cases(projects: dict[str, dict]) -> list[dict]:
    specs = [
        ("plain_voxel", _section("s1", 10.0), [[30.0, 20.0], [70.0, 50.0]], "full", "voxel"),
        (
            "flips_voxel",
            _section("s1", 10.0, flip_h=True, flip_v=True),
            [[30.0, 20.0]],
            "full",
            "voxel",
        ),
        ("working_voxel", _section("s1", 10.0), [[12.0, 8.0]], "working", "voxel"),
        ("units_um", _section("s1", 10.0), [[30.0, 20.0]], "full", "um"),
        (
            "warp_cps",
            _section(
                "s1",
                10.0,
                control_points=[
                    (10.0, 8.0, 14.0, 6.0),
                    (30.0, 20.0, 26.0, 24.0),
                    (40.0, 12.0, 38.0, 16.0),
                ],
                work=(48, 32),
                full=(48, 32),
            ),
            [[14.0, 6.0], [26.0, 24.0], [38.0, 16.0], [999.0, 20.0], [-5.0, 10.0]],
            "full",
            "voxel",
        ),
    ]
    cases = []
    for name, sec, pts, space, units in specs:
        project = _project([sec])
        rel = f"projects/img_{name}.json"
        projects[rel] = project
        reg = _reg(project)
        coords, inside = reg.coord_image_to_atlas(
            "s1", pts, space=space, units=units, return_valid=True
        )
        cases.append(
            {
                "name": name,
                "project_file": rel,
                "slice": "s1",
                "points": pts,
                "space": space,
                "units": units,
                "expected_xyz": coords.tolist(),
                "expected_inside": inside.tolist(),
            }
        )
    return cases


def _atlas_to_image_case(name, project, xyz, projects) -> dict:
    rel = f"projects/atlas_{name}.json"
    projects[rel] = project
    res = _reg(project).coord_atlas_to_image(xyz, space="full", units="voxel")
    return {
        "name": name,
        "project_file": rel,
        "xyz": xyz,
        "space": "full",
        "units": "voxel",
        "expected_section_id": [str(s) for s in res.section_id],
        "expected_valid": [bool(b) for b in res.valid],
        # Non-finite (uncovered) xy/distance are stored as 0.0 so the JSON stays
        # finite; the MATLAB side only compares them where ``valid`` is true.
        "expected_xy": np.where(np.isfinite(res.xy), res.xy, 0.0).tolist(),
        "expected_distance": [float(d) if np.isfinite(d) else 0.0 for d in res.distance],
    }


def _warped_border_case(projects) -> dict:
    """Control points that move the image border across the atlas frame (#153).

    The points come from s1's own image border and corners, so they return a
    rounding error off it, plus a grid reaching past the frame, of which some
    points are on s1's image, some only on s2's and some on neither.
    """
    warped = _section("s1", 8.0, control_points=[(3.0, 9.0, 7.0, 10.0), (44.0, 21.0, 47.0, 20.0)])
    project = _project([warped, _section("s2", 14.0)])
    border = [[0.0, 0.0], [96.0, 64.0], [0.0, 21.0], [96.0, 37.0], [31.0, 0.0], [55.0, 64.0]]
    xyz = _reg(project).coord_image_to_atlas("s1", border).tolist()
    xyz += [[lr, 9.0, dv] for lr in (-0.7, 0.3, 1.9, 23.1, 23.8, 24.6) for dv in (2.3, 5.1, 10.7)]
    return _atlas_to_image_case("warped_border", project, xyz, projects)


def _atlas_to_image_cases(projects: dict[str, dict]) -> list[dict]:
    return [
        # Covered: each voxel lies on a section's footprint → all valid.
        _atlas_to_image_case(
            "covered_nearest_plane",
            _project([_section("s1", 8.0), _section("s2", 14.0)]),
            [[12.0, 9.0, 8.0], [12.0, 12.0, 14.0]],
            projects,
        ),
        # Uncovered: no section footprint covers the voxel → section_id "", invalid.
        _atlas_to_image_case(
            "uncovered", _project([_section("s1", 8.0)]), [[100.0, 8.0, 8.0]], projects
        ),
        # A plane whose status is not "complete" is not a saved alignment: the
        # voxel nearest s1's plane (1 voxel away) matches s2 instead (5 away).
        _atlas_to_image_case(
            "only_complete_alignments",
            _project([_section("s1", 8.0, complete=False), _section("s2", 14.0)]),
            [[12.0, 9.0, 8.0]],
            projects,
        ),
        _warped_border_case(projects),
    ]


def build_cases() -> tuple[dict, dict[str, dict]]:
    """Run the live Python engine over every parity case.

    Returns ``(cases, projects)`` where ``projects`` maps each coord case's
    committed project-file path (relative to the fixture dir) to its project
    dict, so the MATLAB side can load the identical project directly.
    """
    projects: dict[str, dict] = {}
    cases = {
        "version": 1,
        "tolerance": TOL,
        "warp_section_to_atlas": _warp_cases(warp_points_section_to_atlas),
        "warp_atlas_to_section": _warp_cases(warp_points_atlas_to_section),
        "anchoring_to_vectors": _anchoring_cases(),
        "sample_voxel_indices": _voxel_cases(),
        "sample_reference_at": _reference_cases(),
        "coord_image_to_atlas": _image_to_atlas_cases(projects),
        "coord_atlas_to_image": _atlas_to_image_cases(projects),
        "image_to_atlas_atlas": _image_atlas_payload(),
        "image_to_atlas": _image_cases(projects),
        # MATLAB's loadProjectJson refuses other atlases; tParity checks its list.
        "supported_atlases": [a.name for a in SUPPORTED_ATLASES],
    }
    return cases, projects


# ---------------------------------------------------------------------------
# Compare / test
# ---------------------------------------------------------------------------


def _assert_close(a, b, path: str = "") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict), f"{path}: expected dict, got {type(b).__name__}"
        assert set(a) == set(b), f"{path}: key mismatch {set(a) ^ set(b)}"
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: list length"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool):
        assert a == b, f"{path}: {a!r} != {b!r}"
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert abs(float(a) - float(b)) <= TOL, f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_parity_fixture_matches_engine():
    fresh, projects = build_cases()

    if os.environ.get("UPDATE_PARITY_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        for rel, proj in projects.items():
            path = FIXTURE.parent / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(proj, indent=2) + "\n")
        FIXTURE.write_text(json.dumps(fresh, indent=2) + "\n")
        return

    assert FIXTURE.exists(), (
        f"Parity fixture missing: {FIXTURE}. "
        "Generate it with UPDATE_PARITY_FIXTURES=1 uv run pytest "
        "tests/engine/test_matlab_parity.py"
    )
    committed = json.loads(FIXTURE.read_text())
    _assert_close(fresh, committed)
    for rel, proj in projects.items():
        path = FIXTURE.parent / rel
        assert path.exists(), f"missing committed project file: {rel}"
        assert json.loads(path.read_text()) == proj, f"stale committed project file: {rel}"
