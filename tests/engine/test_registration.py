"""Tests for engine/registration.py — the VersoRegistration façade.

These build small projects in memory (via ``VersoRegistration.from_project``) so
they run headless with no brainglobe download: the class only reads the project
data model, and the fake atlas is used solely to produce canonical-plane
anchorings (its helpers read ``annotation.shape`` only).
"""

import numpy as np
import pytest

from fakes import fake_atlas, make_project, make_section
from verso.engine import registration
from verso.engine.anchoring import (
    anchoring_center,
    make_atlas_sample_grid,
    normalized_to_atlas,
    tilt_plane_about_atlas_axis,
)
from verso.engine.atlas import AtlasVolume
from verso.engine.model.alignment import Alignment, ControlPoint
from verso.engine.model.project import AtlasRef, Project, Section
from verso.engine.registration import VersoRegistration

# Fake atlas dimensions (AP, DV, LR) and resolution.
_AP, _DV, _LR = 20, 16, 24
_RES_UM = 25.0


def _fake_atlas() -> AtlasVolume:
    return fake_atlas(shape=(_AP, _DV, _LR))


def _anchoring(position: float, axis: int = 1) -> list[float]:
    return _fake_atlas().canonical_plane_anchoring(position, axis)


def _section(
    sid: str,
    position: float,
    *,
    axis: int = 1,
    flip_h: bool = False,
    flip_v: bool = False,
    cps: list[ControlPoint] | None = None,
    work: tuple[int, int] = (48, 32),
    full: tuple[int, int] = (96, 64),
    original_path: str | None = None,
) -> Section:
    return make_section(
        sid,
        int(position),
        original_path=original_path,
        thumbnail_path=f"{sid}.ome.tif",
        flip_h=flip_h,
        flip_v=flip_v,
        plane=_anchoring(position, axis),
        cps=cps or [],
        work=work,
        full=full,
    )


def _project(sections: list[Section]) -> Project:
    return make_project(
        *sections,
        atlas=AtlasRef(name="fake", resolution_um=_RES_UM, shape=(_AP, _DV, _LR)),
        working_scale=0.5,
    )


def _reg(sections: list[Section]) -> VersoRegistration:
    return VersoRegistration.from_project(_project(sections))


# --- round trip --------------------------------------------------------------


@pytest.mark.parametrize(
    "flip_h, flip_v, expected_lr_dv",
    [
        (False, False, (7.5, 5.0)),
        (True, False, (16.5, 5.0)),
        (False, True, (7.5, 11.0)),
        (True, True, (16.5, 11.0)),
    ],
)
def test_on_disk_pixel_maps_through_the_sections_flips(flip_h, flip_v, expected_lr_dv):
    # Full-res pixel (30, 20) of a 96x64 image is (s, t) = (0.3125, 0.3125) on
    # disk. The plane spans 24 voxels LR and 16 DV at AP 10, so unflipped it is
    # LR 7.5, DV 5; a flip mirrors the fraction first (1 - 0.3125 = 0.6875).
    reg = _reg([_section("s1", 10.0, flip_h=flip_h, flip_v=flip_v)])
    lr, dv = expected_lr_dv

    xyz = reg.coord_image_to_atlas("s1", [[30.0, 20.0]])
    np.testing.assert_allclose(xyz, [[lr, 10.0, dv]])

    res = reg.coord_atlas_to_image(xyz)
    np.testing.assert_allclose(res.xy, [[30.0, 20.0]], atol=1e-9)


def test_working_space_uses_working_pixels():
    # The same atlas point (LR 6, AP 10, DV 4) is working pixel (12, 8) of the
    # 48x32 working image and full-res pixel (24, 16) of the 96x64 original.
    reg = _reg([_section("s1", 10.0)])
    xyz = [[6.0, 10.0, 4.0]]

    np.testing.assert_allclose(reg.coord_image_to_atlas("s1", [[12.0, 8.0]], space="working"), xyz)
    np.testing.assert_allclose(reg.coord_image_to_atlas("s1", [[24.0, 16.0]]), xyz)
    np.testing.assert_allclose(reg.coord_atlas_to_image(xyz, space="working").xy, [[12.0, 8.0]])
    np.testing.assert_allclose(reg.coord_atlas_to_image(xyz).xy, [[24.0, 16.0]])


def test_roundtrip_with_control_points():
    # Checked at the control points, where the atlas voxel is known; full == work
    # here so full-res pixels equal working pixels.
    cps = [
        ControlPoint(src_x=10.0, src_y=8.0, dst_x=14.0, dst_y=6.0),
        ControlPoint(src_x=30.0, src_y=20.0, dst_x=26.0, dst_y=24.0),
        ControlPoint(src_x=40.0, src_y=12.0, dst_x=38.0, dst_y=16.0),
    ]
    reg = _reg([_section("s1", 10.0, cps=cps, work=(48, 32), full=(48, 32))])
    p = np.array([[cp.dst_x, cp.dst_y] for cp in cps])

    xyz = reg.coord_image_to_atlas("s1", p)
    # Forward maps each dst control point to its src atlas voxel.
    anch = _anchoring(10.0)
    expected = np.array([normalized_to_atlas(cp.src_x / 48, cp.src_y / 32, anch) for cp in cps])
    np.testing.assert_allclose(xyz, expected, atol=1e-6)

    res = reg.coord_atlas_to_image(xyz)
    assert list(res.section_id) == ["s1", "s1", "s1"]
    np.testing.assert_allclose(res.xy, p, atol=1e-6)


# --- nearest-section search --------------------------------------------------


def test_nearest_section_picks_closer_plane():
    reg = _reg([_section("s1", 8.0), _section("s2", 14.0)])
    # Voxel order is anchoring order (LR, AP, DV); AP=9 is 1 from s1, 5 from s2.
    res = reg.coord_atlas_to_image(np.array([[12.0, 9.0, 8.0]]))
    assert res.section_id[0] == "s1"
    np.testing.assert_allclose(res.distance[0], 1.0, atol=1e-6)
    assert res.valid[0]

    # AP=12 is 4 from s1, 2 from s2 → s2.
    res2 = reg.coord_atlas_to_image(np.array([[12.0, 12.0, 8.0]]))
    assert res2.section_id[0] == "s2"
    np.testing.assert_allclose(res2.distance[0], 2.0, atol=1e-6)


def test_voxel_outside_all_footprints_is_invalid():
    reg = _reg([_section("s1", 8.0)])
    # LR=100 → s = 100/24 > 1 → outside the section frame.
    res = reg.coord_atlas_to_image(np.array([[100.0, 8.0, 8.0]]))
    assert res.section_id[0] == ""
    assert not res.valid[0]
    assert not np.isfinite(res.distance[0])
    assert np.isnan(res.xy[0]).all()


def test_max_distance_and_distance_units():
    reg = _reg([_section("s1", 8.0)])
    v = np.array([[12.0, 11.0, 8.0]])  # 3 voxels off the plane

    res = reg.coord_atlas_to_image(v, max_distance=2.0)  # voxels
    assert res.section_id[0] == "s1"  # still matched…
    assert not res.valid[0]  # …but beyond the cutoff
    assert reg.coord_atlas_to_image(v, max_distance=5.0).valid[0]

    res_um = reg.coord_atlas_to_image(v, units="um")
    np.testing.assert_allclose(res_um.distance[0], 3.0 * _RES_UM, atol=1e-6)
    assert reg.coord_atlas_to_image(v, units="um", max_distance=3.0 * _RES_UM + 1).valid[0]
    assert not reg.coord_atlas_to_image(v, units="um", max_distance=3.0 * _RES_UM - 1).valid[0]


# --- export-path parity ------------------------------------------------------


def test_export_parity_with_build_canonical_remap():
    from verso.engine.io.export_stack import build_canonical_remap

    atlas = _fake_atlas()
    cps = [
        ControlPoint(src_x=10.0, src_y=8.0, dst_x=14.0, dst_y=6.0),
        ControlPoint(src_x=30.0, src_y=20.0, dst_x=26.0, dst_y=24.0),
    ]
    sec = _section("s1", 10.0, cps=cps, work=(48, 32), full=(48, 32))
    # Tilted off the canonical plane, and moved 4.5 voxels along LR so that the
    # section does not cover the canonical plane's first columns.
    tilted = list(tilt_plane_about_atlas_axis(_anchoring(10.0), axis=0, deg=20.0))
    tilted[0] += 4.5
    sec.alignment = Alignment.from_plane(tilted)
    reg = _reg([sec])

    map_x, map_y, covered = build_canonical_remap(
        sec, atlas, axis=1, scale=1.0, work_w=48, work_h=32
    )
    out_h, out_w = covered.shape
    position = float(anchoring_center(sec.alignment.current_anchoring)[1])
    canonical = atlas.canonical_plane_anchoring(position, 1)
    grid = make_atlas_sample_grid(canonical, out_w, out_h)  # (H, W, 3)

    res = reg.coord_atlas_to_image(grid.reshape(-1, 3), space="working")
    mx = res.xy[:, 0].reshape(out_h, out_w)
    my = res.xy[:, 1].reshape(out_h, out_w)

    assert 0.5 < covered.mean() < 1.0
    np.testing.assert_array_equal(res.valid.reshape(out_h, out_w), covered)
    np.testing.assert_allclose(mx[covered], map_x[covered], atol=1e-4)
    np.testing.assert_allclose(my[covered], map_y[covered], atol=1e-4)


# --- units, validity, resolver, errors ---------------------------------------


def test_units_forward():
    reg = _reg([_section("s1", 10.0)])
    p = np.array([[30.0, 20.0]])
    vox = reg.coord_image_to_atlas("s1", p)
    np.testing.assert_allclose(reg.coord_image_to_atlas("s1", p, units="um"), vox * _RES_UM)
    np.testing.assert_allclose(
        reg.coord_image_to_atlas("s1", p, units="mm"), vox * _RES_UM / 1000.0
    )


def test_return_valid_flags_out_of_frame():
    reg = _reg([_section("s1", 10.0)])  # full == (96, 64)
    p = np.array([[30.0, 20.0], [999.0, 20.0], [-5.0, 10.0]])
    coords, inside = reg.coord_image_to_atlas("s1", p, return_valid=True)
    assert coords.shape == (3, 3)
    assert list(inside) == [True, False, False]


@pytest.mark.parametrize(
    "cps", [None, [ControlPoint(src_x=20.0, src_y=16.0, dst_x=24.0, dst_y=16.0)]]
)
def test_out_of_frame_points_extrapolate_with_or_without_control_points(cps):
    """#88: a point past the frame edge is not clamped onto it once a section has CPs."""
    reg = _reg([_section("s1", 10.0, cps=cps)])  # full == (96, 64); u spans LR
    p = np.array([[96.0 * 1.05, 32.0]])
    coords, inside = reg.coord_image_to_atlas("s1", p, return_valid=True)
    assert not inside[0]
    assert coords[0, 0] > _LR


def test_slice_resolver_by_id_stem_and_basename():
    reg = _reg(
        [
            _section("s1", 8.0, original_path="/data/IMG_1.tif"),
            _section("s2", 14.0, original_path="/data/IMG_2.tif"),
        ]
    )

    def ap_of(key: str) -> float:
        """AP voxel of the section ``key`` resolves to (s1 is at 8, s2 at 14)."""
        return float(reg.coord_image_to_atlas(key, [[10.0, 10.0]])[0, 1])

    assert ap_of("s1") == 8.0
    assert ap_of("IMG_1") == 8.0  # file stem
    assert ap_of("IMG_2.tif") == 14.0  # basename
    assert "IMG_1" in reg
    assert "nope" not in reg
    with pytest.raises(KeyError, match="No section matches 'missing'"):
        reg.coord_image_to_atlas("missing", [[10.0, 10.0]])


def test_slice_resolver_ambiguous_raises():
    reg = _reg(
        [
            _section("s1", 8.0, original_path="/a/IMG.tif"),
            _section("s2", 14.0, original_path="/b/IMG.tif"),
        ]
    )
    assert "IMG" not in reg
    with pytest.raises(KeyError, match="ambiguous"):
        reg.coord_image_to_atlas("IMG", [[10.0, 10.0]])


def test_ids_and_len():
    reg = _reg([_section("s2", 14.0), _section("s1", 8.0)])
    assert reg.ids() == ["s2", "s1"]  # project order
    assert len(reg) == 2


def test_unaligned_section_raises():
    sec = _section("s1", 10.0)
    sec.alignment = Alignment()  # zero anchoring → degenerate plane
    reg = VersoRegistration.from_project(_project([sec]))
    with pytest.raises(ValueError, match="no saved alignment"):
        reg.coord_image_to_atlas("s1", [[10.0, 10.0]])
    with pytest.raises(ValueError, match="no saved alignment"):
        reg.image_to_atlas("s1")
    # The reverse search skips it instead: nothing covers the voxel.
    assert not reg.coord_atlas_to_image([[12.0, 10.0, 8.0]]).valid[0]


def test_unsaved_plane_is_not_used():
    # Only the saved plane maps pixels: a proposal is rejected, and an unsaved
    # edit on a saved section is ignored (the saved plane is used).
    proposal = _section("s1", 10.0)
    proposal.alignment.set_auto_proposal(
        list(proposal.alignment.current_anchoring), source="series_interpolation"
    )
    edited = _section("s2", 10.0)
    saved_xyz = VersoRegistration.from_project(_project([edited])).coord_image_to_atlas(
        "s2", [[10.0, 10.0]]
    )
    edited.alignment.current_anchoring = [v + 5.0 for v in edited.alignment.current_anchoring]

    reg = VersoRegistration.from_project(_project([proposal, edited]))
    with pytest.raises(ValueError, match="no saved alignment"):
        reg.coord_image_to_atlas("s1", [[10.0, 10.0]])
    np.testing.assert_allclose(reg.coord_image_to_atlas("s2", [[10.0, 10.0]]), saved_xyz)


def test_incomplete_dimensions_raise():
    sec = _section("s1", 10.0)
    sec.resolution_thumbnail_wh = (0, 0)
    with pytest.raises(ValueError, match="Section 's1' has unpopulated pixel dimensions"):
        VersoRegistration.from_project(_project([sec]))
    project = _project([_section("s1", 10.0)])
    project.atlas.resolution_um = 0
    with pytest.raises(ValueError, match="atlas metadata is incomplete"):
        VersoRegistration.from_project(project)


def test_bad_space_and_units_raise():
    reg = _reg([_section("s1", 10.0)])
    with pytest.raises(ValueError, match="space must be"):
        reg.coord_image_to_atlas("s1", [[1.0, 1.0]], space="nope")
    with pytest.raises(ValueError, match="units must be"):
        reg.coord_image_to_atlas("s1", [[1.0, 1.0]], units="parsecs")
    with pytest.raises(ValueError, match="space must be"):
        reg.coord_atlas_to_image([[1.0, 1.0, 1.0]], space="nope")
    with pytest.raises(ValueError, match="units must be"):
        reg.coord_atlas_to_image([[1.0, 1.0, 1.0]], units="parsecs")
    with pytest.raises(ValueError, match="space must be"):
        reg.image_to_atlas("s1", space="nope")


# --- whole-image atlas resampling (image_to_atlas) ----------------------------


def _fake_atlas_full() -> AtlasVolume:
    """Fake atlas with annotation, reference, hemispheres and colours.

    Two regions (1, 2) split along the LR (x) axis at voxel 12, so warping and
    flipping visibly change which region a given pixel samples. The reference
    value of voxel ``(ap, dv, lr)`` is its flat index ``384 ap + 24 dv + lr``
    (maximum 7679, which maps to gray 255). BrainGlobe's hemisphere volume
    marks the low-LR half with its *right* value, 2.
    """
    ann = np.ones((_AP, _DV, _LR), dtype=np.int32)
    ann[:, :, _LR // 2 :] = 2
    return fake_atlas(
        ann,
        reference=np.arange(_AP * _DV * _LR, dtype=np.float64).reshape(_AP, _DV, _LR),
        hemispheres=np.where(ann == 1, 2, 1).astype(np.uint8),
        color_dict={0: (0, 0, 0), 1: (255, 0, 0), 2: (0, 255, 0)},
    )


def _reg_with_fake_volume(sections: list[Section]) -> VersoRegistration:
    reg = _reg(sections)
    reg._atlas_volume = _fake_atlas_full()
    return reg


# The tests below use one plain section at AP 10: its 96x64 image covers LR
# 0..24 (4 px per voxel) and DV 1..17 (4 px per voxel). Sampling floors, so
# column c reads LR voxel c // 4 and row r reads DV voxel 1 + r // 4: region 2
# starts at column 48, and rows 60..63 read DV 16, which is outside the
# 16-voxel atlas.


def _plain_section(**kwargs) -> Section:
    sec = _section("s1", 10.0, full=(96, 64), work=(48, 32), **kwargs)
    plane = _anchoring(10.0)
    plane[2] += 1.0
    sec.alignment = Alignment.from_plane(plane)
    return sec


def _plain_reg() -> VersoRegistration:
    return _reg_with_fake_volume([_plain_section()])


def test_image_to_atlas_annotation():
    labels, in_bounds = _plain_reg().image_to_atlas("s1", kind="annotation", return_valid=True)

    expected_inside = np.zeros((64, 96), dtype=bool)
    expected_inside[:60] = True
    expected = np.zeros((64, 96), dtype=np.int32)
    expected[:60, :48] = 1
    expected[:60, 48:] = 2
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(in_bounds, expected_inside)
    np.testing.assert_array_equal(labels, expected)


def test_image_to_atlas_matches_pointwise_lookup_at_pixel_indices():
    # A whole-image pixel (col, row) and the point (col, row) given to
    # coord_image_to_atlas are the same place: both use the pixel's left/top
    # edge (i / N).
    reg = _plain_reg()
    labels = reg.image_to_atlas("s1", kind="annotation")

    pts = np.array([[5, 5], [47, 10], [48, 10], [90, 50]])  # (col, row)
    lr = reg.coord_image_to_atlas("s1", pts)[:, 0]
    np.testing.assert_allclose(lr, [1.25, 11.75, 12.0, 22.5])  # 12.0: on a face
    np.testing.assert_array_equal(labels[pts[:, 1], pts[:, 0]], [1, 1, 2, 2])


def test_a_pixels_coordinate_looked_up_in_brainglobe_is_the_voxel_it_is_labelled_with():
    # #118. BrainGlobe's voxel j covers [j, j + 1) on every axis. Every voxel has
    # its own label, the plane is tilted on all three axes with no pixel exactly
    # on a voxel face, and the full-res image is twice the working one.
    annotation = 1 + np.arange(_AP * _DV * _LR, dtype=np.int32).reshape(_AP, _DV, _LR)
    sec = _section("s1", 10.0, full=(194, 142), work=(97, 71))
    sec.alignment = Alignment.from_plane([0.37, 9.413, 0.291, 23.1, 0.83, 0.47, -0.29, -0.61, 15.2])
    reg = _reg([sec])
    reg._atlas_volume = fake_atlas(annotation)

    labels, inside = reg.image_to_atlas("s1", kind="annotation", return_valid=True)
    rows, cols = np.nonzero(inside)
    xyz = reg.coord_image_to_atlas("s1", np.column_stack([cols, rows]).astype(float))
    lr, ap, dv = np.floor(xyz).astype(int).T

    assert inside.mean() > 0.5
    np.testing.assert_array_equal(annotation[ap, dv, lr], labels[rows, cols])


def test_image_to_atlas_annotation_with_warp():
    # Four control points on a rectangle, each moved 6 working px to the right:
    # inside the moved rectangle (x 14..46, y 6..26) every pixel shows the atlas
    # of 6 px to its left, so the region boundary moves from column 24 to 30.
    corners = [(8.0, 6.0), (40.0, 6.0), (8.0, 26.0), (40.0, 26.0)]
    cps = [ControlPoint(src_x=x, src_y=y, dst_x=x + 6.0, dst_y=y) for x, y in corners]
    reg = _reg_with_fake_volume([_section("s1", 10.0, cps=cps, work=(48, 32), full=(48, 32))])

    labels = reg.image_to_atlas("s1", kind="annotation")

    np.testing.assert_array_equal(labels[8:25, 15:30], 1)
    np.testing.assert_array_equal(labels[8:25, 30:46], 2)


@pytest.mark.parametrize(("flip_h", "flip_v"), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("kind", ["annotation", "template"])
def test_image_to_atlas_flips_mirror_pixels_exactly(kind, flip_h, flip_v):
    # A flipped section is displayed as np.fliplr/flipud of the on-disk image,
    # so its per-pixel atlas map must be the exact pixel mirror of the
    # unflipped one -- not shifted by a pixel, with no edge row/column lost.
    flat = _plain_reg()
    flip = _reg_with_fake_volume([_plain_section(flip_h=flip_h, flip_v=flip_v)])

    img_flat, valid_flat = flat.image_to_atlas("s1", kind=kind, return_valid=True)
    img_flip, valid_flip = flip.image_to_atlas("s1", kind=kind, return_valid=True)

    mirror = (
        slice(None, None, -1) if flip_v else slice(None),
        slice(None, None, -1) if flip_h else slice(None),
    )
    np.testing.assert_array_equal(img_flip, img_flat[mirror])
    np.testing.assert_array_equal(valid_flip, valid_flat[mirror])


def test_image_to_atlas_template():
    gray, in_bounds = _plain_reg().image_to_atlas("s1", kind="template", return_valid=True)

    assert gray.shape == (64, 96)
    assert gray.dtype == np.uint8
    # Voxel value 3840 + 24 dv + lr, scaled by 255 / 7679 and truncated.
    assert gray[0, 0] == 128  # dv 1, lr 0: 3864 -> 128.31
    assert gray[8, 40] == 130  # dv 3, lr 10: 3922 -> 130.24
    assert gray[5, 95] == 129  # dv 2, lr 23: 3911 -> 129.87
    assert gray[59, 95] == 140  # dv 15, lr 23: 4223 -> 140.24
    assert in_bounds[:60].all()
    assert not in_bounds[60:].any()
    np.testing.assert_array_equal(gray[60:], 0)


def test_image_to_atlas_boundary():
    boundary = _plain_reg().image_to_atlas("s1", kind="boundary")

    # One-pixel edges, on the left/top pixel of each differing pair: column 47
    # (region 1 | 2) and row 59 (brain above the out-of-atlas rows).
    expected = np.zeros((64, 96), dtype=bool)
    expected[:60, 47] = True
    expected[59, :] = True
    assert boundary.dtype == np.bool_
    np.testing.assert_array_equal(boundary, expected)


def test_image_to_atlas_hemisphere():
    hemi = _plain_reg().image_to_atlas("s1", kind="hemisphere")

    expected = np.zeros((64, 96), dtype=np.uint8)
    expected[:60, :48] = 2
    expected[:60, 48:] = 1
    assert hemi.dtype == np.uint8
    np.testing.assert_array_equal(hemi, expected)


def test_image_to_atlas_working_space():
    # The 48x32 working image has half the pixels: its pixel (c, r) is the
    # left/top edge of full-res pixel (2c, 2r).
    reg = _plain_reg()
    labels = reg.image_to_atlas("s1", kind="annotation", space="working")

    assert labels.shape == (32, 48)
    np.testing.assert_array_equal(labels, reg.image_to_atlas("s1", kind="annotation")[::2, ::2])
    np.testing.assert_array_equal(labels[10], [1] * 24 + [2] * 24)


@pytest.mark.parametrize("flip_v", [False, True])
@pytest.mark.parametrize("rows_per_chunk", [None, 7], ids=["one_chunk", "7_rows"])
def test_image_to_atlas_gives_the_same_map_in_row_chunks(monkeypatch, rows_per_chunk, flip_v):
    # Every voxel has its own label, 1 + its flat index 384 ap + 24 dv + lr, so a
    # chunk's rows written or sampled in the wrong place show. Seven-row chunks
    # split the 64 rows 9 x 7 + 1.
    annotation = 1 + np.arange(_AP * _DV * _LR, dtype=np.int32).reshape(_AP, _DV, _LR)
    reg = _reg([_section("s1", 10.0, flip_v=flip_v, full=(96, 64), work=(48, 32))])
    reg._atlas_volume = fake_atlas(annotation)
    if rows_per_chunk is not None:
        monkeypatch.setattr(registration, "_IMAGE_TO_ATLAS_CHUNK_PIXELS", rows_per_chunk * 96)

    labels = reg.image_to_atlas("s1", kind="annotation")

    # On-disk row r is displayed as row d (63 - r when flipped), which reads DV
    # voxel d // 4. Column c reads LR voxel c // 4. The plane is at AP 10.
    rows = np.arange(64)
    shown = 63 - rows if flip_v else rows
    expected = 1 + 384 * 10 + 24 * (shown // 4)[:, None] + (np.arange(96) // 4)[None, :]
    np.testing.assert_array_equal(labels, expected)


def test_image_to_atlas_bad_kind_raises():
    with pytest.raises(ValueError, match="kind must be"):
        _plain_reg().image_to_atlas("s1", kind="nope")


# --- the section image's border, with control points (#153) ------------------

# On a 48x32 working image: the first point pulls the left border inwards, the
# second pushes the right one outwards.
_BORDER_CPS = [ControlPoint(3.0, 9.0, 7.0, 10.0), ControlPoint(44.0, 21.0, 47.0, 20.0)]


@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (True, True)])
def test_every_image_point_comes_back_from_the_atlas(flip_h, flip_v):
    """The border included: both directions agree on what is on the section."""
    section = _section("s1", 10.0, flip_h=flip_h, flip_v=flip_v, cps=_BORDER_CPS)
    tilted = tilt_plane_about_atlas_axis(_anchoring(10.0), 2, 7.0)
    section.alignment = Alignment.from_plane(tilted)
    reg = _reg([section])
    xs, ys = np.meshgrid(np.linspace(0, 96, 49), np.linspace(0, 64, 33))
    pixels = np.column_stack([xs.ravel(), ys.ravel()])

    res = reg.coord_atlas_to_image(reg.coord_image_to_atlas("s1", pixels))

    assert res.valid.all()
    np.testing.assert_allclose(res.xy, pixels, atol=1e-6)


def test_a_valid_point_is_on_the_image():
    reg = _reg([_section("s1", 10.0, cps=_BORDER_CPS)])
    lr, dv = np.meshgrid(np.linspace(-2, _LR + 2, 113), np.linspace(-2, _DV + 2, 81))
    plane = np.column_stack([lr.ravel(), np.full(lr.size, 10.0), dv.ravel()])

    res = reg.coord_atlas_to_image(plane)

    xy = res.xy[res.valid]
    assert (xy >= -1e-6).all() and (xy <= np.array([96, 64]) + 1e-6).all()
    # The control points move the border both ways across the atlas frame.
    in_frame = (plane[:, 0] >= 0) & (plane[:, 0] <= _LR) & (plane[:, 2] >= 0) & (plane[:, 2] <= _DV)
    assert (in_frame & ~res.valid).any() and (~in_frame & res.valid).any()


def test_a_nearer_section_that_misses_the_point_does_not_hide_a_farther_one():
    sections = [_section("near", 8.0, cps=_BORDER_CPS), _section("far", 14.0)]
    alone = _reg(sections[:1])
    lr, dv = np.meshgrid(np.linspace(0, _LR, 97), np.linspace(0, _DV, 65))
    points = np.column_stack([lr.ravel(), np.full(lr.size, 9.0), dv.ravel()])
    missed = points[~alone.coord_atlas_to_image(points).valid]
    assert len(missed) > 0

    for order in (sections, sections[::-1]):
        res = _reg(order).coord_atlas_to_image(missed)
        assert res.valid.all()
        assert set(res.section_id) == {"far"}
