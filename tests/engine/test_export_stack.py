"""Tests for engine/io/export_stack.py — the aligned (un-warped) stack export.

The export inverts the registration to resample each section onto a clean,
axis-aligned atlas plane. These tests cover the geometric inverse
(``build_canonical_remap``), the section resampler (``export_section_aligned``,
including the flip and slice-mask handling), and the merge/background
post-processing (``finalize_aligned_pages``), plus the OME-TIFF writer.

The real :class:`AtlasVolume` needs a brainglobe download, so we build a bare
instance with ``object.__new__`` and a tiny fake annotation — the canonical-plane
helpers only read ``annotation.shape``. Disk I/O in ``ensure_working_copy`` is
monkeypatched away; the slice mask is exercised through a real PNG round-trip.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from fakes import fake_atlas, make_section
from verso.engine.atlas import AtlasVolume
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import ExportRules, ExportStopped, Step
from verso.engine.io import export_stack
from verso.engine.io.export_stack import (
    ExportStackOptions,
    build_canonical_remap,
    export_aligned_stack,
    export_section_aligned,
    finalize_aligned_pages,
    stack_uses,
    write_aligned_stack,
)
from verso.engine.model.alignment import Alignment, ControlPoint
from verso.engine.model.project import Section
from verso.engine.preprocessing import save_mask

# Fake atlas dimensions (AP, DV, LR) — small so grids are cheap to reason about.
_AP, _DV, _LR = 8, 6, 10


def _fake_atlas() -> AtlasVolume:
    return fake_atlas(shape=(_AP, _DV, _LR))


def _canonical_section(
    atlas: AtlasVolume,
    axis: int = 1,
    position: float = 4.0,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    cps: list[ControlPoint] | None = None,
    mask_path: str | None = None,
    slice_index: int = 1,
) -> Section:
    """Section whose anchoring *is* the canonical plane → identity inverse-affine."""
    return make_section(
        "s1",
        slice_index,
        original_path="img.tif",
        thumbnail_path="thumb.png",
        flip_h=flip_h,
        flip_v=flip_v,
        mask_path=mask_path,
        plane=atlas.canonical_plane_anchoring(position, axis),
        cps=cps or [],
    )


def _project(axis_index: int = 1) -> SimpleNamespace:
    return SimpleNamespace(working_scale=0.2, interpolation_axis_index=axis_index)


# --- Canonical plane helpers -------------------------------------------------


@pytest.mark.parametrize(
    "axis,expected",
    [(0, (_AP, _DV)), (1, (_LR, _DV)), (2, (_LR, _AP))],
)
def test_axis_plane_dims(axis, expected):
    assert _fake_atlas().axis_plane_dims(axis) == expected


def test_canonical_plane_anchoring_is_axis_aligned():
    """The canonical plane holds the slicing axis constant and spans the rest."""
    atlas = _fake_atlas()
    anchoring = atlas.canonical_plane_anchoring(position=4.0, axis=1)  # AP
    from verso.engine.anchoring import make_atlas_sample_grid

    out_w, out_h = 10, 6
    grid = make_atlas_sample_grid(anchoring, out_width=out_w, out_height=out_h)
    # AP (component 1) is constant at the requested position across the plane.
    np.testing.assert_allclose(grid[:, :, 1], 4.0)
    # LR (0) and DV (2) sweep the atlas extent. With the i/N sampling convention
    # the last pixel stops one step short of the full extent (s never reaches 1).
    assert grid[:, :, 0].min() == 0.0
    assert grid[:, :, 0].max() == pytest.approx(_LR * (out_w - 1) / out_w)
    assert grid[:, :, 2].min() == 0.0
    assert grid[:, :, 2].max() == pytest.approx(_DV * (out_h - 1) / out_h)


def test_axis_plane_dims_rejects_bad_axis():
    with pytest.raises(ValueError, match="axis must be 0, 1 or 2"):
        _fake_atlas().axis_plane_dims(3)


# --- build_canonical_remap ---------------------------------------------------


@pytest.mark.parametrize(("axis", "plane_wh"), [(0, (_AP, _DV)), (1, (_LR, _DV)), (2, (_LR, _AP))])
def test_build_canonical_remap_identity_ramps(axis, plane_wh):
    """With a canonical anchoring and no warp, the maps are plain linear ramps.

    map_x depends only on the column (recovering s·work_w); map_y only on the
    row (t·work_h). Everything is covered. Holds for every slicing axis.
    """
    atlas = _fake_atlas()
    section = _canonical_section(atlas, axis=axis, position=3.0)
    work_w, work_h = 20, 12

    map_x, map_y, out_w, out_h = build_canonical_remap(
        section, atlas, axis=axis, scale=1.0, work_w=work_w, work_h=work_h
    )
    assert (out_w, out_h) == plane_wh

    cols = np.arange(out_w) / out_w * work_w
    rows = np.arange(out_h) / out_h * work_h
    np.testing.assert_allclose(map_x, np.broadcast_to(cols, (out_h, out_w)), atol=1e-4)
    np.testing.assert_allclose(map_y, np.broadcast_to(rows[:, None], (out_h, out_w)), atol=1e-4)


def test_build_canonical_remap_inverts_a_rotated_anchoring():
    """A section turned a quarter: its x runs down atlas DV, its y against atlas LR.

    The section spans DV 0..12 along x and LR 10..-10 along y, so the voxel at
    (LR = j, DV = i) sits at s = i / 12, t = (10 - j) / 20 of the section.
    """
    atlas = _fake_atlas()
    section = _canonical_section(atlas)
    section.alignment = Alignment.from_plane([10.0, 4.0, 0.0, 0.0, 0.0, 12.0, -20.0, 0.0, 0.0])

    map_x, map_y, out_w, out_h = build_canonical_remap(section, atlas, 1, 1.0, work_w=12, work_h=20)

    rows, cols = np.mgrid[0:out_h, 0:out_w]
    np.testing.assert_allclose(map_x, rows, atol=1e-4)  # s * 12 = i
    np.testing.assert_allclose(map_y, 10 - cols, atol=1e-4)  # t * 20 = 10 - j


def test_export_section_aligned_undoes_the_control_point_warp(monkeypatch):
    """The atlas midline is read where the control point says it is in the image.

    One control point shows atlas (s, t) = (0.5, 0.5) at 70 % of the section
    width. The warp is piecewise linear along the middle row between that point
    and the identity anchors 10 % outside the frame (s = -0.1 and s = 1.1), so
    s = 0, 0.2, 0.5, 0.8 are at 3.3, 30, 70 and 90 % of the width. The image
    holds its own column index, so the page reads those numbers.
    """
    atlas = _fake_atlas()
    work_w, work_h = 100, 60
    columns = np.tile(np.arange(work_w, dtype=np.uint8), (work_h, 1))[:, :, None]
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: columns.copy())
    section = _canonical_section(atlas, cps=[ControlPoint(50.0, 30.0, 70.0, 30.0)])

    page, valid = export_section_aligned(section, _project(), atlas, scale=1.0)

    assert valid.all()
    middle_row = page[3, :, 0].astype(int)  # t = 3 / 6
    np.testing.assert_allclose(middle_row[[0, 2, 5, 8]], [3, 30, 70, 90], atol=1)


def test_build_canonical_remap_scale_changes_output_size():
    atlas = _fake_atlas()
    section = _canonical_section(atlas, axis=1)
    _, _, out_w, out_h = build_canonical_remap(section, atlas, 1, 2.0, 20, 12)
    assert (out_w, out_h) == (_LR * 2, _DV * 2)


def test_build_canonical_remap_marks_uncovered_pixels():
    """A section that only spans half the plane leaves the rest uncovered (-1)."""
    atlas = _fake_atlas()
    # Anchoring spans only the left half in LR (u = LR/2): column i has s = i / 5.
    anchoring = [0.0, 4.0, 0.0, _LR / 2, 0.0, 0.0, 0.0, 0.0, float(_DV)]
    section = _canonical_section(atlas)
    section.alignment = Alignment.from_plane(anchoring)
    map_x, map_y, _, _ = build_canonical_remap(section, atlas, 1, 1.0, 20, 12)
    covered = map_x >= 0
    np.testing.assert_array_equal(covered, np.broadcast_to(np.arange(_LR) <= 5, (_DV, _LR)))
    assert (map_y[~covered] == -1).all()


# --- export_section_aligned --------------------------------------------------


def test_export_section_aligned_ignores_a_proposal(monkeypatch):
    # A live plane that was never saved (an automatic proposal) is not exported.
    atlas = _fake_atlas()
    section = _canonical_section(atlas)
    plane = list(section.alignment.current_anchoring)
    section.alignment.set_auto_proposal(plane, source="series_interpolation")
    monkeypatch.setattr(
        export_stack, "ensure_working_copy", lambda *a, **k: pytest.fail("should not load")
    )
    assert export_section_aligned(section, _project(), atlas, scale=1.0) is None


def test_export_section_aligned_none_without_working_copy(monkeypatch):
    atlas = _fake_atlas()
    section = _canonical_section(atlas)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: None)
    assert export_section_aligned(section, _project(), atlas, scale=1.0) is None


def _column_gradient() -> np.ndarray:
    """A 20 x 12 working image holding its own column index."""
    return np.tile(np.arange(20, dtype=np.uint8), (12, 1))[:, :, None]


def test_export_section_aligned_preserves_orientation(monkeypatch):
    """Output column j reads working column 2j: left stays left."""
    atlas = _fake_atlas()
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: _column_gradient())

    page, valid = export_section_aligned(_canonical_section(atlas), _project(), atlas, scale=1.0)

    assert valid.all()
    np.testing.assert_array_equal(page[:, :, 0], np.tile(np.arange(0, 20, 2), (6, 1)))


def test_export_section_aligned_applies_horizontal_flip(monkeypatch):
    """flip_horizontal must mirror the sampled section (regression: flips were ignored).

    Control points and masks live in the displayed (flipped) space, so the
    resampler must flip the working image before sampling: displayed column
    2j is on-disk column 19 - 2j.
    """
    atlas = _fake_atlas()
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: _column_gradient())

    page, _ = export_section_aligned(
        _canonical_section(atlas, flip_h=True), _project(), atlas, scale=1.0
    )

    np.testing.assert_array_equal(page[:, :, 0], np.tile(np.arange(19, 0, -2), (6, 1)))


def test_export_section_aligned_applies_vertical_flip(monkeypatch):
    """Displayed row 2i is on-disk row 11 - 2i."""
    atlas = _fake_atlas()
    rows = np.tile(np.arange(12, dtype=np.uint8)[:, None], (1, 20))[:, :, None]
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: rows.copy())

    page, _ = export_section_aligned(
        _canonical_section(atlas, flip_v=True), _project(), atlas, scale=1.0
    )

    np.testing.assert_array_equal(page[:, :, 0], np.tile(np.arange(11, 0, -2)[:, None], (1, 10)))


def _left_half_mask(tmp_path) -> str:
    """Slice mask (on-disk frame) keeping the left half of a 20 x 12 working image."""
    mask = np.zeros((12, 20), dtype=bool)
    mask[:, :10] = True
    path = tmp_path / "slice-mask.png"
    save_mask(mask, path)
    return str(path)


@pytest.mark.parametrize(
    ("flip_h", "valid_cols"),
    # The mask is stored on the on-disk image and flips with it for display.
    [(False, slice(0, 5)), (True, slice(5, 10))],
)
def test_export_section_aligned_applies_slice_mask(monkeypatch, tmp_path, flip_h, valid_cols):
    """With apply_slice_mask, pixels outside the (remapped) mask are invalid and zeroed."""
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())
    section = _canonical_section(atlas, flip_h=flip_h, mask_path=_left_half_mask(tmp_path))

    page, valid = export_section_aligned(
        section, _project(), atlas, scale=1.0, apply_slice_mask=True
    )

    expected = np.zeros((6, 10), dtype=bool)
    expected[:, valid_cols] = True
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(page[:, :, 0], np.where(expected, 100, 0))


def test_export_section_aligned_ignores_mask_when_disabled(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())
    section = _canonical_section(atlas, mask_path=_left_half_mask(tmp_path))

    page, valid = export_section_aligned(
        section, _project(), atlas, scale=1.0, apply_slice_mask=False
    )
    assert valid.all()  # coverage only; mask not applied
    assert (page == 100).all()


# --- finalize_aligned_pages --------------------------------------------------


def _entry(slice_index, fill, valid_cols, h=4, w=10, c=1):
    page = np.zeros((h, w, c), dtype=np.uint8)
    valid = np.zeros((h, w), dtype=bool)
    valid[:, valid_cols] = True
    page[valid] = fill
    return slice_index, page, valid


def test_finalize_no_merge_no_background_passthrough():
    slice_index, page, valid = _entry(1, 50, slice(0, 5))
    page[:, 5:] = 7  # without a background colour, invalid pixels stay as they are
    before = page.copy()
    pages = finalize_aligned_pages([(slice_index, page, valid)], ExportStackOptions())
    assert len(pages) == 1
    np.testing.assert_array_equal(pages[0], before)


@pytest.mark.parametrize(("background", "fill"), [("white", 255), ("black", 0)])
def test_finalize_background_fills_invalid(background, fill):
    slice_index, page, valid = _entry(1, 50, slice(0, 5))  # valid left half only
    page[:, 5:] = 7  # whatever is there outside the valid area is replaced
    pages = finalize_aligned_pages(
        [(slice_index, page, valid)], ExportStackOptions(background=background)
    )
    assert (pages[0][:, :5, 0] == 50).all()
    assert (pages[0][:, 5:, 0] == fill).all()


def test_finalize_merge_max_projects_same_slice_index():
    a = _entry(7, 80, slice(None))
    b = _entry(7, 50, slice(None))
    pages = finalize_aligned_pages([a, b], ExportStackOptions(merge_by_slice_index=True))
    assert len(pages) == 1
    assert (pages[0] == 80).all()  # element-wise max, not the last page


def test_finalize_merge_keeps_distinct_slice_indices_in_order():
    a = _entry(5, 20, slice(None))
    b = _entry(2, 10, slice(None))
    pages = finalize_aligned_pages([a, b], ExportStackOptions(merge_by_slice_index=True))
    assert [page[0, 0, 0] for page in pages] == [20, 10]  # page order, not slice order


def test_finalize_merge_unions_masks_then_whitens_gaps():
    """White background + merge: the union of pieces defines the kept region.

    Two complementary halves of one physical slice cover the whole plane once
    merged, so no white background remains and intensities are preserved.
    """
    left = _entry(3, 50, slice(0, 5))
    right = _entry(3, 80, slice(5, 10))
    pages = finalize_aligned_pages(
        [left, right],
        ExportStackOptions(background="white", merge_by_slice_index=True),
    )
    page = pages[0]
    assert len(pages) == 1
    assert not (page == 255).any()  # union covers everything → no white
    assert (page[:, :5, 0] == 50).all()
    assert (page[:, 5:, 0] == 80).all()


# --- write_aligned_stack -----------------------------------------------------


def test_write_aligned_stack_shape_and_metadata(tmp_path):
    # Page k holds k in its first channel and 10 + k in its second.
    pages = [
        np.dstack([np.full((6, 10), k), np.full((6, 10), 10 + k)]).astype(np.uint8)
        for k in range(3)
    ]
    out = tmp_path / "stack.ome.tif"
    write_aligned_stack(pages, ["dapi", "gfp"], out)

    with tifffile.TiffFile(str(out)) as tif:
        assert tif.series[0].axes == "ZCYX"
        data = tif.asarray()
        ome = tif.ome_metadata
    assert data.shape == (3, 2, 6, 10)
    assert data[:, :, 0, 0].tolist() == [[0, 10], [1, 11], [2, 12]]
    assert 0 < ome.index('Name="dapi"') < ome.index('Name="gfp"')


def test_write_aligned_stack_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="nothing to write"):
        write_aligned_stack([], ["c0"], tmp_path / "stack.ome.tif")
    assert list(tmp_path.iterdir()) == []


# --- export_aligned_stack (driver) -------------------------------------------


def _stack_project(rules: ExportRules) -> SimpleNamespace:
    return SimpleNamespace(
        working_scale=0.2,
        interpolation_axis_index=1,
        channels=[SimpleNamespace(name="c0")],
        export_rules=rules,
    )


def test_export_aligned_stack_follows_the_rules_and_writes(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())

    good = _canonical_section(atlas, slice_index=1)
    bad = _canonical_section(atlas, slice_index=2)
    bad.id, bad.original_path = "bad", "bad.tif"
    bad.alignment = Alignment()  # no saved alignment
    project = _stack_project(ExportRules(no_alignment="skip", no_control_points="alignment_only"))

    run = export_aligned_stack([good, bad], project, atlas, ExportStackOptions(), tmp_path)

    (out,) = run.written
    assert out.name == "aligned_stack.ome.tif" and out.parent.name.startswith("aligned_stack_")
    assert [s.id for s in run.plan.skipped] == ["bad"]
    assert (out.parent / "export_info.json").exists()
    # Only the good section made a page (tifffile squeezes the singleton Z/C).
    with tifffile.TiffFile(str(out)) as tf:
        assert len(tf.pages) == 1


def test_export_aligned_stack_stops_by_default(tmp_path):
    # The default rules stop on a section without control points: nothing is written.
    atlas = _fake_atlas()
    project = _stack_project(ExportRules())
    with pytest.raises(ExportStopped, match="no warp control points"):
        export_aligned_stack(
            [_canonical_section(atlas)], project, atlas, ExportStackOptions(), tmp_path
        )
    assert list(tmp_path.iterdir()) == []


_NO_WARP = ExportRules(no_control_points="alignment_only")


def test_export_aligned_stack_with_a_background_blanks_outside_the_mask(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())
    section = _canonical_section(atlas, mask_path=_left_half_mask(tmp_path))
    exports = tmp_path / "exports"

    run = export_aligned_stack(
        [section],
        _stack_project(_NO_WARP),
        atlas,
        ExportStackOptions(scale=1.0, background="white"),
        exports,
    )

    (out,) = run.written
    page = tifffile.imread(str(out))  # one page, one channel: (6, 10)
    assert (page[:, :5] == 100).all()  # tissue
    assert (page[:, 5:] == 255).all()  # outside the slice mask
    info = json.loads((out.parent / "export_info.json").read_text())
    assert info["steps_used"] == ["alignment", "control_points", "mask"]


def test_export_aligned_stack_needs_the_mask_only_with_a_background(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())
    unmasked = [_canonical_section(atlas)]
    project = _stack_project(_NO_WARP)

    with pytest.raises(ExportStopped, match="no slice mask"):
        export_aligned_stack(
            unmasked, project, atlas, ExportStackOptions(background="black"), tmp_path
        )
    assert list(tmp_path.iterdir()) == []

    run = export_aligned_stack(unmasked, project, atlas, ExportStackOptions(), tmp_path)
    assert len(run.written) == 1 and run.errors == []


def test_export_aligned_stack_reports_unreadable_sections(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: None)

    run = export_aligned_stack(
        [_canonical_section(atlas)], _stack_project(_NO_WARP), atlas, ExportStackOptions(), tmp_path
    )

    assert run.errors == ["img.tif: no readable working image"]
    assert run.out_dir is None and run.written == []
    assert list(tmp_path.iterdir()) == []


def test_a_cancelled_stack_export_writes_nothing(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    img = np.full((12, 20, 1), 100, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: img.copy())
    seen: list[str] = []

    with pytest.raises(Cancelled):
        export_aligned_stack(
            [_canonical_section(atlas), _canonical_section(atlas)],
            _stack_project(_NO_WARP),
            atlas,
            ExportStackOptions(),
            tmp_path,
            on_progress=lambda _done, _total, name: seen.append(name),
            should_cancel=lambda: len(seen) == 1,  # after the first section
        )

    assert seen == ["img.tif"]
    assert list(tmp_path.iterdir()) == []


def test_stack_needs_the_mask_only_with_a_background_colour():
    assert Step.MASK not in stack_uses(ExportStackOptions(background=None))
    assert Step.MASK in stack_uses(ExportStackOptions(background="black"))
