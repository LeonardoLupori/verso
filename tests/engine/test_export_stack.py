"""Tests for engine/io/export_stack.py — the aligned (un-warped) stack export.

The export inverts the registration to resample each section onto a clean,
axis-aligned atlas plane. These tests cover the geometric inverse
(``build_canonical_remap``), the section resampler (``export_section_aligned``,
including the flip and slice-mask handling), and the merge/background
post-processing (``finalize_aligned_pages``), plus the driver that streams the
pages into one OME-TIFF (``export_aligned_stack``).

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
from verso.engine.export_rules import ExportRules, ExportStopped
from verso.engine.io import export_stack
from verso.engine.io.export_stack import (
    ExportStackOptions,
    build_canonical_remap,
    export_aligned_stack,
    export_section_aligned,
    finalize_aligned_pages,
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


# --- build_canonical_remap ---------------------------------------------------


@pytest.mark.parametrize(
    ("axis", "scale", "out_wh"),
    [
        (0, 1.0, (_AP, _DV)),
        (1, 1.0, (_LR, _DV)),
        (2, 1.0, (_LR, _AP)),
        (1, 2.0, (_LR * 2, _DV * 2)),  # the scale multiplies the output size
    ],
)
def test_build_canonical_remap_identity_ramps(axis, scale, out_wh):
    """With a canonical anchoring and no warp, the maps are plain linear ramps.

    map_x depends only on the column (recovering s·work_w); map_y only on the
    row (t·work_h). Everything is covered. Holds for every slicing axis.
    """
    atlas = _fake_atlas()
    section = _canonical_section(atlas, axis=axis, position=3.0)
    work_w, work_h = 20, 12

    map_x, map_y, covered = build_canonical_remap(
        section, atlas, axis=axis, scale=scale, work_w=work_w, work_h=work_h
    )
    out_w, out_h = out_wh
    assert map_x.shape == (out_h, out_w)
    assert covered.all()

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

    map_x, map_y, _ = build_canonical_remap(section, atlas, 1, 1.0, work_w=12, work_h=20)

    rows, cols = np.indices(map_x.shape)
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


def test_build_canonical_remap_marks_uncovered_pixels():
    """A section that only spans half the plane leaves the rest uncovered."""
    atlas = _fake_atlas()
    # Anchoring spans only the left half in LR (u = LR/2): column i has s = i / 5.
    anchoring = [0.0, 4.0, 0.0, _LR / 2, 0.0, 0.0, 0.0, 0.0, float(_DV)]
    section = _canonical_section(atlas)
    section.alignment = Alignment.from_plane(anchoring)
    _, _, covered = build_canonical_remap(section, atlas, 1, 1.0, 20, 12)
    np.testing.assert_array_equal(covered, np.broadcast_to(np.arange(_LR) <= 5, (_DV, _LR)))


def test_covered_pixels_are_the_ones_on_the_section_image(monkeypatch):
    """#153: one control point pulls the left border inwards, one pushes the right
    border outwards. A bright image has no dark pixel where it is valid, its last
    row and column included."""
    atlas = _fake_atlas()
    cps = [ControlPoint(3.0, 9.0, 7.0, 10.0), ControlPoint(44.0, 21.0, 47.0, 20.0)]
    bright = np.full((32, 48), 200, dtype=np.uint8)
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: bright.copy())

    page, valid = export_section_aligned(
        _canonical_section(atlas, cps=cps), _project(), atlas, scale=4.0
    )

    assert (page[valid] == 200).all()
    assert 0.8 < valid.mean() < 1.0  # the pushed border leaves part of the page empty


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


# 20 x 12 working images holding their own column / row index.
_COLUMNS = np.tile(np.arange(20, dtype=np.uint8), (12, 1))[:, :, None]
_ROWS = np.tile(np.arange(12, dtype=np.uint8)[:, None], (1, 20))[:, :, None]


@pytest.mark.parametrize(
    ("flip_h", "flip_v", "image", "expected"),
    [
        # Output column j reads working column 2j: left stays left.
        (False, False, _COLUMNS, np.tile(np.arange(0, 20, 2), (6, 1))),
        # Displayed column 2j is on-disk column 19 - 2j.
        (True, False, _COLUMNS, np.tile(np.arange(19, 0, -2), (6, 1))),
        # Displayed row 2i is on-disk row 11 - 2i.
        (False, True, _ROWS, np.tile(np.arange(11, 0, -2)[:, None], (1, 10))),
    ],
    ids=["unflipped", "flip_h", "flip_v"],
)
def test_export_section_aligned_samples_the_displayed_image(
    monkeypatch, flip_h, flip_v, image, expected
):
    """Flips must mirror the sampled section (regression: flips were ignored).

    Control points and masks live in the displayed (flipped) space, so the
    resampler must flip the working image before sampling.
    """
    atlas = _fake_atlas()
    monkeypatch.setattr(export_stack, "ensure_working_copy", lambda *a, **k: image.copy())
    section = _canonical_section(atlas, flip_h=flip_h, flip_v=flip_v)

    page, valid = export_section_aligned(section, _project(), atlas, scale=1.0)

    assert valid.all()
    np.testing.assert_array_equal(page[:, :, 0], expected)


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


# --- export_aligned_stack (driver) -------------------------------------------


def _stack_project(rules: ExportRules, channel_names: tuple[str, ...] = ("c0",)) -> SimpleNamespace:
    return SimpleNamespace(
        working_scale=0.2,
        interpolation_axis_index=1,
        channels=[SimpleNamespace(name=name) for name in channel_names],
        export_rules=rules,
    )


def _named_section(atlas: AtlasVolume, sid: str, slice_index: int) -> Section:
    section = _canonical_section(atlas, slice_index=slice_index)
    section.id, section.original_path = sid, f"{sid}.tif"
    return section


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

    # Every section failed: no folder, no stack.
    assert run.errors == ["img.tif: no readable working image"]
    assert run.out_dir is None and run.written == []
    assert list(tmp_path.iterdir()) == []


def test_the_stack_has_one_page_per_section_and_the_channel_names(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    # Section k holds k in its first channel and 10 + k in its second.
    images = {
        f"s{k}": np.dstack([np.full((12, 20), k), np.full((12, 20), 10 + k)]).astype(np.uint8)
        for k in range(1, 4)
    }
    monkeypatch.setattr(
        export_stack, "ensure_working_copy", lambda section, *_a: images[section.id].copy()
    )
    sections = [_named_section(atlas, f"s{k}", k) for k in range(1, 4)]

    run = export_aligned_stack(
        sections,
        _stack_project(_NO_WARP, ("dapi", "gfp")),
        atlas,
        ExportStackOptions(scale=1.0),
        tmp_path,
    )

    with tifffile.TiffFile(str(run.written[0])) as tif:
        assert tif.series[0].axes == "ZCYX"
        data = tif.asarray()
        ome = tif.ome_metadata
    assert data.shape == (3, 2, _DV, _LR)
    assert data[:, :, 0, 0].tolist() == [[1, 11], [2, 12], [3, 13]]
    assert 0 < ome.index('Name="dapi"') < ome.index('Name="gfp"')


def test_a_failed_section_leaves_a_blank_page_and_is_listed(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    images = {
        "good": np.full((12, 20, 2), 100, dtype=np.uint8),
        "one_channel": np.full((12, 20, 1), 100, dtype=np.uint8),
    }  # "unreadable" has no working image
    monkeypatch.setattr(
        export_stack, "ensure_working_copy", lambda section, *_a: images.get(section.id)
    )
    sections = [
        _named_section(atlas, "unreadable", 1),
        _named_section(atlas, "good", 2),
        _named_section(atlas, "one_channel", 3),
    ]

    run = export_aligned_stack(
        sections,
        _stack_project(_NO_WARP, ("dapi", "gfp")),
        atlas,
        ExportStackOptions(scale=1.0),
        tmp_path,
    )

    # The page count stays the planned one, so page N is still section N.
    data = tifffile.imread(str(run.written[0]))
    assert data.shape == (3, 2, _DV, _LR)
    assert (data[0] == 0).all() and (data[1] == 100).all() and (data[2] == 0).all()
    assert run.errors == [
        "unreadable.tif: no readable working image",
        "one_channel.tif: 1 channel(s), but the stack has 2",
    ]
    info = json.loads((run.out_dir / "export_info.json").read_text())
    assert info["exported"] == ["unreadable.tif", "good.tif", "one_channel.tif"]
    assert info["failed"] == run.errors


def test_a_merged_page_keeps_the_sections_that_did_not_fail(monkeypatch, tmp_path):
    atlas = _fake_atlas()
    images = {
        "a": np.full((12, 20, 1), 50, dtype=np.uint8),
        "b": np.full((12, 20, 1), 80, dtype=np.uint8),
    }  # "c" has no working image
    monkeypatch.setattr(
        export_stack, "ensure_working_copy", lambda section, *_a: images.get(section.id)
    )
    sections = [
        _named_section(atlas, "a", 1),
        _named_section(atlas, "b", 2),
        _named_section(atlas, "c", 1),
    ]
    progress: list[tuple[int, int, str]] = []

    run = export_aligned_stack(
        sections,
        _stack_project(_NO_WARP, channel_names=()),  # no channel list: named from the pages
        atlas,
        ExportStackOptions(scale=1.0, merge_by_slice_index=True),
        tmp_path,
        on_progress=lambda *args: progress.append(args),
    )

    with tifffile.TiffFile(str(run.written[0])) as tif:
        data = tif.series[0].asarray()
        assert 'Name="Ch 0"' in tif.ome_metadata
    assert data.shape == (2, _DV, _LR)  # slice index 1 (a with c), then slice index 2 (b)
    assert (data[0] == 50).all() and (data[1] == 80).all()
    assert run.errors == ["c.tif: no readable working image"]
    # Progress counts sections over the whole run, in page order.
    assert progress == [(0, 3, "a.tif"), (1, 3, "c.tif"), (2, 3, "b.tif")]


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
            should_cancel=lambda: len(seen) == 1,  # after the first page is written
        )

    assert seen == ["img.tif"]
    assert list(tmp_path.iterdir()) == []  # the output folder was removed
