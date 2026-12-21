"""Tests for the quantification package (headless, no brainglobe download).

A fake :class:`AtlasVolume` (small in-memory annotation volume + a tiny structure
tree) is injected, mirroring ``test_registration.py``, so the whole pipeline runs
without downloading an atlas.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from fakes import fake_atlas, make_project, register_atlas
from verso.engine import quantification
from verso.engine.atlas import AtlasVolume
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import ExportRules, ExportStopped
from verso.engine.io.annotation_io import save_annotations, slugify
from verso.engine.model.alignment import Alignment, ControlPoint, WarpState
from verso.engine.model.annotation import AnnotationPoint, AreaAnnotation, PointSeries
from verso.engine.model.project import AtlasRef, ChannelSpec, Preprocessing, Project, Section
from verso.engine.preprocessing import save_mask
from verso.engine.quantification import (
    QuantificationError,
    QuantifyOptions,
    quantify_area,
    quantify_dots,
    quantify_intensity,
)
from verso.engine.quantification.aggregate import (
    RegionAggregator,
    regroup_dots_region,
    regroup_intensity,
)
from verso.engine.quantification.intensity import RegionAccumulator, match_to_raw
from verso.engine.quantification.region_map import region_map
from verso.engine.quantification.tables import channel_column

_AP, _DV, _LR = 8, 8, 8
_RES_UM = 25.0

# ---------------------------------------------------------------------------
# Fake atlas
# ---------------------------------------------------------------------------

# A tiny structure tree: root -> grey -> Isocortex -> VISp -> VISp1, plus a
# fiber-tract branch. structure_id_path is root-first, self last (brainglobe order).
_STRUCTURES = {
    997: {"acronym": "root", "name": "root", "structure_id_path": [997]},
    8: {"acronym": "grey", "name": "Basic cell groups", "structure_id_path": [997, 8]},
    315: {"acronym": "Isocortex", "name": "Isocortex", "structure_id_path": [997, 8, 315]},
    385: {
        "acronym": "VISp",
        "name": "Primary visual area",
        "structure_id_path": [997, 8, 315, 385],
    },
    33385: {
        "acronym": "VISp1",
        "name": "VISp layer 1",
        "structure_id_path": [997, 8, 315, 385, 33385],
    },
    1009: {"acronym": "fiber tracts", "name": "fiber tracts", "structure_id_path": [997, 1009]},
    1000: {"acronym": "cc", "name": "corpus callosum", "structure_id_path": [997, 1009, 1000]},
    # Two simple leaf regions used to paint the fake annotation volume.
    10: {"acronym": "L", "name": "left region", "structure_id_path": [997, 8, 315, 385, 10]},
    20: {"acronym": "R", "name": "right region", "structure_id_path": [997, 1009, 20]},
}


def _fake_atlas() -> AtlasVolume:
    ann = np.zeros((_AP, _DV, _LR), dtype=np.int32)
    # Paint a coronal-ish partition: left LR half = 10, right half = 20, a strip = 0.
    ann[:, :, :4] = 10
    ann[:, :, 4:] = 20
    ann[:, 0, :] = 0  # a background strip (spans all LR → straddles both hemispheres)
    # Hemisphere volume, matching the real brainglobe Allen "asr" orientation: the
    # LOW-LR half (index < 4) is brainglobe's RIGHT value (2), the HIGH-LR half is
    # its LEFT value (1) — i.e. brainglobe's raw values run opposite to VERSO's
    # display/QuickNII axis (see issue #40 and AtlasVolume.hemisphere_label). So the
    # low-LR region 10 sits on brainglobe-right (reported user-facing as 'l', the
    # screen-left side) and the high-LR region 20 on brainglobe-left (user 'r').
    hemi_row = np.where(np.arange(_LR) < _LR // 2, 2, 1).astype(np.uint8)
    hemispheres = np.broadcast_to(hemi_row, (_AP, _DV, _LR)).copy()
    return fake_atlas(ann, hemispheres=hemispheres, structures=_STRUCTURES)


def _anchoring(position: float) -> list[float]:
    """The full coronal plane at AP ``position``, moved 0.75 voxel down.

    On a 12-row image (2/3 voxel per row) row 0 then reads DV voxel 0 (the
    background strip), rows 1-10 the regions below it, and row 11 lies outside
    the atlas.
    """
    plane = _fake_atlas().canonical_plane_anchoring(position, axis=1)
    plane[2] += 0.75
    return plane


# ---------------------------------------------------------------------------
# Project builder (writes real images + masks to tmp)
# ---------------------------------------------------------------------------


def _make_project(
    tmp_path: Path,
    *,
    n_sections: int = 2,
    with_mask: bool = True,
    with_cps: bool = True,
) -> tuple[Project, Path, AtlasVolume]:
    """Sections of 16 x 12 px (working 8 x 6), two channels of seeded noise.

    With a mask, the slice mask keeps on-disk columns 0-9 (120 of 192 px).
    """
    rng = np.random.default_rng(0)
    n_channels = 2
    full_w, full_h = 16, 12
    work_w, work_h = 8, 6
    hi = tmp_path / "hiRes"
    masks = tmp_path / "masks"
    hi.mkdir(exist_ok=True)
    masks.mkdir(exist_ok=True)

    sections: list[Section] = []
    for i in range(n_sections):
        stem = f"s{i + 1}"
        orig = hi / f"{stem}.tif"
        # (C, H, W) uint16 — channels-first, load_full_res_raw normalises to (H, W, C).
        arr = rng.integers(0, 500, size=(n_channels, full_h, full_w), dtype=np.uint16)
        tifffile.imwrite(str(orig), arr)

        mask_path = None
        if with_mask:
            mask = np.zeros((work_h, work_w), dtype=bool)
            mask[:, : work_w // 2 + 1] = True  # left-ish half foreground
            mask_path = masks / f"{stem}-slice-mask.png"
            save_mask(mask, mask_path)

        cps = [ControlPoint(src_x=2.0, src_y=2.0, dst_x=2.2, dst_y=1.8)] if with_cps else []
        sections.append(
            Section(
                id=stem,
                slice_index=i + 1,
                original_path=str(orig),
                thumbnail_path=str(tmp_path / "thumbnails" / f"{stem}-thumb.ome.tif"),
                resolution_original_wh=(full_w, full_h),
                resolution_thumbnail_wh=(work_w, work_h),
                preprocessing=Preprocessing(slice_mask_path=str(mask_path) if mask_path else None),
                alignment=Alignment.from_plane(_anchoring(3.0 + i)),
                warp=WarpState(control_points=cps),
            )
        )

    project = make_project(
        *sections,
        atlas=AtlasRef(name="allen_mouse_25um", resolution_um=_RES_UM, shape=(_AP, _DV, _LR)),
        channels=[ChannelSpec(name=f"C{c}") for c in range(n_channels)],
        working_scale=work_w / full_w,
    )
    return project, tmp_path, _fake_atlas()


# ---------------------------------------------------------------------------
# Unit: intensity accumulator
# ---------------------------------------------------------------------------


def test_accumulator_exact_counts_and_totals():
    labels = np.array([[1, 1, 2], [2, 0, 2]], dtype=np.int32)
    scope = np.array([[1, 1, 1], [1, 0, 1]], dtype=bool)  # excludes the (1,1)=0 pixel
    raw = np.zeros((2, 3, 1), dtype=np.uint16)
    raw[..., 0] = [[10, 20, 5], [7, 999, 3]]  # 999 is out of scope

    acc = RegionAccumulator(1)
    acc.add(labels, scope, raw)

    assert acc.counts == {(1, None): 2, (2, None): 3}
    tot = acc.totals_as_lists()
    assert tot[(1, None)] == [30.0]  # 10 + 20
    assert tot[(2, None)] == [5.0 + 7.0 + 3.0]  # 15
    # out-of-scope 999 never contributes
    assert (0, None) not in acc.counts


def test_accumulator_pools_across_sections():
    labels = np.array([[1, 2]], dtype=np.int32)
    scope = np.ones((1, 2), dtype=bool)
    raw = np.zeros((1, 2, 2), dtype=np.uint16)
    raw[0, 0] = [4, 40]
    raw[0, 1] = [6, 60]
    acc = RegionAccumulator(2)
    acc.add(labels, scope, raw)
    acc.add(labels, scope, raw)
    assert acc.counts == {(1, None): 2, (2, None): 2}
    assert acc.totals_as_lists()[(1, None)] == [8.0, 80.0]


def test_accumulator_memory_does_not_grow_with_the_region_id():
    """Allen IDs reach 614454277; counting must not allocate one bin per possible ID (#117)."""
    import tracemalloc

    big = 614454277
    labels = np.full((100, 100), 10, dtype=np.int32)
    labels[::2, 50:] = big  # several runs per row, and rows that differ
    scope = np.ones((100, 100), dtype=bool)
    hemi = np.ones((100, 100), dtype=np.uint8)
    hemi[:, 75:] = 2
    raw = np.zeros((100, 100, 2), dtype=np.uint16)
    raw[..., 0] = 3
    raw[..., 1] = np.where(labels == big, 7, 1)

    acc = RegionAccumulator(2)
    tracemalloc.start()
    acc.add(labels, scope, raw, hemi)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert peak < 50e6  # one bin per possible ID would take tens of GB
    assert acc.counts == {(10, 1): 6250, (big, 1): 1250, (10, 2): 1250, (big, 2): 1250}
    assert acc.totals_as_lists() == {
        (10, 1): [18750.0, 6250.0],
        (big, 1): [3750.0, 8750.0],
        (10, 2): [3750.0, 1250.0],
        (big, 2): [3750.0, 8750.0],
    }


def test_accumulator_without_channels_counts_the_region_footprint():
    labels = np.array([[1, 1, 2], [2, 0, 2]], dtype=np.int32)
    scope = np.array([[1, 1, 1], [1, 0, 1]], dtype=bool)

    footprint = RegionAccumulator(0)
    footprint.add(labels, scope, None)
    footprint.add(labels, scope, None)

    assert footprint.counts == {(1, None): 4, (2, None): 6}


def test_match_to_raw_resizes_labels_nearest():
    labels = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    scope = np.array([[True, False, False], [True, True, False]])
    hemi = np.array([[1, 1, 2], [1, 2, 2]], dtype=np.uint8)
    lab2, sc2, hemi2 = match_to_raw(labels, scope, (4, 6), hemi)
    # Nearest: every source pixel becomes a 2 x 2 block, no value is blended.
    block = np.ones((2, 2), dtype=int)
    np.testing.assert_array_equal(lab2, np.kron(labels, block))
    np.testing.assert_array_equal(sc2, np.kron(scope, block).astype(bool))
    np.testing.assert_array_equal(hemi2, np.kron(hemi, block))
    # hemi stays None when not splitting
    _, _, none_hemi = match_to_raw(labels, scope, (4, 6), None)
    assert none_hemi is None


def test_channel_column_naming():
    assert channel_column("mean", "DAPI") == "mean_ch_DAPI"


# ---------------------------------------------------------------------------
# Unit: aggregation
# ---------------------------------------------------------------------------


def _agg(members_mid, members_coarse) -> RegionAggregator:
    atlas = _fake_atlas()
    return RegionAggregator(
        atlas,
        {"mid": {"members": list(members_mid)}, "coarse": {"members": list(members_coarse)}},
    )


def test_representative_is_nearest_ancestor():
    # VISp1's ancestors grey (8), Isocortex (315) and VISp (385) are all members:
    # the nearest one wins, not the first on the path from the root.
    agg = _agg([8, 315, 385], [8, 315])
    assert agg.representative("mid", 33385) == 385  # VISp1 -> VISp
    assert agg.representative("coarse", 33385) == 315  # VISp1 -> Isocortex
    assert agg.representative("mid", 385) == 385  # self is a member
    assert agg.representative("coarse", 315) == 315


def test_representative_unassigned_and_fiber_tracts():
    agg = _agg([385, 1009], [315, 1009])
    assert agg.representative("mid", 8) is None  # no member ancestor -> unassigned
    assert agg.representative("mid", 1000) == 1009  # fiber-tract subregion -> fiber tracts
    assert agg.representative("coarse", 1000) == 1009
    assert agg.representative("mid", 0) is None  # background


def test_regroup_intensity_sums_and_recomputes_mean():
    agg = _agg([385], [315])
    counts = {(33385, None): 4, (385, None): 6}
    totals = {(33385, None): [40.0], (385, None): [120.0]}  # means 10 and 20
    rows = regroup_intensity(counts, totals, agg, "mid", _fake_atlas(), ["C0"])
    assert len(rows) == 1
    row = rows[0]
    assert row["region_id"] == 385
    assert row["n_pixels"] == 10
    assert row["tot_ch_C0"] == 160.0
    assert row["mean_ch_C0"] == 16.0  # 160 / 10, not the mean of the two means
    assert "hemisphere" not in row  # not splitting


def test_regroup_dots_region_sums_and_recomputes_density():
    agg = _agg([385], [315])
    counts = {(33385, None): 4, (385, None): 6}
    rows = regroup_dots_region(counts, {(33385, None): 2}, agg, "mid", _fake_atlas())
    assert [(r["region_id"], r["n_pixels"], r["n_dots"]) for r in rows] == [(385, 10, 2)]
    assert rows[0]["dots_density"] == 0.2  # 2 / 10: the pixels without dots count too


def test_regroup_intensity_preserves_hemisphere():
    agg = _agg([385], [315])
    # VISp1 pixels split across both hemispheres regroup to VISp per hemisphere.
    # brainglobe raw value 1 (its left) -> user-facing 'r'; value 2 -> 'l' (see
    # hemisphere_label / issue #40).
    counts = {(33385, 1): 4, (33385, 2): 6}
    totals = {(33385, 1): [40.0], (33385, 2): [90.0]}
    rows = regroup_intensity(counts, totals, agg, "mid", _fake_atlas(), ["C0"])
    assert len(rows) == 2
    by_hemi = {r["hemisphere"]: r for r in rows}
    assert by_hemi["r"]["region_id"] == 385 and by_hemi["r"]["n_pixels"] == 4
    assert by_hemi["l"]["region_id"] == 385 and by_hemi["l"]["n_pixels"] == 6
    assert by_hemi["l"]["mean_ch_C0"] == pytest.approx(15.0)  # 90 / 6


# ---------------------------------------------------------------------------
# region_map
# ---------------------------------------------------------------------------


def test_region_map_scope_from_mask(tmp_path):
    from verso.engine.registration import VersoRegistration

    project, _pdir, atlas = _make_project(tmp_path, n_sections=1, with_mask=True)
    reg = VersoRegistration.from_project(project)
    labels, scope, hemi = region_map(reg, atlas, project.sections[0])
    full_w, full_h = project.sections[0].resolution_original_wh
    assert labels.shape == (full_h, full_w)
    assert scope.shape == (full_h, full_w)
    assert hemi is None  # not requested
    # The working mask keeps columns 0-4 of 8: on-disk columns 0-9 of 16.
    assert scope[:, :10].all()
    assert not scope[:, 10:].any()


def test_region_map_matches_image_to_atlas(tmp_path):
    """The one-pass label and hemisphere maps equal the two separate maps."""
    from verso.engine.registration import VersoRegistration

    project, _pdir, atlas = _make_project(tmp_path, n_sections=1)
    section = project.sections[0]
    reg = VersoRegistration.from_project(project)
    labels, _scope, hemi = region_map(reg, atlas, section, split_hemispheres=True)
    np.testing.assert_array_equal(labels, reg.image_to_atlas(section.id, kind="annotation"))
    np.testing.assert_array_equal(hemi, reg.image_to_atlas(section.id, kind="hemisphere"))


# ---------------------------------------------------------------------------
# Integration: intensity
# ---------------------------------------------------------------------------


# Rules that let a section without control points or slice mask through.
_NO_WARP_NO_MASK = ExportRules(no_mask="whole_image", no_control_points="alignment_only")


def _known_project(
    tmp_path: Path,
    *,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    with_mask: bool = False,
    n_sections: int = 1,
) -> tuple[Project, Path, AtlasVolume]:
    """Aligned, un-warped sections whose numbers can be worked out by hand.

    The 16 x 12 image is anchored to a full coronal plane (``u = +LR``), so
    on-disk rows 1-10 split into region 10 (columns 0-7) and region 20 (columns
    8-15), 80 px each; rows 0 and 11 are background (region 0). Channel ``C0``
    is 1000 on the on-disk left half and 0 on the right, ``C1`` is 10 on the
    left half and 20 on the right. ``with_mask`` adds a slice mask over the
    on-disk left half. ``original_path`` is relative to the project folder.
    ``n_sections`` sections ``s1``, ``s2``… each get their own copy of that
    image, mask and plane.
    """
    full_w, full_h = 16, 12
    work_w, work_h = 8, 6
    arr = np.zeros((2, full_h, full_w), dtype=np.uint16)  # (C, H, W)
    arr[0, :, : full_w // 2] = 1000
    arr[1, :, : full_w // 2] = 10
    arr[1, :, full_w // 2 :] = 20
    sections: list[Section] = []
    for i in range(n_sections):
        stem = f"s{i + 1}"
        tifffile.imwrite(str(tmp_path / f"{stem}.tif"), arr)
        mask_path = None
        if with_mask:
            mask = np.zeros((work_h, work_w), dtype=bool)
            mask[:, : work_w // 2] = True
            mask_path = tmp_path / "masks" / f"{stem}-slice-mask.png"
            save_mask(mask, mask_path)
        sections.append(
            Section(
                id=stem,
                slice_index=i + 1,
                original_path=f"{stem}.tif",
                thumbnail_path=f"thumbnails/{stem}-thumb.ome.tif",
                resolution_original_wh=(full_w, full_h),
                resolution_thumbnail_wh=(work_w, work_h),
                preprocessing=Preprocessing(
                    flip_horizontal=flip_horizontal,
                    flip_vertical=flip_vertical,
                    slice_mask_path=str(mask_path) if mask_path else None,
                ),
                alignment=Alignment.from_plane(_anchoring(3.0)),
                warp=WarpState(control_points=[]),
            )
        )
    project = make_project(
        *sections,
        atlas=AtlasRef(name="allen_mouse_25um", resolution_um=_RES_UM, shape=(_AP, _DV, _LR)),
        channels=[ChannelSpec(name="C0"), ChannelSpec(name="C1")],
        working_scale=work_w / full_w,
    )
    return project, tmp_path, _fake_atlas()


def _by_region(rows: list[dict]) -> dict:
    assert len({r["region_id"] for r in rows}) == len(rows)  # one row per region
    return {r["region_id"]: r for r in rows}


def test_quantify_intensity_known_values_per_region_and_channel(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    rows = _by_region(
        quantify_intensity(project, project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)[
            "regions"
        ]
    )
    assert set(rows) == {0, 10, 20}
    assert rows[10] == {
        "region_id": 10,
        "acronym": "L",
        "name": "left region",
        "n_pixels": 80,
        "mean_ch_C0": 1000.0,
        "tot_ch_C0": 80000.0,
        "mean_ch_C1": 10.0,
        "tot_ch_C1": 800.0,
    }
    assert rows[20] == {
        "region_id": 20,
        "acronym": "R",
        "name": "right region",
        "n_pixels": 80,
        "mean_ch_C0": 0.0,
        "tot_ch_C0": 0.0,
        "mean_ch_C1": 20.0,
        "tot_ch_C1": 1600.0,
    }
    # The two background rows span both halves: 16 px of each.
    assert rows[0]["n_pixels"] == 32
    assert rows[0]["mean_ch_C1"] == 15.0


def test_quantify_reads_a_project_file(tmp_path):
    """The scripting entry: a path to the project JSON, images relative to it."""
    project, pdir, atlas = _known_project(tmp_path)
    project.export_rules = _NO_WARP_NO_MASK
    path = pdir / "project-verso.json"
    project.save(path)

    rows = _by_region(quantify_intensity(str(path), atlas=atlas)["regions"])

    assert {rid: (r["n_pixels"], r["mean_ch_C1"]) for rid, r in rows.items()} == {
        0: (32, 15.0),
        10: (80, 10.0),
        20: (80, 20.0),
    }


@pytest.mark.parametrize(
    ("flip_horizontal", "region_in_mask"),
    # The mask covers the on-disk left half. Unflipped that half is displayed
    # on the left, over region 10; flipped it is displayed on the right, over 20.
    [(False, 10), (True, 20)],
)
def test_slice_mask_stays_on_the_image_when_the_section_is_flipped(
    tmp_path, flip_horizontal, region_in_mask
):
    project, pdir, atlas = _known_project(tmp_path, flip_horizontal=flip_horizontal, with_mask=True)
    rows = _by_region(
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            rules=ExportRules(no_control_points="alignment_only"),
        )["regions"]
    )
    assert set(rows) == {0, region_in_mask}
    assert rows[region_in_mask]["n_pixels"] == 80
    # Every pixel in the mask is from the on-disk left half: C0 = 1000, C1 = 10.
    assert rows[region_in_mask]["mean_ch_C0"] == 1000.0
    assert rows[region_in_mask]["mean_ch_C1"] == 10.0
    assert rows[0]["n_pixels"] == 16


def test_quantify_intensity_writes_csv(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    out = tmp_path / "exports"
    quantify_intensity(
        project,
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(out_dir=out),
        rules=_NO_WARP_NO_MASK,
    )
    (folder,) = out.iterdir()
    assert folder.name.startswith("quantification_")
    assert sorted(p.name for p in folder.iterdir()) == ["export_info.json", "intensity.csv"]
    with open(folder / "intensity.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["region_id"], r["acronym"], r["n_pixels"], r["mean_ch_C1"]) for r in rows] == [
        ("0", "background", "32", "15.0"),
        ("10", "L", "80", "10.0"),
        ("20", "R", "80", "20.0"),
    ]


def test_quantify_reports_progress_per_section(tmp_path):
    """``on_progress`` counts across the whole run, pooled and per-slice alike."""
    project, pdir, atlas = _make_project(tmp_path)

    pooled: list[tuple[int, int, str]] = []
    quantify_intensity(
        project, project_dir=pdir, atlas=atlas, on_progress=lambda *a: pooled.append(a)
    )
    assert [(d, t) for d, t, _ in pooled] == [(0, 2), (1, 2)]
    assert len({name for *_, name in pooled}) == 2

    per: list[tuple[int, int, str]] = []
    quantify_intensity(
        project,
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(per_slice=True),
        on_progress=lambda *a: per.append(a),
    )
    assert [(d, t) for d, t, _ in per] == [(0, 2), (1, 2)]


def test_per_slice_sums_match_pooled(tmp_path):
    project, pdir, atlas = _make_project(tmp_path)
    pooled = quantify_intensity(project, project_dir=pdir, atlas=atlas)["regions"]
    per = quantify_intensity(
        project, project_dir=pdir, atlas=atlas, options=QuantifyOptions(per_slice=True)
    )
    assert set(per) == {"s1", "s2"}  # slugified image stems

    def px_and_tot(rows):
        return {r["region_id"]: (r["n_pixels"], r["tot_ch_C0"], r["tot_ch_C1"]) for r in rows}

    summed: dict = {}
    for sub in per.values():
        for rid, values in px_and_tot(sub["regions"]).items():
            previous = summed.get(rid, (0, 0.0, 0.0))
            summed[rid] = tuple(a + b for a, b in zip(previous, values, strict=True))
    assert summed == px_and_tot(pooled)


def test_intensity_channel_selection(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    rows = _by_region(
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(channels=["C1"]),
            rules=_NO_WARP_NO_MASK,
        )["regions"]
    )
    assert "mean_ch_C0" not in rows[10] and "tot_ch_C0" not in rows[10]
    # The C1 columns hold channel 1's pixels (10 left, 20 right), not channel 0's.
    assert (rows[10]["mean_ch_C1"], rows[10]["tot_ch_C1"]) == (10.0, 800.0)
    assert (rows[20]["mean_ch_C1"], rows[20]["tot_ch_C1"]) == (20.0, 1600.0)


@pytest.mark.parametrize("names", [("GFP", "GFP+"), ("Ch 1", "Ch_1"), ("DAPI", "DAPI")])
def test_channels_whose_names_give_one_column_name_keep_their_own_columns(tmp_path, names):
    """The second channel's column is numbered instead of replacing the first's (#125)."""
    project, pdir, atlas = _known_project(tmp_path)
    for channel, name in zip(project.channels, names, strict=True):
        channel.name = name
    first, second = slugify(names[0]), f"{slugify(names[0])}_2"

    rows = _by_region(
        quantify_intensity(project, project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)[
            "regions"
        ]
    )
    assert (rows[10][f"mean_ch_{first}"], rows[10][f"mean_ch_{second}"]) == (1000.0, 10.0)

    # The column of a channel does not depend on which channels are selected.
    rows = _by_region(
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(channels=[names[1]]),
            rules=_NO_WARP_NO_MASK,
        )["regions"]
    )
    assert rows[10][f"mean_ch_{second}"] == 10.0
    assert (f"mean_ch_{first}" in rows[10]) == (names[0] == names[1])  # one name: both


@pytest.mark.parametrize(
    ("names", "labels"),
    [
        (["DAPI", "dapi"], ["DAPI", "dapi"]),  # columns tell letter case apart
        (["GFP", "GFP+", "GFP_2"], ["GFP", "GFP_3", "GFP_2"]),  # GFP_2 is taken
        (["a", "a", "a"], ["a", "a_2", "a_3"]),
        (["///", "Ch 0"], ["channel", "Ch_0"]),
    ],
)
def test_channel_labels_are_unique_and_keep_a_name_that_is_its_own_slug(names, labels):
    project = make_project(channels=[ChannelSpec(name=name) for name in names])

    assert quantification._channel_plan(project, None, [], Path("unused")) == (
        list(range(len(names))),
        labels,
    )


def test_unknown_channel_is_an_error(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    with pytest.raises(QuantificationError, match=r"Unknown channel 'GFP'.*\['C0', 'C1'\]"):
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(channels=["GFP"]),
            rules=_NO_WARP_NO_MASK,
        )


def test_an_image_with_another_channel_count_is_an_error(tmp_path):
    """Checked before any pixel is read, naming the image (#114)."""
    project, pdir, atlas = _known_project(tmp_path)
    project.channels.append(ChannelSpec(name="C2"))
    key = project.sections[0].image_key
    with pytest.raises(QuantificationError, match=rf"{key} has 2 channel\(s\), but .* lists 3"):
        quantify_intensity(project, project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)


def test_unknown_aggregate_level_is_rejected():
    with pytest.raises(ValueError, match="aggregate must be a subset"):
        QuantifyOptions(aggregate=("fine",))


def test_intensity_aggregate_levels(tmp_path):
    """Regions regroup to the bundled Allen sets: L -> VISp -> Isocortex, R -> fiber tracts."""
    project, pdir, atlas = _known_project(tmp_path)
    res = quantify_intensity(
        project,
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(aggregate=("mid", "coarse")),
        rules=_NO_WARP_NO_MASK,
    )

    def summary(rows):
        return [(r["region_id"], r["acronym"], r["n_pixels"], r["mean_ch_C1"]) for r in rows]

    assert summary(res["regions_mid"]) == [
        (385, "VISp", 80, 10.0),
        (1009, "fiber tracts", 80, 20.0),
        ("", "unassigned", 32, 15.0),
    ]
    assert summary(res["regions_coarse"]) == [
        (315, "Isocortex", 80, 10.0),
        (1009, "fiber tracts", 80, 20.0),
        ("", "unassigned", 32, 15.0),
    ]


def test_grouping_refused_without_allen_terminology_before_loading_the_atlas(tmp_path, monkeypatch):
    project, pdir, _atlas = _make_project(tmp_path)
    project.atlas = AtlasRef(name=register_atlas(monkeypatch, allen_terminology=False).name)
    monkeypatch.setattr(
        "verso.engine.atlas.AtlasVolume", lambda name: pytest.fail("loaded the atlas")
    )
    with pytest.raises(QuantificationError, match="Allen structure hierarchy"):
        quantify_intensity(project, project_dir=pdir, options=QuantifyOptions(aggregate=("mid",)))
    with pytest.raises(QuantificationError, match="Allen structure hierarchy"):
        quantify_dots(
            project, "pts", project_dir=pdir, options=QuantifyOptions(aggregate=("coarse",))
        )


def test_intensity_hemisphere_split_conserves_and_labels(tmp_path):
    project, pdir, atlas = _make_project(tmp_path)
    pooled = quantify_intensity(project, project_dir=pdir, atlas=atlas)["regions"]
    split = quantify_intensity(
        project, project_dir=pdir, atlas=atlas, options=QuantifyOptions(split_hemispheres=True)
    )["regions"]

    # Every split row carries an l/r/none hemisphere label.
    assert all(r["hemisphere"] in {"l", "r", "none"} for r in split)
    assert all("hemisphere" not in r for r in pooled)

    # Splitting conserves pixels/totals per region (sum of hemispheres == pooled).
    def by_region(rows):
        out: dict = {}
        for r in rows:
            out.setdefault(r["region_id"], {"n": 0, "tot": 0.0})
            out[r["region_id"]]["n"] += r["n_pixels"]
            out[r["region_id"]]["tot"] += r["tot_ch_C0"]
        return out

    ps, ss = by_region(pooled), by_region(split)
    assert set(ps) == set(ss)
    for rid in ps:
        assert ss[rid]["n"] == ps[rid]["n"]
        assert ss[rid]["tot"] == pytest.approx(ps[rid]["tot"])

    # Region 10 is annotated only in the left hemisphere, region 20 only in the
    # right — each yields a single hemisphere row (the one-sided-region case).
    hemis = {}
    for r in split:
        hemis.setdefault(r["region_id"], set()).add(r["hemisphere"])
    assert hemis[10] == {"l"}
    assert hemis[20] == {"r"}
    # Region 0 is the background strip, inside the atlas in both hemispheres, and
    # the out-of-atlas bottom row: those pixels have no defined hemisphere and
    # pool into the "none" bucket — nothing is dropped.
    assert hemis[0] == {"l", "r", "none"}


@pytest.mark.parametrize(
    ("flip_horizontal", "flip_vertical", "expected"),
    [
        # Unflipped: bright on-disk-left -> display-left -> atlas low-LR. That side is
        # reported 'l' (VERSO display / QuickNII convention), even though brainglobe's
        # raw hemispheres value there is its "right" (asr). This is issue #40.
        (False, False, "l"),
        # Horizontal flip mirrors LR -> bright moves to the high-LR side -> 'r'.
        (True, False, "r"),
        # Vertical flip is DV only and must NOT change the hemisphere -> still 'l'.
        (False, True, "l"),
        # Both flips: only the horizontal one affects L/R -> 'r'.
        (True, True, "r"),
    ],
)
def test_hemisphere_follows_display_convention_under_flips(
    tmp_path, flip_horizontal, flip_vertical, expected
):
    # C0 is bright on the on-disk LEFT half; see _known_project.
    project, pdir, atlas = _known_project(
        tmp_path, flip_horizontal=flip_horizontal, flip_vertical=flip_vertical
    )
    rows = quantify_intensity(
        project,
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(split_hemispheres=True),
        rules=_NO_WARP_NO_MASK,
    )["regions"]
    tot_by_hemi: dict[str, float] = {}
    for r in rows:
        tot_by_hemi[r["hemisphere"]] = tot_by_hemi.get(r["hemisphere"], 0.0) + r["tot_ch_C0"]
    assert tot_by_hemi, "no hemisphere rows produced"
    brightest = max(tot_by_hemi, key=lambda h: tot_by_hemi[h])
    assert brightest == expected


# ---------------------------------------------------------------------------
# Integration: area
# ---------------------------------------------------------------------------


def test_quantify_area_is_the_area_inside_the_slice_mask(tmp_path):
    project, pdir, atlas = _known_project(tmp_path, with_mask=True)
    # Working-resolution area: rows 1-2, columns 2-5. At full resolution that is
    # rows 2-5, columns 4-11, of which the slice mask keeps columns 4-7 (16 px,
    # all in region 10, where C0 = 1000 and C1 = 10).
    amask = np.zeros((6, 8), dtype=bool)
    amask[1:3, 2:6] = True
    save_annotations(pdir, [AreaAnnotation(title="inj", masks={"S1.TIF": amask})])

    rows = quantify_area(
        project,
        "inj",
        project_dir=pdir,
        atlas=atlas,
        rules=ExportRules(no_control_points="alignment_only"),
    )["regions"]

    assert [(r["region_id"], r["n_pixels"]) for r in rows] == [(10, 16)]
    assert rows[0]["tot_ch_C0"] == 16000.0
    assert rows[0]["mean_ch_C1"] == 10.0


def test_an_area_quantifies_nothing_on_a_section_it_has_no_mask_for(tmp_path):
    project, pdir, atlas = _known_project(tmp_path, with_mask=True, n_sections=2)
    amask = np.zeros((6, 8), dtype=bool)
    amask[1:3, 2:6] = True  # on s1: 16 px of region 10 inside the slice mask, as above
    save_annotations(pdir, [AreaAnnotation(title="inj", masks={"s1.tif": amask})])
    rules = ExportRules(no_control_points="alignment_only")

    pooled = quantify_area(project, "inj", project_dir=pdir, atlas=atlas, rules=rules)
    per = quantify_area(
        project,
        "inj",
        project_dir=pdir,
        atlas=atlas,
        rules=rules,
        options=QuantifyOptions(per_slice=True),
    )

    # Counting s2's whole slice mask instead would add 80 px of region 10 and
    # 16 of background.
    assert [(r["region_id"], r["n_pixels"]) for r in pooled["regions"]] == [(10, 16)]
    assert [(r["region_id"], r["n_pixels"]) for r in per["s1"]["regions"]] == [(10, 16)]
    assert per["s2"] == {"regions": []}


def test_unknown_annotation_is_an_error(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    save_annotations(pdir, [AreaAnnotation(title="inj"), PointSeries(title="cells")])
    with pytest.raises(QuantificationError, match=r"No area annotation named 'cells'.*\['inj'\]"):
        quantify_area(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)
    with pytest.raises(QuantificationError, match=r"No points annotation named 'inj'.*\['cells'\]"):
        quantify_dots(project, "inj", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)


# ---------------------------------------------------------------------------
# Integration: dots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("per_slice", [False, True], ids=["pooled", "per-slice"])
def test_quantify_stops_when_cancelled_and_writes_nothing(tmp_path, per_slice):
    project, pdir, atlas = _make_project(tmp_path)
    out = tmp_path / "exports"
    seen: list[str] = []

    with pytest.raises(Cancelled):
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(out_dir=out, per_slice=per_slice),
            on_progress=lambda _done, _total, name: seen.append(name),
            should_cancel=lambda: len(seen) == 1,  # after the first section
        )

    assert len(seen) == 1
    assert not out.exists()


def test_quantify_writes_nothing_when_cancelled_during_the_last_section(tmp_path):
    project, pdir, atlas = _make_project(tmp_path)
    out = tmp_path / "exports"
    seen: list[str] = []

    with pytest.raises(Cancelled):
        quantify_intensity(
            project,
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(out_dir=out),
            on_progress=lambda _done, _total, name: seen.append(name),
            should_cancel=lambda: len(seen) == 2,  # every section is quantified
        )

    assert not out.exists()


def _count_sections(monkeypatch) -> list[str]:
    """Record each section quantified (via ``region_map``), and return the record."""
    real = quantification.region_map
    done: list[str] = []

    def region_map(reg, atlas, section, **kwargs):
        done.append(section.id)
        return real(reg, atlas, section, **kwargs)

    monkeypatch.setattr(quantification, "region_map", region_map)
    return done


def test_quantify_checks_cancel_without_a_progress_callback(tmp_path, monkeypatch):
    project, pdir, atlas = _make_project(tmp_path)
    done = _count_sections(monkeypatch)

    with pytest.raises(Cancelled):
        quantify_intensity(
            project, project_dir=pdir, atlas=atlas, should_cancel=lambda: len(done) == 1
        )

    assert len(done) == 1


def test_quantify_dots_stops_when_cancelled(tmp_path, monkeypatch):
    project, pdir, atlas = _make_project(tmp_path)
    image = Path(project.sections[0].original_path).name
    series = PointSeries(title="cells", points=[AnnotationPoint(x=1.0, y=1.0, image=image)])
    save_annotations(pdir, [series])
    done = _count_sections(monkeypatch)
    out = tmp_path / "exports"

    with pytest.raises(Cancelled):
        quantify_dots(
            project,
            "cells",
            project_dir=pdir,
            atlas=atlas,
            options=QuantifyOptions(out_dir=out),
            should_cancel=lambda: len(done) == 1,
        )

    assert len(done) == 1
    assert not out.exists()


def _add_points(pdir: Path, section: Section, xy: list[tuple[float, float]]) -> None:
    image = Path(section.original_path).name
    series = PointSeries(
        title="cells", points=[AnnotationPoint(x=x, y=y, image=image) for x, y in xy]
    )
    save_annotations(pdir, [series])


def test_quantify_dots_keeps_only_dots_inside_the_slice_mask(tmp_path):
    project, pdir, atlas = _make_project(tmp_path, n_sections=1)
    s = project.sections[0]
    # Three dots inside the slice mask (on-disk columns 0-9), one outside it, and
    # four outside the image (left of it, below it, on a row inside but far right,
    # and a quarter pixel left of column 0).
    outside_image = [(-3.0, 2.0), (2.0, 40.0), (100.0, 5.0), (-0.25, 2.0)]
    _add_points(pdir, s, [(1.0, 1.0), (2.0, 3.0), (3.0, 4.0), (15.0, 11.0), *outside_image])

    res = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas)

    # The outside-mask dot is dropped (RULE); the others are kept, all in region 10.
    assert [(r["x"], r["y"], r["image"], r["region_id"], r["acronym"]) for r in res["dots"]] == [
        (1.0, 1.0, "s1.tif", 10, "L"),
        (2.0, 3.0, "s1.tif", 10, "L"),
        (3.0, 4.0, "s1.tif", 10, "L"),
    ]
    regions = _by_region(res["regions"])
    assert {rid: r["n_dots"] for rid, r in regions.items()} == {0: 0, 10: 3, 20: 0}
    # The pixel footprint is the slice mask: 10 columns x 12 rows.
    assert sum(r["n_pixels"] for r in regions.values()) == 120


def test_a_dot_is_looked_up_in_the_pixel_it_is_drawn_in(tmp_path):
    """Issue #150: pixel i covers [i, i + 1), so x = 7.5 is the middle of column 7.

    (7.5, 6.5) is inside the slice mask (columns 0-7), in region 10, at LR 3.75
    voxels = 93.75 um; (8.5, 6.5) is the middle of column 8, outside the mask.
    """
    project, pdir, atlas = _known_project(tmp_path, with_mask=True)
    _add_points(pdir, project.sections[0], [(7.5, 6.5), (8.5, 6.5)])

    res = quantify_dots(
        project,
        "cells",
        project_dir=pdir,
        atlas=atlas,
        rules=ExportRules(no_control_points="alignment_only"),
    )

    assert [(r["x"], r["z_ccf"], r["region_id"]) for r in res["dots"]] == [(7.5, 93.75, 10)]


def test_a_dot_on_the_right_or_bottom_edge_is_in_the_last_pixel(tmp_path):
    """The 16 x 12 image spans [0, 16] x [0, 12]; its edge belongs to the last pixel."""
    project, pdir, atlas = _known_project(tmp_path)
    _add_points(pdir, project.sections[0], [(16.0, 6.0), (15.75, 6.0), (4.0, 12.0)])

    res = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)

    # Column 15 is region 20; row 11 is background.
    assert [r["region_id"] for r in res["dots"]] == [20, 20, 0]


def test_dots_with_a_non_finite_coordinate_are_skipped_with_a_warning(tmp_path, caplog):
    """Issue #126: one NaN or inf point used to abort the whole run."""
    project, pdir, atlas = _known_project(tmp_path)
    _add_points(pdir, project.sections[0], [(4.0, 6.0), (float("nan"), 6.0), (4.0, float("inf"))])

    with caplog.at_level("WARNING", logger="verso.engine.quantification.dots"):
        res = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)

    assert [(r["x"], r["y"], r["region_id"]) for r in res["dots"]] == [(4.0, 6.0, 10)]
    assert "s1.tif: skipped 2 dot(s) with a non-finite coordinate" in caplog.text


def test_a_section_without_dots_still_counts_in_the_density_denominator(tmp_path):
    project, pdir, atlas = _known_project(tmp_path, n_sections=2)
    _add_points(pdir, project.sections[0], [(4.0, 6.0)])  # region 10 of s1; none on s2

    res = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)

    regions = _by_region(res["regions"])
    # Each section adds 80 px to regions 10 and 20, and 32 to the background.
    assert {rid: (r["n_pixels"], r["n_dots"]) for rid, r in regions.items()} == {
        0: (64, 0),
        10: (160, 1),
        20: (160, 0),
    }
    assert regions[10]["dots_density"] == 1 / 160


@pytest.mark.parametrize(("image_file", "points_say"), [("s1.tif", "S1.TIF"), ("S1.TIF", "s1.tif")])
def test_dots_find_their_section_whatever_the_letter_case_of_the_image_name(
    tmp_path, image_file, points_say
):
    project, pdir, atlas = _known_project(tmp_path)
    (pdir / "s1.tif").rename(pdir / image_file)
    project.sections[0].original_path = image_file
    points = [AnnotationPoint(x=4.0, y=6.0, image=points_say)]
    save_annotations(pdir, [PointSeries(title="cells", points=points)])

    res = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)

    assert [(r["x"], r["y"], r["image"], r["region_id"]) for r in res["dots"]] == [
        (4.0, 6.0, image_file, 10)
    ]


@pytest.mark.parametrize(
    ("diameter", "rows", "cols"),
    [
        (1.0, slice(2, 3), slice(5, 6)),  # the single pixel under the dot
        (3.0, slice(1, 4), slice(4, 7)),  # radius 1.5: the 3 x 3 block around it
    ],
)
def test_quantify_dots_intensity_is_the_mean_of_the_disk(tmp_path, diameter, rows, cols):
    project, pdir, atlas = _make_project(tmp_path, n_sections=1)
    s = project.sections[0]
    _add_points(pdir, s, [(5.5, 2.5)])  # the centre of row 2, column 5: not symmetric
    res = quantify_dots(
        project,
        "cells",
        intensity_channels=["C1"],
        dot_diameter_px=diameter,
        project_dir=pdir,
        atlas=atlas,
    )
    (row,) = res["dots"]
    on_disk = tifffile.imread(s.original_path)  # (C, H, W), raw values
    assert row["mean_intensity_ch_C1"] == pytest.approx(on_disk[1, rows, cols].mean())
    assert "mean_intensity_ch_C0" not in row


def test_dots_ccf_is_ap_dv_lr_in_microns(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    # A quarter of the way across (LR) and half-way down (DV) a full coronal
    # plane of the 8-voxel, 25 um atlas (200 um per axis), at AP voxel 3,
    # which _anchoring moves 0.75 voxel down.
    _add_points(pdir, project.sections[0], [(4.0, 6.0)])
    (row,) = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas, rules=_NO_WARP_NO_MASK)[
        "dots"
    ]
    assert row["x_ccf"] == pytest.approx(75.0)  # AP: 3 voxels
    assert row["y_ccf"] == pytest.approx(118.75)  # DV: 0.75 + 4 voxels
    assert row["z_ccf"] == pytest.approx(50.0)  # LR: a quarter of 200 um


def test_quantify_dots_hemisphere_split(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    # One dot on the displayed left (region 10), one on the right (region 20).
    _add_points(pdir, project.sections[0], [(4.0, 6.0), (13.0, 9.0)])

    res = quantify_dots(
        project,
        "cells",
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(split_hemispheres=True),
        rules=_NO_WARP_NO_MASK,
    )

    assert [(r["x"], r["region_id"], r["hemisphere"]) for r in res["dots"]] == [
        (4.0, 10, "l"),
        (13.0, 20, "r"),
    ]
    # The per-region table splits by hemisphere, and the density denominator is
    # the footprint of that hemisphere's bucket (80 px each).
    with_dots = [
        (r["region_id"], r["hemisphere"], r["n_pixels"], r["n_dots"], r["dots_density"])
        for r in res["regions"]
        if r["n_dots"]
    ]
    assert with_dots == [(10, "l", 80, 1, 1 / 80), (20, "r", 80, 1, 1 / 80)]
    assert {r["hemisphere"] for r in res["regions"] if r["region_id"] == 0} == {"l", "r", "none"}


def test_dots_aggregation(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    _add_points(pdir, project.sections[0], [(4.0, 6.0)])
    res = quantify_dots(
        project,
        "cells",
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(aggregate=("mid", "coarse")),
        rules=_NO_WARP_NO_MASK,
    )
    (dot,) = res["dots"]
    assert (dot["mid_region_id"], dot["mid_acronym"]) == (385, "VISp")
    assert (dot["coarse_region_id"], dot["coarse_acronym"]) == (315, "Isocortex")

    def summary(rows):
        return [
            (r["region_id"], r["acronym"], r["n_pixels"], r["n_dots"], r["dots_density"])
            for r in rows
        ]

    assert summary(res["regions_mid"]) == [
        (385, "VISp", 80, 1, 1 / 80),
        (1009, "fiber tracts", 80, 0, 0.0),
        ("", "unassigned", 32, 0, 0.0),
    ]
    assert summary(res["regions_coarse"]) == [
        (315, "Isocortex", 80, 1, 1 / 80),
        (1009, "fiber tracts", 80, 0, 0.0),
        ("", "unassigned", 32, 0, 0.0),
    ]


def test_per_slice_dots_are_split_by_section_and_written_to_subfolders(tmp_path):
    project, pdir, atlas = _make_project(tmp_path)
    first, second = (section.image_key for section in project.sections)
    points = [
        AnnotationPoint(2.0, 2.0, first),
        AnnotationPoint(3.0, 3.0, second),
        AnnotationPoint(4.0, 4.0, second),
    ]
    save_annotations(pdir, [PointSeries(title="cells", points=points)])
    out = tmp_path / "exports"

    pooled = quantify_dots(project, "cells", project_dir=pdir, atlas=atlas)
    per = quantify_dots(
        project,
        "cells",
        project_dir=pdir,
        atlas=atlas,
        options=QuantifyOptions(per_slice=True, out_dir=out),
    )

    assert len(pooled["dots"]) == 3
    assert {slug: [(d["x"], d["image"]) for d in sub["dots"]] for slug, sub in per.items()} == {
        "s1": [(2.0, "s1.tif")],
        "s2": [(3.0, "s2.tif"), (4.0, "s2.tif")],
    }
    assert {slug: sum(r["n_dots"] for r in sub["regions"]) for slug, sub in per.items()} == {
        "s1": 1,
        "s2": 2,
    }
    # One subfolder per section, next to a single export_info.json.
    (folder,) = out.iterdir()
    written = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert written == [
        "export_info.json",
        "s1/dots.csv",
        "s1/dots_regions.csv",
        "s2/dots.csv",
        "s2/dots_regions.csv",
    ]
    with open(folder / "s2" / "dots.csv", newline="", encoding="utf-8") as fh:
        assert [row["x"] for row in csv.DictReader(fh)] == ["3.0", "4.0"]


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------


def test_precondition_missing_image_aborts(tmp_path):
    project, pdir, atlas = _make_project(tmp_path, n_sections=1)
    Path(project.sections[0].original_path).unlink()
    with pytest.raises(QuantificationError, match="not reachable"):
        quantify_intensity(project, project_dir=pdir, atlas=atlas)


def test_project_without_sections_is_an_error(tmp_path):
    project, pdir, atlas = _known_project(tmp_path)
    project.sections = []
    with pytest.raises(QuantificationError, match="no sections"):
        quantify_intensity(project, project_dir=pdir, atlas=atlas)


def test_precondition_automatic_proposal_aborts(tmp_path):
    # The GUI fills unsaved sections with a series-interpolation proposal; that
    # live plane must not be quantified as if the user had aligned the section.
    project, pdir, atlas = _make_project(tmp_path, n_sections=1)
    alignment = project.sections[0].alignment
    alignment.set_auto_proposal(list(alignment.current_anchoring), source="series_interpolation")
    with pytest.raises(ExportStopped, match="no saved alignment"):
        quantify_intensity(project, project_dir=pdir, atlas=atlas)


@pytest.mark.parametrize(
    ("missing", "allowing_rules", "n_pixels"),
    [
        # Alignment only, inside the slice mask: 120 of the 192 px.
        ("control points", ExportRules(no_control_points="alignment_only"), 120),
        ("slice mask", ExportRules(no_mask="whole_image"), 192),
    ],
    ids=["no_control_points", "no_mask"],
)
def test_precondition_missing_step_aborts_unless_allowed(
    tmp_path, missing, allowing_rules, n_pixels
):
    project, pdir, atlas = _make_project(
        tmp_path,
        n_sections=1,
        with_cps=missing != "control points",
        with_mask=missing != "slice mask",
    )
    with pytest.raises(ExportStopped, match=missing):
        quantify_intensity(project, project_dir=pdir, atlas=atlas)

    res = quantify_intensity(project, project_dir=pdir, atlas=atlas, rules=allowing_rules)

    assert sum(row["n_pixels"] for row in res["regions"]) == n_pixels


def test_project_rules_apply_and_skipped_sections_are_recorded(tmp_path):
    project, pdir, atlas = _make_project(tmp_path, n_sections=2)
    project.sections[1].alignment = Alignment()  # never aligned
    project.export_rules = ExportRules(no_alignment="skip")
    out = tmp_path / "exports"

    res = quantify_intensity(
        project, project_dir=pdir, atlas=atlas, options=QuantifyOptions(out_dir=out)
    )

    assert res["regions"]
    (run_dir,) = out.iterdir()
    info = json.loads((run_dir / "export_info.json").read_text())
    assert info["exported"] == [project.sections[0].image_key]
    assert info["no_alignment"] == {"rule": "skip", "sections": [project.sections[1].image_key]}


def test_every_section_skipped_is_an_error(tmp_path):
    project, pdir, atlas = _make_project(tmp_path, n_sections=1)
    project.sections[0].alignment = Alignment()
    with pytest.raises(QuantificationError, match="Every section was skipped"):
        quantify_intensity(
            project, project_dir=pdir, atlas=atlas, rules=ExportRules(no_alignment="skip")
        )


# ---------------------------------------------------------------------------
# quant_export
# ---------------------------------------------------------------------------


def test_write_csv_columns_are_the_union_of_keys_in_first_seen_order(tmp_path):
    from verso.engine.io.quant_export import write_csv

    path = tmp_path / "t.csv"
    write_csv(path, [{"a": 1, "b": 2}, {"a": 3, "c": 4}])
    assert path.read_text(encoding="utf-8").splitlines() == ["a,b,c", "1,2,", "3,,4"]


def test_write_csv_without_records_writes_an_empty_file(tmp_path):
    from verso.engine.io.quant_export import write_csv

    path = tmp_path / "sub" / "t.csv"
    write_csv(path, [])
    assert path.read_text(encoding="utf-8") == ""


def test_slug_for_section_dedup():
    from verso.engine.io.quant_export import slug_for_section

    s1 = Section(id="a", slice_index=1, original_path="/x/slice.tif", thumbnail_path="")
    s2 = Section(id="b", slice_index=2, original_path="/y/slice.tif", thumbnail_path="")
    used: set[str] = set()
    assert slug_for_section(s1, used) == "slice"
    assert slug_for_section(s2, used) == "slice_2"  # same stem, another folder
    # One folder on Windows and macOS, so letter case does not tell them apart.
    s3 = Section(id="c", slice_index=3, original_path="/x/SLICE.tif", thumbnail_path="")
    assert slug_for_section(s3, used) == "SLICE_3"
    # The scenes of one multi-scene file are named by their scene.
    names = [
        slug_for_section(Section(f"s{i}", 1, "/x/slide07.czi", "", scene_index=i), used)
        for i in (1, 2)
    ]
    assert names == ["slide07-scene01", "slide07-scene02"]
