"""Tests for engine/io/quint_import.py — building a project from QuickNII/VisuAlign."""

import json
from pathlib import Path

import pytest
from PIL import Image

from verso.engine.io.quint_import import (
    build_quint_project,
    filenames_are_thumbnails,
    match_originals_by_similarity,
    match_registration_images,
)
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import Project

# A coronal plane as QuickNII/VisuAlign write it, and the same plane in VERSO's
# convention (Allen 25 µm: AP -> 527 - AP, DV -> 319 - DV, AP/DV vectors negated).
_FILE_PLANE = [0.0, 160.0, 319.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0]
_VERSO_PLANE = [0.0, 367.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
# A sagittal plane (u along AP, v along DV) in the file's convention.
_SAGITTAL_FILE_PLANE = [200.0, 100.0, 319.0, 0.0, 300.0, 0.0, 0.0, 0.0, -320.0]

_MARKERS = [[500.0, 240.0, 520.0, 232.0], [100.0, 640.0, 50.0, 664.0]]


def _png(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path)


def _visualign_json(
    target: str = "allen_mouse_25um", plane: list[float] = _FILE_PLANE, with_size: bool = True
) -> dict:
    """A 2-slice VisuAlign file: slice 1 has markers, slice 2 is affine-only."""
    size = {"width": 1000, "height": 800} if with_size else {}
    return {
        "name": "imported",
        "target": target,
        "slices": [
            {"filename": "IMG_0001.png", "nr": 1, **size, "anchoring": plane, "markers": _MARKERS},
            {"filename": "IMG_0002.png", "nr": 2, **size, "anchoring": plane},
        ],
    }


def _write_json(tmp_path: Path, data: dict) -> Path:
    json_path = tmp_path / "va.json"
    json_path.write_text(json.dumps(data))
    return json_path


def _images(folder: Path, size: tuple[int, int] = (1000, 800)) -> Path:
    for name in ("IMG_0001.png", "IMG_0002.png"):
        _png(folder / name, size)
    return folder


def _matched(tmp_path: Path, data: dict | None = None) -> tuple[Path, dict[int, Path]]:
    """The file and its registration images (1000 x 800), matched."""
    json_path = _write_json(tmp_path, data or _visualign_json())
    matched, unmatched = match_registration_images(json_path, _images(tmp_path / "imgs"))
    assert not unmatched
    return json_path, matched


# ---------------------------------------------------------------------------
# match_registration_images
# ---------------------------------------------------------------------------


def test_match_is_extension_and_case_tolerant_and_reports_unmatched(tmp_path: Path):
    json_path = _write_json(tmp_path, _visualign_json())
    imgs = tmp_path / "imgs"
    # JSON says IMG_0001.png; on disk it is img_0001.TIF. IMG_0002 is missing entirely.
    _png(imgs / "img_0001.TIF", (10, 8))

    matched, unmatched = match_registration_images(json_path, imgs)

    assert matched == {0: imgs / "img_0001.TIF"}
    assert unmatched == [(1, "IMG_0002.png")]


def test_match_searches_subfolders_and_strips_thumb_suffix(tmp_path: Path):
    data = _visualign_json()
    data["slices"][0]["filename"] = "thumbnails/IMG_0001-thumb.png"
    # As VisuAlign writes it on Windows: a backslash path.
    data["slices"][1]["filename"] = "thumbnails\\IMG_0002-thumb.png"
    json_path = _write_json(tmp_path, data)
    root = tmp_path / "imgs"
    _png(root / "scans" / "IMG_0001.png", (10, 8))
    _png(root / "scans" / "IMG_0002.png", (10, 8))
    _png(root / "scans" / "deeper" / "IMG_0003.png", (10, 8))

    matched, unmatched = match_registration_images(json_path, root)

    assert not unmatched
    assert matched == {0: root / "scans" / "IMG_0001.png", 1: root / "scans" / "IMG_0002.png"}

    # Only one level of subfolders is searched.
    data["slices"][0]["filename"] = "IMG_0003.png"
    _, unmatched = match_registration_images(_write_json(tmp_path, data), root)
    assert unmatched == [(0, "IMG_0003.png")]


def test_filenames_are_thumbnails_detects_quint_convention():
    assert filenames_are_thumbnails(["thumbnails/IMG_0001-thumb.png", "thumbnails/IMG_2-thumb.png"])
    assert filenames_are_thumbnails(["thumbnails\\HL_s001.jpg"])  # VisuAlign on Windows
    assert filenames_are_thumbnails(["IMG_0001-thumb.png"])  # -thumb stem, no folder
    assert not filenames_are_thumbnails(["IMG_0001.png", "IMG_0002.png"])  # bare QuickNII
    assert not filenames_are_thumbnails(["/abs/path/IMG_0001.png"])  # DeepSlice absolute
    assert not filenames_are_thumbnails([])
    # Decided by the majority: half is enough, a third is not.
    assert filenames_are_thumbnails(["a-thumb.png", "b.png"])
    assert not filenames_are_thumbnails(["a-thumb.png", "b.png", "c.png"])


# ---------------------------------------------------------------------------
# match_originals_by_similarity
# ---------------------------------------------------------------------------


def test_match_originals_by_similarity_pairs_thumbnails_to_originals():
    """Thumbnail reference names map to their most similar original, one-to-one."""
    refs = ["thumbnails/AL1A_002-thumb.png", "thumbnails/AL1A_004-thumb.png"]
    # Deliberately shuffled and differently-typed originals with matching stems.
    candidates = [Path("scans/AL1A_004.tif"), Path("scans/AL1A_002.tif")]

    assert match_originals_by_similarity(refs, candidates) == {
        0: Path("scans/AL1A_002.tif"),  # -thumb stripped, stems align
        1: Path("scans/AL1A_004.tif"),
    }


def test_match_originals_by_similarity_is_unique_and_thresholded():
    refs = ["S1-thumb.png", "S2-thumb.png", "S3-thumb.png"]
    # S3 resembles S1.tif and S2.tif, but each file goes to one section only, and
    # the remaining file shares no character with it.
    candidates = [Path("S1.tif"), Path("S2.tif"), Path("totally_unrelated_xyz.tif")]

    assert match_originals_by_similarity(refs, candidates) == {
        0: Path("S1.tif"),
        1: Path("S2.tif"),
    }


def test_match_originals_by_similarity_empty_inputs():
    assert match_originals_by_similarity([], [Path("a.tif")]) == {}
    assert match_originals_by_similarity(["a-thumb.png"], []) == {}


# ---------------------------------------------------------------------------
# build_quint_project
# ---------------------------------------------------------------------------


def test_build_reuses_registration_images_as_originals(tmp_path: Path):
    json_path, matched = _matched(tmp_path)
    project = build_quint_project(json_path, tmp_path / "proj", registration_paths=matched)

    assert project.name == "imported"
    assert project.atlas.name == "allen_mouse_25um"
    assert project.working_scale == 1.0  # 1000px <= THUMBNAIL_MAX_SIDE
    thumbnails = tmp_path / "proj" / "thumbnails"
    assert [
        (s.id, s.slice_index, Path(s.original_path), Path(s.thumbnail_path))
        for s in project.sections
    ] == [
        ("s001", 1, tmp_path / "imgs" / "IMG_0001.png", thumbnails / "IMG_0001-thumb.ome.tif"),
        ("s002", 2, tmp_path / "imgs" / "IMG_0002.png", thumbnails / "IMG_0002-thumb.ome.tif"),
    ]
    for section in project.sections:
        assert section.resolution_original_wh == (1000, 800)
        assert section.resolution_thumbnail_wh == (1000, 800)
        assert section.alignment.registered_anchoring == _VERSO_PLANE
    # Building writes nothing: the caller creates the folder and the thumbnails.
    assert not (tmp_path / "proj").exists()

    # The markers pass through unchanged (working size == registration size).
    assert project.sections[0].warp.control_points == [
        ControlPoint(src_x=500.0, src_y=240.0, dst_x=520.0, dst_y=232.0),
        ControlPoint(src_x=100.0, src_y=640.0, dst_x=50.0, dst_y=664.0),
    ]
    assert project.sections[0].warp.status == AlignmentStatus.COMPLETE
    assert project.sections[1].warp.control_points == []


@pytest.mark.parametrize("size_in_json", [True, False], ids=["json-size", "image-size"])
def test_build_separate_originals_rescales_control_points(tmp_path: Path, size_in_json: bool):
    """Markers are pixels of the registration image (1000 x 800, from the JSON or,
    when it has no width/height, from the image); VERSO's working image is 2000 x 1600."""
    json_path = _write_json(tmp_path, _visualign_json(with_size=size_in_json))
    reg_m, _ = match_registration_images(json_path, _images(tmp_path / "reg", (1000, 800)))
    orig_m, _ = match_registration_images(json_path, _images(tmp_path / "orig", (4000, 3200)))

    project = build_quint_project(
        json_path, tmp_path / "proj", registration_paths=reg_m, original_paths=orig_m
    )

    assert project.working_scale == 0.5  # 2000 / 4000
    section = project.sections[0]
    assert Path(section.original_path) == tmp_path / "orig" / "IMG_0001.png"
    assert section.resolution_original_wh == (4000, 3200)
    assert section.resolution_thumbnail_wh == (2000, 1600)
    # Working dims / registration dims = 2000 / 1000 = 2 → control points doubled.
    assert section.warp.control_points == [
        ControlPoint(src_x=1000.0, src_y=480.0, dst_x=1040.0, dst_y=464.0),
        ControlPoint(src_x=200.0, src_y=1280.0, dst_x=100.0, dst_y=1328.0),
    ]
    assert section.alignment.registered_anchoring == _VERSO_PLANE  # planes are not rescaled


def test_build_orders_sections_by_slice_number_and_renumbers_ids(tmp_path: Path):
    """The file lists nr 5 (with markers) before nr 2: each section keeps its own
    image, plane and markers, and ids follow the series."""
    data = _visualign_json()
    data["slices"][0]["nr"] = 5
    json_path, matched = _matched(tmp_path, data)

    project = build_quint_project(json_path, tmp_path / "proj", registration_paths=matched)

    assert [
        (s.id, s.slice_index, Path(s.original_path).name, len(s.warp.control_points))
        for s in project.sections
    ] == [
        ("s001", 2, "IMG_0002.png", 0),
        ("s002", 5, "IMG_0001.png", 2),
    ]


def test_build_needs_an_image_for_every_slice(tmp_path: Path):
    json_path, matched = _matched(tmp_path)
    del matched[1]
    with pytest.raises(
        ValueError, match=r"No image resolved for section index 1 \('IMG_0002\.png'\)"
    ):
        build_quint_project(json_path, tmp_path / "proj", registration_paths=matched)


def test_build_resolves_cutlas_target(tmp_path: Path):
    """A real VisuAlign file names the atlas by its .cutlas bundle."""
    json_path, matched = _matched(
        tmp_path, _visualign_json(target="ABA_Mouse_CCFv3_2017_25um.cutlas")
    )

    project = build_quint_project(json_path, tmp_path / "proj", registration_paths=matched)

    assert project.atlas.name == "allen_mouse_25um"
    first = project.sections[0].alignment
    assert first.status == AlignmentStatus.COMPLETE
    assert first.registered_anchoring == _VERSO_PLANE  # converted from the file's convention


def test_build_sets_and_overrides_interpolation_axis(tmp_path: Path):
    """The imported project carries a slicing axis: inferred by default, overridable."""
    json_path, matched = _matched(tmp_path, _visualign_json(plane=_SAGITTAL_FILE_PLANE))

    inferred = build_quint_project(json_path, tmp_path / "p1", registration_paths=matched)
    assert inferred.interpolation_axis == "ML"  # from the planes: sagittal

    forced = build_quint_project(
        json_path, tmp_path / "p2", registration_paths=matched, interpolation_axis="DV"
    )
    assert forced.interpolation_axis == "DV"

    # An unknown override is ignored, keeping the inferred axis.
    ignored = build_quint_project(
        json_path, tmp_path / "p3", registration_paths=matched, interpolation_axis="nonsense"
    )
    assert ignored.interpolation_axis == "ML"


def test_build_saves_and_reloads(tmp_path: Path):
    json_path, matched = _matched(tmp_path)
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    project = build_quint_project(json_path, proj_dir, registration_paths=matched)

    out = proj_dir / "p_verso.json"
    project.save(out)

    assert Project.load(out) == project
    saved_section = json.loads(out.read_text(encoding="utf-8"))["sections"][0]
    assert saved_section["alignment"] == {"status": "complete", "anchoring": _VERSO_PLANE}
    assert saved_section["warp"]["control_points"][0] == {
        "src_x": 500.0,
        "src_y": 240.0,
        "dst_x": 520.0,
        "dst_y": 232.0,
    }
