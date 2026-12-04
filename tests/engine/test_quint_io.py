"""Tests for engine/io/quint_io.py — QuickNII / VisuAlign I/O."""

import json
from pathlib import Path

import numpy as np
import pytest

from verso.engine.constants import UnsupportedAtlasError
from verso.engine.io.quint_io import (
    _control_points_to_markers,
    _markers_to_control_points,
    _to_quicknii_convention,
    document_atlas,
    load_deepslice,
    load_quicknii,
    load_visualign,
    parse_quicknii_xml,
    read_quint_document,
    save_quicknii,
    save_quicknii_xml,
    save_visualign,
    visualign_unsupported_reason,
)
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, Preprocessing, Project, Section

# Native QuickNII/VisuAlign format uses "slices" key.
# Anchoring values here are in QuickNII convention (component 1 = AP, 0 = posterior).
QUICKNII_JSON = {
    "name": "test_dataset",
    "target": "allen_mouse_25um",
    "slices": [
        {
            "filename": "IMG_0001.png",
            "nr": 1,
            "width": 1000,
            "height": 800,
            "anchoring": [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
        },
        {
            "filename": "IMG_0002.png",
            "nr": 2,
            "width": 1000,
            "height": 800,
            "anchoring": [0.0, 160.0, 250.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
        },
    ],
}

# Anchoring after load (converted from QuickNII → BrainGlobe by _to_quicknii_convention):
#   _to_quicknii_convention([0,160,228,456,0,0,0,320,0], (528,320,456))
#   origin flips about N-1 (array reversal): 527-160, 319-228
#   = [0, 367, 91, 456, -0, -0, 0, -320, -0]
_LOADED_ANCHORING_0 = [0.0, 367.0, 91.0, 456.0, 0.0, 0.0, 0.0, -320.0, 0.0]
_LOADED_ANCHORING_1 = [0.0, 367.0, 69.0, 456.0, 0.0, 0.0, 0.0, -320.0, 0.0]

# VisuAlign native marker format: [src_x_px, src_y_px, dst_x_px, dst_y_px]
VISUALIGN_JSON = {
    **QUICKNII_JSON,
    "slices": [
        {
            **QUICKNII_JSON["slices"][0],
            "markers": [
                [500.0, 240.0, 520.0, 232.0],
                [100.0, 640.0, 50.0, 664.0],
            ],
        },
        QUICKNII_JSON["slices"][1],
    ],
}


# ---------------------------------------------------------------------------
# Marker ↔ ControlPoint conversion
# ---------------------------------------------------------------------------


def test_markers_to_control_points_pixel_array():
    """Native VisuAlign format: pixel-coordinate arrays stored as-is."""
    markers = [[500.0, 200.0, 600.0, 180.0]]
    cps = _markers_to_control_points(markers, width=1000, height=800)

    assert len(cps) == 1
    cp = cps[0]
    assert abs(cp.src_x - 500.0) < 1e-6
    assert abs(cp.src_y - 200.0) < 1e-6
    assert abs(cp.dst_x - 600.0) < 1e-6
    assert abs(cp.dst_y - 180.0) < 1e-6


def test_markers_to_control_points_legacy_dict():
    """Backward-compat: legacy VERSO dict format {x, y, dx, dy}."""
    markers = [{"x": 0.5, "y": 0.25, "dx": 0.1, "dy": -0.05}]
    cps = _markers_to_control_points(markers, width=1, height=1)

    assert len(cps) == 1
    cp = cps[0]
    assert abs(cp.src_x - 0.5) < 1e-6
    assert abs(cp.src_y - 0.25) < 1e-6
    assert abs(cp.dst_x - 0.6) < 1e-6
    assert abs(cp.dst_y - 0.20) < 1e-6


def test_control_points_to_markers():
    """Output should be pixel-coordinate arrays matching VisuAlign native format."""
    cps = [ControlPoint(src_x=500.0, src_y=200.0, dst_x=600.0, dst_y=160.0)]
    markers = _control_points_to_markers(cps)

    assert len(markers) == 1
    m = markers[0]
    assert isinstance(m, list)
    assert abs(m[0] - 500.0) < 1e-3
    assert abs(m[1] - 200.0) < 1e-3
    assert abs(m[2] - 600.0) < 1e-3
    assert abs(m[3] - 160.0) < 1e-3


def test_marker_control_point_round_trip():
    """Pixel-array markers survive a load → save round-trip with no precision loss."""
    W, H = 1000, 800
    original = [
        [300.0, 480.0, 350.0, 464.0],
        [800.0, 80.0, 770.0, 136.0],
    ]
    cps = _markers_to_control_points(original, width=W, height=H)
    restored = _control_points_to_markers(cps)

    for orig, res in zip(original, restored, strict=True):
        for i in range(4):
            assert abs(orig[i] - res[i]) < 1e-3, f"component {i} mismatch"


# ---------------------------------------------------------------------------
# load_quicknii
# ---------------------------------------------------------------------------


def test_load_quicknii_section_count(tmp_path: Path):
    p = tmp_path / "qn.json"
    p.write_text(json.dumps(QUICKNII_JSON))

    project = load_quicknii(p)
    assert len(project.sections) == 2


def test_load_quicknii_anchoring(tmp_path: Path):
    """Loaded anchoring must be converted from QuickNII to BrainGlobe convention."""
    p = tmp_path / "qn.json"
    p.write_text(json.dumps(QUICKNII_JSON))

    project = load_quicknii(p)
    assert project.sections[0].alignment.current_anchoring == _LOADED_ANCHORING_0


def test_load_quicknii_atlas_name(tmp_path: Path):
    p = tmp_path / "qn.json"
    p.write_text(json.dumps(QUICKNII_JSON))

    project = load_quicknii(p)
    assert project.atlas.name == "allen_mouse_25um"


QUICKNII_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<series name="AL1A" target="ABA_Mouse_CCFv3_2017_25um.cutlas" '
    'target-resolution="456 528 320">\n'
    '    <slice filename="thumbnails/IMG_0001-thumb.png" nr="1" width="1000" height="800" '
    'anchoring="ox=0&amp;oy=160&amp;oz=228&amp;ux=456&amp;uy=0&amp;uz=0&amp;'
    'vx=0&amp;vy=0&amp;vz=320"/>\n'
    '    <slice filename="thumbnails/IMG_0002-thumb.png" nr="2" width="1000" height="800"/>\n'
    "</series>\n"
)


def test_parse_quicknii_xml(tmp_path: Path):
    p = tmp_path / "qn.xml"
    p.write_text(QUICKNII_XML)

    doc = parse_quicknii_xml(p)

    assert doc["name"] == "AL1A"
    assert doc["target"] == "ABA_Mouse_CCFv3_2017_25um.cutlas"
    assert len(doc["slices"]) == 2
    s0 = doc["slices"][0]
    assert s0["filename"] == "thumbnails/IMG_0001-thumb.png"
    assert (s0["nr"], s0["width"], s0["height"]) == (1, 1000, 800)
    assert s0["anchoring"] == [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
    assert "anchoring" not in doc["slices"][1]  # bare <slice> = unaligned


def test_read_quint_document_dispatches_on_extension(tmp_path: Path):
    xml = tmp_path / "a.xml"
    xml.write_text(QUICKNII_XML)
    js = tmp_path / "b.json"
    js.write_text(json.dumps(QUICKNII_JSON))

    assert len(read_quint_document(xml)["slices"]) == 2
    assert len(read_quint_document(js)["slices"]) == 2


def test_load_quicknii_from_xml(tmp_path: Path):
    p = tmp_path / "qn.xml"
    p.write_text(QUICKNII_XML)

    project = load_quicknii(p)

    assert project.atlas.name == "allen_mouse_25um"  # .cutlas target resolved
    assert project.interpolation_axis == "AP"  # coronal geometry (u=LR, v=DV)
    s0, s1 = project.sections
    assert s0.alignment.status == AlignmentStatus.COMPLETE
    assert any(s0.alignment.current_anchoring)  # convention conversion ran
    assert s1.alignment.status == AlignmentStatus.NOT_STARTED  # no anchoring attr


def _oriented_json(anchoring: list[float]) -> dict:
    return {
        "name": "s",
        "target": "allen_mouse_25um",
        "slices": [
            {"filename": "a.png", "nr": 1, "width": 1000, "height": 800, "anchoring": anchoring},
            {"filename": "b.png", "nr": 2, "width": 1000, "height": 800, "anchoring": anchoring},
        ],
    }


def test_load_infers_slicing_orientation(tmp_path: Path):
    """QuickNII/VisuAlign do not store the plane; it is recovered from anchoring."""
    # Coronal: u along LR, v along DV → interpolation axis AP.
    coronal = _oriented_json([0.0, 100.0, 100.0, 400.0, 0.0, 0.0, 0.0, 0.0, 300.0])
    p = tmp_path / "cor.json"
    p.write_text(json.dumps(coronal))
    assert load_quicknii(p).interpolation_axis == "AP"

    # Sagittal: u along AP, v along DV → interpolation axis ML.
    sagittal = _oriented_json([0.0, 100.0, 100.0, 0.0, 300.0, 0.0, 0.0, 0.0, 300.0])
    p = tmp_path / "sag.json"
    p.write_text(json.dumps(sagittal))
    assert load_visualign(p).interpolation_axis == "ML"


def test_load_deepslice_marks_suggestions_in_progress(tmp_path: Path):
    data = {
        **QUICKNII_JSON,
        "slices": [
            {**QUICKNII_JSON["slices"][0], "confidence": 0.91},
            QUICKNII_JSON["slices"][1],
        ],
    }
    p = tmp_path / "ds.json"
    p.write_text(json.dumps(data))

    project = load_deepslice(p)
    s0 = project.sections[0]

    assert s0.alignment.status == AlignmentStatus.IN_PROGRESS
    assert s0.alignment.source == "deepslice"
    # A suggestion is a proposal, not a saved plane: nothing is persisted.
    assert s0.alignment.stored_anchoring is None
    assert not s0.alignment.is_registered
    assert s0.alignment.has_current_anchoring


# ---------------------------------------------------------------------------
# load_visualign
# ---------------------------------------------------------------------------


def test_json_written_by_quicknii_or_visualign_on_windows_loads(tmp_path: Path):
    """They write Windows paths unescaped, which is not valid JSON.

    A strict parser refuses backslash-H and reads backslash-t as a tab; VERSO
    takes both as path separators. Properly escaped JSON still reads the same.
    """
    backslash = chr(92)
    names = [
        f"thumbnails{backslash}HL_s001.jpg",  # invalid escape
        f"thumbnails{backslash}thumb_s002.jpg",  # would be a tab
        f"thumbnails{backslash}new_s003.jpg",  # would be a newline
    ]
    slices = ",\n".join(
        f'{{"filename":"{name}","nr":{i + 1},"width":10,"height":8}}'
        for i, name in enumerate(names)
    )
    native = (
        '{"name":"n","target":"ABA_Mouse_CCFv3_2017_25um.cutlas",'
        f'"target-resolution":[456.0, 528.0, 320.0],"slices":[\n{slices}]}}'
    )
    path = tmp_path / "native.json"
    path.write_text(native, encoding="utf-8")

    assert [s.original_path for s in load_visualign(path).sections] == names

    # Valid JSON is left alone: doubled backslashes, an escaped quote, \u escapes.
    valid = tmp_path / "valid.json"
    valid_names = [*names, 'odd"name.png', "caf\u00e9.png"]
    valid.write_text(
        json.dumps({"name": "n", "slices": [{"filename": n, "nr": 1} for n in valid_names]}),
        encoding="utf-8",
    )
    assert [s.original_path for s in load_quicknii(valid).sections] == valid_names


def test_load_visualign_control_points(tmp_path: Path):
    p = tmp_path / "va.json"
    p.write_text(json.dumps(VISUALIGN_JSON))

    project = load_visualign(p)
    s0 = project.sections[0]

    assert len(s0.warp.control_points) == 2
    assert s0.warp.status == AlignmentStatus.COMPLETE


def test_load_visualign_section_without_markers(tmp_path: Path):
    p = tmp_path / "va.json"
    p.write_text(json.dumps(VISUALIGN_JSON))

    project = load_visualign(p)
    s1 = project.sections[1]

    assert s1.warp.control_points == []


def test_load_visualign_marker_values(tmp_path: Path):
    """Pixel-array markers are stored as-is (working-resolution pixels) on load."""
    p = tmp_path / "va.json"
    p.write_text(json.dumps(VISUALIGN_JSON))

    project = load_visualign(p)
    s0 = project.sections[0]
    cp0 = s0.warp.control_points[0]

    # First marker: [500, 240, 520, 232] — stored directly as pixels
    assert abs(cp0.src_x - 500.0) < 1e-5
    assert abs(cp0.src_y - 240.0) < 1e-5
    assert abs(cp0.dst_x - 520.0) < 1e-5
    assert abs(cp0.dst_y - 232.0) < 1e-5


# ---------------------------------------------------------------------------
# save_quicknii / load_quicknii round-trip
# ---------------------------------------------------------------------------


def test_quicknii_save_load_round_trip(tmp_path: Path):
    src = tmp_path / "qn.json"
    src.write_text(json.dumps(QUICKNII_JSON))
    project = load_quicknii(src)

    dst = tmp_path / "qn_out.json"
    save_quicknii(project, dst)

    reloaded = load_quicknii(dst)
    assert len(reloaded.sections) == len(project.sections)
    for orig, rel in zip(project.sections, reloaded.sections, strict=True):
        # Both loaded in BrainGlobe convention — must be identical
        for a, b in zip(
            orig.alignment.current_anchoring, rel.alignment.current_anchoring, strict=True
        ):
            assert abs(a - b) < 1e-3
        assert rel.slice_index == orig.slice_index


def test_save_quicknii_uses_registration_thumbnail_dimensions(tmp_path: Path):
    from PIL import Image

    original = tmp_path / "original.png"
    thumbnail = tmp_path / "thumbnail.png"
    Image.new("RGB", (1000, 800)).save(original)
    Image.new("RGB", (200, 160)).save(thumbnail)

    project = Project(
        name="scale_test",
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[
            Section(
                id="s001",
                slice_index=1,
                original_path=str(original),
                thumbnail_path=str(thumbnail),
                resolution_thumbnail_wh=(200, 160),
            )
        ],
        working_scale=0.2,
    )

    dst = tmp_path / "qn_out.json"
    save_quicknii(project, dst)

    data = json.loads(dst.read_text())
    assert data["slices"][0]["width"] == 200
    assert data["slices"][0]["height"] == 160
    # Filename is derived from original_path stem + -thumb.png
    assert data["slices"][0]["filename"] == "thumbnails/original-thumb.png"


def test_save_quicknii_writes_relative_thumbnail_path(tmp_path: Path):
    from PIL import Image

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    original = raw_dir / "section.tif"
    thumbnail = tmp_path / "section-thumb.png"
    Image.new("RGB", (1000, 800)).save(original)
    Image.new("RGB", (200, 160)).save(thumbnail)

    project = Project(
        name="path_test",
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[
            Section(
                id="s001",
                slice_index=1,
                original_path=str(original),
                thumbnail_path=str(thumbnail),
            )
        ],
        working_scale=0.2,
    )

    dst = tmp_path / "quicknii.json"
    save_quicknii(project, dst)

    data = json.loads(dst.read_text())
    # Filename is always thumbnails/{stem}-thumb.png relative to export dir
    assert data["slices"][0]["filename"] == "thumbnails/section-thumb.png"


def test_save_quicknii_xml_converts_with_the_registry_shape(tmp_path: Path):
    """The XML writer takes the shape from the atlas registry, as the JSON writers do.

    So the anchoring is always converted to the QuickNII convention and
    ``target-resolution`` is always written, from a script as from the GUI (#79).
    """
    project = Project(
        name="xmltest",
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[
            Section(
                id="s001",
                slice_index=1,
                original_path="a.tif",
                thumbnail_path="",
                alignment=Alignment.from_plane([10.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            )
        ],
    )

    path = tmp_path / "out.xml"
    save_quicknii_xml(project, path)

    text = path.read_text(encoding="utf-8")
    # Voxel counts as LR AP DV, the order QuickNII itself writes.
    assert "target-resolution='456 528 320'" in text
    # QuickNII convention applied: AP flips (527 - 100 = 427), DV flips (319 - 40 = 279).
    assert "oy=427" in text
    assert "oz=279" in text


# ---------------------------------------------------------------------------
# document_atlas / VisuAlign capability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({"target": "allen_mouse_10um"}, "allen_mouse_10um"),
        ({"target": "ABA_Mouse_CCFv3_2017_50um.cutlas"}, "allen_mouse_50um"),
        ({}, "allen_mouse_25um"),
        ({"target": None}, "allen_mouse_25um"),
        ({"target": ""}, "allen_mouse_25um"),
    ],
)
def test_document_atlas(document, expected):
    assert document_atlas(document).name == expected


def test_document_atlas_refuses_other_atlases():
    with pytest.raises(UnsupportedAtlasError, match="WHS_Rat_v4_39um"):
        document_atlas({"target": "WHS_Rat_v4_39um.cutlas"})


def test_load_quicknii_refuses_an_unsupported_target(tmp_path: Path):
    p = tmp_path / "qn.json"
    p.write_text(json.dumps({**QUICKNII_JSON, "target": "kim_mouse_25um"}))
    with pytest.raises(UnsupportedAtlasError):
        load_quicknii(p)


def test_xml_without_target_loads_as_default_atlas_and_converts(tmp_path: Path):
    p = tmp_path / "qn.xml"
    p.write_text(QUICKNII_XML.replace(' target="ABA_Mouse_CCFv3_2017_25um.cutlas"', ""))

    project = load_quicknii(p)

    assert project.atlas.name == "allen_mouse_25um"
    in_file = [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]  # QUICKNII_XML slice 1
    converted = _to_quicknii_convention(in_file, (528, 320, 456))
    assert project.sections[0].alignment.current_anchoring == pytest.approx(converted)


def test_save_visualign_refuses_an_atlas_visualign_lacks(
    tmp_path: Path, atlas_without_capabilities
):
    project = Project(name="p", atlas=AtlasRef(name=atlas_without_capabilities.name))
    path = tmp_path / "va.json"
    assert visualign_unsupported_reason(project.atlas.name) is not None
    with pytest.raises(ValueError, match="VisuAlign has no atlas"):
        save_visualign(project, path)
    assert not path.exists()


def test_quicknii_export_convention_flips_ap_and_dv_axes():
    anchoring = [
        10.0,
        100.0,
        40.0,
        20.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
    ]

    converted = _to_quicknii_convention(anchoring, atlas_shape=(528, 320, 456))

    # Origin flips about N-1 (527 - 100 = 427, 319 - 40 = 279); vectors negate.
    assert converted == [
        10.0,
        427.0,
        279.0,
        20.0,
        -3.0,
        -4.0,
        5.0,
        -6.0,
        -7.0,
    ]
    assert _to_quicknii_convention(converted, atlas_shape=(528, 320, 456)) == anchoring


def test_sagittal_export_independent_of_slicing_direction(tmp_path: Path):
    """Issue #16 regression: a stored section's exported QuickNII/VisuAlign
    coordinates depend only on its stored anchoring, never on the project's
    slicing axis or proposal direction. The slicing axis only affects *proposals*
    for un-aligned sections, which are never written. The LR component (0) is
    exported unflipped (the asymmetric ML axis is preserved); only AP/DV flip.
    """
    stored = [200.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    def build(axis_name: str) -> Project:
        return Project(
            name="sag",
            atlas=AtlasRef(name="allen_mouse_25um"),
            interpolation_axis=axis_name,
            sections=[
                Section(
                    id="s001",
                    slice_index=1,
                    original_path="a.tif",
                    thumbnail_path="",
                    alignment=Alignment.from_plane(list(stored)),
                )
            ],
        )

    for save_fn, suffix in ((save_quicknii, "json"), (save_visualign, "va.json")):
        sag = tmp_path / f"sagittal.{suffix}"
        cor = tmp_path / f"coronal.{suffix}"
        save_fn(build("ML"), sag)
        save_fn(build("AP"), cor)
        # Same stored alignment + same atlas → byte-identical export regardless
        # of slicing direction.
        assert sag.read_text(encoding="utf-8") == cor.read_text(encoding="utf-8")

        exported = json.loads(sag.read_text(encoding="utf-8"))["slices"][0]["anchoring"]
        assert exported[0] == 200.0  # LR preserved (no ML flip)
        assert exported[1] == 527.0 - 100.0  # AP flips about N-1
        assert exported[2] == 319.0 - 40.0  # DV flips about N-1


# ---------------------------------------------------------------------------
# save_visualign / load_visualign round-trip
# ---------------------------------------------------------------------------


def test_visualign_save_load_round_trip(tmp_path: Path):
    src = tmp_path / "va.json"
    src.write_text(json.dumps(VISUALIGN_JSON))

    project = load_visualign(src)

    dst = tmp_path / "va_out.json"
    save_visualign(project, dst)

    reloaded = load_visualign(dst)

    for orig, rel in zip(project.sections, reloaded.sections, strict=True):
        assert len(rel.warp.control_points) == len(orig.warp.control_points)
        for cp_orig, cp_rel in zip(orig.warp.control_points, rel.warp.control_points, strict=True):
            assert abs(cp_orig.src_x - cp_rel.src_x) < 1e-4
            assert abs(cp_orig.src_y - cp_rel.src_y) < 1e-4
            assert abs(cp_orig.dst_x - cp_rel.dst_x) < 1e-4
            assert abs(cp_orig.dst_y - cp_rel.dst_y) < 1e-4


# --- QuickNII/VisuAlign PNGs (issue #74) ------------------------------------


def _png_project(tmp_path: Path, flip_h: bool):

    section = Section(
        id="s",
        slice_index=1,
        original_path=str(tmp_path / "slice.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "slice.ome.tif"),
        preprocessing=Preprocessing(flip_horizontal=flip_h),
    )
    atlas = AtlasRef(name="allen_mouse_25um")
    return Project(name="p", atlas=atlas, sections=[section], working_scale=1.0)


def test_write_section_pngs_flips_and_overwrites(monkeypatch, tmp_path: Path):
    from PIL import Image

    from verso.engine.io import image_io
    from verso.engine.io.quint_io import export_image_filename, write_section_pngs

    image = np.zeros((3, 5), dtype=np.uint8)
    image[1, 0] = 255  # left edge on disk
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: image)
    out = tmp_path / "export"

    project = _png_project(tmp_path, flip_h=False)
    write_section_pngs(project, out)
    png = out / export_image_filename(project.sections[0])
    assert np.asarray(Image.open(png))[1, 0, 0] == 255

    # Flip, export again into the same folder: the stale PNG is replaced.
    project.sections[0].preprocessing.flip_horizontal = True
    write_section_pngs(project, out)
    rgb = np.asarray(Image.open(png))
    assert rgb[1, 4, 0] == 255
    assert rgb[1, 0, 0] == 0


# --- Per-scene PNG names (issue #80) ----------------------------------------


def test_quint_export_writes_one_png_per_scene(monkeypatch, tmp_path: Path):
    """Two scenes of one CZI get their own PNG, and every writer points at it.

    All scenes used to share ``thumbnails/{stem}-thumb.png``, so the last scene
    overwrote the others and every entry showed its pixels.
    """
    from PIL import Image

    from verso.engine.io import image_io
    from verso.engine.io.quint_import import match_registration_images
    from verso.engine.io.quint_io import write_section_pngs

    czi = str(tmp_path / "slide07.czi")
    sections = [
        Section("s001", 1, czi, "", scene_index=0, resolution_thumbnail_wh=(5, 3)),
        Section("s002", 2, czi, "", scene_index=1, resolution_thumbnail_wh=(5, 3)),
    ]
    project = Project(name="p", atlas=AtlasRef(name="allen_mouse_25um"), sections=sections)
    pixel = {0: 60, 1: 200}
    monkeypatch.setattr(
        image_io,
        "ensure_working_copy",
        lambda section, scale: np.full((3, 5), pixel[section.scene_index], dtype=np.uint8),
    )
    out = tmp_path / "export"
    write_section_pngs(project, out)
    save_quicknii(project, out / "quicknii.json")
    save_visualign(project, out / "visualign.json")
    save_quicknii_xml(project, out / "quicknii.xml")

    expected = ["thumbnails/slide07-thumb.png", "thumbnails/slide07-scene01-thumb.png"]
    for document in ("quicknii.json", "visualign.json", "quicknii.xml"):
        slices = read_quint_document(out / document)["slices"]
        assert [s["filename"] for s in slices] == expected
    for name, value in zip(expected, (60, 200), strict=True):
        assert np.asarray(Image.open(out / name))[0, 0, 0] == value

    # Re-importing the export resolves each entry to its own PNG.
    matched, unmatched = match_registration_images(out / "quicknii.json", out)
    assert unmatched == []
    assert [matched[i].name for i in (0, 1)] == [Path(n).name for n in expected]


def test_export_image_filename_keeps_dotted_names_apart():
    from verso.engine.io.quint_io import export_image_filename

    names = [
        export_image_filename(Section("a", 1, f"/raw/brain1.{s}.tif", "")) for s in ("s001", "s002")
    ]
    assert names == ["thumbnails/brain1.s001-thumb.png", "thumbnails/brain1.s002-thumb.png"]


def test_ome_tiff_export_name_matches_its_original():
    """``X.ome.tif`` exports as ``X.ome-thumb.png``, which re-import pairs with
    ``X.ome.tif`` rather than a plain ``X.tif`` next to it."""
    from verso.engine.io.quint_import import match_originals_by_similarity
    from verso.engine.io.quint_io import export_image_filename

    name = export_image_filename(Section("a", 1, "/raw/X.ome.tif", ""))
    assert name == "thumbnails/X.ome-thumb.png"
    candidates = [Path("/raw/X.tif"), Path("/raw/X.ome.tif")]
    assert match_originals_by_similarity([name], candidates) == {0: Path("/raw/X.ome.tif")}
