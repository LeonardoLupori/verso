"""Tests for engine/io/quint_io.py — QuickNII / VisuAlign I/O.

Expected anchorings are written out by hand in both conventions. For the Allen
25 µm atlas (AP 528, DV 320 voxels) the conversion is, either way:
``oy -> 527 - oy``, ``oz -> 319 - oz``, and the AP/DV components of ``u`` and
``v`` change sign.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fakes import make_section
from verso.engine.constants import UnsupportedAtlasError
from verso.engine.io import image_io
from verso.engine.io.quint_import import match_originals_by_similarity, match_registration_images
from verso.engine.io.quint_io import (
    _control_points_to_markers,
    _markers_to_control_points,
    _to_quicknii_convention,
    document_atlas,
    export_image_filename,
    load_deepslice,
    load_quicknii,
    load_visualign,
    parse_quicknii_xml,
    read_quint_document,
    save_quicknii,
    save_quicknii_xml,
    save_visualign,
    visualign_unsupported_reason,
    write_section_pngs,
)
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, ChannelSpec, Project, Section

# Two coronal slices as QuickNII writes them (its convention: y = AP with 0 at
# the back, z = DV with 0 at the bottom, so a coronal plane has v pointing down
# as -z). "slices" is the native key.
QUICKNII_JSON = {
    "name": "test_dataset",
    "target": "allen_mouse_25um",
    "slices": [
        {
            "filename": "IMG_0001.png",
            "nr": 1,
            "width": 1000,
            "height": 800,
            "anchoring": [0.0, 160.0, 319.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0],
        },
        {
            "filename": "IMG_0002.png",
            "nr": 2,
            "width": 1000,
            "height": 800,
            "anchoring": [0.0, 140.0, 300.0, 456.0, 20.0, 0.0, 0.0, 0.0, -320.0],
        },
    ],
}

# The same planes in VERSO's (BrainGlobe) convention.
_LOADED_ANCHORING_0 = [0.0, 367.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
_LOADED_ANCHORING_1 = [0.0, 387.0, 19.0, 456.0, -20.0, 0.0, 0.0, 0.0, 320.0]

# VisuAlign marker: [atlas_x_px, atlas_y_px, section_x_px, section_y_px]
_MARKERS = [[500.0, 240.0, 520.0, 232.0], [100.0, 640.0, 50.0, 664.0]]
VISUALIGN_JSON = {
    **QUICKNII_JSON,
    "target": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "target-resolution": [456.0, 528.0, 320.0],
    "slices": [{**QUICKNII_JSON["slices"][0], "markers": _MARKERS}, QUICKNII_JSON["slices"][1]],
}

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
# The XML slice's plane in VERSO's convention.
_LOADED_XML_ANCHORING = [0.0, 367.0, 91.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0]


def _write(tmp_path: Path, name: str, content: dict | str) -> Path:
    path = tmp_path / name
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Marker ↔ ControlPoint conversion
# ---------------------------------------------------------------------------


def test_markers_to_control_points_pixel_array():
    """Native VisuAlign format: pixel coordinates, taken as they are."""
    cps = _markers_to_control_points([[500.0, 200.0, 600.0, 180.0]], width=1000, height=800)
    assert cps == [ControlPoint(src_x=500.0, src_y=200.0, dst_x=600.0, dst_y=180.0)]


def test_markers_to_control_points_legacy_dict():
    """Old VERSO exports: normalised {x, y, dx, dy}, scaled by the image size."""
    markers = [{"x": 0.5, "y": 0.25, "dx": 0.1, "dy": -0.05}]
    (cp,) = _markers_to_control_points(markers, width=1000, height=800)
    # src = (0.5 * 1000, 0.25 * 800); dst = ((0.5 + 0.1) * 1000, (0.25 - 0.05) * 800)
    assert (cp.src_x, cp.src_y) == pytest.approx((500.0, 200.0))
    assert (cp.dst_x, cp.dst_y) == pytest.approx((600.0, 160.0))


def test_control_points_to_markers():
    """Pixel-coordinate arrays [src_x, src_y, dst_x, dst_y], rounded to 6 decimals."""
    cps = [
        ControlPoint(src_x=500.0, src_y=200.0, dst_x=600.0, dst_y=160.0),
        ControlPoint(src_x=1.23456789, src_y=2.0, dst_x=3.0, dst_y=4.00000049, auto=True),
    ]
    assert _control_points_to_markers(cps) == [
        [500.0, 200.0, 600.0, 160.0],
        [1.234568, 2.0, 3.0, 4.0],
    ]


# ---------------------------------------------------------------------------
# load_quicknii
# ---------------------------------------------------------------------------


def test_load_quicknii(tmp_path: Path):
    """Each slice becomes a section with a saved plane in VERSO's convention."""
    project = load_quicknii(_write(tmp_path, "qn.json", QUICKNII_JSON))

    assert project.name == "test_dataset"
    assert project.atlas.name == "allen_mouse_25um"
    assert project.interpolation_axis == "AP"
    assert [(s.id, s.slice_index, s.original_path) for s in project.sections] == [
        ("s001", 1, "IMG_0001.png"),
        ("s002", 2, "IMG_0002.png"),
    ]
    s0, s1 = project.sections
    assert s0.alignment.registered_anchoring == _LOADED_ANCHORING_0
    assert s1.alignment.registered_anchoring == _LOADED_ANCHORING_1
    assert s0.alignment.current_anchoring == _LOADED_ANCHORING_0
    assert s0.warp.control_points == []  # QuickNII has no markers


def test_parse_quicknii_xml(tmp_path: Path):
    doc = parse_quicknii_xml(_write(tmp_path, "qn.xml", QUICKNII_XML))

    assert doc["name"] == "AL1A"
    assert doc["target"] == "ABA_Mouse_CCFv3_2017_25um.cutlas"
    assert doc["slices"] == [
        {
            "filename": "thumbnails/IMG_0001-thumb.png",
            "nr": 1,
            "width": 1000,
            "height": 800,
            "anchoring": [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0],
        },
        # bare <slice> = unaligned: no anchoring key
        {"filename": "thumbnails/IMG_0002-thumb.png", "nr": 2, "width": 1000, "height": 800},
    ]


def test_parse_quicknii_xml_reads_missing_or_broken_anchoring_components_as_zero(tmp_path: Path):
    xml = (
        '<series name="x"><slice filename="a.png" nr="1" width="10" height="8" '
        'anchoring="ox=1.5&amp;oy=abc&amp;ux=4&amp;vz=-3&amp;junk=9"/></series>'
    )
    doc = parse_quicknii_xml(_write(tmp_path, "partial.xml", xml))
    assert doc["slices"][0]["anchoring"] == [1.5, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, -3.0]
    assert doc["target"] == ""


def test_read_quint_document_dispatches_on_extension(tmp_path: Path):
    assert read_quint_document(_write(tmp_path, "a.xml", QUICKNII_XML))["name"] == "AL1A"
    assert read_quint_document(_write(tmp_path, "b.XML", QUICKNII_XML))["name"] == "AL1A"
    assert read_quint_document(_write(tmp_path, "c.json", QUICKNII_JSON)) == QUICKNII_JSON


def test_load_quicknii_from_xml(tmp_path: Path):
    project = load_quicknii(_write(tmp_path, "qn.xml", QUICKNII_XML))

    assert project.name == "AL1A"
    assert project.atlas.name == "allen_mouse_25um"  # .cutlas target resolved
    assert project.interpolation_axis == "AP"  # coronal geometry (u=LR, v=DV)
    s0, s1 = project.sections
    assert s0.alignment.status == AlignmentStatus.COMPLETE
    assert s0.alignment.registered_anchoring == _LOADED_XML_ANCHORING
    assert s1.alignment.status == AlignmentStatus.NOT_STARTED  # no anchoring attribute
    assert not s1.alignment.has_current_anchoring


def test_xml_without_target_loads_as_default_atlas_and_converts(tmp_path: Path):
    xml = QUICKNII_XML.replace(' target="ABA_Mouse_CCFv3_2017_25um.cutlas"', "")
    assert "target=" not in xml

    project = load_quicknii(_write(tmp_path, "qn.xml", xml))

    assert project.atlas.name == "allen_mouse_25um"
    assert project.sections[0].alignment.registered_anchoring == _LOADED_XML_ANCHORING


@pytest.mark.parametrize(
    ("u", "v", "axis"),
    [
        ([400.0, 0.0, 0.0], [0.0, 0.0, -300.0], "AP"),  # coronal: u along LR, v along DV
        ([0.0, 300.0, 0.0], [0.0, 0.0, -300.0], "ML"),  # sagittal: u along AP, v along DV
        ([400.0, 0.0, 0.0], [0.0, -300.0, 0.0], "DV"),  # horizontal: u along LR, v along AP
    ],
)
def test_load_infers_slicing_orientation(tmp_path: Path, u, v, axis):
    """QuickNII/VisuAlign do not store the plane; it is recovered from anchoring."""
    slices = [
        {"filename": f"{n}.png", "nr": n, "width": 1000, "height": 800, "anchoring": [*o, *u, *v]}
        for n, o in ((1, [100.0, 100.0, 100.0]), (2, [110.0, 110.0, 110.0]))
    ]
    path = _write(tmp_path, "o.json", {"name": "s", "target": "allen_mouse_25um", "slices": slices})
    assert load_quicknii(path).interpolation_axis == axis
    assert load_visualign(path).interpolation_axis == axis


def test_load_deepslice_turns_every_plane_into_an_unsaved_suggestion(tmp_path: Path):
    data = {
        **QUICKNII_JSON,
        "slices": [
            {**QUICKNII_JSON["slices"][0], "confidence": 0.91},
            {"filename": "IMG_0003.png", "nr": 3, "width": 1000, "height": 800},  # no plane
            QUICKNII_JSON["slices"][1],
        ],
    }
    project = load_deepslice(_write(tmp_path, "ds.json", data))
    first, without_plane, last = project.sections

    for section, plane in ((first, _LOADED_ANCHORING_0), (last, _LOADED_ANCHORING_1)):
        assert section.alignment.status == AlignmentStatus.IN_PROGRESS
        assert section.alignment.source == "deepslice"
        assert section.alignment.current_anchoring == plane
        # A suggestion is a proposal, not a saved plane: nothing is persisted.
        assert section.alignment.stored_anchoring is None
        assert not section.alignment.is_registered
    assert without_plane.alignment.status == AlignmentStatus.NOT_STARTED
    assert without_plane.alignment.source is None
    assert not without_plane.alignment.has_current_anchoring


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
        f"D:{backslash}scans{backslash}u2024{backslash}s004.jpg",  # would be a \u character
        f"{backslash}{backslash}server{backslash}share{backslash}s005.jpg",  # UNC path
    ]
    slices = ",\n".join(
        f'{{"filename":"{name}","nr":{i + 1},"width":10,"height":8}}'
        for i, name in enumerate(names)
    )
    native = (
        '{"name":"n","target":"ABA_Mouse_CCFv3_2017_25um.cutlas",'
        f'"target-resolution":[456.0, 528.0, 320.0],"slices":[\n{slices}]}}'
    )
    path = _write(tmp_path, "native.json", native)

    assert [s.original_path for s in load_visualign(path).sections] == names

    # A file that only has escapes a strict parser accepts is still read as written.
    only_tabs = _write(
        tmp_path, "tabs.json", native.replace(slices, slices.splitlines()[1].rstrip(","))
    )
    assert [s.original_path for s in load_visualign(only_tabs).sections] == [names[1]]

    # Valid JSON is left alone: doubled backslashes, an escaped quote, \u escapes,
    # and a newline in a string that is not a filename.
    valid_names = [*names, 'odd"name.png', "café.png"]
    valid = _write(
        tmp_path,
        "valid.json",
        {"name": "two\nlines", "slices": [{"filename": n, "nr": 1} for n in valid_names]},
    )
    loaded = load_quicknii(valid)
    assert loaded.name == "two\nlines"
    assert [s.original_path for s in loaded.sections] == valid_names


def test_load_visualign_reads_markers_as_control_points(tmp_path: Path):
    """Marker pixels pass straight through: [src_x, src_y, dst_x, dst_y]."""
    project = load_visualign(_write(tmp_path, "va.json", VISUALIGN_JSON))
    with_markers, without = project.sections

    assert project.atlas.name == "allen_mouse_25um"  # from the .cutlas target
    assert with_markers.alignment.registered_anchoring == _LOADED_ANCHORING_0
    assert with_markers.warp.control_points == [
        ControlPoint(src_x=500.0, src_y=240.0, dst_x=520.0, dst_y=232.0),
        ControlPoint(src_x=100.0, src_y=640.0, dst_x=50.0, dst_y=664.0),
    ]
    assert with_markers.warp.status == AlignmentStatus.COMPLETE
    assert without.warp.control_points == []
    assert without.warp.status == AlignmentStatus.NOT_STARTED


# ---------------------------------------------------------------------------
# Writers: what is in the file
# ---------------------------------------------------------------------------

# In VERSO's convention; written as [10, 427, 279, 20, -3, -4, 5, -6, -7.1235].
_SAVED_PLANE = [10.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.123456]
_WRITTEN_PLANE = [10.0, 427.0, 279.0, 20.0, -3.0, -4.0, 5.0, -6.0, -7.1235]


def _export_project(name: str = "export") -> Project:
    """A registered section with a control point and an unsaved edit, then a
    second scene of a CZI that only has an automatic proposal."""
    registered = make_section(
        "s001",
        3,
        original_path="/raw/brain_03.tif",
        thumbnail_path="",
        plane=_SAVED_PLANE,
        cps=[ControlPoint(src_x=100.0, src_y=80.0, dst_x=110.5, dst_y=75.25)],
        work=(400, 300),
        full=(4000, 3000),
    )
    registered.alignment.current_anchoring[0] = 999.0  # unsaved edit: never exported
    proposal = make_section(
        "s002",
        4,
        original_path="/raw/slide.czi",
        thumbnail_path="",
        scene_index=1,
        plane=_SAVED_PLANE,
        saved=False,
        work=(200, 150),
    )
    return Project(
        name=name,
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[registered, proposal],
        interpolation_axis="AP",
    )


def test_save_quicknii_file_content(tmp_path: Path):
    """Working-resolution size, the saved plane in QuickNII's convention, no markers."""
    path = tmp_path / "out.json"
    save_quicknii(_export_project(), path)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "name": "export",
        "target": "allen_mouse_25um",
        "slices": [
            {
                "filename": "thumbnails/brain_03-thumb.png",
                "nr": 3,
                "width": 400,
                "height": 300,
                "anchoring": _WRITTEN_PLANE,
            },
            # A proposal is not a saved alignment: no anchoring.
            {
                "filename": "thumbnails/slide-scene01-thumb.png",
                "nr": 4,
                "width": 200,
                "height": 150,
            },
        ],
    }


def test_save_visualign_file_content(tmp_path: Path):
    """As VisuAlign writes it: .cutlas target, target-resolution, markers."""
    path = tmp_path / "out.json"
    save_visualign(_export_project(), path)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "name": "export",
        "target": "ABA_Mouse_CCFv3_2017_25um.cutlas",
        "target-resolution": [456.0, 528.0, 320.0],  # voxel counts as LR, AP, DV
        "slices": [
            {
                "filename": "thumbnails/brain_03-thumb.png",
                "nr": 3,
                "width": 400,
                "height": 300,
                "anchoring": _WRITTEN_PLANE,
                "markers": [[100.0, 80.0, 110.5, 75.25]],
            },
            {
                "filename": "thumbnails/slide-scene01-thumb.png",
                "nr": 4,
                "width": 200,
                "height": 150,
            },
        ],
    }
    # Key order of a file saved by VisuAlign.
    assert list(data) == ["name", "target", "target-resolution", "slices"]
    assert list(data["slices"][0]) == ["filename", "nr", "width", "height", "anchoring", "markers"]


def test_save_quicknii_xml_file_content(tmp_path: Path):
    """The XML takes the shape from the atlas registry, as the JSON writers do (#79)."""
    path = tmp_path / "out.xml"
    save_quicknii_xml(_export_project(), path)

    root = ET.fromstring(path.read_text(encoding="utf-8"))
    assert root.tag == "series"
    assert root.attrib == {
        "name": "export",
        "target": "allen_mouse_25um",
        "target-resolution": "456 528 320",  # LR AP DV, the order QuickNII itself writes
    }
    assert [(el.tag, el.attrib) for el in root] == [
        (
            "slice",
            {
                "filename": "thumbnails/brain_03-thumb.png",
                "nr": "3",
                "width": "400",
                "height": "300",
                "anchoring": (
                    "ox=10.0&oy=427.0&oz=279.0&ux=20.0&uy=-3.0&uz=-4.0&vx=5.0&vy=-6.0&vz=-7.1235"
                ),
            },
        ),
        (
            "slice",
            {
                "filename": "thumbnails/slide-scene01-thumb.png",
                "nr": "4",
                "width": "200",
                "height": "150",
            },
        ),
    ]


def test_save_quicknii_xml_escapes_the_project_name(tmp_path: Path):
    name = "Tom's <A&B> brain"
    path = tmp_path / "out.xml"
    save_quicknii_xml(_export_project(name), path)

    root = ET.fromstring(path.read_text(encoding="utf-8"))
    assert root.get("name") == name
    assert len(root.findall("slice")) == 2


def test_written_files_are_read_back_by_every_reader(tmp_path: Path):
    """JSON and XML exports name the same images and planes when re-imported."""
    project = _export_project()
    save_quicknii(project, tmp_path / "quicknii.json")
    save_visualign(project, tmp_path / "visualign.json")
    save_quicknii_xml(project, tmp_path / "quicknii.xml")

    for name in ("quicknii.json", "visualign.json", "quicknii.xml"):
        reloaded = load_visualign(tmp_path / name)
        first, second = reloaded.sections
        assert first.alignment.registered_anchoring == pytest.approx(
            [10.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.1235]
        ), name
        assert not second.alignment.has_current_anchoring, name
        assert [s.slice_index for s in reloaded.sections] == [3, 4], name
    markers = load_visualign(tmp_path / "visualign.json").sections[0].warp.control_points
    assert markers == [ControlPoint(src_x=100.0, src_y=80.0, dst_x=110.5, dst_y=75.25)]


# ---------------------------------------------------------------------------
# Load, then save: the file that comes out, against the file that went in
# ---------------------------------------------------------------------------


def test_visualign_load_then_save_keeps_planes_markers_and_header(tmp_path: Path):
    project = load_visualign(_write(tmp_path, "va.json", VISUALIGN_JSON))
    out = tmp_path / "va_out.json"
    save_visualign(project, out)

    written = json.loads(out.read_text(encoding="utf-8"))
    for key in ("name", "target", "target-resolution"):
        assert written[key] == VISUALIGN_JSON[key], key
    for got, source in zip(written["slices"], VISUALIGN_JSON["slices"], strict=True):
        assert got["nr"] == source["nr"]
        assert got["anchoring"] == source["anchoring"]
        assert got.get("markers") == source.get("markers")


@pytest.mark.parametrize("writer", [save_quicknii, save_quicknii_xml])
def test_quicknii_load_then_save_keeps_planes(tmp_path: Path, writer):
    project = load_quicknii(_write(tmp_path, "qn.json", QUICKNII_JSON))
    out = tmp_path / ("out.xml" if writer is save_quicknii_xml else "out.json")
    writer(project, out)

    written = read_quint_document(out)["slices"]
    assert [s["nr"] for s in written] == [1, 2]
    assert [s["anchoring"] for s in written] == [s["anchoring"] for s in QUICKNII_JSON["slices"]]


def test_visualign_load_then_save_keeps_the_image_size(tmp_path: Path):
    project = load_visualign(_write(tmp_path, "va.json", VISUALIGN_JSON))
    out = tmp_path / "va_out.json"
    save_visualign(project, out)

    written = json.loads(out.read_text(encoding="utf-8"))["slices"]
    assert [(s["width"], s["height"]) for s in written] == [(1000, 800), (1000, 800)]


# ---------------------------------------------------------------------------
# document_atlas / VisuAlign capability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({"target": "allen_mouse_10um"}, "allen_mouse_10um"),  # BrainGlobe name
        ({"target": "ABA_Mouse_CCFv3_2017_50um.cutlas"}, "allen_mouse_50um"),  # VisuAlign name
        ({}, "allen_mouse_25um"),  # no target: the default atlas
        ({"target": ""}, "allen_mouse_25um"),  # as the XML reader reports a missing target
    ],
)
def test_document_atlas(document, expected):
    assert document_atlas(document).name == expected


def test_document_atlas_refuses_other_atlases():
    with pytest.raises(UnsupportedAtlasError, match="WHS_Rat_v4_39um"):
        document_atlas({"target": "WHS_Rat_v4_39um.cutlas"})


def test_load_quicknii_refuses_an_unsupported_target(tmp_path: Path):
    path = _write(tmp_path, "qn.json", {**QUICKNII_JSON, "target": "kim_mouse_25um"})
    with pytest.raises(UnsupportedAtlasError, match="kim_mouse_25um"):
        load_quicknii(path)


def test_save_visualign_refuses_an_atlas_visualign_lacks(
    tmp_path: Path, atlas_without_capabilities
):
    project = Project(name="p", atlas=AtlasRef(name=atlas_without_capabilities.name))
    path = tmp_path / "va.json"
    assert visualign_unsupported_reason("allen_mouse_25um") is None
    assert visualign_unsupported_reason(project.atlas.name) == (
        "VisuAlign has no atlas matching Test atlas without capabilities."
    )
    with pytest.raises(ValueError, match="VisuAlign has no atlas"):
        save_visualign(project, path)
    assert not path.exists()


def test_quicknii_export_convention_flips_ap_and_dv_axes():
    anchoring = [10.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    converted = _to_quicknii_convention(anchoring, atlas_shape=(528, 320, 456))

    # Origin flips about N-1 (527 - 100 = 427, 319 - 40 = 279); vectors negate.
    assert converted == [10.0, 427.0, 279.0, 20.0, -3.0, -4.0, 5.0, -6.0, -7.0]
    assert _to_quicknii_convention(converted, atlas_shape=(528, 320, 456)) == anchoring
    # The shape is the atlas's own: 10 µm has AP 1320, DV 800.
    assert _to_quicknii_convention(anchoring, atlas_shape=(1320, 800, 1140))[1:3] == [1219.0, 759.0]


def test_export_is_independent_of_slicing_direction(tmp_path: Path):
    """Issue #16 regression: a stored section's exported QuickNII/VisuAlign
    coordinates depend only on its stored anchoring, never on the project's
    slicing axis. The LR component (0) is exported unflipped (the asymmetric ML
    axis is preserved); only AP/DV flip.
    """
    stored = [200.0, 100.0, 40.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    def build(axis_name: str) -> Project:
        return Project(
            name="sag",
            atlas=AtlasRef(name="allen_mouse_25um"),
            interpolation_axis=axis_name,
            sections=[make_section("s001", 1, original_path="a.tif", plane=stored)],
        )

    for save_fn, suffix in ((save_quicknii, "json"), (save_visualign, "va.json")):
        sag = tmp_path / f"sagittal.{suffix}"
        cor = tmp_path / f"coronal.{suffix}"
        save_fn(build("ML"), sag)
        save_fn(build("AP"), cor)
        assert sag.read_text(encoding="utf-8") == cor.read_text(encoding="utf-8")

        exported = json.loads(sag.read_text(encoding="utf-8"))["slices"][0]["anchoring"]
        assert exported == [200.0, 427.0, 279.0, 20.0, -3.0, -4.0, 5.0, -6.0, -7.0]


# --- QuickNII/VisuAlign PNGs (issue #74) ------------------------------------


def _png_project(tmp_path: Path, **project_kwargs) -> Project:
    section = make_section(
        "s",
        original_path=str(tmp_path / "slice.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "slice.ome.tif"),
    )
    atlas = AtlasRef(name="allen_mouse_25um")
    return Project(name="p", atlas=atlas, sections=[section], working_scale=1.0, **project_kwargs)


def test_write_section_pngs_flips_and_overwrites(monkeypatch, tmp_path: Path):
    image = np.zeros((3, 5), dtype=np.uint8)
    image[1, 0] = 255  # left edge on disk
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: image)
    out = tmp_path / "export"

    project = _png_project(tmp_path)
    write_section_pngs(project, out)
    png = out / "thumbnails" / "slice-thumb.png"
    first = np.asarray(Image.open(png))
    assert first.shape == (3, 5, 3)  # gray is written as RGB
    assert first[1, 0].tolist() == [255, 255, 255]

    # Flip, export again into the same folder: the stale PNG is replaced.
    project.sections[0].preprocessing.flip_horizontal = True
    write_section_pngs(project, out)
    rgb = np.asarray(Image.open(png))
    assert rgb[1, 4, 0] == 255
    assert rgb[1, 0, 0] == 0


def test_write_section_pngs_composites_the_project_channels(monkeypatch, tmp_path: Path):
    image = np.zeros((2, 2, 2), dtype=np.uint8)
    image[0, 0] = (200, 0)
    image[1, 1] = (0, 100)
    monkeypatch.setattr(image_io, "ensure_working_copy", lambda section, scale: image)
    project = _png_project(
        tmp_path,
        channels=[
            ChannelSpec(name="a", color=(255, 0, 0)),
            ChannelSpec(name="b", color=(0, 0, 255)),
        ],
    )
    progress: list[tuple[int, int, str]] = []

    write_section_pngs(project, tmp_path / "export", on_progress=lambda *a: progress.append(a))

    rgb = np.asarray(Image.open(tmp_path / "export" / "thumbnails" / "slice-thumb.png"))
    assert rgb[0, 0].tolist() == [200, 0, 0]
    assert rgb[1, 1].tolist() == [0, 0, 100]
    assert progress == [(0, 1, "slice-thumb.png")]


def test_write_section_pngs_skips_a_section_without_an_image(tmp_path: Path):
    # The original does not exist, so there is no working image to write.
    write_section_pngs(_png_project(tmp_path), tmp_path / "export")
    assert list((tmp_path / "export").rglob("*.png")) == []


# --- Per-scene PNG names (issue #80) ----------------------------------------


def test_quint_export_writes_one_png_per_scene(monkeypatch, tmp_path: Path):
    """Two scenes of one CZI get their own PNG, and every writer points at it.

    All scenes used to share ``thumbnails/{stem}-thumb.png``, so the last scene
    overwrote the others and every entry showed its pixels.
    """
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
    names = [
        export_image_filename(Section("a", 1, f"/raw/brain1.{s}.tif", "")) for s in ("s001", "s002")
    ]
    assert names == ["thumbnails/brain1.s001-thumb.png", "thumbnails/brain1.s002-thumb.png"]


def test_ome_tiff_export_name_matches_its_original():
    """``X.ome.tif`` exports as ``X.ome-thumb.png``, which re-import pairs with
    ``X.ome.tif`` rather than a plain ``X.tif`` next to it."""
    name = export_image_filename(Section("a", 1, "/raw/X.ome.tif", ""))
    assert name == "thumbnails/X.ome-thumb.png"
    candidates = [Path("/raw/X.tif"), Path("/raw/X.ome.tif")]
    assert match_originals_by_similarity([name], candidates) == {0: Path("/raw/X.ome.tif")}
