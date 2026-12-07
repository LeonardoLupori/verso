"""Tests for engine/model — the project file and the alignment state.

The serialisation tests use :func:`_full_project`, in which every persisted
field differs from its default, so a field that ``to_dict`` drops or
``from_dict`` ignores changes the result. ``test_project_file_content`` compares
the written file with a literal, so the format is checked against something
other than its own reader.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from verso.engine.constants import UnsupportedAtlasError
from verso.engine.export_rules import ExportRules
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint, WarpState
from verso.engine.model.elastix import ElastixParams
from verso.engine.model.project import (
    AtlasRef,
    ChannelSpec,
    Preprocessing,
    Project,
    Section,
    image_file_stem,
)

_PLANE = [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0]


def _full_section(sid: str = "s001", slice_index: int = 3) -> Section:
    return Section(
        id=sid,
        slice_index=slice_index,
        original_path="/data/raw/slide07.czi",
        thumbnail_path="thumbnails/slide07-scene02-thumb.ome.tif",
        scene_index=2,
        resolution_original_wh=(2000, 1500),
        resolution_thumbnail_wh=(400, 300),
        preprocessing=Preprocessing(
            flip_horizontal=True,
            flip_vertical=True,
            slice_mask_path="masks/slide07-scene02-slice-mask.png",
        ),
        alignment=Alignment.from_plane(_PLANE, source="manual"),
        warp=WarpState(
            control_points=[
                ControlPoint(10.0, 20.0, 12.5, 19.0),
                ControlPoint(50.0, 60.0, 52.0, 58.0, auto=True),
            ],
            status=AlignmentStatus.COMPLETE,
        ),
    )


def _full_project() -> Project:
    return Project(
        name="My Experiment",
        atlas=AtlasRef(
            name="allen_mouse_25um", source="local", resolution_um=25.0, shape=(528, 320, 456)
        ),
        sections=[_full_section("s001", 3), _full_section("s002", 4)],
        channels=[
            ChannelSpec(name="DAPI", color=(0, 100, 255), scale=0.8, gamma=1.8, visible=False),
        ],
        cp_size=14,
        cp_shape="Cross",
        cp_color="#00ff00",
        interpolation_axis="ML",
        working_scale=0.06,
        elastix_params=ElastixParams(
            similarity="labels",
            labels_weight=0.5,
            contrast="none",
            registration_channel="DAPI",
            registration_um=20.0,
            grid_spacing_um=900.0,
            n_resolutions=3,
            max_iterations=100,
            max_step=1.5,
            n_samples=1024,
            mask_dilation_register_um=500.0,
            mask_dilation_cp_um=800.0,
            manual_points_weight=0.25,
            exclusion_radius_um=250.0,
            fold_guard=False,
        ),
        export_rules=ExportRules(
            no_alignment="skip", no_control_points="alignment_only", no_mask="whole_image"
        ),
    )


def _fields_left_at_default(obj) -> list[str]:
    """Names of the dataclass fields of ``obj`` that still hold their default value."""
    names = []
    for f in dataclasses.fields(obj):
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        else:
            continue  # required field
        if getattr(obj, f.name) == default:
            names.append(f"{type(obj).__name__}.{f.name}")
    return names


def test_full_project_leaves_no_persisted_field_at_its_default():
    """Guards the round-trip tests below: add a field to the model, set it here."""
    project = _full_project()
    section = project.sections[0]
    left = [
        *_fields_left_at_default(project),
        *_fields_left_at_default(project.atlas),
        *_fields_left_at_default(project.channels[0]),
        *_fields_left_at_default(project.elastix_params),
        *_fields_left_at_default(project.export_rules),
        *_fields_left_at_default(section),
        *_fields_left_at_default(section.preprocessing),
        *_fields_left_at_default(section.alignment),
        *_fields_left_at_default(section.warp),
        *_fields_left_at_default(section.warp.control_points[1]),
    ]
    # The schema version is stamped, not chosen; position_mm is never persisted.
    assert left == ["Project.version", "Alignment.position_mm"]


# ---------------------------------------------------------------------------
# Project file
# ---------------------------------------------------------------------------


def test_project_save_load_round_trip(tmp_path: Path):
    project = _full_project()
    mask = tmp_path / "masks" / "slide07-scene02-slice-mask.png"
    mask.parent.mkdir()
    mask.touch()
    project.use_folder(tmp_path)  # the thumbnail and the mask are those of the folder
    json_path = tmp_path / "project.json"
    project.save(json_path)

    assert Project.load(json_path) == project


def test_failed_save_leaves_the_previous_project_file(tmp_path: Path, monkeypatch):
    """A write that fails must not damage the file that is already there (#106)."""
    json_path = tmp_path / "project.json"
    project = _full_project()
    project.save(json_path)
    saved = json_path.read_text(encoding="utf-8")

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    project.name = "changed"
    with pytest.raises(OSError, match="disk full"):
        project.save(json_path)

    assert json_path.read_text(encoding="utf-8") == saved
    assert [p.name for p in tmp_path.iterdir()] == ["project.json"]


# ---------------------------------------------------------------------------
# Thumbnail and slice-mask paths: those of the project's folder, never stored
# ---------------------------------------------------------------------------


def _project_in(folder: Path, *, with_mask: bool = True) -> Path:
    """Save the full project in ``folder``, with its mask file; return the project file."""
    folder.mkdir(parents=True)
    if with_mask:
        (folder / "masks").mkdir()
        (folder / "masks" / "slide07-scene02-slice-mask.png").touch()
    project = _full_project()
    project.use_folder(folder)
    project.save(folder / "project.json")
    return folder / "project.json"


def _artifact_paths(project: Project) -> list[tuple[Path, Path | None]]:
    return [
        (
            Path(s.thumbnail_path),
            Path(s.preprocessing.slice_mask_path) if s.preprocessing.slice_mask_path else None,
        )
        for s in project.sections
    ]


def test_a_loaded_project_uses_the_thumbnails_and_masks_of_its_own_folder(tmp_path: Path):
    project = Project.load(_project_in(tmp_path / "p"))

    assert (
        _artifact_paths(project)
        == [
            (
                tmp_path / "p" / "thumbnails" / "slide07-scene02-thumb.ome.tif",
                tmp_path / "p" / "masks" / "slide07-scene02-slice-mask.png",
            )
        ]
        * 2
    )


def test_a_moved_project_folder_keeps_its_thumbnails_and_masks(tmp_path: Path):
    """Survey bug 11 (#78): the paths used to be stored absolute."""
    _project_in(tmp_path / "old")
    (tmp_path / "old").rename(tmp_path / "new")

    project = Project.load(tmp_path / "new" / "project.json")

    assert all(
        thumb.parent == tmp_path / "new" / "thumbnails" and mask is not None and mask.is_file()
        for thumb, mask in _artifact_paths(project)
    )


def test_a_copied_project_folder_does_not_touch_the_files_of_its_source(tmp_path: Path):
    """The copy used to read, write and delete the source's thumbnails and masks."""
    import shutil

    from verso.engine.sections import removed_section_artifacts

    _project_in(tmp_path / "source")
    shutil.copytree(tmp_path / "source", tmp_path / "copy")

    copy = Project.load(tmp_path / "copy" / "project.json")

    first, second = copy.sections
    removable = removed_section_artifacts(first, [])
    assert removable and all(path.is_relative_to(tmp_path / "copy") for path in removable)
    assert second.preprocessing.slice_mask_path == str(
        tmp_path / "copy" / "masks" / "slide07-scene02-slice-mask.png"
    )


def test_a_section_has_a_saved_mask_exactly_when_its_file_is_in_the_folder(tmp_path: Path):
    project = Project.load(_project_in(tmp_path / "p", with_mask=False))

    assert [s.preprocessing.slice_mask_path for s in project.sections] == [None, None]


def test_paths_stored_by_an_earlier_version_are_ignored(tmp_path: Path):
    """Earlier files stored both paths, absolute: they may point into another project."""
    project_file = _project_in(tmp_path / "p", with_mask=False)
    data = json.loads(project_file.read_text(encoding="utf-8"))
    for section in data["sections"]:
        section["thumbnail_path"] = str(tmp_path / "other" / "thumbnails" / "x-thumb.ome.tif")
        section["preprocessing"]["slice_mask_path"] = str(tmp_path / "other" / "masks" / "x.png")
    project_file.write_text(json.dumps(data), encoding="utf-8")

    project = Project.load(project_file)

    assert (
        _artifact_paths(project)
        == [(tmp_path / "p" / "thumbnails" / "slide07-scene02-thumb.ome.tif", None)] * 2
    )
    assert "thumbnail_path" not in json.dumps(project.to_dict())
    assert "slice_mask_path" not in json.dumps(project.to_dict())


def test_project_file_content(tmp_path: Path):
    """The file itself, key by key (the MATLAB port reads the same file)."""
    json_path = tmp_path / "project.json"
    _full_project().save(json_path)

    section = {
        "id": "s001",
        "slice_index": 3,
        "original_path": "/data/raw/slide07.czi",
        "scene_index": 2,
        "resolution_original_wh": [2000, 1500],
        "resolution_thumbnail_wh": [400, 300],
        "preprocessing": {
            "flip_horizontal": True,
            "flip_vertical": True,
        },
        "alignment": {
            "status": "complete",
            "source": "manual",
            "anchoring": [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
        },
        "warp": {
            "control_points": [
                {"src_x": 10.0, "src_y": 20.0, "dst_x": 12.5, "dst_y": 19.0},
                {"src_x": 50.0, "src_y": 60.0, "dst_x": 52.0, "dst_y": 58.0, "auto": True},
            ],
            "status": "complete",
        },
    }
    assert json.loads(json_path.read_text(encoding="utf-8")) == {
        "version": "1.0",
        "name": "My Experiment",
        "atlas": {
            "name": "allen_mouse_25um",
            "source": "local",
            "resolution_um": 25.0,
            "shape": [528, 320, 456],
        },
        "interpolation_axis": "ML",
        "channels": [
            {
                "name": "DAPI",
                "color": [0, 100, 255],
                "scale": 0.8,
                "gamma": 1.8,
                "visible": False,
            }
        ],
        "cp_size": 14,
        "cp_shape": "Cross",
        "cp_color": "#00ff00",
        "working_scale": 0.06,
        "elastix_params": {
            "similarity": "labels",
            "labels_weight": 0.5,
            "contrast": "none",
            "registration_channel": "DAPI",
            "registration_um": 20.0,
            "grid_spacing_um": 900.0,
            "n_resolutions": 3,
            "max_iterations": 100,
            "max_step": 1.5,
            "n_samples": 1024,
            "mask_dilation_register_um": 500.0,
            "mask_dilation_cp_um": 800.0,
            "manual_points_weight": 0.25,
            "exclusion_radius_um": 250.0,
            "fold_guard": False,
        },
        "export_rules": {
            "no_alignment": "skip",
            "no_control_points": "alignment_only",
            "no_mask": "whole_image",
        },
        "sections": [section, {**section, "id": "s002", "slice_index": 4}],
    }


def test_project_without_elastix_params_round_trips_as_none():
    project = _full_project()
    project.elastix_params = None
    data = project.to_dict()
    assert data["elastix_params"] is None
    assert Project.from_dict(data).elastix_params is None


def test_missing_optional_keys_load_as_the_declared_defaults():
    """A file with only the required keys loads as the model's own defaults.

    The keys are optional because fields were added after the first project
    files were written (``scene_index``, ``gamma``, ``interpolation_axis``...).
    """
    loaded = Project.from_dict(
        {
            "name": "minimal",
            "atlas": {"name": "allen_mouse_25um"},
            "channels": [{"name": "DAPI"}],
            "sections": [{"id": "s001", "slice_index": 1, "original_path": "a.tif"}],
        }
    )
    assert loaded == Project(
        name="minimal",
        atlas=AtlasRef(name="allen_mouse_25um"),
        channels=[ChannelSpec(name="DAPI")],
        sections=[Section(id="s001", slice_index=1, original_path="a.tif", thumbnail_path="")],
    )
    # ... and those defaults are:
    section = loaded.sections[0]
    assert (loaded.interpolation_axis, loaded.version, loaded.elastix_params) == ("AP", "1.0", None)
    assert (section.scene_index, section.resolution_original_wh) == (0, (0, 0))
    assert section.alignment.status == AlignmentStatus.NOT_STARTED
    assert loaded.channels[0].gamma == 1.0


def test_a_file_with_the_removed_dialog_prefs_key_still_loads():
    """Files written before the flip warning lost its "do not show again" box carry the key."""
    data = _full_project().to_dict()
    data["dialog_prefs"] = {"show_align_deletion": False}

    project = Project.from_dict(data)

    assert project.to_dict() == _full_project().to_dict()
    assert "dialog_prefs" not in project.to_dict()


def test_project_keeps_the_version_string_of_the_file():
    data = _full_project().to_dict()
    data["version"] = "0.9"
    assert Project.from_dict(data).version == "0.9"


@pytest.mark.parametrize(("stored", "expected"), [("ml", "ML"), ("DV", "DV"), ("nonsense", "AP")])
def test_project_interpolation_axis_is_normalised_on_load(stored, expected):
    data = _full_project().to_dict()
    data["interpolation_axis"] = stored
    assert Project.from_dict(data).interpolation_axis == expected


@pytest.mark.parametrize(("axis", "index"), [("ML", 0), ("AP", 1), ("DV", 2)])
def test_interpolation_axis_index_is_the_anchoring_component(axis, index):
    project = _full_project()
    project.interpolation_axis = axis
    assert project.interpolation_axis_index == index


def test_sections_are_sorted_by_slice_index_then_id_on_load():
    data = _full_project().to_dict()
    template = data["sections"][0]
    data["sections"] = [
        {**template, "id": "s003", "slice_index": 9},
        {**template, "id": "s002", "slice_index": 4},  # same index as s001: id breaks the tie
        {**template, "id": "s004", "slice_index": 1},
        {**template, "id": "s001", "slice_index": 4},
    ]
    loaded = Project.from_dict(data)
    assert [(s.slice_index, s.id) for s in loaded.sections] == [
        (1, "s004"),
        (4, "s001"),
        (4, "s002"),
        (9, "s003"),
    ]

    loaded.sections[0].slice_index = 5  # a manual index edit, then re-sort
    loaded.sort_sections()
    assert [s.id for s in loaded.sections] == ["s001", "s002", "s004", "s003"]


def test_project_load_refuses_an_unsupported_atlas(tmp_path: Path):
    p = _full_project()
    p.atlas = AtlasRef(name="kim_mouse_25um")
    json_path = tmp_path / "project.json"
    p.save(json_path)

    with pytest.raises(UnsupportedAtlasError, match="kim_mouse_25um"):
        Project.load(json_path)


# ---------------------------------------------------------------------------
# ControlPoint
# ---------------------------------------------------------------------------


def test_control_point_auto_flag_is_written_only_when_set():
    manual = ControlPoint(src_x=10.0, src_y=20.0, dst_x=15.0, dst_y=18.0)
    assert manual.to_dict() == {"src_x": 10.0, "src_y": 20.0, "dst_x": 15.0, "dst_y": 18.0}
    assert ControlPoint.from_dict(manual.to_dict()) == manual

    auto = ControlPoint(src_x=10.0, src_y=20.0, dst_x=15.0, dst_y=18.0, auto=True)
    assert auto.to_dict()["auto"] is True
    assert ControlPoint.from_dict(auto.to_dict()) == auto


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def test_from_dict_without_anchoring_key_has_no_plane():
    a = Alignment.from_dict({"status": "in_progress"})
    assert a.status == AlignmentStatus.IN_PROGRESS
    assert a.current_anchoring == [0.0] * 9
    assert a.stored_anchoring is None
    assert a.position_mm is None
    assert a.source is None
    assert not a.has_current_anchoring


def test_only_the_saved_plane_is_persisted():
    """Not position_mm, and not a live plane that was never saved."""
    proposal = Alignment(position_mm=-1.5)
    proposal.set_auto_proposal(list(_PLANE), source="series_interpolation")
    assert proposal.to_dict() == {"status": "in_progress", "source": "series_interpolation"}

    saved = Alignment.from_plane(_PLANE)
    saved.position_mm = -1.5
    saved.current_anchoring = [v + 1.0 for v in _PLANE]  # unsaved edit
    assert saved.to_dict() == {"status": "complete", "anchoring": _PLANE}
    assert Alignment.from_dict(saved.to_dict()).position_mm is None


def test_from_plane_is_registered_with_independent_copies():
    a = Alignment.from_plane(_PLANE, source="script")
    assert a.is_registered
    assert a.registered_anchoring == _PLANE
    assert a.status == AlignmentStatus.COMPLETE
    assert a.source == "script"
    a.current_anchoring[0] = 99.0  # editing the live plane leaves the saved one alone
    assert a.registered_anchoring == _PLANE


def test_proposal_has_a_live_plane_but_is_not_registered():
    a = Alignment.from_plane(_PLANE)
    a.set_auto_proposal(list(_PLANE), source="series_interpolation")
    assert a.status == AlignmentStatus.IN_PROGRESS
    assert a.source == "series_interpolation"
    assert a.has_current_anchoring
    assert not a.is_registered
    assert a.registered_anchoring is None
    assert not a.has_unsaved_plane_edits  # nothing saved to compare against


def test_live_plane_without_saved_plane_is_not_registered():
    # The scripting idiom Alignment(current_anchoring=...) no longer counts.
    a = Alignment(current_anchoring=list(_PLANE))
    assert a.has_current_anchoring
    assert not a.is_registered


def test_saved_plane_without_complete_status_is_not_registered():
    a = Alignment.from_plane(_PLANE)
    a.status = AlignmentStatus.IN_PROGRESS
    assert a.registered_anchoring is None


def test_complete_with_degenerate_saved_plane_is_not_registered():
    degenerate = [5.0, 5.0, 5.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]  # u and v are parallel
    a = Alignment(
        current_anchoring=list(degenerate),
        status=AlignmentStatus.COMPLETE,
        stored_anchoring=list(degenerate),
    )
    assert not a.is_registered
    assert not a.has_current_anchoring


def test_has_unsaved_plane_edits_tracks_live_changes():
    a = Alignment.from_plane(_PLANE)
    assert not a.has_unsaved_plane_edits
    a.current_anchoring = [v + 1.0 for v in _PLANE]
    assert a.has_unsaved_plane_edits
    assert a.registered_anchoring == _PLANE  # outputs still see the saved plane


def test_from_dict_anchoring_key_seeds_stored_and_live_as_separate_lists():
    a = Alignment.from_dict({"anchoring": list(_PLANE), "status": "complete"})
    assert a.stored_anchoring == _PLANE
    assert a.current_anchoring == _PLANE
    a.current_anchoring[0] = 99.0
    assert a.stored_anchoring == _PLANE


# ---------------------------------------------------------------------------
# WarpState
# ---------------------------------------------------------------------------


def test_warp_state_reset_discards_points_and_status():
    warp = _full_section().warp
    warp.reset()
    assert warp == WarpState()


# ---------------------------------------------------------------------------
# Section file names
# ---------------------------------------------------------------------------


def test_image_file_stem_suffixes_only_nonzero_scenes():
    assert image_file_stem("/data/brain_s012.tif", 0) == "brain_s012"
    assert image_file_stem("/data/slide07.czi", 0) == "slide07"
    assert image_file_stem("/data/slide07.czi", 1) == "slide07-scene01"
    assert image_file_stem("/data/X.ome.tif", 0) == "X.ome"


def test_section_file_stem_and_image_key_per_scene():
    scene0 = Section("s001", 1, "/data/slide07.czi", "t0.ome.tif", scene_index=0)
    scene1 = Section("s002", 1, "/data/slide07.czi", "t1.ome.tif", scene_index=1)
    assert (scene0.file_stem, scene1.file_stem) == ("slide07", "slide07-scene01")
    # Scene 0 keeps the basename so external point CSVs can name the image.
    assert (scene0.image_key, scene1.image_key) == ("slide07.czi", "slide07-scene01")
