"""Tests for engine/project_setup.py — creating a project folder from images or QuickNII."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from fakes import make_project, make_section
from verso.engine.cancel import Cancelled
from verso.engine.constants import UnsupportedAtlasError
from verso.engine.io.project_metadata import AtlasUnavailableError
from verso.engine.io.quint_import import match_registration_images
from verso.engine.model.project import ChannelSpec, Project
from verso.engine.project_setup import (
    ProjectFolderNotEmptyError,
    copy_project_files,
    create_project,
    create_project_from_quint,
    default_channel_specs,
    folder_is_free,
    generate_working_copies,
    project_paths,
    seed_channels,
    seed_slice_indices,
    slugify_project_name,
)
from verso.engine.sections import ImageNameConflictError, NameConflict


@pytest.fixture(autouse=True)
def _no_atlas_volumes(monkeypatch):
    """Creating a project reads atlas metadata only, never the volumes (#66)."""

    def _forbidden(name):
        raise AssertionError("project creation loaded the atlas volumes")

    monkeypatch.setattr("verso.engine.atlas.AtlasVolume", _forbidden)


@pytest.fixture
def stub_atlas(monkeypatch):
    """Atlas metadata without a BrainGlobe download."""
    monkeypatch.setattr("verso.engine.atlas.atlas_metadata", lambda name: (25.0, (528, 320, 456)))


@pytest.fixture
def offline_atlas(monkeypatch):
    """Atlas metadata that cannot be fetched, as offline on first use."""

    def _offline(name):
        raise OSError("offline")

    monkeypatch.setattr("verso.engine.atlas.atlas_metadata", _offline)


def _tiff(path: Path, width: int, height: int, channels: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Samples last, so tifffile reads the last axis as channels.
    tifffile.imwrite(
        str(path),
        np.zeros((height, width, channels), dtype=np.uint8),
        photometric="minisblack",
        planarconfig="contig",
    )
    return path


# --- naming -------------------------------------------------------------------


def test_slug_and_paths():
    assert slugify_project_name("  My brain: v2 ") == "My_brain_v2"
    assert slugify_project_name("///") == "project"
    folder, file = project_paths("/data", "My brain")
    assert folder == Path("/data").absolute() / "My_brain"
    assert file == folder / "My_brain_verso.json"


def test_a_location_starting_with_a_tilde_is_in_the_home_folder(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows reads

    folder, _ = project_paths("~/data", "My brain")

    assert folder == tmp_path / "data" / "My_brain"


def test_an_unknown_user_after_the_tilde_does_not_raise(monkeypatch, tmp_path: Path):
    """``Path.expanduser`` raises for a user it cannot find; ``project_paths`` must not.

    Linux and macOS leave the text as typed (the dialog then refuses it, as not a
    full path). Windows takes ``~name`` as the folder next to the user's own home.
    """
    monkeypatch.chdir(tmp_path)

    folder, _ = project_paths("~nosuchuser_verso/data", "P")

    assert folder.is_absolute()
    assert folder.parts[-2:] == ("data", "P")


def test_a_project_made_in_a_relative_location_does_not_depend_on_the_working_directory(
    tmp_path: Path, stub_atlas, monkeypatch
):
    image = _tiff(tmp_path / "raw" / "slice_01.tif", width=12, height=10)
    monkeypatch.chdir(tmp_path)

    project, project_file = create_project(
        "p", "projects", [(image, 0, 1)], atlas_name="allen_mouse_25um"
    )
    monkeypatch.chdir(tmp_path / "raw")

    thumbnail = tmp_path / "projects" / "p" / "thumbnails" / "slice_01-thumb.ome.tif"
    assert project_file == tmp_path / "projects" / "p" / "p_verso.json"
    assert Path(project.sections[0].thumbnail_path) == thumbnail and thumbnail.is_file()
    assert Path(Project.load(project_file).sections[0].thumbnail_path) == thumbnail


def test_folder_is_free(tmp_path: Path):
    assert folder_is_free(tmp_path / "missing")
    assert folder_is_free(tmp_path)
    (tmp_path / "x.txt").write_text("x")
    assert not folder_is_free(tmp_path)


# --- channels and slice indices -----------------------------------------------


def test_default_channel_specs_palettes():
    assert [c.color for c in default_channel_specs(["a"], ".tif")] == [(255, 255, 255)]
    rgb = default_channel_specs(["r", "g", "b"], ".PNG")
    assert [c.color for c in rgb] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    fluo = default_channel_specs(["a", "b", "c"], ".tif")
    assert [c.color for c in fluo] == [(255, 0, 0), (0, 255, 0), (0, 100, 255)]
    assert [c.name for c in fluo] == ["a", "b", "c"]
    # More channels than the palette has colors: the rest are white.
    many = default_channel_specs([str(i) for i in range(9)], "tif")
    assert [c.color for c in many[6:]] == [(0, 255, 255), (255, 255, 255), (255, 255, 255)]
    assert default_channel_specs([], ".tif") == []


def test_seed_channels_skips_missing_images(tmp_path: Path):
    project = make_project(
        make_section("s001", 1, original_path=str(tmp_path / "gone.tif")),
        make_section("s002", 2, original_path=str(_tiff(tmp_path / "b.tif", 20, 10, channels=2))),
    )
    assert seed_channels(project)
    assert [(c.name, c.color) for c in project.channels] == [
        ("Ch 0", (255, 0, 0)),
        ("Ch 1", (0, 255, 0)),
    ]


def test_seed_channels_without_images_leaves_channels(tmp_path: Path):
    project = make_project(
        make_section("s001", 1, original_path="nope.tif"), channels=[ChannelSpec("DAPI")]
    )
    assert not seed_channels(project)
    assert project.channels == [ChannelSpec("DAPI")]


def test_seed_slice_indices():
    assert seed_slice_indices([("x/s_3.tif", 0), ("x/s_1.tif", 0)]) == [3, 1]
    # Scenes of one file get distinct indices.
    scenes = [("x/brain.czi", 0), ("x/brain.czi", 1), ("x/brain.czi", 2)]
    assert seed_slice_indices(scenes) == [0, 1, 2]


# --- working copies -----------------------------------------------------------


def test_generate_working_copies_reports_progress_failures_and_cancel(tmp_path: Path):
    from verso.engine.model.project import Section

    good = Section(
        id="s001",
        slice_index=1,
        original_path=str(_tiff(tmp_path / "a.tif", 40, 20)),
        thumbnail_path=str(tmp_path / "thumbnails" / "a.ome.tif"),
    )
    bad = Section(
        id="s002",
        slice_index=2,
        original_path=str(tmp_path / "missing.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "missing.ome.tif"),
    )
    calls: list[tuple[int, int, str]] = []
    failed = generate_working_copies([good, bad], 0.5, on_progress=lambda *a: calls.append(a))
    assert calls == [(0, 2, "a.tif"), (1, 2, "missing.tif")]
    assert failed == [bad.image_key]
    assert Path(good.thumbnail_path).exists()

    assert generate_working_copies([bad], 0.5, should_cancel=lambda: True) == []


# --- create_project -----------------------------------------------------------


def test_create_project_writes_a_complete_project(tmp_path: Path, stub_atlas):
    raw = tmp_path / "raw"
    b = _tiff(raw / "img_10.tif", 200, 100)
    a = _tiff(raw / "img_2.tif", 2500, 500)  # the largest image sets the scale: 2000 / 2500
    ticks: list[tuple[int, int, str]] = []

    project, path = create_project(
        "My brain",
        tmp_path,
        [(b, 0, 7), (a, 0, 3)],
        atlas_name="allen_mouse_25um",
        interpolation_axis="DV",
        on_progress=lambda *t: ticks.append(t),
    )

    assert path == tmp_path / "My_brain" / "My_brain_verso.json"
    # Ids follow slice index, not the order the images were given in.
    assert [(s.id, Path(s.original_path).name) for s in project.sections] == [
        ("s001", "img_2.tif"),
        ("s002", "img_10.tif"),
    ]
    assert project.interpolation_axis == "DV"
    assert project.working_scale == 0.8
    assert [c.color for c in project.channels] == [(255, 0, 0), (0, 255, 0), (0, 100, 255)]
    assert ticks == [(0, 2, "img_2.tif"), (1, 2, "img_10.tif")]
    thumbnails = path.parent / "thumbnails"
    assert [
        (Path(s.thumbnail_path), s.resolution_original_wh, s.resolution_thumbnail_wh)
        for s in project.sections
    ] == [
        (thumbnails / "img_2-thumb.ome.tif", (2500, 500), (2000, 400)),
        (thumbnails / "img_10-thumb.ome.tif", (200, 100), (160, 80)),
    ]
    assert all(Path(s.thumbnail_path).exists() for s in project.sections)
    assert not any(s.alignment.is_registered for s in project.sections)

    # The file holds the finished project, atlas metadata and image sizes included.
    assert Project.load(path) == project
    assert (project.atlas.resolution_um, project.atlas.shape) == (25.0, (528, 320, 456))
    # Only the folders something was written into exist.
    assert sorted(p.name for p in path.parent.iterdir()) == ["My_brain_verso.json", "thumbnails"]


def test_create_project_orders_equal_slice_indices_by_natural_name_then_scene(
    tmp_path: Path, stub_atlas
):
    raw = tmp_path / "raw"
    ten = _tiff(raw / "img_10.tif", 20, 10)
    nine = _tiff(raw / "img_9.tif", 20, 10)

    project, _ = create_project(
        "p", tmp_path, [(ten, 0, 4), (nine, 0, 4)], atlas_name="allen_mouse_25um"
    )

    # img_9 before img_10: natural order, which plain string order would reverse.
    assert [(s.id, Path(s.original_path).name, s.slice_index) for s in project.sections] == [
        ("s001", "img_9.tif", 4),
        ("s002", "img_10.tif", 4),
    ]


def test_create_project_refuses_images_with_the_same_name_before_writing(tmp_path, stub_atlas):
    first = _tiff(tmp_path / "a" / "slice.tif", width=12, height=10)
    second = _tiff(tmp_path / "b" / "Slice.png", width=16, height=10)
    location = tmp_path / "projects"

    with pytest.raises(ImageNameConflictError) as exc:
        create_project(
            "p", location, [(first, 0, 1), (second, 0, 2)], atlas_name="allen_mouse_25um"
        )

    assert exc.value.conflicts == [NameConflict(str(second), str(first), other_added=False)]
    # Plain paths, as the user sees them in the file manager.
    assert f"{second}\n    same name as {first}" in str(exc.value)
    assert not location.exists()


def test_create_project_refuses_an_image_listed_twice(tmp_path, stub_atlas):
    """It used to make two sections sharing one thumbnail and one mask."""
    image = _tiff(tmp_path / "slice.tif", width=12, height=10)
    location = tmp_path / "projects"

    with pytest.raises(ImageNameConflictError, match="Listed twice") as exc:
        create_project("p", location, [(image, 0, 1), (image, 0, 2)], atlas_name="allen_mouse_25um")

    assert exc.value.duplicates == [str(image)]
    assert not location.exists()


def test_create_project_refuses_a_non_empty_folder(tmp_path: Path, offline_atlas):
    """Checked before the atlas metadata, so a script isn't kept waiting for nothing."""
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "keep.txt").write_text("x")
    with pytest.raises(ProjectFolderNotEmptyError):
        create_project(
            "p",
            tmp_path,
            [(_tiff(tmp_path / "a.tif", 10, 10), 0, 1)],
            atlas_name="allen_mouse_25um",
        )
    assert (tmp_path / "p" / "keep.txt").read_text() == "x"


def test_create_project_needs_images(tmp_path: Path, offline_atlas):
    with pytest.raises(ValueError, match="at least one section image"):
        create_project("p", tmp_path, [], atlas_name="allen_mouse_25um")
    assert not (tmp_path / "p").exists()


def test_create_project_fails_when_an_image_size_cannot_be_read(tmp_path: Path, stub_atlas):
    """A project without image sizes can't map pixels to the atlas: fail loudly."""
    good = _tiff(tmp_path / "raw" / "a.tif", 10, 10)
    broken = tmp_path / "raw" / "broken.tif"
    broken.write_text("not an image")

    with pytest.raises(FileNotFoundError, match=r"image size of: broken\.tif$"):
        create_project("p", tmp_path, [(good, 0, 1), (broken, 0, 2)], atlas_name="allen_mouse_25um")
    assert not (tmp_path / "p").exists()  # nothing left in the way of a retry


def test_a_failed_project_in_a_chosen_empty_folder_empties_it_but_keeps_it(
    tmp_path: Path, stub_atlas
):
    chosen = tmp_path / "p"
    chosen.mkdir()
    good = _tiff(tmp_path / "raw" / "a.tif", 10, 10)
    broken = tmp_path / "raw" / "broken.tif"
    broken.write_text("not an image")

    with pytest.raises(FileNotFoundError):
        create_project("p", tmp_path, [(good, 0, 1), (broken, 0, 2)], atlas_name="allen_mouse_25um")

    # The project file and thumbnails/ (with a.tif's working copy) were written
    # before the failure; the folder the user chose stays.
    assert chosen.is_dir()
    assert list(chosen.iterdir()) == []


def test_create_project_refuses_an_unsupported_atlas(tmp_path: Path, offline_atlas):
    """Refused before the metadata fetch (offline would raise otherwise) and before writing."""
    with pytest.raises(UnsupportedAtlasError):
        create_project(
            "p", tmp_path, [(_tiff(tmp_path / "a.tif", 10, 10), 0, 1)], atlas_name="kim_mouse_25um"
        )
    assert not (tmp_path / "p").exists()


def test_create_project_writes_nothing_when_atlas_is_unavailable(tmp_path: Path, offline_atlas):
    """The atlas is checked first, so retrying doesn't hit "folder already exists"."""
    with pytest.raises(AtlasUnavailableError):
        create_project(
            "p",
            tmp_path,
            [(_tiff(tmp_path / "a.tif", 10, 10), 0, 1)],
            atlas_name="allen_mouse_25um",
        )
    assert not (tmp_path / "p").exists()


# --- copy_project_files ("Save project as") -------------------------------------


def _source_project(tmp_path: Path) -> Path:
    """A project folder with one file of every kind; returns the folder."""
    source = tmp_path / "source"
    for relative in (
        "source_verso.json",
        "thumbnails/s1-thumb.ome.tif",
        "masks/s1-slice-mask.png",
        "annotations/cells/points.csv",
        "exports/overlay/s1.png",
    ):
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).write_text(relative)
    return source


def _files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_copy_project_files_copies_what_the_project_owns_but_not_its_exports(tmp_path: Path):
    source = _source_project(tmp_path)
    # A working copy still being written (#132) is not copied.
    (source / "thumbnails" / "s2-thumb.ome.tif.0123abcd.tmp").write_text("half")
    progress: list[tuple[int, int, str]] = []

    folder, project_file = copy_project_files(
        source, "My copy", tmp_path / "out", on_progress=lambda *step: progress.append(step)
    )

    assert folder == tmp_path / "out" / "My_copy"
    assert project_file == folder / "My_copy_verso.json"
    # The project file is the caller's to write, once the project points at the copy.
    assert _files(folder) == [
        "annotations/cells/points.csv",
        "masks/s1-slice-mask.png",
        "thumbnails/s1-thumb.ome.tif",
    ]
    assert (folder / "masks" / "s1-slice-mask.png").read_text() == "masks/s1-slice-mask.png"
    assert [(done, total) for done, total, _name in progress] == [(0, 3), (1, 3), (2, 3)]
    assert len(_files(source)) == 6  # the source is left as it was


def test_copy_project_files_refuses_a_non_empty_folder(tmp_path: Path):
    source = _source_project(tmp_path)
    taken = tmp_path / "out" / "copy"
    taken.mkdir(parents=True)
    (taken / "something.txt").write_text("in the way")

    with pytest.raises(ProjectFolderNotEmptyError):
        copy_project_files(source, "copy", tmp_path / "out")

    assert _files(taken) == ["something.txt"]


def test_a_cancelled_copy_leaves_no_folder_behind(tmp_path: Path):
    source = _source_project(tmp_path)
    asked: list[None] = []

    def cancel_before_the_second_file() -> bool:
        asked.append(None)
        return len(asked) > 1

    with pytest.raises(Cancelled):
        copy_project_files(
            source, "copy", tmp_path / "out", should_cancel=cancel_before_the_second_file
        )

    assert not (tmp_path / "out" / "copy").exists()


def test_a_project_with_no_files_yet_is_copied_as_an_empty_folder(tmp_path: Path):
    (tmp_path / "bare").mkdir()

    folder, _project_file = copy_project_files(tmp_path / "bare", "copy", tmp_path / "out")

    assert folder.is_dir() and _files(folder) == []


# --- create_project_from_quint ------------------------------------------------


def _quint_inputs(tmp_path: Path) -> tuple[Path, dict]:
    """A two-slice VisuAlign JSON and its matched registration images."""
    json_path = tmp_path / "va.json"
    json_path.write_text(
        json.dumps(
            {
                "name": "from-json",
                "target": "allen_mouse_25um",
                "slices": [
                    {
                        "filename": f"IMG_000{i}.png",
                        "nr": i,
                        "width": 100,
                        "height": 80,
                        "anchoring": [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
                    }
                    for i in (1, 2)
                ],
            }
        )
    )
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for i in (1, 2):
        Image.new("RGB", (100, 80)).save(imgs / f"IMG_000{i}.png")
    matched, _ = match_registration_images(json_path, imgs)
    return json_path, matched


def test_create_project_from_quint_refuses_images_with_the_same_name(tmp_path, stub_atlas):
    """The rule holds for every way of creating a project, not only New Project."""
    json_path, matched = _quint_inputs(tmp_path)
    originals = {
        name: str(_tiff(tmp_path / folder / "slice.tif", width=100, height=80))
        for name, folder in zip(matched, ("a", "b"), strict=True)
    }

    with pytest.raises(ImageNameConflictError) as exc:
        create_project_from_quint(
            json_path,
            "Imported",
            tmp_path / "out",
            registration_paths=matched,
            original_paths=originals,
        )

    assert len(exc.value.conflicts) == 1
    assert not (tmp_path / "out").exists()


def test_create_project_from_quint(tmp_path: Path, stub_atlas):
    json_path, matched = _quint_inputs(tmp_path)

    project, path = create_project_from_quint(
        json_path, "Imported", tmp_path / "out", registration_paths=matched
    )

    assert path == tmp_path / "out" / "Imported" / "Imported_verso.json"
    assert project.name == "Imported"
    assert [c.color for c in project.channels] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    assert project.working_scale == 1.0  # 100 px is within the working size
    thumbnails = path.parent / "thumbnails"
    assert [
        (s.id, s.slice_index, Path(s.original_path).name, Path(s.thumbnail_path))
        for s in project.sections
    ] == [
        ("s001", 1, "IMG_0001.png", thumbnails / "IMG_0001-thumb.ome.tif"),
        ("s002", 2, "IMG_0002.png", thumbnails / "IMG_0002-thumb.ome.tif"),
    ]
    for s in project.sections:
        assert Path(s.thumbnail_path).exists()
        assert (s.resolution_original_wh, s.resolution_thumbnail_wh) == ((100, 80), (100, 80))
        # The file's QuickNII-convention plane, as a saved alignment in VERSO's:
        # AP 528 - 160, DV 320 - 228, the AP/DV vector components negated.
        assert s.alignment.registered_anchoring == [0, 368, 92, 456, 0, 0, 0, -320, 0]
    assert Project.load(path) == project
    assert Project.from_dict(json.loads(path.read_text(encoding="utf-8"))).atlas.shape == (
        528,
        320,
        456,
    )


def test_create_project_from_quint_writes_nothing_when_atlas_is_unavailable(
    tmp_path: Path, offline_atlas
):
    json_path, matched = _quint_inputs(tmp_path)
    with pytest.raises(AtlasUnavailableError):
        create_project_from_quint(
            json_path, "Imported", tmp_path / "out", registration_paths=matched
        )
    assert not (tmp_path / "out").exists()
