"""Tests for engine/project_setup.py — creating a project folder from images or QuickNII."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from verso.engine.constants import UnsupportedAtlasError
from verso.engine.io.project_metadata import AtlasUnavailableError
from verso.engine.io.quint_import import match_registration_images
from verso.engine.model.project import Project
from verso.engine.project_setup import (
    ProjectFolderNotEmptyError,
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
    tifffile.imwrite(str(path), np.zeros((height, width, channels), dtype=np.uint8))
    return path


# --- naming -------------------------------------------------------------------


def test_slug_and_paths():
    assert slugify_project_name("  My brain: v2 ") == "My_brain_v2"
    assert slugify_project_name("///") == "project"
    folder, file = project_paths("/data", "My brain")
    assert folder == Path("/data/My_brain")
    assert file == Path("/data/My_brain/My_brain_verso.json")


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
    assert fluo[2].color == (0, 100, 255)
    assert default_channel_specs([], ".tif") == []


def test_seed_channels_skips_missing_images(tmp_path: Path):
    project = Project.from_dict(
        {
            "name": "t",
            "atlas": {"name": "allen_mouse_25um"},
            "sections": [
                {
                    "id": "s001",
                    "slice_index": 1,
                    "original_path": str(tmp_path / "gone.tif"),
                    "thumbnail_path": "",
                },
                {
                    "id": "s002",
                    "slice_index": 2,
                    "original_path": str(_tiff(tmp_path / "b.tif", 20, 10, channels=2)),
                    "thumbnail_path": "",
                },
            ],
        }
    )
    assert seed_channels(project)
    assert len(project.channels) == 2


def test_seed_channels_without_images_leaves_channels(tmp_path: Path):
    project = Project.from_dict(
        {
            "name": "t",
            "atlas": {"name": "allen_mouse_25um"},
            "sections": [
                {"id": "s001", "slice_index": 1, "original_path": "nope.tif", "thumbnail_path": ""}
            ],
        }
    )
    assert not seed_channels(project)
    assert project.channels == []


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
    a = _tiff(raw / "img_2.tif", 400, 300)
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
    assert len(project.channels) == 3
    assert len(ticks) == 2
    for s in project.sections:
        assert Path(s.thumbnail_path).exists()
        assert Path(s.thumbnail_path).parent == path.parent / "thumbnails"
        assert s.resolution_original_wh != (0, 0)

    saved = Project.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert saved.atlas.shape == (528, 320, 456)
    assert saved.working_scale == project.working_scale > 0
    # Only the folders something was written into exist.
    assert sorted(p.name for p in path.parent.iterdir()) == ["My_brain_verso.json", "thumbnails"]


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


def test_create_project_needs_images(tmp_path: Path):
    with pytest.raises(ValueError):
        create_project("p", tmp_path, [], atlas_name="allen_mouse_25um")
    assert not (tmp_path / "p").exists()


def test_create_project_fails_when_an_image_size_cannot_be_read(
    tmp_path: Path, stub_atlas, monkeypatch
):
    """A project without image sizes can't map pixels to the atlas: fail loudly."""
    monkeypatch.setattr(
        "verso.engine.project_setup.fill_section_dimensions",
        lambda sections, folder, scale: [sections[0].id],
    )
    with pytest.raises(FileNotFoundError, match=r"a\.tif"):
        create_project(
            "p",
            tmp_path,
            [(_tiff(tmp_path / "a.tif", 10, 10), 0, 1)],
            atlas_name="allen_mouse_25um",
        )
    assert not (tmp_path / "p").exists()  # nothing left in the way of a retry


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


def test_create_project_from_quint(tmp_path: Path, stub_atlas):
    json_path, matched = _quint_inputs(tmp_path)

    project, path = create_project_from_quint(
        json_path, "Imported", tmp_path / "out", registration_paths=matched
    )

    assert path == tmp_path / "out" / "Imported" / "Imported_verso.json"
    assert project.name == "Imported"
    assert [s.id for s in project.sections] == ["s001", "s002"]
    assert [c.color for c in project.channels] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    assert all(Path(s.thumbnail_path).exists() for s in project.sections)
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
