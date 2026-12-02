"""Tests for project_metadata: atlas metadata and image sizes recorded at creation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from verso.engine.constants import UnsupportedAtlasError
from verso.engine.io.project_metadata import AtlasUnavailableError, atlas_ref
from verso.engine.model.project import AtlasRef


def _write_tiff(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))


class _ManifestOnlyAtlas:
    """BrainGlobeAtlas stand-in: metadata from the manifest, volumes off limits."""

    def __init__(self, name: str, check_latest: bool = True) -> None:
        self.resolution = (25.0, 25.0, 25.0)
        self.shape = (528, 320, 456)

    def __getattr__(self, attr: str):
        raise AssertionError(f"atlas_ref read {attr!r}, which downloads atlas data")


def test_atlas_ref_reads_the_manifest_not_the_volumes(monkeypatch) -> None:
    """Creating a project must not download or load the atlas volumes (#66)."""
    fake = SimpleNamespace(BrainGlobeAtlas=_ManifestOnlyAtlas)
    monkeypatch.setitem(sys.modules, "brainglobe_atlasapi", fake)

    assert atlas_ref("allen_mouse_25um") == AtlasRef(
        name="allen_mouse_25um", resolution_um=25.0, shape=(528, 320, 456)
    )


def test_atlas_ref_raises_atlas_unavailable_when_metadata_fails(monkeypatch) -> None:
    """Offline on first use is an AtlasUnavailableError, which the GUI explains."""

    def _offline(name: str):
        raise ConnectionError("no internet")

    monkeypatch.setattr("verso.engine.atlas.atlas_metadata", _offline)
    with pytest.raises(AtlasUnavailableError, match="no internet"):
        atlas_ref("allen_mouse_25um")


def test_atlas_ref_refuses_an_unsupported_atlas_before_fetching(monkeypatch) -> None:
    def _no_fetch(name: str):
        raise AssertionError("fetched metadata for an unsupported atlas")

    monkeypatch.setattr("verso.engine.atlas.atlas_metadata", _no_fetch)
    with pytest.raises(UnsupportedAtlasError, match="allen_mouse_25um"):
        atlas_ref("kim_mouse_25um")


def test_atlas_ref_refuses_a_shape_other_than_the_registry(monkeypatch) -> None:
    """The registry shape drives QuickNII conversion and the DeepSlice rescale."""
    monkeypatch.setattr("verso.engine.atlas.atlas_metadata", lambda name: (25.0, (530, 320, 456)))
    with pytest.raises(UnsupportedAtlasError, match="530, 320, 456"):
        atlas_ref("allen_mouse_25um")


def test_fill_section_dimensions_fills_each_section_it_can(tmp_path: Path) -> None:
    """Add images relies on this (#75): one bad image doesn't stop the rest."""
    from fakes import make_section
    from verso.engine.io.project_metadata import fill_section_dimensions

    _write_tiff(tmp_path / "a.tif", 300, 200)
    good = make_section(
        "s001",
        original_path=str(tmp_path / "a.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "a.ome.tif"),
    )
    missing = make_section("s002", original_path=str(tmp_path / "gone.tif"))
    done = make_section("s003", original_path="never-read.tif", work=(5, 4), full=(50, 40))

    failed = fill_section_dimensions([good, missing, done], tmp_path, 0.5)

    assert failed == ["s002"]
    assert good.resolution_original_wh == (300, 200)
    assert good.resolution_thumbnail_wh == (150, 100)
    assert done.resolution_thumbnail_wh == (5, 4)
