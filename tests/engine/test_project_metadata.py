"""Tests for project_metadata: atlas metadata and image sizes recorded at creation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from fakes import make_project, make_section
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
    from verso.engine.io.project_metadata import fill_section_dimensions

    _write_tiff(tmp_path / "a.tif", 300, 200)
    good = make_section(
        "s001",
        original_path=str(tmp_path / "a.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "a.ome.tif"),
        work=(0, 0),
        full=(0, 0),
    )
    missing = make_section(
        "s002", original_path=str(tmp_path / "gone.tif"), work=(0, 0), full=(0, 0)
    )
    done = make_section("s003", original_path="never-read.tif", work=(5, 4), full=(50, 40))

    failed = fill_section_dimensions([good, missing, done], tmp_path, 0.5)

    assert failed == ["s002"]
    assert good.resolution_original_wh == (300, 200)
    assert good.resolution_thumbnail_wh == (150, 100)
    assert done.resolution_thumbnail_wh == (5, 4)


def test_import_project_styling_copies_channel_display_and_control_point_style() -> None:
    """By channel position; names and channels without a counterpart stay."""
    from verso.engine.io.project_metadata import import_project_styling
    from verso.engine.model.project import ChannelSpec

    target = make_project(
        name="target",
        channels=[
            ChannelSpec(name="DAPI", color=(1, 2, 3), scale=1.0, gamma=1.5, visible=True),
            ChannelSpec(name="GFP", color=(4, 5, 6), scale=1.0, visible=True),
            ChannelSpec(name="RFP", color=(7, 8, 9), scale=0.9, visible=True),
        ],
    )
    source = make_project(
        name="source",
        channels=[
            ChannelSpec(name="a", color=(10, 20, 30), scale=0.4, gamma=2.5, visible=False),
            ChannelSpec(name="b", color=(40, 50, 60), scale=0.7, visible=True),
        ],
        cp_size=17,
        cp_shape="Cross",
        cp_color="#123456",
        working_scale=0.5,
    )

    import_project_styling(target, source)

    # (gamma is not asserted: the function's docstring does not list it, and it
    # is not copied today.)
    assert [(c.name, c.color, c.scale, c.visible) for c in target.channels] == [
        ("DAPI", (10, 20, 30), 0.4, False),
        ("GFP", (40, 50, 60), 0.7, True),
        ("RFP", (7, 8, 9), 0.9, True),
    ]
    assert (target.cp_size, target.cp_shape, target.cp_color) == (17, "Cross", "#123456")
    assert (target.name, target.working_scale) == ("target", 0.2)  # nothing else is copied

    # A source with more channels than the target adds none.
    import_project_styling(source, target)
    assert [c.name for c in source.channels] == ["a", "b"]
