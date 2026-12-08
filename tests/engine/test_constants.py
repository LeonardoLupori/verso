"""Tests for engine/constants.py — the supported-atlas registry."""

import pytest

from verso.engine.constants import (
    SUPPORTED_ATLASES,
    UnsupportedAtlasError,
    supported_atlas,
)


@pytest.mark.parametrize("atlas", SUPPORTED_ATLASES, ids=lambda atlas: atlas.name)
def test_supported_atlas_returns_the_entry(atlas):
    assert supported_atlas(atlas.name) is atlas


@pytest.mark.parametrize("name", ["kim_mouse_25um", ""])
def test_supported_atlas_refuses_other_atlases(name):
    with pytest.raises(UnsupportedAtlasError, match="allen_mouse_25um, allen_mouse_10um"):
        supported_atlas(name)
