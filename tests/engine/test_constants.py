"""Tests for engine/constants.py — the supported-atlas registry."""

import pytest

from verso.engine import constants
from verso.engine.constants import (
    SUPPORTED_ATLASES,
    UnsupportedAtlasError,
    supported_atlas,
)


def test_supported_atlas_returns_the_entry():
    atlas = supported_atlas("allen_mouse_10um")
    assert atlas.shape == (1320, 800, 1140)
    assert atlas.ccf_space and atlas.allen_terminology


@pytest.mark.parametrize("name", ["kim_mouse_25um", ""])
def test_supported_atlas_refuses_other_atlases(name):
    with pytest.raises(UnsupportedAtlasError, match="allen_mouse_25um, allen_mouse_10um"):
        supported_atlas(name)


def test_supported_atlas_reads_the_registry_at_call_time(monkeypatch):
    """Tests replace the registry to exercise capability checks."""
    monkeypatch.setattr(constants, "SUPPORTED_ATLASES", SUPPORTED_ATLASES[:1])
    with pytest.raises(UnsupportedAtlasError):
        supported_atlas("allen_mouse_10um")
