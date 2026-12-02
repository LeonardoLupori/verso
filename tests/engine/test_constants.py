"""Tests for engine/constants.py — the supported-atlas registry."""

import pytest

from verso.engine import constants
from verso.engine.constants import (
    DEFAULT_ATLAS,
    SUPPORTED_ATLASES,
    UnsupportedAtlasError,
    supported_atlas,
)


def test_supported_atlases():
    # Adding an atlas is a deliberate decision: check its manifest, set its
    # capabilities, then extend this list.
    assert [a.name for a in SUPPORTED_ATLASES] == [
        "allen_mouse_25um",
        "allen_mouse_10um",
        "allen_mouse_50um",
    ]


def test_default_atlas_is_first():
    assert SUPPORTED_ATLASES[0].name == DEFAULT_ATLAS


def test_supported_atlas_returns_the_entry():
    atlas = supported_atlas("allen_mouse_10um")
    assert atlas.shape == (1320, 800, 1140)
    assert atlas.ccf_space and atlas.allen_terminology


@pytest.mark.parametrize("name", ["kim_mouse_25um", "whs_sd_rat_39um", ""])
def test_supported_atlas_refuses_other_atlases(name):
    with pytest.raises(UnsupportedAtlasError, match="allen_mouse_25um, allen_mouse_10um"):
        supported_atlas(name)


def test_supported_atlas_reads_the_registry_at_call_time(monkeypatch):
    """Tests replace the registry to exercise capability checks."""
    monkeypatch.setattr(constants, "SUPPORTED_ATLASES", SUPPORTED_ATLASES[:1])
    with pytest.raises(UnsupportedAtlasError):
        supported_atlas("allen_mouse_10um")
