"""Tests for engine/constants.py — the shared atlas table and folder names."""

from verso.engine.constants import (
    ALLEN_MOUSE_25UM_SHAPE,
    DEFAULT_ATLAS,
    KNOWN_ATLAS_SHAPES,
    KNOWN_ATLASES,
    is_allen_mouse,
    known_atlas_shape,
)


def test_default_atlas_is_first_in_the_pickers():
    assert KNOWN_ATLASES[0] == DEFAULT_ATLAS
    assert known_atlas_shape(DEFAULT_ATLAS) == ALLEN_MOUSE_25UM_SHAPE


def test_every_atlas_with_a_shape_is_offered():
    assert set(KNOWN_ATLAS_SHAPES) <= set(KNOWN_ATLASES)


def test_allen_shapes_scale_with_resolution():
    ap, dv, lr = ALLEN_MOUSE_25UM_SHAPE
    assert known_atlas_shape("allen_mouse_10um") == (ap * 5 // 2, dv * 5 // 2, lr * 5 // 2)
    assert known_atlas_shape("allen_mouse_50um") == (ap // 2, dv // 2, lr // 2)
    assert known_atlas_shape("kim_mouse_25um") is None


def test_is_allen_mouse():
    assert is_allen_mouse("allen_mouse_10um")
    assert not is_allen_mouse("whs_sd_rat_39um")
