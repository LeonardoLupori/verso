"""Builders shared by the engine and GUI tests.

Import with ``from fakes import fake_atlas, make_section``. pytest puts
``tests/`` on ``sys.path`` (``pythonpath`` in pyproject.toml).

- :func:`fake_atlas` builds an :class:`AtlasVolume` from small arrays, so tests
  need no BrainGlobe download.
- :func:`make_section` builds a :class:`Section` with sensible defaults; pass
  only what the test is about.
- :func:`make_project` builds a :class:`Project` on the default atlas.
- :func:`register_atlas` adds a supported atlas with some capabilities changed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from verso.engine import constants
from verso.engine.atlas import AtlasVolume
from verso.engine.model.alignment import Alignment, ControlPoint, WarpState
from verso.engine.model.project import (
    AtlasRef,
    Preprocessing,
    Project,
    Section,
    thumbnail_filename,
)

#: A coronal plane through the middle of the Allen mouse 25 µm atlas.
CORONAL_25UM: list[float] = [0.0, 264.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]

#: Shape ``(AP, DV, LR)`` of :func:`small_atlas`.
SMALL_SHAPE: tuple[int, int, int] = (40, 30, 20)
#: A coronal plane inside :func:`small_atlas`.
SMALL_CORONAL: list[float] = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0]


def fake_atlas(
    annotation: np.ndarray | None = None,
    *,
    shape: tuple[int, int, int] = (8, 6, 10),
    reference: np.ndarray | None = None,
    hemispheres: np.ndarray | None = None,
    color_dict: dict[int, tuple[int, int, int]] | None = None,
    structures: dict[int, dict[str, Any]] | None = None,
    resolution_um: float | None = None,
    atlas_name: str | None = None,
) -> AtlasVolume:
    """Return an :class:`AtlasVolume` backed by the given arrays.

    Skips ``__init__`` (which loads a BrainGlobe atlas) and sets only what is
    given; methods that need a missing array raise ``AttributeError``.

    Args:
        annotation: ``(AP, DV, LR)`` region ids. Defaults to zeros of ``shape``.
        shape: Shape of the default annotation.
        reference: Template volume; sets the gray scale factor too.
        hemispheres: Hemisphere volume, 1 = left and 2 = right as in BrainGlobe.
        color_dict: Region id to RGB.
        structures: BrainGlobe-style structure table (``acronym``, ``name``,
            ``structure_id_path``), exposed as ``atlas._bg.structures``.
        resolution_um: Voxel size in µm.
        atlas_name: BrainGlobe name, which the window compares with the
            project's atlas.
    """
    atlas = object.__new__(AtlasVolume)
    atlas._annotation = (
        np.zeros(shape, dtype=np.int32) if annotation is None else np.asarray(annotation)
    )
    if reference is not None:
        atlas._reference = reference
        ref_max = float(reference.max())
        atlas._reference_scale = 255.0 / ref_max if ref_max > 0 else 1.0
    if hemispheres is not None:
        atlas._hemispheres = hemispheres
        atlas._left_val = 1
        atlas._right_val = 2
    if color_dict is not None:
        atlas._color_dict = color_dict
    if structures is not None:
        atlas._bg = SimpleNamespace(structures=structures)
    if resolution_um is not None:
        atlas.resolution_um = resolution_um
    if atlas_name is not None:
        atlas.atlas_name = atlas_name
    return atlas


def small_atlas() -> AtlasVolume:
    """A :data:`SMALL_SHAPE` stand-in for the default atlas with one coloured region.

    It has a template and colours, so overlays really render; a window that
    already holds it starts no atlas download.
    """
    return fake_atlas(
        np.ones(SMALL_SHAPE, np.int32),
        reference=np.full(SMALL_SHAPE, 100, np.uint8),
        color_dict={1: (200, 50, 50)},
        resolution_um=25.0,
        atlas_name=constants.DEFAULT_ATLAS,
    )


def make_project(*sections: Section, **fields: Any) -> Project:
    """Return a :class:`Project` named ``"p"`` on the default atlas holding ``sections``.

    ``fields`` are passed on to :class:`Project` and override those defaults.
    """
    fields.setdefault("name", "p")
    fields.setdefault("atlas", AtlasRef(name=constants.DEFAULT_ATLAS))
    return Project(sections=list(sections), **fields)


def register_atlas(monkeypatch, **changes: Any) -> constants.SupportedAtlas:
    """Add a supported atlas: the default atlas renamed, with ``changes`` applied.

    Every real atlas has every atlas-dependent capability, so a test of a
    capability check turns off only that capability through ``changes`` (for
    example ``ccf_space=False``).
    """
    entry = dataclasses.replace(
        constants.SUPPORTED_ATLASES[0], name="test_atlas", label="Test atlas", **changes
    )
    monkeypatch.setattr(constants, "SUPPORTED_ATLASES", (*constants.SUPPORTED_ATLASES, entry))
    return entry


def make_section(
    sid: str = "s1",
    slice_index: int = 1,
    *,
    original_path: str | None = None,
    thumbnail_path: str | None = None,
    scene_index: int = 0,
    flip_h: bool = False,
    flip_v: bool = False,
    mask_path: str | None = None,
    plane: Sequence[float] | None = None,
    saved: bool = True,
    cps: Sequence[ControlPoint] = (),
    work: tuple[int, int] = (40, 30),
    full: tuple[int, int] = (400, 300),
) -> Section:
    """Return a :class:`Section` for tests.

    Args:
        sid: Section id; also names the default image paths.
        slice_index: Position along the interpolation axis.
        original_path: Defaults to ``"{sid}.tif"``.
        thumbnail_path: Defaults to the canonical name, in ``thumbnails/``.
        scene_index: Scene within a multi-scene file.
        flip_h: Horizontal flip in Prep.
        flip_v: Vertical flip in Prep.
        mask_path: Slice mask path.
        plane: Anchoring. None leaves the section unaligned.
        saved: With ``plane``, True gives a saved COMPLETE alignment; False an
            unsaved automatic proposal, as series interpolation makes.
        cps: Control points.
        work: Working-resolution ``(w, h)``; not square, so a swap shows.
            ``(0, 0)`` is an unknown size.
        full: Original-resolution ``(w, h)``.
    """
    alignment = Alignment()
    if plane is not None:
        if saved:
            alignment = Alignment.from_plane(list(plane))
        else:
            alignment.set_auto_proposal(list(plane), source="series_interpolation")
    if original_path is None:
        original_path = f"{sid}.tif"
    if thumbnail_path is None:
        thumbnail_path = f"thumbnails/{thumbnail_filename(original_path, scene_index)}"
    return Section(
        id=sid,
        slice_index=slice_index,
        original_path=original_path,
        thumbnail_path=thumbnail_path,
        scene_index=scene_index,
        resolution_original_wh=full,
        resolution_thumbnail_wh=work,
        preprocessing=Preprocessing(
            flip_horizontal=flip_h, flip_vertical=flip_v, slice_mask_path=mask_path
        ),
        alignment=alignment,
        warp=WarpState(control_points=list(cps)),
    )
