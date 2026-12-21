"""In-place operations on a VERSO project.

Serialization itself lives on the data model (``Project.save`` / ``Project.load``).
This module holds helpers that augment a project: derived metadata (image sizes,
atlas resolution/shape) and styling (channel colors, control-point style)
imported from another project.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from verso.engine.constants import UnsupportedAtlasError, supported_atlas
from verso.engine.model.project import AtlasRef, Project

if TYPE_CHECKING:
    from verso.engine.model.project import Section

_log = logging.getLogger(__name__)


class AtlasUnavailableError(RuntimeError):
    """The reference atlas could not be obtained (e.g. offline first download)."""


def _resolve(path: str, project_dir: Path) -> Path:
    """Resolve a stored artifact path against the project directory.

    Absolute paths (e.g. ``original_path``) are used as-is; relative paths
    (e.g. a ``thumbnails/…`` ``thumbnail_path``) are joined to ``project_dir``.
    """
    p = Path(path)
    return p if p.is_absolute() else project_dir / p


def atlas_ref(atlas_name: str) -> AtlasRef:
    """An :class:`AtlasRef` for ``atlas_name`` with its resolution and shape filled in.

    Projects store both so the project file is self-contained for pixel <->
    atlas voxel mapping. They come from the atlas's BrainGlobe metadata
    (:func:`~verso.engine.atlas.atlas_metadata`), which on first use downloads
    the atlas manifest but not its volumes.

    Args:
        atlas_name: BrainGlobe atlas name, e.g. ``"allen_mouse_25um"``.

    Raises:
        UnsupportedAtlasError: If VERSO does not support the atlas (checked
            before anything is fetched), or if BrainGlobe reports a shape other
            than the one VERSO's atlas registry records for it.
        AtlasUnavailableError: If the metadata cannot be obtained (e.g. the atlas
            is not cached locally and cannot be downloaded).
    """
    from verso.engine.atlas import atlas_metadata

    expected_shape = supported_atlas(atlas_name).shape
    try:
        resolution_um, shape = atlas_metadata(atlas_name)
    except Exception as exc:
        raise AtlasUnavailableError(
            f"Cannot read the metadata of atlas {atlas_name!r}: {exc}"
        ) from exc
    if shape != expected_shape:
        # The registry shape drives the QuickNII axis conversion and the
        # DeepSlice rescale; a mismatch would make both silently wrong.
        raise UnsupportedAtlasError(
            f"BrainGlobe reports shape {shape} for atlas {atlas_name!r}, "
            f"but VERSO expects {expected_shape}."
        )
    return AtlasRef(name=atlas_name, resolution_um=resolution_um, shape=shape)


def fill_section_dimensions(
    sections: Iterable[Section], project_dir: Path, working_scale: float
) -> list[str]:
    """Record the original and working image sizes of sections that lack them.

    Section by section: one image that can't be read doesn't stop the others.
    Sections whose sizes are already set are left alone, so this is cheap to
    call on every project load.

    Args:
        sections: Sections to fill in place.
        project_dir: Directory containing the project file.
        working_scale: The project's ``working_scale``, used if a working copy
            has to be regenerated.

    Returns:
        Ids of the sections that still lack a size (image missing or unreadable).
    """
    failed: list[str] = []
    for section in sections:
        try:
            _fill_dimensions(section, Path(project_dir), working_scale)
        except Exception:
            _log.warning("Cannot read the image size of section %s", section.id, exc_info=True)
            failed.append(section.id)
    return failed


def _fill_dimensions(section: Section, project_dir: Path, working_scale: float) -> None:
    """Fill one section's unset image sizes; raise if an image can't be read."""
    from verso.engine.io.image_io import ensure_working_copy, image_dimensions

    if min(section.resolution_original_wh) <= 0:
        orig = _resolve(section.original_path, project_dir)
        if not orig.exists():
            raise FileNotFoundError(
                f"Cannot populate dimensions for section {section.id!r}: "
                f"original image not found at {orig}"
            )
        section.resolution_original_wh = image_dimensions(orig, section.scene_index)
    if min(section.resolution_thumbnail_wh) <= 0:
        thumb = _resolve(section.thumbnail_path, project_dir)
        if thumb.exists():
            section.resolution_thumbnail_wh = image_dimensions(thumb)
            return
        # Regenerate the working copy from the original if the thumbnail is
        # absent (e.g. generation was skipped at import). It may land at a
        # different (canonical) path, so take the size from the image itself.
        working = ensure_working_copy(section, working_scale)
        if working is None:
            raise FileNotFoundError(
                f"Cannot populate dimensions for section {section.id!r}: "
                f"thumbnail missing and could not be regenerated from "
                f"{_resolve(section.original_path, project_dir)}"
            )
        section.resolution_thumbnail_wh = (int(working.shape[1]), int(working.shape[0]))


def import_project_styling(target: Project, source: Project) -> None:
    """Copy color and styling settings from *source* into *target* in place.

    Imports:
      - Per-channel ``color``, ``scale``, ``gamma``, ``visible``, matched by position
        (index). Channel ``name`` is preserved on the target. Channels past
        the end of either list are left untouched.
      - Control-point style: ``cp_size``, ``cp_shape``, ``cp_color``.

    Args:
        target: Project to update in place.
        source: Project whose styling is read.
    """
    overlap = min(len(target.channels), len(source.channels))
    for i in range(overlap):
        src = source.channels[i]
        tgt = target.channels[i]
        tgt.color = src.color
        tgt.scale = src.scale
        tgt.gamma = src.gamma
        tgt.visible = src.visible

    target.cp_size = source.cp_size
    target.cp_shape = source.cp_shape
    target.cp_color = source.cp_color
