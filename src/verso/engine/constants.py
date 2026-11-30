"""Constants shared across the engine and the GUI.

One home for values that used to be copied between modules: the project folder
layout and the table of atlases VERSO knows by name. Pure Python, no imports
from the rest of VERSO, so any module can use it.

Prefer the shape a project stores (``project.atlas.shape``) or a loaded
``AtlasVolume.shape`` over :data:`KNOWN_ATLAS_SHAPES`; the table is for the few
places that have only an atlas name (reading a QuickNII file, the atlas picker).
"""

from __future__ import annotations

# --- Project folder layout -----------------------------------------------------
# Subfolders of a project folder. Each is created by whatever writes the first
# file into it, never up front (see CLAUDE.md, "Project data model").

#: Working-resolution OME-TIFF copies of the section images.
THUMBNAILS_DIRNAME = "thumbnails"
#: Slice masks (1-bit PNG), one per section.
MASKS_DIRNAME = "masks"
#: Point series and area annotations, one folder each.
ANNOTATIONS_DIRNAME = "annotations"
#: Export outputs (warped images, stacks, quantification tables).
EXPORTS_DIRNAME = "exports"

# --- Working resolution -------------------------------------------------------

#: Working-copy scale used when no image dimensions could be read; a new project
#: derives its own ``working_scale`` from its largest image instead.
WORKING_SCALE: float = 0.2

# --- Atlases -------------------------------------------------------------------

#: Atlas assumed when a QuickNII file names none; first in the atlas pickers.
DEFAULT_ATLAS = "allen_mouse_25um"

#: Voxel shape ``(AP, DV, LR)`` of the Allen mouse CCFv3 25 µm atlas. DeepSlice
#: always predicts in this grid, whatever atlas the project uses.
ALLEN_MOUSE_25UM_SHAPE: tuple[int, int, int] = (528, 320, 456)

#: BrainGlobe annotation-volume shape ``(AP, DV, LR)`` for the atlases whose
#: QuickNII/VisuAlign axis convention VERSO can convert without loading them.
KNOWN_ATLAS_SHAPES: dict[str, tuple[int, int, int]] = {
    "allen_mouse_25um": ALLEN_MOUSE_25UM_SHAPE,
    "allen_mouse_10um": (1320, 800, 1140),
    "allen_mouse_50um": (264, 160, 228),
}

#: BrainGlobe atlases offered in the atlas pickers, default first. Every name
#: must exist in BrainGlobe (``brainglobe_atlasapi.list_atlases``).
KNOWN_ATLASES: tuple[str, ...] = (
    "allen_mouse_25um",
    "allen_mouse_10um",
    "allen_mouse_50um",
    "kim_mouse_25um",
)


def known_atlas_shape(atlas_name: str) -> tuple[int, int, int] | None:
    """Return the ``(AP, DV, LR)`` shape of a known atlas, or None.

    Args:
        atlas_name: BrainGlobe atlas name, e.g. ``"allen_mouse_25um"``.

    Returns:
        The shape from :data:`KNOWN_ATLAS_SHAPES`, or None for any other atlas.
    """
    return KNOWN_ATLAS_SHAPES.get(atlas_name)


def is_allen_mouse(atlas_name: str) -> bool:
    """Whether ``atlas_name`` is an Allen mouse CCF atlas, at any resolution.

    Args:
        atlas_name: BrainGlobe atlas name.

    Returns:
        True for ``allen_mouse_*`` atlases.
    """
    return atlas_name.startswith("allen_mouse")
