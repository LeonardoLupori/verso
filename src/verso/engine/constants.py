"""Constants shared across the engine and the GUI.

One home for values that used to be copied between modules: the project folder
layout and the table of atlases VERSO knows by name. Pure Python, no imports
from the rest of VERSO, so any module can use it.

Prefer the shape a project stores (``project.atlas.shape``) or a loaded
``AtlasVolume.shape`` over :data:`KNOWN_ATLAS_SHAPES`; the table is for the few
places that have only an atlas name (reading a QuickNII file, the atlas picker).
"""

from __future__ import annotations

from dataclasses import dataclass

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

#: Voxel shape ``(AP, DV, LR)`` of the Allen mouse CCFv3 25 µm grid. DeepSlice's
#: mouse model predicts on it, the elastix anchor lines are traced on it, and the
#: 25 µm registry entry uses it.
ALLEN_MOUSE_25UM_SHAPE: tuple[int, int, int] = (528, 320, 456)


@dataclass(frozen=True)
class SupportedAtlas:
    """An atlas VERSO supports, and which atlas-dependent features it can use.

    Attributes:
        name: BrainGlobe atlas name.
        label: Text shown in the atlas picker.
        shape: Annotation-volume shape ``(AP, DV, LR)`` in voxels, known without
            loading the atlas.
        ccf_space: The atlas is in Allen CCFv3 space with the CCFv3 extent, so
            data on the CCFv3 25 µm grid (DeepSlice output, the elastix anchor
            lines) maps onto it by a per-axis shape ratio.
        allen_terminology: The annotation uses the Allen structure hierarchy and
            IDs, which region grouping above the finest level relies on.
        visualign_target: VisuAlign's ``.cutlas`` identifier for this atlas, or
            None if VisuAlign has no such atlas.
    """

    name: str
    label: str
    shape: tuple[int, int, int]
    ccf_space: bool
    allen_terminology: bool
    visualign_target: str | None


#: Every atlas VERSO supports, default first. A feature that depends on a
#: property of the atlas reads the capability fields, never the name. To add an
#: atlas: check its BrainGlobe manifest (space, template, terminology, shape,
#: orientation, symmetry), set its capabilities honestly, and add tests.
SUPPORTED_ATLASES: tuple[SupportedAtlas, ...] = (
    SupportedAtlas(
        name="allen_mouse_25um",
        label="Allen mouse CCFv3 · 25 µm",
        shape=ALLEN_MOUSE_25UM_SHAPE,
        ccf_space=True,
        allen_terminology=True,
        visualign_target="ABA_Mouse_CCFv3_2017_25um.cutlas",
    ),
    SupportedAtlas(
        name="allen_mouse_10um",
        label="Allen mouse CCFv3 · 10 µm",
        shape=(1320, 800, 1140),
        ccf_space=True,
        allen_terminology=True,
        visualign_target="ABA_Mouse_CCFv3_2017_10um.cutlas",
    ),
    SupportedAtlas(
        name="allen_mouse_50um",
        label="Allen mouse CCFv3 · 50 µm",
        shape=(264, 160, 228),
        ccf_space=True,
        allen_terminology=True,
        visualign_target="ABA_Mouse_CCFv3_2017_50um.cutlas",
    ),
)

#: Atlas assumed when a QuickNII file names none; first in the atlas picker.
DEFAULT_ATLAS = SUPPORTED_ATLASES[0].name


class UnsupportedAtlasError(ValueError):
    """Raised for an atlas that is not in :data:`SUPPORTED_ATLASES`, or whose
    BrainGlobe metadata does not match its entry there."""


def supported_atlas(atlas_name: str) -> SupportedAtlas:
    """Return the registry entry for ``atlas_name``.

    Reads :data:`SUPPORTED_ATLASES` on every call, so a test can replace it.

    Args:
        atlas_name: BrainGlobe atlas name, e.g. ``"allen_mouse_25um"``.

    Returns:
        The matching :class:`SupportedAtlas`.

    Raises:
        UnsupportedAtlasError: If VERSO does not support the atlas.
    """
    for atlas in SUPPORTED_ATLASES:
        if atlas.name == atlas_name:
            return atlas
    names = ", ".join(a.name for a in SUPPORTED_ATLASES)
    raise UnsupportedAtlasError(f"Atlas {atlas_name!r} is not supported. VERSO supports: {names}.")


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
