from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verso.engine.constants import (
    MASKS_DIRNAME,
    THUMBNAILS_DIRNAME,
    WORKING_SCALE,
    supported_atlas,
)
from verso.engine.export_rules import ExportRules
from verso.engine.model.alignment import Alignment, WarpState
from verso.engine.model.elastix import ElastixParams

DEFAULT_PROJECT_FILENAME = "project-verso.json"

# Project-schema version, stamped on every saved file.
SCHEMA_VERSION = "1.0"

# Mapping between the stored axis-name field and the anchoring voxel axis index.
# Anchoring voxel space ordering is (LR=0, AP=1, DV=2); "ML" is the storage name
# for the mediolateral / LR axis.
AXIS_NAME_TO_INDEX: dict[str, int] = {"AP": 1, "ML": 0, "DV": 2}
AXIS_INDEX_TO_NAME: dict[int, str] = {v: k for k, v in AXIS_NAME_TO_INDEX.items()}
# Slicing orientation used in the New Project dialog. Each orientation declares
# which atlas axis the cutting series runs along (= which axis interpolation
# should target).
SLICING_ORIENTATION_TO_AXIS: dict[str, str] = {
    "coronal": "AP",
    "sagittal": "ML",
    "horizontal": "DV",
}
# Reverse of the above: atlas axis name → slicing-orientation label.
AXIS_TO_SLICING_ORIENTATION: dict[str, str] = {v: k for k, v in SLICING_ORIENTATION_TO_AXIS.items()}


def write_project_json(data: dict[str, Any], path: Path) -> None:
    """Write a project dict (the output of :meth:`Project.to_dict`) to ``path``.

    The text goes to a temporary file next to ``path`` that then replaces it, so
    a write that fails leaves the previous file as it was.
    """
    text = json.dumps(data, indent=2)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())  # on disk before it replaces the good file
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _default(cls: type, name: str) -> Any:
    """Return the declared default of dataclass field ``name`` of ``cls``.

    ``from_dict`` methods use this for keys missing from older project files, so
    each default is written once, on the field.
    """
    return cls.__dataclass_fields__[name].default


@dataclass
class AtlasRef:
    """Reference to a brainglobe atlas.

    ``resolution_um`` (isotropic, microns per voxel) and ``shape`` (voxel
    dimensions in BrainGlobe's ``(AP, DV, LR)`` order) are cached here so the
    project file is self-contained for coordinate work without re-fetching the
    atlas. :func:`~verso.engine.io.project_metadata.atlas_ref` fills them when a
    project is created.
    """

    name: str
    source: str = "brainglobe"
    resolution_um: float = 0.0
    shape: tuple[int, int, int] = (0, 0, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AtlasRef:
        raw_shape = d.get("shape") or (0, 0, 0)
        return cls(
            name=d["name"],
            source=d.get("source", _default(cls, "source")),
            resolution_um=float(d.get("resolution_um", _default(cls, "resolution_um"))),
            shape=(int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2])),
        )


@dataclass
class ChannelSpec:
    """Per-channel display settings, shared across all sections in a project."""

    name: str
    color: tuple[int, int, int] = (255, 255, 255)
    scale: float = 1.0
    gamma: float = 1.0
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChannelSpec:
        color = d.get("color", _default(cls, "color"))
        return cls(
            name=d["name"],
            color=(int(color[0]), int(color[1]), int(color[2])),
            scale=float(d.get("scale", _default(cls, "scale"))),
            gamma=float(d.get("gamma", _default(cls, "gamma"))),
            visible=bool(d.get("visible", _default(cls, "visible"))),
        )


@dataclass
class Preprocessing:
    """Non-destructive preprocessing parameters stored per section.

    ``slice_mask_path`` is the section's slice-mask file, or ``None`` when it has
    no saved mask. It is not written to the project file: see
    :meth:`Project.use_folder`.
    """

    flip_horizontal: bool = False
    flip_vertical: bool = False
    slice_mask_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"flip_horizontal": self.flip_horizontal, "flip_vertical": self.flip_vertical}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Preprocessing:
        # Other keys (e.g. a ``slice_mask_path`` stored by earlier versions) are ignored.
        return cls(
            flip_horizontal=d.get("flip_horizontal", False),
            flip_vertical=d.get("flip_vertical", False),
        )


def image_file_stem(path: str | Path, scene_index: int) -> str:
    """Stem that names every file VERSO derives from one image.

    The image's stem, plus ``-scene{NN}`` when the scene index is non-zero
    (further scenes of a multi-scene container such as CZI). Single-image files
    are scene 0 and keep their plain stem.

    Args:
        path: The source image path.
        scene_index: The scene within the file; ``0`` for single-image formats.

    Returns:
        The stem, e.g. ``"brain_s012"`` or ``"slide07-scene01"``.
    """
    stem = Path(path).stem
    return f"{stem}-scene{scene_index:02d}" if scene_index else stem


def thumbnail_filename(path: str | Path, scene_index: int) -> str:
    """Return the working-thumbnail filename for a source image path + scene.

    ``{stem}-thumb.ome.tif``, with the stem from :func:`image_file_stem`.
    """
    return f"{image_file_stem(path, scene_index)}-thumb.ome.tif"


def slice_mask_filename(path: str | Path, scene_index: int) -> str:
    """Return the slice-mask filename for a source image path + scene.

    ``{stem}-slice-mask.png``, with the stem from :func:`image_file_stem`.
    """
    return f"{image_file_stem(path, scene_index)}-slice-mask.png"


@dataclass
class Section:
    """One histological section within a project."""

    # ``thumbnail_path`` (the working-resolution copy) is not written to the
    # project file: see :meth:`Project.use_folder`.
    id: str
    # Physical position of the section along the project's interpolation axis
    # (e.g. AP). Ground truth for ordering. Need not be contiguous (1, 2, 18, 19
    # encodes a gap), and may repeat when one physical slice broke into several
    # images. The section ``id`` breaks ties for a stable order.
    slice_index: int
    original_path: str
    thumbnail_path: str
    # Index of the scene/image within a multi-scene container file (CZI).
    # ``0`` for single-image formats (TIFF/PNG/JPG) and for the first scene of a
    # container. Sections from the same container share ``original_path`` but
    # differ in ``scene_index``; it also disambiguates their file names
    # (see :func:`image_file_stem`).
    scene_index: int = 0
    resolution_original_wh: tuple[int, int] = (0, 0)
    resolution_thumbnail_wh: tuple[int, int] = (0, 0)
    preprocessing: Preprocessing = field(default_factory=Preprocessing)
    alignment: Alignment = field(default_factory=Alignment)
    warp: WarpState = field(default_factory=WarpState)

    @property
    def file_stem(self) -> str:
        """Stem that names this section's files; see :func:`image_file_stem`."""
        return image_file_stem(self.original_path, self.scene_index)

    @property
    def image_key(self) -> str:
        """Canonical per-section identity for annotations (masks, points).

        Annotations key their masks and points by this string rather than the raw
        image basename: a multi-scene container (CZI) yields several sections that
        share ``original_path``, so the basename alone is not unique and would make
        every scene's annotations collide onto one another. Scene ``0`` keeps the
        plain filename, so externally-produced point CSVs can reference images by
        name; any other scene uses its :attr:`file_stem`.
        """
        return self.file_stem if self.scene_index else Path(self.original_path).name

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "slice_index": self.slice_index,
            "original_path": self.original_path,
            "scene_index": self.scene_index,
            "resolution_original_wh": list(self.resolution_original_wh),
            "resolution_thumbnail_wh": list(self.resolution_thumbnail_wh),
            "preprocessing": self.preprocessing.to_dict(),
            "alignment": self.alignment.to_dict(),
            "warp": self.warp.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Section:
        return cls(
            id=d["id"],
            slice_index=d["slice_index"],
            original_path=d["original_path"],
            thumbnail_path="",  # set by Project.use_folder
            scene_index=int(d.get("scene_index", 0)),
            resolution_original_wh=tuple(d.get("resolution_original_wh", [0, 0])),
            resolution_thumbnail_wh=tuple(d.get("resolution_thumbnail_wh", [0, 0])),
            preprocessing=Preprocessing.from_dict(d.get("preprocessing", {})),
            alignment=Alignment.from_dict(d.get("alignment", {})),
            warp=WarpState.from_dict(d.get("warp", {})),
        )


@dataclass
class Project:
    """Top-level project container."""

    name: str
    atlas: AtlasRef
    sections: list[Section] = field(default_factory=list)
    channels: list[ChannelSpec] = field(default_factory=list)
    cp_size: int = 10
    cp_shape: str = "Circle"
    cp_color: str = "#fff500"
    interpolation_axis: str = "AP"
    # Derived once at import from the largest image (see compute_working_scale);
    working_scale: float = WORKING_SCALE
    # Per-project parameters for automatic elastix control-point generation.
    # None means "use the built-in ElastixParams defaults" until edited.
    elastix_params: ElastixParams | None = None
    # What every export does when a section is missing a step.
    export_rules: ExportRules = field(default_factory=ExportRules)
    version: str = SCHEMA_VERSION

    @property
    def interpolation_axis_index(self) -> int:
        """Anchoring voxel axis index (0=ML, 1=AP, 2=DV) for ``interpolation_axis``."""
        return AXIS_NAME_TO_INDEX[self.interpolation_axis]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "name": self.name,
            "atlas": self.atlas.to_dict(),
            "interpolation_axis": self.interpolation_axis,
            "channels": [c.to_dict() for c in self.channels],
            "cp_size": self.cp_size,
            "cp_shape": self.cp_shape,
            "cp_color": self.cp_color,
            "working_scale": self.working_scale,
            "elastix_params": (
                self.elastix_params.to_dict() if self.elastix_params is not None else None
            ),
            "export_rules": self.export_rules.to_dict(),
            "sections": [s.to_dict() for s in self.sections],
        }

    def sort_sections(self) -> None:
        """Sort ``sections`` in place by ``(slice_index, id)``.

        This is the canonical display/navigation order: filmstrip, overview, and
        interpolation all follow increasing ``slice_index``, with the section
        ``id`` (import order) breaking ties for duplicate indices.
        """
        self.sections.sort(key=lambda s: (s.slice_index, s.id))

    def use_folder(self, folder: Path) -> None:
        """Point every section's thumbnail and slice mask at project ``folder``.

        A project owns the files in its folder, so these two paths are not
        stored in the project file: a section's working copy is always
        ``{folder}/thumbnails/{stem}-thumb.ome.tif`` (made from the original
        when it is missing) and its slice mask
        ``{folder}/masks/{stem}-slice-mask.png``. A section has a saved mask
        exactly when that file exists. A project folder can therefore be moved
        or copied, and never reads or writes another project's files.

        Args:
            folder: The folder the project file is in.
        """
        folder = Path(folder).absolute()
        for section in self.sections:
            image = section.original_path, section.scene_index
            section.thumbnail_path = str(folder / THUMBNAILS_DIRNAME / thumbnail_filename(*image))
            mask = folder / MASKS_DIRNAME / slice_mask_filename(*image)
            section.preprocessing.slice_mask_path = str(mask) if mask.exists() else None

    def save(self, path: Path) -> None:
        """Write project state to disk."""
        write_project_json(self.to_dict(), path)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Project:
        default_axis = _default(cls, "interpolation_axis")
        raw_axis = str(d.get("interpolation_axis", default_axis)).upper()
        interpolation_axis = raw_axis if raw_axis in AXIS_NAME_TO_INDEX else default_axis
        raw_elastix = d.get("elastix_params")
        elastix_params = ElastixParams.from_dict(raw_elastix) if raw_elastix else None
        project = cls(
            name=d["name"],
            atlas=AtlasRef.from_dict(d["atlas"]),
            sections=[Section.from_dict(s) for s in d.get("sections", [])],
            channels=[ChannelSpec.from_dict(c) for c in d.get("channels", [])],
            cp_size=int(d.get("cp_size", _default(cls, "cp_size"))),
            cp_shape=str(d.get("cp_shape", _default(cls, "cp_shape"))),
            cp_color=str(d.get("cp_color", _default(cls, "cp_color"))),
            interpolation_axis=interpolation_axis,
            working_scale=float(d.get("working_scale", _default(cls, "working_scale"))),
            elastix_params=elastix_params,
            export_rules=ExportRules.from_dict(d.get("export_rules", {})),
            version=str(d.get("version", SCHEMA_VERSION)),
        )
        project.sort_sections()
        return project

    @classmethod
    def load(cls, path: Path) -> Project:
        """Load a project from disk.

        The sections' thumbnail and slice-mask paths are those of the folder the
        file is in (:meth:`use_folder`).

        Args:
            path: Path to a project JSON file.

        Returns:
            The loaded project.

        Raises:
            UnsupportedAtlasError: If the project uses an atlas VERSO does not
                support.
        """
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        project = cls.from_dict(data)
        supported_atlas(project.atlas.name)
        project.use_folder(path.parent)
        return project
