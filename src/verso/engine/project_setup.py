"""Create a VERSO project on disk: the steps New Project and Import share.

The GUI's New Project and Import-from-QuickNII dialogs and a script make the
same calls, in the same order:

1. pick the project folder and file name (:func:`project_paths`);
2. build the sections (:func:`create_project`: from image files;
   :func:`create_project_from_quint`: from a QuickNII/VisuAlign JSON);
3. read the atlas resolution and shape
   (:func:`~verso.engine.io.project_metadata.atlas_ref`) before anything is
   written, so a failure (e.g. offline on first use) leaves no folder behind;
4. seed the display channels from the first image (:func:`seed_channels`);
5. save the project, generate the working-resolution copies
   (:func:`generate_working_copies`) and record the image sizes
   (:func:`~verso.engine.io.project_metadata.fill_section_dimensions`), then
   save again.

Only the project folder is created up front; ``thumbnails/`` is created by the
first working copy written into it, and every other subfolder by whatever
writes its first file.

No Qt imports here, so this stays usable from scripts and tests.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verso.engine.cancel import CancelCallback, check_cancelled
from verso.engine.constants import ANNOTATIONS_DIRNAME, MASKS_DIRNAME, THUMBNAILS_DIRNAME
from verso.engine.io.annotation_io import slugify
from verso.engine.io.image_io import (
    compute_working_scale,
    ensure_working_copy,
    guess_slice_indices,
    probe_channels,
)
from verso.engine.io.project_metadata import atlas_ref, fill_section_dimensions
from verso.engine.io.quint_import import build_quint_project
from verso.engine.model.alignment import Alignment, AlignmentStatus, WarpState
from verso.engine.model.project import ChannelSpec, Project, Section, thumbnail_filename
from verso.engine.sections import ImageNameConflictError, natural_name_key, unique_new_images

_log = logging.getLogger(__name__)

# Working copies made side by side. Each one holds its full-resolution original
# in memory (about 2 GB for a 20000 x 15000, 3-channel, 16-bit image), so this
# stays low on purpose.
_WORKING_COPY_WORKERS = 2

#: Suffix of the project file written inside the project folder.
PROJECT_FILE_SUFFIX = "_verso.json"

# Default per-channel pseudo-color palettes used when seeding Project.channels.
_FLUORESCENCE_PALETTE: list[tuple[int, int, int]] = [
    (255, 0, 0),  # Ch 0 — red
    (0, 255, 0),  # Ch 1 — green
    (0, 100, 255),  # Ch 2 — blue / DAPI
    (255, 0, 200),  # Ch 3 — far-red / magenta
    (255, 255, 255),  # Ch 4 — white
    (255, 255, 0),  # Ch 5 — yellow
    (0, 255, 255),  # Ch 6 — cyan
]

_RGB_IDENTITY_PALETTE: list[tuple[int, int, int]] = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
]

ProgressCallback = Callable[[int, int, str], None]


class ProjectFolderNotEmptyError(FileExistsError):
    """The project folder already exists and contains files."""


# ---------------------------------------------------------------------------
# Naming and paths
# ---------------------------------------------------------------------------


def slugify_project_name(name: str) -> str:
    """Turn a project name into a filesystem-safe slug for its folder and file.

    Every run of characters outside ``[A-Za-z0-9_-]`` becomes one underscore, so
    the project path stays friendly for MATLAB and scripts. Falls back to
    ``"project"`` when nothing usable remains.
    """
    return slugify(name, fallback="project")


def project_paths(location: str | Path, name: str) -> tuple[Path, Path]:
    """Return ``(folder, project_file)`` for a new project called ``name``.

    A project is a folder named after the project's slug, created inside
    ``location``; the project file ``{slug}_verso.json`` lives inside it.
    A leading ``~`` in ``location`` is the home folder. Both paths are
    absolute, so the paths derived from them do not depend on the working
    directory.
    """
    slug = slugify_project_name(name)
    # os.path.expanduser leaves an unknown "~name" as it is (Path.expanduser raises).
    folder = Path(os.path.expanduser(location)).absolute() / slug
    return folder, folder / f"{slug}{PROJECT_FILE_SUFFIX}"


def folder_is_free(folder: str | Path) -> bool:
    """True when ``folder`` does not exist or is empty, so a project can go there."""
    folder = Path(folder)
    return not (folder.exists() and any(folder.iterdir()))


# ---------------------------------------------------------------------------
# Channels and slice indices
# ---------------------------------------------------------------------------


def default_channel_specs(channel_names: list[str], source_ext: str) -> list[ChannelSpec]:
    """Default display channels for an image with ``channel_names``.

    Single-channel inputs default to white. JPG/PNG inputs use the identity
    RGB palette so a regular photo renders correctly. Other formats (assumed
    scientific) use the fluorescence palette.

    Args:
        channel_names: Channel names, in file order.
        source_ext: Extension of the source image (``".tif"``, ``"png"``...).

    Returns:
        One :class:`ChannelSpec` per channel.
    """
    n = len(channel_names)
    if n == 0:
        return []
    if n == 1:
        return [ChannelSpec(name=channel_names[0], color=(255, 255, 255))]

    ext = source_ext.lower().lstrip(".")
    palette = _RGB_IDENTITY_PALETTE if ext in ("jpg", "jpeg", "png") else _FLUORESCENCE_PALETTE
    return [
        ChannelSpec(name=name, color=palette[i] if i < len(palette) else (255, 255, 255))
        for i, name in enumerate(channel_names)
    ]


def seed_channels(project: Project) -> bool:
    """Set ``project.channels`` to the defaults for its first readable image.

    Sections are tried in order; for each, the working copy (a fast metadata
    read) is probed if it exists, else the original. A file that exists but
    cannot be probed counts as one channel (``"Ch 0"``). Colors follow
    :func:`default_channel_specs` for the original's extension.

    Returns:
        True when the channels were set, False when no section has an image on
        disk (``project.channels`` is then left unchanged).
    """
    for section in project.sections:
        candidates = [(Path(section.original_path), section.scene_index)]
        if section.thumbnail_path:
            candidates.insert(0, (Path(section.thumbnail_path), 0))
        for path, scene_index in candidates:
            if not path.exists():
                continue
            try:
                names = probe_channels(path, scene_index)
            except Exception:
                names = ["Ch 0"]
            project.channels = default_channel_specs(names, Path(section.original_path).suffix)
            return True
    return False


def seed_slice_indices(entries: Sequence[tuple[str, int]]) -> list[int]:
    """Guess a slice index for each ``(path, scene_index)`` image.

    Uses the filename heuristic of
    :func:`~verso.engine.io.image_io.guess_slice_indices`. When one file
    contributes several scenes, a ``_scene{NNNN}`` suffix lets the heuristic tell
    them apart while still ordering across files.
    """
    counts = Counter(path for path, _ in entries)
    labels = [
        f"{Path(path).stem}_scene{scene:04d}" if counts[path] > 1 else Path(path).stem
        for path, scene in entries
    ]
    return guess_slice_indices(labels)


# ---------------------------------------------------------------------------
# Working copies
# ---------------------------------------------------------------------------


def generate_working_copies(
    sections: Sequence[Section],
    scale: float,
    *,
    on_progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> list[str]:
    """Write the working-resolution copy of each section that lacks one.

    A section whose copy cannot be written is skipped; its copy is generated
    lazily the first time it is shown. Cancelling only stops generating copies.

    Args:
        sections: Sections to generate copies for.
        scale: The project's ``working_scale``.
        on_progress: Called as ``(done, total, image_name)`` before each section,
            on the calling thread.
        should_cancel: Polled before each section, on the calling thread;
            returning True stops.

    Returns:
        ``image_key`` of each section whose copy could not be made (e.g. the
        original is missing or unreadable).
    """

    def make_copy(section: Section) -> bool:
        try:
            return ensure_working_copy(section, scale) is not None
        except Exception:
            _log.warning("Working copy failed for %s", section.original_path, exc_info=True)
            return False

    failed: list[str] = []
    total = len(sections)
    # Decoding, stretching and resizing release the GIL, so sections run side by
    # side. The callbacks stay on the calling thread, in section order.
    with ThreadPoolExecutor(max_workers=_WORKING_COPY_WORKERS) as pool:
        copies = [pool.submit(make_copy, section) for section in sections]
        for done, (section, copy) in enumerate(zip(sections, copies, strict=True)):
            if should_cancel is not None and should_cancel():
                for pending in copies:
                    pending.cancel()  # the copies already running still finish
                break
            if on_progress is not None:
                on_progress(done, total, Path(section.original_path).name)
            if not copy.result():
                failed.append(section.image_key)
    return failed


# ---------------------------------------------------------------------------
# Creating a project
# ---------------------------------------------------------------------------


def _free_project_paths(location: str | Path, name: str) -> tuple[Path, Path]:
    """:func:`project_paths`, after checking that the folder can take a new project."""
    folder, project_file = project_paths(location, name)
    if not folder_is_free(folder):
        raise ProjectFolderNotEmptyError(f"A non-empty folder already exists: {folder}")
    return folder, project_file


def _finish(
    project: Project,
    folder: Path,
    project_file: Path,
    on_progress: ProgressCallback | None,
) -> None:
    """Shared tail: seed channels, save, working copies, image sizes, save again.

    Refuses images that would share generated file names
    (:func:`~verso.engine.sections.unique_new_images`), for every way of creating
    a project. The project folder is created here, with the project file:
    everything before this (including the atlas metadata) writes nothing. If anything
    below fails or is cancelled, what was written is removed again, so a
    half-made project is not left in the way of a second attempt: the folder
    itself when this call created it, only its contents when it was already
    there (empty).
    """
    _, listed_twice = unique_new_images(
        [(s.original_path, s.scene_index) for s in project.sections]
    )
    if listed_twice:
        raise ImageNameConflictError([], listed_twice)
    if not seed_channels(project):
        project.channels = default_channel_specs(["Ch 0"], "")
    project.sort_sections()
    created_folder = not folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        project.save(project_file)
        generate_working_copies(project.sections, project.working_scale, on_progress=on_progress)
        # Image sizes, with the atlas resolution and shape, make the saved project
        # self-contained for pixel <-> atlas voxel mapping; fail loudly rather than
        # write an unusable project.
        failed = set(fill_section_dimensions(project.sections, folder, project.working_scale))
        if failed:
            names = ", ".join(
                Path(s.original_path).name for s in project.sections if s.id in failed
            )
            raise FileNotFoundError(f"Cannot read the image size of: {names}")
        project.save(project_file)
    except BaseException:
        _remove_written(folder, created_folder)
        raise


def _remove_written(folder: Path, created_folder: bool) -> None:
    """Undo a failed or cancelled write into a new project ``folder``.

    Removes the folder itself when the caller created it, only its contents when
    it was already there (empty).
    """
    if created_folder:
        shutil.rmtree(folder, ignore_errors=True)
        return
    for child in folder.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


#: The subfolders a project owns and "Save project as" copies. ``exports/`` is
#: left out: it can be large, and everything in it can be exported again.
_COPIED_DIRNAMES = (THUMBNAILS_DIRNAME, MASKS_DIRNAME, ANNOTATIONS_DIRNAME)


def copy_project_files(
    source_folder: str | Path,
    name: str,
    location: str | Path,
    *,
    on_progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> tuple[Path, Path]:
    """Copy the files a project owns into a new project folder ("Save project as").

    Copies the thumbnails, slice masks and annotations of the project in
    ``source_folder`` (not its exports, and not the original images, which stay
    where they are). The project file itself is not written: the caller points
    the project at the new folder (:meth:`Project.use_folder`) and saves it
    there, so the copy is a project of its own that shares no file with its
    source.

    Args:
        source_folder: The folder of the project being copied.
        name: Name of the new project; its slug names the folder and the file.
        location: Folder the new project folder is created in.
        on_progress: Called as ``(done, total, file_name)`` before each file.
        should_cancel: Asked before each file; see :mod:`verso.engine.cancel`.

    Returns:
        ``(folder, project_file)`` of the new project.

    Raises:
        ProjectFolderNotEmptyError: If the new project folder exists and is not
            empty. Nothing has been written then.
        Cancelled: If ``should_cancel`` asked to stop. What was copied is removed.
        OSError: If a file cannot be copied. What was copied is removed.
    """
    source_folder = Path(source_folder)
    folder, project_file = _free_project_paths(location, name)
    files = [
        path
        for dirname in _COPIED_DIRNAMES
        if (source_folder / dirname).is_dir()
        for path in sorted((source_folder / dirname).rglob("*"))
        # A .tmp file is a working copy still being written (_save_ome_tiff).
        if path.is_file() and path.suffix != ".tmp"
    ]
    created_folder = not folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for done, source in enumerate(files):
            check_cancelled(should_cancel)
            if on_progress is not None:
                on_progress(done, len(files), source.name)
            target = folder / source.relative_to(source_folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    except BaseException:
        _remove_written(folder, created_folder)
        raise
    return folder, project_file


def create_project(
    name: str,
    location: str | Path,
    images: Sequence[tuple[str | Path, int, int]],
    *,
    atlas_name: str,
    interpolation_axis: str = "AP",
    on_progress: ProgressCallback | None = None,
) -> tuple[Project, Path]:
    """Create a project folder from section images and write its project file.

    Section ids (``s001``, ``s002``...) follow increasing slice index, with
    natural filename order and scene index breaking ties. One
    ``working_scale`` is derived for the whole batch from the largest image.

    Args:
        name: Project name; its slug names the folder and the project file.
        location: Folder the project folder is created in.
        images: ``(path, scene_index, slice_index)`` per section. Use
            :func:`seed_slice_indices` to guess slice indices from file names.
        atlas_name: BrainGlobe atlas name, e.g. ``"allen_mouse_25um"``.
        interpolation_axis: Slicing axis: ``"AP"``, ``"ML"`` or ``"DV"``.
        on_progress: Called as ``(done, total, image_name)`` while working copies
            are generated.

    Returns:
        ``(project, project_file)``.

    Raises:
        ValueError: If ``images`` is empty.
        ImageNameConflictError: If two images would share generated file names,
            or an image is listed twice. Nothing has been written then.
        ProjectFolderNotEmptyError: If the project folder exists and is not empty.
        UnsupportedAtlasError: If VERSO does not support the atlas. Nothing has
            been written then.
        AtlasUnavailableError: If the atlas metadata cannot be obtained. Nothing
            has been written then.
    """
    if not images:
        raise ValueError("A project needs at least one section image.")
    folder, project_file = _free_project_paths(location, name)
    atlas = atlas_ref(atlas_name)  # downloaded on first use: may take a while, or fail

    entries = sorted(
        ((str(p), int(scene), int(idx)) for p, scene, idx in images),
        key=lambda e: (e[2], natural_name_key(e[0]), e[1]),
    )
    thumbnails = folder / THUMBNAILS_DIRNAME
    sections = [
        Section(
            id=f"s{i + 1:03d}",
            slice_index=slice_index,
            original_path=path,
            scene_index=scene_index,
            thumbnail_path=str(thumbnails / thumbnail_filename(path, scene_index)),
            alignment=Alignment(status=AlignmentStatus.NOT_STARTED),
            warp=WarpState(status=AlignmentStatus.NOT_STARTED),
        )
        for i, (path, scene_index, slice_index) in enumerate(entries)
    ]
    project = Project(
        name=name,
        atlas=atlas,
        sections=sections,
        interpolation_axis=interpolation_axis,
        working_scale=compute_working_scale([(s.original_path, s.scene_index) for s in sections]),
    )
    _finish(project, folder, project_file, on_progress)
    return project, project_file


def create_project_from_quint(
    json_path: str | Path,
    name: str,
    location: str | Path,
    *,
    registration_paths: dict[int, Path],
    original_paths: dict[int, Path] | None = None,
    interpolation_axis: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[Project, Path]:
    """Create a project folder from a QuickNII/VisuAlign JSON.

    Builds the project with
    :func:`~verso.engine.io.quint_import.build_quint_project`, then finishes it
    exactly like :func:`create_project`.

    Args:
        json_path: The QuickNII/VisuAlign ``*.json`` file.
        name: Project name; its slug names the folder and the project file.
        location: Folder the project folder is created in.
        registration_paths: 0-based slice index -> registration image (from
            :func:`~verso.engine.io.quint_import.match_registration_images`).
        original_paths: Optional 0-based slice index -> full-resolution original;
            missing entries reuse the registration image.
        interpolation_axis: Slicing axis to force; ``None`` keeps the inferred one.
        on_progress: As in :func:`create_project`.

    Returns:
        ``(project, project_file)``.

    Raises:
        ProjectFolderNotEmptyError: If the project folder exists and is not empty.
        ValueError: If a section has no resolved image.
        ImageNameConflictError: If two images would share generated file names,
            or an image is used twice. Nothing has been written then.
        UnsupportedAtlasError: If VERSO does not support the atlas. Nothing has
            been written then.
        AtlasUnavailableError: If the atlas metadata cannot be obtained. Nothing
            has been written then.
    """
    folder, project_file = _free_project_paths(location, name)
    project = build_quint_project(
        json_path,
        folder,
        registration_paths=registration_paths,
        original_paths=original_paths,
        interpolation_axis=interpolation_axis,
    )
    project.name = name
    project.atlas = atlas_ref(project.atlas.name)  # as in create_project
    _finish(project, folder, project_file, on_progress)
    return project, project_file
