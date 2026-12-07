"""Pure-engine helpers for adding and removing sections in a project.

These back the GUI's "Add images to project" and "Remove from project" actions,
and hold the one rule for which images a project accepts
(:func:`unique_new_images`): project creation, the New Project dialog and "Add
images" all use it.
They never touch :attr:`Project.working_scale` — it is frozen after import because
every working-resolution coordinate (control points, masks, anchorings) is
defined relative to it. Recomputing it would silently invalidate all existing
geometry.

No Qt imports here, so this stays usable from scripts and tests.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from verso.engine.drafts import slice_mask_path_for
from verso.engine.io.image_io import enumerate_scenes, thumbnail_filename
from verso.engine.model.alignment import Alignment, AlignmentStatus, WarpState
from verso.engine.model.project import Section, image_file_stem


def natural_name_key(path: str) -> list[object]:
    """Order filenames with embedded numbers numerically (``s2`` before ``s10``)."""
    stem = Path(path).stem
    return [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", stem)]


def _norm(path: str | Path) -> str:
    """Normalize a path for case-insensitive, separator-agnostic comparison."""
    return os.path.normcase(os.path.normpath(str(path)))


def next_section_ids(existing_ids: list[str], count: int) -> list[str]:
    """Return ``count`` fresh ``sNNN`` ids not present in ``existing_ids``.

    Ids continue the ``s001``/``s002`` scheme used at import. The next number is
    one past the largest numeric ``sNNN`` suffix already in use; any candidate
    that nonetheless collides (e.g. non-standard ids) is skipped.

    Args:
        existing_ids: Ids already used by the project's sections.
        count: How many new ids to generate.

    Returns:
        A list of ``count`` unique ids, none of which appear in ``existing_ids``.
    """
    used = set(existing_ids)
    max_n = 0
    for sid in existing_ids:
        m = re.fullmatch(r"s(\d+)", sid)
        if m:
            max_n = max(max_n, int(m.group(1)))

    ids: list[str] = []
    n = max_n
    while len(ids) < count:
        n += 1
        candidate = f"s{n:03d}"
        if candidate not in used:
            ids.append(candidate)
            used.add(candidate)
    return ids


#: Conflicts and duplicates listed in an :class:`ImageNameConflictError` message.
_MAX_LISTED = 10

_NAME_RULE = (
    "VERSO names each image's thumbnail, mask and exports after its file name, so "
    "no two images in a project can share a name (the extension and upper/lower "
    "case do not count). Rename the files, or leave them out, and add the images "
    "again."
)


@dataclass(frozen=True)
class NameConflict:
    """A new image whose files would get the names another image already has.

    Attributes:
        path: The new image.
        other: The image that has the same name.
        other_added: Whether ``other`` was there before (in the project, or
            already in the list); ``False`` when it is another new image.
    """

    path: str
    other: str
    other_added: bool


class ImageNameConflictError(ValueError):
    """Images cannot be added: their generated files would share names.

    The message lists every conflict and says how to resolve it.

    Attributes:
        conflicts: One entry per pair of files.
        duplicates: Images listed twice (only reported when creating a project).
    """

    def __init__(self, conflicts: Sequence[NameConflict], duplicates: Sequence[str] = ()) -> None:
        self.conflicts = list(conflicts)
        self.duplicates = list(duplicates)
        super().__init__(_conflict_message(self.conflicts, self.duplicates))


def _listed(lines: list[str]) -> str:
    """``lines`` one per row, cut at :data:`_MAX_LISTED` with the count left out."""
    shown = lines[:_MAX_LISTED]
    if len(lines) > _MAX_LISTED:
        shown.append(f"... and {len(lines) - _MAX_LISTED} more")
    return "\n".join(shown)


def _conflict_message(conflicts: list[NameConflict], duplicates: list[str]) -> str:
    parts: list[str] = []
    if conflicts:
        n = len(conflicts)
        head = (
            "1 image has the same name as another image:"
            if n == 1
            else f"{n} images have the same name as another image:"
        )
        lines = [
            f"{c.path}\n    same name as {c.other}{' (already added)' if c.other_added else ''}"
            for c in conflicts
        ]
        parts.append(f"{head}\n\n{_listed(lines)}")
    if duplicates:
        parts.append(f"Listed twice:\n\n{_listed(duplicates)}")
    parts.append(_NAME_RULE)
    return "\n\n".join(parts)


def unique_new_images(
    new: Sequence[tuple[str, int]], existing: Sequence[tuple[str, int]] = ()
) -> tuple[list[tuple[str, int]], list[str]]:
    """Return the images of ``new`` a project can take, or refuse them all.

    Every file VERSO derives from an image (thumbnail, slice mask, exports,
    annotation key) is named after :func:`image_file_stem`, so two images with
    the same stem would share those files. Stems are compared ignoring case:
    annotations are looked up that way, and so are files on Windows and macOS.

    An image that is already there (the same file and scene, in ``existing`` or
    earlier in ``new``) is a duplicate: it is left out and reported. A
    *different* image with a taken name is a conflict, and one conflict refuses
    the whole of ``new``, so that a series is never added with a section missing.

    Args:
        new: ``(path, scene_index)`` of the images to add.
        existing: ``(path, scene_index)`` of the images already there.

    Returns:
        ``(unique, duplicates)``: the images to add, in the order given, and the
        paths left out as duplicates (each once).

    Raises:
        ImageNameConflictError: If an image of ``new`` has the name of another
            image. It lists every conflict, one per pair of files.
    """
    seen = {(_norm(path), scene) for path, scene in existing}
    # name -> (the image that has it, whether it was there before)
    names = {image_file_stem(path, scene).casefold(): (path, True) for path, scene in existing}
    unique: list[tuple[str, int]] = []
    duplicates: list[str] = []
    conflicts: dict[tuple[str, str], NameConflict] = {}
    for path, scene in new:
        key = (_norm(path), scene)
        if key in seen:
            duplicates.append(path)
            continue
        seen.add(key)
        name = image_file_stem(path, scene).casefold()
        if name not in names:
            names[name] = (path, False)
            unique.append((path, scene))
            continue
        other, other_added = names[name]
        # One entry per pair of files: a container reports once, not per scene.
        conflicts.setdefault((path, other), NameConflict(path, other, other_added))
    if conflicts:
        raise ImageNameConflictError(list(conflicts.values()))
    return unique, list(dict.fromkeys(duplicates))


def make_added_sections(
    existing_sections: list[Section],
    new_paths: Sequence[str | Path],
    thumbnails_dir: Path,
) -> tuple[list[Section], list[str]]:
    """Build :class:`Section` objects for images added to an existing project.

    Each source path is expanded into its scenes (a multi-scene container such as
    CZI yields one candidate section per scene; every other format yields a
    single scene at index 0). New sections are appended *after* the current
    series: their provisional ``slice_index`` runs from
    ``max(existing slice_index) + 1`` upward, assigned in natural-filename then
    scene order. The user is expected to correct these in the Overview table.
    ``working_scale`` is deliberately not consulted or changed.

    A file whose scenes cannot be read, or a ``(path, scene)`` that is already
    in the project, is skipped and its path reported. Which images are accepted
    is decided by :func:`unique_new_images`.

    Args:
        existing_sections: The project's current sections.
        new_paths: Candidate original-image paths to add.
        thumbnails_dir: The project's ``thumbnails/`` directory.

    Returns:
        ``(new_sections, skipped_paths)`` — the sections to append (in
        slice-index order) and the input paths that were skipped (deduplicated).

    Raises:
        ImageNameConflictError: If a new image has the name of another image.
            Nothing is added then.
    """
    candidates: list[tuple[str, int]] = []
    unreadable: list[str] = []
    for path in new_paths:
        path = str(path)
        try:
            scenes = enumerate_scenes(path)
        except Exception:
            unreadable.append(path)
            continue
        candidates.extend((path, scene.scene_index) for scene in scenes)

    kept, duplicates = unique_new_images(
        candidates, [(s.original_path, s.scene_index) for s in existing_sections]
    )
    skipped = list(dict.fromkeys(unreadable + duplicates))

    if not kept:
        return [], skipped

    kept.sort(key=lambda e: (natural_name_key(e[0]), e[1]))
    base_index = max((s.slice_index for s in existing_sections), default=0)
    new_ids = next_section_ids([s.id for s in existing_sections], len(kept))

    sections: list[Section] = []
    for i, (path, scene_index) in enumerate(kept):
        sections.append(
            Section(
                id=new_ids[i],
                slice_index=base_index + 1 + i,
                original_path=path,
                scene_index=scene_index,
                thumbnail_path=str(thumbnails_dir / thumbnail_filename(path, scene_index)),
                alignment=Alignment(status=AlignmentStatus.NOT_STARTED),
                warp=WarpState(status=AlignmentStatus.NOT_STARTED),
            )
        )
    return sections, skipped


def removed_section_artifacts(section: Section, surviving_sections: list[Section]) -> list[Path]:
    """Return generated files safe to delete when ``section`` is removed.

    Covers the section's working-resolution thumbnail and slice mask.
    A path is excluded when any surviving section maps to the same file (possible
    in a project made before images with the same name were refused), so a removal
    never deletes a file
    another section still relies on. Original images are never included.

    Args:
        section: The section being removed.
        surviving_sections: Sections that remain after the removal.

    Returns:
        Canonical artifact paths that are safe to ``unlink``.
    """
    surviving_paths: set[str] = set()
    for s in surviving_sections:
        surviving_paths.add(_norm(s.thumbnail_path))
        surviving_paths.add(_norm(slice_mask_path_for(s)))

    candidates = [
        Path(section.thumbnail_path),
        slice_mask_path_for(section),
    ]
    return [p for p in candidates if _norm(p) not in surviving_paths]
