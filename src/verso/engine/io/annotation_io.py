"""Folder-based persistence for annotations.

Annotations live in an ``annotations/`` subfolder of the project directory, one
subfolder per annotation named by a filesystem-safe slug of its title::

    my_experiment/
        annotations/
            cells_ch1/            # point series
                annotation.json   # {type, title, color, visible, point_size}
                points.csv        # header: x,y,image  (original-res px, filename;
                                  #  continuous: pixel i covers [i, i + 1))
            injection/            # area
                annotation.json   # {type:"area", ...}
                masks/
                    <image>.png   # working-res 1-bit mask per section

Metadata lives in ``annotation.json``; point data lives in ``points.csv`` and area
masks live as 1-bit PNGs under ``masks/`` so both stay inspectable and
importable/exportable on their own. This module has no Qt dependency, so it is
usable from scripts and tests.
"""

from __future__ import annotations

import csv
import io
import json
import locale
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from verso.engine.constants import ANNOTATIONS_DIRNAME
from verso.engine.model.annotation import (
    AREA,
    POINT_SERIES,
    Annotation,
    AnnotationPoint,
    AreaAnnotation,
    PointSeries,
    image_match_key,
)

_METADATA_FILENAME = "annotation.json"
_POINTS_FILENAME = "points.csv"
_MASKS_DIRNAME = "masks"

# Column-name aliases for smart CSV import, matched case-insensitively.
_X_ALIASES = ("x", "pos_x", "position_x", "centroid_x", "x_px", "px", "col", "column")
_Y_ALIASES = ("y", "pos_y", "position_y", "centroid_y", "y_px", "py", "row")
_IMAGE_ALIASES = ("image", "img", "file", "filename", "file_name", "section", "slice")


# ---------------------------------------------------------------------------
# Paths / slugs
# ---------------------------------------------------------------------------


def annotations_dir(project_dir: str | Path) -> Path:
    """Return the ``annotations/`` folder for a project directory."""
    return Path(project_dir) / ANNOTATIONS_DIRNAME


def slugify(title: str, fallback: str = "annotation") -> str:
    """Turn a title into a filesystem-safe name.

    Every run of characters outside ``[A-Za-z0-9_-]`` becomes one underscore and
    stray underscores are trimmed. Returns ``fallback`` when nothing usable
    remains.
    """
    slug = re.sub(r"[^\w\-]+", "_", title.strip()).strip("_")
    return slug or fallback


def unique_name(base: str, used: Iterable[str], pattern: str = "{}_{}") -> str:
    """Return ``base``, or ``base`` numbered from 2 until no name in ``used`` matches it.

    Letter case is ignored: ``Cells`` and ``cells`` are one folder on Windows and macOS.

    Args:
        base: The wanted name.
        used: Names already taken.
        pattern: How ``base`` and the number are joined, e.g. ``"{} {}"``.
    """
    taken = {name.casefold() for name in used}
    name, n = base, 1
    while name.casefold() in taken:
        n += 1
        name = pattern.format(base, n)
    return name


def _names_by_casefold(folder: Path) -> dict[str, str]:
    """Map the casefolded name of each entry of ``folder`` to its spelling on disk.

    A name that differs from an entry only in letter case is that entry on
    Windows and macOS; writing it under the spelling on disk gives the same
    result on every file system. Empty when ``folder`` does not exist.
    """
    if not folder.exists():
        return {}
    return {child.name.casefold(): child.name for child in sorted(folder.iterdir())}


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def write_points_csv(path: str | Path, points: Iterable[AnnotationPoint]) -> None:
    """Write points to a canonical ``x,y,image`` CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x", "y", "image"])
        for p in points:
            writer.writerow([p.x, p.y, p.image])


def _csv_reader(path: str | Path) -> Iterable[list[str]]:
    """Return a ``csv.reader`` over the rows of a points CSV, however it was saved.

    A spreadsheet program may save the file as UTF-8 with a byte-order mark or
    in the system's own encoding, and with ``;`` or a tab between the columns
    where the comma is the decimal separator.

    Raises:
        OSError: the file cannot be read.
        UnicodeDecodeError: it is neither UTF-8 nor in the system's encoding.
    """
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode(locale.getpreferredencoding(False))
    header = text.partition("\n")[0]
    try:
        delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:  # a single column
        delimiter = ","
    return csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)


def _to_float(cell: str) -> float:
    """Parse a coordinate; a decimal comma (``12,5``) is accepted."""
    return float(cell.replace(",", "."))


def read_csv_header(path: str | Path) -> list[str]:
    """Return the column names of a points CSV (``[]`` for an empty file).

    Raises:
        OSError: the file cannot be read.
        UnicodeDecodeError: it is neither UTF-8 nor in the system's encoding.
    """
    return next(iter(_csv_reader(path)), [])


def guess_point_columns(headers: Sequence[str]) -> dict[str, str | None]:
    """Guess which CSV columns hold x, y, and image.

    Matching is case-insensitive against known aliases (see the module-level
    ``_*_ALIASES``). The returned dict always has keys ``x``, ``y`` and
    ``image``; a value is ``None`` when no column could be matched (the caller
    should prompt the user — x and y are required).
    """
    lookup = {str(h).strip().lower(): h for h in headers}

    def pick(aliases: tuple[str, ...]) -> str | None:
        for alias in aliases:
            if alias in lookup:
                return lookup[alias]
        return None

    return {"x": pick(_X_ALIASES), "y": pick(_Y_ALIASES), "image": pick(_IMAGE_ALIASES)}


def _points_from_rows(
    rows: Iterable[list[str]], x_i: int, y_i: int, img_i: int | None, default_image: str
) -> list[AnnotationPoint]:
    """Build the points of the data rows; a row whose x or y is not a number is skipped."""
    points: list[AnnotationPoint] = []
    for row in rows:
        try:
            x = _to_float(row[x_i])
            y = _to_float(row[y_i])
        except (ValueError, IndexError):
            continue
        image = (row[img_i] if img_i is not None and img_i < len(row) else "") or default_image
        points.append(AnnotationPoint(x=x, y=y, image=image))
    return points


def load_points_csv(
    path: str | Path,
    x_col: str,
    y_col: str,
    image_col: str | None = None,
    default_image: str = "",
) -> list[AnnotationPoint]:
    """Load points from an arbitrary CSV using the given column names.

    Rows whose x/y cannot be parsed as floats are skipped. When ``image_col`` is
    ``None`` (or a row's image cell is empty), the point is assigned
    ``default_image`` — typically the current section's filename.

    Raises:
        OSError: the file cannot be read.
        ValueError: the file cannot be decoded, or has no column of that name.
    """
    rows = iter(_csv_reader(path))
    header = next(rows, [])
    img_i = header.index(image_col) if image_col else None
    return _points_from_rows(rows, header.index(x_col), header.index(y_col), img_i, default_image)


def read_points_csv(path: str | Path) -> list[AnnotationPoint]:
    """Read a canonical ``x,y,image`` points CSV written by VERSO.

    Column order is taken from the header (case-insensitive), so a file written
    with a different column order still round-trips; rows whose x/y cannot be
    parsed are skipped. A file without an ``x`` and a ``y`` column holds no points.
    """
    rows = iter(_csv_reader(path))
    lower = [h.strip().lower() for h in next(rows, [])]
    if "x" not in lower or "y" not in lower:
        return []
    img_i = lower.index("image") if "image" in lower else None
    return _points_from_rows(rows, lower.index("x"), lower.index("y"), img_i, "")


# ---------------------------------------------------------------------------
# Area masks
# ---------------------------------------------------------------------------


def _mask_filename(image: str) -> str:
    """Mask PNG name for an image basename: ``<image>.png`` (its stem is ``image``)."""
    return f"{image}.png"


def _mask_files(folder: Path) -> list[Path]:
    """An area folder's mask PNGs, by name; the image each is for is its ``stem``."""
    masks_dir = folder / _MASKS_DIRNAME
    if not masks_dir.exists():
        return []
    return [f for f in sorted(masks_dir.iterdir()) if f.is_file() and f.suffix.lower() == ".png"]


def _read_mask_native(path: str | Path) -> np.ndarray:
    """Load a 1-bit PNG to a bool array at its native size (no resize)."""
    from PIL import Image

    with Image.open(str(path)) as im:
        arr = np.asarray(im.convert("L"))
    return arr > 0


def write_area_masks(folder: Path, masks: Mapping[str, np.ndarray]) -> None:
    """Write an area's per-section masks under ``folder/masks/`` and prune stale.

    Empty (all-``False``) masks are skipped so a fully-erased section leaves no
    blank PNG; any previously-written mask file no longer present is removed. A
    file that differs from a mask's name only in letter case is that mask's file
    and keeps its spelling; of two masks whose names differ only in letter case,
    the first is written (the one :meth:`AreaAnnotation.mask_key` finds).
    """
    from verso.engine.preprocessing import save_mask

    masks_dir = folder / _MASKS_DIRNAME
    on_disk = _names_by_casefold(masks_dir)
    used: set[str] = set()
    for image, mask in masks.items():
        arr = np.asarray(mask, dtype=bool)
        if not arr.any():
            continue
        fname = on_disk.setdefault(_mask_filename(image).casefold(), _mask_filename(image))
        if fname in used:
            continue
        used.add(fname)
        save_mask(arr, masks_dir / fname)  # creates masks_dir as needed

    if masks_dir.exists():
        for f in masks_dir.iterdir():
            if f.is_file() and f.name not in used:
                f.unlink(missing_ok=True)


def load_area_masks(folder: Path) -> dict[str, np.ndarray]:
    """Load an area's per-section masks (native size) keyed by image basename."""
    out: dict[str, np.ndarray] = {}
    for f in _mask_files(folder):
        try:
            out[f.stem] = _read_mask_native(f)
        except OSError:
            continue
    return out


# ---------------------------------------------------------------------------
# Annotation folders
# ---------------------------------------------------------------------------


def _write_annotation(folder: Path, annotation: Annotation) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _METADATA_FILENAME).write_text(
        json.dumps(annotation.metadata_to_dict(), indent=2), encoding="utf-8"
    )
    if isinstance(annotation, PointSeries):
        write_points_csv(folder / _POINTS_FILENAME, annotation.points)
    elif isinstance(annotation, AreaAnnotation):
        write_area_masks(folder, annotation.masks)


def load_annotation(folder: str | Path) -> Annotation:
    """Load a single annotation from its folder.

    Raises:
        FileNotFoundError: If the folder has no ``annotation.json``.
        ValueError: If the ``type`` is unrecognised.
    """
    folder = Path(folder)
    meta = json.loads((folder / _METADATA_FILENAME).read_text(encoding="utf-8"))
    ann_type = str(meta["type"])
    annotation: Annotation
    if ann_type == POINT_SERIES:
        points_path = folder / _POINTS_FILENAME
        points = read_points_csv(points_path) if points_path.exists() else []
        annotation = PointSeries.from_metadata(meta, points)
    elif ann_type == AREA:
        annotation = AreaAnnotation.from_metadata(meta, load_area_masks(folder))
    else:
        raise ValueError(f"Unsupported annotation type {ann_type!r} in {folder}")
    annotation.folder = folder.name
    return annotation


def _is_readable_annotation(folder: Path) -> bool:
    """Whether ``folder`` holds an ``annotation.json`` that parses."""
    try:
        json.loads((folder / _METADATA_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def load_annotations(project_dir: str | Path) -> list[Annotation]:
    """Load every annotation in a project's ``annotations/`` folder.

    Folders without a readable ``annotation.json`` are skipped. Returns an empty
    list when the project has no ``annotations/`` folder yet.
    """
    root = annotations_dir(project_dir)
    if not root.exists():
        return []
    out: list[Annotation] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / _METADATA_FILENAME).exists():
            try:
                out.append(load_annotation(child))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
    return out


def annotation_titles(project_dir: str | Path, ann_type: str) -> list[str]:
    """Titles of the project's annotations of ``ann_type`` (``POINT_SERIES`` or ``AREA``)."""
    return [a.title for a in load_annotations(project_dir) if a.type == ann_type]


def save_annotations(
    project_dir: str | Path,
    annotations: Sequence[Annotation],
    *,
    owned: Iterable[str] | None = None,
) -> None:
    """Persist the annotation set into the ``annotations/`` folder.

    Each annotation is written to ``annotations/<unique-slug>/`` and its
    ``folder`` attribute set to that name. Letter case is ignored: titles that
    differ only in case get different folders, and an annotation whose folder
    exists in another case keeps that folder. A folder that no longer matches an
    annotation (a deletion or a rename) is removed, within these limits:

    - A folder whose ``annotation.json`` is missing or unreadable is never
      removed, so an annotation that failed to load survives the save.
    - With ``owned``, only the folders named in it may be removed or
      overwritten; every other folder is left alone and new annotations take a
      suffixed name instead. Pass the folders of the annotations you loaded
      (their ``folder`` attributes) so that a set that is incomplete, because a
      load failed or has not finished, cannot delete the rest.

    Args:
        project_dir: Project folder.
        annotations: The full annotation set.
        owned: Folder names this caller may remove or overwrite. None (the
            default) lets the save mirror ``annotations`` exactly.
    """
    root = annotations_dir(project_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = {child.name for child in root.iterdir() if child.is_dir()}
    # Folders this save must neither overwrite nor remove.
    foreign = set() if owned is None else existing - set(owned)
    on_disk = _names_by_casefold(root)

    used = set(foreign)  # the foreign folders, then also the ones written
    for annotation in annotations:
        slug = unique_name(slugify(annotation.title), used)
        folder_name = on_disk.get(slug.casefold(), slug)
        used.add(folder_name)
        _write_annotation(root / folder_name, annotation)
        annotation.folder = folder_name

    for name in existing - used:
        child = root / name
        if _is_readable_annotation(child):
            shutil.rmtree(child, ignore_errors=True)


def delete_annotation_entries(project_dir: str | Path, image_keys: Iterable[str]) -> None:
    """Delete the points and area masks annotated on images, from every annotation.

    An entry belongs to a section by :func:`image_match_key` alone, so entries
    left behind by a removed section would show on the next image added with
    the same name. Every annotation folder is searched, also one that did not
    load. Each annotation keeps its folder and its other entries.

    Args:
        project_dir: Project folder.
        image_keys: The removed sections' ``Section.image_key``.

    Raises:
        OSError: If a file cannot be read, rewritten or deleted.
    """
    keys = {image_match_key(key) for key in image_keys}
    root = annotations_dir(project_dir)
    if not keys or not root.exists():
        return
    for folder in sorted(root.iterdir()):
        if not (folder / _METADATA_FILENAME).exists():
            continue
        points_path = folder / _POINTS_FILENAME
        if points_path.exists():
            try:
                points = read_points_csv(points_path)
            except (ValueError, csv.Error):
                points = []  # a file VERSO cannot parse holds no entries VERSO would show
            kept = [p for p in points if image_match_key(p.image) not in keys]
            if len(kept) < len(points):
                write_points_csv(points_path, kept)
        for mask in _mask_files(folder):
            if image_match_key(mask.stem) in keys:
                mask.unlink()
