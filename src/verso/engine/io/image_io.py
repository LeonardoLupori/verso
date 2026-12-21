"""Image loading and resolution management.

Resolution tiers
----------------
Full resolution   Original file on disk (e.g. 20000×15000). Never loaded
                  for interactive use; only for final export.
Working           Downscaled by WORKING_SCALE (default 0.2) from the original.
                  Cached on disk as a multichannel OME-TIFF in
                  ``thumbnails/{stem}-thumb.ome.tif``. Channel count and dtype
                  match the source — channels are preserved, not collapsed.
Filmstrip         Composited to RGB and resized to FILMSTRIP_MAX_SIDE (150 px)
                  on demand from the working copy.

Display path
------------
The working copy is ``uint8 (H, W, C)``. Composition to RGB for the canvas
happens via :func:`verso.engine.preprocessing.composite_channels`, which is
parameterised by the project-level :class:`~verso.engine.model.project.ChannelSpec`
list (per-channel color + brightness scale + visibility).
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import re
import uuid
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from verso.engine.constants import THUMBNAILS_DIRNAME, WORKING_SCALE
from verso.engine.io import scene_readers
from verso.engine.io.scene_readers import SceneInfo
from verso.engine.model.project import thumbnail_filename

_log = logging.getLogger(__name__)

# Pillow refuses images above ~179 megapixels as a possible "decompression
# bomb". Whole sections exported as PNG or JPEG are larger than that, and they
# are files the user chose, so the limit is lifted.
Image.MAX_IMAGE_PIXELS = None

# Default scale factor for working copies (fraction of original resolution).
# Used as a fallback when no per-import scale has been computed (e.g. lazily
# generating a thumbnail for a QuickNII-imported section).

# Target longest-side, in pixels, for the working copy of the *largest* image in
# an import batch. The per-batch scale is derived from this so the biggest
# section fits within THUMBNAIL_MAX_SIDE and every section shares one scale.
THUMBNAIL_MAX_SIDE = 2000
FILMSTRIP_MAX_SIDE = 150

# File extensions accepted as section images (New Project dialog file picker,
# drag-and-drop onto the overview). The trailing one is a multi-scene container
# format (see scene_readers.CONTAINER_EXTENSIONS) — one file may yield several
# sections, distinguished by Section.scene_index.
SUPPORTED_IMAGE_EXTENSIONS = (
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    *scene_readers.CONTAINER_EXTENSIONS,
)


def natural_key(stem: str) -> list[object]:
    """Sort key that orders embedded numbers numerically (``s2`` before ``s10``)."""
    # isdecimal, not isdigit: a superscript two is a digit that int() refuses.
    return [int(chunk) if chunk.isdecimal() else chunk for chunk in re.split(r"(\d+)", stem)]


def guess_slice_indices(paths: Sequence[str | Path]) -> list[int]:
    """Guess a slice index per file from numbers embedded in the filenames.

    A batch of histology filenames usually shares a layout where one numeric
    field is the section number and the rest are constants (mouse id, channel,
    magnification). This tokenises every filename stem into its numeric runs and
    picks the *token position* that best discriminates the series — preferring
    more distinct values, then a wider spread, then values that increase with
    the natural filename order. That position's integer becomes each file's
    slice index.

    Only token positions present in *every* file are eligible. When no such
    position carries usable numbers, indices fall back to ``1..N`` assigned by
    natural-sorted filename order.

    Args:
        paths: Source image paths (any order).

    Returns:
        One slice index per input path, in the same order as ``paths``. Values
        may be non-contiguous and may repeat; the caller can override them.
    """
    n = len(paths)
    stems = [Path(p).stem for p in paths]
    per_file = [[int(tok) for tok in re.findall(r"\d+", stem)] for stem in stems]
    max_tokens = max((len(nums) for nums in per_file), default=0)

    name_order = sorted(range(n), key=lambda i: natural_key(stems[i]))

    best: tuple[int, int, float, int] | None = None
    for j in range(max_tokens):
        if any(len(nums) <= j for nums in per_file):
            continue  # not present in every file — ineligible
        values = [nums[j] for nums in per_file]
        distinct = len(set(values))
        spread = max(values) - min(values)
        ordered = [per_file[i][j] for i in name_order]
        rising = sum(a < b for a, b in itertools.pairwise(ordered))
        monotonic = rising / (n - 1) if n > 1 else 0.0
        score = (distinct, spread, monotonic, -j)
        if best is None or score > best:
            best = score

    if best is None:
        # No fully-covered numeric field: assign 1..N by natural name order.
        indices = [0] * n
        for rank, i in enumerate(name_order, start=1):
            indices[i] = rank
        return indices

    chosen = -best[3]
    return [nums[chosen] for nums in per_file]


def enumerate_scenes(path: str | Path) -> list[SceneInfo]:
    """List the importable scenes in *path*.

    Container formats (CZI) may expose several scenes; every other format is
    a single scene at index 0. Each :class:`~verso.engine.io.scene_readers.SceneInfo`
    carries a display name and the scene's full-resolution ``(width, height)``.
    """
    if scene_readers.is_container(path):
        return scene_readers.enumerate_scenes(path)
    # Single-image formats are always one scene; dimensions are best-effort so
    # this stays pure path handling when the file is missing or not yet on disk.
    try:
        w, h = image_dimensions(path)
    except Exception:
        _log.debug("Could not read dimensions for %s; using 0×0", path, exc_info=True)
        w, h = 0, 0
    return [SceneInfo(0, Path(path).stem, w, h)]


# ---------------------------------------------------------------------------
# Low-level loaders
# ---------------------------------------------------------------------------


def _is_tiff(path: str | Path) -> bool:
    return Path(path).suffix.lower() in (".tif", ".tiff")


def image_dimensions(path: str | Path, scene_index: int = 0) -> tuple[int, int]:
    """Return image dimensions as ``(width, height)`` without full decoding.

    For container formats (CZI) the dimensions are those of the requested
    *scene* at full resolution. A TIFF is measured with tifffile, the library
    that also reads its pixels, so a TIFF that tifffile cannot open raises here.
    """
    if scene_readers.is_container(path):
        return scene_readers.scene_dimensions(path, scene_index)
    if _is_tiff(path):
        import tifffile

        with tifffile.TiffFile(str(path)) as tif:
            shape, axes = tif.series[0].shape, tif.series[0].axes
        return int(shape[axes.index("X")]), int(shape[axes.index("Y")])
    with Image.open(str(path)) as im:
        return im.size


def compute_working_scale(
    paths: list[str | Path | tuple[str | Path, int]],
    max_side: int = THUMBNAIL_MAX_SIDE,
) -> float:
    """Compute a single working-copy scale factor for an import batch.

    Reads the dimensions of every image (without fully decoding them), finds the
    largest longest-side across the batch, and returns the scale that brings
    that largest image's longest side down to ``max_side``. The same factor is
    meant to be applied to every section so they share a consistent resolution.

    The factor is rounded to two decimal places and never upscales (capped at
    ``1.0``). Images whose dimensions cannot be read are skipped.

    Args:
        paths: Source images in the import batch. Each entry is a path, or a
            ``(path, scene_index)`` tuple for a specific scene of a container
            file (so a multi-scene CZI is measured scene-by-scene).
        max_side: Target longest-side, in pixels, for the largest image.

    Returns:
        Scale factor in ``(0, 1]``, rounded to two decimals. Falls back to
        :data:`WORKING_SCALE` when no dimensions could be read.
    """
    longest = 0
    for entry in paths:
        path, scene_index = entry if isinstance(entry, tuple) else (entry, 0)
        try:
            w, h = image_dimensions(path, scene_index)
        except Exception:
            _log.warning("Skipping %s in working-scale calc: unreadable dims", path, exc_info=True)
            continue
        longest = max(longest, w, h)

    if longest == 0:
        return WORKING_SCALE
    if longest <= max_side:
        return 1.0

    scale = round(max_side / longest, 2)
    # Guard against very large images rounding the factor down to 0.0.
    return max(scale, 0.01)


# ---------------------------------------------------------------------------
# Layout + normalization
# ---------------------------------------------------------------------------


def _stretch_uint8(image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.8) -> np.ndarray:
    """Percentile contrast stretch to uint8."""
    # Both percentiles in one call: one partial sort of the plane instead of two.
    lo, hi = (float(value) for value in np.percentile(image, [low_pct, high_pct]))
    if hi <= lo:
        if image.dtype == np.uint8:
            return image.copy()
        return np.zeros_like(image, dtype=np.uint8)
    if image.dtype in (np.uint8, np.uint16):
        # Stretch each possible value once and look the pixels up: the same
        # arithmetic per value, without a float copy of the whole plane.
        values = np.arange(np.iinfo(image.dtype).max + 1, dtype=image.dtype)
        return _stretch_values(values, lo, hi)[image]
    return _stretch_values(image, lo, hi)


def _stretch_values(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map ``lo..hi`` linearly onto 0..255, clipped, as uint8."""
    out = (values.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return out.clip(0, 255).astype(np.uint8)


def _stretch_per_channel(image: np.ndarray) -> np.ndarray:
    """Apply percentile stretch independently per channel.

    Input is expected ``(H, W, C)``; output is the same shape, uint8.
    """
    if image.ndim == 2:
        return _stretch_uint8(image)
    out = np.empty(image.shape, dtype=np.uint8)
    for c in range(image.shape[2]):
        out[:, :, c] = _stretch_uint8(image[:, :, c])
    return out


def _tiff_layout(series) -> tuple[str, int | None]:
    """Return the axes to read a TIFF series with, and the index of its alpha sample.

    tifffile labels every axis of a series. An axis it cannot name (``Q``, or
    ``I`` for pages saved without a description) holds channels, however many,
    except in an RGB file (one with an ``S`` axis), where only its first page is
    read. A sample is alpha only when the file says so (TIFF ExtraSamples).

    The probe (:func:`probe_channels`) and the reader
    (:func:`_read_tiff_scene_native`) both use this, so the channel list always
    matches the image.
    """
    import tifffile

    axes = series.axes.upper()
    if "S" not in axes:
        axes = axes.replace("Q", "C").replace("I", "C")
        return axes, None
    page = series.keyframe
    alpha_kinds = (tifffile.EXTRASAMPLE.ASSOCALPHA, tifffile.EXTRASAMPLE.UNASSALPHA)
    for i, kind in enumerate(page.extrasamples):
        if kind in alpha_kinds:
            # Extra samples follow the colour samples.
            return axes, page.samplesperpixel - len(page.extrasamples) + i
    return axes, None


def _read_tiff_scene_native(path: str | Path) -> np.ndarray:
    """Read the first series of a TIFF as ``(H, W, C)`` native dtype.

    The axes come from :func:`_tiff_layout`; :func:`~verso.engine.io.scene_readers.reduce_to_hwc`
    then max-projects ``Z``, takes the first element of any other axis that is
    not a channel (``T``), and moves the channels last.
    """
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        series = tif.series[0]
        axes, alpha = _tiff_layout(series)
        arr = series.asarray()
    if alpha is not None:
        arr = np.delete(arr, alpha, axis=axes.index("S"))
    return scene_readers.reduce_to_hwc(arr, axes)


def _read_pillow_native(path: str | Path) -> np.ndarray:
    """Read a PNG or JPEG as ``(H, W, C)`` native dtype, without its alpha band."""
    with Image.open(str(path)) as im:
        has_alpha = "A" in im.getbands()  # always the last band (LA, PA, RGBA)
        arr = np.atleast_3d(np.asarray(im))
    return arr[:, :, :-1] if has_alpha else arr


def _read_original_native(path: str | Path, scene_index: int = 0, zoom: float = 1.0) -> np.ndarray:
    """Read one scene of an original image as ``(H, W, C)`` native dtype.

    Dispatches by format: container files (CZI) via
    :mod:`verso.engine.io.scene_readers` (honouring ``zoom`` for a memory-cheap
    reduced read); TIFF via the axis-aware reader; everything else via Pillow.
    The returned array is already channels-last and Z/T-flattened — feed it to
    :func:`_stretch_per_channel` for a display copy.
    """
    if scene_readers.is_container(path):
        return scene_readers.read_scene(path, scene_index, zoom)
    if _is_tiff(path):
        return _read_tiff_scene_native(path)
    return _read_pillow_native(path)


def load_full_res_raw(path: str | Path, scene_index: int = 0) -> np.ndarray:
    """Load an original image as ``(H, W, C)`` in its **native dtype**, un-stretched.

    Unlike :func:`ensure_working_copy` (which percentile-stretches to uint8 for
    display), this preserves the raw pixel values so intensity
    quantification is faithful. Z-stacks are max-projected and the first timepoint
    is used (uniform flattening rule). Reads the full-resolution file every call —
    callers that need it repeatedly should cache the result.

    Args:
        path: Path to the original image file.
        scene_index: Scene to read for container formats (CZI); ignored for
            single-image formats.

    Returns:
        ``(H, W, C)`` array in the file's native dtype and channel layout.
    """
    return _read_original_native(path, scene_index, zoom=1.0)


# ---------------------------------------------------------------------------
# Resize (multichannel-aware)
# ---------------------------------------------------------------------------


def _resize_multichannel(image: np.ndarray, new_size: tuple[int, int]) -> np.ndarray:
    """Lanczos-resize an ``(H, W)`` or ``(H, W, C)`` uint8 array.

    new_size is ``(new_w, new_h)`` to match PIL convention.
    """
    if image.ndim == 2:
        pil = Image.fromarray(image, mode="L").resize(new_size, Image.LANCZOS)
        return np.array(pil)

    new_w, new_h = new_size
    out = np.empty((new_h, new_w, image.shape[2]), dtype=image.dtype)
    for c in range(image.shape[2]):
        pil = Image.fromarray(image[:, :, c], mode="L").resize(new_size, Image.LANCZOS)
        out[:, :, c] = np.array(pil)
    return out


def resize_to_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Resize image so its longest side ≤ max_side. Multichannel-aware."""
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image, 1.0

    scale = max_side / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return _resize_multichannel(image, (new_w, new_h)), scale


def resize_by_scale(image: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """Resize image by a fixed scale factor. Multichannel-aware."""
    if scale == 1.0:
        return image, 1.0

    h, w = image.shape[:2]
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return _resize_multichannel(image, (new_w, new_h)), scale


# ---------------------------------------------------------------------------
# Working copy
# ---------------------------------------------------------------------------


def _canonical_thumbnail(section) -> Path:
    """Return the OME-TIFF working-copy path for *section*.

    That is ``section.thumbnail_path``, which every project sets. Without one,
    a ``thumbnails/`` subfolder next to the original image: a project that
    ``load_quicknii`` / ``load_visualign`` / ``load_deepslice`` returns has no
    thumbnail paths, and a script may export it without saving it first.
    """
    if section.thumbnail_path:
        return Path(section.thumbnail_path)
    thumb_dir = Path(section.original_path).parent / THUMBNAILS_DIRNAME
    return thumb_dir / thumbnail_filename(section.original_path, section.scene_index)


def read_working_copy(section) -> np.ndarray | None:
    """Return the section's working copy if it is on disk, without creating it.

    Args:
        section: A :class:`~verso.engine.model.project.Section` instance.

    Returns:
        uint8 ``(H, W, C)`` array, or ``None`` when the file is missing or unreadable.
    """
    canonical = _canonical_thumbnail(section)
    if not canonical.exists():
        return None
    try:
        return _load_working_copy(canonical)
    except Exception:
        _log.warning("Cached thumbnail %s unreadable", canonical, exc_info=True)
        return None


def ensure_working_copy(
    section,
    working_scale: float,
) -> np.ndarray | None:
    """Return the working-resolution multichannel array for a section.

    1. The OME-TIFF ``{thumbnails_dir}/{stem}-thumb.ome.tif`` is used if it
       exists and reads.
    2. Otherwise the original image is loaded, downscaled and saved there.

    The section is not changed, so this can run on any thread.

    Args:
        section: A :class:`~verso.engine.model.project.Section` instance.
        working_scale: The project's :attr:`Project.working_scale`. Used only
            when regenerating from the original (2); a cached copy is returned
            unchanged.
            **Always pass the project value** —
            every section in a project must share one scale, so this is required
            (no default) to make an accidental mis-scaled regeneration impossible.

    Returns:
        uint8 ``(H, W, C)`` array, or ``None`` if no source image is available.
    """
    # 1. Working copy already on disk.
    img = read_working_copy(section)
    if img is not None:
        return img

    # 2. No cached thumbnail — generate from original image.
    orig = Path(section.original_path)
    scene_index = section.scene_index
    if not orig.exists():
        _log.warning("Original image missing for section %s: %s", section.id, orig)
        return None
    _log.info(
        "Generating working copy for %s (scene %d, scale=%.3f)",
        orig.name,
        scene_index,
        working_scale,
    )

    is_container = scene_readers.is_container(orig)
    try:
        # Containers can decode a reduced-resolution scene directly (memory-cheap);
        # other formats read full-res then downscale the uint8 copy.
        raw = _read_original_native(orig, scene_index, zoom=working_scale if is_container else 1.0)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load image '{orig.name}': {exc}\n\n"
            "If this is a compressed TIFF, make sure 'imagecodecs' is installed."
        ) from exc

    img = _stretch_per_channel(raw)  # uint8 (H, W, C), already channels-last

    if is_container:
        # The reduced read is ~working_scale already; snap to the exact target so
        # every section shares one uniform working_scale (full-res × working_scale).
        full_w, full_h = image_dimensions(orig, scene_index)
        target_w = max(1, round(full_w * working_scale))
        target_h = max(1, round(full_h * working_scale))
        if (img.shape[1], img.shape[0]) != (target_w, target_h):
            img = _resize_multichannel(img, (target_w, target_h))
        channel_names = probe_channels(orig, scene_index)
    else:
        img, _ = resize_by_scale(img, working_scale)
        channel_names = _default_channel_names(img.shape[2])

    if len(channel_names) != img.shape[2]:
        channel_names = _default_channel_names(img.shape[2])

    canonical = _canonical_thumbnail(section)
    try:
        _save_ome_tiff(img, canonical, channel_names=channel_names)
    except OSError:
        # Also on Windows when another reader holds the file open: the copy is
        # used now and made again next time.
        _log.warning("Could not cache working copy to %s", canonical, exc_info=True)

    return img


def _load_working_copy(path: Path) -> np.ndarray:
    """Read a cached working copy back as the uint8 ``(H, W, C)`` array that was saved.

    The file is already the stretched copy, so it is not stretched again. Its
    layout is read from its axes like an original's (:func:`_read_tiff_scene_native`).
    """
    img = _read_tiff_scene_native(path)
    return img if img.dtype == np.uint8 else _stretch_per_channel(img)


def _default_channel_names(n: int) -> list[str]:
    return [f"Ch {i}" for i in range(n)]


def _save_ome_tiff(image: np.ndarray, path: Path, channel_names: list[str]) -> None:
    """Write an ``(H, W, C)`` uint8 array as a multichannel OME-TIFF.

    Channel names are stored in the OME XML metadata. The file is written to a
    temporary file next to ``path`` that then replaces it, so a reader on
    another thread sees either no file or a whole one. The temporary name is
    unique, because two threads can make the same working copy at once.
    """
    import tifffile

    if image.ndim == 2:  # noqa: SIM108 — per-branch shape comments are clearer than a ternary
        data = image[np.newaxis, ...]  # (1, H, W)
    else:
        data = np.transpose(image, (2, 0, 1))  # (H, W, C) → (C, H, W)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tifffile.imwrite(
            str(tmp),
            data,
            photometric="minisblack",
            ome=True,  # tifffile writes OME by itself only for a name ending in .ome.tif
            metadata={"axes": "CYX", "Channel": {"Name": list(channel_names)}},
        )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def probe_channels(path: str | Path, scene_index: int = 0) -> list[str]:
    """Return one name per channel of a source image, without decoding its pixels.

    The count always matches :func:`load_full_res_raw`: for a TIFF it comes from
    the same axes the reader uses (:func:`_tiff_layout`), for PNG / JPEG from
    Pillow's bands without alpha, for container formats (CZI) from the file's
    metadata. The names are the OME / CZI channel names when the file has one
    per channel, otherwise ``["Ch 0", "Ch 1", …]``. A file that cannot be read
    counts as one channel.
    """
    if scene_readers.is_container(path):
        try:
            return scene_readers.channel_names(path, scene_index)
        except Exception:
            _log.debug("Channel-name probe failed for container %s", path, exc_info=True)
            return _default_channel_names(1)
    try:
        if not _is_tiff(path):
            with Image.open(str(path)) as im:
                bands = im.getbands()
            return _default_channel_names(len(bands) - ("A" in bands))
        import tifffile

        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0]
            axes, alpha = _tiff_layout(series)
            ome_xml = tif.ome_metadata
        n = math.prod(size for size, axis in zip(series.shape, axes, strict=True) if axis in "CS")
        if alpha is not None:
            n -= 1
    except Exception:
        _log.debug("Channel probe failed for %s", path, exc_info=True)
        return _default_channel_names(1)
    names = _extract_ome_channel_names(ome_xml) if ome_xml else []
    # An OME file with several images lists the channels of all of them.
    return names if len(names) == n else _default_channel_names(n)


def _extract_ome_channel_names(ome_xml: str) -> list[str]:
    """Pull <Channel Name="..."> values out of an OME XML string."""
    return re.findall(r'<Channel[^>]*Name="([^"]+)"', ome_xml)


def load_filmstrip_thumbnail(section, working_scale: float) -> np.ndarray | None:
    """Return a tiny (≤ FILMSTRIP_MAX_SIDE) grayscale RGB tile for the filmstrip.

    Uses a max-projection across channels so any signal channel contributes;
    tiles are grayscale so a channel change does not recomposite them.

    Args:
        section: The section to render.
        working_scale: The project's :attr:`Project.working_scale`, forwarded to
            :func:`ensure_working_copy` for any on-demand regeneration.
    """
    arr = ensure_working_copy(section, working_scale)
    if arr is None:
        return None

    gray = arr if arr.ndim == 2 else arr.max(axis=2)
    # Resize the one plane, then repeat it: the same tile as resizing three
    # identical channels, for a third of the work.
    gray, _ = resize_to_max_side(gray, FILMSTRIP_MAX_SIDE)
    return np.stack([gray, gray, gray], axis=2)
