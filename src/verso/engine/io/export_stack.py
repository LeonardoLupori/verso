"""Export an aligned, un-warped TIFF stack of section images.

This inverts the registration: instead of warping the atlas overlay onto the
(deformed) section, it resamples each section *into the atlas frame*. The
result is a multi-page TIFF where every page is the section's intensity data
laid onto a clean, axis-aligned atlas slice ("the closest atlas section"), with
both the nonlinear warp and the affine rotation/shear/stretch undone. Every page
shares the same atlas-voxel grid, so the stack is mutually co-registered and
overlays the reference atlas annotation directly.

Inverse pipeline, per output pixel (a voxel on the canonical plane):

    atlas voxel ──(inverse affine)──▶ atlas-overlay (s, t)
                ──(inverse warp)─────▶ section image (s', t')
                ──(sample)───────────▶ section intensity

The inverse affine is a single pseudo-inverse of the section's anchoring applied
across the whole output grid; the inverse warp reuses
:func:`verso.engine.warping.warp_points_atlas_to_section` (atlas → section
direction); the final sample is one :func:`cv2.remap` per channel.

Two optional post-steps:
  * background masking — set pixels outside the section's slice mask (and outside
    the section's coverage) to a flat colour (black or white);
  * slice-index merge — max-project pages that share a ``slice_index`` into one,
    reconstructing a single physical section that was imaged as several pieces.
"""

from __future__ import annotations

import itertools
import logging
import math
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile

from verso.engine.anchoring import (
    anchoring_center,
    anchoring_to_vectors,
    make_atlas_sample_grid,
    project_onto_plane,
)
from verso.engine.atlas import AtlasVolume
from verso.engine.cancel import CancelCallback
from verso.engine.export_rules import (
    ExportRules,
    ExportRun,
    Step,
    check_sections,
    has_slice_mask,
    make_export_dir,
    run_per_section,
    write_export_info,
)
from verso.engine.io.image_io import ensure_working_copy
from verso.engine.model.project import Project, Section
from verso.engine.preprocessing import apply_flip, load_mask
from verso.engine.warping import warp_points_atlas_to_section

_log = logging.getLogger(__name__)


@dataclass
class ExportStackOptions:
    """User-selected parameters for an aligned-stack export.

    The slicing axis is taken from ``Project.interpolation_axis``; all
    working-resolution channels are always preserved.
    """

    # Output resolution relative to the atlas voxel grid: 1 == one output pixel
    # per atlas voxel along the plane, higher == bigger.
    scale: float = 4.0
    # ``None`` keeps the full section (uncovered area stays black). "black" or
    # "white" sets every pixel outside the slice mask (and outside coverage) to
    # that flat colour.
    background: str | None = None
    # Max-project pages that share a ``slice_index`` into one page.
    merge_by_slice_index: bool = False


def canonical_page_size(atlas: AtlasVolume, axis: int, scale: float) -> tuple[int, int]:
    """Width and height in pixels of a page of the aligned stack.

    Args:
        atlas: Atlas volume, used for plane dimensions only.
        axis: Slicing axis in anchoring voxel order (0 = LR, 1 = AP, 2 = DV).
        scale: Output resolution multiplier relative to the atlas voxel grid.

    Returns:
        ``(out_w, out_h)``, each at least 1.
    """
    width_vox, height_vox = atlas.axis_plane_dims(axis)
    return max(1, round(width_vox * scale)), max(1, round(height_vox * scale))


def build_canonical_remap(
    section: Section,
    atlas: AtlasVolume,
    axis: int,
    scale: float,
    work_w: int,
    work_h: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build ``cv2.remap`` maps pulling the section onto its canonical atlas plane.

    Args:
        section: Section whose registration (anchoring + control points) is inverted.
        atlas: Atlas volume, used for plane dimensions only.
        axis: Slicing axis in anchoring voxel order (0 = LR, 1 = AP, 2 = DV).
        scale: Output resolution multiplier relative to the atlas voxel grid.
        work_w: Working-image width in pixels (sample source).
        work_h: Working-image height in pixels.

    Returns:
        ``(map_x, map_y, out_w, out_h)`` where the maps are ``(out_h, out_w)``
        float32 arrays for :func:`cv2.remap`. Output pixels not covered by the
        section are set to ``-1`` so ``BORDER_CONSTANT`` yields the border value
        and ``map_x >= 0`` recovers the coverage mask.
    """
    out_w, out_h = canonical_page_size(atlas, axis, scale)

    # Canonical (straight) atlas plane at this section's registered position.
    plane = section.alignment.registered_anchoring
    if plane is None:
        raise ValueError(f"Section {section.id!r} has no saved alignment.")
    position = float(anchoring_center(plane)[axis])
    canonical = atlas.canonical_plane_anchoring(position, axis)
    grid = make_atlas_sample_grid(canonical, out_w, out_h)  # (H, W, 3) atlas voxels

    # Inverse affine: atlas voxel -> section atlas-overlay (s, t), every pixel
    # at once.
    st = project_onto_plane(grid, *anchoring_to_vectors(plane))  # (H, W, 2)

    # Coverage: voxels whose (s, t) fall outside the section frame have no data.
    covered = (
        (st[:, :, 0] >= 0.0) & (st[:, :, 0] <= 1.0) & (st[:, :, 1] >= 0.0) & (st[:, :, 1] <= 1.0)
    )

    # Inverse warp: atlas-overlay (s, t) -> section image (s', t').
    cps = section.warp.control_points
    if cps:
        src = np.array([[cp.src_x, cp.src_y] for cp in cps], dtype=np.float64)
        dst = np.array([[cp.dst_x, cp.dst_y] for cp in cps], dtype=np.float64)
        sec = warp_points_atlas_to_section(st.reshape(-1, 2), src, dst, work_w, work_h)
        sec = sec.reshape(out_h, out_w, 2)
    else:
        sec = st

    map_x = (sec[:, :, 0] * work_w).astype(np.float32)
    map_y = (sec[:, :, 1] * work_h).astype(np.float32)
    map_x[~covered] = -1.0
    map_y[~covered] = -1.0
    return map_x, map_y, out_w, out_h


def export_section_aligned(
    section: Section,
    project: Project,
    atlas: AtlasVolume,
    scale: float,
    *,
    apply_slice_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resample one section onto its canonical atlas plane.

    Args:
        section: Section to export.
        project: Owning project (for ``working_scale`` and ``interpolation_axis``).
        atlas: Atlas volume defining the canonical plane.
        scale: Output resolution multiplier relative to the atlas voxel grid.
        apply_slice_mask: If True, intersect the valid region with the section's
            slice mask (when one exists) so pixels outside the tissue are dropped.

    Returns:
        ``(page, valid)`` where ``page`` is an ``(out_h, out_w, C)`` uint8 image
        with intensities zeroed outside ``valid`` (clean for max-projection), and
        ``valid`` is an ``(out_h, out_w)`` bool mask of pixels carrying real data.
        ``None`` if the section has no usable anchoring or no working image.
    """
    if not section.alignment.is_registered:
        return None
    work = ensure_working_copy(section, project.working_scale)
    if work is None:
        return None
    # Control points and the slice mask live in the *displayed* (flipped) space,
    # so apply the same flips render_section_rgb does before sampling.
    work = apply_flip(work, section.preprocessing)
    if work.ndim == 2:
        work = work[:, :, np.newaxis]
    work_h, work_w = work.shape[:2]

    map_x, map_y, _out_w, _out_h = build_canonical_remap(
        section, atlas, project.interpolation_axis_index, scale, work_w, work_h
    )
    covered = map_x >= 0.0

    valid = covered
    if apply_slice_mask and has_slice_mask(section):
        mask_path = section.preprocessing.slice_mask_path
        mask = apply_flip(
            load_mask(mask_path, (work_h, work_w)).astype(np.uint8), section.preprocessing
        )
        mask_warp = cv2.remap(
            mask,
            map_x,
            map_y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid = covered & (mask_warp > 0)

    channels = [
        cv2.remap(
            np.ascontiguousarray(work[:, :, c]),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        for c in range(work.shape[2])
    ]
    page = np.dstack(channels)
    page[~valid] = 0  # neutral background so max-projection / merge stays clean
    return page, valid


def finalize_aligned_pages(
    entries: list[tuple[int, np.ndarray, np.ndarray]],
    options: ExportStackOptions,
) -> list[np.ndarray]:
    """Apply slice-index merge and background colour to per-section results.

    Args:
        entries: ``(slice_index, page, valid)`` tuples in page order, where
            ``page`` is intensity-zeroed outside ``valid`` (as returned by
            :func:`export_section_aligned`).
        options: Export options (``merge_by_slice_index``, ``background``).

    Returns:
        Finished ``(H, W, C)`` uint8 pages ready to write.
    """
    if options.merge_by_slice_index:
        merged: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        order: list[int] = []
        for slice_index, page, valid in entries:
            if slice_index not in merged:
                merged[slice_index] = (page.copy(), valid.copy())
                order.append(slice_index)
            else:
                acc_page, acc_valid = merged[slice_index]
                np.maximum(acc_page, page, out=acc_page)
                np.logical_or(acc_valid, valid, out=acc_valid)
        pairs = [merged[i] for i in order]
    else:
        pairs = [(page, valid) for _, page, valid in entries]

    if options.background is not None:
        bg = 255 if options.background == "white" else 0
        for page, valid in pairs:
            page[~valid] = bg

    return [page for page, _ in pairs]


def stack_uses(options: ExportStackOptions) -> frozenset[Step]:
    """The steps an aligned stack depends on: the mask only with a background colour."""
    uses = {Step.ALIGNMENT, Step.CONTROL_POINTS}
    if options.background is not None:
        uses.add(Step.MASK)
    return frozenset(uses)


def _page_groups(sections: list[Section], merge_by_slice_index: bool) -> list[list[Section]]:
    """The sections that make each page of the stack, in page order.

    Without merge every section is a page of its own. With merge, the sections that
    share a ``slice_index`` make one page, in order of first appearance.
    """
    if not merge_by_slice_index:
        return [[section] for section in sections]
    groups: dict[int, list[Section]] = {}
    for section in sections:
        groups.setdefault(section.slice_index, []).append(section)
    return list(groups.values())


def export_aligned_stack(
    sections: list[Section],
    project: Project,
    atlas: AtlasVolume,
    options: ExportStackOptions,
    exports_dir: Path,
    *,
    rules: ExportRules | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: CancelCallback | None = None,
) -> ExportRun:
    """Resample sections onto canonical atlas planes and write one OME-TIFF stack.

    Writes ``aligned_stack_<ts>/aligned_stack.ome.tif`` and ``export_info.json``
    under ``exports_dir``. Sections are chosen by the export rules. Pages are
    made and written one at a time, so memory does not grow with the number of
    pages. A section that cannot be resampled is reported in
    ``ExportRun.errors`` and listed under ``"failed"`` in ``export_info.json``;
    its page is left blank (in the background colour), so the stack keeps one
    page per planned section (per slice index with merge). Nothing is written
    when no section produced a page (``ExportRun.out_dir`` is then ``None``),
    and a cancelled run removes its output folder.

    Args:
        sections: Sections to export, in the desired page order.
        project: Owning project.
        atlas: Atlas volume defining the canonical plane.
        options: Export options (scale, background, merge).
        exports_dir: Folder the timestamped output folder is created in.
        rules: Export rules to apply; ``None`` uses ``project.export_rules``.
        on_progress: Called as ``(done, total, image_name)`` before each section.
        should_cancel: Checked before each section; when it returns True the
            run stops.

    Raises:
        ExportStopped: When the export rules stop the export.
        Cancelled: When ``should_cancel`` stopped the run.
    """
    plan = check_sections(sections, rules or project.export_rules, stack_uses(options))
    groups = _page_groups(plan.sections, options.merge_by_slice_index)
    out_w, out_h = canonical_page_size(atlas, project.interpolation_axis_index, options.scale)
    channel_names = [c.name for c in project.channels]
    errors: list[str] = []
    sections_done = 0

    def resample(section: Section) -> tuple[int, np.ndarray, np.ndarray]:
        result = export_section_aligned(
            section, project, atlas, options.scale, apply_slice_mask=options.background is not None
        )
        if result is None:
            raise ValueError("no readable working image")
        page, valid = result
        if not channel_names:  # a project without a channel list: the first page decides
            channel_names.extend(f"Ch {i}" for i in range(page.shape[2]))
        if page.shape[2] != len(channel_names):
            raise ValueError(f"{page.shape[2]} channel(s), but the stack has {len(channel_names)}")
        return section.slice_index, page, valid

    def make_page(group: list[Section]) -> np.ndarray | None:
        """The finished page of one group, or None when every section of it failed."""
        nonlocal sections_done
        done_before = sections_done

        def progress(done: int, _total: int, name: str) -> None:
            if on_progress is not None:
                on_progress(done_before + done, len(plan.sections), name)

        entries, group_errors = run_per_section(
            group, resample, on_progress=progress, should_cancel=should_cancel
        )
        sections_done += len(group)
        errors.extend(group_errors)
        if not entries:
            return None
        return finalize_aligned_pages(entries, options)[0]

    pages = (make_page(group) for group in groups)
    # Make the pages up to the first good one before writing anything: no folder
    # is made when every section fails, and a project without a channel list
    # takes its channel count from that page.
    failed_before = 0
    first_page = None
    for page in pages:
        if page is not None:
            first_page = page
            break
        failed_before += 1
    if first_page is None:
        return ExportRun(plan, None, errors=errors)

    background = 255 if options.background == "white" else 0
    blank = np.full((out_h, out_w, len(channel_names)), background, dtype=np.uint8)

    def planes() -> Iterator[np.ndarray]:
        """The (H, W) planes of every page, in Z then C order, as tifffile writes them."""
        for page in itertools.chain([None] * failed_before, [first_page], pages):
            yield from np.moveaxis(blank if page is None else page, 2, 0)

    shape = (len(groups), len(channel_names), out_h, out_w)
    out_dir = make_export_dir(exports_dir, "aligned_stack")
    out_path = out_dir / "aligned_stack.ome.tif"
    try:
        tifffile.imwrite(
            out_path,
            planes(),
            shape=shape,
            dtype=np.uint8,
            photometric="minisblack",
            metadata={"axes": "ZCYX", "Channel": {"Name": channel_names}},
            # tifffile cannot size a stream of planes, so it would not switch to
            # BigTIFF on its own; this is the size at which imwrite switches.
            bigtiff=math.prod(shape) > 2**32 - 2**25,
        )
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)  # a cancelled or failed export keeps nothing
        raise
    write_export_info(out_dir, plan, errors)
    _log.info("Aligned stack written: %d page(s) → %s", len(groups), out_path)
    return ExportRun(plan, out_dir, [out_path], errors)
