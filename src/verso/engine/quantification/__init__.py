"""Region quantification — public entry points.

Quantify raw image pixels and user annotations of an aligned VERSO project against
the atlas. Three analyses, each usable from the GUI or as a scripting call that
reads only ``project-verso.json``:

* :func:`quantify_intensity` — per-region, per-channel mean + total pixel value.
* :func:`quantify_area` — the same, restricted to an area annotation's footprint.
* :func:`quantify_dots` — per-dot atlas coordinates + per-region counts/density.

All return **lists of dicts** (``pd.DataFrame(rows)`` for pandas users). With
``QuantifyOptions.out_dir`` set they are also written as CSVs under
``exports/quantification_<ts>/``, next to an ``export_info.json``. See
``.claude/quantification.md``.

Which sections are quantified, and how, is decided by the project's export
rules (:mod:`verso.engine.export_rules`), like every other export.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from verso.engine.cancel import CancelCallback, check_cancelled
from verso.engine.export_rules import (
    ExportPlan,
    ExportRules,
    Step,
    check_sections,
    make_export_dir,
    write_export_info,
)
from verso.engine.io.annotation_io import slugify
from verso.engine.model.annotation import image_match_key
from verso.engine.quantification.aggregate import (
    LEVELS,
    RegionAggregator,
    add_dot_aggregation_columns,
    region_grouping_unsupported_reason,
    regroup_dots_region,
    regroup_intensity,
)
from verso.engine.quantification.area import area_scope
from verso.engine.quantification.dots import process_section_dots
from verso.engine.quantification.intensity import RegionAccumulator, match_to_raw
from verso.engine.quantification.region_map import region_map
from verso.engine.quantification.tables import dots_region_rows, intensity_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from verso.engine.atlas import AtlasVolume
    from verso.engine.model.project import Project, Section
    from verso.engine.registration import VersoRegistration

__all__ = [
    "QuantificationError",
    "QuantifyOptions",
    "check_originals_reachable",
    "quantify_area",
    "quantify_dots",
    "quantify_intensity",
]


class QuantificationError(RuntimeError):
    """The run cannot proceed (no sections, unreachable images, unknown channel)."""


# Quantification depends on every step; see verso.engine.export_rules.
QUANTIFY_USES = frozenset(Step)


@dataclass
class QuantifyOptions:
    """Options shared by the three quantifications.

    Which sections are used, and how, is not an option here: it follows the
    export rules (``project.export_rules``, or the ``rules`` argument).

    Attributes:
        channels: Channel names to quantify (intensity/area). ``None`` = all.
        aggregate: Subset of ``("mid", "coarse")`` — extra aggregated outputs.
        per_slice: If True, produce one independent output per section instead of
            a pooled project-wide result.
        split_hemispheres: If True, split every region into left/right buckets
            (a ``hemisphere`` column, ``l``/``r``, or ``none`` for out-of-atlas
            background). Hemisphere is sampled per-pixel from the atlas through the
            same warp as the region labels. Regions present on only one side yield a
            single row; no assumption of symmetry or of the interpolation axis.
        out_dir: Base directory to write CSVs under (a timestamped
            ``quantification_<ts>/`` folder is created inside). ``None`` = return
            records only, write nothing.
    """

    channels: list[str] | None = None
    aggregate: tuple[str, ...] = ()
    per_slice: bool = False
    split_hemispheres: bool = False
    out_dir: str | Path | None = None

    def __post_init__(self) -> None:
        bad = [a for a in self.aggregate if a not in LEVELS]
        if bad:
            raise ValueError(f"aggregate must be a subset of {LEVELS}, got {bad}")


# ---------------------------------------------------------------------------
# Setup / preconditions
# ---------------------------------------------------------------------------


def _prepare(
    project: str | Path | Project,
    project_dir: str | Path | None,
    atlas: AtlasVolume | None,
    options: QuantifyOptions,
) -> tuple[VersoRegistration, Project, AtlasVolume, Path]:
    """Resolve inputs to ``(reg, project, atlas, project_dir)``.

    Requested region grouping is checked here, before the atlas is loaded (which
    may download it).
    """
    from verso.engine.atlas import AtlasVolume as _AtlasVolume
    from verso.engine.model.project import Project as _Project
    from verso.engine.registration import VersoRegistration

    if isinstance(project, (str, Path)):
        path = Path(project)
        proj = _Project.load(path)
        pdir = path.parent if project_dir is None else Path(project_dir)
    else:
        proj = project
        if project_dir is None:
            raise ValueError("project_dir is required when passing a Project object")
        pdir = Path(project_dir)

    if options.aggregate:
        reason = region_grouping_unsupported_reason(proj.atlas.name)
        if reason is not None:
            raise QuantificationError(reason)

    reg = VersoRegistration.from_project(proj)
    atl = atlas if atlas is not None else _AtlasVolume(proj.atlas.name)
    return reg, proj, atl, pdir


def _resolve_original(section: Section, project_dir: Path) -> Path:
    """Resolve a section's original image path (relative to the project dir)."""
    p = Path(section.original_path)
    return p if p.is_absolute() else project_dir / p


def check_originals_reachable(sections: list[Section], project_dir: str | Path) -> list[str]:
    """Return the names of sections whose original image is not on disk."""
    pdir = Path(project_dir)
    return [s.image_key for s in sections if not _resolve_original(s, pdir).exists()]


def _plan_sections(project: Project, project_dir: Path, rules: ExportRules | None) -> ExportPlan:
    """Apply the export rules, then check that the chosen sections can be read."""
    if not project.sections:
        raise QuantificationError("The project has no sections.")
    plan = check_sections(project.sections, rules or project.export_rules, QUANTIFY_USES)
    if not plan.sections:
        raise QuantificationError("Every section was skipped by the export rules.")
    missing = check_originals_reachable(plan.sections, project_dir)
    if missing:
        raise QuantificationError(
            "Some original images are not reachable; fix the paths and retry:\n  "
            + "\n  ".join(missing)
        )
    return plan


def _channel_plan(
    project: Project, selected: list[str] | None, sections: list[Section], project_dir: Path
) -> tuple[list[int], list[str]]:
    """Return ``(channel_indices, column_labels)`` for the selected channels.

    A label is the channel's name as it appears in column names: made safe by
    :func:`slugify` and numbered where an earlier channel of the project has
    the same one (``GFP`` and ``GFP+`` give ``GFP`` and ``GFP_2``), so no
    channel's columns replace another's. A number never makes a label that
    another channel has. Channels come in project order; a name
    that several channels share selects all of them. A project without a
    channel list uses the first section's image's channels.

    Raises:
        QuantificationError: For an unknown channel name, or, when channels are
            selected, for an image whose number of channels differs from the
            channel list (checked before any pixel is read).
    """
    from verso.engine.io.image_io import probe_channels

    names_all = [c.name for c in project.channels] or probe_channels(
        _resolve_original(sections[0], project_dir), sections[0].scene_index
    )
    slugs = [slugify(name, "channel") for name in names_all]
    labels: list[str] = []
    for i, slug in enumerate(slugs):
        label, n = slug, 1
        if slug in slugs[:i]:  # a repeat: numbered, past every slug and label
            while label in slugs or label in labels:
                n += 1
                label = f"{slug}_{n}"
        labels.append(label)
    if selected is None:
        idxs = list(range(len(names_all)))
    else:
        for n in selected:
            if n not in names_all:
                raise QuantificationError(f"Unknown channel {n!r}; available: {names_all}")
        idxs = [i for i, n in enumerate(names_all) if n in selected]
    if idxs:
        for section in sections:
            path = _resolve_original(section, project_dir)
            n_image = len(probe_channels(path, section.scene_index))
            if n_image != len(names_all):
                raise QuantificationError(
                    f"{section.image_key} has {n_image} channel(s), but the project lists "
                    f"{len(names_all)}. Every image must have the project's channels."
                )
    return idxs, [labels[i] for i in idxs]


def _aggregator(atlas: AtlasVolume, options: QuantifyOptions) -> RegionAggregator | None:
    return RegionAggregator(atlas) if options.aggregate else None


def _make_ticker(
    on_progress: Callable[[int, int, str], None] | None,
    total: int,
    should_cancel: CancelCallback | None = None,
) -> Callable[[Section], None] | None:
    """Wrap ``on_progress`` and ``should_cancel`` as a per-section callback.

    The pooled and per-slice paths both funnel every section through one of the
    ``_*_unit`` helpers, so a single counter here covers both. The returned
    callback runs *before* each section is processed: it raises
    :class:`Cancelled` when ``should_cancel`` asks to stop, then reports
    ``(sections done, total, image name)``. With neither callback it is
    ``None`` (no bookkeeping).
    """
    if on_progress is None and should_cancel is None:
        return None
    done = 0

    def tick(section: Section) -> None:
        nonlocal done
        check_cancelled(should_cancel)
        if on_progress is not None:
            on_progress(done, total, Path(section.original_path).name)
        done += 1

    return tick


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def _write_outputs(
    options: QuantifyOptions,
    plan: ExportPlan,
    tables: dict[str, dict[str, list[dict]]],
    should_cancel: CancelCallback | None,
) -> None:
    """Write the CSV tables and ``export_info.json`` into a new output folder.

    ``tables`` maps a subfolder to its files: ``{"": files}`` for a pooled run,
    ``{slug: files}`` per slice. A cancel asked for before writing starts
    raises :class:`Cancelled`, so a cancelled run leaves no folder (one that
    lands while the files are written does not stop them).
    """
    check_cancelled(should_cancel)
    if options.out_dir is None:
        return
    from verso.engine.io.quant_export import write_result_tables

    root = make_export_dir(options.out_dir, "quantification")
    for subfolder, files in tables.items():
        write_result_tables(root / subfolder, files)
    write_export_info(root, plan)


# ---------------------------------------------------------------------------
# Pixel analyses (intensity + area)
# ---------------------------------------------------------------------------


def _pixel_unit(
    reg: VersoRegistration,
    atlas: AtlasVolume,
    sections: list[Section],
    project_dir: Path,
    options: QuantifyOptions,
    idxs: list[int],
    names: list[str],
    agg: RegionAggregator | None,
    scope_fn,
    file_prefix: str,
    tick: Callable[[Section], None] | None = None,
) -> tuple[dict, dict]:
    """Accumulate intensity for ``sections`` and build (return_dict, file_tables)."""
    from verso.engine.io.image_io import load_full_res_raw

    acc = RegionAccumulator(len(idxs))
    for section in sections:
        if tick is not None:
            tick(section)
        labels, slice_sc, hemi = region_map(
            reg, atlas, section, split_hemispheres=options.split_hemispheres
        )
        scope = scope_fn(section, slice_sc)
        raw = load_full_res_raw(_resolve_original(section, project_dir), section.scene_index)
        labels, scope, hemi = match_to_raw(labels, scope, raw.shape[:2], hemi)
        # Indexing with a list copies the whole image; the leading channels need no copy.
        channels = raw if idxs == list(range(len(idxs))) else raw[..., idxs]
        acc.add(labels, scope, channels, hemi)

    totals = acc.totals_as_lists()
    regions = intensity_rows(acc.counts, totals, atlas, names)
    ret: dict = {"regions": regions}
    files: dict = {file_prefix: regions}
    for level in options.aggregate:
        assert agg is not None
        grouped = regroup_intensity(acc.counts, totals, agg, level, atlas, names)
        ret[f"regions_{level}"] = grouped
        files[f"{file_prefix}_{level}"] = grouped
    return ret, files


def _run_pixel_analysis(
    project,
    project_dir,
    atlas,
    options,
    rules,
    scope_factory,
    file_prefix,
    on_progress=None,
    should_cancel=None,
) -> dict:
    """Shared driver for intensity/area (``scope_factory`` builds the per-section scope)."""
    reg, proj, atl, pdir = _prepare(project, project_dir, atlas, options)
    plan = _plan_sections(proj, pdir, rules)
    sections = plan.sections
    idxs, names = _channel_plan(proj, options.channels, sections, pdir)
    agg = _aggregator(atl, options)
    scope_fn = scope_factory(proj, pdir)
    tick = _make_ticker(on_progress, len(sections), should_cancel)

    if options.per_slice:
        from verso.engine.io.quant_export import slug_for_section

        result: dict = {}
        file_map: dict[str, dict] = {}
        used: set[str] = set()
        for section in sections:
            ret, files = _pixel_unit(
                reg, atl, [section], pdir, options, idxs, names, agg, scope_fn, file_prefix, tick
            )
            slug = slug_for_section(section, used)
            result[slug] = ret
            file_map[slug] = files
        _write_outputs(options, plan, file_map, should_cancel)
        return result

    ret, files = _pixel_unit(
        reg, atl, sections, pdir, options, idxs, names, agg, scope_fn, file_prefix, tick
    )
    _write_outputs(options, plan, {"": files}, should_cancel)
    return ret


def quantify_intensity(
    project: str | Path | Project,
    *,
    project_dir: str | Path | None = None,
    atlas: AtlasVolume | None = None,
    options: QuantifyOptions | None = None,
    rules: ExportRules | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    """Per-region, per-channel intensity (mean + total) within the slice mask.

    Args:
        project: Path to ``project-verso.json`` or an in-memory :class:`Project`.
        project_dir: Project directory; required only when ``project`` is a
            :class:`Project` (defaults to the JSON's parent otherwise).
        atlas: Pre-loaded :class:`AtlasVolume` to reuse (else built from the project).
        options: :class:`QuantifyOptions`.
        rules: Export rules to apply; ``None`` uses ``project.export_rules``.
        on_progress: Called as ``(done, total, image_name)`` before each section,
            for driving a progress bar. Optional.
        should_cancel: Checked before each section and before the CSVs are
            written; when it returns True the run stops. Optional.

    Returns:
        Pooled: ``{"regions": [...], "regions_mid": [...], "regions_coarse": [...]}``
        (aggregation keys only for requested levels). Per-slice: a dict keyed by the
        slugified unique image name, each value the same shape.

    Raises:
        Cancelled: When ``should_cancel`` stopped the run (nothing is written).
        ExportStopped: When the export rules stop the run (see
            :mod:`verso.engine.export_rules`).
        QuantificationError: When no section is left, an image is unreachable, or
            mid/coarse grouping is requested for an atlas without the Allen
            structure hierarchy (see ``region_grouping_unsupported_reason``).
    """
    options = options or QuantifyOptions()

    def scope_factory(_proj, _pdir):
        return lambda _section, slice_sc: slice_sc

    return _run_pixel_analysis(
        project,
        project_dir,
        atlas,
        options,
        rules,
        scope_factory,
        "intensity",
        on_progress,
        should_cancel,
    )


def quantify_area(
    project: str | Path | Project,
    annotation: str,
    *,
    project_dir: str | Path | None = None,
    atlas: AtlasVolume | None = None,
    options: QuantifyOptions | None = None,
    rules: ExportRules | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    """Per-region intensity restricted to an area annotation (``slice ∧ area``).

    Args:
        annotation: Title of the :class:`AreaAnnotation` to quantify.
        (other args as :func:`quantify_intensity`.)

    Returns:
        Same shape as :func:`quantify_intensity`.
    """
    options = options or QuantifyOptions()

    def scope_factory(proj, pdir):
        area = _load_annotation(pdir, annotation, kind="area")

        def scope_fn(section, slice_sc):
            return area_scope(section, slice_sc, area)

        return scope_fn

    return _run_pixel_analysis(
        project,
        project_dir,
        atlas,
        options,
        rules,
        scope_factory,
        "area",
        on_progress,
        should_cancel,
    )


# ---------------------------------------------------------------------------
# Dots analysis
# ---------------------------------------------------------------------------


def _load_annotation(project_dir: Path, title: str, *, kind: str):
    """Load a single annotation by title (``kind`` = ``"area"`` or ``"points"``)."""
    from verso.engine.io.annotation_io import annotation_titles, load_annotations
    from verso.engine.model.annotation import AREA, POINT_SERIES

    want = AREA if kind == "area" else POINT_SERIES
    matches = [a for a in load_annotations(project_dir) if a.type == want and a.title == title]
    if not matches:
        available = annotation_titles(project_dir, want)
        raise QuantificationError(f"No {kind} annotation named {title!r}. Available: {available}")
    return matches[0]


def _dots_unit(
    reg: VersoRegistration,
    atlas: AtlasVolume,
    sections: list[Section],
    project_dir: Path,
    options: QuantifyOptions,
    coords_by_image: dict,
    agg: RegionAggregator | None,
    intensity_idxs: list[int],
    intensity_labels: list[str],
    dot_diameter_px: float,
    tick: Callable[[Section], None] | None = None,
) -> tuple[dict, dict]:
    """Quantify dots for ``sections`` and build (return_dict, file_tables)."""
    from verso.engine.io.image_io import load_full_res_raw

    footprint = RegionAccumulator(0)  # pixels per region: the density denominator
    n_dots: dict[tuple[int, int | None], int] = {}
    per_dot: list[dict] = []

    for section in sections:
        if tick is not None:
            tick(section)
        labels, scope, hemi = region_map(
            reg, atlas, section, split_hemispheres=options.split_hemispheres
        )
        raw = None
        if intensity_idxs:
            raw = load_full_res_raw(_resolve_original(section, project_dir), section.scene_index)
            labels, scope, hemi = match_to_raw(labels, scope, raw.shape[:2], hemi)
        footprint.add(labels, scope, None, hemi)

        pts = coords_by_image.get(image_match_key(section.image_key))
        if pts is None:
            continue
        xy = np.column_stack(pts)
        recs, nd = process_section_dots(
            reg,
            atlas,
            section,
            xy,
            labels,
            scope,
            hemi=hemi,
            raw=raw,
            intensity_channels=intensity_idxs,
            channel_labels=intensity_labels,
            dot_diameter_px=dot_diameter_px,
        )
        per_dot.extend(recs)
        for r, c in nd.items():
            n_dots[r] = n_dots.get(r, 0) + c

    if options.aggregate:
        assert agg is not None
        add_dot_aggregation_columns(per_dot, agg, atlas, options.aggregate)

    counts = footprint.counts
    regions = dots_region_rows(counts, n_dots, atlas)
    ret: dict = {"dots": per_dot, "regions": regions}
    files: dict = {"dots": per_dot, "dots_regions": regions}
    for level in options.aggregate:
        assert agg is not None
        grouped = regroup_dots_region(counts, n_dots, agg, level, atlas)
        ret[f"regions_{level}"] = grouped
        files[f"dots_regions_{level}"] = grouped
    return ret, files


def quantify_dots(
    project: str | Path | Project,
    annotation: str,
    *,
    intensity_channels: list[str] | None = None,
    dot_diameter_px: float = 1.0,
    project_dir: str | Path | None = None,
    atlas: AtlasVolume | None = None,
    options: QuantifyOptions | None = None,
    rules: ExportRules | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    """Quantify a point series: per-dot atlas table + per-region counts/density.

    Args:
        annotation: Title of the :class:`PointSeries` to quantify.
        intensity_channels: Channel names to add a ``mean_intensity`` per dot for
            (a disk of ``dot_diameter_px``); ``None`` = no intensity.
        dot_diameter_px: Disk diameter in original pixels (default 1 = single pixel).
        (other args as :func:`quantify_intensity`.)

    Returns:
        Pooled: ``{"dots": [...], "regions": [...], "regions_mid": [...], …}``.
        Per-slice: keyed by slugified unique image name.
    """
    options = options or QuantifyOptions()
    reg, proj, atl, pdir = _prepare(project, project_dir, atlas, options)
    plan = _plan_sections(proj, pdir, rules)
    sections = plan.sections

    from verso.engine.annotations import point_coords_by_image

    series = _load_annotation(pdir, annotation, kind="points")
    coords_by_image = point_coords_by_image(series.points)

    intensity_idxs, intensity_labels = _channel_plan(proj, intensity_channels or [], sections, pdir)
    agg = _aggregator(atl, options)
    tick = _make_ticker(on_progress, len(sections), should_cancel)

    if options.per_slice:
        from verso.engine.io.quant_export import slug_for_section

        result: dict = {}
        file_map: dict[str, dict] = {}
        used: set[str] = set()
        for section in sections:
            ret, files = _dots_unit(
                reg,
                atl,
                [section],
                pdir,
                options,
                coords_by_image,
                agg,
                intensity_idxs,
                intensity_labels,
                dot_diameter_px,
                tick,
            )
            slug = slug_for_section(section, used)
            result[slug] = ret
            file_map[slug] = files
        _write_outputs(options, plan, file_map, should_cancel)
        return result

    ret, files = _dots_unit(
        reg,
        atl,
        sections,
        pdir,
        options,
        coords_by_image,
        agg,
        intensity_idxs,
        intensity_labels,
        dot_diameter_px,
        tick,
    )
    _write_outputs(options, plan, {"": files}, should_cancel)
    return ret
