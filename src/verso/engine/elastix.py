"""Automatic non-rigid registration → biologically-meaningful control points.

This module estimates a non-linear (B-spline) deformation between the atlas and
a section using ITK-Elastix, then samples that deformation only at a curated
set of 3D anchor lines so every generated control point lands on a named
structure (cortex, ventricles, hippocampus, midline, …). The result is a set of
Delaunay control points ready for the normal VERSO warp pipeline and for further
manual adjustment.

The affine alignment is already encoded in the section anchoring, so the atlas
arrives pre-aligned; only the residual non-linear deformation is recovered.

Pipeline (see ``.claude/auto-registration.md`` for the benchmark behind it)
--------------------------------------------------------------------------
1. **Registration grid.** Template and annotation are sliced on a grid of fixed
   physical pixel size (``ElastixParams.registration_um``) and the section is
   resampled to it, so cost and stiffness do not depend on the project's working
   resolution (:mod:`verso.engine.registration_images`).
2. **Images.** One channel of the section, normalised and contrast-equalised
   like the template.
3. **Similarity.** Mutual information with the Allen template and, in the same
   elastix run, with the *region map*: the annotation filled with the section's
   own median intensity per region. If a run with the region map fails inside
   elastix, the section is retried with the template only.
4. **Manual control points** pull the registration toward them through a
   corresponding-points term whose weight is *relative* to the image terms, so
   the balance does not depend on the working resolution.
5. **Control points** at the curated anchor-line crossings, moved by the fitted
   deformation and filtered so they never crowd, contradict or fold over the
   manual points (:mod:`verso.engine.auto_points`).

``itk`` is imported lazily inside the functions that need it: it is a heavy
import and must load *after* scipy (loading itk first can clash with scipy), so
deferring it keeps app startup fast and the import order safe.

Coordinate conventions
----------------------
* Control points are in working-resolution pixels: ``src`` = atlas overlay
  space, ``dst`` = section image space (see
  :class:`~verso.engine.model.alignment.ControlPoint`).
* The registration runs on the (usually coarser) registration grid, but the itk
  pixel spacing is set so that its physical unit is the *working-resolution
  pixel*: the fitted transform and the manual points need no conversion.
"""

from __future__ import annotations

import contextlib
import json
import logging
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

from verso.engine.auto_points import (
    DroppedPoints,
    anchor_source_points,
    filter_auto_points,
    invert_displacement,
)
from verso.engine.cancel import CancelCallback, check_cancelled, kill_on_cancel
from verso.engine.constants import supported_atlas
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.elastix import ElastixParams

_log = logging.getLogger(__name__)

_HISTOGRAM_BINS = 32


def auto_cp_unsupported_reason(atlas_name: str) -> str | None:
    """Why automatic control points are unavailable for ``atlas_name``, or None.

    Elastix itself only aligns the section with the template slice, but the
    control points are placed where the curated anchor lines cross the section
    plane. Those lines are on the Allen CCFv3 25 µm grid, so the atlas must be in
    CCFv3 space.

    Args:
        atlas_name: BrainGlobe atlas name of the project.

    Raises:
        UnsupportedAtlasError: If VERSO does not support the atlas.
    """
    atlas = supported_atlas(atlas_name)
    if not atlas.ccf_space:
        return (
            "Automatic control points need an atlas in Allen CCFv3 space, where their "
            f"anchor lines are defined; {atlas.label} is not."
        )
    return None


# --------------------------------------------------------------------------
# elastix
# --------------------------------------------------------------------------


class _BSplineDisplacement:
    """Analytic cubic B-spline displacement ``u(x) = T(x) - x`` of an elastix map.

    Evaluates the fitted transform at points without a transformix pass.
    Matches ITK: coefficients stored x-block then y-block, x fastest; points
    outside the support region get zero displacement.
    """

    def __init__(self, parameter_map) -> None:
        coefficients = np.asarray([float(x) for x in parameter_map["TransformParameters"]])
        self.nx, self.ny = (int(float(x)) for x in parameter_map["GridSize"])
        self.origin = np.asarray([float(x) for x in parameter_map["GridOrigin"]])
        self.spacing = np.asarray([float(x) for x in parameter_map["GridSpacing"]])
        direction = np.asarray([float(x) for x in parameter_map["GridDirection"]]).reshape(2, 2)
        if not np.allclose(direction, np.eye(2)):
            raise ValueError("non-identity B-spline grid direction")
        n = self.nx * self.ny
        self.cx = coefficients[:n].reshape(self.ny, self.nx)
        self.cy = coefficients[n : 2 * n].reshape(self.ny, self.nx)

    @staticmethod
    def _weights(t: np.ndarray) -> np.ndarray:
        t2, t3 = t * t, t * t * t
        return np.stack(
            [
                (1 - t) ** 3 / 6.0,
                (3 * t3 - 6 * t2 + 4) / 6.0,
                (-3 * t3 + 3 * t2 + 3 * t + 1) / 6.0,
                t3 / 6.0,
            ],
            axis=-1,
        )

    def __call__(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        index = (points - self.origin) / self.spacing
        inside = (
            (index[:, 0] >= 1)
            & (index[:, 0] < self.nx - 2)
            & (index[:, 1] >= 1)
            & (index[:, 1] < self.ny - 2)
        )
        out = np.zeros_like(points)
        if not inside.any():
            return out
        index = index[inside]
        cell = np.floor(index)
        wx = self._weights(index[:, 0] - cell[:, 0])
        wy = self._weights(index[:, 1] - cell[:, 1])
        ix = cell[:, 0].astype(int)[:, None] - 1 + np.arange(4)[None, :]
        iy = cell[:, 1].astype(int)[:, None] - 1 + np.arange(4)[None, :]
        weights = wy[:, :, None] * wx[:, None, :]
        out[inside, 0] = (self.cx[iy[:, :, None], ix[:, None, :]] * weights).sum((1, 2))
        out[inside, 1] = (self.cy[iy[:, :, None], ix[:, None, :]] * weights).sum((1, 2))
        return out


def _make_parameter_map(
    params: ElastixParams, grid_spacing_px: float, n_images: int, with_points: bool
):
    """elastix parameter object for one B-spline registration.

    Each of the ``n_images`` (1 or 2) image pairs gets a Mattes
    mutual-information term. ``with_points`` adds a corresponding-points term
    for the manual control points; its weight is then *relative* to the image
    terms (elastix rescales the terms' gradients to the given ratios), because
    an absolute weight would depend on the working resolution: the points term
    is measured in working pixels and the image terms are not. The ratios apply
    to all terms, so ``labels_weight`` is then a gradient ratio too.
    """
    import itk

    po = itk.ParameterObject.New()
    m = po.GetDefaultParameterMap("bspline", int(params.n_resolutions))
    m["FinalGridSpacingInPhysicalUnits"] = [f"{grid_spacing_px:.4f}"]
    m["MaximumNumberOfIterations"] = [str(int(params.max_iterations))]
    m["NumberOfSpatialSamples"] = [str(int(params.n_samples))]
    m["NumberOfHistogramBins"] = [str(_HISTOGRAM_BINS)]
    m["NewSamplesEveryIteration"] = ["true"]
    m["MaximumStepLength"] = [str(float(params.max_step))]
    m["ErodeMask"] = ["false"]
    m["WriteResultImage"] = ["false"]

    metrics = ["AdvancedMattesMutualInformation"] * n_images
    weights = [1.0, float(params.labels_weight)][:n_images]
    if with_points:
        metrics.append("CorrespondingPointsEuclideanDistanceMetric")
        weights.append(float(params.manual_points_weight))
    # With two image pairs elastix maps metric k to image pair k and wants one
    # sampler / interpolator / pyramid per metric; a single pair (with or
    # without the points term) uses single entries.
    n_entries = len(metrics) if n_images > 1 else 1
    m["ImageSampler"] = ["RandomCoordinate"] * n_entries
    m["Interpolator"] = ["LinearInterpolator"] * n_entries
    m["Metric"] = metrics
    if len(metrics) > 1:
        m["Registration"] = ["MultiMetricMultiResolutionRegistration"]
        m["FixedImagePyramid"] = ["FixedSmoothingImagePyramid"] * n_entries
        m["MovingImagePyramid"] = ["MovingSmoothingImagePyramid"] * n_entries
        if with_points:
            m["UseRelativeWeights"] = ["true"]
        weight_key = "Metric{}RelativeWeight" if with_points else "Metric{}Weight"
        for i, weight in enumerate(weights):
            m[weight_key.format(i)] = [f"{weight:.6g}"]
    po.AddParameterMap(m)
    return po


def _write_point_file(path: Path, points: np.ndarray) -> None:
    """Write a 2D point set in elastix ``.txt`` 'point' (world-coordinate) format.

    Four decimals, as in the benchmark behind the defaults. The precision is
    far below a pixel, but the optimisation amplifies any difference in the
    points (a change in the sixth decimal moves the result by about a pixel),
    so the format is part of what makes a run reproduce the benchmark.
    """
    lines = ["point", str(len(points))]
    lines += [f"{x:.4f} {y:.4f}" for x, y in points]
    path.write_text("\n".join(lines) + "\n")


def _register(
    section: np.ndarray,
    references: Sequence[np.ndarray],
    metric_mask: np.ndarray | None,
    params: ElastixParams,
    spacing: tuple[float, float],
    grid_spacing_px: float,
    pull_points: Sequence[ControlPoint],
) -> _BSplineDisplacement:
    """Run elastix; return the section → atlas displacement.

    Args:
        section: The fixed image.
        references: One or two moving images, each matched to ``section`` by its
            own mutual-information term.
        metric_mask: Optional bool mask of the section pixels the terms sample.
        params: Registration parameters.
        spacing: itk pixel spacing ``(x, y)``: working pixels per grid pixel.
        grid_spacing_px: B-spline grid spacing in working pixels.
        pull_points: Manual control points the registration is pulled toward
            (empty: none).
    """
    import itk

    def to_itk(a: np.ndarray, dtype=np.float32):
        image = itk.image_from_array(np.ascontiguousarray(a, dtype=dtype))
        image.SetSpacing(spacing)
        return image

    po = _make_parameter_map(params, grid_spacing_px, len(references), bool(pull_points))
    moving = list(references)
    if pull_points and len(moving) > 1:
        # The points term ignores the images, but with several image pairs
        # elastix still needs one pair per metric: repeat the first.
        moving.append(moving[0])
    mask = to_itk(metric_mask, np.uint8) if metric_mask is not None and metric_mask.any() else None

    registration = itk.ElastixRegistrationMethod[itk.Image[itk.F, 2], itk.Image[itk.F, 2]].New()
    for k, reference in enumerate(moving):
        if k == 0:
            registration.SetFixedImage(to_itk(section))
            registration.SetMovingImage(to_itk(reference))
            if mask is not None:
                registration.SetFixedMask(mask)
        else:
            registration.AddFixedImage(to_itk(section))
            registration.AddMovingImage(to_itk(reference))
            if mask is not None:
                registration.AddFixedMask(mask)
    registration.SetParameterObject(po)
    registration.SetLogToConsole(False)
    with tempfile.TemporaryDirectory() as tmp:
        registration.SetOutputDirectory(tmp)
        if pull_points:
            # Same anatomical feature: fixed = section (dst), moving = atlas (src).
            # Control points are in working-resolution pixels, the registration's
            # physical unit, so they are passed as they are.
            fixed_file = Path(tmp) / "fixed_points.txt"
            moving_file = Path(tmp) / "moving_points.txt"
            _write_point_file(fixed_file, np.array([[cp.dst_x, cp.dst_y] for cp in pull_points]))
            _write_point_file(moving_file, np.array([[cp.src_x, cp.src_y] for cp in pull_points]))
            registration.SetFixedPointSetFileName(str(fixed_file))
            registration.SetMovingPointSetFileName(str(moving_file))
        registration.UpdateLargestPossibleRegion()
        transform = registration.GetTransformParameterObject()
    return _BSplineDisplacement(transform.GetParameterMap(transform.GetNumberOfParameterMaps() - 1))


# --------------------------------------------------------------------------
# One section
# --------------------------------------------------------------------------


@dataclass
class RegistrationInfo:
    """Diagnostics of one section's automatic registration.

    Attributes:
        grid_w: Registration grid width in pixels.
        grid_h: Registration grid height in pixels.
        grid_pixel_um: Size of one registration-grid pixel in µm.
        pixel_um: Size of one working-resolution pixel in µm.
        channel: Channel index registered, or ``"mean"``.
        channel_chosen_by: How it was chosen (see
            :func:`~verso.engine.registration_images.select_registration_channel`).
        similarity: The similarity actually used.
        fell_back: True when the requested similarity failed inside elastix and
            the section was registered to the template only.
        skipped: Why nothing was registered (``""`` when it was).
        candidates: Anchor-line crossings inside the dilated tissue mask.
        dropped: How many of them each filter rule dropped.
        register_s: Seconds spent preparing the images and in elastix.
        total_s: Seconds for the whole section.
    """

    grid_w: int = 0
    grid_h: int = 0
    grid_pixel_um: float = 0.0
    pixel_um: float = 0.0
    channel: int | str = 0
    channel_chosen_by: str = ""
    similarity: str = ""
    fell_back: bool = False
    skipped: str = ""
    candidates: int = 0
    dropped: DroppedPoints = field(default_factory=DroppedPoints)
    register_s: float = 0.0
    total_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable dict of the diagnostics."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RegistrationInfo:
        """Build from :meth:`to_dict` output."""
        return cls(**{**d, "dropped": DroppedPoints.from_dict(d.get("dropped", {}))})


@dataclass
class AutoCPResult:
    """The automatic control points of one section and how they came about."""

    control_points: list[ControlPoint] = field(default_factory=list)
    info: RegistrationInfo = field(default_factory=RegistrationInfo)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable dict of the points and the diagnostics."""
        return {
            "control_points": [cp.to_dict() for cp in self.control_points],
            "info": self.info.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AutoCPResult:
        """Build from :meth:`to_dict` output."""
        return cls(
            control_points=[ControlPoint.from_dict(cp) for cp in d.get("control_points", [])],
            info=RegistrationInfo.from_dict(d.get("info", {})),
        )


def register_section(
    section_img: np.ndarray,
    template_img: np.ndarray,
    labels_img: np.ndarray,
    anchoring: Sequence[float],
    atlas_shape: Sequence[int],
    atlas_resolution_um: float,
    *,
    mask: np.ndarray | None = None,
    manual_cps: Sequence[ControlPoint] | None = None,
    params: ElastixParams | None = None,
    channel_names: Sequence[str] | None = None,
) -> AutoCPResult:
    """Register one section and return its automatic control points.

    Args:
        section_img: Working-resolution section image ``(H, W)`` or ``(H, W, C)``,
            in the displayed frame (the frame of the anchoring).
        template_img: Atlas reference slice of the section plane on the
            registration grid (:func:`slice_registration_atlas`).
        labels_img: Atlas annotation slice on the same grid.
        anchoring: 9-element section anchoring.
        atlas_shape: Project atlas annotation shape ``(AP, DV, LR)``.
        atlas_resolution_um: Atlas voxel size in µm.
        mask: Optional bool ``(H, W)`` tissue mask (True = tissue). Gates the
            registration metric and where new control points are created. A mask
            with no tissue means there is nothing to register: no points.
        manual_cps: The section's control points. The manual ones (``auto`` False)
            pull the registration toward them and keep automatic points away;
            they are not returned (the caller keeps them).
        params: Registration parameters; defaults to :class:`ElastixParams`.
        channel_names: Names of the section's channels, used to find a nuclear
            counterstain in a multi-channel section.

    Returns:
        The new ``auto=True`` control points with the run's diagnostics. There
        may be none, if no curated line crosses the plane inside the mask.
    """
    # OpenCV (also through registration_images) is imported here, not at module
    # level: the GUI imports this module at start-up for the worker manager.
    import cv2

    from verso.engine.registration_images import (
        equalise,
        region_map,
        resize,
        section_pixel_um,
        select_registration_channel,
    )

    started = time.perf_counter()
    params = params or ElastixParams()
    manual = [cp for cp in (manual_cps or []) if not cp.auto]
    section = np.asarray(section_img)
    h, w = section.shape[:2]
    grid_h, grid_w = template_img.shape
    pixel_um = section_pixel_um(anchoring, w, h, atlas_resolution_um)
    spacing = (w / grid_w, h / grid_h)  # physical unit = working-resolution pixel
    grid_pixel_um = pixel_um * spacing[0]
    info = RegistrationInfo(
        grid_w=grid_w, grid_h=grid_h, grid_pixel_um=grid_pixel_um, pixel_um=pixel_um
    )
    if mask is not None and not np.any(mask):
        info.skipped = "empty tissue mask"
        return AutoCPResult([], info)

    # Tissue on the grid, and the two dilations of it from one distance transform.
    tissue = np.ones((grid_h, grid_w), dtype=bool)
    metric_mask = cp_mask = None
    if mask is not None:
        coverage = resize(np.asarray(mask, dtype=np.float32), grid_w, grid_h)
        tissue = coverage >= 0.5 if (coverage >= 0.5).any() else coverage > 0
        distance = cv2.distanceTransform((~tissue).astype(np.uint8), cv2.DIST_L2, 5)
        metric_mask = distance <= params.mask_dilation_register_um / grid_pixel_um
        cp_mask = distance <= params.mask_dilation_cp_um / grid_pixel_um

    channel, info.channel, info.channel_chosen_by = select_registration_channel(
        section,
        choice=params.registration_channel,
        channel_names=channel_names,
        template=template_img,
        mask=None if mask is None else np.asarray(mask, dtype=bool),
        pixel_um=pixel_um,
    )
    fixed = equalise(resize(channel, grid_w, grid_h), params.contrast)
    template = equalise(template_img, params.contrast)

    def run(similarity: str) -> _BSplineDisplacement:
        references = [template] if similarity != "labels" else []
        if similarity != "atlas":
            references.append(region_map(np.asarray(labels_img), fixed, tissue))
        return _register(
            fixed,
            references,
            metric_mask,
            params,
            spacing,
            params.grid_spacing_um / pixel_um,
            manual if params.manual_points_weight > 0 else [],
        )

    info.similarity = params.similarity
    try:
        displacement = run(params.similarity)
    except RuntimeError:
        if params.similarity == "atlas":
            raise
        _log.warning(
            "elastix failed with similarity=%r; retrying with the template only", params.similarity
        )
        info.similarity, info.fell_back = "atlas", True
        displacement = run("atlas")
    info.register_s = round(time.perf_counter() - started, 3)

    src = anchor_source_points(anchoring, atlas_shape, w, h, cp_mask=cp_mask)
    info.candidates = len(src)
    points, info.dropped = filter_auto_points(
        src,
        invert_displacement(displacement, src),
        manual,
        pixel_um=pixel_um,
        w=w,
        h=h,
        exclusion_radius_um=params.exclusion_radius_um,
        fold_guard=params.fold_guard,
    )
    info.total_s = round(time.perf_counter() - started, 3)
    return AutoCPResult(points, info)


def prepare_registration_inputs(
    sections: list,
    atlas,
    working_scale: float,
    on_progress: Callable[[int, object], None] | None = None,
    should_cancel: CancelCallback | None = None,
    *,
    params: ElastixParams | None = None,
    masks: Mapping[str, np.ndarray] | None = None,
) -> tuple[list[dict], list[str]]:
    """Build per-section registration inputs (arrays + metadata), in-process.

    Loads each section's working image, slices the atlas template and
    annotation at its saved anchoring directly on the registration grid, loads
    its tissue mask, and collects its manual control points.
    The image and mask are mirrored into the displayed frame (the section's
    Prep flips), the frame the anchoring and control points live in, so the
    registration and the control points it returns are in display space.
    Sections without a saved alignment, or whose alignment was edited since it
    was saved, are reported as errors and skipped.
    This is the *non-itk* preparation step: it is safe to run in a host worker
    thread, and lets the heavy registration run on arrays in a separate process
    without that process needing to reload the atlas.

    ``on_progress``, when given, is called as ``on_progress(done, section)``
    before each section is prepared, where ``done`` is the number of sections
    already handled — used to drive a progress dialog. ``should_cancel``, when
    given, is checked before each section and raises :class:`Cancelled`.

    ``params`` gives the registration pixel size (defaults to
    :class:`ElastixParams`). ``masks`` maps a section id to a tissue mask that
    replaces the section's saved mask file: an unsaved mask edit, in the same
    (unflipped) frame as the file.

    Returns ``(inputs, errors)`` where each input is a dict with keys
    ``id``, ``anchoring``, ``manual_cps`` (list[ControlPoint]), ``section``
    (H×W×C array), ``template`` and ``labels`` (registration-grid arrays), and
    ``mask`` (bool H×W array or None). Per-section failures are collected rather
    than raised.
    """
    from verso.engine.io.image_io import ensure_working_copy
    from verso.engine.preprocessing import apply_flip, load_mask
    from verso.engine.registration_images import slice_registration_atlas

    registration_um = (params or ElastixParams()).registration_um
    inputs: list[dict] = []
    errors: list[str] = []
    for done, section in enumerate(sections):
        check_cancelled(should_cancel)
        if on_progress is not None:
            on_progress(done, section)
        name = Path(section.original_path).name
        try:
            anchoring = section.alignment.registered_anchoring
            if anchoring is None:
                errors.append(f"{name}: no saved alignment")
                continue
            if section.alignment.has_unsaved_plane_edits:
                errors.append(f"{name}: the alignment has unsaved edits; save or discard them")
                continue
            image = ensure_working_copy(section, working_scale)
            if image is None:
                errors.append(f"{name}: no readable image")
                continue
            image = apply_flip(image, section.preprocessing)
            h, w = image.shape[:2]
            template, labels = slice_registration_atlas(atlas, anchoring, w, h, registration_um)
            mask = (masks or {}).get(section.id)
            mask_path = section.preprocessing.slice_mask_path
            if mask is None and mask_path and Path(mask_path).exists():
                mask = load_mask(mask_path, (h, w))
            if mask is not None:
                mask = apply_flip(mask, section.preprocessing)
            inputs.append(
                {
                    "id": section.id,
                    "anchoring": list(anchoring),
                    "manual_cps": [cp for cp in section.warp.control_points if not cp.auto],
                    "section": image,
                    "template": template,
                    "labels": labels,
                    "mask": mask,
                }
            )
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return inputs, errors


# --- Persistent worker-process protocol (see _elastix_worker.py) -------------
# The elastix optimizer is native (C++) code that segfaults when run inside a
# host's worker thread (e.g. a Qt QThread). It runs in a long-lived child
# process instead, kept warm across calls so only the first registration pays
# the ~15 s cold template-instantiation cost.
_WORKER_READY = "VERSO_ELASTIX_READY"
_WORKER_DONE = "VERSO_ELASTIX_DONE"
_WORKER_QUIT = "VERSO_ELASTIX_QUIT"
# Followed by a JSON payload {"done", "total", "id"} — one line before each
# section the child starts, so the parent can drive a determinate progress bar.
_WORKER_PROGRESS = "VERSO_ELASTIX_PROGRESS "


def _write_job(
    job_dir: Path,
    inputs: Sequence[Mapping[str, Any]],
    atlas_shape: Sequence[int],
    atlas_resolution_um: float,
    params: ElastixParams,
    channel_names: Sequence[str],
) -> None:
    """Write a registration job for the worker child into ``job_dir``.

    The child (:mod:`verso.engine._elastix_worker`) reads it: ``job.json`` and,
    for section ``i``, ``section_<i>.npy``, ``template_<i>.npy``,
    ``labels_<i>.npy`` and, if it has a mask, ``mask_<i>.npy``.

    Args:
        job_dir: An existing, empty directory.
        inputs: The prepared sections (:func:`prepare_registration_inputs`).
        atlas_shape: Project atlas annotation shape ``(AP, DV, LR)``.
        atlas_resolution_um: Atlas voxel size in µm.
        params: Registration parameters.
        channel_names: The project's channel names.
    """
    sections_meta = []
    for i, inp in enumerate(inputs):
        np.save(job_dir / f"section_{i}.npy", np.asarray(inp["section"]))
        np.save(job_dir / f"template_{i}.npy", np.asarray(inp["template"]))
        np.save(job_dir / f"labels_{i}.npy", np.asarray(inp["labels"]))
        has_mask = inp["mask"] is not None
        if has_mask:
            np.save(job_dir / f"mask_{i}.npy", np.asarray(inp["mask"]))
        sections_meta.append(
            {
                "id": inp["id"],
                "index": i,
                "anchoring": list(inp["anchoring"]),
                "manual_cps": [cp.to_dict() for cp in inp["manual_cps"]],
                "has_mask": has_mask,
            }
        )
    job = {
        "atlas_shape": list(atlas_shape),
        "atlas_resolution_um": float(atlas_resolution_um),
        "params": params.to_dict(),
        "channel_names": list(channel_names),
        "sections": sections_meta,
    }
    (job_dir / "job.json").write_text(json.dumps(job))


class ElastixWorker:
    """Manages a persistent child process that runs elastix registrations.

    Spawn it (``start``) when entering a context where it may be used, so the
    child pays the one-time native warm-up in the background. Then call
    ``generate`` (from a background thread — it blocks until the child replies)
    to register a batch of prepared inputs. The process stays warm between
    calls; ``shutdown`` stops it on application exit.

    A child crash on a pathological job is contained: ``generate`` detects it,
    returns whatever partial results were written, and the next call respawns.
    """

    def __init__(self, command: list[str] | None = None) -> None:
        """Create the manager; the child starts on :meth:`start` or first use.

        Args:
            command: The child's command line. Defaults to VERSO's elastix
                worker; tests pass a small fake child.
        """
        import sys
        import threading

        self._command = command or [sys.executable, "-m", "verso.engine._elastix_worker", "--serve"]
        self._proc = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Ensure the worker process is running (non-blocking; child self-warms)."""
        self._ensure_started()

    def _ensure_started(self) -> None:
        import subprocess

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

    def _reset(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.kill()

    def generate(
        self,
        inputs: list[dict],
        atlas_shape: Sequence[int],
        atlas_resolution_um: float,
        params: ElastixParams,
        channel_names: Sequence[str] = (),
        on_progress: Callable[[int, int, str], None] | None = None,
        should_cancel: CancelCallback | None = None,
    ) -> tuple[dict[str, AutoCPResult], list[str]]:
        """Register ``inputs`` in the warm child process.

        ``inputs`` is the output of :func:`prepare_registration_inputs`;
        ``atlas_shape`` and ``atlas_resolution_um`` describe the project atlas,
        and ``channel_names`` are the project's channel names (to find the
        channel to register). Returns ``(results, errors)`` where ``results``
        maps ``section.id`` to its new ``auto=True`` control points and the
        run's diagnostics. Must be called from a background thread: it blocks
        until the child finishes.

        ``on_progress``, when given, is called as
        ``on_progress(done, total, section_id)`` each time the child starts a
        section, so the caller can show which section is running and how many
        are left.

        ``should_cancel``, when given, is checked before the job is sent and
        every 0.2 s while it runs, and a cancel raises :class:`Cancelled`. One
        before the job is sent keeps the warm child; one while it runs kills it
        (mid-job, it can't be reused; the next call starts a new one).
        """
        import shutil

        if not inputs:
            return {}, []
        check_cancelled(should_cancel)

        _log.info("Registering %d section(s) via elastix worker", len(inputs))
        self._ensure_started()
        proc = self._proc
        tmp = Path(tempfile.mkdtemp(prefix="verso_elastix_"))
        try:
            _write_job(tmp, inputs, atlas_shape, atlas_resolution_um, params, channel_names)
            # Checked again before sending: a cancel while the inputs were being
            # saved leaves the warm child idle and alive.
            check_cancelled(should_cancel)

            crashed = False
            with kill_on_cancel(proc, should_cancel):
                try:
                    proc.stdin.write(f"{tmp}\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    self._reset()
                    check_cancelled(should_cancel)
                    raise RuntimeError("automatic-registration worker is not available") from None

                while True:
                    line = proc.stdout.readline()
                    if line == "":  # child died (EOF): it crashed, or a cancel killed it
                        self._reset()
                        crashed = True
                        break
                    stripped = line.strip()
                    if stripped == _WORKER_DONE:
                        break
                    if on_progress is not None and stripped.startswith(_WORKER_PROGRESS):
                        with contextlib.suppress(Exception):
                            p = json.loads(stripped[len(_WORKER_PROGRESS) :])
                            on_progress(int(p["done"]), int(p["total"]), str(p["id"]))
            if crashed:
                check_cancelled(should_cancel)
                _log.warning("elastix worker died mid-batch; returning partial results")
            return self._read_result(tmp, crashed)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _read_result(tmp: Path, crashed: bool) -> tuple[dict[str, AutoCPResult], list[str]]:
        result_file = tmp / "result.json"
        if not result_file.exists():
            msg = "automatic-registration worker crashed" if crashed else "no result produced"
            return {}, [msg]
        data = json.loads(result_file.read_text())
        results = {
            sid: AutoCPResult.from_dict(result) for sid, result in data.get("results", {}).items()
        }
        errors = list(data.get("errors", []))
        if crashed:
            errors.append("automatic-registration worker crashed; partial results returned")
        return results, errors

    def shutdown(self) -> None:
        """Stop the worker process (call on application exit)."""
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.stdin.write(f"{_WORKER_QUIT}\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
        except Exception:
            pass
        with contextlib.suppress(Exception):
            proc.kill()
