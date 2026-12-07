"""Images for the automatic (elastix) registration.

Everything the registration needs before elastix runs, in plain numpy / OpenCV
(no itk), so it is safe in any thread and testable on its own:

* the **registration grid**: a pixel grid of fixed physical size
  (:func:`registration_grid`), so cost and stiffness do not depend on the
  project's working resolution, and the atlas sliced directly on it
  (:func:`slice_registration_atlas`);
* the **registration channel** of a multi-channel section
  (:func:`select_registration_channel`);
* **contrast normalisation** (:func:`equalise`);
* the **region map** (:func:`region_map`): the annotation slice filled with the
  section's own median intensity in each region, a second reference that has
  the section's contrast whatever the stain.

See ``.claude/auto-registration.md`` for the benchmark behind these choices.

Registration-grid pixel ``i`` samples the plane at normalised coordinate
``(i + offset) / n`` with ``offset = (1 - n / N) / 2``: the centre of the block
of working-resolution pixels (sampled VisuAlign-style at ``j / N``) it replaces.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import cv2
import numpy as np

from verso.engine.anchoring import anchoring_to_vectors

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from verso.engine.atlas import AtlasVolume

_log = logging.getLogger(__name__)

# Smallest registration grid side (pixels) elastix is given.
_MIN_REGISTRATION_SIDE = 16

_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILES = (8, 8)

# A region needs this many tissue pixels for its own median in the region map.
_REGION_MIN_PIXELS = 8

# Channel names that identify a nuclear counterstain.
_NUCLEAR_STAIN = re.compile(
    r"dapi|hoechst|h33342|h33258|nucle|draq5|to-?pro|sytox|propidium|\bnuc\b", re.IGNORECASE
)

# Channels are compared with the template at about this pixel size, on
# structures of about this size.
_CHANNEL_SCORE_PIXEL_UM = 50.0
_CHANNEL_SCORE_STRUCTURE_UM = 150.0
_CHANNEL_SCORE_MIN_SIDE = 8
# Fewer pixels than this inside tissue and brain is too little to compare on.
_CHANNEL_SCORE_MIN_PIXELS = 50


# --------------------------------------------------------------------------
# Registration grid
# --------------------------------------------------------------------------


def section_pixel_um(
    anchoring: Sequence[float], w: int, h: int, atlas_resolution_um: float
) -> float:
    """Mean in-plane size (µm) of one working-resolution pixel of a section.

    Args:
        anchoring: 9-element section anchoring (atlas voxels).
        w: Working image width in pixels.
        h: Working image height in pixels.
        atlas_resolution_um: Atlas voxel size in µm.
    """
    _, u, v = anchoring_to_vectors(anchoring)
    return 0.5 * (
        float(np.linalg.norm(u)) * atlas_resolution_um / w
        + float(np.linalg.norm(v)) * atlas_resolution_um / h
    )


def registration_grid(w: int, h: int, pixel_um: float, registration_um: float) -> tuple[int, int]:
    """Size ``(width, height)`` of the registration grid of a ``w`` x ``h`` section.

    Never upsamples: a section whose pixels are already larger than
    ``registration_um`` registers at working resolution.

    Args:
        w: Working image width in pixels.
        h: Working image height in pixels.
        pixel_um: Size of one working pixel in µm (:func:`section_pixel_um`).
        registration_um: Pixel size the registration runs at, in µm.
    """
    if registration_um <= 0 or pixel_um >= registration_um:
        return int(w), int(h)
    factor = pixel_um / registration_um
    return (
        max(round(w * factor), _MIN_REGISTRATION_SIDE),
        max(round(h * factor), _MIN_REGISTRATION_SIDE),
    )


def slice_registration_atlas(
    atlas: AtlasVolume, anchoring: Sequence[float], w: int, h: int, registration_um: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reference template and annotation sliced directly on the registration grid.

    Args:
        atlas: The project atlas.
        anchoring: 9-element section anchoring.
        w: Working image width in pixels.
        h: Working image height in pixels.
        registration_um: Pixel size the registration runs at, in µm.

    Returns:
        ``(template, labels)``: float32 reference intensities in ``[0, 255]`` and
        int32 region ids (0 outside the atlas), both on the registration grid.
    """
    pixel_um = section_pixel_um(anchoring, w, h, atlas.resolution_um)
    grid_w, grid_h = registration_grid(w, h, pixel_um, registration_um)
    o, u, v = anchoring_to_vectors(anchoring)
    # Block centres; no offset on an axis the smallest grid side made finer than the image.
    s = (np.arange(grid_w, dtype=np.float64) + 0.5 * max(0.0, 1.0 - grid_w / w)) / grid_w
    t = (np.arange(grid_h, dtype=np.float64) + 0.5 * max(0.0, 1.0 - grid_h / h)) / grid_h
    plane = o + s[None, :, None] * u + t[:, None, None] * v
    template, _ = atlas.sample_reference_at(plane)
    labels, in_bounds = atlas.sample_labels_at(plane)
    return template.astype(np.float32), np.where(in_bounds, labels, 0).astype(np.int32)


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample a 2D image to ``width`` x ``height``.

    Args:
        image: 2D image.
        width: Output width in pixels.
        height: Output height in pixels.

    Returns:
        The float32 resampled image (area-averaged when shrinking), or ``image``
        itself when it already has that size.
    """
    if image.shape[1] == width and image.shape[0] == height:
        return image
    interpolation = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(image.astype(np.float32), (width, height), interpolation=interpolation)


# --------------------------------------------------------------------------
# Registration channel
# --------------------------------------------------------------------------


def _structure_score(
    channel: np.ndarray, template: np.ndarray, inside: np.ndarray, sigma: float
) -> float:
    """Agreement of a channel's structure with the template, whatever its polarity.

    Normalised mutual information of the rank-transformed gradient-magnitude
    and band-pass images inside ``inside``, minus the same for a shifted
    template (the score two unrelated images would get).
    """

    def blur(a: np.ndarray, sig: float) -> np.ndarray:
        return cv2.GaussianBlur(a, (0, 0), float(sig)) if sig >= 0.3 else a

    def rank(a: np.ndarray) -> np.ndarray:
        ordered = np.sort(a[inside]) if inside.any() else np.sort(a.ravel())
        lo = np.searchsorted(ordered, a, side="left")
        hi = np.searchsorted(ordered, a, side="right")
        return ((lo + hi) * 0.5 / max(len(ordered), 1)).astype(np.float32)

    def features(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        smooth = blur(a, 0.5 * sigma)
        gradient = np.hypot(
            cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        )
        return rank(blur(gradient, 0.5 * sigma)), rank(blur(a, sigma) - blur(a, 3 * sigma))

    def nmi(a: np.ndarray, b: np.ndarray, bins: int = 12) -> float:
        ia = np.minimum((a[inside] * bins).astype(int), bins - 1)
        ib = np.minimum((b[inside] * bins).astype(int), bins - 1)
        joint = np.zeros((bins, bins))
        np.add.at(joint, (ia, ib), 1)
        joint /= max(joint.sum(), 1.0)
        pa, pb = joint.sum(1), joint.sum(0)
        filled = joint > 0
        information = float(
            (joint[filled] * np.log(joint[filled] / (pa[:, None] * pb[None, :])[filled])).sum()
        )
        entropy = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum())
        return information / max(entropy, 1e-6)

    def excess(a: np.ndarray, b: np.ndarray) -> float:
        shifted = np.roll(b, shift=(b.shape[0] // 3, b.shape[1] // 3), axis=(0, 1))
        return max(nmi(a, b) - nmi(a, shifted), 0.0)

    channel_gradient, channel_band = features(channel)
    template_gradient, template_band = features(template)
    return excess(channel_gradient, template_gradient) + excess(channel_band, template_band)


def _best_matching_channel(
    image: np.ndarray,
    is_blank: Callable[[int], bool],
    template: np.ndarray,
    mask: np.ndarray | None,
    pixel_um: float,
) -> int:
    """Index of the non-blank channel whose structure best matches the template."""
    factor = min(1.0, pixel_um / _CHANNEL_SCORE_PIXEL_UM)
    width = max(round(image.shape[1] * factor), _CHANNEL_SCORE_MIN_SIDE)
    height = max(round(image.shape[0] * factor), _CHANNEL_SCORE_MIN_SIDE)
    small_template = resize(np.asarray(template, np.float32), width, height)
    brain = small_template > 0
    inside = brain
    if mask is not None and mask.any():
        tissue = resize(mask.astype(np.float32), width, height) > 0.5
        both = tissue & brain
        inside = both if both.sum() >= _CHANNEL_SCORE_MIN_PIXELS else tissue
    if inside.sum() < _CHANNEL_SCORE_MIN_PIXELS:
        inside = np.ones_like(brain)
    sigma = max(_CHANNEL_SCORE_STRUCTURE_UM / (pixel_um / factor), 1.0)
    scores = [
        -1.0
        if is_blank(i)
        else _structure_score(
            resize(image[..., i].astype(np.float32), width, height), small_template, inside, sigma
        )
        for i in range(image.shape[2])
    ]
    _log.debug("Registration channel scores: %s", [round(float(x), 4) for x in scores])
    return int(np.argmax(scores))


def select_registration_channel(
    image: np.ndarray,
    *,
    choice: str | int = "auto",
    channel_names: Sequence[str] | None = None,
    template: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    pixel_um: float = 25.0,
) -> tuple[np.ndarray, int | str, str]:
    """Reduce an ``(H, W[, C])`` section to the 2D image to register.

    Args:
        image: The section image.
        choice: ``"auto"``, ``"mean"`` (average of all channels), a channel
            index, or a channel name (case-insensitive). ``"auto"`` takes a
            channel named like a nuclear counterstain (DAPI, Hoechst, DRAQ5, ...)
            unless it is blank, and otherwise the channel whose structure best
            matches ``template``. A name that is not found is treated as
            ``"auto"``.
        channel_names: The section's channel names, in channel order.
        template: Atlas reference slice of the same plane (any size), for the
            structure match.
        mask: Optional bool ``(H, W)`` tissue mask.
        pixel_um: Size of one pixel of ``image`` in µm.

    Returns:
        ``(image2d, channel, chosen_by)``: the float32 image, the channel index
        (or ``"mean"``), and how it was chosen: ``"single"``, ``"mean"``,
        ``"index"``, ``"name"``, ``"nuclear name"``, ``"structure"`` or
        ``"no template"``.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float32), 0, "single"
    n = arr.shape[2]

    def channel(i: int) -> np.ndarray:
        return arr[..., i].astype(np.float32)

    def mean() -> np.ndarray:
        return arr.mean(axis=2).astype(np.float32)

    if n == 1:
        return channel(0), 0, "single"
    if choice == "mean":
        return mean(), "mean", "mean"
    if isinstance(choice, int) and not isinstance(choice, bool):
        index = int(np.clip(choice, 0, n - 1))
        return channel(index), index, "index"
    names = [str(name or "") for name in (channel_names or [])][:n]
    if choice != "auto":
        named = [i for i, name in enumerate(names) if name and name.lower() == str(choice).lower()]
        if named:
            return channel(named[0]), named[0], "name"
        _log.warning("Registration channel %r not found; choosing automatically", choice)

    def is_blank(i: int) -> bool:
        c = channel(i)
        tissue = c[mask] if (mask is not None and mask.shape == c.shape and mask.any()) else c
        return float(tissue.std()) < 1e-3 * max(float(c.max()), 1.0)

    nuclear = [i for i, name in enumerate(names) if _NUCLEAR_STAIN.search(name) and not is_blank(i)]
    if nuclear:
        return channel(nuclear[0]), nuclear[0], "nuclear name"
    if template is None:
        return mean(), "mean", "no template"
    best = _best_matching_channel(arr, is_blank, template, mask, pixel_um)
    return channel(best), best, "structure"


# --------------------------------------------------------------------------
# Contrast and region map
# --------------------------------------------------------------------------


def equalise(image: np.ndarray, contrast: str) -> np.ndarray:
    """Scale an image to ``[0, 1]`` by its maximum, then equalise its contrast.

    Args:
        image: 2D image.
        contrast: ``"clahe"`` (contrast-limited adaptive histogram equalisation)
            or ``"none"`` (normalisation only).
    """
    out = image.astype(np.float32)
    peak = float(out.max()) if out.size else 0.0
    if peak > 0:
        out = out / peak
    if contrast != "clahe":
        return out
    as_uint8 = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILES)
    return clahe.apply(as_uint8).astype(np.float32) / 255.0


def region_map(labels: np.ndarray, section: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    """The annotation slice filled with the section's median intensity per region.

    Args:
        labels: ``(H, W)`` region ids of the section plane (0 outside the atlas).
        section: ``(H, W)`` section image on the same grid.
        tissue: ``(H, W)`` bool tissue mask; only tissue pixels vote.

    Returns:
        A float32 image shaped like ``labels``. Regions with fewer than
        ``_REGION_MIN_PIXELS`` tissue pixels get the median of all the tissue,
        and region 0 gets the median outside the tissue.
    """
    values = section[tissue].astype(np.float32)
    regions = labels[tissue].astype(np.int64)
    outside = section[~tissue]
    tissue_median = float(np.median(values)) if values.size else 0.5
    background = float(np.median(outside)) if outside.size else 0.0

    ids, inverse = np.unique(labels.astype(np.int64), return_inverse=True)
    fill = np.full(len(ids), tissue_median, dtype=np.float32)
    order = np.argsort(regions, kind="stable")
    regions, values = regions[order], values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(regions)) + 1]
    ends = np.r_[starts[1:], len(regions)]
    for start, end in zip(starts, ends, strict=True):
        if end - start >= _REGION_MIN_PIXELS:
            fill[np.searchsorted(ids, regions[start])] = float(np.median(values[start:end]))
    fill[ids == 0] = background
    return fill[inverse].reshape(labels.shape)
