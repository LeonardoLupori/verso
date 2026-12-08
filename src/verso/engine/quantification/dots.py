"""Dot (point-series) quantification: per-dot table + per-region counts.

Dots are continuous original-resolution coordinates: pixel ``i`` covers
``[i, i + 1)`` (see :mod:`verso.engine.frames`), so a dot is looked up in the
pixel it lies in. Region assignment and the mask gate both read the shared
full-resolution ``labels``/``scope`` maps at that pixel (so dots, pixels, and
counts are consistent). CCF coordinates come from
:meth:`VersoRegistration.coord_image_to_atlas` at the dot's exact position and
are re-ordered to the Allen convention (``x=AP, y=DV, z=LR`` microns).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from verso.engine.quantification.tables import channel_column

if TYPE_CHECKING:
    from verso.engine.atlas import AtlasVolume
    from verso.engine.model.project import Section
    from verso.engine.registration import VersoRegistration

_log = logging.getLogger(__name__)


def _disk_pixels(
    shape: tuple[int, ...], x: float, y: float, col: int, row: int, diameter_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the pixels in a disk of ``diameter_px`` centred on the dot.

    skimage puts pixel centres at integers, while the dot's pixel ``(row, col)``
    has its centre at ``(row + 0.5, col + 0.5)``, hence the half-pixel shift. The
    default diameter (1 px) is the dot's own pixel, which is also what an empty
    disk falls back to.
    """
    from skimage.draw import disk

    rr, cc = disk((y - 0.5, x - 0.5), max(diameter_px / 2.0, 0.5), shape=shape[:2])
    if rr.size == 0:
        return np.array([row]), np.array([col])
    return rr, cc


def process_section_dots(
    reg: VersoRegistration,
    atlas: AtlasVolume,
    section: Section,
    points_xy: np.ndarray,
    labels: np.ndarray,
    scope: np.ndarray,
    *,
    hemi: np.ndarray | None = None,
    raw: np.ndarray | None = None,
    intensity_channels: list[int] | None = None,
    channel_names: list[str] | None = None,
    dot_diameter_px: float = 1.0,
) -> tuple[list[dict], dict[tuple[int, int | None], int]]:
    """Quantify one section's dots.

    Args:
        reg: Registration facade (for CCF coordinates).
        atlas: Atlas (for region acronyms).
        section: The section the dots belong to.
        points_xy: ``(N, 2)`` continuous original-resolution coordinates. A dot
            on the right or bottom edge is in the last pixel; dots off the image
            or with a non-finite coordinate are skipped.
        labels: ``(H, W)`` full-res region-ID map (on-disk frame).
        scope: ``(H, W)`` bool slice-mask scope. Dots outside it are dropped (RULE).
        hemi: ``(H, W)`` uint8 hemisphere map, or ``None``. When given, each dot
            gets a ``hemisphere`` column and counts are keyed per hemisphere.
        raw: ``(H, W, C)`` raw pixels, required only if ``intensity_channels`` given.
        intensity_channels: Channel indices to measure ``mean_intensity`` for.
        channel_names: Channel display names (for column naming), indexed by channel.
        dot_diameter_px: Disk diameter (original px) for ``mean_intensity``.

    Returns:
        ``(per_dot_records, n_dots_by_key)`` — one dict per kept dot and the
        per-``(region, hemi)`` kept-dot counts (``hemi`` is ``None`` when not
        splitting). Dots outside the slice mask (or image bounds) are dropped from
        both. The dot's hemisphere is read from the same ``hemi`` map used for the
        region footprint, so every counted bucket also has a pixel footprint.
    """
    image = section.image_key
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        _log.warning(
            "%s: skipped %d dot(s) with a non-finite coordinate", image, int((~finite).sum())
        )
        pts = pts[finite]
    records: list[dict] = []
    n_dots: dict[tuple[int, int | None], int] = {}
    if pts.size == 0:
        return records, n_dots

    h, w = labels.shape
    ccf = reg.coord_image_to_atlas(section.id, pts, space="full", units="um")  # (N,3) LR,AP,DV
    ic = intensity_channels or []

    for i in range(len(pts)):
        x, y = float(pts[i, 0]), float(pts[i, 1])
        if not (0 <= x <= w and 0 <= y <= h):
            continue  # outside the image → cannot be inside the slice mask
        # Pixel i covers [i, i + 1); a dot on the right or bottom edge is in the last one.
        xi, yi = min(int(x), w - 1), min(int(y), h - 1)
        if not scope[yi, xi]:
            continue  # RULE: only dots inside the slice mask are counted
        rid = int(labels[yi, xi])
        acronym, _ = atlas.region_meta(rid)
        row: dict = {
            "x": x,
            "y": y,
            "image": image,
            "x_ccf": float(ccf[i, 1]),  # AP
            "y_ccf": float(ccf[i, 2]),  # DV
            "z_ccf": float(ccf[i, 0]),  # LR
            "region_id": rid,
            "acronym": acronym,
        }
        hval = int(hemi[yi, xi]) if hemi is not None else None
        if hval is not None:
            row["hemisphere"] = atlas.hemisphere_label(hval)
        if ic and raw is not None:
            rr, cc = _disk_pixels(raw.shape, x, y, xi, yi, dot_diameter_px)
            for c in ic:
                cname = channel_names[c] if channel_names and c < len(channel_names) else f"Ch {c}"
                row[channel_column("mean_intensity", cname)] = float(np.mean(raw[rr, cc, c]))
        records.append(row)
        key = (rid, hval)
        n_dots[key] = n_dots.get(key, 0) + 1

    return records, n_dots
