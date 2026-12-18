"""Shared backbone: full-resolution region labels + reconciled scope mask.

Every quantification reduces to, per section, a full-resolution on-disk map of
atlas region IDs plus a boolean scope mask. This module is the single place the
coordinate frames are reconciled (see ``.claude/quantification.md`` §3): raw
pixels, region labels, and masks all live in the **on-disk (un-flipped)** frame,
so the only reconciliation is a nearest-neighbour resolution rescale of the
(working-resolution) masks — no flips.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from verso.engine.atlas import AtlasVolume
    from verso.engine.model.project import Section
    from verso.engine.registration import VersoRegistration


def upsample_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize a boolean mask to ``shape`` ``(H, W)``.

    Masks are integer maps, so nearest-neighbour is mandatory (no interpolation
    across region/foreground boundaries).
    """
    from PIL import Image

    arr = np.asarray(mask, dtype=bool)
    target_h, target_w = int(shape[0]), int(shape[1])
    if arr.shape == (target_h, target_w):
        return arr
    im = Image.fromarray(arr.view(np.uint8) * 255, mode="L")
    im = im.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.asarray(im) > 0


def slice_scope(section: Section, shape: tuple[int, int]) -> np.ndarray:
    """Boolean scope mask for a section at full-resolution ``shape`` ``(H, W)``.

    The Prep **slice mask** is the only silent filter (see plan §2). If the
    section has a saved slice mask it is loaded and nearest-upsampled to full
    resolution; otherwise the scope is the whole frame (all True) — the export
    rules decide whether an unmasked section is allowed at all.
    """
    from verso.engine.export_rules import has_slice_mask

    h, w = int(shape[0]), int(shape[1])
    if has_slice_mask(section):
        from verso.engine.preprocessing import load_mask

        return load_mask(section.preprocessing.slice_mask_path, (h, w))
    return np.ones((h, w), dtype=bool)


def region_map(
    reg: VersoRegistration,
    atlas: AtlasVolume,
    section: Section,
    *,
    split_hemispheres: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(labels, scope, hemi)`` for a section, all full-resolution ``(H, W)``.

    ``labels`` is the int32 atlas region-ID map (0 = out-of-brain/out-of-atlas,
    kept as a real bucket). ``scope`` is the slice-mask scope (whole frame when the
    section has no slice mask). Callers intersect ``scope`` with an area mask as
    needed.

    ``hemi`` is the per-pixel hemisphere map (uint8, ``1``/``2`` in-brain, ``0``
    out-of-atlas) when ``split_hemispheres`` is True, else ``None``. It is sampled
    through the same warp as ``labels`` so the two are pixel-matched.
    """
    reg._atlas_volume = atlas  # reuse the already-loaded atlas (avoids re-download)
    snap = reg._snapshots[reg._resolve_slice(section.id)]
    if not snap.aligned:
        raise ValueError(f"Section {snap.id!r} has no saved alignment; cannot map pixels.")
    # One pass: the warp is the costly part and is the same for both maps.
    kinds = ("annotation", "hemisphere") if split_hemispheres else ("annotation",)
    maps, _in_bounds = reg._atlas_maps(snap, kinds, "full")
    labels = maps["annotation"]
    scope = slice_scope(section, labels.shape)
    return labels, scope, maps.get("hemisphere")
