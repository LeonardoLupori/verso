"""Conversions between a section's on-disk frame and its displayed frame.

A section's Prep flips mirror the image for display. Everything VERSO stores
about the alignment (anchoring, control points) lives in the *displayed*
frame; images, slice masks and annotation points live in the *on-disk* frame.
Every conversion between the two goes through this module, so the GUI,
registration, quantification and exports agree on where a pixel lands. The
module also maps coordinates between working and original resolution
(:func:`original_to_working`, :func:`working_to_original`).

Two coordinate conventions exist and each has its own flip:

* **Continuous coordinates** (canvas scene coordinates, annotation points,
  control points, brush and freehand strokes): pixel ``i`` covers
  ``[i, i + 1)``, so a frame of width ``W`` spans ``[0, W]`` and the flip is
  ``x -> W - x``. Use :func:`flip_points`.
* **Pixel indices** (array rows/columns): pixel ``i`` is
  the integer ``i``, so the flip is ``i -> W - 1 - i``, exactly what
  ``np.fliplr`` does to an array. Use :func:`flip_pixel_indices` and
  :func:`flip_array`.

All three flips are involutions: the same call maps on-disk to displayed and
displayed back to on-disk.
"""

from __future__ import annotations

import numpy as np


def flip_array(image: np.ndarray, flip_h: bool, flip_v: bool) -> np.ndarray:
    """Mirror an image or mask between the on-disk and displayed frames.

    Args:
        image: ``(H, W)`` or ``(H, W, C)`` array.
        flip_h: Mirror left-right.
        flip_v: Mirror top-bottom.

    Returns:
        A C-contiguous array with the same dtype and shape. It is the input
        itself when no flip applies and the input is already contiguous.
    """
    out = image
    if flip_h:
        out = np.fliplr(out)
    if flip_v:
        out = np.flipud(out)
    return np.ascontiguousarray(out)


def flip_points(
    xy: np.ndarray, width: float, height: float, flip_h: bool, flip_v: bool
) -> np.ndarray:
    """Mirror continuous ``(x, y)`` coordinates of a ``width`` x ``height`` frame.

    Args:
        xy: ``(N, 2)`` array of continuous coordinates (pixel ``i`` covers
            ``[i, i + 1)``).
        width: Frame width in the same units as ``xy``.
        height: Frame height in the same units as ``xy``.
        flip_h: Mirror ``x -> width - x``.
        flip_v: Mirror ``y -> height - y``.

    Returns:
        A new ``(N, 2)`` float64 array.
    """
    out = np.array(xy, dtype=np.float64, copy=True).reshape(-1, 2)
    if flip_h:
        out[:, 0] = width - out[:, 0]
    if flip_v:
        out[:, 1] = height - out[:, 1]
    return out


def flip_pixel_indices(
    xy: np.ndarray, width: int, height: int, flip_h: bool, flip_v: bool
) -> np.ndarray:
    """Mirror ``(col, row)`` pixel indices of a ``width`` x ``height`` array.

    This is the index form of :func:`flip_array`: index ``(c, r)`` of the
    input lands on index ``(width - 1 - c, r)`` of ``np.fliplr(input)``.

    Args:
        xy: ``(N, 2)`` array of ``(col, row)`` indices (may be fractional).
        width: Array width in pixels.
        height: Array height in pixels.
        flip_h: Mirror ``col -> width - 1 - col``.
        flip_v: Mirror ``row -> height - 1 - row``.

    Returns:
        A new ``(N, 2)`` float64 array.
    """
    return flip_points(xy, width - 1, height - 1, flip_h, flip_v)


# --- working <-> original resolution ------------------------------------------
#
# The working image is the original resampled to ``round(original * scale)``
# pixels per axis, so the exact mapping between the two is the per-axis ratio
# ``working / original``, not ``Project.working_scale``: rounding makes them
# differ by up to half a working pixel at the far edge. Both functions take
# continuous coordinates and keep the operation order ``x * a / b`` that
# ``VersoRegistration`` (and its MATLAB port) has always used.


def original_to_working(
    xy: np.ndarray, original_wh: tuple[float, float], working_wh: tuple[float, float]
) -> np.ndarray:
    """Map continuous original-resolution ``(x, y)`` to working resolution.

    Args:
        xy: ``(N, 2)`` array of original-resolution coordinates.
        original_wh: Original image ``(width, height)`` in pixels.
        working_wh: Working image ``(width, height)`` in pixels.

    Returns:
        A new ``(N, 2)`` float64 array.
    """
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return pts * np.asarray(working_wh, dtype=np.float64) / np.asarray(original_wh, np.float64)


def working_to_original(
    xy: np.ndarray, working_wh: tuple[float, float], original_wh: tuple[float, float]
) -> np.ndarray:
    """Map continuous working-resolution ``(x, y)`` to original resolution.

    Args:
        xy: ``(N, 2)`` array of working-resolution coordinates.
        working_wh: Working image ``(width, height)`` in pixels.
        original_wh: Original image ``(width, height)`` in pixels.

    Returns:
        A new ``(N, 2)`` float64 array.
    """
    return original_to_working(xy, working_wh, original_wh)
