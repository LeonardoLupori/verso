"""Annotation data model.

An *annotation* is a named overlay the user draws on the section canvas in the
Annotate view, with its own colour and visibility (areas also carry an opacity;
point scatters always render fully opaque). Annotations are persisted outside
``project-verso.json``, in an ``annotations/`` subfolder of the project (see
:mod:`verso.engine.io.annotation_io`).

Two types exist:

* :class:`PointSeries` — a collection of ``(x, y, image)`` points that may span
  many sections (stored as ``points.csv``).
* :class:`AreaAnnotation` — a per-section binary mask (working resolution) that may
  span many sections (stored as ``masks/<image>.png``); e.g. an injection region.

The ``type`` discriminator and the metadata (de)serialisation split let each type
be persisted independently. :data:`Annotation` is the union used by callers that
handle both.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Annotation type discriminators, persisted as ``type`` in annotation.json.
POINT_SERIES = "point_series"
AREA = "area"


def image_match_key(image: str) -> str:
    """The key that matches an annotation entry to a section.

    A point's ``image``, or an area mask's key, belongs to the section whose
    ``Section.image_key`` has the same key: the same basename, ignoring letter
    case, so a CSV made elsewhere may name the image by a path or in other case.
    """
    return os.path.basename(image).casefold()


@dataclass(slots=True)
class AnnotationPoint:
    """A single annotated point in original full-resolution image pixels.

    ``slots=True``: a point series can hold hundreds of thousands of these, so
    dropping each instance's ``__dict__`` is a large memory saving and a modest
    construction speed-up when loading big ``points.csv`` files.

    Attributes:
        x: X coordinate in original-resolution pixels.
        y: Y coordinate in original-resolution pixels.
        image: The section's ``Section.image_key``: the basename of its
            original image for single-image files and scene 0 (so
            externally-produced CSVs can reference images by name),
            ``{stem}-scene{NN}`` for any other scene. Maps the point to the
            section it belongs to.
    """

    x: float
    y: float
    image: str


@dataclass
class PointSeries:
    """A collection of annotated points that may span multiple sections.

    Rendered as one coloured scatter overlay in the Annotate view. Coordinates
    are original-resolution pixels (see :class:`AnnotationPoint`); the GUI maps
    them to working resolution on render with
    :func:`verso.engine.frames.original_to_working`.
    """

    title: str
    color: tuple[int, int, int] = (255, 64, 64)
    visible: bool = True
    points: list[AnnotationPoint] = field(default_factory=list)
    #: Diameter (screen px) points are rendered at in the Annotate view.
    point_size: int = 9
    #: Type discriminator persisted in annotation.json.
    type: str = POINT_SERIES
    #: Folder under ``annotations/`` this annotation was loaded from or last
    #: saved to; None for one not yet on disk. Not persisted, not compared.
    folder: str | None = field(default=None, compare=False, repr=False)

    def metadata_to_dict(self) -> dict[str, Any]:
        """Serialise everything except the points (which live in points.csv)."""
        return {
            "type": self.type,
            "title": self.title,
            "color": list(self.color),
            "visible": self.visible,
            "point_size": self.point_size,
        }

    @classmethod
    def from_metadata(cls, d: dict[str, Any], points: list[AnnotationPoint]) -> PointSeries:
        """Rebuild a series from its metadata dict plus already-loaded points."""
        red, green, blue = d["color"]
        return cls(
            title=d["title"],
            color=(int(red), int(green), int(blue)),
            visible=bool(d["visible"]),
            points=list(points),
            point_size=int(d["point_size"]),
            type=str(d["type"]),
        )


@dataclass
class AreaAnnotation:
    """A per-section binary mask that may span multiple sections.

    Rendered as one coloured, semi-transparent overlay in the Annotate view. The
    ``masks`` dict maps a section's ``Section.image_key`` (the image basename for
    single-image files and scene 0) to a working-resolution boolean mask
    (``True`` = inside the area); sections with no mask are simply absent from
    the dict. Masks live on disk as 1-bit PNGs (see
    :mod:`verso.engine.io.annotation_io`), not in ``annotation.json``.
    """

    title: str
    color: tuple[int, int, int] = (255, 64, 64)
    # Masks read better semi-transparent, so areas default to 50% opacity.
    opacity: float = 0.5
    visible: bool = True
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    #: Type discriminator persisted in annotation.json.
    type: str = AREA
    #: Folder under ``annotations/`` this annotation was loaded from or last
    #: saved to; None for one not yet on disk. Not persisted, not compared.
    folder: str | None = field(default=None, compare=False, repr=False)

    def mask_key(self, image_key: str) -> str:
        """The key the area holds for ``image_key``'s section; else ``image_key``.

        Every read and write of ``masks`` for a section goes through this, so
        a mask whose file name differs from the image's in letter case is that
        section's mask (see :func:`image_match_key`):
        ``area.masks.get(area.mask_key(section.image_key))``.
        """
        wanted = image_match_key(image_key)
        return next((key for key in self.masks if image_match_key(key) == wanted), image_key)

    def metadata_to_dict(self) -> dict[str, Any]:
        """Serialise everything except the masks (which live as PNGs)."""
        return {
            "type": self.type,
            "title": self.title,
            "color": list(self.color),
            "opacity": self.opacity,
            "visible": self.visible,
        }

    @classmethod
    def from_metadata(cls, d: dict[str, Any], masks: dict[str, np.ndarray]) -> AreaAnnotation:
        """Rebuild an area from its metadata dict plus already-loaded masks."""
        red, green, blue = d["color"]
        return cls(
            title=d["title"],
            color=(int(red), int(green), int(blue)),
            opacity=float(d["opacity"]),
            visible=bool(d["visible"]),
            masks=dict(masks),
            type=str(d["type"]),
        )


#: Any annotation type, for callers (controller/view/IO) that handle both.
Annotation = PointSeries | AreaAnnotation
