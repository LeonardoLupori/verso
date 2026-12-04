"""QuickNII / VisuAlign / DeepSlice JSON compatibility layer.

QuickNII format (per-section):
    {
        "filename": "IMG_0234.png",
        "nr": 1,
        "width": 1000,
        "height": 800,
        "anchoring": [ox, oy, oz, ux, uy, uz, vx, vy, vz]
    }

VisuAlign extends each section with a ``"markers"`` array of nonlinear warp
control points. Each marker is a 4-element pixel-coordinate array at the
section's working resolution:
    "markers": [[src_x, src_y, dst_x, dst_y], ...]

    src = (src_x, src_y) — position on the atlas overlay
    dst = (dst_x, dst_y) — matching position on the histological section

VERSO stores control points in working-resolution pixel coordinates too, so
markers pass through with no scaling. A legacy normalised dict form
``{"x", "y", "dx", "dy"}`` (with ``dst = (x + dx, y + dy)``) is still accepted on
load for backward compatibility but is never written.
"""

from __future__ import annotations

import contextlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

from verso.engine import constants
from verso.engine.anchoring import infer_interpolation_axis, is_valid_plane
from verso.engine.constants import (
    DEFAULT_ATLAS,
    SupportedAtlas,
    UnsupportedAtlasError,
    supported_atlas,
)
from verso.engine.model.alignment import Alignment, AlignmentStatus, ControlPoint, WarpState
from verso.engine.model.project import AXIS_INDEX_TO_NAME, AtlasRef, Project, Section

if TYPE_CHECKING:
    from collections.abc import Callable

# ---------------------------------------------------------------------------
# Atlas of a QuickNII / VisuAlign / DeepSlice document
# ---------------------------------------------------------------------------


def document_atlas(data: dict[str, Any]) -> SupportedAtlas:
    """Return the supported atlas a QuickNII/VisuAlign/DeepSlice document targets.

    The ``target`` is a BrainGlobe atlas name (QuickNII files written by VERSO)
    or a VisuAlign ``.cutlas`` identifier (VisuAlign and DeepSlice files). A
    document without a target (e.g. a QuickNII XML file with no ``target``
    attribute) is taken to use :data:`~verso.engine.constants.DEFAULT_ATLAS`.

    Args:
        data: Parsed document, as returned by :func:`read_quint_document`.

    Returns:
        The registry entry of the targeted atlas.

    Raises:
        UnsupportedAtlasError: If the target is not a supported atlas.
    """
    target = data.get("target") or DEFAULT_ATLAS
    for atlas in constants.SUPPORTED_ATLASES:
        if target in (atlas.name, atlas.visualign_target):
            return atlas
    names = ", ".join(a.name for a in constants.SUPPORTED_ATLASES)
    raise UnsupportedAtlasError(
        f"This file targets atlas {target!r}, which VERSO does not support "
        f"(files made for other or older atlases cannot be imported). "
        f"VERSO supports: {names}."
    )


def visualign_unsupported_reason(atlas_name: str) -> str | None:
    """Why a project on ``atlas_name`` cannot be exported for VisuAlign, or None.

    VisuAlign identifies atlases by its bundled ``.cutlas`` names, so only atlases
    with a ``visualign_target`` can be exported.

    Args:
        atlas_name: BrainGlobe atlas name of the project.

    Raises:
        UnsupportedAtlasError: If VERSO does not support the atlas.
    """
    atlas = supported_atlas(atlas_name)
    if atlas.visualign_target is None:
        return f"VisuAlign has no atlas matching {atlas.label}."
    return None


def _target_resolution_lr_ap_dv(shape: tuple[int, int, int]) -> list[float]:
    """The ``target-resolution`` of QuickNII and VisuAlign: voxel counts as ``[LR, AP, DV]``."""
    ap, dv, lr = shape
    return [float(lr), float(ap), float(dv)]


# ---------------------------------------------------------------------------
# Low-level format helpers
# ---------------------------------------------------------------------------


def _parse_section_quicknii(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract QuickNII fields from a raw section dict."""
    return {
        "filename": raw.get("filename", ""),
        "nr": int(raw.get("nr", 0)),
        "size_wh": (int(raw.get("width") or 0), int(raw.get("height") or 0)),
        "anchoring": [float(x) for x in raw.get("anchoring", [0.0] * 9)],
    }


def _markers_to_control_points(
    markers: list,
    width: int,
    height: int,
) -> list[ControlPoint]:
    """Convert VisuAlign pixel-coordinate markers to VERSO control points.

    VisuAlign marker format: each marker is a 4-element array
        [src_x_px, src_y_px, dst_x_px, dst_y_px]
    where coordinates are in image pixels at the working resolution.

    Also accepts the legacy VERSO dict format ``{"x", "y", "dx", "dy"}``
    in normalised [0,1] coords for backward compatibility when loading old exports.

    Args:
        markers: List of 4-element arrays or legacy dicts.
        width: Section image width in pixels.
        height: Section image height in pixels.

    Returns:
        List of :class:`ControlPoint` with working-resolution pixel coordinates.
    """
    cps: list[ControlPoint] = []
    for m in markers:
        if isinstance(m, (list, tuple)) and len(m) == 4:
            sx, sy, dx, dy = float(m[0]), float(m[1]), float(m[2]), float(m[3])
            cps.append(ControlPoint(src_x=sx, src_y=sy, dst_x=dx, dst_y=dy))
        elif isinstance(m, dict):
            x, y = float(m["x"]), float(m["y"])
            ddx, ddy = float(m["dx"]), float(m["dy"])
            w = float(width) if width else 1.0
            h = float(height) if height else 1.0
            cps.append(
                ControlPoint(
                    src_x=x * w,
                    src_y=y * h,
                    dst_x=(x + ddx) * w,
                    dst_y=(y + ddy) * h,
                )
            )
    return cps


def _control_points_to_markers(
    control_points: list[ControlPoint],
) -> list[list[float]]:
    """Convert VERSO control points to VisuAlign pixel-coordinate markers.

    VisuAlign stores markers as 4-element arrays:
        [src_x_px, src_y_px, dst_x_px, dst_y_px]
    in image pixels at the working resolution.  Control points are already
    stored in working-resolution pixel coordinates, so no conversion is needed.

    Args:
        control_points: List of :class:`ControlPoint` with pixel coordinates.

    Returns:
        List of ``[src_x_px, src_y_px, dst_x_px, dst_y_px]`` arrays.
    """
    markers: list[list[float]] = []
    for cp in control_points:
        markers.append(
            [
                round(cp.src_x, 6),
                round(cp.src_y, 6),
                round(cp.dst_x, 6),
                round(cp.dst_y, 6),
            ]
        )
    return markers


# ---------------------------------------------------------------------------
# Document reading (JSON + QuickNII XML)
# ---------------------------------------------------------------------------

_ANCHORING_KEYS = ("ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz")


def _parse_anchoring_query(text: str) -> list[float]:
    """Parse a QuickNII XML anchoring string (``ox=..&oy=..&...``) into 9 floats.

    Components missing or unparseable default to ``0.0`` so a bare/partial
    anchoring degrades to "unaligned" rather than raising.
    """
    values: dict[str, float] = {}
    for pair in text.split("&"):
        key, _, val = pair.partition("=")
        key = key.strip()
        if key in _ANCHORING_KEYS and val.strip():
            with contextlib.suppress(ValueError):
                values[key] = float(val)
    return [values.get(k, 0.0) for k in _ANCHORING_KEYS]


def parse_quicknii_xml(path: Path) -> dict[str, Any]:
    """Parse a QuickNII native ``.xml`` alignment into the JSON document shape.

    QuickNII stores one ``<slice>`` per section under a ``<series>`` root, with the
    9-component plane packed into the ``anchoring`` attribute as an
    ``ox=..&oy=..&...`` query string (bare ``<slice>`` entries are unaligned; the
    XML entity ``&amp;`` is decoded by the parser). Returns
    ``{"name", "target", "slices": [...]}`` with each slice carrying
    ``filename``/``nr``/``width``/``height``/``anchoring`` (a 9-float list) — i.e.
    exactly what :func:`load_quicknii` consumes, so XML and JSON share one path.
    QuickNII XML has no warp-marker equivalent, so no ``markers`` are produced.
    """
    root = ET.fromstring(Path(path).read_text(encoding="utf-8"))
    slices: list[dict[str, Any]] = []
    for el in root.findall("slice"):
        entry: dict[str, Any] = {
            "filename": el.get("filename", ""),
            "nr": int(el.get("nr") or 0),
            "width": int(el.get("width") or 0),
            "height": int(el.get("height") or 0),
        }
        anchoring = el.get("anchoring")
        if anchoring:
            entry["anchoring"] = _parse_anchoring_query(anchoring)
        slices.append(entry)
    return {
        "name": root.get("name", Path(path).stem),
        "target": root.get("target", ""),
        "slices": slices,
    }


_BACKSLASH = "\\"


def _loads_native_json(text: str) -> dict[str, Any]:
    """Parse a QuickNII/VisuAlign/DeepSlice JSON document, valid JSON or not.

    QuickNII and VisuAlign write strings as they are, so on Windows a path keeps
    its single backslashes (``thumbnails`` + backslash + ``HL_s001.jpg``). That
    is not JSON: a strict parser refuses backslash-``H``, and reads
    backslash-``t`` or backslash-``n`` as a tab or a newline. So the text is
    parsed strictly first, and read again with every backslash taken literally
    when that fails or leaves a control character in a filename (which no real
    filename holds). Valid JSON (VERSO's and DeepSlice's own, or a file whose
    backslashes were doubled by hand) is parsed as it is.

    Not recognised: an unescaped file whose every backslash happens to start a
    valid, printable escape (a folder named ``u`` plus four hex digits).
    """
    as_written = text.replace(_BACKSLASH, _BACKSLASH * 2)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return json.loads(as_written)
    slices = data.get("slices") or data.get("sections") or []
    filenames = [str(raw.get("filename", "")) for raw in slices if isinstance(raw, dict)]
    if any(ord(char) < 32 for name in filenames for char in name):
        return json.loads(as_written)
    return data


def read_quint_document(path: Path) -> dict[str, Any]:
    """Read a QuickNII/VisuAlign/DeepSlice alignment file as a document dict.

    Dispatches on extension: ``.xml`` → :func:`parse_quicknii_xml`, anything else
    → JSON. This is the single entry point every loader uses so QuickNII XML and
    the JSON variants are accepted uniformly. JSON written by QuickNII or
    VisuAlign on Windows is not valid JSON and is still read (see
    :func:`_loads_native_json`).
    """
    path = Path(path)
    if path.suffix.lower() == ".xml":
        return parse_quicknii_xml(path)
    return _loads_native_json(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Public load functions
# ---------------------------------------------------------------------------

# NOTE — coordinate space of exports
# Exports are written entirely in display space — the same space VERSO stores
# its anchoring and control points in. Anchoring uses the saved
# ``stored_anchoring``; markers are the stored control points as-is. No flip is
# applied to either, so save → load is an identity round-trip regardless of a
# section's flip flag.
# Horizontal/vertical flips are represented outside the alignment: they are baked
# into the exported PNGs (``write_section_pngs``), never by mirroring the saved
# coordinates.


def load_quicknii(path: Path) -> Project:
    """Load a QuickNII JSON or XML file into a VERSO :class:`Project`.

    Supports both ``"slices"`` (native QuickNII) and ``"sections"`` (VERSO)
    as the section list key. The atlas is the one the file targets (see
    :func:`document_atlas`).

    Args:
        path: Path to the QuickNII ``*.json`` or ``*.xml`` file.

    Returns:
        A :class:`Project` with one :class:`Section` per entry in the file.

    Raises:
        UnsupportedAtlasError: If the file targets an atlas VERSO does not support.
    """
    data = read_quint_document(Path(path))
    atlas = document_atlas(data)
    project_name = data.get("name", Path(path).stem)

    # QuickNII/VisuAlign use "slices"; accept "sections" for forward compatibility
    raw_sections = data.get("slices") or data.get("sections", [])

    sections: list[Section] = []
    anchorings: list[list[float]] = []
    for i, raw in enumerate(raw_sections):
        parsed = _parse_section_quicknii(raw)
        anchoring = parsed["anchoring"]
        # QuickNII files store anchoring in QuickNII convention; convert to the
        # BrainGlobe (VERSO internal) convention so atlas slicing is correct.
        # _to_quicknii_convention is self-inverse, so it also converts QN→BG.
        if any(anchoring):
            anchoring = _to_quicknii_convention(anchoring, atlas.shape)
        anchorings.append(anchoring)
        # An anchored slice is work already saved in QuickNII/VisuAlign.
        alignment = Alignment.from_plane(anchoring) if is_valid_plane(anchoring) else Alignment()
        section = Section(
            id=f"s{i + 1:03d}",
            slice_index=parsed["nr"],
            original_path=parsed["filename"],
            thumbnail_path="",
            # The registration image's size: anchoring and markers refer to it.
            resolution_thumbnail_wh=parsed["size_wh"],
            alignment=alignment,
        )
        sections.append(section)

    # QuickNII/VisuAlign do not record the cutting plane, but the anchoring
    # geometry does — recover it so the imported project has the right slicing
    # orientation (and interpolation axis) instead of always defaulting to coronal.
    interpolation_axis = AXIS_INDEX_TO_NAME[infer_interpolation_axis(anchorings)]

    return Project(
        name=project_name,
        atlas=AtlasRef(name=atlas.name),
        sections=sections,
        interpolation_axis=interpolation_axis,
    )


def load_visualign(path: Path) -> Project:
    """Load a VisuAlign JSON file (with control points) into a VERSO :class:`Project`.

    Markers are 4-element ``[src_x, src_y, dst_x, dst_y]`` pixel arrays at the
    section's working resolution and map directly onto VERSO control points (a
    legacy normalised-dict form is also accepted; see
    :func:`_markers_to_control_points`).

    Args:
        path: Path to the VisuAlign ``*.json`` file.

    Returns:
        A :class:`Project` including :class:`WarpState` for each section.

    Raises:
        UnsupportedAtlasError: If the file targets an atlas VERSO does not support.
    """
    project = load_quicknii(path)

    data = read_quint_document(Path(path))
    raw_sections = data.get("slices") or data.get("sections", [])
    for section, raw in zip(project.sections, raw_sections, strict=False):
        markers = raw.get("markers", [])
        if markers:
            cps = _markers_to_control_points(markers, *section.resolution_thumbnail_wh)
            section.warp = WarpState(
                control_points=cps,
                status=AlignmentStatus.COMPLETE,
            )

    return project


def load_deepslice(path: Path) -> Project:
    """Load DeepSlice output JSON as initial registration.

    DeepSlice output is QuickNII-compatible, so this is an alias for
    :func:`load_quicknii` with all alignment statuses set to ``IN_PROGRESS``
    (since DeepSlice results typically still need manual refinement).
    """
    project = load_quicknii(path)
    for section in project.sections:
        if section.alignment.is_registered:
            section.alignment.set_auto_proposal(
                section.alignment.current_anchoring, source="deepslice"
            )
    return project


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_quicknii_convention(
    anchoring: list[float],
    atlas_shape: tuple[int, int, int],
) -> list[float]:
    """Convert anchoring from VERSO/brainglobe to QuickNII atlas convention.

    VERSO stores cut planes in BrainGlobe array order, where AP and DV indices
    increase in the opposite anatomical direction to QuickNII's display
    convention. LR is shared.

    The conventions are related by:
        oy_qn  = (ap_max - 1) - oy_bg
        oz_qn  = (dv_max - 1) - oz_bg
        uy_qn  = -uy_bg
        uz_qn  = -uz_bg
        vy_qn  = -vy_bg
        vz_qn  = -vz_bg

    This mirrors both the AP and DV axes while preserving LR.

    The origin offset is ``ap_max - 1`` (not ``ap_max``): the QuickNII/VisuAlign
    atlas volume is the BrainGlobe annotation with its AP/DV axes *array-reversed*
    (``annotation[::-1, ::-1, :]``), i.e. index ``i`` maps to ``N - 1 - i``.
    Flipping the continuous origin about ``N`` instead of ``N - 1`` shifts the
    sampled plane by exactly one voxel in AP and DV — verified against the stock
    ``ABA_Mouse_CCFv3_2017_25um.cutlas``: with ``N - 1`` the sampled labels match
    VERSO's plane voxel-for-voxel (100%), with ``N`` they disagree (~6.5%).

    This function is its own inverse (applying it twice restores the original).

    Args:
        anchoring: 9-element anchoring in brainglobe (VERSO internal) convention.
        atlas_shape: BrainGlobe annotation shape ``(AP, DV, LR)``.

    Returns:
        9-element anchoring in QuickNII convention, ready to write to file.
    """
    ap_max, dv_max, _lr_max = atlas_shape
    ox, oy, oz = anchoring[0], anchoring[1], anchoring[2]
    ux, uy, uz = anchoring[3], anchoring[4], anchoring[5]
    vx, vy, vz = anchoring[6], anchoring[7], anchoring[8]
    return [ox, (ap_max - 1) - oy, (dv_max - 1) - oz, ux, -uy, -uz, vx, -vy, -vz]


def export_image_filename(section: Section) -> str:
    """Return the PNG filename for a section in a QuickNII/VisuAlign export.

    ``thumbnails/{file_stem}-thumb.png``, relative to the exported JSON/XML
    (forward-slash separator, cross-platform). :attr:`Section.file_stem` names
    each scene of a multi-scene file separately, so scenes never share a PNG.
    """
    return f"thumbnails/{section.file_stem}-thumb.png"


def write_section_pngs(
    project: Project,
    output_dir: Path,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Write RGB PNG copies of each section's working image into *output_dir*.

    Each PNG is written in the displayed frame (the section's Prep flips
    applied), the frame the exported anchoring and markers live in, and uses
    the project channel specs to composite multichannel images to RGB. PNGs
    already in *output_dir* are overwritten, so a re-export picks up flip and
    channel changes.

    Args:
        project: VERSO project whose sections will be exported.
        output_dir: Folder that will receive the PNG files.
        on_progress: Called as ``(done, total, image_name)`` before each section,
            for driving a progress bar. Optional.
    """
    import numpy as np
    from PIL import Image

    from verso.engine.io.image_io import ensure_working_copy
    from verso.engine.preprocessing import apply_flip, composite_channels

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(project.sections)
    for done, section in enumerate(project.sections):
        png_path = output_dir / export_image_filename(section)
        if on_progress is not None:
            on_progress(done, total, png_path.name)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        img = ensure_working_copy(section, project.working_scale)
        if img is None:
            continue
        img = apply_flip(img, section.preprocessing)
        if project.channels:
            rgb = composite_channels(img, project.channels)
        else:
            plane = img[:, :, 0] if img.ndim == 3 else img
            rgb = np.stack([plane, plane, plane], axis=-1)
        Image.fromarray(rgb).save(str(png_path))


# ---------------------------------------------------------------------------
# Public save functions
# ---------------------------------------------------------------------------


def _xml_attr(value: str) -> str:
    """Escape *value* for the single-quoted attributes QuickNII writes."""
    return escape(value, {"'": "&apos;"})


def save_quicknii_xml(project: Project, path: Path) -> None:
    """Write alignment data in QuickNII native XML format.

    Only sections with a stored (COMPLETE) alignment receive an anchoring.
    Un-stored sections appear as bare ``<slice>`` entries so that QuickNII
    will interpolate them itself.

    Args:
        project: VERSO project to export.
        path: Destination ``*.xml`` path.

    Raises:
        UnsupportedAtlasError: If the project's atlas is not supported.
    """
    shape = supported_atlas(project.atlas.name).shape
    resolution = " ".join(str(int(n)) for n in _target_resolution_lr_ap_dv(shape))
    lines: list[str] = ["<?xml version='1.0' encoding='UTF-8'?>"]
    lines.append(
        f"<series name='{_xml_attr(project.name)}' target='{project.atlas.name}' "
        f"target-resolution='{resolution}'>"
    )

    prefixes = [
        "' anchoring='ox=",
        "&amp;oy=",
        "&amp;oz=",
        "&amp;ux=",
        "&amp;uy=",
        "&amp;uz=",
        "&amp;vx=",
        "&amp;vy=",
        "&amp;vz=",
    ]
    for section in project.sections:
        w, h = section.resolution_thumbnail_wh
        filename = _xml_attr(export_image_filename(section))
        line = (
            f"    <slice filename='{filename}' nr='{section.slice_index}' width='{w}' height='{h}"
        )
        plane = section.alignment.registered_anchoring
        if plane is not None:
            a = _to_quicknii_convention(plane, shape)
            for prefix, val in zip(prefixes, [round(v, 4) for v in a], strict=False):
                line += f"{prefix}{val}"
        line += "'/>"
        lines.append(line)

    lines.append("</series>")
    # newline="": the lines already end in CRLF; text mode would double the CR on Windows.
    Path(path).write_text("\r\n".join(lines) + "\r\n", encoding="utf-8", newline="")


def save_quicknii(project: Project, path: Path) -> None:
    """Write alignment data in QuickNII-compatible JSON format.

    Only sections with a stored (COMPLETE) alignment receive an anchoring.

    Args:
        project: VERSO project to export.
        path: Destination ``*.json`` path.

    Raises:
        UnsupportedAtlasError: If the project's atlas is not supported.
    """
    shape = supported_atlas(project.atlas.name).shape

    slices_out: list[dict[str, Any]] = []
    for section in project.sections:
        w, h = section.resolution_thumbnail_wh
        entry: dict[str, Any] = {
            "filename": export_image_filename(section),
            "nr": section.slice_index,
            "width": w,
            "height": h,
        }
        plane = section.alignment.registered_anchoring
        if plane is not None:
            entry["anchoring"] = [round(v, 4) for v in _to_quicknii_convention(plane, shape)]
        slices_out.append(entry)

    data: dict[str, Any] = {
        "name": project.name,
        "target": project.atlas.name,
        "slices": slices_out,
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_visualign(project: Project, path: Path) -> None:
    """Write alignment + warp data in VisuAlign-compatible JSON format.

    Only sections with a stored (COMPLETE) alignment receive an anchoring.
    Control point y-coordinates do not need conversion — the normalised t
    coordinate has the same meaning (0=top, 1=bottom) in both conventions.

    Args:
        project: VERSO project to export.
        path: Destination ``*.json`` path.

    Raises:
        UnsupportedAtlasError: If the project's atlas is not supported.
        ValueError: If VisuAlign has no matching atlas (see
            :func:`visualign_unsupported_reason`); nothing is written.
    """
    reason = visualign_unsupported_reason(project.atlas.name)
    if reason is not None:
        raise ValueError(reason)
    atlas = supported_atlas(project.atlas.name)

    slices_out: list[dict[str, Any]] = []
    for section in project.sections:
        w, h = section.resolution_thumbnail_wh
        entry: dict[str, Any] = {
            "filename": export_image_filename(section),
            "nr": section.slice_index,
            "width": w,
            "height": h,
        }
        plane = section.alignment.registered_anchoring
        if plane is not None:
            entry["anchoring"] = [round(v, 4) for v in _to_quicknii_convention(plane, atlas.shape)]
        if section.warp.control_points:
            # Markers are written in display space — the same space VERSO stores
            # control points in — with no flip applied. Flips are represented
            # outside the alignment (e.g. baked into the exported images), never
            # by mirroring the saved coordinates.
            entry["markers"] = _control_points_to_markers(section.warp.control_points)
        slices_out.append(entry)

    data: dict[str, Any] = {
        "name": project.name,
        "target": atlas.visualign_target,
        "target-resolution": _target_resolution_lr_ap_dv(atlas.shape),
        "slices": slices_out,
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
