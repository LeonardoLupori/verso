"""Shared canvas panel reused by AlignView and WarpView.

Owns the ImageCanvas, the region label bar, and the section/atlas/channels
state plus the background-image and atlas-overlay pipelines.  Each view sets
its own ``overlay_post_processor`` and ``cursor_to_atlas_mapper`` hooks to
extend the pipeline (Warp injects ``warp_overlay`` and inverse-maps the
cursor for the region label).

A single instance lives in MainWindow and is reparented into whichever view
is currently active, so zoom/pan and channel cache survive mode switches.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QLabel,
    QVBoxLayout,
    QWidget,
)

from verso.engine.io.image_io import WORKING_SCALE
from verso.engine.model.project import Section
from verso.gui.utils import require
from verso.gui.widgets.canvas import ImageCanvas
from verso.gui.widgets.channel_display import push_channel_display

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from verso.engine.atlas import AtlasVolume


_REGION_BAR_IDLE_QSS = (
    "background: #1a1a1a; color: #fff; font-size: 10px; font-weight: bold;"
    " border-top: 1px solid #333;"
)

# Filled overlays (annotation / reference) are sampled at a fixed cap and then
# stretched by the painter to fill the section — fill quality is independent of the sample
# resolution, so a small map is plenty and keeps the sampler cheap.
_FILLED_MAX_SIDE = 512
# The outline overlay is instead sampled at the on-screen size so its boundary
# lines stay ~1 screen-pixel wide (VisuAlign parity). This cap bounds the
# sampler cost on deep zoom-in: past it the line simply thickens (as VisuAlign's
# does past native scale) rather than sampling the atlas ever finer.
_OUTLINE_MAX_SIDE = 1280
# While a control point is actively being dragged the outline is re-warped every
# frame, so it is sampled at a lower cap to keep the drag responsive; it snaps
# back to the full _OUTLINE_MAX_SIDE the moment the drag ends. The warp time
# grows with the pixel count: 640 px gives about 25 overlay updates per second
# where 820 px gave about 14.
_OUTLINE_DRAG_MAX_SIDE = 640
# Debounce (ms) for re-rendering the outline after a zoom/pan settles, so a
# continuous wheel-zoom doesn't re-run the sampler on every step.
_OUTLINE_REFRESH_MS = 70


class SectionCanvasPanel(QWidget):
    """Canvas + region label bar shared between Align and Warp views."""

    # Re-exposed canvas signals
    mouse_position_changed = pyqtSignal(float, float)
    canvas_clicked = pyqtSignal(float, float)
    canvas_drag_started = pyqtSignal(float, float)
    canvas_dragged = pyqtSignal(float, float)
    canvas_drag_ended = pyqtSignal(float, float)
    overlay_panned = pyqtSignal(float, float)
    overlay_rotated = pyqtSignal(float)
    overlay_scaled = pyqtSignal(float, float)

    # Lifecycle / state-change notifications for the active view
    section_loaded = pyqtSignal(object)  # Section | None
    atlas_changed = pyqtSignal(object)  # AtlasVolume | None
    overlay_updated = pyqtSignal(list, int, int)  # anchoring, display_w, display_h

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Shared state
        self._section: Section | None = None
        self._raw_image: np.ndarray | None = None
        self._atlas: AtlasVolume | None = None
        self._channels: list = []
        # Project-wide working scale, pushed via set_working_scale. Only consulted
        # if a thumbnail must be regenerated from the original (see
        # ensure_working_copy); kept in sync with the active project.
        self._working_scale: float = WORKING_SCALE
        # The anchoring voxel axis the project is sliced along, pushed via
        # set_interpolation_axis when a project opens.
        self._interpolation_axis: int | None = None
        # (planes_version, flip_h, flip_v, n) — invalidated only by section /
        # flip / channel-count changes; brightness/colour edits don't touch it.
        # planes_version is bumped on every raw-image (re)load; it replaces
        # id(raw_image), which CPython reuses across freed objects and could
        # collide with the previous key, skipping the plane update.
        self._channel_planes_key: tuple | None = None
        self._planes_version: int = 0
        self._overlay_mode: str = "annotation"  # "annotation" | "outline" | "reference"
        self._outline_color: tuple[int, int, int] = (255, 255, 255)
        # Cache of the *pre*-post-processing atlas slice, keyed by everything it
        # depends on (mode, plane, colour, sample size). The atlas slice is
        # invariant while only the warp control points move, so during a CP drag
        # this lets update_overlay re-warp the cached slice instead of re-sampling
        # the atlas every frame.
        self._slice_cache: np.ndarray | None = None
        self._slice_cache_key: tuple | None = None
        # The slice shown before the current one. A drag samples the outline at
        # the cheaper drag size; on release the settled-size slice is found here
        # instead of being sampled again.
        self._previous_slice: np.ndarray | None = None
        self._previous_slice_key: tuple | None = None
        # While True the outline is sampled at the cheaper drag cap (see
        # set_overlay_fast) so per-frame re-warping stays responsive.
        self._overlay_fast: bool = False

        # Hooks set by the active view
        self.overlay_post_processor: Callable[[np.ndarray], np.ndarray] | None = None
        self.cursor_to_atlas_mapper: Callable[[float, float], tuple[float, float]] | None = None

        # Labels created via make_status_label — kept in sync here.
        self._status_labels: list[QLabel] = []

        self._build_ui()
        self._wire_canvas()

        # The outline overlay is sampled at display resolution (see
        # _outline_sample_size), so zoom/pan changes the resolution it should be
        # rendered at. Re-render on a short debounce so dragging the wheel
        # doesn't thrash the atlas sampler.
        self._outline_refresh_timer = QTimer(self)
        self._outline_refresh_timer.setSingleShot(True)
        self._outline_refresh_timer.setInterval(_OUTLINE_REFRESH_MS)
        self._outline_refresh_timer.timeout.connect(self._refresh_outline_overlay)
        self.canvas.view_range_changed.connect(self._on_canvas_range_changed)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.canvas = ImageCanvas()
        layout.addWidget(self.canvas, stretch=1)

        self._region_bar = QLabel("")
        self._region_bar.setFixedHeight(24)
        self._region_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._region_bar.setStyleSheet(_REGION_BAR_IDLE_QSS)
        layout.addWidget(self._region_bar)

    def _wire_canvas(self) -> None:
        self.canvas.mouse_position_changed.connect(self._on_canvas_mouse_moved)
        self.canvas.canvas_clicked.connect(self.canvas_clicked)
        self.canvas.canvas_drag_started.connect(self.canvas_drag_started)
        self.canvas.canvas_dragged.connect(self.canvas_dragged)
        self.canvas.canvas_drag_ended.connect(self.canvas_drag_ended)
        self.canvas.overlay_panned.connect(self.overlay_panned)
        self.canvas.overlay_rotated.connect(self.overlay_rotated)
        self.canvas.overlay_scaled.connect(self.overlay_scaled)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def section(self) -> Section | None:
        return self._section

    @property
    def raw_image(self) -> np.ndarray | None:
        return self._raw_image

    @property
    def atlas(self) -> AtlasVolume | None:
        return self._atlas

    @property
    def channels(self) -> list:
        return self._channels

    # ------------------------------------------------------------------
    # State mutators
    # ------------------------------------------------------------------

    def set_atlas(self, atlas: AtlasVolume | None) -> None:
        self._atlas = atlas
        self.atlas_changed.emit(atlas)
        self.update_overlay()

    def set_channels(self, channels: list) -> None:
        self._channels = list(channels)
        self._display_image()

    def set_working_scale(self, working_scale: float) -> None:
        """Set the project's working scale used for any thumbnail regeneration."""
        self._working_scale = working_scale

    def set_interpolation_axis(self, axis: int) -> None:
        """Set the anchoring voxel axis the project is sliced along (0 ML, 1 AP, 2 DV).

        It orients the plane drawn for a section that has none yet (see
        :meth:`plane`), so it must be set before a section is drawn with an atlas.
        """
        self._interpolation_axis = axis

    def set_overlay_mode(self, mode: str) -> None:
        if mode == self._overlay_mode:
            return
        self._overlay_mode = mode
        self.update_overlay()

    def set_outline_color(self, color: tuple[int, int, int]) -> None:
        """Set the outline overlay line color and refresh the canvas."""
        self._outline_color = color
        if self._overlay_mode == "outline":
            self.update_overlay()

    def load_section(self, section: Section | None) -> None:
        self._section = section
        self._raw_image = None
        self._forget_slices()
        self.canvas.clear()

        if section is None:
            self._region_bar.setText("")
            self._region_bar.setStyleSheet(_REGION_BAR_IDLE_QSS)
            for lbl in self._status_labels:
                lbl.setText("No section loaded")
            self.section_loaded.emit(None)
            return

        for lbl in self._status_labels:
            lbl.setText(os.path.basename(section.original_path))

        from PyQt6.QtWidgets import QMessageBox

        from verso.engine.io.image_io import ensure_working_copy

        try:
            self._raw_image = ensure_working_copy(section, self._working_scale)
            self._planes_version += 1
        except RuntimeError as exc:
            _log.exception("Cannot load working image for %s", section.original_path)
            QMessageBox.warning(self, "Cannot load image", str(exc))
            self.section_loaded.emit(section)
            return

        self._display_image()
        self.update_overlay()
        self.section_loaded.emit(section)

    def refresh_display(self) -> None:
        self._display_image()
        self.update_overlay()

    # ------------------------------------------------------------------
    # Background pipeline
    # ------------------------------------------------------------------

    def _display_image(self) -> None:
        self._channel_planes_key = push_channel_display(
            self.canvas,
            self._raw_image,
            self._section,
            self._channels,
            self._planes_version,
            self._channel_planes_key,
        )

    # ------------------------------------------------------------------
    # Atlas overlay pipeline
    # ------------------------------------------------------------------

    def _filled_sample_size(self, w_bg: int, h_bg: int) -> tuple[int, int]:
        """Sample resolution for filled overlays (annotation / reference)."""
        scale = min(1.0, _FILLED_MAX_SIDE / max(w_bg, h_bg))
        return max(1, round(w_bg * scale)), max(1, round(h_bg * scale))

    def _outline_sample_size(self, w_bg: int, h_bg: int) -> tuple[int, int]:
        """Sample resolution that keeps the outline ~1 screen pixel wide.

        Sized from the canvas' current image→screen scale, capped at
        ``_OUTLINE_MAX_SIDE``. The atlas is sampled independently of the section
        image, so this can exceed the working resolution — that's intentional:
        even a low-res section gets crisp thin atlas lines. Falls back to the
        filled cap before the view is laid out; the ``view_range_changed`` signal
        re-renders at the right size once the canvas has fit the image.
        """
        px_per_img = self.canvas.image_to_screen_scale()
        if px_per_img <= 0:
            return self._filled_sample_size(w_bg, h_bg)
        cap = _OUTLINE_DRAG_MAX_SIDE if self._overlay_fast else _OUTLINE_MAX_SIDE
        long_side = max(w_bg, h_bg)
        target_long = min(long_side * px_per_img, float(cap))
        scale = target_long / long_side
        return max(1, round(w_bg * scale)), max(1, round(h_bg * scale))

    def set_overlay_fast(self, fast: bool) -> None:
        """Toggle cheap interactive outline sampling for live re-warping.

        Views that re-render the overlay every frame during a gesture (e.g. the
        Warp view while a control point is being dragged) set this ``True`` so
        the outline is sampled at ``_OUTLINE_DRAG_MAX_SIDE`` instead of full
        display resolution. The caller must issue a final ``update_overlay`` with
        it back to ``False`` so the overlay snaps to crisp resolution on release.
        """
        self._overlay_fast = bool(fast)

    def _on_canvas_range_changed(self) -> None:
        """Schedule an outline re-render when zoom/pan changes the display size."""
        if (
            self._overlay_mode == "outline"
            and self._atlas is not None
            and self._section is not None
            and self._raw_image is not None
        ):
            self._outline_refresh_timer.start()

    def _refresh_outline_overlay(self) -> None:
        if self._overlay_mode != "outline" or self._raw_image is None:
            return
        # A pan, or a zoom past the size cap, leaves the sample size as it is:
        # the outline on screen is already the right one.
        h_bg, w_bg = self._raw_image.shape[:2]
        key = self._slice_cache_key  # (mode, plane, colour, out_w, out_h, atlas)
        if (
            key is not None
            and key[0] == "outline"
            and self._outline_sample_size(w_bg, h_bg) == (key[3], key[4])
        ):
            return
        self.update_overlay()

    def plane(self) -> list[float] | None:
        """The plane the overlay shows, or None when there is nothing to show.

        For a section without a plane yet, the plane drawn is one through the
        atlas centre, perpendicular to the project's slicing axis. It is not
        written back to the section (project-wide interpolation may still fill
        it in), but a navigator edit starts from it and Align's Save stores it.
        """
        if self._atlas is None or self._section is None or self._raw_image is None:
            return None
        if self._section.alignment.has_current_anchoring:
            return self._section.alignment.current_anchoring
        h, w = self._raw_image.shape[:2]
        return self._atlas.default_anchoring(
            axis=require(self._interpolation_axis), aspect_ratio=w / h
        )

    def _remember_slice(self, key: tuple, rgba: np.ndarray) -> None:
        """Make ``rgba`` the current cached slice and keep the one it replaces."""
        self._previous_slice = self._slice_cache
        self._previous_slice_key = self._slice_cache_key
        self._slice_cache = rgba
        self._slice_cache_key = key

    def _forget_slices(self) -> None:
        """Empty the slice cache."""
        self._slice_cache = None
        self._slice_cache_key = None
        self._previous_slice = None
        self._previous_slice_key = None

    def update_overlay(self) -> None:
        anchoring = self.plane()
        if anchoring is None:
            self.canvas.set_overlay(None)
            return
        # plane() returned a plane, so there is an atlas, a section and an image.
        atlas = require(self._atlas)
        h_bg, w_bg = require(self._raw_image).shape[:2]

        # The canvas stretches whatever we sample to fill the background exactly
        # via setRect; the sample resolution only sets quality, not placement.
        # Outline mode is sampled at *display* resolution so the boundary is
        # ~1 screen-pixel wide regardless of the section's pixel size or how much
        # of the frame the brain fills — matching VisuAlign, which traces edges in
        # screen space. (Sampling at a fixed image-proportional cap and stretching
        # makes the line width scale with image dimensions.)
        if self._overlay_mode == "outline":
            out_w, out_h = self._outline_sample_size(w_bg, h_bg)
        else:
            out_w, out_h = self._filled_sample_size(w_bg, h_bg)

        # The atlas slice depends only on these inputs, not on the warp control
        # points applied by the post-processor. Caching it means a CP drag (which
        # re-runs this every frame) re-warps the cached slice instead of paying
        # the full atlas-sampling cost each time.
        slice_key = (
            self._overlay_mode,
            tuple(anchoring),
            self._outline_color,
            out_w,
            out_h,
            id(atlas),
        )
        if slice_key == self._slice_cache_key and self._slice_cache is not None:
            rgba = self._slice_cache
        elif slice_key == self._previous_slice_key and self._previous_slice is not None:
            rgba = self._previous_slice
            self._remember_slice(slice_key, rgba)
        else:
            try:
                if self._overlay_mode == "outline":
                    rgba = atlas.slice_outline(anchoring, out_w, out_h, self._outline_color)
                elif self._overlay_mode == "reference":
                    rgba = atlas.slice_reference_rgba(anchoring, out_w, out_h)
                else:
                    rgba = atlas.slice_annotation(anchoring, out_w, out_h)
            except Exception:
                self._forget_slices()
                self.canvas.set_overlay(None)
                self.overlay_updated.emit(list(anchoring), w_bg, h_bg)
                return
            self._remember_slice(slice_key, rgba)

        if self.overlay_post_processor is not None:
            # The post-processor (warp) must not mutate the cached slice; the
            # engine's warp_overlay always returns a fresh array, so this is
            # safe to feed the cached rgba directly.
            with contextlib.suppress(Exception):
                rgba = self.overlay_post_processor(rgba)

        self.canvas.set_overlay(rgba, display_w=w_bg, display_h=h_bg)
        self.overlay_updated.emit(list(anchoring), w_bg, h_bg)

    # ------------------------------------------------------------------
    # Mouse → region label
    # ------------------------------------------------------------------

    def _on_canvas_mouse_moved(self, x: float, y: float) -> None:
        self.mouse_position_changed.emit(x, y)

        if self._atlas is None or self._section is None or self._raw_image is None:
            return
        anchoring = self._section.alignment.current_anchoring
        if not self._section.alignment.has_current_anchoring:
            return
        h_bg, w_bg = self._raw_image.shape[:2]
        if x < 0 or y < 0 or x >= w_bg or y >= h_bg:
            self._region_bar.setText("")
            self._region_bar.setStyleSheet(_REGION_BAR_IDLE_QSS)
            return
        s, t = x / w_bg, y / h_bg
        if self.cursor_to_atlas_mapper is not None:
            with contextlib.suppress(Exception):
                s, t = self.cursor_to_atlas_mapper(s, t)
        name, (r, g, b) = self._atlas.get_region_info(anchoring, s, t)
        # Darken the region colour slightly so white text stays legible
        br, bg, bb = int(r * 0.55), int(g * 0.55), int(b * 0.55)
        self._region_bar.setText(name)
        self._region_bar.setStyleSheet(
            f"background: rgb({br},{bg},{bb}); color: #fff; font-size: 14px;"
            " font-weight: bold; border-top: 1px solid #333;"
        )

    def make_status_label(self) -> QLabel:
        """Create a status label that tracks the loaded section's filename.

        Style is applied by ``view_chrome.make_view_status_bar`` so the bar
        looks identical across Prep / Align / Warp.
        """
        text = (
            "No section loaded"
            if self._section is None
            else os.path.basename(self._section.original_path)
        )
        lbl = QLabel(text)
        self._status_labels.append(lbl)
        return lbl


__all__ = ["SectionCanvasPanel"]
