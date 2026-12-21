"""Align view — atlas registration canvas.

Composes the shared :class:`SectionCanvasPanel` (created by ``MainWindow``
and reparented into whichever view is active) and contributes a thin
status bar plus the orthogonal :class:`NavigatorPanel` on the left, which
carries the per-view translate / rotate buttons next to each slice.

Edits made via the navigator are drafts: they live in memory only and are
discarded on slice / view change.  The shared Save / Clear bar in the
Align properties page commits or wipes them.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from verso.engine.anchoring import anchoring_center
from verso.engine.drafts import commit_alignment
from verso.gui.utils import require
from verso.gui.views.base_canvas_view import BaseCanvasView
from verso.gui.widgets.navigator import NavigatorPanel
from verso.gui.widgets.section_canvas_panel import SectionCanvasPanel
from verso.gui.widgets.view_chrome import make_view_status_bar

if TYPE_CHECKING:
    from verso.engine.model.alignment import Alignment
    from verso.engine.model.project import Section
    from verso.gui.state import AppState

from PyQt6.QtCore import QElapsedTimer, Qt, QTimer, pyqtSignal

# Maximum in-plane spin (degrees) from axis-aligned allowed via the align handle.
_MAX_INPLANE_DEG = 45.0
# A drag is rendered at most once per this many ms (60 per second), and less
# often when one render takes longer than that.
_DRAG_RENDER_MS = 16


class AlignView(BaseCanvasView):
    """Canvas view for atlas alignment (affine anchoring)."""

    STEP = "align"

    anchoring_changed = pyqtSignal(list)
    alignments_updated = pyqtSignal()

    def __init__(
        self,
        panel: SectionCanvasPanel,
        state: AppState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(state, parent)
        self._panel = panel
        self._interpolation_axis = 1
        # Dirty flag and the undo stack live in the base (BaseCanvasView) keyed
        # by (section.id, "align").  A continuous run of
        # pan events is coalesced into a single undo step via the idle timer.
        self._active = False
        self._pan_run_active = False
        self._pan_coalesce_timer = QTimer(self)
        self._pan_coalesce_timer.setSingleShot(True)
        self._pan_coalesce_timer.setInterval(300)
        self._pan_coalesce_timer.timeout.connect(self._end_pan_run)
        # In a drag the plane moves on every mouse-move event, which arrive faster
        # than a render takes, so it is rendered at most once per _DRAG_RENDER_MS,
        # always with the latest plane. The timer running means "not shown yet".
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(_DRAG_RENDER_MS)
        self._render_timer.timeout.connect(self._render_edit)
        self._since_render = QElapsedTimer()  # since the last render started
        self._since_render.start()

        self._build_ui()
        self._wire_panel()
        self._wire_shortcuts()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._make_status_bar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._navigator = NavigatorPanel()
        self._navigator.anchoring_changed.connect(self._on_navigator_changed)
        self._navigator.drag_ended.connect(self._end_pan_run)
        self._navigator.scale_requested.connect(self._scale_overlay)
        body.addWidget(self._navigator)

        self._panel_slot = QWidget()
        slot_layout = QHBoxLayout(self._panel_slot)
        slot_layout.setContentsMargins(0, 0, 0, 0)
        slot_layout.setSpacing(0)
        body.addWidget(self._panel_slot, stretch=1)

        root.addLayout(body, stretch=1)

    def _make_status_bar(self) -> QWidget:
        """Thin bar that just shows the current section filename."""
        return make_view_status_bar(self._panel.make_status_label())

    def _wire_panel(self) -> None:
        self._panel.overlay_panned.connect(self._on_overlay_panned)
        self._panel.overlay_rotated.connect(self._on_overlay_rotated)
        self._panel.overlay_scaled.connect(self._on_overlay_scaled)
        self._panel.overlay_updated.connect(self._on_overlay_updated)
        self._panel.section_loaded.connect(self._on_section_loaded)
        self._panel.atlas_changed.connect(lambda _atlas: self._navigator.set_atlas(_atlas))

    def _wire_shortcuts(self) -> None:
        """Install the Ctrl+Z undo shortcut.

        Window-wide, so it also works after a click in the properties panel. Qt
        only fires a shortcut whose parent is visible, so it is off while another
        view is shown.
        """
        undo = QShortcut(QKeySequence.StandardKey.Undo, self)
        undo.setContext(Qt.ShortcutContext.WindowShortcut)
        undo.activated.connect(self.undo)
        self._undo_shortcut = undo

    # ------------------------------------------------------------------
    # Activation
    # ------------------------------------------------------------------

    def activate(self) -> None:
        """Reparent the shared panel into this view."""
        self._active = True
        require(self._panel_slot.layout()).addWidget(self._panel)
        self._panel.canvas.set_interaction_mode("align")
        self._panel.canvas.clear_control_points()
        # Align view has no overlay post-processing
        self._panel.overlay_post_processor = None
        self._panel.cursor_to_atlas_mapper = None
        self._panel.update_overlay()
        # The save bar's dirty state is refreshed by the window on view entry.
        self.reset_undo()

    def deactivate(self) -> None:
        """Release any state set on the panel."""
        self._end_pan_run()  # no render timer left running for a hidden view
        self._active = False

    # ------------------------------------------------------------------
    # External API used by MainWindow
    # ------------------------------------------------------------------

    def set_interpolation_axis(self, axis: int) -> None:
        """Update the anchoring voxel axis used to compute ``position_mm``."""
        self._interpolation_axis = int(axis)
        self._navigator.set_interpolation_axis(axis)

    # ------------------------------------------------------------------
    # Panel events
    # ------------------------------------------------------------------

    def _on_section_loaded(self, section) -> None:
        # The canvas panel is shared across views and emits section_loaded to
        # every connected view.  Ignore it while another view owns the panel.
        if not self._active:
            return
        self._navigator.set_stretch_enabled(section is not None)
        self.reset_undo()
        if section is None:
            self._navigator.set_anchoring(None)

    def _on_overlay_updated(self, anchoring, _display_w, _display_h) -> None:
        self._navigator.set_anchoring(anchoring)

    # ------------------------------------------------------------------
    # Navigator handler
    # ------------------------------------------------------------------

    def _on_navigator_changed(self, new_anchoring: list[float]) -> None:
        section = self._panel.section
        if section is None:
            return
        if self._navigator.is_dragging:
            # Every mouse move of the drag arrives here: one undo step for all.
            self._continue_drag_run()
        else:
            self._end_pan_run()
            self._push_undo()
        self._apply_edit(new_anchoring)

    def _apply_edit(self, anchoring: list[float]) -> None:
        """Move the plane to ``anchoring`` as an unsaved hand edit.

        The plane moves at once. It is rendered at once too, except during a
        drag, where the render timer limits how often (see ``_DRAG_RENDER_MS``).
        """
        alignment = require(self._panel.section).alignment
        alignment.current_anchoring = anchoring
        if not alignment.is_registered:
            alignment.source = "manual"  # no longer an automatic proposal
        self._sync_position_from_anchoring(anchoring)
        self._set_dirty(True)
        if not self._pan_run_active:
            self._render_edit()
        elif not self._render_timer.isActive():
            self._render_timer.start(max(0, _DRAG_RENDER_MS - self._since_render.elapsed()))

    def _render_edit(self) -> None:
        """Show the current section's plane and tell the window it moved."""
        self._render_timer.stop()
        self._since_render.start()
        self._panel.update_overlay()
        # The end of a drag also arrives here from a section load, Clear edits
        # and Reset, when the panel may hold no section or one without a plane.
        section = self._panel.section
        if section is not None and section.alignment.has_current_anchoring:
            self.anchoring_changed.emit(list(section.alignment.current_anchoring))

    def _continue_drag_run(self) -> None:
        """Start, or keep alive, the canvas drag that makes one undo step.

        The snapshot is taken once, when the run starts. This view is not told
        when a canvas drag is released, so the idle timer ends its run once the
        mouse rests (see :meth:`_end_pan_run`); a navigator drag ends with its
        release, however long the mouse rests in between.
        """
        if not self._pan_run_active:
            self._push_undo()
            self._pan_run_active = True
            # Canvas gestures must move keyboard focus into this view's subtree
            # so the Ctrl+Z shortcut still fires.
            self._panel.canvas.view.setFocus()
            # A drag re-renders the outline every move event; sample it cheaper
            # for the duration of the gesture (restored in _end_pan_run).
            self._panel.set_overlay_fast(True)
        if self._navigator.is_dragging:
            self._pan_coalesce_timer.stop()
        else:
            self._pan_coalesce_timer.start()

    def _sync_position_from_anchoring(self, anchoring: list[float]) -> None:
        section = self._panel.section
        atlas = self._panel.atlas
        if section is None or atlas is None:
            return
        center = anchoring_center(anchoring)
        section.alignment.position_mm = atlas.voxel_to_mm(center[self._interpolation_axis])

    # ------------------------------------------------------------------
    # Overlay pan (space + drag)
    # ------------------------------------------------------------------

    def _on_overlay_panned(self, dx: float, dy: float) -> None:
        section = self._panel.section
        raw = self._panel.raw_image
        if section is None or raw is None:
            return
        anchoring = section.alignment.current_anchoring
        if not section.alignment.has_current_anchoring:
            return
        self._continue_drag_run()
        h_bg, w_bg = raw.shape[:2]
        o = np.array(anchoring[:3])
        u = np.array(anchoring[3:6])
        v = np.array(anchoring[6:9])
        new_o = o - (dx / w_bg) * u - (dy / h_bg) * v
        new_anchoring = new_o.tolist() + anchoring[3:]
        self._apply_edit(new_anchoring)

    # ------------------------------------------------------------------
    # Overlay rotate (handle ring drag)
    # ------------------------------------------------------------------

    def _on_overlay_rotated(self, d_deg: float) -> None:
        section = self._panel.section
        if section is None or self._panel.raw_image is None:
            return
        anchoring = section.alignment.current_anchoring
        if not section.alignment.has_current_anchoring:
            return

        from verso.engine.anchoring import clamp_inplane_rotation, rotate_anchoring

        # In-plane spin about the section centre. A clockwise drag on the ring
        # spins the overlay clockwise (canvas y points down, so a positive
        # screen-space sweep maps straight onto the rotation). Cap it so the
        # overlay never spins more than ±_MAX_INPLANE_DEG from axis-aligned.
        angle_rad = clamp_inplane_rotation(
            anchoring, float(np.radians(d_deg)), self._interpolation_axis, _MAX_INPLANE_DEG
        )
        if angle_rad == 0.0:
            return  # already at the rotation limit — ignore further outward spin

        self._continue_drag_run()

        new_anchoring = rotate_anchoring(anchoring, angle_rad)
        self._apply_edit(new_anchoring)

    # ------------------------------------------------------------------
    # Overlay stretch (handle grip drag)
    # ------------------------------------------------------------------

    def _on_overlay_scaled(self, scale_s: float, scale_t: float) -> None:
        section = self._panel.section
        if section is None or self._panel.raw_image is None:
            return
        anchoring = section.alignment.current_anchoring
        if not section.alignment.has_current_anchoring:
            return
        self._continue_drag_run()

        from verso.engine.anchoring import scale_anchoring

        new_anchoring = scale_anchoring(anchoring, scale_s, scale_t)
        self._apply_edit(new_anchoring)

    # ------------------------------------------------------------------
    # Affine controls
    # ------------------------------------------------------------------

    def _scale_overlay(self, scale_u: float, scale_v: float) -> None:
        section = self._panel.section
        if section is None or self._panel.raw_image is None:
            return
        anchoring = section.alignment.current_anchoring
        if not section.alignment.has_current_anchoring:
            return
        self._end_pan_run()
        self._push_undo()
        from verso.engine.anchoring import scale_anchoring

        new_anchoring = scale_anchoring(anchoring, scale_u, scale_v)
        self._apply_edit(new_anchoring)

    # ------------------------------------------------------------------
    # Draft-view hooks (see BaseCanvasView)
    # ------------------------------------------------------------------

    def _current_section(self) -> Section | None:
        return self._panel.section

    def has_persisted_state(self) -> bool:
        section = self._panel.section
        if section is None:
            return False
        # The saved plane only changes on save/clear, so this reflects the
        # last-saved state even mid-edit.
        return section.alignment.is_registered

    def has_unsaved_proposal(self) -> bool:
        section = self._panel.section
        return section is not None and not section.alignment.is_registered

    def _capture_edit(self) -> Alignment:
        # The whole alignment: an edit also changes where the plane comes from.
        return copy.deepcopy(require(self._panel.section).alignment)

    def _restore(self, snapshot: Alignment) -> None:
        require(self._panel.section).alignment = snapshot
        self._sync_position_from_anchoring(snapshot.current_anchoring)
        self._panel.update_overlay()

    def _commit(self) -> bool:
        """Seed a default plane if untouched, then promote to stored + COMPLETE."""
        section = require(self._panel.section)
        if self._panel.atlas is None:
            return False
        # Saving a section that has no plane yet stores the plane drawn for it.
        if not section.alignment.has_current_anchoring:
            plane = self._panel.plane()
            if plane is None:
                return False
            section.alignment.current_anchoring = plane
            self._sync_position_from_anchoring(plane)
        commit_alignment(section)
        return True

    def _revert_to_saved(self) -> None:
        section = require(self._panel.section)
        saved = self._state.saved_steps
        section.alignment = saved.alignment(section)
        if not self._state.is_dirty(section.id, "warp"):
            # DeepSlice empties the control points of the plane it replaces;
            # they come back with it. (Mirrors what Save records, see
            # AppState.record_view_saved.)
            section.warp = saved.warp(section)
        # A section that was never saved is left without a plane here;
        # _after_revert has the window give it the default proposal again.
        self._sync_position_from_anchoring(section.alignment.current_anchoring)
        self._panel.update_overlay()

    def _wipe(self) -> None:
        """Wipe the alignment (and the slice's warp, which depended on it)."""
        from verso.engine.drafts import reset_alignment

        reset_alignment(require(self._panel.section))

    def _end_edit_gesture(self) -> None:
        self._end_pan_run()

    def _after_undo_restore(self) -> None:
        self.anchoring_changed.emit(list(require(self._panel.section).alignment.current_anchoring))

    def _after_save(self) -> None:
        self.alignments_updated.emit()

    def _after_revert(self) -> None:
        self.alignments_updated.emit()

    def _after_clear(self) -> None:
        self.alignments_updated.emit()

    # ------------------------------------------------------------------
    # Pan-gesture coalescing
    # ------------------------------------------------------------------

    def _end_pan_run(self) -> None:
        """Close the current pan gesture so the next drag starts a fresh undo step."""
        was_active = self._pan_run_active
        self._pan_run_active = False
        self._pan_coalesce_timer.stop()
        self._render_timer.stop()
        if was_active:
            # Restore full display resolution now that the gesture has settled,
            # and show a move the render timer was still holding back.
            self._panel.set_overlay_fast(False)
            if self._active:
                self._render_edit()
