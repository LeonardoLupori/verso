"""The canvas tells a click from a drag, on real mouse events.

pyqtgraph's scene reports a press and release as a click unless the mouse moved
at least its move distance (5 screen pixels) in between, or was held for half a
second. In the placement modes (Prep, Warp, Annotate) the canvas forwards a
click as ``canvas_clicked`` at the press position, and a drag as
``canvas_drag_started`` (at the press position), ``canvas_dragged`` and
``canvas_drag_ended``, all in image pixels.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt

from verso.gui.widgets.canvas import ImageCanvas

_W, _H = 60, 40  # image size; not square, so a swapped axis shows


def _screen_position(canvas: ImageCanvas, x: float, y: float) -> QPoint:
    """The viewport pixel showing image pixel ``(x, y)``."""
    return canvas.view.mapFromScene(canvas._vb.mapViewToScene(QPointF(x, y)))


def _move(qtbot, viewport, pos: QPoint) -> None:
    """Move the mouse with a button held. pyqtgraph drops a move within 10 ms of the last."""
    qtbot.wait(20)
    qtbot.mouseMove(viewport, pos)


def test_a_click_with_a_small_slip_is_a_click_and_a_longer_move_is_a_drag(qtbot):
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.set_interaction_mode("prep")
    canvas.set_channel_planes([np.zeros((_H, _W), dtype=np.uint8)])
    canvas.resize(400, 300)
    # Shown, so the view is laid out, but not painted on screen.
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    canvas.show()
    qtbot.wait(50)  # let the layout settle before mapping image pixels to the screen
    viewport = canvas.view.viewport()
    seen: list[tuple[str, float, float]] = []
    for name in ("canvas_clicked", "canvas_drag_started", "canvas_dragged", "canvas_drag_ended"):
        getattr(canvas, name).connect(lambda x, y, name=name: seen.append((name, x, y)))
    # One screen pixel in image pixels: how far a mapped position can be off.
    tolerance = canvas._vb.viewPixelSize()[0]
    left = Qt.MouseButton.LeftButton

    # A click whose mouse slips 3 screen pixels before the release.
    press = _screen_position(canvas, 15.0, 10.0)
    qtbot.mousePress(viewport, left, pos=press)
    _move(qtbot, viewport, press + QPoint(3, 0))
    qtbot.mouseRelease(viewport, left, pos=press + QPoint(3, 0))
    assert [name for name, *_ in seen] == ["canvas_clicked"]
    assert seen[0][1:] == pytest.approx((15.0, 10.0), abs=tolerance)  # where it was pressed

    seen.clear()
    # A drag from (15, 10) over (30, 25) to (45, 30).
    qtbot.mousePress(viewport, left, pos=press)
    _move(qtbot, viewport, _screen_position(canvas, 30.0, 25.0))
    end = _screen_position(canvas, 45.0, 30.0)
    _move(qtbot, viewport, end)
    qtbot.mouseRelease(viewport, left, pos=end)
    assert [name for name, *_ in seen] == [
        "canvas_drag_started",
        "canvas_dragged",
        "canvas_drag_ended",
    ]
    assert [xy for _name, *xy in seen] == [
        pytest.approx([15.0, 10.0], abs=tolerance),  # the drag starts where it was pressed
        pytest.approx([45.0, 30.0], abs=tolerance),
        pytest.approx([45.0, 30.0], abs=tolerance),
    ]


def test_an_align_drag_reports_its_release(qtbot):
    """Align ends the undo step of a drag on ``canvas_drag_ended``."""
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.set_interaction_mode("align")
    canvas.set_channel_planes([np.zeros((_H, _W), dtype=np.uint8)])
    canvas.resize(400, 300)
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    canvas.show()
    qtbot.wait(50)
    viewport = canvas.view.viewport()
    seen: list[str] = []
    canvas._vb.overlay_panned.connect(lambda *_a: seen.append("panned"))
    canvas.canvas_drag_ended.connect(lambda *_a: seen.append("ended"))
    left = Qt.MouseButton.LeftButton

    press = _screen_position(canvas, 15.0, 10.0)
    end = _screen_position(canvas, 45.0, 30.0)
    qtbot.mousePress(viewport, left, pos=press)
    _move(qtbot, viewport, _screen_position(canvas, 30.0, 25.0))
    _move(qtbot, viewport, end)
    qtbot.mouseRelease(viewport, left, pos=end)

    assert seen[-1] == "ended"
    assert seen.count("ended") == 1
    assert "panned" in seen
