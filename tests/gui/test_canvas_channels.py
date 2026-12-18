"""ImageCanvas channel items."""

from __future__ import annotations

import numpy as np

from verso.gui.widgets.canvas import ImageCanvas


def test_channel_items_do_not_auto_downsample(qtbot):
    # pyqtgraph's auto-downsample re-averages the whole plane on every image or
    # lookup-table change once the view is zoomed out below half size.
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)

    canvas.set_channel_planes([np.zeros((8, 10), dtype=np.uint8)] * 2)

    assert len(canvas._channel_items) == 2
    assert not any(item.autoDownsample for item in canvas._channel_items)


def test_overlay_is_drawn_with_the_values_it_was_given(qtbot):
    # No value is 0 or 255, so pyqtgraph's auto-levels would stretch them.
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    rgba = np.full((6, 8, 4), 100, dtype=np.uint8)
    rgba[2:4, 2:5] = (25, 60, 200, 220)

    canvas.set_overlay(rgba, 8, 6)

    assert canvas.overlay_item.levels is None
    canvas.overlay_item.render()
    drawn = canvas.overlay_item.qimage
    pixel = drawn.pixelColor(3, 2)
    assert (pixel.red(), pixel.green(), pixel.blue(), pixel.alpha()) == (25, 60, 200, 220)
