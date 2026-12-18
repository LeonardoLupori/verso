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
