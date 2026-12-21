"""The filmstrip loads its tiles on a worker thread and shows only those of its current list."""

from __future__ import annotations

import threading
import time

import numpy as np

from fakes import make_section
from verso.engine.io import image_io
from verso.gui.widgets import filmstrip as filmstrip_module
from verso.gui.widgets.filmstrip import Filmstrip


def test_the_loader_hands_over_arrays_and_the_strip_makes_the_pixmaps(qtbot, monkeypatch):
    """Qt allows a QPixmap only on the GUI thread; the loader runs on a worker."""
    tile = np.zeros((6, 8, 3), dtype=np.uint8)
    made_on: list[int] = []
    real = filmstrip_module.ndarray_to_pixmap
    monkeypatch.setattr(image_io, "load_filmstrip_thumbnail", lambda _s, _scale: tile)
    monkeypatch.setattr(
        filmstrip_module,
        "ndarray_to_pixmap",
        lambda a: (made_on.append(threading.get_ident()), real(a))[1],
    )
    strip = Filmstrip()
    qtbot.addWidget(strip)
    loaded: list[int] = []
    strip.thumbnail_loaded.connect(loaded.append)

    strip.populate([make_section("a", 0), make_section("b", 1)])
    qtbot.waitUntil(lambda: len(loaded) == 2, timeout=2000)
    strip.shutdown()

    assert set(made_on) == {threading.get_ident()}
    pixmap = strip._buttons[1].thumbnail()
    assert pixmap is not None and (pixmap.width(), pixmap.height()) == (8, 6)


def test_a_second_populate_shows_no_tile_of_the_first_list(qtbot, monkeypatch):
    tile = np.zeros((6, 8, 3), dtype=np.uint8)
    answers = {"tile": tile}
    monkeypatch.setattr(image_io, "load_filmstrip_thumbnail", lambda _s, _scale: answers["tile"])
    strip = Filmstrip()
    qtbot.addWidget(strip)
    strip.populate([make_section("a", 0), make_section("b", 1)])
    time.sleep(0.3)  # loaded; the tiles are queued for this thread, not delivered yet
    answers["tile"] = None  # the images of the next list cannot be read

    strip.populate([make_section("c", 0), make_section("d", 1)])
    qtbot.wait(300)
    strip.shutdown()

    assert [b.thumbnail() for b in strip._buttons] == [None, None]
