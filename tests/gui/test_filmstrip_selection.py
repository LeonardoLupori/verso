"""The filmstrip marks one tile as selected and restyles only the tiles that change."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QThread

from fakes import make_section
from verso.gui.widgets import filmstrip
from verso.gui.widgets.filmstrip import Filmstrip, _ThumbButton


class _NeverStartedThread(QThread):
    """Stands in for the thumbnail loader's thread: these tests drive it by hand."""

    def start(self, *_args) -> None:
        pass


@pytest.fixture(autouse=True)
def _no_loader_thread(monkeypatch):
    monkeypatch.setattr(filmstrip, "QThread", _NeverStartedThread)


def _strip(qtbot, n: int) -> Filmstrip:
    strip = Filmstrip()
    qtbot.addWidget(strip)
    strip.populate([make_section(f"s{i}", i, original_path=f"s{i}.png") for i in range(n)])
    return strip


def _selected(strip: Filmstrip) -> list[int]:
    return [i for i, btn in enumerate(strip._buttons) if btn._selected]


def test_exactly_the_current_tile_is_selected(qtbot):
    strip = _strip(qtbot, 6)
    assert _selected(strip) == [0]

    strip.set_current(3)
    assert _selected(strip) == [3]
    strip.set_current(5)
    assert _selected(strip) == [5]
    strip.set_current(9)  # no such tile
    assert _selected(strip) == []
    strip.set_current(1)
    assert _selected(strip) == [1]


def test_a_rebuilt_strip_selects_the_current_tile(qtbot):
    strip = _strip(qtbot, 6)
    strip.set_current(4)

    strip.populate([make_section(f"t{i}", i, original_path=f"t{i}.png") for i in range(5)])

    assert _selected(strip) == [4]


def test_changing_section_restyles_only_the_two_tiles_that_change(qtbot, monkeypatch):
    strip = _strip(qtbot, 50)
    strip.set_current(10)
    restyled: list[int] = []
    original = _ThumbButton._apply_border

    def counting(btn: _ThumbButton) -> None:
        restyled.append(btn._index)
        original(btn)

    monkeypatch.setattr(_ThumbButton, "_apply_border", counting)
    strip.set_current(20)

    assert sorted(restyled) == [10, 20]
