"""Ctrl+Z reaches the Align and Warp views wherever the keyboard focus is."""

from __future__ import annotations

import pytest
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from verso.gui import menus


def _press_undo_from_the_save_bar(window, page) -> None:
    """Press Ctrl+Z with the focus on a button of the properties panel."""
    button = page.save_bar._save_btn
    button.setEnabled(True)
    button.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is button
    QTest.keySequence(button, QKeySequence(QKeySequence.StandardKey.Undo))


@pytest.mark.parametrize(
    ("mode", "view_name", "other_name"),
    [(menus.VIEW_ALIGN, "_align", "_warp"), (menus.VIEW_WARP, "_warp", "_align")],
)
def test_undo_works_with_the_focus_in_the_properties_panel(
    main_window, mode, view_name, other_name
):
    """Clicking a panel button (e.g. Auto-generate) used to leave Ctrl+Z dead."""
    main_window.show()
    main_window.activateWindow()
    QTest.qWaitForWindowActive(main_window, 2000)
    main_window._switch_view(mode)
    fired = {"shown": 0, "hidden": 0}
    shown = getattr(main_window, view_name)._undo_shortcut
    hidden = getattr(main_window, other_name)._undo_shortcut
    shown.activated.connect(lambda: fired.__setitem__("shown", fired["shown"] + 1))
    hidden.activated.connect(lambda: fired.__setitem__("hidden", fired["hidden"] + 1))
    page = main_window._props.align if mode == menus.VIEW_ALIGN else main_window._props.warp

    _press_undo_from_the_save_bar(main_window, page)

    assert fired == {"shown": 1, "hidden": 0}
