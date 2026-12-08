"""warn_if_missing_dimensions: guards atlas-registration ops on corrupt projects."""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QMessageBox, QWidget

from fakes import make_section
from verso.engine.model.project import Section
from verso.gui.utils import warn_if_missing_dimensions


def _section(sid: str, idx: int, wh: tuple[int, int]) -> Section:
    return make_section(sid, idx, work=wh)


@pytest.fixture
def parent(qtbot) -> QWidget:
    widget = QWidget()
    qtbot.addWidget(widget)
    return widget


def test_returns_true_and_shows_no_dialog_when_all_dimensions_present(monkeypatch, parent):
    calls: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: calls.append(a))

    sections = [_section("s001", 1, (100, 80)), _section("s002", 2, (100, 80))]
    assert warn_if_missing_dimensions(parent, sections) is True
    assert calls == []


def test_returns_false_and_names_offending_slice_and_attribute(monkeypatch, parent):
    shown: dict[str, str] = {}

    def fake_critical(_parent, title, text):
        shown["title"] = title
        shown["text"] = text

    monkeypatch.setattr(QMessageBox, "critical", fake_critical)

    sections = [_section("s001", 1, (100, 80)), _section("s017", 17, (100, 0))]
    assert warn_if_missing_dimensions(parent, sections) is False
    assert shown["title"] == "Project may be corrupt"
    # Points at the specific slice and the missing attribute.
    assert "slice 17" in shown["text"]
    assert "id s017" in shown["text"]
    assert "resolution_thumbnail_wh" in shown["text"]
    # The healthy section is not listed.
    assert "id s001" not in shown["text"]


def test_a_long_list_is_cut_after_eight_sections(monkeypatch, parent):
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: shown.append(text))

    sections = [_section(f"s{i:03d}", i, (0, 0)) for i in range(1, 11)]
    assert warn_if_missing_dimensions(parent, sections) is False

    (text,) = shown
    assert "id s008" in text
    assert "id s009" not in text
    assert "and 2 more" in text
