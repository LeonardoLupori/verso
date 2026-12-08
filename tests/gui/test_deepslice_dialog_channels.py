"""The DeepSlice dialog states which channels the run will actually use.

``ChannelSpec.visible`` is a real input to the predicted alignment (VERSO stages
the max of the visible planes as greyscale), so the dialog has to say so rather
than leaving it as engine trivia. Colour and brightness are display-only and are
deliberately absent from the summary.
"""

from __future__ import annotations

from pathlib import Path

from verso.engine.model.project import ChannelSpec, Section
from verso.gui.dialogs.bad_sections import BadSectionsDialog, _channel_hint_text


def test_hint_lists_only_visible_channels():
    channels = [
        ChannelSpec(name="DAPI"),
        ChannelSpec(name="GFP", visible=False),
        ChannelSpec(name="Cy5"),
    ]

    text = _channel_hint_text(channels)

    assert "DAPI" in text
    assert "Cy5" in text
    assert "GFP" not in text


def test_hint_uses_singular_wording_for_one_visible_channel():
    text = _channel_hint_text([ChannelSpec(name="DAPI"), ChannelSpec(name="GFP", visible=False)])

    assert "visible channel:" in text
    assert "DAPI" in text


def test_hint_flags_the_all_hidden_fallback():
    """All-hidden falls back to every plane, so the dialog must not imply otherwise."""
    text = _channel_hint_text([ChannelSpec(name=n, visible=False) for n in ("DAPI", "GFP")])

    assert "No channels are visible" in text
    assert "all channels will be used" in text


def test_hint_handles_a_project_without_channel_specs():
    assert "All channels" in _channel_hint_text([])


# ---------------------------------------------------------------------------
# What the dialog hands to the DeepSlice run
# ---------------------------------------------------------------------------


def _three_sections(tmp_path: Path) -> list[Section]:
    return [Section(f"s{i:03d}", i, str(tmp_path / f"s{i:03d}.png"), "") for i in (1, 2, 3)]


def test_bad_section_ids_are_the_ticked_sections(qtbot, tmp_path: Path):
    dlg = BadSectionsDialog(_three_sections(tmp_path))
    qtbot.addWidget(dlg)
    assert dlg.bad_section_ids() == []

    dlg._checkboxes[2][1].setChecked(True)
    dlg._checkboxes[0][1].setChecked(True)

    assert dlg.bad_section_ids() == ["s001", "s003"]  # section order, not tick order


def test_reverse_order_is_asked_for_by_ticking_anterior_to_posterior(qtbot, tmp_path: Path):
    """The box reads "anterior → posterior": unticked is VERSO's default direction.

    It starts as the last run left it.
    """
    dlg = BadSectionsDialog(_three_sections(tmp_path))
    qtbot.addWidget(dlg)
    assert "anterior → posterior" in dlg._reverse_cb.text()
    assert dlg.reverse_section_order() is False

    dlg._reverse_cb.setChecked(True)

    assert dlg.reverse_section_order() is True
    after_a_reversed_run = BadSectionsDialog(_three_sections(tmp_path), reverse_order=True)
    qtbot.addWidget(after_a_reversed_run)
    assert after_a_reversed_run.reverse_section_order() is True
