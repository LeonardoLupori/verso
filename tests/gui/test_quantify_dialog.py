"""QuantifyDialog offers mid/coarse grouping only where the atlas supports it."""

from __future__ import annotations

from verso.gui.dialogs.quantify_dialog import QuantifyDialog


def test_grouping_is_offered_by_default():
    dlg = QuantifyDialog("intensity", channel_names=["C0"])
    assert dlg._cb_mid.isEnabled() and dlg._cb_coarse.isEnabled()


def test_grouping_is_disabled_with_the_reason():
    dlg = QuantifyDialog("intensity", channel_names=["C0"], grouping_unsupported_reason="why")
    for cb in (dlg._cb_mid, dlg._cb_coarse):
        assert not cb.isEnabled()
        assert cb.toolTip() == "why"
