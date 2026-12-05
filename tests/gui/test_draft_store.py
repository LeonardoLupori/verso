"""Direct unit tests for DraftStore (the single per-(id, step) edit store)."""

from __future__ import annotations

from verso.gui.draft_store import DraftStore


def test_mark_clear_dirty_idempotent_and_emit():
    store = DraftStore()
    events: list[tuple[str, str]] = []
    store.dirty_changed.connect(lambda sid, step: events.append((sid, step)))

    store.mark_dirty("s0", "align")
    store.mark_dirty("s0", "align")  # idempotent
    assert store.is_dirty("s0", "align")
    assert store.any_dirty()
    assert store.dirty_keys() == [("s0", "align")]

    store.clear_dirty("s0", "align")
    store.clear_dirty("s0", "align")  # idempotent
    assert not store.is_dirty("s0", "align")
    assert not store.any_dirty()
    assert events == [("s0", "align"), ("s0", "align")]


def test_working_payload_roundtrip_and_prune():
    store = DraftStore()
    store.set_working("s1", "prep", "mask")
    assert store.has_working("s1", "prep")
    assert store.get_working("s1", "prep") == "mask"

    assert store.pop_working("s1", "prep") == "mask"
    assert not store.has_working("s1", "prep")
    # Popping the only field leaves nothing behind: the entry is pruned.
    assert store._entries == {}


def test_forget_section_drops_all_and_emits_for_dirty():
    store = DraftStore()
    events: list[tuple[str, str]] = []
    store.dirty_changed.connect(lambda sid, step: events.append((sid, step)))

    store.mark_dirty("s0", "align")
    store.mark_dirty("s0", "warp")
    store.set_working("s0", "prep", "mask")  # clean entry, no emit
    store.mark_dirty("s2", "align")  # different section, untouched
    events.clear()

    store.forget_section("s0")

    assert not store.is_dirty("s0", "align")
    assert not store.is_dirty("s0", "warp")
    assert not store.has_working("s0", "prep")
    assert store.is_dirty("s2", "align")  # other sections untouched
    # Only the two dirty steps of s0 re-emit; the clean prep entry does not.
    assert sorted(events) == [("s0", "align"), ("s0", "warp")]


def test_clear_all_wipes_without_emitting():
    store = DraftStore()
    events: list[tuple[str, str]] = []
    store.dirty_changed.connect(lambda sid, step: events.append((sid, step)))
    store.mark_dirty("s0", "align")
    store.set_working("s1", "prep", "mask")
    events.clear()

    store.clear_all()
    assert not store.any_dirty()
    assert not store.has_working("s1", "prep")
    assert events == []
