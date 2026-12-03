"""AppState loads one atlas at a time in the background and never blocks the UI (#66).

An atlas that is already loaded is kept rather than loaded again.
"""

from __future__ import annotations

import threading
import time

import pytest

from verso.gui.state import AppState


class _Loads:
    """Fake ``AtlasVolume``: each load blocks until the test releases its name."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.release: dict[str, threading.Event] = {}
        self.fail: set[str] = set()
        self.running = 0
        self.most_running = 0
        self._lock = threading.Lock()
        loads = self

        class FakeAtlasVolume:
            def __init__(self, name: str) -> None:
                assert threading.current_thread() is not threading.main_thread()
                with loads._lock:
                    loads.started.append(name)
                    loads.running += 1
                    loads.most_running = max(loads.most_running, loads.running)
                try:
                    assert loads.event(name).wait(10), f"{name} never released"
                    if name in loads.fail:
                        raise OSError(f"{name}: offline")
                    self.atlas_name = name
                finally:
                    with loads._lock:
                        loads.running -= 1

        self.cls = FakeAtlasVolume

    def event(self, name: str) -> threading.Event:
        with self._lock:
            return self.release.setdefault(name, threading.Event())


@pytest.fixture
def loads(monkeypatch) -> _Loads:
    loads = _Loads()
    monkeypatch.setattr("verso.engine.atlas.AtlasVolume", loads.cls)
    return loads


@pytest.fixture
def state(loads):
    """An AppState recording its atlas signals in ``state.seen``."""
    state = AppState()
    seen: list[str] = []
    state.atlas_loading.connect(lambda name: seen.append(f"loading {name}"))
    state.atlas_changed.connect(lambda: seen.append(f"ready {state.atlas.atlas_name}"))
    state.atlas_error.connect(lambda message: seen.append(f"error {message}"))
    state.seen = seen
    yield state
    for event in list(loads.release.values()):  # never leave a load blocked
        event.set()
    state.shutdown()


def test_a_newer_request_waits_and_the_stale_result_is_dropped(qtbot, state, loads):
    loads.fail.add("X")
    state.load_atlas("X")
    qtbot.waitUntil(lambda: loads.started == ["X"])

    state.load_atlas("Y")  # returns at once even though X is still downloading
    assert state.is_loading_atlas
    assert loads.started == ["X"]  # Y waits: one load at a time

    loads.event("X").set()  # X fails, but nobody wants it any more
    qtbot.waitUntil(lambda: loads.started == ["X", "Y"])
    loads.event("Y").set()
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    assert state.seen == ["loading X", "loading Y", "ready Y"]
    assert loads.most_running == 1


def test_asking_again_for_the_atlas_being_loaded_reuses_that_load(qtbot, state, loads):
    state.load_atlas("X")
    qtbot.waitUntil(lambda: loads.started == ["X"])
    state.load_atlas("Y")
    state.load_atlas("X")  # e.g. the project was reopened before X finished

    loads.event("X").set()
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    assert loads.started == ["X"]
    assert state.seen[-1] == "ready X"


def test_shutdown_waits_for_the_running_load_and_starts_no_other(qtbot, state, loads):
    state.load_atlas("X")
    qtbot.waitUntil(lambda: loads.started == ["X"])
    state.load_atlas("Y")

    threading.Timer(0.2, loads.event("X").set).start()
    state.shutdown()  # blocks until X's load has finished
    assert loads.running == 0

    qtbot.wait(100)  # the queued finished slot runs and must not start Y
    assert loads.started == ["X"]
    assert not state.is_loading_atlas


def test_a_failed_load_of_the_wanted_atlas_is_reported(qtbot, state, loads):
    loads.fail.add("X")
    loads.event("X").set()
    state.load_atlas("X")
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    assert state.seen == ["loading X", "error X: offline"]
    assert state.atlas is None


def test_asking_for_the_loaded_atlas_keeps_it(qtbot, state, loads):
    loads.event("X").set()
    state.load_atlas("X")
    qtbot.waitUntil(lambda: not state.is_loading_atlas)
    atlas = state.atlas

    state.load_atlas("X")  # e.g. Discard reloads the project

    assert state.atlas is atlas
    assert not state.is_loading_atlas
    assert loads.started == ["X"]
    assert state.seen == ["loading X", "ready X", "ready X"]


def test_asking_for_another_atlas_drops_the_loaded_one(qtbot, state, loads):
    loads.event("X").set()
    loads.event("Y").set()
    state.load_atlas("X")
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    state.load_atlas("Y")
    assert state.atlas is None  # nothing uses X while Y loads
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    assert loads.started == ["X", "Y"]
    assert state.seen == ["loading X", "ready X", "loading Y", "ready Y"]


def test_a_failed_load_is_retried_when_asked_again(qtbot, state, loads):
    loads.fail.add("X")
    loads.event("X").set()
    state.load_atlas("X")
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    loads.fail.discard("X")
    state.load_atlas("X")  # "reopen the project to try again"
    qtbot.waitUntil(lambda: not state.is_loading_atlas)

    assert loads.started == ["X", "X"]
    assert state.seen == ["loading X", "error X: offline", "loading X", "ready X"]


def test_a_request_made_while_the_finished_load_is_being_handed_over_is_kept(qtbot, state, loads):
    # Reopening project A (atlas X) after switching to B (atlas Y), at the moment
    # X's thread has stopped but its finished slot hasn't run yet.
    state.load_atlas("X")
    qtbot.waitUntil(lambda: loads.started == ["X"])
    state.load_atlas("Y")
    loads.event("X").set()
    deadline = time.monotonic() + 10
    while not state._atlas_loader.isFinished():  # no Qt events: the slot stays queued
        assert time.monotonic() < deadline
        time.sleep(0.01)
    state.load_atlas("X")

    qtbot.waitUntil(lambda: not state.is_loading_atlas)
    assert state.seen[-1] == "ready X"
    assert loads.started == ["X"]
