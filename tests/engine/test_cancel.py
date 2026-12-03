"""Stopping long engine calls: check_cancelled and kill_on_cancel."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from verso.engine.cancel import Cancelled, check_cancelled, kill_on_cancel


def test_check_cancelled_raises_only_when_asked():
    check_cancelled(None)
    check_cancelled(lambda: False)
    with pytest.raises(Cancelled):
        check_cancelled(lambda: True)


@pytest.fixture
def sleeper():
    """A child process that would sleep for a minute; killed at teardown."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield proc
    proc.kill()
    proc.wait()


def test_kill_on_cancel_kills_the_child_when_asked(sleeper):
    start = time.monotonic()

    with kill_on_cancel(sleeper, lambda: time.monotonic() - start > 0.3):
        sleeper.wait(30)

    assert sleeper.poll() is not None
    assert time.monotonic() - start < 30


def test_kill_on_cancel_starts_no_watchdog_without_a_callback(sleeper):
    before = threading.active_count()

    with kill_on_cancel(sleeper, None):
        assert threading.active_count() == before

    assert sleeper.poll() is None


def test_kill_on_cancel_stops_its_watchdog_when_the_block_raises(sleeper):
    before = threading.active_count()

    with pytest.raises(RuntimeError), kill_on_cancel(sleeper, lambda: False):
        raise RuntimeError("inside the block")

    assert threading.active_count() == before  # joined, so it can't kill later
    assert sleeper.poll() is None
