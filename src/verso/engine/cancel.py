"""Stopping long engine calls early.

A long engine call (DeepSlice, automatic control points, quantification) takes
``should_cancel``: a callable it checks between sections, and while it waits on
a child process. When it returns True the call stops and raises
:class:`Cancelled`; the caller decides what that means for the user.
(``generate_working_copies`` uses the same callback type to *skip* the
remaining thumbnails instead; it raises nothing.)
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
from collections.abc import Callable, Iterator

CancelCallback = Callable[[], bool]

# How often a watchdog asks ``should_cancel`` while a child process runs.
_POLL_SECONDS = 0.2


class Cancelled(Exception):
    """A long engine call stopped because its ``should_cancel`` callback asked it to."""


def check_cancelled(should_cancel: CancelCallback | None) -> None:
    """Raise :class:`Cancelled` if ``should_cancel`` asks to stop.

    Args:
        should_cancel: The caller's cancel callback, or None (never cancels).

    Raises:
        Cancelled: If ``should_cancel()`` returns True.
    """
    if should_cancel is not None and should_cancel():
        raise Cancelled


@contextlib.contextmanager
def kill_on_cancel(proc: subprocess.Popen, should_cancel: CancelCallback | None) -> Iterator[None]:
    """Kill ``proc`` as soon as ``should_cancel`` asks to stop, while the block runs.

    A watchdog thread asks ``should_cancel`` every 0.2 s, so code blocked on the
    child (reading its output, waiting for it) returns once the child is killed.
    The watchdog holds only ``proc`` and is joined when the block exits, so it
    can never kill a child that is reused afterwards. The block itself must
    still call :func:`check_cancelled` to tell a cancel from the child failing.

    Args:
        proc: The child process to watch.
        should_cancel: The caller's cancel callback, or None (no watchdog).
    """
    if should_cancel is None:
        yield
        return
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(_POLL_SECONDS):
            if should_cancel():
                with contextlib.suppress(OSError):
                    proc.kill()
                return

    watchdog = threading.Thread(target=watch, name="kill-on-cancel", daemon=True)
    watchdog.start()
    try:
        yield
    finally:
        stop.set()
        watchdog.join()
