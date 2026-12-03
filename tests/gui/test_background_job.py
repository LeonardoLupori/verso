"""BackgroundJob runs a worker on its own thread behind a progress dialog."""

from __future__ import annotations

import threading

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from verso.gui.jobs import BackgroundJob


class _Worker(QObject):
    """Waits for ``gate`` (when given), then raises or emits ``done``."""

    done = pyqtSignal(object)

    def __init__(self, gate: threading.Event | None = None, *, raises: bool = False) -> None:
        super().__init__()
        self._gate = gate
        self._raises = raises

    def run(self) -> None:
        if self._gate is not None:
            self._gate.wait(10)
        if self._raises:
            raise RuntimeError("worker failed")
        self.done.emit("result")


@pytest.fixture
def run_job(qtbot):
    """Start a job on a parent widget: ``run_job(worker) -> (job, calls)``.

    ``calls`` records ``("done", result)`` and ``("finished",)``. Every job's
    thread is stopped at teardown, so a failing test can't leave one running
    when its parent is deleted (which would abort the whole session).
    """
    parent = QWidget()  # a strong reference: qtbot.addWidget keeps only a weak one
    qtbot.addWidget(parent)
    started: list[tuple[BackgroundJob, threading.Event | None]] = []

    def start(worker: _Worker, **kwargs) -> tuple[BackgroundJob, list[tuple]]:
        calls: list[tuple] = []
        job = BackgroundJob(parent, worker, title="Job", message="Working…", **kwargs)
        job.start(
            lambda result: calls.append(("done", result)), lambda: calls.append(("finished",))
        )
        started.append((job, worker._gate))
        return job, calls

    yield start
    for job, gate in started:
        if gate is not None:
            gate.set()
        job._thread.quit()
        assert job._thread.wait(5000), "a job's thread did not stop"


def test_the_thread_ends_without_the_ui_thread_and_done_still_arrives(qtbot, run_job):
    worker = _Worker()
    job, calls = run_job(worker)

    assert job._thread.wait(5000)  # ends on its own, before the UI thread runs anything
    assert sip.isdeleted(worker)  # the worker's Qt object is gone before on_done runs
    qtbot.waitUntil(lambda: ("finished",) in calls)

    assert calls == [("done", "result"), ("finished",)]


def test_the_thread_ends_when_the_worker_raises(qtbot, run_job):
    with qtbot.captureExceptions() as exceptions:
        job, calls = run_job(_Worker(raises=True))
        qtbot.waitUntil(lambda: ("finished",) in calls)

    assert calls == [("finished",)]
    assert not job.is_running()
    assert len(exceptions) == 1


# ----------------------------------------------------------------------
# The dialog blocks the window until the job ends
# ----------------------------------------------------------------------


def test_a_running_job_blocks_the_window(run_job):
    job, _calls = run_job(_Worker(threading.Event()))

    assert job._progress.isVisible()
    assert QApplication.activeModalWidget() is job._progress


@pytest.mark.parametrize("dismiss", ["escape", "close button"])
def test_a_running_jobs_dialog_cannot_be_dismissed(qtbot, run_job, dismiss):
    gate = threading.Event()
    job, calls = run_job(_Worker(gate))
    dialog = job._progress

    if dismiss == "escape":
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    else:
        dialog.windowHandle().close()

    assert dialog.isVisible()
    assert QApplication.activeModalWidget() is dialog
    gate.set()
    qtbot.waitUntil(lambda: ("finished",) in calls)
    assert QApplication.activeModalWidget() is None


def test_quitting_is_refused_while_a_job_runs(run_job):
    job, _calls = run_job(_Worker(threading.Event()))
    window = job._progress.parentWidget()
    window.show()

    QApplication.closeAllWindows()

    assert window.isVisible()
    assert job._progress.isVisible()


def test_a_silent_job_shows_no_dialog(qtbot, run_job):
    job, calls = run_job(_Worker(), silent=True)

    assert job._progress is None
    assert QApplication.activeModalWidget() is None
    qtbot.waitUntil(lambda: ("finished",) in calls)
