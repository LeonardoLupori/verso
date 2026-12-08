"""BackgroundJob runs a worker on its own thread behind a progress dialog."""

from __future__ import annotations

import gc
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from verso.engine.cancel import Cancelled, check_cancelled
from verso.gui.jobs import (
    AutoCPWorker,
    BackgroundJob,
    BatchMaskWorker,
    CancellableWorker,
    DeepSliceWorker,
    FunctionWorker,
)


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


class _StoppableWorker(CancellableWorker):
    """Works until cancelled; then, still stopping, waits for ``_gate`` to return.

    With ``emit_first`` (``"done"`` or ``"error"``), it sends that signal before
    it starts waiting instead.
    """

    done = pyqtSignal(object)
    error = pyqtSignal(object)

    def __init__(self, gate: threading.Event, *, emit_first: str = "") -> None:
        super().__init__()
        self._gate = gate
        self._emit_first = emit_first
        self.sent = threading.Event()

    def run(self) -> None:
        if self._emit_first:
            getattr(self, self._emit_first).emit("result")
            self.sent.set()
        else:
            while not self.should_cancel():
                time.sleep(0.01)
        self._gate.wait(10)


class _ReportingWorker(QObject):
    """Sends ``progress`` (when given) and then ``error`` or ``done``, then waits for ``gate``."""

    done = pyqtSignal(object)
    error = pyqtSignal(object)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self, gate: threading.Event, *, progress: tuple | None = None, fails: bool = False
    ) -> None:
        super().__init__()
        self._gate = gate
        self._progress = progress
        self._fails = fails
        self.returned = False

    def run(self) -> None:
        if self._progress is not None:
            self.progress.emit(*self._progress)
        self._gate.wait(10)
        if self._fails:
            self.error.emit("it broke")
        else:
            self.done.emit("result")
        self.returned = True


@pytest.fixture(scope="module", autouse=True)
def _collect_qt_garbage():
    """Collect this module's leftover Qt wrappers before the next module runs.

    Its tests leave Qt wrappers in reference cycles. Left for later, they made
    PyQt fail to convert a later window's QPlatformSurfaceEvent for VERSO's
    app-wide Python event filter (key_state): a TypeError inside an unrelated
    test's ``show()``, in about half of the full-suite runs. One collection
    here prevents it; the exact object involved was not identified.
    """
    yield
    gc.collect()


@pytest.fixture
def run_job(qtbot):
    """Start a job on a parent widget: ``run_job(worker) -> (job, calls)``.

    ``calls`` records ``("done", result)``, ``("error", error)`` and
    ``("finished",)``. At teardown every job is stopped and its finish handlers
    run (dialog closed, ``on_finished`` called) before the parent is deleted,
    so nothing of one test is left to happen during the next: a job thread
    outliving its parent aborts the session, and a dialog torn down later
    breaks an unrelated test. (Not ``qtbot.addWidget``: pytest-qt would delete
    the parent, and with it the dialog, before this teardown runs.)
    """
    parent = QWidget()
    started: list[tuple[QObject, list[tuple]]] = []

    def start(worker: QObject, **kwargs) -> tuple[BackgroundJob, list[tuple]]:
        calls: list[tuple] = []
        job = BackgroundJob(parent, worker, title="Job", message="Working…", **kwargs)
        job.start(
            lambda result: calls.append(("done", result)),
            lambda: calls.append(("finished",)),
            lambda error: calls.append(("error", error)),
        )
        started.append((worker, calls))
        return job, calls

    yield start
    for worker, _calls in started:  # release every job first, then wait for each
        if isinstance(worker, CancellableWorker):
            worker.cancel()
        if worker._gate is not None:
            worker._gate.set()
    try:
        for _worker, calls in started:
            qtbot.waitUntil(lambda calls=calls: ("finished",) in calls, timeout=5000)
    finally:
        sip.delete(parent)  # now, on the UI thread, with its finished dialogs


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


def test_a_workers_error_reaches_on_error_and_not_on_done(qtbot, run_job):
    gate = threading.Event()
    gate.set()
    _job, calls = run_job(_ReportingWorker(gate, fails=True))

    qtbot.waitUntil(lambda: ("finished",) in calls)

    assert calls == [("error", "it broke"), ("finished",)]


def test_a_workers_progress_drives_the_dialog(qtbot, run_job):
    job, _calls = run_job(_ReportingWorker(threading.Event(), progress=(1, 3, "b.tif")))
    dialog = job._progress
    assert dialog.maximum() == 0  # a busy bar until the worker says how much there is

    qtbot.waitUntil(lambda: dialog.maximum() == 3)

    assert dialog.value() == 1
    assert dialog.labelText() == "Working…\nb.tif"
    assert dialog.isVisible()


def test_progress_dialog_labels_a_step_of_unknown_length(qtbot):
    parent = QWidget()
    qtbot.addWidget(parent)
    job = BackgroundJob(parent, FunctionWorker(lambda _progress, _should_cancel: None))
    dialog = job._progress
    assert dialog is not None

    job._on_progress(0, 0, "Reading the atlas metadata…")
    assert dialog.maximum() == 0  # busy bar
    assert dialog.labelText() == "Reading the atlas metadata…"

    job._on_progress(0, 1, "Generating thumbnails…\na.tif")  # one item, no message
    assert dialog.maximum() == 1
    assert dialog.labelText() == "Generating thumbnails…\na.tif"
    job._teardown()


def test_stop_waits_for_the_worker_to_return(qtbot, run_job):
    gate = threading.Event()
    worker = _ReportingWorker(gate)
    job, calls = run_job(worker, silent=True)
    # stop() blocks this thread, so the worker is released from another one.
    release = threading.Timer(0.05, gate.set)
    release.start()

    job.stop()

    assert worker.returned
    assert not job.is_running()
    release.join()
    qtbot.waitUntil(lambda: ("finished",) in calls)
    assert calls == [("done", "result"), ("finished",)]


# ----------------------------------------------------------------------
# The dialog blocks the window until the job ends
# ----------------------------------------------------------------------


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


@pytest.mark.parametrize("cancellable", [False, True])
def test_quitting_is_refused_while_a_job_runs(run_job, cancellable):
    """A cancellable job is asked to stop as well."""
    worker = _StoppableWorker(threading.Event())
    job, _calls = run_job(worker, cancellable=cancellable)
    window = job._progress.parentWidget()
    window.show()

    QApplication.closeAllWindows()

    assert window.isVisible()
    assert job._progress.isVisible()
    assert worker.should_cancel() is cancellable


def test_a_silent_job_shows_no_dialog(qtbot, run_job):
    job, calls = run_job(_Worker(), silent=True)

    assert job._progress is None
    assert QApplication.activeModalWidget() is None
    qtbot.waitUntil(lambda: ("finished",) in calls)


# ----------------------------------------------------------------------
# Cancelling a job
# ----------------------------------------------------------------------


def _press(dialog, how: str) -> None:
    if how == "Cancel":
        QTest.mouseClick(dialog.findChild(QPushButton), Qt.MouseButton.LeftButton)
    elif how == "Esc":
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    else:
        dialog.windowHandle().close()


@pytest.mark.parametrize("how", ["Cancel", "Esc", "close button"])
def test_cancel_stops_the_job(qtbot, run_job, how):
    gate = threading.Event()
    worker = _StoppableWorker(gate)
    job, calls = run_job(worker, cancellable=True)
    dialog = job._progress

    _press(dialog, how)

    assert worker.should_cancel()
    assert dialog.labelText() == "Stopping…"
    assert not dialog.findChild(QPushButton).isEnabled()
    qtbot.wait(100)  # the worker is still stopping: the window stays blocked
    assert dialog.isVisible()
    assert QApplication.activeModalWidget() is dialog
    gate.set()
    qtbot.waitUntil(lambda: ("finished",) in calls)
    assert QApplication.activeModalWidget() is None


@pytest.mark.parametrize("signal", ["done", "error"])
def test_a_result_sent_just_before_cancel_is_dropped(qtbot, run_job, signal):
    gate = threading.Event()
    worker = _StoppableWorker(gate, emit_first=signal)
    job, calls = run_job(worker, cancellable=True)

    assert worker.sent.wait(5)  # no event pumping: the result is still queued
    job.cancel()
    gate.set()
    qtbot.waitUntil(lambda: ("finished",) in calls)

    assert calls == [("finished",)]


def test_progress_after_cancel_keeps_saying_stopping(run_job):
    job, _calls = run_job(_StoppableWorker(threading.Event()), cancellable=True)

    job.cancel()
    job._on_progress(1, 3, "b.tif")

    assert job._progress.labelText() == "Stopping…"


def test_return_does_not_cancel(run_job):
    worker = _StoppableWorker(threading.Event())
    job, _calls = run_job(worker, cancellable=True)

    QTest.keyClick(job._progress, Qt.Key.Key_Return)

    assert not worker.should_cancel()


def test_only_a_cancellable_worker_can_be_cancelled():
    with pytest.raises(TypeError):
        BackgroundJob(None, _Worker(), cancellable=True)  # refused before any widget is made


def test_a_job_that_cannot_be_cancelled_offers_no_cancel(run_job):
    job, _calls = run_job(_Worker(threading.Event()))

    assert job._progress.findChild(QPushButton) is None


# ----------------------------------------------------------------------
# Workers stop quietly when cancelled
# ----------------------------------------------------------------------


def _emissions(worker: QObject) -> list[str]:
    """Record every signal the worker sends while ``run`` is called directly."""
    sent: list[str] = []
    for name in ("done", "error"):
        signal = getattr(worker, name, None)
        if signal is not None:
            signal.connect(lambda *_args, name=name: sent.append(name))
    return sent


def test_batch_masks_stop_at_the_next_section(monkeypatch):
    from verso.engine import preprocessing
    from verso.engine.io import image_io

    sections = [SimpleNamespace(id=f"s{i}", original_path=f"s{i}.tif") for i in (1, 2)]
    worker = BatchMaskWorker(sections, 1.0)

    def ensure_working_copy(_section, _scale):
        worker.cancel()  # the user cancels while the first section is detected
        return np.zeros((4, 4, 1))

    monkeypatch.setattr(image_io, "ensure_working_copy", ensure_working_copy)
    monkeypatch.setattr(preprocessing, "detect_foreground", lambda image: image[..., 0] > 0)
    sent = _emissions(worker)

    worker.run()

    assert list(worker.results) == ["s1"]
    assert sent == []


def test_function_worker_hands_over_cancel_and_ends_quietly():
    worker = FunctionWorker(lambda _progress, should_cancel: check_cancelled(should_cancel))
    sent = _emissions(worker)

    worker.cancel()
    worker.run()

    assert sent == []


def test_deepslice_worker_ends_quietly_when_cancelled(monkeypatch):
    from verso.engine import deepslice

    def run_deepslice_suggestions(_project, _options, *, should_cancel):
        assert should_cancel()
        raise Cancelled

    monkeypatch.setattr(deepslice, "run_deepslice_suggestions", run_deepslice_suggestions)
    worker = DeepSliceWorker(SimpleNamespace())
    sent = _emissions(worker)

    worker.cancel()
    worker.run()

    assert sent == []


def test_auto_cp_worker_passes_its_settings_to_both_registration_steps(monkeypatch):
    from verso.engine import elastix
    from verso.engine.model.elastix import ElastixParams

    section = SimpleNamespace(id="s1", original_path="s1.tif")
    atlas = SimpleNamespace(shape=(8, 6, 10), resolution_um=10.0)
    params = ElastixParams(similarity="labels")
    masks = {"s1": np.ones((2, 2), dtype=bool)}
    prepared: dict = {}
    generated: dict = {}

    def prepare_registration_inputs(sections, atlas, working_scale, **kwargs):
        prepared.update(kwargs, sections=sections, atlas=atlas, working_scale=working_scale)
        return [{"id": "s1"}], ["s0.tif: no readable image"]

    class Elastix:
        def generate(self, inputs, atlas_shape, atlas_resolution_um, params, **kwargs):
            generated.update(
                kwargs,
                inputs=inputs,
                atlas_shape=atlas_shape,
                atlas_resolution_um=atlas_resolution_um,
                params=params,
            )
            return {"s1": "the result"}, ["s1.tif: failed"]

    monkeypatch.setattr(elastix, "prepare_registration_inputs", prepare_registration_inputs)
    worker = AutoCPWorker(Elastix(), [section], atlas, 0.5, params, ["DAPI", "GFP"], masks)
    done: list[tuple] = []
    worker.done.connect(lambda *args: done.append(args))

    worker.run()

    assert (prepared["sections"], prepared["atlas"], prepared["working_scale"]) == (
        [section],
        atlas,
        0.5,
    )
    assert prepared["params"] is params and prepared["masks"] is masks
    assert generated["inputs"] == [{"id": "s1"}]
    assert (generated["atlas_shape"], generated["atlas_resolution_um"]) == ((8, 6, 10), 10.0)
    assert generated["params"] is params and generated["channel_names"] == ["DAPI", "GFP"]
    assert worker.results == {"s1": "the result"}
    assert done == [(1, ["s0.tif: no readable image", "s1.tif: failed"])]


def test_auto_cp_worker_ends_quietly_when_cancelled(monkeypatch):
    from verso.engine import elastix

    def prepare_registration_inputs(*_args, should_cancel, **_kwargs):
        assert should_cancel()
        raise Cancelled

    monkeypatch.setattr(elastix, "prepare_registration_inputs", prepare_registration_inputs)
    worker = AutoCPWorker(None, [], SimpleNamespace(shape=(8, 6, 10)), 1.0, None)
    sent = _emissions(worker)

    worker.cancel()
    worker.run()

    assert sent == []
