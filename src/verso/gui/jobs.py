"""Background workers and a small runner for off-the-UI-thread jobs.

The workers here are plain ``QObject``s moved onto a ``QThread`` by
:class:`BackgroundJob`, which also owns the modal progress dialog and the
standard signal wiring so call sites in the main window stay short.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from PyQt6.QtCore import QObject, Qt, QThread, pyqtBoundSignal, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QProgressDialog, QWidget

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from verso.engine.elastix import ElastixWorker
    from verso.engine.model.alignment import ControlPoint
    from verso.engine.model.elastix import ElastixParams
    from verso.engine.model.project import Project


class DeepSliceWorker(QObject):
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        project: Project,
        reverse_section_order: bool = False,
        bad_section_ids: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._project = project
        self._reverse_section_order = reverse_section_order
        self._bad_section_ids = bad_section_ids or []

    def run(self) -> None:
        try:
            from verso.engine.deepslice import DeepSliceOptions, run_deepslice_suggestions

            result = run_deepslice_suggestions(
                self._project,
                DeepSliceOptions(
                    reverse_section_order=self._reverse_section_order,
                    bad_section_ids=self._bad_section_ids,
                ),
            )
            self.done.emit(result)
        except Exception as exc:
            _log.exception("DeepSlice suggestion run failed")
            self.error.emit(str(exc))


class AnnotationLoadWorker(QObject):
    """Parse a project's annotations off the UI thread.

    ``load_annotations`` builds one object per point, so a series with hundreds
    of thousands of points takes a couple of seconds — long enough to freeze the
    window if run on project open. This worker does it in a thread and hands the
    parsed list back; see the annotation controller's ``load_for_project_async``.

    ``done`` carries the load generation the controller stamped this worker with,
    so a result that arrives after a newer (re)load started can be ignored.
    """

    done = pyqtSignal(object, int)  # (list[Annotation], generation)

    def __init__(self, project_dir: Path, generation: int) -> None:
        super().__init__()
        self._project_dir = project_dir
        self._generation = generation

    def run(self) -> None:
        from verso.engine.io.annotation_io import load_annotations

        try:
            annotations = load_annotations(self._project_dir)
        except Exception:
            _log.exception("Failed to load annotations from %s", self._project_dir)
            annotations = []
        self.done.emit(annotations, self._generation)


class BatchMaskWorker(QObject):
    done = pyqtSignal(int, list)
    # (sections finished, sections total, name of the section now being processed)
    progress = pyqtSignal(int, int, str)

    def __init__(self, sections: list, working_scale: float) -> None:
        super().__init__()
        self._sections = sections
        self._working_scale = working_scale
        # Detected masks held in RAM (section.id -> bool array), drained by the
        # main thread into the resident prep-draft store on completion.  Nothing
        # is written to disk until the user saves.
        self.results: dict[str, np.ndarray] = {}

    def run(self) -> None:
        errors: list[str] = []
        completed = 0

        from verso.engine.io.image_io import ensure_working_copy
        from verso.engine.preprocessing import detect_foreground

        total = len(self._sections)
        for done, section in enumerate(self._sections):
            self.progress.emit(done, total, Path(section.original_path).name)
            try:
                image = ensure_working_copy(section, self._working_scale)
                if image is None:
                    errors.append(f"{Path(section.original_path).name}: no readable image")
                    continue
                self.results[section.id] = detect_foreground(image)
                completed += 1
            except Exception as exc:
                _log.exception("Mask autodetect failed for %s", section.original_path)
                errors.append(f"{Path(section.original_path).name}: {exc}")
        self.progress.emit(total, total, "")
        self.done.emit(completed, errors)


class AutoCPWorker(QObject):
    """Drive elastix control-point generation off the UI thread.

    Loads images and slices the atlas template here (safe in a thread), then
    hands the prepared arrays to a persistent warm child process
    (:class:`ElastixWorker`) that runs the native registration. Passing arrays
    means the child never reloads the atlas, and keeping it warm means only the
    first run pays the optimizer's cold-start cost.
    """

    done = pyqtSignal(int, list)
    # (sections finished, sections total, name of the section now being processed)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self,
        worker: ElastixWorker,
        sections: list,
        atlas,
        working_scale: float,
        params: ElastixParams,
    ) -> None:
        super().__init__()
        self._worker = worker
        self._sections = sections
        self._atlas = atlas
        self._working_scale = working_scale
        self._params = params
        # section.id -> list[ControlPoint], drained by the main thread on completion.
        self.results: dict[str, list[ControlPoint]] = {}

    def run(self) -> None:
        from verso.engine.elastix import prepare_registration_inputs

        total = len(self._sections)
        names = {s.id: Path(s.original_path).name for s in self._sections}

        def on_prepare(done: int, section) -> None:
            # Loading images + slicing the atlas is a visible share of the run,
            # so it gets its own pass over the same 0..total range.
            self.progress.emit(done, total, f"{Path(section.original_path).name} (loading)")

        def on_register(done: int, n: int, section_id: str) -> None:
            self.progress.emit(done, n, names.get(section_id, section_id))

        try:
            inputs, errors = prepare_registration_inputs(
                self._sections, self._atlas, self._working_scale, on_progress=on_prepare
            )
            if inputs:
                self.progress.emit(0, len(inputs), names.get(inputs[0]["id"], ""))
                results, gen_errors = self._worker.generate(
                    inputs, self._atlas.shape, self._params, on_progress=on_register
                )
                self.results = results
                errors = errors + gen_errors
            self.progress.emit(total, total, "")
            self.done.emit(len(self.results), errors)
        except Exception as exc:
            _log.exception("Auto control-point generation failed")
            self.done.emit(0, [str(exc)])


class FunctionWorker(QObject):
    """Runs one engine call off the UI thread.

    Takes a ``run_fn`` (a closure over the engine function and its arguments,
    e.g. a ``quantify_*`` call or ``create_project``) that accepts one argument:
    a ``(done, total, name)`` progress callback to hand the engine. Emits the
    return value on ``done``. An exception is logged here, on the worker thread
    where its traceback is, and emitted itself on ``error`` so the receiver can
    tell error types apart; ``str(exc)`` is the user-facing message.
    """

    done = pyqtSignal(object)  # run_fn's return value
    error = pyqtSignal(object)  # the exception run_fn raised
    # (items finished, items total, name of the item now being processed)
    progress = pyqtSignal(int, int, str)

    def __init__(self, run_fn: Callable[[Callable[[int, int, str], None]], object]) -> None:
        super().__init__()
        self._run_fn = run_fn

    def run(self) -> None:
        try:
            self.done.emit(self._run_fn(self.progress.emit))
        except Exception as exc:  # e.g. QuantificationError, AtlasUnavailableError, I/O
            _log.exception("Background job failed")
            self.error.emit(exc)


class JobWorker(Protocol):
    """Structural type for workers driven by :class:`BackgroundJob`.

    Satisfied by any ``QObject`` exposing a ``done`` signal and a ``run`` slot
    (the workers above). Optional ``error`` and ``progress`` signals are
    discovered at runtime via ``getattr``, so they are not part of the protocol.

    ``done`` is declared as a read-only property returning ``pyqtSignal`` —
    the *declared* type of each concrete worker's ``done = pyqtSignal(...)``
    attribute. A read-only property is checked covariantly, so ``pyqtSignal``
    matches ``pyqtSignal`` and the workers satisfy the protocol structurally.
    (A plain attribute would demand an *invariant* match and, more importantly,
    the type checker does not apply the ``pyqtSignal`` descriptor's ``__get__``
    when matching protocol members, so it compares the raw ``pyqtSignal`` type
    rather than the ``pyqtBoundSignal`` an instance access resolves to.) The
    bound signal — the thing with ``.connect`` — is recovered with a ``cast``
    at the single connect site in :meth:`BackgroundJob.start`.
    """

    @property
    def done(self) -> pyqtSignal: ...

    def run(self) -> None: ...
    def moveToThread(self, thread: QThread) -> None: ...
    def deleteLater(self) -> None: ...


class JobProgressDialog(QProgressDialog):
    """A modal progress dialog that stays up until :meth:`finish`.

    The work behind it can't be stopped, so Esc and the close button are
    ignored: hiding the dialog would unblock the window while the work still
    runs. Ignoring the close event is also what stops VERSO from quitting
    meanwhile: Qt closes the modal dialog first and gives up when it refuses.
    """

    def __init__(
        self,
        message: str,
        title: str,
        parent: QWidget,
        *,
        maximum: int = 0,
        min_width: int | None = None,
    ) -> None:
        super().__init__(message, "", 0, maximum, parent)
        self.setWindowTitle(title)
        self.setCancelButton(None)
        self.setMinimumDuration(0)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setModal(True)
        if min_width is not None:
            self.setMinimumWidth(min_width)

    def reject(self) -> None:
        """Ignore Esc."""

    def closeEvent(self, event: QCloseEvent) -> None:
        event.ignore()

    def finish(self) -> None:
        """Close the dialog for good, once the work is done."""
        self.hide()
        self.deleteLater()


class BackgroundJob[W: JobWorker]:
    """Runs a worker ``QObject`` on a ``QThread`` behind a progress dialog.

    Wires the standard lifecycle: ``started`` → ``worker.run`` then quit, and
    ``thread.finished`` → ``deleteLater`` plus dialog teardown. The thread ends
    as soon as ``run`` returns, whether or not it raised. The worker must expose
    a ``done`` signal; an optional ``error`` signal is routed to ``on_error``.

    A worker may also expose an optional ``progress(done, total, name)`` signal
    (see :class:`BatchMaskWorker`). When it does, the dialog switches from the
    indeterminate busy bar to a real 0..total bar and its label names the section
    currently being worked on.

    The dialog is a :class:`JobProgressDialog`: it blocks the whole window until
    the job ends, so nothing the user does can change the project under it.

    Pass ``silent=True`` for a job with no progress dialog — used when the work
    should run without the user noticing (e.g. loading annotations on project
    open); ``title``/``message``/``min_width`` are then ignored. A silent job
    does not block the window, so its ``on_done`` must check that the result
    still applies (the annotation loader stamps each load with a generation).
    """

    def __init__(
        self,
        parent: QWidget,
        worker: W,
        *,
        title: str = "",
        message: str = "",
        min_width: int | None = None,
        silent: bool = False,
    ) -> None:
        self.worker: W = worker
        self._thread = QThread(parent)
        worker.moveToThread(self._thread)

        self._message = message
        self._progress: JobProgressDialog | None = None
        if not silent:
            self._progress = JobProgressDialog(message, title, parent, min_width=min_width)

    def start(
        self,
        on_done: Callable,
        on_finished: Callable,
        on_error: Callable | None = None,
    ) -> None:
        """Show the dialog and start the worker.

        ``on_done`` receives the worker's ``done`` arguments; ``on_finished`` is
        called (no args) once the thread has fully stopped; ``on_error``, when
        given, receives the worker's ``error`` argument. By the time ``on_done``
        or ``on_error`` runs, the thread may have ended and the worker's Qt object
        been deleted: callbacks may read its Python attributes (e.g. ``results``)
        but must not call its Qt methods.
        """
        thread = self._thread
        worker = self.worker
        thread.started.connect(worker.run)
        # Quit right after run() returns, raised or not, so the thread always ends
        # and the dialog closes. Slots run in connection order, both directly on
        # the worker thread (DirectConnection: the QThread object itself lives on
        # the UI thread). quit() before exec() makes exec() return at once.
        thread.started.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # ``worker.done`` is declared ``pyqtSignal`` on the protocol; on the
        # concrete QObject worker it is the bound signal that carries ``.connect``.
        done = cast(pyqtBoundSignal, worker.done)
        done.connect(on_done)
        progress = getattr(worker, "progress", None)
        if progress is not None and self._progress is not None:
            progress.connect(self._on_progress)
        error = getattr(worker, "error", None)
        if error is not None and on_error is not None:
            error.connect(on_error)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._teardown)
        thread.finished.connect(on_finished)
        if self._progress is not None:
            self._progress.show()
        thread.start()

    def is_running(self) -> bool:
        return self._thread.isRunning()

    def stop(self) -> None:
        """Quit the worker thread and block until it has finished."""
        self._thread.quit()
        self._thread.wait()

    def _on_progress(self, done: int, total: int, name: str) -> None:
        """Show ``done``/``total`` and the current section in the dialog.

        Queued from the worker thread, so this runs on the UI thread. ``name``
        is empty on the final tick (nothing left to name).
        """
        dialog = self._progress
        if dialog is None:
            return
        if total <= 0:
            # A step of unknown length: keep the busy bar, and let ``name`` say
            # what the step is.
            dialog.setMaximum(0)
            if name:
                dialog.setLabelText(name)
            return
        if dialog.maximum() != total:
            dialog.setMaximum(total)
        dialog.setValue(min(done, total))
        if total == 1 and self._message:
            # Single-section run: naming the section adds nothing over the
            # message. Without a message, the name is the whole label.
            return
        # The bar itself carries "how far along"; the label only names the
        # section currently being worked on.
        if name:
            dialog.setLabelText(f"{self._message}\n{name}" if self._message else name)

    def _teardown(self) -> None:
        if self._progress is not None:
            self._progress.finish()
