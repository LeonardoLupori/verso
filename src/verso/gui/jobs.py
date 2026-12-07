"""Background workers and a small runner for off-the-UI-thread jobs.

The workers here are plain ``QObject``s moved onto a ``QThread`` by
:class:`BackgroundJob`, which also owns the modal progress dialog and the
standard signal wiring so call sites in the main window stay short.
"""

from __future__ import annotations

import functools
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from PyQt6.QtCore import QObject, Qt, QThread, pyqtBoundSignal, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QProgressDialog, QPushButton, QWidget

from verso.engine.cancel import Cancelled

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy as np

    from verso.engine.cancel import CancelCallback
    from verso.engine.elastix import AutoCPResult, ElastixWorker
    from verso.engine.model.elastix import ElastixParams
    from verso.engine.model.project import Project


class CancellableWorker(QObject):
    """A worker the user can stop: :meth:`cancel` asks, ``run`` checks.

    ``cancel`` is called on the UI thread, directly, never through a signal:
    the worker lives on its job's thread, which is busy in ``run`` and runs no
    event loop, so a queued call would arrive only after the work is done.
    ``run`` hands :meth:`should_cancel` to the engine, which then raises
    :class:`~verso.engine.cancel.Cancelled`; ``run`` returns without emitting.
    """

    def __init__(self) -> None:
        super().__init__()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Ask the work to stop (from any thread)."""
        self._cancel.set()

    def should_cancel(self) -> bool:
        """Whether the work was asked to stop."""
        return self._cancel.is_set()


class DeepSliceWorker(CancellableWorker):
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
                should_cancel=self.should_cancel,
            )
            self.done.emit(result)
        except Cancelled:
            return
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


class BatchMaskWorker(CancellableWorker):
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
            if self.should_cancel():
                return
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


class AutoCPWorker(CancellableWorker):
    """Drive elastix control-point generation off the UI thread.

    Loads images and slices the atlas template here (safe in a thread), then
    hands the prepared arrays to a persistent warm child process
    (:class:`ElastixWorker`) that runs the native registration. Passing arrays
    means the child never reloads the atlas, and keeping it warm means only the
    first run pays the optimizer's cold-start cost.

    ``channel_names`` are the project's channel names (to find the channel to
    register). ``masks`` maps a section id to an unsaved slice mask to use
    instead of the section's saved one.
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
        channel_names: Sequence[str] = (),
        masks: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self._worker = worker
        self._sections = sections
        self._atlas = atlas
        self._working_scale = working_scale
        self._params = params
        self._channel_names = list(channel_names)
        self._masks = masks
        # section.id -> its new points and diagnostics, drained by the main
        # thread on completion.
        self.results: dict[str, AutoCPResult] = {}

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
                self._sections,
                self._atlas,
                self._working_scale,
                on_progress=on_prepare,
                should_cancel=self.should_cancel,
                params=self._params,
                masks=self._masks,
            )
            if inputs:
                self.progress.emit(0, len(inputs), names.get(inputs[0]["id"], ""))
                results, gen_errors = self._worker.generate(
                    inputs,
                    self._atlas.shape,
                    self._atlas.resolution_um,
                    self._params,
                    channel_names=self._channel_names,
                    on_progress=on_register,
                    should_cancel=self.should_cancel,
                )
                self.results = results
                errors = errors + gen_errors
            self.progress.emit(total, total, "")
            self.done.emit(len(self.results), errors)
        except Cancelled:
            return
        except Exception as exc:
            _log.exception("Auto control-point generation failed")
            self.done.emit(0, [str(exc)])


class FunctionWorker(CancellableWorker):
    """Runs one engine call off the UI thread.

    Takes a ``run_fn`` (a closure over the engine function and its arguments,
    e.g. a ``quantify_*`` call or ``create_project``) that accepts two
    arguments to hand the engine: a ``(done, total, name)`` progress callback
    and a ``should_cancel`` callback. Emits the return value on ``done``; a
    :class:`~verso.engine.cancel.Cancelled` run emits nothing. An exception is
    logged here, on the worker thread where its traceback is, and emitted itself
    on ``error`` so the receiver can tell error types apart; ``str(exc)`` is the
    user-facing message.
    """

    done = pyqtSignal(object)  # run_fn's return value
    error = pyqtSignal(object)  # the exception run_fn raised
    # (items finished, items total, name of the item now being processed)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self, run_fn: Callable[[Callable[[int, int, str], None], CancelCallback], object]
    ) -> None:
        super().__init__()
        self._run_fn = run_fn

    def run(self) -> None:
        try:
            self.done.emit(self._run_fn(self.progress.emit, self.should_cancel))
        except Cancelled:
            return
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

    Hiding it would unblock the window while the work still runs, so nothing
    the user does hides it. With ``on_cancel``, its Cancel button, Esc and the
    close button all call ``on_cancel``, which asks the work to stop (see
    :meth:`set_stopping`); without it they do nothing. Refusing the close
    event is also what stops VERSO from quitting meanwhile: Qt closes the modal
    dialog first and gives up when it refuses (and a cancellable job is asked
    to stop).
    """

    def __init__(
        self,
        message: str,
        title: str,
        parent: QWidget,
        *,
        on_cancel: Callable[[], None] | None = None,
        maximum: int = 0,
        min_width: int | None = None,
    ) -> None:
        super().__init__(message, "Cancel" if on_cancel else "", 0, maximum, parent)
        self._on_cancel = on_cancel
        self.setWindowTitle(title)
        if on_cancel is None:
            self.setCancelButton(None)
        else:
            # QProgressDialog hides itself on Cancel (canceled -> cancel()); here
            # Cancel only asks the work to stop, and the dialog stays up.
            self.canceled.disconnect(self.cancel)
            self.canceled.connect(on_cancel)
        self._cancel_button = self.findChild(QPushButton)
        if self._cancel_button is not None:
            # Only a click or Esc cancels: Return held on the prompt that
            # started the job must not stop it at once.
            self._cancel_button.setAutoDefault(False)
            self._cancel_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumDuration(0)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setModal(True)
        if min_width is not None:
            self.setMinimumWidth(min_width)

    def reject(self) -> None:
        """Esc: ask the work to stop, if it can be."""
        if self._on_cancel is not None:
            self._on_cancel()

    def closeEvent(self, event: QCloseEvent) -> None:
        event.ignore()
        if self._on_cancel is not None:
            self._on_cancel()

    def set_stopping(self) -> None:
        """Show that the work is stopping: say so, and disable Cancel."""
        self.setLabelText("Stopping…")
        if self._cancel_button is not None:
            self._cancel_button.setEnabled(False)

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
    With ``cancellable=True`` (the worker is a :class:`CancellableWorker`) it
    offers Cancel: see :meth:`cancel`.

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
        cancellable: bool = False,
        silent: bool = False,
    ) -> None:
        if cancellable and not isinstance(worker, CancellableWorker):
            raise TypeError(f"{type(worker).__name__} can't be cancelled")
        self.worker: W = worker
        self._thread = QThread(parent)
        worker.moveToThread(self._thread)

        self._title = title
        self._message = message
        self._cancel_requested = False
        self._progress: JobProgressDialog | None = None
        if not silent:
            self._progress = JobProgressDialog(
                message,
                title,
                parent,
                on_cancel=self.cancel if cancellable else None,
                min_width=min_width,
            )

    def start(
        self,
        on_done: Callable,
        on_finished: Callable,
        on_error: Callable | None = None,
    ) -> None:
        """Show the dialog and start the worker.

        ``on_done`` receives the worker's ``done`` arguments; ``on_finished`` is
        called (no args) once the thread has fully stopped; ``on_error``, when
        given, receives the worker's ``error`` argument. After :meth:`cancel`,
        neither ``on_done`` nor ``on_error`` is called, even for a result the
        worker had already sent. By the time ``on_done`` or ``on_error`` runs,
        the thread may have ended and the worker's Qt object been deleted:
        callbacks may read its Python attributes (e.g. ``results``) but must not
        call its Qt methods.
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
        done.connect(functools.partial(self._unless_cancelled, on_done))
        progress = getattr(worker, "progress", None)
        if progress is not None and self._progress is not None:
            progress.connect(self._on_progress)
        error = getattr(worker, "error", None)
        if error is not None and on_error is not None:
            error.connect(functools.partial(self._unless_cancelled, on_error))
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._teardown)
        thread.finished.connect(on_finished)
        if self._progress is not None:
            self._progress.show()
        thread.start()

    def is_running(self) -> bool:
        return self._thread.isRunning()

    def cancel(self) -> None:
        """Ask the job to stop; nothing it produces is applied.

        Called on the UI thread by the dialog's Cancel, Esc or close button.
        The dialog says it is stopping and stays up until the thread has
        ended, so the window never unlocks while the work still runs.
        """
        if self._cancel_requested:
            return
        self._cancel_requested = True
        _log.info("%s: cancel requested", self._title or "Background job")
        if self._progress is not None:
            self._progress.set_stopping()
        cast("CancellableWorker", self.worker).cancel()

    def _unless_cancelled(self, callback: Callable, *args) -> None:
        """Call ``callback(*args)``, unless the job was cancelled."""
        if not self._cancel_requested:
            callback(*args)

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
        if dialog is None or self._cancel_requested:
            return  # stopping: keep saying so
        if total <= 0:
            # A step of unknown length: keep the busy bar, and let ``name`` say
            # what the step is.
            dialog.setMaximum(0)
            if name:
                dialog.setLabelText(name)
            return
        if dialog.maximum() != total:
            dialog.setMaximum(total)
        # The bar itself carries "how far along"; the label only names the
        # section currently being worked on. A single-section run with a
        # message keeps just the message: naming the section adds nothing.
        # The label is set before the value: setValue processes events on a
        # modal dialog, and a Cancel click handled there says "Stopping…".
        if name and not (total == 1 and self._message):
            dialog.setLabelText(f"{self._message}\n{name}" if self._message else name)
        dialog.setValue(min(done, total))

    def _teardown(self) -> None:
        if self._progress is not None:
            self._progress.finish()
            self._progress = None  # deleted later; nothing may touch it again
