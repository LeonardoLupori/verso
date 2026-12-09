"""Tests for the global crash handler."""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Iterator

import pytest
from PyQt6.QtCore import qInstallMessageHandler, qWarning
from PyQt6.QtWidgets import QMessageBox

from verso.gui import crash_handler


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
    """Every record logged under ``verso`` during the test."""
    seen: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = seen.append  # type: ignore[method-assign]
    verso_logger = logging.getLogger("verso")
    verso_logger.addHandler(handler)
    try:
        yield seen
    finally:
        verso_logger.removeHandler(handler)


def _critical(records: list[logging.LogRecord]) -> list[logging.LogRecord]:
    return [r for r in records if r.levelno >= logging.CRITICAL]


def test_install_excepthook_logs_traceback(tmp_path, monkeypatch, records):
    # Force the "no QApplication" path so no modal dialog is shown (a running
    # QApplication from another test could otherwise block on exec()).
    monkeypatch.setattr(crash_handler.QApplication, "instance", staticmethod(lambda: None))
    # Chain to the stdlib default rather than pytest-qt's event-loop hook (which
    # would fail the test); monkeypatch restores the original hook afterwards.
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)

    crash_handler.install_excepthook(tmp_path / "verso-app.log")
    try:
        raise ValueError("boom-xyz")
    except ValueError:
        sys.excepthook(*sys.exc_info())

    (logged,) = _critical(records)
    assert logged.exc_info is not None, "traceback was not attached"
    assert logged.exc_info[0] is ValueError
    assert str(logged.exc_info[1]) == "boom-xyz"


def test_install_excepthook_chains_to_the_previous_hook(tmp_path, monkeypatch, records):
    monkeypatch.setattr(crash_handler.QApplication, "instance", staticmethod(lambda: None))
    chained: list[type[BaseException]] = []
    monkeypatch.setattr(sys, "excepthook", lambda exc_type, _value, _tb: chained.append(exc_type))

    crash_handler.install_excepthook(tmp_path / "verso-app.log")
    sys.excepthook(ValueError, ValueError("boom"), None)
    # The interrupt key is handed straight on, without a "crash" in the log.
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)

    assert chained == [ValueError, KeyboardInterrupt]
    assert len(_critical(records)) == 1


def test_install_excepthook_shows_the_dialog_only_on_the_ui_thread(tmp_path, monkeypatch, records):
    # A widget created on a worker thread (e.g. for an exception escaping a
    # background job's run) crashes VERSO, so there the hook only logs.
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    boxes: list[object] = []

    class _Box:
        """Records each box built; every QMessageBox method is a no-op."""

        Icon = QMessageBox.Icon
        StandardButton = QMessageBox.StandardButton

        def __init__(self) -> None:
            boxes.append(self)

        def __getattr__(self, _name):
            return lambda *_args: None

    monkeypatch.setattr(crash_handler, "QMessageBox", _Box)
    crash_handler.install_excepthook(tmp_path / "verso-app.log")
    hook = sys.excepthook

    def raise_and_hook() -> None:
        try:
            raise ValueError("boom")
        except ValueError:
            hook(*sys.exc_info())

    worker = threading.Thread(target=raise_and_hook, name="worker")
    worker.start()
    worker.join()
    assert boxes == []
    assert [r.threadName for r in _critical(records)] == ["worker"]

    raise_and_hook()
    assert len(boxes) == 1


def test_thread_excepthook_logs_the_failure_and_chains(monkeypatch, records):
    chained: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", chained.append)
    crash_handler.install_thread_excepthook()  # monkeypatch puts the old hook back

    def fail() -> None:
        raise ValueError("boom-in-thread")

    worker = threading.Thread(target=fail, name="loader-7")
    worker.start()
    worker.join()

    (logged,) = _critical(records)
    assert "loader-7" in logged.getMessage()
    assert logged.exc_info is not None
    assert str(logged.exc_info[1]) == "boom-in-thread"
    assert [args.exc_type for args in chained] == [ValueError]


def test_thread_excepthook_ignores_system_exit(monkeypatch, records):
    """A thread that ends with SystemExit has not crashed: no log, no chaining."""
    chained: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", chained.append)
    crash_handler.install_thread_excepthook()

    threading.excepthook(threading.ExceptHookArgs((SystemExit, SystemExit(0), None, None)))

    assert _critical(records) == []
    assert chained == []


def test_qt_messages_are_logged_under_verso_qt(records):
    # Whatever handler is installed now (pytest-qt's log capture) goes back at the end.
    previous = qInstallMessageHandler(None)
    try:
        crash_handler.install_qt_message_handler()
        qWarning("qt-says-hello")
    finally:
        qInstallMessageHandler(previous)

    (logged,) = [r for r in records if r.name == "verso.qt"]
    assert logged.levelno == logging.WARNING
    assert logged.getMessage() == "qt-says-hello"


def test_qt_remote_desktop_monitor_warning_is_logged_as_debug(records, caplog):
    # Over remote desktop Qt cannot read the virtual monitor's details and warns
    # each time it re-reads the screens; the GUI is unaffected.
    caplog.set_level(logging.DEBUG, logger="verso.qt")
    message = (
        '"Unable to open monitor interface to \\\\\\\\.\\\\DISPLAY497:" "Unknown error 0xe0000225."'
    )
    previous = qInstallMessageHandler(None)
    try:
        crash_handler.install_qt_message_handler()
        qWarning(message)
    finally:
        qInstallMessageHandler(previous)

    (logged,) = [r for r in records if r.name == "verso.qt"]
    assert logged.levelno == logging.DEBUG
    assert logged.getMessage() == message
