"""Tests for the logging configuration module."""

from __future__ import annotations

import logging
import os
import sys
import warnings

import numpy as np

from verso.engine import logconf
from verso.engine.logconf import configure_logging, default_log_dir


def test_default_log_dir_respects_env(tmp_path, monkeypatch):
    target = tmp_path / "custom-logs"
    monkeypatch.setenv("VERSO_LOG_DIR", str(target))
    resolved = default_log_dir()
    assert resolved == target
    assert resolved.is_dir()


def test_configure_logging_writes_to_file(tmp_path):
    log_file = configure_logging(process_tag="app", log_dir=tmp_path, console=False)
    assert log_file == tmp_path / "verso-app.log"

    logging.getLogger("verso.testmodule").info("hello-marker")

    assert log_file.exists()
    assert "hello-marker" in log_file.read_text(encoding="utf-8")


def test_configure_logging_is_idempotent(tmp_path):
    first = configure_logging(process_tag="app", log_dir=tmp_path / "first")
    count = len(logging.getLogger().handlers)
    second = configure_logging(process_tag="elastix", log_dir=tmp_path / "second")
    assert second == first
    assert not (tmp_path / "second").exists()  # no second log file
    # A second call must not stack a duplicate set of handlers.
    assert len(logging.getLogger().handlers) == count


def test_distinct_file_per_process_tag(tmp_path):
    app_file = configure_logging(process_tag="app", log_dir=tmp_path)
    # Simulate a separate process configuring afresh.
    logconf._configured = False
    logconf._log_file_path = None
    child_file = configure_logging(process_tag="elastix", log_dir=tmp_path)

    assert app_file.name == "verso-app.log"
    assert child_file.name == "verso-elastix.log"
    assert app_file != child_file


def test_no_stdout_handler_even_with_console(tmp_path):
    # stdout is reserved for the elastix worker's IPC handshake; the console
    # handler must always target stderr, never stdout.
    configure_logging(process_tag="app", log_dir=tmp_path, console=True)
    streams = [getattr(h, "stream", None) for h in logging.getLogger().handlers]
    assert sys.stdout not in streams


def test_level_from_argument(tmp_path):
    configure_logging(process_tag="app", log_dir=tmp_path, level="DEBUG", console=False)
    assert logging.getLogger("verso").level == logging.DEBUG


def test_level_is_published_to_the_environment(tmp_path):
    # The elastix child configures itself with no explicit level, so it can only
    # learn `verso -v` through the environment Popen hands it.
    configure_logging(process_tag="app", log_dir=tmp_path, level="DEBUG", console=False)
    assert os.environ["VERSO_LOG_LEVEL"] == "DEBUG"

    # Simulate the child: fresh process state, no level argument.
    logconf._configured = False
    logconf._log_file_path = None
    configure_logging(process_tag="elastix", log_dir=tmp_path, console=False)
    assert logging.getLogger("verso").level == logging.DEBUG


def test_numeric_level_round_trips_through_the_environment(tmp_path):
    # A level with no registered name must survive as digits, not "Level 15".
    configure_logging(process_tag="app", log_dir=tmp_path, level=15, console=False)
    assert os.environ["VERSO_LOG_LEVEL"] == "15"

    logconf._configured = False
    logconf._log_file_path = None
    configure_logging(process_tag="elastix", log_dir=tmp_path, console=False)
    assert logging.getLogger("verso").level == 15


# ---------------------------------------------------------------------------
# What reaches the log besides VERSO's own records (#86)
# ---------------------------------------------------------------------------


def test_warnings_and_other_libraries_warnings_reach_the_log(tmp_path):
    log_file = configure_logging(process_tag="app", log_dir=tmp_path, console=False)

    # catch_warnings + "always": no filter or once-per-location registry hides them.
    # (pytest.warns / recwarn would put back the default showwarning instead.)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("warn-marker", UserWarning, stacklevel=1)
        np.float64(1) / 0  # numpy's RuntimeWarning: divide by zero
    logging.getLogger("tifffile").warning("library-warning-marker")
    logging.getLogger("tifffile").info("library-info-marker")
    logging.getLogger("verso.testmodule").info("verso-info-marker")

    text = log_file.read_text(encoding="utf-8")
    assert "warn-marker" in text
    assert "divide by zero" in text
    assert "library-warning-marker" in text
    assert "library-info-marker" not in text  # other libraries: warnings and errors only
    assert text.count("verso-info-marker") == 1  # one set of handlers


def test_a_level_above_warning_also_silences_warnings(tmp_path):
    log_file = configure_logging(process_tag="app", log_dir=tmp_path, level="ERROR", console=False)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("warn-marker", UserWarning, stacklevel=1)
    logging.getLogger("tifffile").warning("library-warning-marker")
    logging.getLogger("tifffile").error("library-error-marker")
    logging.getLogger("verso.testmodule").error("verso-error-marker")

    text = log_file.read_text(encoding="utf-8")
    assert "warn-marker" not in text
    assert "library-warning-marker" not in text
    assert "library-error-marker" in text
    assert "verso-error-marker" in text
