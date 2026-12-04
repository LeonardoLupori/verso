"""Shared test fixtures.

Two autouse fixtures keep every test off the user's machine: ``_isolate_settings``
points ``VERSO_CONFIG_DIR`` at a throwaway folder, so no test reads or writes the
real per-user settings file (any dialog that remembers its folder would).

``_isolate_logging`` keeps logging hermetic: every test writes to a
throwaway ``VERSO_LOG_DIR``; the root logger's handlers, the root and
``verso`` levels are snapshotted and restored, and warning capture is turned
off again. So a test that calls ``configure_logging`` never leaks handlers,
levels or an environment level into the next, nor writes to the real
per-user log directory.
Importing engine modules does not configure logging on its own — only
``configure_logging`` does — so tests that never touch it are unaffected.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from verso.engine import constants, logconf


@pytest.fixture
def atlas_without_capabilities(monkeypatch) -> constants.SupportedAtlas:
    """Register a supported atlas that has none of the atlas-dependent capabilities.

    A copy of the default atlas under another name, with ``ccf_space``,
    ``allen_terminology`` and ``visualign_target`` off, so each capability check
    can be exercised although every real atlas has all of them.
    """
    entry = dataclasses.replace(
        constants.SUPPORTED_ATLASES[0],
        name="test_atlas_without_capabilities",
        label="Test atlas without capabilities",
        ccf_space=False,
        allen_terminology=False,
        visualign_target=None,
    )
    monkeypatch.setattr(constants, "SUPPORTED_ATLASES", (*constants.SUPPORTED_ATLASES, entry))
    return entry


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VERSO_CONFIG_DIR", str(tmp_path / "config"))


@pytest.fixture(autouse=True)
def _isolate_logging(tmp_path, monkeypatch):
    monkeypatch.setenv("VERSO_LOG_DIR", str(tmp_path / "logs"))
    # configure_logging() writes the resolved level back to VERSO_LOG_LEVEL for
    # child processes; clearing it through monkeypatch makes that write revert
    # on teardown instead of leaking one test's verbosity into the next.
    monkeypatch.delenv("VERSO_LOG_LEVEL", raising=False)

    # configure_logging() puts its handlers on the root logger, sets the root and
    # verso levels, and turns on logging.captureWarnings: undo all of it.
    root = logging.getLogger()
    verso_logger = logging.getLogger("verso")
    saved_handlers = root.handlers[:]
    saved_root_level = root.level
    saved_verso_level = verso_logger.level

    logconf._configured = False
    logconf._log_file_path = None
    try:
        yield
    finally:
        # pytest puts warnings.showwarning back after each test, but logging still
        # thinks capture is on, so a later test's captureWarnings(True) would do
        # nothing. Turn it off so the next call installs it again.
        logging.captureWarnings(False)
        for handler in root.handlers[:]:
            if handler not in saved_handlers:  # pytest's own handlers stay
                root.removeHandler(handler)
                handler.close()
        # setLevel, not .level =: it also clears the loggers' level caches.
        root.setLevel(saved_root_level)
        verso_logger.setLevel(saved_verso_level)
        logconf._configured = False
        logconf._log_file_path = None
