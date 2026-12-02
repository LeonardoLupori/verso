"""Shared test fixtures.

The autouse fixture below keeps logging hermetic: every test writes to a
throwaway ``VERSO_LOG_DIR`` and the ``verso`` logger's handlers/level are
snapshotted and restored, so a test that calls ``configure_logging`` never
leaks handlers, an environment level, or writes to the real per-user log
directory.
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
def _isolate_logging(tmp_path, monkeypatch):
    monkeypatch.setenv("VERSO_LOG_DIR", str(tmp_path / "logs"))
    # configure_logging() writes the resolved level back to VERSO_LOG_LEVEL for
    # child processes; clearing it through monkeypatch makes that write revert
    # on teardown instead of leaking one test's verbosity into the next.
    monkeypatch.delenv("VERSO_LOG_LEVEL", raising=False)

    verso_logger = logging.getLogger("verso")
    saved_handlers = verso_logger.handlers[:]
    saved_level = verso_logger.level
    saved_propagate = verso_logger.propagate

    logconf._configured = False
    logconf._log_file_path = None
    try:
        yield
    finally:
        for handler in verso_logger.handlers[:]:
            if handler not in saved_handlers:
                verso_logger.removeHandler(handler)
                handler.close()
        verso_logger.handlers[:] = saved_handlers
        verso_logger.setLevel(saved_level)
        verso_logger.propagate = saved_propagate
        logconf._configured = False
        logconf._log_file_path = None
