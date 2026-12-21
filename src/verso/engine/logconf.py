"""Logging configuration for VERSO — the single source of truth for *where*
logs go and *how* logging is set up.

Pure stdlib + ``platformdirs`` (both Qt-free), so this module is safe to import
from the engine and from the standalone elastix subprocess as well as the GUI.
It sets up the process's logging: the handlers sit on the root logger, so the
log holds VERSO's records at the chosen level plus Python warnings and other
libraries' warnings and errors (brainglobe, tifffile, …).
Application code just calls ``logging.getLogger(__name__)``; the handlers are
attached here, once, by the entry points (``gui/app.py``,
``_elastix_worker.py``).
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import platformdirs

_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_MAX_BYTES = 2 * 1024 * 1024  # 2 MB per file
_BACKUP_COUNT = 5

#: Set once ``configure_logging`` has run so re-entry is a cheap no-op.
_configured = False
_log_file_path: Path | None = None


def default_log_dir() -> Path:
    """Return the per-user directory VERSO writes logs to, creating it.

    Uses :func:`platformdirs.user_log_dir` for the correct per-OS location
    (``%LOCALAPPDATA%\\VERSO\\Logs`` on Windows, ``~/Library/Logs/VERSO`` on
    macOS, ``~/.local/state/VERSO/log`` on Linux). The ``VERSO_LOG_DIR``
    environment variable overrides it (useful for tests and support).

    Returns:
        The log directory as a :class:`~pathlib.Path` (guaranteed to exist).
    """
    override = os.environ.get("VERSO_LOG_DIR")
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path
    # appauthor=False avoids a doubled "VERSO\VERSO" segment on Windows.
    return Path(platformdirs.user_log_dir("VERSO", appauthor=False, ensure_exists=True))


def _resolve_level(level: int | str | None) -> int:
    """Resolve an effective log level from arg → ``VERSO_LOG_LEVEL`` → INFO."""
    if level is None:
        level = os.environ.get("VERSO_LOG_LEVEL")
    if level is None:
        return logging.INFO
    if isinstance(level, int):
        return level
    name = level.strip().upper()
    # Numeric strings round-trip the env var for levels with no registered name.
    if name.isdecimal():
        return int(name)
    return logging.getLevelNamesMapping().get(name, logging.INFO)


def _level_token(level: int) -> str:
    """Render ``level`` as something :func:`_resolve_level` maps back exactly."""
    name = logging.getLevelName(level)
    return str(level) if name.startswith("Level ") else name


def configure_logging(
    *,
    process_tag: str = "app",
    level: int | str | None = None,
    console: bool = True,
    log_dir: Path | None = None,
) -> Path:
    """Configure the process's logging. Idempotent — safe to call more than once.

    Meant for application entry points: the file (and stderr) handlers go on
    the root logger. VERSO's loggers log at ``level``; everything else (other
    libraries, Python ``warnings``) at WARNING or the chosen level, whichever
    is higher. A script that set up its own logging should not call this: it
    resets the root level and adds root handlers, so the script's records go
    to VERSO's log too (and appear twice on a console it already logs to).
    Scripts that don't call it are unaffected, and still receive VERSO's
    records through propagation.

    Args:
        process_tag: Names the log file (``verso-<tag>.log``). Each process uses
            a distinct tag so the main app and the elastix child never rotate
            the same file (concurrent ``RotatingFileHandler``s on one path
            corrupt rotation).
        level: Log level (int or name). Falls back to ``VERSO_LOG_LEVEL`` then
            ``INFO``. The resolved level is written back to ``VERSO_LOG_LEVEL``
            so child processes — which configure their own handlers from scratch
            and inherit the environment — run at the same verbosity.
        console: When true, also stream to ``sys.stderr``. Never ``stdout`` —
            the elastix child uses stdout as its READY/DONE IPC channel.
        log_dir: Override the log directory (defaults to :func:`default_log_dir`).

    Returns:
        The path of the log file handlers write to.
    """
    global _configured, _log_file_path

    if _configured and _log_file_path is not None:
        return _log_file_path

    directory = log_dir if log_dir is not None else default_log_dir()
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / f"verso-{process_tag}.log"

    resolved = _resolve_level(level)
    logging.getLogger("verso").setLevel(resolved)
    # Other libraries and warnings: WARNING and above (their INFO / DEBUG floods
    # the log), and nothing below the chosen level when that is higher.
    root = logging.getLogger()
    root.setLevel(max(logging.WARNING, resolved))

    # Publish the level so spawned children match it. The elastix worker calls
    # configure_logging() itself with no level, so without this ``verso -v``
    # would give DEBUG in verso-app.log but INFO in verso-elastix.log — exactly
    # the file you want detail in when debugging registration.
    os.environ["VERSO_LOG_LEVEL"] = _level_token(resolved)

    formatter = logging.Formatter(_LOG_FORMAT)

    file_handler = RotatingFileHandler(
        log_file, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # In a windowed (pythonw) build sys.stderr can be None; only stream when a
    # real stderr exists. Never stdout — it is the elastix worker's IPC channel.
    if console and sys.stderr is not None:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    # Send ``warnings.warn`` to the ``py.warnings`` logger, and so to the root handlers.
    logging.captureWarnings(True)

    _configured = True
    _log_file_path = log_file
    logging.getLogger(__name__).debug(
        "Logging configured: file=%s level=%s", log_file, logging.getLevelName(resolved)
    )
    return log_file
