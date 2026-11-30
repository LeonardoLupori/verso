"""Shared fixtures for GUI tests.

One ``QApplication`` lives for the whole GUI test session; the fixture is
autouse, so tests don't request it. Test modules used to create their own in
module-scoped fixtures: the first module's application was destroyed when that
module finished and a second one created later, so widgets made under the first
one outlived it. Tearing those down at interpreter exit segfaulted the run intermittently,
after every test had passed (exit code 139 on CI).
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QApplication

# Module-level so the application outlives every fixture and test module.
_APP: QApplication | None = None


@pytest.fixture(scope="session", autouse=True)
def _session_qapp() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP
