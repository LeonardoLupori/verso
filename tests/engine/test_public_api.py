"""Guards for the lazy ``verso.engine`` facade (PEP 562 ``__getattr__``).

The facade resolves each public name to its submodule on first access instead
of importing everything eagerly (which pulled ``scipy.spatial`` in at GUI
startup). These tests ensure the lazy table stays honest: every advertised name
resolves, the table and ``__all__`` agree, unknown names still raise, and the
import itself stays light.
"""

import subprocess
import sys

import pytest

import verso.engine as engine


def test_every_public_name_resolves_to_the_symbol_its_module_defines():
    """Each name is a class or function of that name, defined under the listed module."""
    for name, module_path in engine._EXPORTS.items():
        obj = getattr(engine, name)
        assert obj.__name__ == name
        # Its own record of where it was defined, not another lookup in the table.
        assert obj.__module__ == module_path or obj.__module__.startswith(module_path + ".")


def test_all_and_exports_are_in_sync():
    """``__all__`` and the lazy ``_EXPORTS`` table cover exactly the same names."""
    assert set(engine.__all__) == set(engine._EXPORTS)
    assert len(engine.__all__) == len(set(engine.__all__))


def test_dir_lists_public_api(monkeypatch):
    # Names already resolved are cached in the module and would be listed anyway.
    for name in engine._EXPORTS:
        monkeypatch.delitem(vars(engine), name, raising=False)
    assert set(dir(engine)) >= set(engine.__all__)


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError, match="does_not_exist"):
        engine.does_not_exist  # noqa: B018


def test_importing_the_facade_loads_no_heavy_dependency():
    """``import verso.engine`` must not pull in the libraries its exports need.

    Run in a new interpreter: this process has long since imported them.
    """
    heavy = ["scipy.spatial", "cv2", "itk", "tifffile", "brainglobe_atlasapi"]
    code = (
        "import sys, verso.engine\n"
        f"print(','.join(m for m in {heavy!r} if m in sys.modules))\n"
        # The first access is what loads a submodule.
        "verso.engine.warp_overlay\n"
        "print('scipy.spatial' in sys.modules)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.splitlines() == ["", "True"]
