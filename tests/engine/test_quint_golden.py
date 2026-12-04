"""Golden output of the QuickNII/VisuAlign writers for every supported atlas.

Pins what the writers produce, so a refactor of how they find the atlas shape
and target cannot change a file silently. Regenerate only when an output change
is intended:

    UPDATE_QUINT_GOLDEN=1 uv run pytest tests/engine/test_quint_golden.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from verso.engine.constants import SUPPORTED_ATLASES
from verso.engine.io.quint_io import save_quicknii, save_quicknii_xml, save_visualign
from verso.engine.model.alignment import Alignment, ControlPoint
from verso.engine.model.project import AtlasRef, Project, Section

_GOLDEN_DIR = Path(__file__).parent / "quint_golden"

_WRITERS = {
    "quicknii.json": save_quicknii,
    "quicknii.xml": save_quicknii_xml,
    "visualign.json": save_visualign,
}


def _project(atlas_name: str, shape: tuple[int, int, int]) -> Project:
    """One registered coronal section with a control point, plus one unaligned."""
    ap, dv, lr = shape
    plane = [0.0, ap * 0.4, dv, float(lr), 0.0, 0.0, 0.0, 0.0, -float(dv)]
    aligned = Section(
        id="s001",
        slice_index=3,
        original_path="images/brain_03.tif",
        thumbnail_path="",
        resolution_thumbnail_wh=(400, 300),
        alignment=Alignment.from_plane(plane),
    )
    aligned.warp.control_points = [ControlPoint(src_x=100.0, src_y=80.0, dst_x=110.0, dst_y=75.0)]
    unaligned = Section(
        id="s002",
        slice_index=4,
        original_path="images/brain_04.tif",
        thumbnail_path="",
        resolution_thumbnail_wh=(400, 300),
    )
    return Project(name="golden", atlas=AtlasRef(name=atlas_name), sections=[aligned, unaligned])


def _normalised(path: Path) -> bytes:
    # Line endings differ by platform for the JSON writers (text-mode writes) and
    # by checkout for the golden files; the XML writer always writes CRLF. Only
    # whole CRLFs are folded, so a stray or doubled CR still fails.
    return path.read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.parametrize("atlas", SUPPORTED_ATLASES, ids=lambda a: a.name)
@pytest.mark.parametrize("suffix", list(_WRITERS))
def test_writer_output_is_unchanged(tmp_path: Path, atlas, suffix: str):
    out = tmp_path / f"out.{suffix}"
    _WRITERS[suffix](_project(atlas.name, atlas.shape), out)

    golden = _GOLDEN_DIR / f"{atlas.name}.{suffix}"
    if os.environ.get("UPDATE_QUINT_GOLDEN"):
        golden.parent.mkdir(exist_ok=True)
        golden.write_bytes(_normalised(out))
    assert golden.exists(), f"Missing {golden}; generate it with UPDATE_QUINT_GOLDEN=1"
    assert _normalised(out) == _normalised(golden)
