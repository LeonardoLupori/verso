"""Golden BrainGlobe v3 atlas cache for the MATLAB port's atlas loader.

The MATLAB port finds and reads BrainGlobe atlasapi v3 atlases itself
(``resolveAtlasManifest.m`` / ``loadAtlasVolume.m``). This module writes a tiny
fake atlas, laid out exactly like a v3 cache, to
``matlab/tests/fixtures/brainglobe/`` (the BrainGlobe directory) plus its
expected contents (``expected.json``), and checks that the **real**
``brainglobe_atlasapi`` loads it offline with those contents -- so the fixture
is a genuine v3 cache. ``matlab/tests/tAtlasLoading.m`` asserts the MATLAB
loader returns the same volumes and colours from it.

The fixture exercises: choosing the newest of two cached versions (the older
one is deliberately broken), choosing the pyramid level matching the atlas
resolution (the other level has no chunk data, so picking it would fail),
terminology CSV parsing (a quoted comma in a name, a hex colour missing its
leading zero), and a uint32 region id above 2^16.

Regenerate after changing it::

    UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_atlas_fixture.py

then re-run the MATLAB suite (``runtests('matlab/tests')``) and commit the
fixture.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import zarr
from brainglobe_atlasapi import BrainGlobeAtlas
from zarr.codecs import ZstdCodec

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "matlab" / "tests" / "fixtures" / "brainglobe"
CACHE = FIXTURE_DIR / "brainglobe-atlasapi"
EXPECTED = FIXTURE_DIR / "expected.json"

ATLAS = "verso_fixture_mouse_50um"
SHAPE = (6, 4, 5)  # (AP, DV, LR) at 50 um
RES_UM = 50.0

TERMINOLOGY_CSV = (
    "identifier,parent_identifier,annotation_value,name,abbreviation,"
    "color_hex_triplet,root_identifier_path\n"
    "997,,997,root,root,#FFFFFF,[997]\n"
    '8,997,8,"Grey matter, basic",grey,#BFDAE3,"[997, 8]"\n'
    '614454277,8,614454277,Big id region,BIG,#19399,"[997, 8, 614454277]"\n'
)


def _annotation() -> np.ndarray:
    a = np.zeros(SHAPE, dtype=np.uint32)
    a[1:5, 1:3, 1:4] = 8
    a[2:4, 1:3, 2:4] = 614454277
    a[0, 0, 0] = 997
    return a


def _template() -> np.ndarray:
    return (np.arange(np.prod(SHAPE)) * 7 % 400).astype(np.uint16).reshape(SHAPE)


def _ome_attrs(levels: list[tuple[str, float]]) -> dict:
    axis = [{"name": n, "type": "space", "unit": "millimeter"} for n in ("z", "y", "x")]
    return {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "name": "/",
                    "axes": axis,
                    "datasets": [
                        {
                            "path": path,
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [mm, mm, mm]},
                                {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                            ],
                        }
                        for path, mm in levels
                    ],
                }
            ],
        }
    }


def _write_store(path: Path, full_res: np.ndarray) -> None:
    """Two levels: s0 at 25 um (metadata only: never downloaded), s1 at 50 um."""
    group = zarr.create_group(
        store=str(path), zarr_format=3, attributes=_ome_attrs([("s0", 0.025), ("s1", 0.05)])
    )
    fine = np.repeat(np.repeat(np.repeat(full_res, 2, 0), 2, 1), 2, 2)
    for name, data in (("s0", fine), ("s1", full_res)):
        arr = group.create_array(
            name,
            shape=data.shape,
            dtype=data.dtype,
            chunks=(4, 4, 4),
            compressors=[ZstdCodec(level=3)],
            dimension_names=("z", "y", "x"),
        )
        arr[...] = data
    shutil.rmtree(path / "s0" / "c")  # like a level Python has not fetched yet


def _manifest(version: str) -> dict:
    v = version.replace(".", "_")
    ref = lambda kind, name: {  # noqa: E731
        "name": name,
        "version": version,
        "location": f"/{kind}/{name}/{v}",
    }
    template = ref("templates", "verso_fixture-template")
    terminology = ref("terminologies", "verso_fixture-terminology")
    return {
        "name": "verso_fixture_mouse",
        "location": f"/atlases/{ATLAS}/{v}",
        "citation": "VERSO test fixture",
        "atlas_link": "",
        "species": "Mus musculus",
        "symmetric": True,
        "resolution": [RES_UM] * 3,
        "orientation": "asr",
        "version": version,
        "shape": list(SHAPE),
        "additional_references": [],
        "atlas_packager": None,
        "coordinate_space": {
            **ref("coordinate-spaces", "verso_fixture-space"),
            "template": template,
        },
        "terminology": terminology,
        "annotation_set": {
            **ref("annotation-sets", "verso_fixture-annotation"),
            "template": template,
            "terminology": terminology,
        },
        "template": template,
    }


def _write_fixture() -> None:
    if FIXTURE_DIR.exists():
        shutil.rmtree(FIXTURE_DIR)
    CACHE.mkdir(parents=True)
    (CACHE / "remote.txt").write_text("s3://brainglobe/atlas\n", encoding="utf-8")

    for version in ("3.0", "3.1"):
        manifest = _manifest(version)
        if version == "3.0":
            # Older version: points at assets that do not exist, so a loader
            # that picks it instead of the newest fails loudly.
            manifest["annotation_set"]["location"] = "/annotation-sets/missing/3_0"
        d = CACHE / "atlases" / ATLAS / version.replace(".", "_")
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    term = CACHE / "terminologies" / "verso_fixture-terminology" / "3_1"
    term.mkdir(parents=True)
    (term / "terminology.csv").write_bytes(TERMINOLOGY_CSV.encode("utf-8"))
    # Only files: git does not keep empty folders (the coordinate-space and
    # mesh folders of a real cache are not needed to load the volumes).

    ann = CACHE / "annotation-sets" / "verso_fixture-annotation" / "3_1"
    _write_store(ann / "annotations_compressed.ome.zarr", _annotation())
    tpl = CACHE / "templates" / "verso_fixture-template" / "3_1"
    _write_store(tpl / "template.ome.zarr", _template())

    expected = {
        "atlas": ATLAS,
        "shape": list(SHAPE),
        "resolution_um": RES_UM,
        "annotation": _annotation().ravel().tolist(),  # flat, C order
        "template": _template().ravel().tolist(),
        "colors": {"997": [255, 255, 255], "8": [191, 218, 227], "614454277": [1, 147, 153]},
    }
    EXPECTED.write_text(json.dumps(expected) + "\n", encoding="utf-8")


def test_atlas_fixture_is_a_valid_brainglobe_v3_cache():
    if os.environ.get("UPDATE_PARITY_FIXTURES") == "1":
        _write_fixture()

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    before = sorted(p for p in FIXTURE_DIR.rglob("*"))
    atlas = BrainGlobeAtlas(ATLAS, brainglobe_dir=FIXTURE_DIR, check_latest=False)

    assert atlas.metadata["version"] == "3.1"
    assert tuple(atlas.resolution) == (RES_UM,) * 3
    np.testing.assert_array_equal(atlas.annotation, _annotation())
    np.testing.assert_array_equal(atlas.template, _template())
    colors = {str(k): list(v["rgb_triplet"]) for k, v in atlas.structures.items()}
    assert colors == expected["colors"]
    assert expected["annotation"] == _annotation().ravel().tolist()
    assert expected["template"] == _template().ravel().tolist()
    # Loading must not have downloaded or written anything.
    assert sorted(p for p in FIXTURE_DIR.rglob("*")) == before
