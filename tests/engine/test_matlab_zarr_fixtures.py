"""Golden Zarr v3 fixtures for the MATLAB port's Zarr reader.

The MATLAB port reads BrainGlobe atlasapi v3 atlas volumes (Zarr v3) with its
own reader, ``matlab/+verso/private/readZarrArray.m``. This module writes small
arrays with the reference ``zarr`` library into ``matlab/tests/fixtures/zarr/``
together with their expected contents (``cases.json``); ``matlab/tests/tZarr.m``
reads them and asserts the MATLAB reader returns exactly those contents.

The cases cover what the reader must handle: partial edge chunks, chunks that
were never written (they hold the fill value), zstd and uncompressed chunks,
big-endian data, signed / unsigned / float types, 1-D and 2-D arrays, and the
"v2" chunk key encoding.

In normal mode this test asserts the committed stores still read back, with
``zarr``, as the expected contents. Regenerate after changing ``CASES``::

    UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_zarr_fixtures.py

then re-run the MATLAB suite (``runtests('matlab/tests')``) and commit the
fixtures.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BytesCodec, ZstdCodec

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "matlab" / "tests" / "fixtures" / "zarr"
MANIFEST = FIXTURE_DIR / "cases.json"


def _uint32_edges() -> np.ndarray:
    a = (np.arange(5 * 7 * 9, dtype=np.uint64) * 2654435761 % 2**32).astype(np.uint32)
    a = a.reshape(5, 7, 9)
    a[0:2, 0:3, 0:4] = 0  # == fill value: chunk (0, 0, 0) is never written
    return a


def _uint8_fill7() -> np.ndarray:
    a = (np.arange(15) % 251).astype(np.uint8).reshape(3, 5)
    a[2:3, 4:5] = 7  # == fill value: edge chunk (1, 2) is never written
    return a


# name -> (data, chunks, create_array kwargs, chunk files that must be absent)
CASES: dict[str, tuple[np.ndarray, tuple[int, ...], dict, list[str]]] = {
    "uint32_edges": (
        _uint32_edges(),
        (2, 3, 4),
        {"compressors": [ZstdCodec(level=3)], "fill_value": 0},
        ["c/0/0/0"],
    ),
    "uint16_bigendian": (
        (np.arange(6 * 4 * 5) * 37 % 65536).astype(np.uint16).reshape(6, 4, 5),
        (4, 4, 4),
        {"serializer": BytesCodec(endian="big"), "compressors": [ZstdCodec(level=3)]},
        [],
    ),
    "uint8_uncompressed_fill7": (
        _uint8_fill7(),
        (2, 2),
        {"compressors": None, "fill_value": 7},
        ["c/1/2"],
    ),
    "int16_1d": (
        (np.arange(10) * -1234 + 5000).astype(np.int16),
        (4,),
        {"compressors": [ZstdCodec(level=3)]},
        [],
    ),
    "float32_2d": (
        (np.arange(12) * 0.25 - 1.5).astype(np.float32).reshape(3, 4),
        (3, 4),
        {"compressors": [ZstdCodec(level=3)]},
        [],
    ),
    "uint8_v2_keys": (
        np.arange(16, dtype=np.uint8).reshape(4, 4) + 1,
        (2, 2),
        {
            "compressors": [ZstdCodec(level=3)],
            "chunk_key_encoding": {"name": "v2", "separator": "."},
        },
        [],
    ),
}


def _manifest() -> list[dict]:
    return [
        {
            "name": name,
            "dtype": str(data.dtype),
            "shape": list(data.shape),
            # Flat, C order. Float values here are exact in JSON.
            "values": data.ravel().tolist(),
        }
        for name, (data, _chunks, _kwargs, _absent) in CASES.items()
    ]


def _create_array(store, data: np.ndarray, chunks: tuple[int, ...], kwargs: dict) -> zarr.Array:
    """The empty Zarr v3 array a case is written into."""
    return zarr.create_array(
        store=store, shape=data.shape, dtype=data.dtype, chunks=chunks, zarr_format=3, **kwargs
    )


def _write_fixtures() -> None:
    if FIXTURE_DIR.exists():
        shutil.rmtree(FIXTURE_DIR)
    FIXTURE_DIR.mkdir(parents=True)
    for name, (data, chunks, kwargs, _absent) in CASES.items():
        arr = _create_array(str(FIXTURE_DIR / name), data, chunks, kwargs)
        arr[...] = data
    MANIFEST.write_text(json.dumps(_manifest(), indent=1) + "\n", encoding="utf-8")


def test_zarr_fixtures_read_back_as_expected():
    if os.environ.get("UPDATE_PARITY_FIXTURES") == "1":
        _write_fixtures()

    assert json.loads(MANIFEST.read_text(encoding="utf-8")) == _manifest(), (
        "Zarr fixture manifest is stale; regenerate with UPDATE_PARITY_FIXTURES=1"
    )
    for name, (data, chunks, kwargs, absent) in CASES.items():
        arr = zarr.open_array(str(FIXTURE_DIR / name), mode="r")
        # The store is laid out as CASES says: chunk grid, codecs, key encoding.
        expected = _create_array(zarr.storage.MemoryStore(), data, chunks, kwargs)
        assert arr.metadata.to_dict() == expected.metadata.to_dict(), (
            f"{name}: fixture is stale; regenerate with UPDATE_PARITY_FIXTURES=1"
        )
        assert arr.dtype == data.dtype, name
        np.testing.assert_array_equal(arr[...], data, err_msg=name)
        for key in absent:
            assert not (FIXTURE_DIR / name / key).exists(), f"{name}: {key} was written"
