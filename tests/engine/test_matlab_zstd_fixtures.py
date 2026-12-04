"""Golden zstd fixtures for the MATLAB port's pure-MATLAB zstd decoder.

BrainGlobe atlasapi v3 stores atlas volumes as zstd-compressed Zarr v3 arrays,
and MATLAB has no built-in zstd decoder, so the MATLAB port carries its own
(``matlab/+verso/private/zstdDecompress.m``). It is checked against frames
produced by the reference zstd library (via ``numcodecs``):

- Each case's payload comes from a small deterministic generator, implemented
  identically here and in ``matlab/tests/tZstd.m``, so only the *compressed*
  frames are committed (``matlab/tests/fixtures/zstd/``), not the payloads.
- In normal mode this test asserts every committed frame still decodes, with
  the reference library, to its generator's payload, and that the manifest
  matches ``CASES``.
- ``tZstd.m`` regenerates each payload in MATLAB and asserts the MATLAB decoder
  reproduces it byte for byte.

The cases span levels and payload shapes so that every part of the format is
exercised: raw/RLE/compressed blocks, multi-block frames, raw/RLE/Huffman/
treeless literals with 1 and 4 streams, predefined/RLE/FSE/repeat sequence
tables, overlapping matches and repeat offsets, checksums, concatenated and
skippable frames.

Regenerate after changing ``CASES`` or a generator::

    UPDATE_PARITY_FIXTURES=1 uv run pytest tests/engine/test_matlab_zstd_fixtures.py

then re-run the MATLAB suite (``runtests('matlab/tests')``) and commit the
fixtures.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
from numcodecs import Zstd

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "matlab" / "tests" / "fixtures" / "zstd"
MANIFEST = FIXTURE_DIR / "cases.json"

# Magic, single-segment header with content size 0, one empty last raw block.
_EMPTY_FRAME = bytes.fromhex("28b52ffd2000010000")

_VOCAB = ["atlas", "brain", "section", "verso", "zarr", "chunk", "region", "voxel"]
_LABELS = [0, 997, 8, 567, 614454277, 1009, 0, 315]

# (name, [(generator, n), ...], level, checksum). More than one part means one
# frame per part, concatenated, with a skippable frame between them. Names
# ending in "_nosize" have the frame content size stripped from the header.
CASES: list[tuple[str, list[tuple[str, int]], int, bool]] = [
    ("zeros_0", [("zeros", 0)], 3, False),
    ("zeros_1", [("zeros", 1)], 3, False),
    ("zeros_1000", [("zeros", 1000)], 3, False),
    ("zeros_300000", [("zeros", 300000)], 3, False),
    ("ramp_300", [("ramp", 300)], 3, False),
    ("ramp_70000_l1", [("ramp", 70000)], 1, False),
    ("ramp_70000_l19", [("ramp", 70000)], 19, False),
    ("noise_1", [("noise", 1)], 3, False),
    ("noise_200", [("noise", 200)], 3, False),
    ("noise_20000", [("noise", 20000)], 3, False),
    ("noise_20000_fast", [("noise", 20000)], -5, False),
    ("words_50", [("words", 50)], 3, False),
    ("words_5000", [("words", 5000)], 3, False),
    ("words_5000_l19", [("words", 5000)], 19, False),
    ("words_5000_checksum", [("words", 5000)], 3, True),
    ("words_300000_l1", [("words", 300000)], 1, False),
    ("words_300000_l3", [("words", 300000)], 3, False),
    ("words_300000_l19", [("words", 300000)], 19, False),
    ("labels_200000_l3", [("labels", 200000)], 3, False),
    ("labels_200000_l19", [("labels", 200000)], 19, False),
    ("concat_skippable", [("words", 500), ("zeros", 10)], 3, False),
    ("zeros_3000000", [("zeros", 3000000)], 3, False),
    ("labels_2000000_l3", [("labels", 2000000)], 3, False),
    ("skewed_200", [("skewed", 200)], 3, False),
    ("skewed_100000_l3", [("skewed", 100000)], 3, False),
    ("skewed_100000_l19", [("skewed", 100000)], 19, False),
    ("noisyrepeat_10000", [("noisyrepeat", 10000)], 3, False),
    ("runs_200000_l19", [("runs", 200000)], 19, False),
    ("debruijn_256", [("debruijn", 256)], 3, False),
    ("zeros_300000_nosize", [("zeros", 300000)], 3, False),
    ("words_5000_nosize", [("words", 5000)], 3, True),
]


def _lcg(count: int) -> list[int]:
    """x <- (75 x + 74) mod 65537 from x = 12345 (exact in MATLAB doubles)."""
    out, x = [], 12345
    for _ in range(count):
        x = (75 * x + 74) % 65537
        out.append(x)
    return out


def generate(kind: str, n: int) -> bytes:
    """Deterministic payload of N bytes; mirrored by tZstd.m's iGenerate."""
    if kind == "zeros":
        return bytes(n)
    if kind == "ramp":
        return bytes(i % 256 for i in range(n))
    if kind == "noise":
        return bytes(x % 256 for x in _lcg(n))
    if kind == "words":
        tokens = [_VOCAB[x % 8] for x in _lcg(n // 4 + 1)]
        return " ".join(tokens).encode("ascii")[:n]
    if kind == "skewed":
        # Letters a..h, heavily skewed: Huffman-friendly, few long matches.
        return bytes(97 + (x % 255 + 1).bit_length() - 1 for x in _lcg(n))
    if kind == "noisyrepeat":
        # A noise block, then the same block again: raw literals + one long match.
        half = generate("noise", n // 2)
        return (half + half).ljust(n, b"\x00")
    if kind == "runs":
        # A noise block repeated, separated by runs of "a" of varying length,
        # so every literal is "a" (RLE literals).
        base = generate("noise", 100)
        out = bytearray()
        for x in _lcg(n // 100 + 1):
            out += base + b"a" * (x % 50 + 1)
            if len(out) >= n:
                break
        return bytes(out[:n])
    if kind == "debruijn":
        # De Bruijn sequence B(4, 4) over bytes 0..3: Huffman-friendly but no
        # repeated 4-byte substring, so no matches (literal-only block) and,
        # with only 4 symbols, directly stored Huffman weights.
        seq: list[int] = []
        w = [-1]
        while w:
            w[-1] += 1
            if 4 % len(w) == 0:
                seq.extend(w)
            m = len(w)
            while len(w) < 4:
                w.append(w[len(w) - m])
            while w and w[-1] == 3:
                w.pop()
        return bytes(seq[:n])
    if kind == "labels":
        if n % 4:
            raise ValueError("labels payload size must be a multiple of 4")
        k = np.arange(n // 4)
        values = np.asarray(_LABELS, dtype=np.uint32)[(k // 41 + k // 1000) % 8]
        return values.astype("<u4").tobytes()
    raise ValueError(f"unknown generator {kind!r}")


def _skippable(payload: bytes) -> bytes:
    return struct.pack("<II", 0x184D2A50, len(payload)) + payload


def _strip_content_size(frame: bytes, size: int) -> bytes:
    """Rewrite a frame header to omit Frame_Content_Size (adds a window size)."""
    fhd = frame[4]
    single = (fhd >> 5) & 1
    dict_len = (0, 1, 2, 4)[fhd & 3]
    dict_start = 5 + (0 if single else 1)
    dict_id = frame[dict_start : dict_start + dict_len]
    blocks_start = dict_start + dict_len + (single, 2, 4, 8)[fhd >> 6]
    # Window_Descriptor with mantissa 0: window = 2^(10 + exponent) >= size.
    exponent = max(0, (max(size, 1) - 1).bit_length() - 10)
    new_fhd = fhd & 0x07  # keep checksum + dict-ID flags; no FCS, not single-segment
    return frame[:4] + bytes([new_fhd, exponent << 3]) + dict_id + frame[blocks_start:]


def _restore_content_size(frame: bytes, size: int) -> bytes:
    """Inverse of :func:`_strip_content_size`: a single-segment frame with a 4-byte size."""
    fhd = frame[4]
    dict_len = (0, 1, 2, 4)[fhd & 3]
    dict_id = frame[6 : 6 + dict_len]  # after the 1-byte Window_Descriptor
    new_fhd = (2 << 6) | (1 << 5) | (fhd & 0x07)  # 4-byte FCS, single segment
    return (
        frame[:4] + bytes([new_fhd]) + dict_id + size.to_bytes(4, "little") + frame[6 + dict_len :]
    )


def _encode_case(name, parts, level, checksum) -> bytes:
    codec = Zstd(level=level, checksum=checksum)
    frames = []
    for kind, n in parts:
        frame = bytes(codec.encode(generate(kind, n)))
        if name.endswith("_nosize"):
            frame = _strip_content_size(frame, n)
        frames.append(frame)
    return _skippable(b"verso").join(frames)


def _expected(parts) -> bytes:
    return b"".join(generate(kind, n) for kind, n in parts)


def _manifest() -> list[dict]:
    return [
        {
            "name": name,
            "file": f"{name}.zst",
            "parts": [{"generator": kind, "n": n} for kind, n in parts],
            "level": level,
            "checksum": checksum,
        }
        for name, parts, level, checksum in CASES
    ]


def _write_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIXTURE_DIR.glob("*.zst"):
        old.unlink()
    for name, parts, level, checksum in CASES:
        (FIXTURE_DIR / f"{name}.zst").write_bytes(_encode_case(name, parts, level, checksum))
    MANIFEST.write_text(json.dumps(_manifest(), indent=2) + "\n", encoding="utf-8")


def test_zstd_fixtures_decode_to_generated_payloads():
    if os.environ.get("UPDATE_PARITY_FIXTURES") == "1":
        _write_fixtures()

    assert json.loads(MANIFEST.read_text(encoding="utf-8")) == _manifest(), (
        "zstd fixture manifest is stale; regenerate with UPDATE_PARITY_FIXTURES=1"
    )
    codec = Zstd()
    for name, parts, _level, _checksum in CASES:
        data = (FIXTURE_DIR / f"{name}.zst").read_bytes()
        if name.endswith("_nosize"):
            # numcodecs needs the content size, which these frames lack: check
            # the header says so, then put a size back to decode the blocks.
            # (Not compared with a fresh encoding: zstd's compressed bytes may
            # change between library versions.)
            assert data[4] >> 5 == 0, name  # no content size, not single-segment
            ((kind, n),) = parts
            assert bytes(codec.decode(_restore_content_size(data, n))) == generate(kind, n), name
            continue
        # numcodecs decodes one frame at a time; split on the skippable frames.
        decoded = b""
        rest = data
        while rest:
            if struct.unpack_from("<I", rest)[0] == 0x184D2A50:
                size = struct.unpack_from("<I", rest, 4)[0]
                rest = rest[8 + size :]
                continue
            frame_len = _frame_length(rest)
            frame = rest[:frame_len]
            if frame == _EMPTY_FRAME:
                pass  # numcodecs rejects empty outputs; the frame itself is valid
            else:
                decoded += bytes(codec.decode(frame))
            rest = rest[frame_len:]
        assert decoded == _expected(parts), name


def _frame_length(data: bytes) -> int:
    """Length of the first zstd frame in DATA (header + blocks + checksum)."""
    fhd = data[4]
    fcs_flag, single, checksum, dict_flag = fhd >> 6, (fhd >> 5) & 1, (fhd >> 2) & 1, fhd & 3
    pos = 5 + (0 if single else 1) + (0, 1, 2, 4)[dict_flag]
    pos += (single, 2, 4, 8)[fcs_flag]
    while True:
        hdr = int.from_bytes(data[pos : pos + 3], "little")
        last, btype, size = hdr & 1, (hdr >> 1) & 3, hdr >> 3
        pos += 3 + (1 if btype == 1 else size)
        if last:
            return pos + 4 * checksum
