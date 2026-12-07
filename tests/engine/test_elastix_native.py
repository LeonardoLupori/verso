"""The automatic registration on the real elastix.

Everything else replaces elastix by a known deformation. Here the real library
registers a synthetic section, which checks what a fake cannot: that elastix
accepts the parameter map (two image terms and the manual-point term), and that
the fitted transform is read back with the right sign and axes. It runs in a
subprocess because the optimizer segfaults under pytest's output capture, and
once for all cases because loading elastix takes about half a minute. For that
reason it is marked ``slow`` and skipped by default: run it with
``uv run pytest -m slow`` whenever ``engine/elastix.py`` changes.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

_SCRIPT = """
import json
import numpy as np
import scipy.spatial  # itk must load after scipy, as in the worker (serve)
from verso.engine import elastix
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.elastix import ElastixParams

h, w = 160, 240
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

def blobs(dx=0.0, dy=0.0):
    out = np.zeros((h, w), np.float32)
    for cx, cy, s in [(60, 50, 18), (170, 60, 22), (120, 115, 25), (50, 120, 14), (200, 125, 16)]:
        out += np.exp(-(((xx - cx - dx) / s) ** 2 + ((yy - cy - dy) / s) ** 2))
    return out * 200 + 20

template = blobs()
section = blobs(dx=6.0, dy=-4.0)  # the tissue sits 6 px right and 4 px up of the atlas
labels = (template > 80).astype(np.int32) + (template > 150)
anchoring = [0.0, 264.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]  # a coronal plane, 47.5 um px
shifts = {}
for similarity in ("atlas+labels", "atlas", "labels"):
    for manual in ([], [ControlPoint(120.0, 115.0, 126.0, 111.0)]):
        result = elastix.register_section(
            section, template, labels, anchoring, (528, 320, 456), 25.0,
            manual_cps=manual,
            params=ElastixParams(similarity=similarity, grid_spacing_um=3000.0),
        )
        moved = [[p.dst_x - p.src_x, p.dst_y - p.src_y] for p in result.control_points]
        name = similarity + (" with a manual point" if manual else "")
        shifts[name] = [len(moved), *np.median(moved, axis=0).tolist(), result.info.fell_back]

def median_shift(result, near=None):
    moved = np.array(
        [[p.dst_x - p.src_x, p.dst_y - p.src_y] for p in result.control_points
         if near is None or np.hypot(p.src_x - near[0], p.src_y - near[1]) < 40]
    )
    return [len(moved), *np.median(moved, axis=0).tolist(), result.info.fell_back]

# The same section at twice the working resolution, on the same registration grid.
h, w = 320, 480
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / 2
double = elastix.register_section(
    blobs(dx=6.0, dy=-4.0), template, labels, anchoring, (528, 320, 456), 25.0,
    params=ElastixParams(grid_spacing_um=3000.0),
)
# A section that matches the atlas, and a manual point that says otherwise.
pulled = elastix.register_section(
    template, template, labels, anchoring, (528, 320, 456), 25.0,
    manual_cps=[ControlPoint(120.0, 115.0, 130.0, 115.0)],
    params=ElastixParams(
        grid_spacing_um=3000.0, manual_points_weight=5.0, exclusion_radius_um=0.0,
        fold_guard=False,
    ),
)
print("RESULT" + json.dumps(
    {"shifts": shifts, "double": median_shift(double), "pulled": median_shift(pulled, (120, 115))}
))
"""


@pytest.mark.slow
def test_real_elastix_recovers_a_known_shift_with_every_similarity():
    pytest.importorskip("itk")

    run = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=600, check=False
    )

    assert run.returncode == 0, run.stderr[-2000:]
    (line,) = [line for line in run.stdout.splitlines() if line.startswith("RESULT")]
    results = json.loads(line.removeprefix("RESULT"))
    assert len(results["shifts"]) == 6
    for name, (n_points, dx, dy, fell_back) in results["shifts"].items():
        assert n_points > 10, name
        assert not fell_back, name
        # Automatic points sit where the tissue is: 6 px right, 4 px up. The
        # tolerance is for the region map alone, which has three levels here.
        assert (dx, dy) == pytest.approx((6.0, -4.0), abs=2.0), name

    # Twice the working resolution: the same shift is twice as many pixels. This
    # is the case where a working pixel is not a registration-grid pixel.
    n_points, dx, dy, _ = results["double"]
    assert n_points > 10
    assert (dx, dy) == pytest.approx((12.0, -8.0), abs=2.0)

    # A manual point 10 px right of where the images agree pulls its
    # neighbourhood to the right, not to the left.
    n_points, dx, _dy, _ = results["pulled"]
    assert n_points > 0
    assert dx > 3.0
