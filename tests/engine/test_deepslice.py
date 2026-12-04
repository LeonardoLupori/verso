"""Tests for DeepSlice proposal generation (``verso.engine.deepslice``).

DeepSlice itself never runs here. ``_fake_deepslice`` replaces the child
process and writes the predictions file DeepSlice would; ``_run_script_on_fake_deepslice``
runs the real child script in-process against a fake ``DeepSlice`` package.
"""

import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from fakes import make_section
from verso.engine import deepslice
from verso.engine.anchoring import anchoring_center, reset_in_progress_to_default_proposals
from verso.engine.cancel import Cancelled
from verso.engine.deepslice import (
    DeepSliceError,
    DeepSliceOptions,
    DeepSliceRunResult,
    DeepSliceSectionSuggestion,
    apply_deepslice_suggestions,
    deepslice_unsupported_reason,
    run_deepslice_suggestions,
)
from verso.engine.model.alignment import AlignmentStatus, ControlPoint
from verso.engine.model.project import AtlasRef, ChannelSpec, Project, Section


def _plane(k: float) -> list[float]:
    """A valid (non-degenerate) anchoring whose values all scale with ``k``."""
    return [k, k, k, k, 0.0, 0.0, 0.0, k, 0.0]


def _bare_project(indices: list[int], **section_kwargs) -> Project:
    """Sections s001… at slice ``indices`` with no image on disk.

    Enough for everything that only reads or writes anchorings.
    """
    sections = [
        make_section(f"s{i + 1:03d}", index, work=(100, 80), **section_kwargs)
        for i, index in enumerate(indices)
    ]
    return Project(name="deep", atlas=AtlasRef(name="allen_mouse_25um"), sections=sections)


def _project(tmp_path: Path, indices: list[int], names: list[str] | None = None) -> Project:
    """Sections s001… at slice ``indices``, each with a 100×80 PNG on disk.

    The PNGs are named ``s001.png``… or, when given, ``names``. Thumbnails go
    under ``tmp_path`` so staging writes nothing into the repo.
    """
    project = _bare_project(indices)
    for i, section in enumerate(project.sections):
        image = tmp_path / (names[i] if names else f"{section.id}.png")
        Image.new("RGB", (100, 80)).save(image)
        section.original_path = str(image)
        section.thumbnail_path = str(tmp_path / "thumbnails" / f"{section.id}.ome.tif")
    return project


def _suggest(section_id: str, anchoring: list[float]) -> DeepSliceSectionSuggestion:
    return DeepSliceSectionSuggestion(
        filename=f"{section_id}.png", section_id=section_id, anchoring=anchoring
    )


def _fake_deepslice(monkeypatch, *, rows=None, completed=None) -> list[SimpleNamespace]:
    """Replace the DeepSlice child process; return the list its runs are recorded in.

    Each run records the ``payload`` it was given and the staged PNGs it found:
    their ``names`` (sorted) and, per name, the ``images`` as arrays and their
    ``modes``.

    Args:
        rows: ``rows(names)`` returns the rows of the predictions file. By
            default each staged file gets its own valid plane.
        completed: ``(returncode, stdout, stderr)`` to end with, writing no
            predictions file. By default the run succeeds with stdout ``"ok"``.
    """
    runs: list[SimpleNamespace] = []

    def fake_run(args, _should_cancel):
        payload = json.loads(args[3])
        run = SimpleNamespace(payload=payload, names=[], images={}, modes={})
        for path in sorted(Path(payload["folder"]).glob("*.png")):
            with Image.open(path) as staged:
                run.names.append(path.name)
                run.modes[path.name] = staged.mode
                run.images[path.name] = np.asarray(staged).copy()
        runs.append(run)
        if completed is not None:
            return subprocess.CompletedProcess(args, *completed)
        predicted = (
            rows(run.names)
            if rows
            else [{"filename": n, "anchoring": _plane(k + 1.0)} for k, n in enumerate(run.names)]
        )
        Path(payload["output_base"]).with_suffix(".json").write_text(
            json.dumps({"slices": predicted})
        )
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(deepslice, "_run_subprocess", fake_run)
    return runs


# ---------------------------------------------------------------------------
# Which projects DeepSlice runs on
# ---------------------------------------------------------------------------


def test_deepslice_runs_on_coronal_ccf_projects():
    assert deepslice_unsupported_reason(_bare_project([1, 2])) is None


def test_deepslice_refuses_non_coronal_projects():
    project = _bare_project([1, 2])
    project.interpolation_axis = "ML"
    assert deepslice_unsupported_reason(project) == "DeepSlice supports coronal projects only."


def test_deepslice_refuses_atlases_outside_ccf_space(atlas_without_capabilities):
    project = _bare_project([1, 2])
    project.atlas = AtlasRef(name=atlas_without_capabilities.name)
    reason = deepslice_unsupported_reason(project)
    assert reason is not None and "CCFv3" in reason


def test_run_deepslice_refuses_before_starting(monkeypatch):
    project = _bare_project([1, 2])
    project.interpolation_axis = "DV"
    monkeypatch.setattr(
        "verso.engine.deepslice._copy_registration_images",
        lambda *a, **k: pytest.fail("staged images"),
    )
    monkeypatch.setattr(deepslice, "_run_subprocess", lambda *a: pytest.fail("started"))
    with pytest.raises(DeepSliceError, match="coronal"):
        run_deepslice_suggestions(project)


# ---------------------------------------------------------------------------
# Running: the predictions file and the ways a run fails
# ---------------------------------------------------------------------------


def test_run_deepslice_suggestions_reads_generated_json(tmp_path: Path, monkeypatch):
    project = _project(tmp_path, [1, 2])
    runs = _fake_deepslice(
        monkeypatch,
        rows=lambda names: [{"filename": names[0], "anchoring": [1, 2, 3, 4, 5, 6, 7, 8, 9]}],
    )

    result = run_deepslice_suggestions(project)

    assert runs[0].names == ["001_s001.png", "002_s002.png"]
    assert [(s.filename, s.section_id, s.anchoring) for s in result.suggestions] == [
        ("001_s001.png", "s001", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    ]
    assert result.stdout == "ok"


def test_a_row_without_a_usable_plane_is_dropped(tmp_path: Path, monkeypatch):
    project = _project(tmp_path, [1, 2, 3])
    _fake_deepslice(
        monkeypatch,
        rows=lambda names: [
            {"filename": names[0], "anchoring": [0.0] * 9},  # no plane
            {"filename": names[1], "anchoring": _plane(2.0)},
            {"filename": names[2], "anchoring": [1.0, 2.0, 3.0]},  # not 9 values
        ],
    )

    result = run_deepslice_suggestions(project)

    assert [s.section_id for s in result.suggestions] == ["s002"]


def test_a_child_that_cannot_start_fails_and_leaves_the_project_untouched(
    tmp_path: Path, monkeypatch
):
    project = _project(tmp_path, [1, 2])
    before = project.to_dict()

    def cannot_start(*args, **kwargs):
        raise OSError("missing")

    monkeypatch.setattr(deepslice, "_run_subprocess", cannot_start)

    with pytest.raises(DeepSliceError, match="Cannot start DeepSlice subprocess: missing"):
        run_deepslice_suggestions(project)

    # Staging built the working copies, but the project still names the same files.
    assert project.to_dict() == before


@pytest.mark.parametrize(
    ("completed", "message"),
    [
        (
            (1, "", "Traceback ...\nModuleNotFoundError: No module named 'DeepSlice'"),
            r"^DeepSlice is not installed\. Run: uv sync --extra deepslice$",
        ),
        ((3, "ignored", " boom \n"), r"^DeepSlice failed \(exit 3\):\nboom$"),
        ((3, "only stdout", ""), r"^DeepSlice failed \(exit 3\):\nonly stdout$"),
        ((0, "", ""), r"^DeepSlice did not write a JSON predictions file$"),
    ],
    ids=["not_installed", "failed_stderr", "failed_stdout", "no_predictions_file"],
)
def test_a_failed_run_says_why(tmp_path: Path, monkeypatch, completed, message):
    _fake_deepslice(monkeypatch, completed=completed)

    with pytest.raises(DeepSliceError, match=message):
        run_deepslice_suggestions(_project(tmp_path, [1, 2]))


# ---------------------------------------------------------------------------
# The child script, run in-process against a fake DeepSlice package
# ---------------------------------------------------------------------------


def _run_script_on_fake_deepslice(monkeypatch) -> list[tuple]:
    """Run the real child script in this process instead of a subprocess.

    ``DeepSlice`` is replaced by a package whose ``DSModel`` records the calls
    made on it (returned, without the temporary paths) and, on
    ``save_predictions(base)``, writes ``base + ".json"`` as DeepSlice does:
    one valid plane per image in the folder it predicted on. So the script and
    the payload VERSO builds for it are checked against each other; that the
    real DeepSlice has these methods remains an assumption.
    """
    calls: list[tuple] = []

    class DSModel:
        def __init__(self, species):
            calls.append(("DSModel", species))

        def predict(self, image_directory, ensemble=None, section_numbers=True):
            self.folder = Path(image_directory)
            calls.append(("predict", ensemble, section_numbers))

        def set_bad_sections(self, bad_sections):
            calls.append(("set_bad_sections", bad_sections))

        def propagate_angles(self):
            calls.append(("propagate_angles",))

        def enforce_index_order(self):
            calls.append(("enforce_index_order",))

        def enforce_index_spacing(self, section_thickness=None):
            calls.append(("enforce_index_spacing", section_thickness))

        def save_predictions(self, filename):
            calls.append(("save_predictions",))
            rows = [
                {"filename": path.name, "anchoring": _plane(1.0)}
                for path in sorted(self.folder.glob("*.png"))
            ]
            Path(filename + ".json").write_text(json.dumps({"slices": rows}))

    package = types.ModuleType("DeepSlice")
    package.DSModel = DSModel

    def run_in_process(args, _should_cancel):
        executable, flag, script, payload = args
        assert (executable, flag) == (sys.executable, "-c")
        monkeypatch.setitem(sys.modules, "DeepSlice", package)
        monkeypatch.setattr(sys, "argv", ["-c", payload])
        exec(compile(script, "<deepslice child script>", "exec"), {"__name__": "__main__"})
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(deepslice, "_run_subprocess", run_in_process)
    return calls


def test_the_child_script_runs_deepslice_with_the_default_options(tmp_path: Path, monkeypatch):
    calls = _run_script_on_fake_deepslice(monkeypatch)

    result = run_deepslice_suggestions(_project(tmp_path, [1, 2]))

    assert calls == [
        ("DSModel", "mouse"),
        ("predict", True, True),
        ("propagate_angles",),
        ("enforce_index_order",),
        ("save_predictions",),
    ]
    # The file the script saved is the one VERSO then reads.
    assert [s.section_id for s in result.suggestions] == ["s001", "s002"]


def test_the_child_script_follows_the_run_options(tmp_path: Path, monkeypatch):
    calls = _run_script_on_fake_deepslice(monkeypatch)
    options = DeepSliceOptions(
        ensemble=False,
        section_numbers=False,
        propagate_angles=False,
        enforce_index_order=False,
        section_thickness=40.0,
        bad_section_ids=["s002"],
    )

    result = run_deepslice_suggestions(_project(tmp_path, [1, 2]), options)

    assert calls == [
        ("DSModel", "mouse"),
        ("predict", False, False),
        ("set_bad_sections", ["002_s002.png"]),
        ("enforce_index_spacing", 40.0),
        ("save_predictions",),
    ]
    assert result.bad_section_ids == ["s002"]


# ---------------------------------------------------------------------------
# Applying suggestions
# ---------------------------------------------------------------------------


def test_apply_deepslice_suggestions_marks_editable_and_clears_warp():
    project = _bare_project([1, 2])
    project.sections[0].warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    result = DeepSliceRunResult(run_id="run-1", suggestions=[_suggest("s001", _plane(1.0))])

    touched = apply_deepslice_suggestions(project, result)

    s0 = project.sections[0]
    assert touched == {s0.id}
    assert s0.alignment.status == AlignmentStatus.IN_PROGRESS
    assert s0.alignment.source == "deepslice"
    assert s0.warp.control_points == []


@pytest.mark.parametrize(
    ("atlas", "expected"),
    [
        # 25 µm, the grid DeepSlice predicts on: only the QuickNII→BrainGlobe
        # flip. The origin's AP and DV mirror about N−1 (527 − 400 = 127,
        # 319 − 100 = 219) and the AP and DV components of u and v change sign.
        ("allen_mouse_25um", [10.0, 127.0, 219.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        # 10 µm: every voxel coordinate ×2.5 first, [25, 1000, 250, 50, −7.5,
        # −10, 12.5, −15, −17.5], then the flip on that grid (1319 − 1000,
        # 799 − 250). Without the rescale the plane lands 2.5× too small and
        # hundreds of voxels from where it belongs.
        ("allen_mouse_10um", [25.0, 319.0, 549.0, 50.0, 7.5, 10.0, 12.5, 15.0, 17.5]),
        # 50 µm: ×0.5, then the flip (263 − 200, 159 − 50).
        ("allen_mouse_50um", [5.0, 63.0, 109.0, 10.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
    ],
)
def test_apply_converts_a_prediction_to_the_project_atlas_and_convention(atlas, expected):
    project = _bare_project([1, 2])
    project.atlas = AtlasRef(name=atlas)
    # Raw DeepSlice output: QuickNII convention on the Allen 25 µm grid.
    raw = [10.0, 400.0, 100.0, 20.0, -3.0, -4.0, 5.0, -6.0, -7.0]

    apply_deepslice_suggestions(project, DeepSliceRunResult("run-1", [_suggest("s001", raw)]))

    assert project.sections[0].alignment.current_anchoring == expected


def test_apply_deepslice_discards_bad_predictions_and_interpolates():
    """A bad section's prediction is dropped; it gets the plane interpolated
    from the neighbouring good sections instead."""
    project = _bare_project([1, 2, 3])
    project.sections[1].warp.control_points.append(ControlPoint(0.1, 0.2, 0.3, 0.4))
    result = DeepSliceRunResult(
        run_id="run-1",
        suggestions=[
            # Full coronal planes as DeepSlice writes them (QuickNII: DV counted upwards).
            _suggest("s001", [0.0, 100.0, 319.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0]),
            _suggest("s002", [0.0, 999.0, 0.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0]),
            _suggest("s003", [0.0, 400.0, 319.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0]),
        ],
        bad_section_ids=["s002"],
    )

    touched = apply_deepslice_suggestions(project, result)

    assert touched == {"s001", "s002", "s003"}
    s1, s2, s3 = project.sections
    # The good planes, in VERSO's convention: AP 527 − 100 and 527 − 400.
    assert s1.alignment.current_anchoring == [0.0, 427.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
    assert s3.alignment.current_anchoring == [0.0, 127.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0]
    # The bad one: halfway between them, nothing of its own 999s.
    assert s2.alignment.source == "deepslice_bad_interpolated"
    np.testing.assert_allclose(
        s2.alignment.current_anchoring,
        [0.0, 277.0, 0.0, 456.0, 0.0, 0.0, 0.0, 0.0, 320.0],
        atol=1e-9,
    )
    assert s2.warp.control_points == []


def test_apply_deepslice_orients_series_to_verso_convention():
    """DeepSlice's AP order is realigned to VERSO's default-proposal direction.

    DeepSlice 1.2.7 auto-detects indexing direction, so it can return a series
    that scrolls opposite to VERSO's own default proposals.  Apply re-orients
    it: with ``reverse_axis=False`` the AP centre must *decrease* with
    ``slice_index`` (VERSO's default), and with ``reverse_axis=True`` it must
    *increase* — regardless of how DeepSlice happened to order the input.
    """
    # Raw QuickNII oy 250, 150, 50: after the flip the planes sit at AP 277,
    # 377, 477 — increasing with slice_index, opposite to VERSO's default.
    suggestions = [
        _suggest(f"s{i + 1:03d}", [10.0, 250.0 - 100.0 * i, 20.0, 100.0, 0.0, 0.0, 0.0, 0.0, 80.0])
        for i in range(3)
    ]
    forward = _bare_project([1, 2, 3])
    apply_deepslice_suggestions(forward, DeepSliceRunResult("r", suggestions), reverse_axis=False)
    reversed_ = _bare_project([1, 2, 3])
    apply_deepslice_suggestions(reversed_, DeepSliceRunResult("r", suggestions), reverse_axis=True)

    def ap_centres(project: Project) -> list[float]:
        return [anchoring_center(s.alignment.current_anchoring)[1] for s in project.sections]

    # Same planes either way, handed out in the order the convention asks for.
    np.testing.assert_allclose(ap_centres(forward), [477.0, 377.0, 277.0], atol=1e-9)
    np.testing.assert_allclose(ap_centres(reversed_), [277.0, 377.0, 477.0], atol=1e-9)


def test_apply_skips_a_prediction_for_a_section_no_longer_in_the_project():
    project = _bare_project([1, 2])
    result = DeepSliceRunResult(run_id="run-1", suggestions=[_suggest("s999", _plane(1.0))])

    assert apply_deepslice_suggestions(project, result) == set()


# ---------------------------------------------------------------------------
# Staging: file names
# ---------------------------------------------------------------------------


def test_run_deepslice_can_reverse_temporary_section_numbers(tmp_path: Path, monkeypatch):
    runs = _fake_deepslice(monkeypatch)

    result = run_deepslice_suggestions(
        _project(tmp_path, [1, 2]), DeepSliceOptions(reverse_section_order=True)
    )

    assert runs[0].names == ["001_s002.png", "002_s001.png"]
    assert [(s.filename, s.section_id) for s in result.suggestions] == [
        ("001_s002.png", "s001"),
        ("002_s001.png", "s002"),
    ]


def test_run_deepslice_reverses_section_numbers_by_reflection_preserving_gaps(
    tmp_path: Path, monkeypatch
):
    """The number after ``_s`` is ``first + last − index``, so a gap stays a gap."""
    runs = _fake_deepslice(monkeypatch)

    run_deepslice_suggestions(
        _project(tmp_path, [10, 20, 40]), DeepSliceOptions(reverse_section_order=True)
    )

    assert runs[0].names == ["010_s040.png", "020_s030.png", "040_s010.png"]


def test_run_deepslice_names_staged_files_by_the_user_serial(tmp_path: Path, monkeypatch):
    """Staged PNG names carry the user's serial number (which may be
    non-contiguous), not VERSO's internal sequential ``section.id``, and each
    section gets the plane predicted for its own file."""
    project = _project(tmp_path, [10, 30, 50])
    runs = _fake_deepslice(monkeypatch)  # predicts _plane(1), _plane(2), _plane(3)

    result = run_deepslice_suggestions(project)
    touched = apply_deepslice_suggestions(project, result)

    assert runs[0].names == ["010_s010.png", "030_s030.png", "050_s050.png"]
    assert touched == {"s001", "s002", "s003"}
    # _plane(k) in VERSO's convention on the 25 µm grid: origin AP 527 − k and
    # DV 319 − k, v pointing the other way along AP.
    assert [s.alignment.current_anchoring for s in project.sections] == [
        [k, 527.0 - k, 319.0 - k, k, 0.0, 0.0, 0.0, -k, 0.0] for k in (1.0, 2.0, 3.0)
    ]


# ---------------------------------------------------------------------------
# Staging: what DeepSlice is shown
# ---------------------------------------------------------------------------


def _three_planes() -> np.ndarray:
    """(20, 20, 3) uint8 with a distinct constant value per plane."""
    planes = np.zeros((20, 20, 3), dtype=np.uint8)
    planes[:, :, 0] = 40
    planes[:, :, 1] = 90
    planes[:, :, 2] = 200
    return planes


def _ome_tiff_project(tmp_path: Path, channels, planes: np.ndarray | None = None, **section_kwargs):
    """Project whose single section has ``planes`` ``(H, W, C)`` as its working copy.

    ``planes`` defaults to ``_three_planes()``. Written as an OME-TIFF, which
    ``ensure_working_copy`` loads as its planes; a flat plane and one already
    spanning 0–255 reach DeepSlice staging with their values unchanged.
    """
    from verso.engine.io.image_io import _save_ome_tiff

    planes = _three_planes() if planes is None else planes
    tmp_path.mkdir(parents=True, exist_ok=True)
    original = tmp_path / "s001.tif"
    thumb = tmp_path / "s001-thumb.ome.tif"
    names = [f"Ch {i}" for i in range(planes.shape[2])]
    _save_ome_tiff(planes, thumb, channel_names=names)
    _save_ome_tiff(planes, original, channel_names=names)
    section = make_section(
        "s001", 1, original_path=str(original), thumbnail_path=str(thumb), **section_kwargs
    )
    return Project(
        name="multich",
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[section],
        channels=list(channels),
    )


def _png_source_project(tmp_path: Path, channels) -> Project:
    """Single-section project whose original is a flat ``(40, 90, 200)`` PNG.

    The same three values as ``_three_planes()``. The flat colour survives
    ``_stretch_per_channel`` untouched (a zero-range uint8 plane is returned
    verbatim), so each gun arrives at DeepSlice staging as its literal value.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    img_path = tmp_path / "s001.png"
    Image.new("RGB", (50, 40), color=(40, 90, 200)).save(img_path)
    return Project(
        name="photo",
        atlas=AtlasRef(name="allen_mouse_25um"),
        sections=[Section("s001", 1, str(img_path), str(img_path))],
        channels=list(channels),
    )


def _staged(project: Project, monkeypatch, gamma: float = 1.0) -> tuple[str, np.ndarray]:
    """Run DeepSlice on a fake and return the mode and pixels of the one staged PNG."""
    runs = _fake_deepslice(monkeypatch)
    run_deepslice_suggestions(project, DeepSliceOptions(gamma=gamma))
    (name,) = runs[0].names
    return runs[0].modes[name], runs[0].images[name]


def _channels(**third_channel) -> list[ChannelSpec]:
    return [
        ChannelSpec(name="Ch 0"),
        ChannelSpec(name="Ch 1"),
        ChannelSpec("Ch 2", **third_channel),
    ]


# A JPEG/PNG import takes the same staging path as an OME-TIFF one: its planes
# were a photograph's R/G/B once, but ``ensure_working_copy`` stretches each of
# them independently at import, so there is no photograph left to hand to
# DeepSlice's own luminance conversion. The QUINT import path produces PNG
# working images, so this is every QuickNII/VisuAlign project.
_either_source = pytest.mark.parametrize(
    "make_project", [_ome_tiff_project, _png_source_project], ids=["ome_tiff", "png"]
)


@_either_source
def test_staged_png_is_grayscale_max_of_visible_planes(tmp_path: Path, monkeypatch, make_project):
    """Sections stage as a mode-L max-projection at DeepSlice's own input size."""
    mode, arr = _staged(make_project(tmp_path, _channels()), monkeypatch)

    assert mode == "L"
    # 299 × 299 is the network input: DeepSlice's loader then resizes nothing.
    assert arr.shape == (299, 299)
    assert np.all(arr == 200)  # max(40, 90, 200)


@_either_source
def test_hiding_a_channel_changes_the_staged_png(tmp_path: Path, monkeypatch, make_project):
    """Visibility is the one display control that is *meant* to be an input."""
    _, arr = _staged(make_project(tmp_path, _channels(visible=False)), monkeypatch)

    assert np.all(arr == 90)  # max(40, 90), the 200 plane excluded


def test_all_channels_hidden_falls_back_to_every_plane(tmp_path: Path, monkeypatch):
    """An all-hidden project used to stage pure black PNGs and predict nonsense."""
    channels = [ChannelSpec(name=f"Ch {i}", visible=False) for i in range(3)]

    _, arr = _staged(_ome_tiff_project(tmp_path, channels), monkeypatch)

    assert np.all(arr == 200)


@pytest.mark.parametrize(
    "third_channel",
    [
        # Colour used to act as a hidden per-channel weight via ``rgb2gray``:
        # pure blue would weigh the 200 plane by 0.0721.
        {"color": (0, 0, 255)},
        # Brightness and gamma sliders are display-only.
        {"scale": 0.2, "gamma": 2.5},
    ],
    ids=["color", "scale_and_gamma"],
)
def test_staged_png_ignores_channel_display_settings(tmp_path: Path, monkeypatch, third_channel):
    _, arr = _staged(_ome_tiff_project(tmp_path, _channels(**third_channel)), monkeypatch)

    assert np.all(arr == 200)  # still the plain max(40, 90, 200)


def test_run_deepslice_applies_gamma_to_staged_png(tmp_path: Path, monkeypatch):
    """Gamma < 1 brightens midtones so peaky fluorescence flattens out."""
    planes = np.full((20, 20, 3), 128, dtype=np.uint8)

    _, arr = _staged(_ome_tiff_project(tmp_path, _channels(), planes), monkeypatch, gamma=0.5)

    # 255 · (128 / 255) ** 0.5 = 180.67, stored as uint8.
    assert np.all(arr == 180)


@pytest.mark.parametrize(
    ("flip_h", "flip_v", "corners"),
    [
        (False, False, [[255, 0], [0, 0]]),
        (True, False, [[0, 255], [0, 0]]),  # mirrored left-right
        (False, True, [[0, 0], [255, 0]]),  # mirrored top-bottom
        (True, True, [[0, 0], [0, 255]]),
    ],
)
def test_staged_png_is_in_the_displayed_frame(tmp_path: Path, monkeypatch, flip_h, flip_v, corners):
    """Each Prep flip is applied, so DeepSlice sees the section as the user does."""
    planes = np.zeros((20, 20, 3), dtype=np.uint8)
    planes[:10, :10, :] = 255  # the top-left quarter, on disk
    project = _ome_tiff_project(tmp_path, _channels(), planes, flip_h=flip_h, flip_v=flip_v)

    _, arr = _staged(project, monkeypatch)

    assert [[arr[0, 0], arr[0, -1]], [arr[-1, 0], arr[-1, -1]]] == corners


# ---------------------------------------------------------------------------
# Back to the default proposals (``verso.engine.anchoring``): what undoes a
# DeepSlice run. These are the tests of reset_in_progress_to_default_proposals.
# ---------------------------------------------------------------------------


def test_reset_replaces_deepslice_proposals_by_default_ones():
    project = _bare_project([1, 2], cps=[ControlPoint(0.1, 0.2, 0.3, 0.4)])
    for section in project.sections:
        section.alignment.set_auto_proposal(_plane(1.0), source="deepslice")

    changed = reset_in_progress_to_default_proposals(
        project.sections, atlas_shape=(528, 320, 456), interpolation_axis=1
    )

    assert changed == 2
    for section in project.sections:
        assert section.alignment.status == AlignmentStatus.IN_PROGRESS
        assert section.alignment.source == "series_interpolation"
        assert section.alignment.current_anchoring != _plane(1.0)
        assert section.warp.control_points == []


def _tilted_plane(ap: float) -> list[float]:
    """A 456 × 320 voxel plane centred on (ML 228, AP ``ap``, DV 160), turned 18° about DV."""
    angle = math.radians(18.0)
    ux, uy = 456.0 * math.cos(angle), 456.0 * math.sin(angle)
    return [228.0 - ux / 2, ap - uy / 2, 0.0, ux, uy, 0.0, 0.0, 0.0, 320.0]


def test_reset_interpolates_unsaved_sections_between_saved_keyframes():
    """A saved plane is a keyframe: it stays, and the sections between two of
    them get the plane in between, keeping the tilt the keyframes share."""
    sections = [
        make_section("s001", 1, plane=_tilted_plane(500.0), work=(1000, 800)),
        make_section("s002", 2, work=(1000, 800)),
        make_section("s003", 3, plane=_tilted_plane(100.0), work=(1000, 800)),
    ]

    changed = reset_in_progress_to_default_proposals(
        sections, atlas_shape=(528, 320, 456), interpolation_axis=1
    )

    assert changed == 1
    assert sections[0].alignment.current_anchoring == _tilted_plane(500.0)
    assert sections[2].alignment.current_anchoring == _tilted_plane(100.0)
    assert sections[1].alignment.source == "series_interpolation"
    np.testing.assert_allclose(
        sections[1].alignment.current_anchoring, _tilted_plane(300.0), atol=1e-9
    )


def test_reset_to_default_can_clear_complete_alignments():
    project = _bare_project([1, 2], plane=_plane(1.0), cps=[ControlPoint(0.1, 0.2, 0.3, 0.4)])
    assert all(s.alignment.is_registered for s in project.sections)

    changed = reset_in_progress_to_default_proposals(
        project.sections,
        atlas_shape=(528, 320, 456),
        interpolation_axis=1,
        include_complete=True,
    )

    assert changed == 2
    for section in project.sections:
        assert section.alignment.status == AlignmentStatus.IN_PROGRESS
        assert section.alignment.source == "series_interpolation"
        assert section.alignment.current_anchoring != _plane(1.0)
        assert section.warp.control_points == []


# ---------------------------------------------------------------------------
# Cancelling
# ---------------------------------------------------------------------------


def test_run_subprocess_returns_the_child_output():
    done = deepslice._run_subprocess([sys.executable, "-c", "print('hi')"], lambda: False)

    assert done.returncode == 0
    assert done.stdout.strip() == "hi"


def test_run_subprocess_kills_the_child_when_cancelled():
    start = time.monotonic()

    with pytest.raises(Cancelled):
        deepslice._run_subprocess(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            lambda: time.monotonic() - start > 0.3,
        )

    assert time.monotonic() - start < 10


def test_run_deepslice_stops_staging_when_cancelled(tmp_path: Path, monkeypatch):
    from verso.engine.io import image_io

    project = _project(tmp_path, [1, 2])
    real = image_io.ensure_working_copy
    staged: list[str] = []

    def ensure_working_copy(section, *args, **kwargs):
        staged.append(section.id)
        return real(section, *args, **kwargs)

    # Staging looks the loader up in image_io when it runs.
    monkeypatch.setattr(image_io, "ensure_working_copy", ensure_working_copy)
    monkeypatch.setattr(deepslice, "_run_subprocess", lambda *a: pytest.fail("started"))

    with pytest.raises(Cancelled):
        run_deepslice_suggestions(project, should_cancel=lambda: len(staged) == 1)

    assert staged == ["s001"]  # the second image was never staged


# ---------------------------------------------------------------------------
# Matching predictions to sections (#83)
# ---------------------------------------------------------------------------


def _tagged(tag: float) -> list[float]:
    """A raw DeepSlice plane carrying ``tag`` in u_x.

    On the 25 µm atlas the rescale is the identity, and u_x survives the
    QuickNII to BrainGlobe flip and the series orientation, so it shows which
    staged file a section's prediction came from.
    """
    return [228.0, 200.0, 160.0, tag, 0.0, 0.0, 0.0, 0.0, 320.0]


def _tag(section: Section) -> float | None:
    anchoring = section.alignment.current_anchoring
    return anchoring[3] if anchoring is not None else None


def _run_and_apply(monkeypatch, project, staged_as: dict[str, str], *, bad=(), edit_rows=None):
    """Run DeepSlice on a fake that predicts a tagged plane per staged file, then apply.

    ``staged_as`` is the test's own statement of the files VERSO must stage:
    file name to the id of the section it shows. ``edit_rows(rows)`` may
    reorder or edit the output rows. Returns ``(tags, touched, run)``: the tag
    given to each section's own file, what apply touched, and the recorded run.
    """
    tags = {sid: 100.0 + k for k, sid in enumerate(staged_as.values())}

    def rows(names):
        assert sorted(names) == sorted(staged_as)
        predicted = [
            {"filename": name, "anchoring": _tagged(tags[sid])} for name, sid in staged_as.items()
        ]
        return edit_rows(predicted) if edit_rows else predicted

    runs = _fake_deepslice(monkeypatch, rows=rows)
    result = run_deepslice_suggestions(project, DeepSliceOptions(bad_section_ids=list(bad)))
    touched = apply_deepslice_suggestions(project, result)
    return tags, touched, runs[0]


@pytest.mark.parametrize("row_order", ["staged", "reversed"])
def test_sections_sharing_a_slice_index_each_get_their_own_prediction(
    tmp_path: Path, monkeypatch, row_order
):
    project = _project(tmp_path, [1, 5, 5, 5])
    staged_as = {
        "001_s001.png": "s001",
        "005_s005.png": "s002",
        "005-2_s005.png": "s003",
        "005-3_s005.png": "s004",
    }
    reverse = (lambda rows: rows[::-1]) if row_order == "reversed" else None

    tags, touched, _run = _run_and_apply(monkeypatch, project, staged_as, edit_rows=reverse)

    assert touched == {"s001", "s002", "s003", "s004"}
    assert {s.id: _tag(s) for s in project.sections} == tags


@pytest.mark.parametrize("row_order", ["staged", "reversed"])
def test_a_bad_section_sharing_an_index_leaks_its_prediction_nowhere(
    tmp_path: Path, monkeypatch, row_order
):
    project = _project(tmp_path, [1, 5, 5, 9])
    staged_as = {
        "001_s001.png": "s001",
        "005_s005.png": "s002",
        "005-2_s005.png": "s003",
        "009_s009.png": "s004",
    }
    reverse = (lambda rows: rows[::-1]) if row_order == "reversed" else None

    tags, _touched, run = _run_and_apply(
        monkeypatch, project, staged_as, bad={"s002"}, edit_rows=reverse
    )

    # DeepSlice is told exactly the bad section's file.
    assert run.payload["bad_filenames"] == ["005_s005.png"]
    by_id = {s.id: s for s in project.sections}
    assert by_id["s002"].alignment.source == "deepslice_bad_interpolated"
    assert tags["s002"] not in {_tag(s) for s in project.sections}
    assert [_tag(by_id[sid]) for sid in ("s001", "s003", "s004")] == [
        tags["s001"],
        tags["s003"],
        tags["s004"],
    ]


def test_originals_named_like_staged_files_do_not_redirect_predictions(tmp_path: Path, monkeypatch):
    names = ["001_s001.png", "002_s002.png", "003_s003.png"]
    project = _project(tmp_path, [3, 2, 1], names=names)
    # Each original is named like the file another section is staged as.
    staged_as = {"003_s003.png": "s001", "002_s002.png": "s002", "001_s001.png": "s003"}

    tags, _touched, _run = _run_and_apply(monkeypatch, project, staged_as)

    assert {s.id: _tag(s) for s in project.sections} == tags


_ONE_TWO_THREE = {"001_s001.png": "s001", "002_s002.png": "s002", "003_s003.png": "s003"}


def test_a_row_for_a_file_verso_did_not_stage_is_ignored(tmp_path: Path, monkeypatch):
    project = _project(tmp_path, [1, 2, 3])

    def stray(rows):
        rows[1] = {"filename": "img_002.png", "anchoring": _tagged(999.0)}
        return rows

    _tags, touched, _run = _run_and_apply(monkeypatch, project, _ONE_TWO_THREE, edit_rows=stray)

    assert touched == {"s001", "s003"}
    assert project.sections[1].alignment.source != "deepslice"


def test_output_naming_no_staged_file_fails_loudly(tmp_path: Path, monkeypatch):
    project = _project(tmp_path, [1, 2, 3])

    def renamed(rows):
        return [dict(row, filename=f"img_{k}.png") for k, row in enumerate(rows)]

    with pytest.raises(DeepSliceError, match="no usable suggestions"):
        _run_and_apply(monkeypatch, project, _ONE_TWO_THREE, edit_rows=renamed)
