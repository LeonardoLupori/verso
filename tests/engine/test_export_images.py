"""Tests for engine/io/export_images.py."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from fakes import fake_atlas, make_section
from verso.engine.atlas import AtlasVolume
from verso.engine.cancel import Cancelled
from verso.engine.export_rules import ExportRules, ExportStopped
from verso.engine.io import export_images
from verso.engine.io.export_images import (
    ExportOptions,
    _overlay_labels,
    _smooth_label_map,
    export_images_with_overlay,
    render_overlay_rgba,
)
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, Project, Section
from verso.engine.registration import VersoRegistration

# Coronal plane of the fake atlases: (DV, LR) voxels, spanned exactly by _PLANE,
# so section (s, t) samples voxel (LR, DV) = (s * _LR, t * _DV).
_DV, _LR = 30, 40
_PLANE = [0.0, 1.0, 0.0, float(_LR), 0.0, 0.0, 0.0, 0.0, float(_DV)]
_PALETTE = {0: (0, 0, 0), 1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}


def _atlas(plane_labels: np.ndarray, colors: dict = _PALETTE) -> AtlasVolume:
    """Fake atlas whose coronal planes all carry ``plane_labels`` ``(DV, LR)``."""
    annotation = np.broadcast_to(plane_labels, (2, *plane_labels.shape)).copy()
    return fake_atlas(annotation, color_dict=colors)


def _blocks_atlas() -> AtlasVolume:
    """Asymmetric regions, so a spurious mirror in the pipeline changes the output."""
    labels = np.zeros((_DV, _LR), dtype=np.uint32)
    labels[: _DV // 2, : _LR // 3] = 1  # tall block, left
    labels[: _DV // 4, _LR // 2 :] = 2  # short block, top-right
    labels[_DV // 2 :, : _LR // 4] = 3  # block, bottom-left
    return _atlas(labels)


def _make_section(*, flip_h: bool = False, flip_v: bool = False) -> Section:
    """Section anchored to the atlas with a single off-centre control point."""
    return make_section(
        original_path="img.tif",
        thumbnail_path="thumb.png",
        flip_h=flip_h,
        flip_v=flip_v,
        plane=_PLANE,
        cps=[ControlPoint(60.0, 45.0, 110.0, 67.5)],
        work=(200, 150),
    )


def _render(section: Section, **kw) -> np.ndarray:
    return render_overlay_rgba(section, _blocks_atlas(), out_w=200, out_h=150, thickness=1, **kw)


# --- Flip invariance ---------------------------------------------------------


def test_overlay_export_invariant_to_horizontal_flip():
    """Horizontal flip must not change the exported overlay.

    The GUI flips only the section background, never the atlas overlay (whose
    orientation is encoded by the anchoring). Re-introducing a flip in the
    overlay pipeline mirrors the contours and reverses warp displacements.
    """
    base = _render(_make_section())
    flipped = _render(_make_section(flip_h=True))
    assert base[..., 3].any()  # overlay actually drew something
    np.testing.assert_array_equal(base, flipped)


def test_overlay_export_invariant_to_vertical_flip():
    """Vertical flip must not change the exported overlay."""
    base = _render(_make_section())
    flipped = _render(_make_section(flip_v=True))
    assert base[..., 3].any()
    np.testing.assert_array_equal(base, flipped)


def test_overlay_export_invariant_to_both_flips():
    """Combined horizontal + vertical flip must not change the exported overlay."""
    base = _render(_make_section())
    flipped = _render(_make_section(flip_h=True, flip_v=True))
    assert base[..., 3].any()
    np.testing.assert_array_equal(base, flipped)


# --- Warp placement ----------------------------------------------------------


def _split_atlas() -> AtlasVolume:
    """Label 1 on the left half of the atlas plane, label 2 on the right half."""
    labels = np.full((_DV, _LR), 2, dtype=np.uint32)
    labels[:, : _LR // 2] = 1
    return _atlas(labels)


@pytest.mark.parametrize("out_size", [(200, 150), (800, 600)])
def test_overlay_export_places_warp_by_working_size(out_size):
    """The warp lands where the control point puts it, whatever the export size.

    Control points are working-resolution pixels. One pulls the atlas midline
    (s = 0.5) to s = 0.7 on the middle row of a 100 x 75 working image, so the
    exported boundary must sit at 70% of the width both for an export smaller
    and larger than the working image. Normalising by the export size instead
    (#71) moves the control point to a different spot for every size.
    """
    out_w, out_h = out_size
    section = make_section(plane=_PLANE, cps=[ControlPoint(50.0, 37.5, 70.0, 37.5)], work=(100, 75))
    rgba = render_overlay_rgba(
        section, _split_atlas(), out_w, out_h, scale=4.0, smoothing=0.0, overlay_style="filled"
    )
    middle_row = rgba[out_h // 2, :, :3]
    boundary = int(np.argmax((middle_row == (0, 255, 0)).all(axis=1)))  # first label-2 pixel
    assert abs(boundary - 0.7 * out_w) <= 4.0  # one base pixel at scale 4


def test_overlay_export_rejects_control_points_without_working_size():
    """Without a working size the control points cannot be placed: fail, don't guess."""
    section = make_section(plane=_PLANE, cps=[ControlPoint(50.0, 37.5, 70.0, 37.5)])
    with pytest.raises(ValueError, match="working-resolution size"):
        render_overlay_rgba(section, _split_atlas(), 200, 150)


# --- Region IDs --------------------------------------------------------------


def test_overlay_export_keeps_large_region_ids():
    """Warped sections keep Allen region IDs above 2**24 exact (#72).

    VISa, VISa1 and VISrl4 are real Allen IDs. A float32 cast rounds them to
    multiples of 32: VISa and VISa1 merge into one non-existent ID and VISrl4
    becomes VISrl6b, so the filled overlay turned grey (and outlines lost the
    VISa|VISa1 boundary) as soon as a section had a control point.
    """
    visa, visa1, visrl4 = 312782546, 312782550, 312782612
    labels = np.zeros((_DV, _LR), dtype=np.uint32)  # BrainGlobe's annotation dtype
    labels[5:25, 5:15] = visa
    labels[5:25, 15:25] = visa1
    labels[5:25, 25:35] = visrl4
    colors = {0: (0, 0, 0), visa: (255, 0, 0), visa1: (0, 255, 0), visrl4: (0, 0, 255)}
    section = make_section(plane=_PLANE, cps=[ControlPoint(50.0, 37.5, 56.0, 40.0)], work=(100, 75))
    rgba = render_overlay_rgba(
        section, _atlas(labels, colors), 200, 150, smoothing=0.0, overlay_style="filled"
    )
    painted = {tuple(int(c) for c in px) for px in rgba[rgba[..., 3] > 0][:, :3]}
    assert painted == {(255, 0, 0), (0, 255, 0), (0, 0, 255)}


def test_overlay_labels_match_quantification():
    """The overlay's warped label map is the one quantification computes.

    With the working size equal to the sampling grid, ``image_to_atlas`` at
    working resolution maps exactly the overlay's pixels. Every voxel has its
    own label, so picking a neighbouring voxel anywhere (as resampling an
    already-sampled label map with ``cv2.remap`` did) fails the test. The plane
    sits inside the volume so no pixel maps outside it.
    """
    dv, lr = 50, 60
    annotation = np.broadcast_to(
        1 + np.arange(dv * lr, dtype=np.uint32).reshape(dv, lr), (2, dv, lr)
    ).copy()
    atlas = fake_atlas(annotation)
    plane = [10.0, 1.0, 10.0, 40.0, 0.0, 3.0, 0.0, 0.0, 30.0]  # oblique, inside the volume
    w, h = 80, 60
    cps = [
        ControlPoint(40.0, 30.0, 44.0, 27.0),
        ControlPoint(20.0, 45.0, 17.0, 47.0),
        ControlPoint(60.0, 15.0, 62.0, 18.0),
    ]
    section = make_section(plane=plane, cps=cps, work=(w, h), full=(10 * w, 10 * h))
    project = Project(
        name="p",
        atlas=AtlasRef(name="fake", resolution_um=25.0, shape=annotation.shape),
        sections=[section],
    )
    reg = VersoRegistration.from_project(project)
    reg._atlas_volume = atlas

    expected = reg.image_to_atlas(section.id, kind="annotation", space="working")
    labels, _ = _overlay_labels(section, atlas, plane, w, h)
    np.testing.assert_array_equal(labels, expected)


def test_overlay_export_leaves_out_of_volume_transparent():
    """Nothing is drawn outside the atlas volume, and no line where it ends.

    The brain reaches the volume's right face and the plane extends half a
    volume past it. Like the GUI overlay, the export leaves those pixels
    transparent instead of repeating the edge voxels outwards, and draws no
    outline along the volume edge: that is where the atlas ends, not an
    anatomical boundary (zeroing the labels outside would draw one).
    """
    labels = np.zeros((_DV, _LR), dtype=np.uint32)
    labels[3:27, 8:] = 1 + np.arange(24)[:, None] // 8  # three layers reaching LR = _LR
    plane = [0.0, 1.0, 0.0, 1.5 * _LR, 0.0, 0.0, 0.0, 0.0, float(_DV)]  # right third outside
    w, h = 240, 120
    edge = round(w / 1.5)  # first output column outside the volume
    section = make_section(plane=plane, work=(w, h))

    atlas = _atlas(labels)
    filled = render_overlay_rgba(section, atlas, w, h, smoothing=0.0, overlay_style="filled")
    outline = render_overlay_rgba(section, atlas, w, h, smoothing=0.0, thickness=1)

    assert filled[:, :edge, 3].any()
    assert not filled[:, edge:, 3].any()
    assert not outline[:, edge:, 3].any()
    # Just inside the edge only the four horizontal layer boundaries cross; a
    # vertical line along the edge would light most of the brain's 96 rows.
    assert outline[:, edge - 3 : edge, 3].any(axis=1).sum() < h // 4


# --- Filled-regions mode -----------------------------------------------------


def test_filled_overlay_colors_regions_with_scaled_alpha():
    """Filled mode paints atlas colors with opacity-scaled alpha inside the brain."""
    rgba = _render(_make_section(), overlay_style="filled", opacity=0.5)
    alpha = rgba[..., 3]
    # Opaque inside annotated regions (alpha == round(0.5*255)), transparent in
    # the background.
    assert set(np.unique(alpha)).issubset({0, 128})
    assert (alpha == 128).any()
    assert (alpha == 0).any()
    # Painted pixels carry a non-black color from the palette.
    painted = rgba[alpha == 128]
    assert painted[:, :3].any()


# --- SDF label smoothing -----------------------------------------------------


def _staircase_labels() -> np.ndarray:
    """A diagonal two-region split — heavily aliased boundary to smooth."""
    h = w = 40
    rr, cc = np.mgrid[0:h, 0:w]
    return (cc > rr).astype(np.int32)  # 0 below diagonal, 1 above


def test_smooth_label_map_preserves_ids_and_shape():
    labels = _staircase_labels()
    out_w, out_h = 120, 120  # 3x upscale
    smoothed, best = _smooth_label_map(labels, out_w, out_h, sigma=1.0)
    assert smoothed.shape == (out_h, out_w)
    assert best.shape == (out_h, out_w)
    assert set(np.unique(smoothed).tolist()).issubset(set(np.unique(labels).tolist()))


def _boundary_count(label_map: np.ndarray) -> int:
    edges = np.zeros(label_map.shape, dtype=bool)
    edges[:, :-1] |= label_map[:, :-1] != label_map[:, 1:]
    edges[:-1, :] |= label_map[:-1, :] != label_map[1:, :]
    return int(edges.sum())


def test_smooth_label_map_reduces_boundary_roughness():
    """Stronger smoothing yields a shorter (straighter) boundary."""
    labels = _staircase_labels()
    out_w = out_h = 120
    low = _smooth_label_map(labels, out_w, out_h, sigma=0.0)[0]
    high = _smooth_label_map(labels, out_w, out_h, sigma=3.0)[0]
    assert _boundary_count(high) <= _boundary_count(low)


def _naive_smooth(labels: np.ndarray, out_w: int, out_h: int, sigma: float) -> np.ndarray:
    """Reference full-frame implementation (the user's original algorithm)."""
    import cv2

    ids, compact = np.unique(labels, return_inverse=True)
    compact = compact.reshape(labels.shape)
    best_val = np.full((out_h, out_w), -1e30, np.float32)
    best_lab = np.zeros((out_h, out_w), np.int32)
    for li in range(len(ids)):
        m = compact == li
        sdf = (ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)).astype(
            np.float32
        )
        if sigma > 0:
            sdf = cv2.GaussianBlur(sdf, (0, 0), sigma)
        up = cv2.resize(sdf, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        better = up > best_val
        best_val[better], best_lab[better] = up[better], li
    return ids[best_lab]


def test_smooth_label_map_matches_naive_reference():
    """The bbox-crop optimization matches the full-frame reference everywhere
    except a sub-pixel band along boundaries (independent per-crop cubic resizes
    sample slightly differently than one full-frame resize)."""
    # A few compact blobs on a background so regions have small bounding boxes.
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[3:10, 4:12] = 1
    labels[18:27, 5:13] = 2
    labels[6:14, 18:26] = 3
    out_w = out_h = 90
    fast = _smooth_label_map(labels, out_w, out_h, sigma=1.0)[0]
    ref = _naive_smooth(labels, out_w, out_h, sigma=1.0)

    disagree = fast != ref
    assert disagree.mean() < 0.02  # <2% of pixels, all near boundaries
    # Every disagreement must sit next to a reference boundary pixel.
    ref_edges = np.zeros(ref.shape, dtype=bool)
    ref_edges[:, :-1] |= ref[:, :-1] != ref[:, 1:]
    ref_edges[:-1, :] |= ref[:-1, :] != ref[1:, :]
    ref_edge_dilated = ndimage.binary_dilation(ref_edges, iterations=2)
    assert not (disagree & ~ref_edge_dilated).any()


# --- export_images_with_overlay (driver) -------------------------------------


def _driver_sections() -> list[Section]:
    ok, broken, guess = _make_section(), _make_section(), _make_section()
    broken.id, broken.original_path = "broken", "broken.tif"
    guess.id, guess.original_path = "guess", "guess.tif"
    guess.alignment.set_auto_proposal(list(guess.alignment.current_anchoring), source="deepslice")
    return [ok, broken, guess]


def test_overlay_export_follows_rules_and_collects_errors(monkeypatch, tmp_path):
    def fake_export_section(section, _project, _atlas, _options, out_dir):
        if section.id == "broken":
            raise OSError("unreadable image")
        path = out_dir / f"{section.id}.png"
        path.write_bytes(b"")
        return [path]

    monkeypatch.setattr(export_images, "export_section", fake_export_section)
    project = SimpleNamespace(export_rules=ExportRules(no_alignment="skip"))

    run = export_images_with_overlay(
        _driver_sections(), project, _blocks_atlas(), ExportOptions(), tmp_path
    )

    assert [p.name for p in run.written] == ["s1.png"]
    assert run.errors == ["broken.tif: unreadable image"]
    assert [s.id for s in run.plan.skipped] == ["guess"]
    info = json.loads((run.out_dir / "export_info.json").read_text())
    assert info["no_alignment"]["sections"] == ["guess.tif"]


def test_a_cancelled_overlay_export_leaves_no_folder(monkeypatch, tmp_path):
    def fake_export_section(section, _project, _atlas, _options, out_dir):
        path = out_dir / f"{section.id}.png"
        path.write_bytes(b"")
        return [path]

    monkeypatch.setattr(export_images, "export_section", fake_export_section)
    project = SimpleNamespace(export_rules=ExportRules(no_alignment="skip"))
    sections = _driver_sections()[:1] * 2  # two exportable sections
    seen: list[str] = []

    exports = tmp_path / "exports"
    exports.mkdir()

    with pytest.raises(Cancelled):
        export_images_with_overlay(
            sections,
            project,
            _blocks_atlas(),
            ExportOptions(),
            exports,
            on_progress=lambda _done, _total, name: seen.append(name),
            should_cancel=lambda: len(seen) == 1,  # after the first image is written
        )

    assert list(exports.iterdir()) == []


def test_overlay_export_stops_before_writing_anything(tmp_path):
    project = SimpleNamespace(export_rules=ExportRules())
    with pytest.raises(ExportStopped, match=r"no saved alignment:\n  guess\.tif"):
        export_images_with_overlay(
            _driver_sections(), project, _blocks_atlas(), ExportOptions(), tmp_path
        )
    assert list(tmp_path.iterdir()) == []


# --- Per-scene file names (issue #80) ----------------------------------------


@pytest.mark.parametrize("burn", [True, False])
def test_export_section_names_each_scene(monkeypatch, tmp_path, burn):
    """Two scenes of one CZI at the same slice index write separate files."""
    monkeypatch.setattr(
        export_images, "render_section_rgb", lambda *a: np.zeros((3, 5, 3), np.uint8)
    )
    monkeypatch.setattr(
        export_images, "render_overlay_rgba", lambda *a, **k: np.zeros((3, 5, 4), np.uint8)
    )
    options = ExportOptions(burn_overlay=burn)
    written = []
    for scene in (0, 1):
        section = make_section(f"s{scene}", 5, original_path="/raw/slide07.czi", scene_index=scene)
        written += export_images.export_section(section, None, None, options, tmp_path)

    names = sorted(p.name for p in written)
    if burn:
        assert names == ["005_slide07-scene01.png", "005_slide07.png"]
    else:
        assert names == [
            "005_slide07-scene01.png",
            "005_slide07-scene01_overlay.png",
            "005_slide07.png",
            "005_slide07_overlay.png",
        ]
    assert sorted(p.name for p in tmp_path.iterdir()) == names
