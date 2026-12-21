"""Tests for engine/io/export_images.py."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image
from scipy import ndimage

from fakes import fake_atlas, make_project, make_section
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
from verso.engine.io.image_io import ensure_working_copy
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.project import AtlasRef, ChannelSpec, Project, Section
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


@pytest.mark.parametrize(("flip_h", "flip_v"), [(True, False), (False, True)])
def test_overlay_export_ignores_section_flips(flip_h, flip_v):
    """Flipping the section must not change the exported overlay.

    The GUI flips only the section background, never the atlas overlay (whose
    orientation is encoded by the anchoring). Re-introducing a flip in the
    overlay pipeline mirrors the contours and reverses warp displacements.
    """
    base = _render(_make_section())
    flipped = _render(_make_section(flip_h=flip_h, flip_v=flip_v))
    assert base[..., 3].any()  # overlay actually drew something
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
    section = make_section(plane=_PLANE, cps=[ControlPoint(50.0, 37.5, 70.0, 37.5)], work=(0, 0))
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
    project = make_project(
        section, atlas=AtlasRef(name="fake", resolution_um=25.0, shape=annotation.shape)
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
    # Painted pixels carry the palette colours of the three regions, nothing else.
    painted = {tuple(int(c) for c in px) for px in rgba[alpha == 128][:, :3]}
    assert painted == {(255, 0, 0), (0, 255, 0), (0, 0, 255)}


# --- SDF label smoothing -----------------------------------------------------


def test_smooth_label_map_returns_real_region_ids():
    """The label map carries the atlas IDs; the compact map indexes them."""
    low_id, high_id = 7, 312782546  # not contiguous, one above 2**24
    labels = np.full((40, 40), low_id, dtype=np.uint32)
    labels[:, 20:] = high_id
    smoothed, best = _smooth_label_map(labels, 120, 120, sigma=1.0)
    assert smoothed.shape == best.shape == (120, 120)
    # A vertical split stays a vertical split: left third and right third are pure.
    assert (smoothed[:, :40] == low_id).all()
    assert (smoothed[:, 80:] == high_id).all()
    assert set(np.unique(smoothed).tolist()) == {low_id, high_id}
    assert (best[:, :40] == 0).all() and (best[:, 80:] == 1).all()


def _boundary_count(label_map: np.ndarray) -> int:
    edges = np.zeros(label_map.shape, dtype=bool)
    edges[:, :-1] |= label_map[:, :-1] != label_map[:, 1:]
    edges[:-1, :] |= label_map[:-1, :] != label_map[1:, :]
    return int(edges.sum())


def test_smoothing_straightens_a_jagged_boundary():
    """A comb-shaped boundary becomes a straight line once the SDFs are blurred."""
    rows, cols = np.mgrid[0:40, 0:40]
    comb = (cols >= 20 + 4 * (rows % 2)).astype(np.int32)  # teeth 4 voxels deep
    rough = _smooth_label_map(comb, 120, 120, sigma=0.0)[0]
    smooth = _smooth_label_map(comb, 120, 120, sigma=3.0)[0]
    # A straight vertical boundary crosses each of the 120 rows exactly once.
    assert _boundary_count(smooth) == 120
    assert _boundary_count(rough) > 3 * 120  # the teeth survive without blur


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
    # IDs that are not their own index, so a compact-index map cannot pass.
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[3:10, 4:12] = 5
    labels[18:27, 5:13] = 40
    labels[6:14, 18:26] = 900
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
    assert info["failed"] == ["broken.tif: unreadable image"]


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


def test_overlay_export_writes_nothing_when_every_section_is_skipped(tmp_path):
    project = SimpleNamespace(export_rules=ExportRules(no_alignment="skip"))
    run = export_images_with_overlay(
        _driver_sections()[2:], project, _blocks_atlas(), ExportOptions(), tmp_path
    )
    assert run.out_dir is None and run.written == []
    assert [s.id for s in run.plan.skipped] == ["guess"]
    assert list(tmp_path.iterdir()) == []


# --- export_section, nothing replaced ----------------------------------------


def _write_half_bright_section(
    tmp_path, *, flip_h: bool = False, wh: tuple[int, int] = (_LR, _DV), plane=_PLANE
) -> tuple[Section, Project]:
    """A ``wh`` image (40 x 30), dark on its on-disk left half and bright on its right."""
    width, height = wh
    image = np.zeros((height, width), dtype=np.uint8)
    image[:, width // 2 :] = 200
    path = tmp_path / "img.tif"
    tifffile.imwrite(str(path), image)
    section = make_section(original_path=str(path), flip_h=flip_h, plane=plane)
    project = make_project(section, channels=[ChannelSpec(name="c")])
    return section, project


@pytest.mark.parametrize(
    ("flip_h", "bright_cols"), [(False, slice(100, 160)), (True, slice(0, 60))]
)
def test_export_section_flips_the_image_but_not_the_overlay(tmp_path, flip_h, bright_cols):
    """The section image follows the Prep flip; the overlay is the same either way."""
    section, project = _write_half_bright_section(tmp_path, flip_h=flip_h)
    options = ExportOptions(burn_overlay=False, scale=4.0, smoothing=0.0, overlay_style="filled")

    image_path, overlay_path = export_images.export_section(
        section, project, _blocks_atlas(), options, tmp_path
    )

    assert (image_path.name, overlay_path.name) == ("001_img.png", "001_img_overlay.png")
    image = np.asarray(Image.open(image_path))
    overlay = np.asarray(Image.open(overlay_path))
    # Scale 4 on a 40 x 30 voxel plane: 160 x 120 px.
    assert image.shape == (120, 160, 3) and overlay.shape == (120, 160, 4)
    dark_cols = slice(0, 60) if bright_cols.start else slice(100, 160)
    assert (image[:, bright_cols] == 255).all()  # stretched to white
    assert (image[:, dark_cols] == 0).all()
    # Region 1 (red) is the tall block on the atlas's left, whatever the flip.
    assert (overlay[20, 20] == (255, 0, 0, 255)).all()
    assert overlay[100, 140, 3] == 0  # no region bottom-right


def test_export_section_burns_the_overlay_onto_the_image(tmp_path):
    section, project = _write_half_bright_section(tmp_path, flip_h=True)  # bright left
    options = ExportOptions(burn_overlay=True, scale=4.0, smoothing=0.0, overlay_style="filled")

    (path,) = export_images.export_section(section, project, _blocks_atlas(), options, tmp_path)

    burnt = np.asarray(Image.open(path))
    assert burnt.shape == (120, 160, 3)
    assert tuple(burnt[20, 20]) == (255, 0, 0)  # region 1, opaque, over the bright half
    assert tuple(burnt[20, 140]) == (0, 255, 0)  # region 2, over the dark half
    assert tuple(burnt[100, 60]) == (255, 255, 255)  # no region: the bright image shows
    assert tuple(burnt[100, 140]) == (0, 0, 0)  # no region: the dark image shows


def test_export_section_keeps_a_portrait_section_upright(tmp_path):
    """A section taller than wide exports taller than wide, overlay included.

    The 20 x 30 image is anchored over the atlas's left 20 LR x 30 DV voxels:
    at scale 4 the long side is 4 x 30 = 120 px, so the export is 80 x 120 and
    each voxel is a 4 x 4 block.
    """
    portrait = [0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, float(_DV)]
    section, project = _write_half_bright_section(tmp_path, wh=(20, _DV), plane=portrait)
    options = ExportOptions(burn_overlay=False, scale=4.0, smoothing=0.0, overlay_style="filled")

    image_path, overlay_path = export_images.export_section(
        section, project, _blocks_atlas(), options, tmp_path
    )

    image = np.asarray(Image.open(image_path))
    overlay = np.asarray(Image.open(overlay_path))
    assert image.shape == (120, 80, 3) and overlay.shape == (120, 80, 4)
    assert (image[:, :20] == 0).all()  # the dark left half, away from the edge at 40
    assert (image[:, 60:] == 255).all()
    assert (overlay[20, 20] == (255, 0, 0, 255)).all()  # LR 5, DV 5: region 1
    assert (overlay[100, 20] == (0, 0, 255, 255)).all()  # LR 5, DV 25: region 3
    assert overlay[100, 60, 3] == 0  # LR 15, DV 25: no region
    assert overlay[20, 70, 3] == 0  # LR 17, DV 5: no region (2 starts at LR 20)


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


# --- render_section_rgb: which image it starts from -----------------------------


def _write_textured_section(tmp_path, working_scale: float) -> tuple[Section, Project]:
    """A 400 x 300 smooth-textured original and its working copy on disk."""
    yy, xx = np.mgrid[0:300, 0:400]
    image = (100 + 80 * np.sin(xx / 25.0) * np.cos(yy / 20.0)).astype(np.uint8)
    path = tmp_path / "img.tif"
    tifffile.imwrite(str(path), image)
    section = make_section(
        original_path=str(path), thumbnail_path=str(tmp_path / "thumbnails" / "x"), plane=_PLANE
    )
    project = make_project(section, channels=[ChannelSpec(name="c")], working_scale=working_scale)
    ensure_working_copy(section, working_scale)
    return section, project


def test_render_section_starts_from_a_large_enough_working_copy(tmp_path, monkeypatch):
    section, project = _write_textured_section(tmp_path, working_scale=0.5)  # 200 px
    from_original = export_images.render_section_rgb(section, project, 400)  # larger: original

    def no_original(*_args):
        raise AssertionError("the original must not be read")

    monkeypatch.setattr(export_images, "load_full_res_raw", no_original)
    from_working = export_images.render_section_rgb(section, project, 100)

    monkeypatch.undo()
    (tmp_path / "thumbnails").rename(tmp_path / "away")  # no working copy: original
    reference = export_images.render_section_rgb(section, project, 100)
    assert from_original.shape == (300, 400, 3)
    assert from_working.shape == reference.shape == (75, 100, 3)
    difference = np.abs(from_working.astype(int) - reference.astype(int))
    assert difference.mean() < 1.0  # resampled twice instead of once
    assert not (tmp_path / "thumbnails").exists()  # an export never creates it
