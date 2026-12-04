"""Tests for the scene-aware container readers.

``reduce_to_hwc`` is pure numpy. The CZI reader is exercised on small CZI files
that pylibCZIrw (the library VERSO reads with) writes into ``tmp_path``; they
have several scenes, channels, Z planes and timepoints, but no mosaic tiling and
no real acquisition metadata, which only a file from a microscope would have.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fakes import make_section
from verso.engine.io import image_io, scene_readers
from verso.engine.io.scene_readers import SceneInfo, is_container, reduce_to_hwc


class TestReduceToHwc:
    def test_channels_first_cyx(self):
        arr = np.arange(3 * 4 * 5).reshape(3, 4, 5)
        out = reduce_to_hwc(arr, "CYX")
        assert out.shape == (4, 5, 3)
        for c in range(3):
            assert np.array_equal(out[:, :, c], arr[c])

    def test_max_projects_z_and_takes_first_t(self):
        arr = np.random.default_rng(0).integers(0, 100, size=(2, 6, 3, 8, 7)).astype(np.uint16)
        out = reduce_to_hwc(arr, "TZCYX")
        assert out.shape == (8, 7, 3)
        # MIP over Z at T=0, channels last
        assert np.array_equal(out, arr[0].max(axis=0).transpose(1, 2, 0))

    def test_single_channel_zstack(self):
        arr = np.random.default_rng(1).integers(0, 255, size=(4, 10, 12)).astype(np.uint8)
        out = reduce_to_hwc(arr, "ZYX")
        assert out.shape == (10, 12, 1)
        assert np.array_equal(out[:, :, 0], arr.max(axis=0))

    def test_rgb_samples_preserved(self):
        arr = np.random.default_rng(2).integers(0, 255, size=(10, 12, 3)).astype(np.uint8)
        out = reduce_to_hwc(arr, "YXS")
        assert out.shape == (10, 12, 3)
        assert np.array_equal(out, arr)

    def test_axis_letters_are_case_insensitive_and_xy_may_be_swapped(self):
        arr = np.arange(2 * 3 * 4).reshape(2, 3, 4)  # c, x, y
        out = reduce_to_hwc(arr, "cxy")
        assert out.shape == (4, 3, 2)
        assert np.array_equal(out[:, :, 1], arr[1].T)

    def test_plain_2d_gets_channel_axis(self):
        arr = np.arange(30, dtype=np.uint8).reshape(5, 6)
        out = reduce_to_hwc(arr, "YX")
        assert out.shape == (5, 6, 1)
        assert np.array_equal(out[:, :, 0], arr)

    def test_dtype_preserved(self):
        arr = np.ones((2, 4, 5), np.uint16) * 300
        assert reduce_to_hwc(arr, "CYX").dtype == np.uint16

    def test_axes_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match array ndim 2"):
            reduce_to_hwc(np.zeros((3, 4)), "CYX")

    def test_missing_spatial_axis_raises(self):
        with pytest.raises(ValueError, match="must contain Y and X"):
            reduce_to_hwc(np.zeros((3, 4)), "CT")


class TestRegistryAndDispatch:
    def test_is_container_case_insensitive(self):
        assert is_container("x.CZI")
        assert is_container(Path("folder") / "x.czi")
        assert not is_container("y.lif")
        assert not is_container("z.tif")

    def test_reader_for_unknown_extension_raises(self):
        with pytest.raises(ValueError, match=r"'.tif' is not a supported container format"):
            scene_readers._reader_for("foo.tif")

    def test_enumerate_scenes_wraps_errors(self, tmp_path):
        bogus = tmp_path / "broken.czi"
        bogus.write_bytes(b"not a real czi")
        with pytest.raises(RuntimeError, match=r"Cannot read scenes from 'broken\.czi'"):
            scene_readers.enumerate_scenes(bogus)

    def test_read_scene_wraps_errors(self, tmp_path):
        bogus = tmp_path / "broken.czi"
        bogus.write_bytes(b"not a real czi")
        with pytest.raises(RuntimeError, match=r"Cannot read scene 3 of 'broken\.czi'"):
            scene_readers.read_scene(bogus, 3)

    def test_probe_channels_of_an_unreadable_container_is_one_generic_channel(self, tmp_path):
        bogus = tmp_path / "broken.czi"
        bogus.write_bytes(b"not a real czi")
        assert image_io.probe_channels(bogus) == ["Ch 0"]


# ---------------------------------------------------------------------------
# CZI files
# ---------------------------------------------------------------------------

# Scene 0 is 8 x 6 px at x = 0, scene 1 is 10 x 4 px at x = 100.
_SCENE_WH = {0: (8, 6), 1: (10, 4)}
_SCENE_X = {0: 0, 1: 100}


def _plane_value(scene: int, channel: int, z: int, t: int) -> int:
    """The constant pixel value written to one plane; unique per plane."""
    return 100 * scene + 40 * channel + 2 * z + 20 * t + 10


@pytest.fixture
def two_scene_czi(tmp_path: Path) -> Path:
    """Two scenes x two gray channels (DAPI, GFP) x two Z planes x two timepoints."""
    from pylibCZIrw import czi as pyczi

    path = tmp_path / "slide07.czi"
    with pyczi.create_czi(str(path)) as doc:
        for scene, (w, h) in _SCENE_WH.items():
            for c in (0, 1):
                for z in (0, 1):
                    for t in (0, 1):
                        doc.write(
                            data=np.full((h, w, 1), _plane_value(scene, c, z, t), dtype=np.uint8),
                            plane={"C": c, "Z": z, "T": t},
                            scene=scene,
                            location=(_SCENE_X[scene], 0),
                        )
        doc.write_metadata(document_name="slide07", channel_names={0: "DAPI", 1: "GFP"})
    return path


@pytest.fixture
def brightfield_czi(tmp_path: Path) -> Path:
    """One scene-less image with a single BGR channel called BF."""
    from pylibCZIrw import czi as pyczi

    path = tmp_path / "bf.czi"
    bgr = np.empty((6, 8, 3), dtype=np.uint8)
    bgr[...] = (1, 2, 3)  # blue, green, red
    with pyczi.create_czi(str(path)) as doc:
        doc.write(data=bgr, plane={"C": 0, "Z": 0, "T": 0})
        doc.write_metadata(document_name="bf", channel_names={0: "BF"})
    return path


def test_czi_lists_each_scene_with_its_size(two_scene_czi: Path):
    assert scene_readers.enumerate_scenes(two_scene_czi) == [
        SceneInfo(0, "slide07 — Scene 0", 8, 6),
        SceneInfo(1, "slide07 — Scene 1", 10, 4),
    ]
    assert scene_readers.scene_dimensions(two_scene_czi, 0) == (8, 6)
    assert scene_readers.scene_dimensions(two_scene_czi, 1) == (10, 4)


def test_czi_scene_is_max_projected_over_z_at_the_first_timepoint(two_scene_czi: Path):
    for scene, (w, h) in _SCENE_WH.items():
        out = scene_readers.read_scene(two_scene_czi, scene)
        assert out.shape == (h, w, 2)
        assert out.dtype == np.uint8
        # Brightest Z plane (z = 1) of T = 0, per channel.
        expected = (_plane_value(scene, 0, 1, 0), _plane_value(scene, 1, 1, 0))
        assert (out == expected).all(), scene
    # Spelled out for scene 1: channel 0 -> 112, channel 1 -> 152.
    assert tuple(scene_readers.read_scene(two_scene_czi, 1)[0, 0]) == (112, 152)


def test_czi_reduced_read_keeps_the_values(two_scene_czi: Path):
    out = scene_readers.read_scene(two_scene_czi, 0, zoom=0.5)
    assert out.shape == (3, 4, 2)
    assert (out == (12, 52)).all()


def test_czi_channel_names_come_from_the_metadata(two_scene_czi: Path):
    assert scene_readers.channel_names(two_scene_czi) == ["DAPI", "GFP"]


def test_czi_without_scenes_is_one_scene_named_after_the_file(brightfield_czi: Path):
    assert scene_readers.enumerate_scenes(brightfield_czi) == [SceneInfo(0, "bf", 8, 6)]
    assert scene_readers.scene_dimensions(brightfield_czi, 0) == (8, 6)


def test_czi_bgr_channel_becomes_three_planes_in_rgb_order(brightfield_czi: Path):
    out = scene_readers.read_scene(brightfield_czi, 0)
    assert out.shape == (6, 8, 3)
    assert (out == (3, 2, 1)).all()  # red, green, blue
    assert scene_readers.channel_names(brightfield_czi) == ["BF R", "BF G", "BF B"]


def test_image_io_dispatches_containers_to_the_scene_reader(two_scene_czi: Path):
    assert [s.scene_index for s in image_io.enumerate_scenes(two_scene_czi)] == [0, 1]
    assert image_io.image_dimensions(two_scene_czi, 1) == (10, 4)
    assert image_io.probe_channels(two_scene_czi, 1) == ["DAPI", "GFP"]
    raw = image_io.load_full_res_raw(two_scene_czi, 1)
    assert raw.shape == (4, 10, 2)
    assert (raw == (112, 152)).all()
    # Measured scene by scene: the longest side is scene 1's 10 px.
    assert image_io.compute_working_scale([(two_scene_czi, 0), (two_scene_czi, 1)], 5) == 0.5


def test_working_copy_of_a_czi_scene(two_scene_czi: Path, tmp_path: Path):
    """Exactly full size x working scale, the scene's own pixels, named per scene."""
    thumbs = tmp_path / "thumbnails"
    section = make_section(
        original_path=str(two_scene_czi),
        thumbnail_path=str(thumbs / "x.ome.tif"),
        scene_index=1,
    )

    out = image_io.ensure_working_copy(section, 0.5)

    assert out.shape == (2, 5, 2)  # 4 x 10 px at half size
    assert (out == (112, 152)).all()
    canonical = thumbs / "slide07-scene01-thumb.ome.tif"
    assert section.thumbnail_path == str(canonical)
    assert image_io.probe_channels(canonical) == ["DAPI", "GFP"]
