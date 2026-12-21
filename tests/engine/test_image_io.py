"""Tests for image IO helpers.

Container (CZI) files are covered in ``test_scene_readers.py``, including the
``image_io`` functions that dispatch to them.
"""

from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from fakes import make_section
from verso.engine.io.image_io import (
    WORKING_SCALE,
    _load_working_copy,
    _save_ome_tiff,
    _stretch_per_channel,
    _stretch_uint8,
    compute_working_scale,
    ensure_working_copy,
    enumerate_scenes,
    guess_slice_indices,
    image_dimensions,
    load_filmstrip_thumbnail,
    load_full_res_raw,
    probe_channels,
    resize_by_scale,
    resize_to_max_side,
)


def _write_tiff(path: Path, height: int, width: int) -> Path:
    tifffile.imwrite(str(path), np.zeros((height, width), dtype=np.uint8))
    return path


def _two_channel_tiff(path: Path, ch0: int = 40, ch1: int = 90, hw=(20, 40)) -> Path:
    """A channels-first ``(2, H, W)`` uint8 TIFF with one constant value per channel."""
    data = np.empty((2, *hw), dtype=np.uint8)
    data[0] = ch0
    data[1] = ch1
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), data)
    return path


def _two_image_ome_tiff(path: Path) -> None:
    """An OME-TIFF holding a 2-channel image, then a 3-channel one, all channels named."""
    with tifffile.TiffWriter(str(path), ome=True) as tif:
        for names in (["a", "b"], ["c", "d", "e"]):
            tif.write(
                np.zeros((len(names), 20, 30), np.uint8),
                photometric="minisblack",
                metadata={"axes": "CYX", "Channel": {"Name": names}},
            )


# ---------------------------------------------------------------------------
# compute_working_scale
# ---------------------------------------------------------------------------


def test_compute_working_scale_fits_largest_image(tmp_path: Path):
    small = _write_tiff(tmp_path / "small.tif", 50, 80)
    big = _write_tiff(tmp_path / "big.tif", 400, 1000)  # long side 1000

    # 200 / 1000 = 0.2, applied uniformly to the whole batch. A (path, scene)
    # entry is measured like a bare path.
    assert compute_working_scale([small, (big, 0)], max_side=200) == 0.2


def test_compute_working_scale_rounds_to_two_decimals(tmp_path: Path):
    big = _write_tiff(tmp_path / "odd.tif", 300, 900)  # 200/900 = 0.2222…

    assert compute_working_scale([big], max_side=200) == 0.22


def test_compute_working_scale_never_upscales(tmp_path: Path):
    small = _write_tiff(tmp_path / "tiny.tif", 30, 40)

    assert compute_working_scale([small], max_side=200) == 1.0


def test_compute_working_scale_skips_unreadable_and_falls_back(tmp_path: Path):
    big = _write_tiff(tmp_path / "big.tif", 400, 1000)
    missing = tmp_path / "missing.tif"

    assert compute_working_scale([missing, big], max_side=200) == 0.2
    assert compute_working_scale([missing]) == WORKING_SCALE == 0.2


# ---------------------------------------------------------------------------
# guess_slice_indices
# ---------------------------------------------------------------------------


def test_guess_slice_indices_picks_most_discriminating_field():
    # Constant mouse id + constant channel; only the section field varies.
    paths = [
        "M1_slide03_section012_DAPI.tif",
        "M1_slide03_section045_DAPI.tif",
        "M1_slide03_section007_DAPI.tif",
    ]
    assert guess_slice_indices(paths) == [12, 45, 7]


def test_guess_slice_indices_accepts_a_superscript_digit_in_a_name():
    """``²`` is a digit for ``str.isdigit`` but not for ``int``; it stays text."""
    assert guess_slice_indices(["a/s1².tif", "a/s2.tif"]) == [1, 2]


def test_guess_slice_indices_preserves_gaps_and_duplicates():
    paths = [
        "img_001.tif",
        "img_002.tif",
        "img_018.tif",  # gap before this one
        "img_018.tif",  # duplicate index (broken slice)
    ]
    assert guess_slice_indices(paths) == [1, 2, 18, 18]


def test_guess_slice_indices_falls_back_to_name_order_when_no_numbers():
    # No numeric field → 1..N by name order, whatever order the files came in.
    paths = ["posterior.tif", "anterior.tif", "middle.tif"]
    assert guess_slice_indices(paths) == [3, 1, 2]


def test_guess_slice_indices_ignores_partial_number_field():
    # The number is absent from one file, so no token position has full coverage
    # → 1..N by *natural* name order: a, a_9, a_10 (plain string order would put
    # a_10 before a_9).
    paths = ["a_10.tif", "a.tif", "a_9.tif"]
    assert guess_slice_indices(paths) == [3, 1, 2]


# ---------------------------------------------------------------------------
# enumerate_scenes / image_dimensions / probe_channels (single-image formats)
# ---------------------------------------------------------------------------


def test_enumerate_scenes_single_image_is_one_scene(tmp_path: Path):
    p = _write_tiff(tmp_path / "img.tif", 40, 30)
    scenes = enumerate_scenes(p)
    assert len(scenes) == 1
    assert (scenes[0].scene_index, scenes[0].name) == (0, "img")
    assert (scenes[0].width, scenes[0].height) == (30, 40)


@pytest.mark.parametrize("name", ["missing.tif", "not_an_image.png"])
def test_enumerate_scenes_raises_for_a_file_that_cannot_be_read(tmp_path: Path, name: str):
    """Callers skip and report such a file, instead of adding a 0x0 scene (#134)."""
    (tmp_path / "not_an_image.png").write_text("just text")

    with pytest.raises(OSError):  # FileNotFoundError, or Pillow's UnidentifiedImageError
        enumerate_scenes(tmp_path / name)


def test_a_png_above_the_pillow_pixel_limit_is_read(tmp_path: Path):
    """Pillow alone refuses more than about 179 megapixels (#127)."""
    path = tmp_path / "large.png"
    Image.new("1", (14000, 13000)).save(path)  # 182 megapixels, a few kB on disk

    assert image_dimensions(path) == (14000, 13000)  # Pillow checks the limit on open


def test_image_dimensions_are_width_then_height(tmp_path: Path):
    gray = _write_tiff(tmp_path / "gray.tif", 10, 20)
    rgb = tmp_path / "rgb.tif"
    tifffile.imwrite(str(rgb), np.zeros((10, 20, 3), dtype=np.uint8))
    channels_first = _two_channel_tiff(tmp_path / "cf.tif", hw=(10, 20))
    png = tmp_path / "a.png"
    Image.new("RGBA", (20, 10)).save(png)

    for path in (gray, rgb, channels_first, png):
        assert image_dimensions(path) == (20, 10), path.name


def test_image_dimensions_of_an_unreadable_tiff_raises(tmp_path: Path):
    """tifffile reads a TIFF's pixels, so a TIFF it cannot open fails here, not later."""
    broken = tmp_path / "broken.tif"
    broken.write_text("not an image")
    with pytest.raises(tifffile.TiffFileError):
        image_dimensions(broken)


def test_probe_channels_reads_ome_names(tmp_path: Path):
    arr = np.zeros((20, 30, 2), dtype=np.uint8)
    path = tmp_path / "with-names.ome.tif"
    _save_ome_tiff(arr, path, channel_names=["DAPI", "GFP"])

    assert probe_channels(path) == ["DAPI", "GFP"]


@pytest.mark.parametrize(
    ("name", "write", "names"),
    [
        pytest.param("plain.tif", lambda p: _write_tiff(p, 20, 30), ["Ch 0"], id="gray"),
        # RGB samples, an "S" axis: last (YXS), or first when stored planar (SYX).
        pytest.param(
            "rgb.tif",
            lambda p: tifffile.imwrite(str(p), np.zeros((20, 30, 3), np.uint8), photometric="rgb"),
            ["Ch 0", "Ch 1", "Ch 2"],
            id="rgb_samples_last",
        ),
        pytest.param(
            "planar.tif",
            lambda p: tifffile.imwrite(
                str(p), np.zeros((3, 20, 30), np.uint8), photometric="rgb", planarconfig="separate"
            ),
            ["Ch 0", "Ch 1", "Ch 2"],
            id="rgb_samples_first",
        ),
        # Channels first, unlabelled (tifffile reports a generic axis) or labelled C.
        pytest.param(
            "stack.tif",
            lambda p: _two_channel_tiff(p, hw=(20, 30)),
            ["Ch 0", "Ch 1"],
            id="channels_first",
        ),
        pytest.param(
            "cyx.tif",
            lambda p: tifffile.imwrite(
                str(p),
                np.zeros((2, 20, 30), np.uint8),
                photometric="minisblack",
                metadata={"axes": "CYX"},
            ),
            ["Ch 0", "Ch 1"],
            id="channels_first_labelled",
        ),
        # Alpha is dropped on load.
        pytest.param(
            "a.png",
            lambda p: Image.new("RGBA", (30, 20)).save(p),
            ["Ch 0", "Ch 1", "Ch 2"],
            id="rgba_png",
        ),
        pytest.param("la.png", lambda p: Image.new("LA", (30, 20)).save(p), ["Ch 0"], id="la_png"),
        pytest.param(
            "cmyk.jpg",
            lambda p: Image.new("CMYK", (30, 20)).save(p),
            ["Ch 0", "Ch 1", "Ch 2", "Ch 3"],
            id="cmyk_jpeg",
        ),
        # A TIFF sample is alpha only when the file says so (#114).
        pytest.param(
            "rgba.tif",
            lambda p: tifffile.imwrite(str(p), np.zeros((20, 30, 4), np.uint8), photometric="rgb"),
            ["Ch 0", "Ch 1", "Ch 2"],
            id="rgba_tiff",
        ),
        pytest.param(
            "fluo4.tif",
            lambda p: tifffile.imwrite(
                str(p),
                np.zeros((20, 30, 4), np.uint16),
                photometric="minisblack",
                planarconfig="contig",
            ),
            ["Ch 0", "Ch 1", "Ch 2", "Ch 3"],
            id="four_samples_not_alpha",
        ),
        # A z-stack is max-projected to one image.
        pytest.param(
            "z5.tif",
            lambda p: tifffile.imwrite(
                str(p), np.zeros((5, 20, 30), np.uint16), imagej=True, metadata={"axes": "ZYX"}
            ),
            ["Ch 0"],
            id="imagej_zstack",
        ),
        # More than 8 channels, labelled or not.
        pytest.param(
            "c9.ome.tif",
            lambda p: tifffile.imwrite(
                str(p), np.zeros((9, 20, 30), np.uint8), photometric="minisblack", ome=True
            ),
            [f"Ch {i}" for i in range(9)],
            id="ome_nine_channels",
        ),
        pytest.param(
            "q9.tif",
            lambda p: tifffile.imwrite(str(p), np.zeros((9, 20, 30), np.uint8)),
            [f"Ch {i}" for i in range(9)],
            id="unlabelled_nine_pages",
        ),
        # An unlabelled stack of RGB pages: only the first page is read.
        pytest.param(
            "rgb_pages.tif",
            lambda p: tifffile.imwrite(
                str(p), np.zeros((2, 20, 30, 3), np.uint8), photometric="rgb"
            ),
            ["Ch 0", "Ch 1", "Ch 2"],
            id="unlabelled_rgb_pages",
        ),
        # OME names of a second image in the file are not the first one's.
        pytest.param(
            "two_images.ome.tif", _two_image_ome_tiff, ["Ch 0", "Ch 1"], id="ome_two_images"
        ),
    ],
)
def test_probe_channels_names_each_channel_the_image_loads_with(tmp_path: Path, name, write, names):
    """No OME names: one generic name per channel of the 30 x 20 image as loaded."""
    path = tmp_path / name
    write(path)

    assert probe_channels(path) == names
    assert load_full_res_raw(path).shape == (20, 30, len(names))


# ---------------------------------------------------------------------------
# axis-aware full-resolution reads (Z max-projection)
# ---------------------------------------------------------------------------


def test_load_full_res_raw_max_projects_labelled_zstack(tmp_path: Path):
    zc = np.random.default_rng(0).integers(0, 1000, size=(4, 2, 10, 12)).astype(np.uint16)
    p = tmp_path / "zstack.tif"
    tifffile.imwrite(str(p), zc, metadata={"axes": "ZCYX"})
    raw = load_full_res_raw(p)
    assert raw.shape == (10, 12, 2)
    assert raw.dtype == np.uint16  # native dtype, not stretched
    # per-channel maximum-intensity projection over Z
    assert np.array_equal(raw[:, :, 0], zc[:, 0].max(axis=0))
    assert np.array_equal(raw[:, :, 1], zc[:, 1].max(axis=0))


def test_load_full_res_raw_keeps_unlabelled_channels_first(tmp_path: Path):
    # No axis metadata: tifffile cannot name the leading axis, which is read as
    # channels (#114).
    cf = np.random.default_rng(1).integers(0, 255, size=(2, 10, 12)).astype(np.uint8)
    p = tmp_path / "cf.tif"
    tifffile.imwrite(str(p), cf)
    raw = load_full_res_raw(p)
    assert raw.shape == (10, 12, 2)
    assert np.array_equal(raw[:, :, 0], cf[0])
    assert np.array_equal(raw[:, :, 1], cf[1])


# ---------------------------------------------------------------------------
# percentile stretch to uint8
# ---------------------------------------------------------------------------


def test_stretch_maps_the_value_range_onto_0_255():
    # 100 pixels each of 100, 200, 300: the 1st percentile is 100 and the 99.8th
    # is 300, so 100 → 0, 200 → 127 (127.5 truncated), 300 → 255.
    image = np.repeat(np.array([100, 200, 300], dtype=np.uint16), 100).reshape(30, 10)
    out = _stretch_uint8(image)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[10, 0] == 127
    assert out[29, 9] == 255


def test_stretch_clips_a_bright_outlier_instead_of_flattening_the_image():
    # One hot pixel in 1000 lies above the 99.8th percentile (300): it saturates
    # and the rest keeps the full range.
    image = np.array([100] * 500 + [300] * 499 + [60000], dtype=np.uint16).reshape(25, 40)
    out = _stretch_uint8(image).ravel()
    assert (out[:500] == 0).all()
    assert (out[500:] == 255).all()


def test_stretch_is_per_channel():
    image = np.zeros((10, 20, 2), dtype=np.uint16)
    image[:, 10:, 0] = 1000
    image[:, 10:, 1] = 50  # a dim channel is stretched by its own range
    out = _stretch_per_channel(image)
    assert (out[:, :10] == 0).all()
    assert (out[:, 10:] == 255).all()


def test_stretch_of_a_constant_plane():
    # Nothing to stretch: uint8 is kept as it is, other dtypes become black.
    assert (_stretch_uint8(np.full((5, 5), 77, dtype=np.uint8)) == 77).all()
    assert (_stretch_uint8(np.full((5, 5), 7700, dtype=np.uint16)) == 0).all()


# ---------------------------------------------------------------------------
# resize
# ---------------------------------------------------------------------------


def test_resize_by_scale():
    image = np.full((10, 20, 2), 7, dtype=np.uint8)
    out, scale = resize_by_scale(image, 0.5)
    assert out.shape == (5, 10, 2)
    assert scale == 0.5
    assert (out == 7).all()

    same, scale = resize_by_scale(image, 1.0)
    assert same is image
    assert scale == 1.0


def test_resize_to_max_side():
    image = np.full((100, 50, 3), 9, dtype=np.uint8)
    out, scale = resize_to_max_side(image, 20)
    assert out.shape == (20, 10, 3)
    assert scale == 0.2
    assert (out == 9).all()

    gray, _ = resize_to_max_side(np.full((100, 50), 9, dtype=np.uint8), 20)
    assert gray.shape == (20, 10)

    same, scale = resize_to_max_side(image, 100)  # already fits
    assert same is image
    assert scale == 1.0


# ---------------------------------------------------------------------------
# OME-TIFF working-copy file
# ---------------------------------------------------------------------------


def test_save_and_load_ome_tiff_preserves_channels(tmp_path: Path):
    arr = np.empty((50, 60, 3), dtype=np.uint8)
    arr[...] = (100, 150, 200)
    path = tmp_path / "test-thumb.ome.tif"
    _save_ome_tiff(arr, path, channel_names=["DAPI", "GFP", "RFP"])

    # On disk: channels first, as the OME axes say.
    with tifffile.TiffFile(str(path)) as tif:
        assert tif.is_ome
        assert tif.series[0].axes == "CYX"
        assert tif.series[0].shape == (3, 50, 60)
        on_disk = tif.series[0].asarray()
    assert [int(on_disk[c, 0, 0]) for c in range(3)] == [100, 150, 200]

    loaded = _load_working_copy(path)
    assert loaded.shape == (50, 60, 3)
    assert (loaded == (100, 150, 200)).all()


# ---------------------------------------------------------------------------
# ensure_working_copy
# ---------------------------------------------------------------------------


def test_working_copy_is_generated_from_the_original(tmp_path: Path):
    """Stretched per channel, scaled, cached as an OME-TIFF; the section is not changed."""
    data = np.zeros((2, 20, 40), dtype=np.uint16)
    data[0, :, 20:] = 3000  # channel 0: dark left half, bright right half
    data[1] = 500  # channel 1: constant
    original = tmp_path / "raw" / "brain.tif"
    original.parent.mkdir()
    tifffile.imwrite(str(original), data)
    thumbs = tmp_path / "proj" / "thumbnails"
    section = make_section(
        original_path=str(original), thumbnail_path=str(thumbs / "brain-thumb.ome.tif")
    )

    full = ensure_working_copy(section, 1.0)

    assert full.shape == (20, 40, 2)
    assert full.dtype == np.uint8
    assert (full[:, :20, 0] == 0).all()
    assert (full[:, 20:, 0] == 255).all()
    assert (full[:, :, 1] == 0).all()
    canonical = thumbs / "brain-thumb.ome.tif"
    assert section.thumbnail_path == str(canonical)
    assert [p.name for p in thumbs.iterdir()] == ["brain-thumb.ome.tif"]  # no temporary file
    assert probe_channels(canonical) == ["Ch 0", "Ch 1"]
    assert image_dimensions(canonical) == (40, 20)


def test_a_failed_working_copy_write_leaves_no_file_behind(tmp_path: Path, monkeypatch):
    """The copy goes to a temporary file that replaces the target only when whole (#132)."""
    original = _two_channel_tiff(tmp_path / "raw" / "brain.tif")
    thumbs = tmp_path / "thumbnails"
    section = make_section(
        original_path=str(original), thumbnail_path=str(thumbs / "brain-thumb.ome.tif")
    )

    def half_write(path, *args, **kwargs):
        Path(path).write_bytes(b"II*\x00 half a file")
        raise OSError("disk full")

    monkeypatch.setattr(tifffile, "imwrite", half_write)

    assert ensure_working_copy(section, 1.0) is not None  # used, just not cached
    assert list(thumbs.iterdir()) == []


def test_working_copy_is_scaled_by_the_working_scale(tmp_path: Path):
    original = _two_channel_tiff(tmp_path / "brain.tif", 40, 90, hw=(20, 40))
    section = make_section(
        original_path=str(original), thumbnail_path=str(tmp_path / "thumbnails" / "x.ome.tif")
    )

    half = ensure_working_copy(section, 0.5)

    assert half.shape == (10, 20, 2)
    assert (half == (40, 90)).all()
    assert image_dimensions(section.thumbnail_path) == (20, 10)


def test_working_copy_reuses_the_cached_file(tmp_path: Path):
    """The cached file wins: the original is not read (here it does not exist)."""
    thumbs = tmp_path / "thumbnails"
    thumbs.mkdir()
    cached = np.empty((16, 24, 2), dtype=np.uint8)
    cached[...] = (11, 22)
    _save_ome_tiff(cached, thumbs / "brain-thumb.ome.tif", channel_names=["a", "b"])
    section = make_section(
        original_path=str(tmp_path / "gone" / "brain.tif"),
        thumbnail_path=str(thumbs / "brain-thumb.ome.tif"),
    )

    out = ensure_working_copy(section, 0.5)

    assert out.shape == (16, 24, 2)  # not rescaled
    assert (out == (11, 22)).all()


@pytest.mark.parametrize(
    ("shape", "dtype", "metadata", "scale"),
    [
        ((200, 300), np.uint16, {}, 0.5),
        ((9, 60, 80), np.uint8, {"axes": "CYX"}, 1.0),
        ((3, 6, 8), np.uint8, {"axes": "CYX"}, 1.0),
    ],
    ids=["gray", "nine-channels", "tiny"],
)
def test_working_copy_from_cache_equals_the_generated_one(
    tmp_path: Path, shape, dtype, metadata, scale
):
    """The cached layout is read from the file, not guessed again from the shape.

    How the original's own layout is guessed is another matter: the two channel
    stacks are outside what that guess handles, which is what made the cached
    copy come back different from the generated one.
    """
    planes = np.random.default_rng(1).integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype)
    original = tmp_path / "planes.tif"
    tifffile.imwrite(str(original), planes, photometric="minisblack", metadata=metadata)
    section = make_section(
        original_path=str(original), thumbnail_path=str(tmp_path / "thumbnails" / "x.ome.tif")
    )

    generated = ensure_working_copy(section, scale)
    from_cache = ensure_working_copy(section, scale)

    np.testing.assert_array_equal(from_cache, generated)


def test_working_copy_without_a_thumbnail_path_goes_next_to_the_original(tmp_path: Path):
    original = _two_channel_tiff(tmp_path / "raw" / "brain.tif")
    section = make_section(original_path=str(original), thumbnail_path="", scene_index=0)

    assert ensure_working_copy(section, 1.0) is not None
    assert (tmp_path / "raw" / "thumbnails" / "brain-thumb.ome.tif").exists()
    assert section.thumbnail_path == ""  # the section is not changed (#132)


def test_working_copy_of_a_missing_original_is_none(tmp_path: Path):
    section = make_section(
        original_path=str(tmp_path / "gone.tif"),
        thumbnail_path=str(tmp_path / "thumbnails" / "gone-thumb.ome.tif"),
    )
    assert ensure_working_copy(section, 0.5) is None
    assert not (tmp_path / "thumbnails").exists()


def test_working_copy_of_an_unreadable_original_raises(tmp_path: Path):
    broken = tmp_path / "broken.tif"
    broken.write_text("not a tiff")
    section = make_section(
        original_path=str(broken), thumbnail_path=str(tmp_path / "thumbnails" / "x.ome.tif")
    )
    with pytest.raises(RuntimeError, match=r"Cannot load image 'broken\.tif'"):
        ensure_working_copy(section, 0.5)


# ---------------------------------------------------------------------------
# load_filmstrip_thumbnail
# ---------------------------------------------------------------------------


def test_filmstrip_thumbnail_is_a_small_gray_max_projection(tmp_path: Path):
    original = _two_channel_tiff(tmp_path / "brain.tif", 40, 90, hw=(300, 600))
    section = make_section(
        original_path=str(original), thumbnail_path=str(tmp_path / "thumbnails" / "x.ome.tif")
    )

    tile = load_filmstrip_thumbnail(section, 1.0)

    assert tile.shape == (75, 150, 3)  # long side = FILMSTRIP_MAX_SIDE
    assert (tile == 90).all()  # brightest channel, same in R, G and B


def test_filmstrip_thumbnail_without_an_image_is_none(tmp_path: Path):
    section = make_section(original_path=str(tmp_path / "gone.tif"), thumbnail_path="")
    assert load_filmstrip_thumbnail(section, 1.0) is None


def test_an_unreadable_thumbnail_is_regenerated_from_the_original(tmp_path: Path):
    original = _two_channel_tiff(tmp_path / "raw" / "brain.tif", 40, 90)
    broken = tmp_path / "thumbnails" / "brain-thumb.ome.tif"
    broken.parent.mkdir()
    broken.write_text("not an image")
    section = make_section(original_path=str(original), thumbnail_path=str(broken))

    out = ensure_working_copy(section, 1.0)

    assert (out == (40, 90)).all()
    canonical = tmp_path / "thumbnails" / "brain-thumb.ome.tif"
    assert section.thumbnail_path == str(canonical)
    assert image_dimensions(canonical) == (40, 20)


def test_probe_channels_of_an_unreadable_file_is_one_channel(tmp_path: Path):
    for name in ("broken.tif", "broken.png"):
        (tmp_path / name).write_text("not an image")
        assert probe_channels(tmp_path / name) == ["Ch 0"]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_stretch_is_the_percentile_formula_for_every_dtype(dtype):
    # Integer images go through a lookup table; the result must be exactly the
    # formula applied to every pixel.
    rng = np.random.default_rng(0)
    image = rng.gamma(2.0, 20.0, (37, 53)).clip(0, 250).astype(dtype)
    lo = float(np.percentile(image, 1.0))
    hi = float(np.percentile(image, 99.8))
    expected = ((image.astype(np.float32) - lo) * (255.0 / (hi - lo))).clip(0, 255).astype(np.uint8)

    np.testing.assert_array_equal(_stretch_uint8(image), expected)
