"""Tests for engine/registration_images.py (no itk needed)."""

from __future__ import annotations

import numpy as np
import pytest

from fakes import CORONAL_25UM, fake_atlas
from verso.engine.registration_images import (
    equalise,
    region_map,
    registration_grid,
    resize,
    section_pixel_um,
    select_registration_channel,
    slice_registration_atlas,
)

# ---------------------------------------------------------------------------
# Registration grid
# ---------------------------------------------------------------------------


def test_pixel_size_follows_the_plane_and_the_working_size():
    # CORONAL_25UM spans 456 x 320 voxels of 25 µm = 11.4 x 8 mm.
    assert section_pixel_um(CORONAL_25UM, 456, 320, 25.0) == pytest.approx(25.0)
    assert section_pixel_um(CORONAL_25UM, 912, 640, 25.0) == pytest.approx(12.5)
    assert section_pixel_um(CORONAL_25UM, 456, 320, 10.0) == pytest.approx(10.0)


@pytest.mark.parametrize("working_scale", [1, 2, 3])
def test_the_grid_has_the_same_physical_size_at_any_working_resolution(working_scale):
    w, h = 800 * working_scale, 600 * working_scale
    pixel_um = 13.5 / working_scale
    assert registration_grid(w, h, pixel_um, 13.5) == (800, 600)


def test_the_grid_never_upsamples():
    assert registration_grid(400, 300, 27.0, 13.5) == (400, 300)


def test_the_grid_has_a_smallest_side():
    assert registration_grid(100, 20, 1.0, 13.5) == (16, 16)


def _atlas_labelled_by_lr_voxel(lr: int, dv: int = 16):
    annotation = np.zeros((4, dv, lr), dtype=np.int32)
    annotation[:, :, :] = np.arange(lr)[None, None, :]  # label = LR voxel
    return fake_atlas(annotation, reference=annotation + 1, resolution_um=25.0)


def test_the_atlas_is_sliced_at_the_centres_of_the_blocks_it_replaces():
    """Grid pixel i covers working pixels 4i..4i+3, which sample the plane at j / N."""
    atlas = _atlas_labelled_by_lr_voxel(128, dv=64)
    # A coronal plane spanning the 128 x 64 voxel face on a 128 x 64 working
    # image (25 µm pixels, one voxel each), registered at 100 µm: a 32 x 16 grid.
    anchoring = [0.0, 2.0, 0.0, 128.0, 0.0, 0.0, 0.0, 0.0, 64.0]

    template, labels = slice_registration_atlas(atlas, anchoring, 128, 64, 100.0)

    assert template.shape == labels.shape == (16, 32)
    assert template.dtype == np.float32 and labels.dtype == np.int32
    # The centre of working pixels 4i..4i+3 is 4i + 1.5, inside voxel 4i + 1;
    # sampling at the block's left edge would give voxel 4i.
    assert labels[0].tolist() == [4 * i + 1 for i in range(32)]
    assert np.all(np.diff(template[0]) > 0)


def test_a_grid_finer_than_a_narrow_image_stays_inside_the_plane():
    """A side under the smallest grid side is sampled finer, from its edge."""
    atlas = _atlas_labelled_by_lr_voxel(4, dv=32)
    # 8 x 64 working pixels of 12.5 µm registered at 25 µm: 4 x 32, widened to 16.
    anchoring = [0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 32.0]

    _, labels = slice_registration_atlas(atlas, anchoring, 8, 64, 25.0)

    assert labels.shape == (32, 16)
    assert labels[0].tolist() == [i // 4 for i in range(16)]  # no column left of the plane


def test_labels_outside_the_atlas_are_zero():
    atlas = fake_atlas(
        np.ones((4, 16, 16), dtype=np.int32), reference=np.ones((4, 16, 16)), resolution_um=25.0
    )
    # The plane starts 16 voxels left of the atlas and is 32 voxels wide.
    anchoring = [-16.0, 2.0, 0.0, 32.0, 0.0, 0.0, 0.0, 0.0, 16.0]
    _, labels = slice_registration_atlas(atlas, anchoring, 32, 16, 25.0)
    assert np.all(labels[:, :16] == 0)
    assert np.all(labels[:, 16:] == 1)


def test_resize_averages_when_shrinking_and_keeps_an_image_of_the_right_size():
    image = np.array([[0.0, 2.0, 4.0, 6.0]], dtype=np.float32).repeat(2, axis=0)
    assert resize(image, 2, 1).tolist() == [[1.0, 5.0]]
    assert resize(image, 4, 2) is image


# ---------------------------------------------------------------------------
# Registration channel
# ---------------------------------------------------------------------------


def _three_channels() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(1.0, 100.0, size=(40, 60, 3)).astype(np.float32)


def test_a_single_channel_image_is_used_as_it_is():
    image = _three_channels()[..., 0]
    out, channel, chosen_by = select_registration_channel(image)
    assert np.array_equal(out, image)
    assert (channel, chosen_by) == (0, "single")
    out, channel, chosen_by = select_registration_channel(image[..., None])
    assert out.shape == image.shape
    assert (channel, chosen_by) == (0, "single")


def test_mean_averages_all_channels():
    image = _three_channels()
    out, channel, chosen_by = select_registration_channel(image, choice="mean")
    assert np.allclose(out, image.mean(axis=2))
    assert (channel, chosen_by) == ("mean", "mean")


def test_an_index_forces_that_channel():
    image = _three_channels()
    out, channel, chosen_by = select_registration_channel(image, choice=2)
    assert np.array_equal(out, image[..., 2])
    assert (channel, chosen_by) == (2, "index")


def test_a_name_forces_that_channel_whatever_its_case():
    image = _three_channels()
    out, channel, chosen_by = select_registration_channel(
        image, choice="gfp", channel_names=["DAPI", "GFP", "Cy5"]
    )
    assert np.array_equal(out, image[..., 1])
    assert (channel, chosen_by) == (1, "name")


@pytest.mark.parametrize("name", ["DAPI", "Hoechst 33342", "DRAQ5", "TO-PRO-3", "nuc"])
def test_auto_takes_the_channel_named_like_a_nuclear_stain(name):
    image = _three_channels()
    _, channel, chosen_by = select_registration_channel(image, channel_names=["GFP", "Cy5", name])
    assert (channel, chosen_by) == (2, "nuclear name")


def test_an_unknown_name_is_chosen_automatically():
    image = _three_channels()
    _, channel, chosen_by = select_registration_channel(
        image, choice="mCherry", channel_names=["GFP", "DAPI", "Cy5"]
    )
    assert (channel, chosen_by) == (1, "nuclear name")


def test_a_blank_nuclear_channel_is_not_taken():
    image = _three_channels()
    image[..., 0] = 7.0  # a DAPI channel with no signal
    _, channel, chosen_by = select_registration_channel(image, channel_names=["DAPI", "GFP", "Cy5"])
    assert (channel, chosen_by) == ("mean", "no template")


def test_without_a_nuclear_name_auto_takes_the_channel_that_looks_like_the_template():
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    template = (
        100.0
        + 60.0 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
        + 40.0 * np.exp(-(((xx - 80) / 30) ** 2 + ((yy - 60) / 25) ** 2))
    ).astype(np.float32)
    rng = np.random.default_rng(1)
    noise = rng.uniform(0.0, 255.0, size=template.shape).astype(np.float32)
    inverted = template.max() - template  # same structure, opposite polarity
    image = np.dstack([noise, inverted, np.full_like(template, 3.0)])

    out, channel, chosen_by = select_registration_channel(
        image, channel_names=["a", "b", "c"], template=template, pixel_um=50.0
    )

    assert (channel, chosen_by) == (1, "structure")
    assert np.array_equal(out, inverted)


def test_the_structure_match_looks_only_at_the_tissue():
    """A channel that is noise outside the tissue mask still wins on the tissue."""
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    template = (100.0 + 60.0 * np.sin(xx / 9.0) * np.cos(yy / 7.0)).astype(np.float32)
    rng = np.random.default_rng(2)
    noise = rng.uniform(0.0, 255.0, size=template.shape).astype(np.float32)
    mask = np.zeros(template.shape, dtype=bool)
    mask[20:100, 30:130] = True
    tissue_only = np.where(mask, template, noise)
    blank_in_tissue = np.where(mask, 5.0, template)  # signal only outside the tissue
    image = np.dstack([noise, blank_in_tissue, tissue_only])

    _, channel, chosen_by = select_registration_channel(
        image, channel_names=["a", "b", "c"], template=template, mask=mask, pixel_um=50.0
    )

    assert (channel, chosen_by) == (2, "structure")


def test_an_empty_choice_does_not_match_an_unnamed_channel():
    image = _three_channels()
    _, channel, chosen_by = select_registration_channel(
        image, choice="", channel_names=["", "DAPI", ""]
    )
    assert (channel, chosen_by) == (1, "nuclear name")


# ---------------------------------------------------------------------------
# Contrast and region map
# ---------------------------------------------------------------------------


def test_without_clahe_the_image_is_only_scaled_to_its_maximum():
    image = np.array([[0.0, 50.0], [100.0, 200.0]], dtype=np.float32)
    assert equalise(image, "none").tolist() == [[0.0, 0.25], [0.5, 1.0]]
    assert equalise(np.zeros((2, 2)), "none").tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_clahe_raises_the_contrast_of_a_dim_part_of_the_image():
    xx = np.mgrid[0:128, 0:128][1].astype(np.float32)
    stripes = 1.0 + 0.2 * np.sin(xx / 3.0)
    gradient = 0.1 + 0.9 * (xx / 127.0)  # ten times brighter on the right
    image = stripes * gradient

    plain = equalise(image, "none")
    even = equalise(image, "clahe")

    assert even.min() >= 0.0 and even.max() <= 1.0
    dim = np.s_[:, :32]
    assert even[dim].std() > 1.2 * plain[dim].std()


def test_each_region_gets_the_median_of_the_section_inside_it():
    labels = np.zeros((6, 12), dtype=np.int32)
    labels[:, 3:7] = 5
    labels[:, 7:] = 9
    section = np.where(labels == 5, 0.2, 0.8).astype(np.float32)
    section[labels == 0] = 0.05
    section[0, 3] = 1.0  # one outlier does not move a median
    tissue = labels > 0

    out = region_map(labels, section, tissue)

    assert out.dtype == np.float32 and out.shape == labels.shape
    assert np.allclose(out[labels == 5], 0.2)
    assert np.allclose(out[labels == 9], 0.8)
    assert np.allclose(out[labels == 0], 0.05)


def test_a_region_with_too_little_tissue_gets_the_tissue_median():
    labels = np.full((6, 12), 5, dtype=np.int32)
    labels[0, :3] = 9  # three pixels: too few for a median of its own
    section = np.full(labels.shape, 0.4, dtype=np.float32)
    section[labels == 9] = 0.9
    tissue = np.ones(labels.shape, dtype=bool)

    out = region_map(labels, section, tissue)

    assert np.allclose(out, 0.4)


def test_only_tissue_pixels_vote_for_a_region():
    labels = np.full((6, 12), 5, dtype=np.int32)
    section = np.full(labels.shape, 0.3, dtype=np.float32)
    section[:, 6:] = 0.9
    tissue = np.zeros(labels.shape, dtype=bool)
    tissue[:, :6] = True

    out = region_map(labels, section, tissue)

    assert np.allclose(out, 0.3)
