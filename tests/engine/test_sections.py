"""Unit tests for add/remove section helpers in ``engine.sections``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from fakes import make_section
from verso.engine.io.scene_readers import SceneInfo
from verso.engine.model.project import Section, thumbnail_filename
from verso.engine.sections import (
    ImageNameConflictError,
    NameConflict,
    delete_section_files,
    make_added_sections,
    natural_name_key,
    next_section_ids,
    unique_new_images,
)


def _section(sid: str, slice_index: int, original: str, thumbs: Path, scene: int = 0) -> Section:
    """A section whose thumbnail has the canonical name inside ``thumbs``."""
    return make_section(
        sid,
        slice_index,
        original_path=original,
        thumbnail_path=str(thumbs / thumbnail_filename(original, scene)),
        scene_index=scene,
    )


# ---------------------------------------------------------------------------
# natural_name_key / next_section_ids
# ---------------------------------------------------------------------------


def test_natural_name_key_orders_numbers_numerically():
    names = ["x/s10.tif", "x/s2.tif", "y/s1_b.tif", "x/s1_a.tif"]
    assert sorted(names, key=natural_name_key) == [
        "x/s1_a.tif",
        "y/s1_b.tif",  # the folder is not part of the key
        "x/s2.tif",
        "x/s10.tif",
    ]


@pytest.mark.parametrize(
    ("existing", "count", "expected"),
    [
        (["s001", "s002", "s003"], 2, ["s004", "s005"]),
        # Gaps are not refilled; ids that are not s<number> do not count.
        (["s001", "s003", "x", "weird", "s12b"], 2, ["s004", "s005"]),
        (["s7"], 1, ["s008"]),
        ([], 3, ["s001", "s002", "s003"]),
    ],
)
def test_next_section_ids_continue_from_the_largest_number(existing, count, expected):
    assert next_section_ids(existing, count) == expected


# ---------------------------------------------------------------------------
# make_added_sections
# ---------------------------------------------------------------------------


def _scenes(monkeypatch, n: int = 1) -> None:
    """Every path has ``n`` scenes of 100 x 80 pixels, without reading any file."""
    monkeypatch.setattr(
        "verso.engine.sections.enumerate_scenes",
        lambda path: [SceneInfo(i, f"Scene {i}", 100, 80) for i in range(n)],
    )


def test_make_added_sections_appends_after_series(tmp_path, monkeypatch):
    _scenes(monkeypatch)
    thumbs = tmp_path / "thumbnails"
    existing = [
        _section("s001", 5, "a/img_01.tif", thumbs),
        _section("s002", 6, "a/img_02.tif", thumbs),
    ]
    new, skipped = make_added_sections(existing, ["b/img_10.tif", "b/img_9.tif"], thumbs)
    assert skipped == []
    # Provisional indices continue past the current max (6), in natural order:
    # img_9 before img_10, which plain string order would reverse.
    assert [(s.slice_index, s.original_path) for s in new] == [
        (7, "b/img_9.tif"),
        (8, "b/img_10.tif"),
    ]
    # Fresh, non-colliding ids.
    assert [s.id for s in new] == ["s003", "s004"]
    assert [Path(s.thumbnail_path) for s in new] == [
        thumbs / "img_9-thumb.ome.tif",
        thumbs / "img_10-thumb.ome.tif",
    ]
    assert all(not s.alignment.is_registered and s.scene_index == 0 for s in new)


def test_make_added_sections_skips_duplicate_original(tmp_path, monkeypatch):
    _scenes(monkeypatch)
    thumbs = tmp_path / "thumbnails"
    existing = [_section("s001", 1, "a/img_01.tif", thumbs)]
    new, skipped = make_added_sections(existing, ["a/img_01.tif", "a/img_02.tif"], thumbs)
    assert [s.original_path for s in new] == ["a/img_02.tif"]
    assert skipped == ["a/img_01.tif"]


@pytest.mark.parametrize(
    ("in_project", "added", "conflict"),
    [
        (
            ["a/img_01.tif"],
            ["b/img_02.tif", "b/img_01.png"],
            ("b/img_01.png", "a/img_01.tif", True),
        ),
        ([], ["a/img_01.tif", "b/img_01.tif"], ("b/img_01.tif", "a/img_01.tif", False)),
    ],
    ids=["taken_in_the_project", "two_new_images_share_a_name"],
)
def test_make_added_sections_adds_nothing_when_a_name_is_taken(
    tmp_path, monkeypatch, in_project, added, conflict
):
    """One clash refuses the whole pick, so a series is never added with a gap."""
    _scenes(monkeypatch)
    thumbs = tmp_path / "thumbnails"
    existing = [_section(f"s{i:03d}", i, path, thumbs) for i, path in enumerate(in_project, 1)]

    with pytest.raises(ImageNameConflictError) as exc:
        make_added_sections(existing, added, thumbs)

    assert exc.value.conflicts == [NameConflict(*conflict)]


# ---------------------------------------------------------------------------
# unique_new_images: the rule for which images a project accepts
# ---------------------------------------------------------------------------


def test_unique_new_images_keeps_the_order_and_leaves_out_duplicates():
    """The same file again is a duplicate, however its path is spelled; not a conflict."""
    unique, duplicates = unique_new_images(
        [("b/img_03.tif", 0), ("a/./img_01.tif", 0), ("b/img_02.tif", 0), ("b/img_03.tif", 0)],
        existing=[("a/img_01.tif", 0)],
    )

    assert unique == [("b/img_03.tif", 0), ("b/img_02.tif", 0)]
    assert duplicates == ["a/./img_01.tif", "b/img_03.tif"]


def test_unique_new_images_reports_every_conflict_ignoring_case_and_extension():
    with pytest.raises(ImageNameConflictError) as exc:
        unique_new_images(
            [("b/Slice_01.tif", 0), ("b/slice_02.tif", 0), ("c/slice_02.png", 0)],
            existing=[("a/slice_01.tif", 0)],
        )

    assert exc.value.conflicts == [
        NameConflict("b/Slice_01.tif", "a/slice_01.tif", other_added=True),
        NameConflict("c/slice_02.png", "b/slice_02.tif", other_added=False),
    ]


def test_unique_new_images_reports_a_container_once_not_once_per_scene():
    existing = [("a/slide.czi", scene) for scene in range(3)]
    new = [("b/slide.czi", scene) for scene in range(5)]

    with pytest.raises(ImageNameConflictError) as exc:
        unique_new_images(new, existing)

    assert exc.value.conflicts == [NameConflict("b/slide.czi", "a/slide.czi", other_added=True)]


def test_unique_new_images_sees_a_file_named_like_a_scene_of_a_container():
    """Scene 1 of ``slide.czi`` and ``slide-scene01.tif`` get the same file names."""
    with pytest.raises(ImageNameConflictError) as exc:
        unique_new_images([("b/slide-scene01.tif", 0)], existing=[("a/slide.czi", 1)])

    assert exc.value.conflicts == [
        NameConflict("b/slide-scene01.tif", "a/slide.czi", other_added=True)
    ]


def test_the_conflict_message_names_both_files_as_plain_paths_and_says_what_to_do():
    error = ImageNameConflictError(
        [NameConflict(r"D:\data\brain2\slice_012.tif", r"D:\data\brain1\slice_012.tif", True)]
    )

    text = str(error)
    assert text.startswith("1 image has the same name as another image:")
    assert (
        "D:\\data\\brain2\\slice_012.tif\n"
        "    same name as D:\\data\\brain1\\slice_012.tif (already added)"
    ) in text
    assert text.endswith("Rename the files, or leave them out, and add the images again.")


def test_the_conflict_message_lists_ten_conflicts_and_counts_the_rest():
    conflicts = [NameConflict(f"b/img_{i:02d}.tif", f"a/img_{i:02d}.tif", False) for i in range(12)]

    text = str(ImageNameConflictError(conflicts))

    assert text.startswith("12 images have the same name as another image:")
    assert "b/img_09.tif" in text and "b/img_10.tif" not in text
    assert "... and 2 more" in text
    assert "(already added)" not in text


def test_make_added_sections_skips_files_that_cannot_be_read(tmp_path):
    """A broken container and a missing image are reported, not added (#134)."""
    thumbs = tmp_path / "thumbnails"
    broken = tmp_path / "broken.czi"
    broken.write_bytes(b"not a real czi")
    missing = tmp_path / "missing.tif"
    good = tmp_path / "img_01.tif"
    tifffile.imwrite(good, np.zeros((8, 10), dtype=np.uint8))

    new, skipped = make_added_sections([], [str(broken), str(missing), str(good)], thumbs)

    assert [s.original_path for s in new] == [str(good)]
    assert skipped == [str(broken), str(missing)]


# ---------------------------------------------------------------------------
# make_added_sections: multi-scene container expansion
# ---------------------------------------------------------------------------


def test_make_added_sections_expands_container_scenes(tmp_path, monkeypatch):
    """A container path expands into one section per scene, scene-numbered."""
    thumbs = tmp_path / "thumbnails"
    _scenes(monkeypatch, 3)

    new, skipped = make_added_sections([], ["data/experiment.czi"], thumbs)

    assert skipped == []
    # Scene 0 keeps the plain name; later scenes get a -sceneNN infix. All three
    # share the one original file and get consecutive ids and slice indices.
    assert [
        (s.id, s.slice_index, s.scene_index, s.original_path, Path(s.thumbnail_path).name)
        for s in new
    ] == [
        ("s001", 1, 0, "data/experiment.czi", "experiment-thumb.ome.tif"),
        ("s002", 2, 1, "data/experiment.czi", "experiment-scene01-thumb.ome.tif"),
        ("s003", 3, 2, "data/experiment.czi", "experiment-scene02-thumb.ome.tif"),
    ]


def test_make_added_sections_dedups_existing_scene(tmp_path, monkeypatch):
    """Re-adding a container skips scenes already in the project, keeps new ones."""
    thumbs = tmp_path / "thumbnails"
    _scenes(monkeypatch, 3)
    existing = [_section("s001", 1, "data/experiment.czi", thumbs, scene=1)]

    new, skipped = make_added_sections(existing, ["data/experiment.czi"], thumbs)

    assert [s.scene_index for s in new] == [0, 2]  # scene 1 skipped as duplicate
    assert skipped == ["data/experiment.czi"]  # reported once


# ---------------------------------------------------------------------------
# delete_section_files
# ---------------------------------------------------------------------------


def test_deleting_a_scene_s_files_keeps_those_of_the_other_scenes(tmp_path):
    thumbs = tmp_path / "thumbnails"
    scene1 = _section("s002", 2, "a/slide.czi", thumbs, scene=1)
    files = [
        thumbs / "slide-thumb.ome.tif",  # scene 0's
        tmp_path / "masks" / "slide-slice-mask.png",
        thumbs / "slide-scene01-thumb.ome.tif",
        tmp_path / "masks" / "slide-scene01-slice-mask.png",
    ]
    for f in files:
        f.parent.mkdir(exist_ok=True)
        f.touch()

    delete_section_files(tmp_path, [scene1])
    delete_section_files(tmp_path, [scene1])  # files already gone are no error

    assert [f.exists() for f in files] == [True, True, False, False]
    assert not (tmp_path / "annotations").exists()  # nothing to delete, nothing created
