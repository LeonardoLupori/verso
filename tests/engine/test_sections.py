"""Unit tests for add/remove section helpers in ``engine.sections``."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import make_section
from verso.engine.io.scene_readers import SceneInfo
from verso.engine.model.project import Section
from verso.engine.sections import (
    ImageNameConflictError,
    NameConflict,
    make_added_sections,
    natural_name_key,
    next_section_ids,
    removed_section_artifacts,
    unique_new_images,
)


def _section(sid: str, slice_index: int, original: str, thumbs: Path, scene: int = 0) -> Section:
    """A section whose thumbnail has the canonical name inside ``thumbs``."""
    suffix = f"-scene{scene:02d}" if scene else ""
    return make_section(
        sid,
        slice_index,
        original_path=original,
        thumbnail_path=str(thumbs / f"{Path(original).stem}{suffix}-thumb.ome.tif"),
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


def test_next_section_ids_continues_from_max():
    assert next_section_ids(["s001", "s002", "s003"], 2) == ["s004", "s005"]


def test_next_section_ids_ignores_gaps_and_ids_of_another_form():
    # Gaps are not refilled; ids that are not s<number> do not count.
    assert next_section_ids(["s001", "s003", "x", "weird", "s12b"], 2) == ["s004", "s005"]
    assert next_section_ids(["s7"], 1) == ["s008"]


def test_next_section_ids_empty_project():
    assert next_section_ids([], 3) == ["s001", "s002", "s003"]


# ---------------------------------------------------------------------------
# make_added_sections
# ---------------------------------------------------------------------------


def test_make_added_sections_appends_after_series(tmp_path):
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


def test_make_added_sections_skips_duplicate_original(tmp_path):
    thumbs = tmp_path / "thumbnails"
    existing = [_section("s001", 1, "a/img_01.tif", thumbs)]
    new, skipped = make_added_sections(existing, ["a/img_01.tif", "a/img_02.tif"], thumbs)
    assert [s.original_path for s in new] == ["a/img_02.tif"]
    assert skipped == ["a/img_01.tif"]


def test_make_added_sections_adds_nothing_when_a_name_is_taken_in_the_project(tmp_path):
    """One clash refuses the whole pick, so a series is never added with a gap."""
    thumbs = tmp_path / "thumbnails"
    existing = [_section("s001", 1, "a/img_01.tif", thumbs)]

    with pytest.raises(ImageNameConflictError) as exc:
        make_added_sections(existing, ["b/img_02.tif", "b/img_01.png"], thumbs)

    assert exc.value.conflicts == [NameConflict("b/img_01.png", "a/img_01.tif", other_added=True)]


def test_make_added_sections_adds_nothing_when_two_new_images_share_a_name(tmp_path):
    thumbs = tmp_path / "thumbnails"

    with pytest.raises(ImageNameConflictError) as exc:
        make_added_sections([], ["a/img_01.tif", "b/img_01.tif"], thumbs)

    assert exc.value.conflicts == [NameConflict("b/img_01.tif", "a/img_01.tif", other_added=False)]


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


def test_make_added_sections_skips_a_container_whose_scenes_cannot_be_read(tmp_path):
    thumbs = tmp_path / "thumbnails"
    broken = tmp_path / "broken.czi"
    broken.write_bytes(b"not a real czi")
    new, skipped = make_added_sections([], [str(broken), "a/img_01.tif"], thumbs)
    assert [s.original_path for s in new] == ["a/img_01.tif"]
    assert skipped == [str(broken)]


# ---------------------------------------------------------------------------
# make_added_sections: multi-scene container expansion
# ---------------------------------------------------------------------------


def _three_scenes(monkeypatch) -> None:
    """Every path has three scenes (stands in for reading a CZI)."""
    monkeypatch.setattr(
        "verso.engine.sections.enumerate_scenes",
        lambda path: [SceneInfo(i, f"Scene {i}", 100, 80) for i in range(3)],
    )


def test_make_added_sections_expands_container_scenes(tmp_path, monkeypatch):
    """A container path expands into one section per scene, scene-numbered."""
    thumbs = tmp_path / "thumbnails"
    _three_scenes(monkeypatch)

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
    _three_scenes(monkeypatch)
    existing = [_section("s001", 1, "data/experiment.czi", thumbs, scene=1)]

    new, skipped = make_added_sections(existing, ["data/experiment.czi"], thumbs)

    assert [s.scene_index for s in new] == [0, 2]  # scene 1 skipped as duplicate
    assert skipped == ["data/experiment.czi"]  # reported once


# ---------------------------------------------------------------------------
# removed_section_artifacts
# ---------------------------------------------------------------------------


def test_removed_section_artifacts_lists_own_files(tmp_path):
    thumbs = tmp_path / "thumbnails"
    section = _section("s001", 1, "a/img_01.tif", thumbs)
    others = [_section("s002", 2, "a/img_02.tif", thumbs)]
    assert removed_section_artifacts(section, others) == [
        thumbs / "img_01-thumb.ome.tif",
        tmp_path / "masks" / "img_01-slice-mask.png",
    ]


def test_removed_section_artifacts_excludes_shared_files(tmp_path):
    # A surviving section sharing the same stem must keep its files.
    thumbs = tmp_path / "thumbnails"
    section = _section("s001", 1, "a/img_01.tif", thumbs)
    survivor = _section("s002", 2, "b/img_01.tif", thumbs)  # same stem
    assert removed_section_artifacts(section, [survivor]) == []


def test_removed_section_artifacts_keeps_other_scenes_of_the_same_file(tmp_path):
    thumbs = tmp_path / "thumbnails"
    scene0 = _section("s001", 1, "a/slide.czi", thumbs, scene=0)
    scene1 = _section("s002", 2, "a/slide.czi", thumbs, scene=1)
    assert removed_section_artifacts(scene1, [scene0]) == [
        thumbs / "slide-scene01-thumb.ome.tif",
        tmp_path / "masks" / "slide-scene01-slice-mask.png",
    ]
