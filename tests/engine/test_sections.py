"""Unit tests for add/remove section helpers in ``engine.sections``."""

from __future__ import annotations

from pathlib import Path

from fakes import make_section
from verso.engine.io.scene_readers import SceneInfo
from verso.engine.model.project import Section
from verso.engine.sections import (
    make_added_sections,
    natural_name_key,
    next_section_ids,
    removed_section_artifacts,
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


def test_make_added_sections_skips_stem_collision(tmp_path):
    # Same stem in a different folder maps to the same thumbnail filename.
    thumbs = tmp_path / "thumbnails"
    existing = [_section("s001", 1, "a/img_01.tif", thumbs)]
    new, skipped = make_added_sections(existing, ["b/img_01.tif"], thumbs)
    assert new == []
    assert skipped == ["b/img_01.tif"]


def test_make_added_sections_skips_intra_batch_stem_collision(tmp_path):
    thumbs = tmp_path / "thumbnails"
    new, skipped = make_added_sections([], ["a/img_01.tif", "b/img_01.tif"], thumbs)
    assert [s.original_path for s in new] == ["a/img_01.tif"]
    assert skipped == ["b/img_01.tif"]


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
