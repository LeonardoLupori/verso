"""Tests for the annotation model and folder-based I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from verso.engine.io.annotation_io import (
    annotation_titles,
    annotations_dir,
    delete_annotation_entries,
    guess_point_columns,
    load_annotation,
    load_annotations,
    load_points_csv,
    read_csv_header,
    read_points_csv,
    save_annotations,
    slugify,
    unique_name,
    write_points_csv,
)
from verso.engine.model.annotation import (
    AREA,
    POINT_SERIES,
    AnnotationPoint,
    AreaAnnotation,
    PointSeries,
)

# ---------------------------------------------------------------------------
# CSV round-trip and import
# ---------------------------------------------------------------------------


def test_points_csv_round_trip(tmp_path: Path):
    points = [
        AnnotationPoint(12043.0, 8801.5, "slide07_s03.tif"),
        AnnotationPoint(1.0, 2.0, "b.tif"),
    ]
    path = tmp_path / "points.csv"
    write_points_csv(path, points)
    assert read_points_csv(path) == points


def test_load_points_csv_without_image_uses_default(tmp_path: Path):
    path = tmp_path / "cells.csv"
    path.write_text("x,y\n10,20\n30,40\n", encoding="utf-8")
    points = load_points_csv(path, "x", "y", image_col=None, default_image="cur.tif")
    assert points == [
        AnnotationPoint(10.0, 20.0, "cur.tif"),
        AnnotationPoint(30.0, 40.0, "cur.tif"),
    ]


def test_load_points_csv_empty_image_cell_uses_default(tmp_path: Path):
    path = tmp_path / "cells.csv"
    path.write_text("x,y,image\n10,20,a.tif\n30,40,\n", encoding="utf-8")
    points = load_points_csv(path, "x", "y", "image", default_image="cur.tif")
    assert [p.image for p in points] == ["a.tif", "cur.tif"]


def test_read_points_csv_follows_the_header_order(tmp_path: Path):
    path = tmp_path / "points.csv"
    path.write_text("Image,Y,X\na.tif,2,1\nb.tif,oops,3\n", encoding="utf-8")
    assert read_points_csv(path) == [AnnotationPoint(1.0, 2.0, "a.tif")]


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        ("x,y,image\n1.5,2,a.tif\n", "utf-8-sig"),  # Excel "CSV UTF-8": byte-order mark
        ("x;y;image\n1,5;2;a.tif\n", "utf-8"),  # ";" columns, decimal comma
        ("x\ty\timage\n1.5\t2\ta.tif\n", "utf-8"),
    ],
    ids=["bom", "semicolon", "tab"],
)
def test_points_csv_saved_by_a_spreadsheet_program_is_read(tmp_path: Path, text, encoding):
    path = tmp_path / "points.csv"
    path.write_text(text, encoding=encoding)

    assert read_csv_header(path) == ["x", "y", "image"]
    assert read_points_csv(path) == [AnnotationPoint(1.5, 2.0, "a.tif")]
    assert load_points_csv(path, "x", "y", "image") == [AnnotationPoint(1.5, 2.0, "a.tif")]


def test_a_comma_is_a_decimal_separator_only_where_it_does_not_separate_columns(tmp_path: Path):
    path = tmp_path / "cells.csv"
    path.write_text('x,y\n"1,234",2\n3,4\n', encoding="utf-8")  # a thousands separator
    assert load_points_csv(path, "x", "y") == [AnnotationPoint(3.0, 4.0, "")]

    path.write_text("x;y;Mean, ch1\n1,5;2;7\n", encoding="utf-8")
    assert read_csv_header(path) == ["x", "y", "Mean, ch1"]
    assert load_points_csv(path, "x", "y") == [AnnotationPoint(1.5, 2.0, "")]


def test_points_csv_in_the_system_encoding_is_read(tmp_path: Path, monkeypatch):
    """Excel's plain "CSV" is not UTF-8 (#129)."""
    monkeypatch.setattr("locale.getencoding", lambda: "cp1252")
    path = tmp_path / "cells.csv"
    path.write_text("x,y,area (µm²)\n1,2,3\n", encoding="cp1252")

    assert read_csv_header(path) == ["x", "y", "area (µm²)"]
    assert load_points_csv(path, "x", "y") == [AnnotationPoint(1.0, 2.0, "")]


def test_load_points_csv_skips_unparsable_rows(tmp_path: Path):
    path = tmp_path / "cells.csv"
    path.write_text("x,y,image\n10,20,a.tif\nnan_header,,a.tif\n30,40,a.tif\n", encoding="utf-8")
    points = load_points_csv(path, "x", "y", "image")
    assert points == [AnnotationPoint(10.0, 20.0, "a.tif"), AnnotationPoint(30.0, 40.0, "a.tif")]


# ---------------------------------------------------------------------------
# Smart column guessing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("columns", "guess"),
    [
        (["x", "y", "image"], {"x": "x", "y": "y", "image": "image"}),
        (
            ["Centroid_X", "CENTROID_Y", "FileName", "area"],
            {"x": "Centroid_X", "y": "CENTROID_Y", "image": "FileName"},
        ),
        (["pos_x", "pos_y"], {"x": "pos_x", "y": "pos_y", "image": None}),
        (["foo", "bar"], {"x": None, "y": None, "image": None}),
    ],
    ids=["exact", "aliases_case_insensitive", "missing_image_is_none", "unresolvable_is_none"],
)
def test_guess_point_columns(columns, guess):
    assert guess_point_columns(columns) == guess


# ---------------------------------------------------------------------------
# Slugs
# ---------------------------------------------------------------------------


def test_slugify_sanitises_and_falls_back():
    assert slugify("cells ch1") == "cells_ch1"
    assert slugify("  a/b:c  ") == "a_b_c"
    assert slugify("///") == "annotation"


# ---------------------------------------------------------------------------
# Folder persistence
# ---------------------------------------------------------------------------


def test_save_load_annotations_round_trip(tmp_path: Path):
    anns = [
        PointSeries(title="cells ch1", color=(255, 0, 0), points=[AnnotationPoint(1, 2, "a.tif")]),
        PointSeries(title="cells ch2", color=(0, 255, 0), visible=False, point_size=4),
    ]
    save_annotations(tmp_path, anns)

    loaded = load_annotations(tmp_path)
    assert loaded == anns
    assert [a.type for a in loaded] == [POINT_SERIES, POINT_SERIES]
    # Folders are named by slug of the title.
    assert (annotations_dir(tmp_path) / "cells_ch1" / "annotation.json").exists()
    assert (annotations_dir(tmp_path) / "cells_ch1" / "points.csv").exists()


def test_save_annotations_deduplicates_folder_names(tmp_path: Path):
    anns = [PointSeries(title="dupe"), PointSeries(title="dupe")]
    save_annotations(tmp_path, anns)
    names = sorted(p.name for p in annotations_dir(tmp_path).iterdir())
    assert names == ["dupe", "dupe_2"]
    assert len(load_annotations(tmp_path)) == 2


def test_save_annotations_removes_stale_folders(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="keep"), PointSeries(title="drop")])
    assert (annotations_dir(tmp_path) / "drop").exists()

    # A later save with a smaller set prunes the removed annotation's folder.
    save_annotations(tmp_path, [PointSeries(title="keep")])
    remaining = sorted(p.name for p in annotations_dir(tmp_path).iterdir())
    assert remaining == ["keep"]


def test_load_annotations_missing_folder_is_empty(tmp_path: Path):
    assert load_annotations(tmp_path) == []


def test_load_annotation_rejects_an_unknown_type(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="cells")])
    folder = annotations_dir(tmp_path) / "cells"
    (folder / "annotation.json").write_text('{"type": "polygon", "title": "cells"}')
    with pytest.raises(ValueError, match="Unsupported annotation type 'polygon'"):
        load_annotation(folder)
    # Loading the whole project skips it rather than failing.
    assert load_annotations(tmp_path) == []


def test_load_annotations_skips_folder_without_metadata(tmp_path: Path):
    root = annotations_dir(tmp_path)
    (root / "not_an_annotation").mkdir(parents=True)
    (root / "not_an_annotation" / "points.csv").write_text("x,y,image\n", encoding="utf-8")
    assert load_annotations(tmp_path) == []


# ---------------------------------------------------------------------------
# Area annotations
# ---------------------------------------------------------------------------


def _mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    """A bool mask of shape (h, w) with ``box`` = (r0, r1, c0, c1) set True."""
    m = np.zeros((h, w), dtype=bool)
    r0, r1, c0, c1 = box
    m[r0:r1, c0:c1] = True
    return m


def test_area_save_load_round_trip(tmp_path: Path):
    masks = {
        "s001.tif": _mask(20, 30, (2, 10, 3, 12)),
        "s005.tif": _mask(20, 30, (5, 15, 8, 20)),
    }
    area = AreaAnnotation(
        title="injection", color=(255, 0, 0), opacity=0.4, visible=False, masks=masks
    )
    save_annotations(tmp_path, [area])

    loaded = load_annotations(tmp_path)
    assert len(loaded) == 1
    got = loaded[0]
    assert isinstance(got, AreaAnnotation)
    assert got.type == AREA
    assert got.title == "injection"
    assert got.color == (255, 0, 0)
    assert got.opacity == 0.4
    assert got.visible is False
    assert set(got.masks) == {"s001.tif", "s005.tif"}
    for name, mask in masks.items():
        assert np.array_equal(got.masks[name], mask)
    # Mask files are named <image>.png so the basename round-trips.
    assert (annotations_dir(tmp_path) / "injection" / "masks" / "s001.tif.png").exists()


def test_area_skips_and_prunes_empty_masks(tmp_path: Path):
    area = AreaAnnotation(
        title="a",
        masks={"s001.tif": _mask(10, 10, (1, 5, 1, 5)), "s002.tif": np.zeros((10, 10), bool)},
    )
    save_annotations(tmp_path, [area])
    masks_dir = annotations_dir(tmp_path) / "a" / "masks"
    # The all-False mask leaves no PNG behind.
    assert (masks_dir / "s001.tif.png").exists()
    assert not (masks_dir / "s002.tif.png").exists()
    assert set(load_annotations(tmp_path)[0].masks) == {"s001.tif"}


def test_area_save_prunes_removed_section_mask(tmp_path: Path):
    area = AreaAnnotation(
        title="a",
        masks={"s001.tif": _mask(10, 10, (1, 5, 1, 5)), "s002.tif": _mask(10, 10, (2, 6, 2, 6))},
    )
    save_annotations(tmp_path, [area])
    masks_dir = annotations_dir(tmp_path) / "a" / "masks"
    assert (masks_dir / "s002.tif.png").exists()

    # Drop one section's mask and re-save: its PNG must be pruned.
    area.masks.pop("s002.tif")
    save_annotations(tmp_path, [area])
    assert not (masks_dir / "s002.tif.png").exists()
    assert (masks_dir / "s001.tif.png").exists()


# ---------------------------------------------------------------------------
# Saving never deletes what it did not load (issue #82)
# ---------------------------------------------------------------------------


def test_load_records_the_folder(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="a b"), PointSeries(title="a b")])
    assert [a.folder for a in load_annotations(tmp_path)] == ["a_b", "a_b_2"]


def test_save_keeps_an_unreadable_annotation_folder(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="cells"), PointSeries(title="other")])
    (annotations_dir(tmp_path) / "cells" / "annotation.json").write_text("{not json")

    loaded = load_annotations(tmp_path)
    assert [a.title for a in loaded] == ["other"]
    save_annotations(tmp_path, [*loaded, PointSeries(title="new")])

    names = sorted(p.name for p in annotations_dir(tmp_path).iterdir())
    assert names == ["cells", "new", "other"]


def test_save_with_owned_leaves_other_folders_alone(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="cells", points=[AnnotationPoint(1, 2, "a")])])

    # A session whose load never arrived: it owns nothing, and its own "cells"
    # must not overwrite the one on disk.
    save_annotations(tmp_path, [PointSeries(title="cells")], owned=set())

    names = sorted(p.name for p in annotations_dir(tmp_path).iterdir())
    assert names == ["cells", "cells_2"]
    by_folder = {a.folder: a for a in load_annotations(tmp_path)}
    assert len(by_folder["cells"].points) == 1


def test_save_with_owned_removes_deleted_and_renamed(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="keep"), PointSeries(title="drop")])
    loaded = load_annotations(tmp_path)
    owned = {a.folder for a in loaded}
    keep = next(a for a in loaded if a.title == "keep")
    keep.title = "renamed"

    save_annotations(tmp_path, [keep], owned=owned)

    assert sorted(p.name for p in annotations_dir(tmp_path).iterdir()) == ["renamed"]
    assert keep.folder == "renamed"


# ---------------------------------------------------------------------------
# Names that differ only in letter case (issue #112)
# ---------------------------------------------------------------------------


def _folders(project_dir: Path) -> list[str]:
    return sorted(p.name for p in annotations_dir(project_dir).iterdir())


def test_unique_name_ignores_letter_case():
    assert unique_name("cells", []) == "cells"
    assert unique_name("Cells", {"cells"}) == "Cells_2"
    assert unique_name("cells", {"Cells", "CELLS_2"}) == "cells_3"
    assert unique_name("cells", ["Cells"], "{} {}") == "cells 2"


@pytest.mark.parametrize("with_owned", [True, False])
def test_case_only_rename_keeps_the_annotation(tmp_path: Path, with_owned: bool):
    save_annotations(tmp_path, [PointSeries(title="cells", points=[AnnotationPoint(1, 2, "a")])])
    (loaded,) = load_annotations(tmp_path)
    loaded.title = "Cells"

    for _ in range(2):  # the second save starts from what the first recorded
        owned = {loaded.folder} if with_owned else None
        save_annotations(tmp_path, [loaded], owned=owned)
        # The folder keeps its spelling: it is the same folder on Windows and macOS.
        assert _folders(tmp_path) == ["cells"]
        assert loaded.folder == "cells"

    (reloaded,) = load_annotations(tmp_path)
    assert reloaded.title == "Cells"
    assert len(reloaded.points) == 1


def test_titles_differing_only_in_case_get_their_own_folders(tmp_path: Path):
    upper = PointSeries(title="Cells", points=[AnnotationPoint(1, 2, "a")] * 2)
    lower = PointSeries(title="cells", points=[AnnotationPoint(1, 2, "a")] * 5)
    save_annotations(tmp_path, [upper, lower])

    assert _folders(tmp_path) == ["Cells", "cells_2"]
    assert {a.title: len(a.points) for a in load_annotations(tmp_path)} == {"Cells": 2, "cells": 5}


def test_new_annotation_does_not_take_a_foreign_folder_of_another_case(tmp_path: Path):
    save_annotations(tmp_path, [PointSeries(title="cells", points=[AnnotationPoint(1, 2, "a")])])

    new = PointSeries(title="Cells")
    save_annotations(tmp_path, [new], owned=set())

    assert _folders(tmp_path) == ["Cells_2", "cells"]
    assert new.folder == "Cells_2"
    by_folder = {a.folder: a for a in load_annotations(tmp_path)}
    assert len(by_folder["cells"].points) == 1


def test_area_mask_saved_under_another_case_replaces_its_file(tmp_path: Path):
    save_annotations(
        tmp_path, [AreaAnnotation(title="a", masks={"A.tif": _mask(10, 10, (1, 2, 1, 2))})]
    )
    masks_dir = annotations_dir(tmp_path) / "a" / "masks"

    new = _mask(10, 10, (2, 6, 2, 6))
    save_annotations(tmp_path, [AreaAnnotation(title="a", masks={"a.tif": new})])

    assert [p.name for p in masks_dir.iterdir()] == ["A.tif.png"]
    (reloaded,) = load_annotations(tmp_path)
    assert np.array_equal(reloaded.masks["A.tif"], new)


def test_area_masks_differing_only_in_case_keep_the_first(tmp_path: Path):
    first, second = _mask(10, 10, (1, 2, 1, 2)), _mask(10, 10, (2, 6, 2, 6))
    area = AreaAnnotation(title="a", masks={"A.tif": first, "a.tif": second})
    assert area.mask_key("A.TIF") == "A.tif"  # the mask every reader uses
    save_annotations(tmp_path, [area])

    (reloaded,) = load_annotations(tmp_path)
    assert list(reloaded.masks) == ["A.tif"]
    assert np.array_equal(reloaded.masks["A.tif"], first)


def test_mask_key_is_the_image_key_when_the_area_has_no_mask_for_it():
    area = AreaAnnotation(title="a", masks={"s001.tif": np.ones((2, 2), bool)})
    assert area.mask_key("S001.TIF") == "s001.tif"
    assert area.mask_key("s002.tif") == "s002.tif"


def test_annotation_titles_are_those_of_one_type(tmp_path: Path):
    save_annotations(tmp_path, [AreaAnnotation(title="lesion"), PointSeries(title="cells")])

    assert annotation_titles(tmp_path, AREA) == ["lesion"]
    assert annotation_titles(tmp_path, POINT_SERIES) == ["cells"]
    assert annotation_titles(tmp_path / "no-project", POINT_SERIES) == []


# ---------------------------------------------------------------------------
# Deleting a removed image's entries (issue #143)
# ---------------------------------------------------------------------------


def test_deleting_an_image_s_entries_keeps_everything_else(tmp_path: Path, monkeypatch):
    """In every folder, also one that does not load, whatever spelling names the image."""
    # The "not_utf8" file below must be unreadable on every system: on Windows the
    # system's own encoding (cp1252) would read it.
    monkeypatch.setattr("locale.getencoding", lambda: "utf-8")
    save_annotations(
        tmp_path,
        [
            PointSeries(
                title="cells",
                points=[
                    AnnotationPoint(1, 2, "slide.czi"),  # the image's first scene
                    AnnotationPoint(3, 4, "C:/data/SLIDE.CZI"),
                    AnnotationPoint(5, 6, "slide-scene01"),  # its second scene
                ],
            ),
            PointSeries(title="untouched", points=[AnnotationPoint(7, 8, "slide-scene01")]),
            AreaAnnotation(
                title="injection",
                masks={
                    "Slide.czi": _mask(4, 4, (0, 2, 0, 2)),
                    "slide-scene01": _mask(4, 4, (1, 3, 1, 3)),
                },
            ),
        ],
    )
    root = annotations_dir(tmp_path)
    unloaded = root / "unloaded"
    unloaded.mkdir()
    (unloaded / "annotation.json").write_text("{not json")
    write_points_csv(
        unloaded / "points.csv", [AnnotationPoint(1, 1, "slide.czi"), AnnotationPoint(2, 2, "b")]
    )
    not_utf8 = root / "not_utf8"
    not_utf8.mkdir()
    (not_utf8 / "annotation.json").write_text("{}")
    (not_utf8 / "points.csv").write_bytes(b"x,y,image\n1,2,slide.czi\n3,4,caf\xe9.tif\n")
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}

    delete_annotation_entries(tmp_path, ["slide.czi"])

    after = {a.folder: a for a in load_annotations(tmp_path)}
    assert [p.image for p in after["cells"].points] == ["slide-scene01"]
    assert list(after["injection"].masks) == ["slide-scene01"]
    assert [p.image for p in read_points_csv(unloaded / "points.csv")] == ["b"]
    changed = {f.relative_to(root).as_posix() for f in before if before[f] != _bytes(f)}
    assert changed == {
        "cells/points.csv",
        "injection/masks/Slide.czi.png",
        "unloaded/points.csv",
    }
    assert _folders(tmp_path) == ["cells", "injection", "not_utf8", "unloaded", "untouched"]


def _bytes(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None
