"""ImportQuintDialog: JSON parsing, image matching, and OK-gating logic.

The end-to-end project build is covered by ``tests/engine/test_quint_import.py``;
these tests exercise the dialog's own wiring without touching the atlas download
or thumbnail generation: the OK tests at the end stop at the call that would
start the build and check what it is given.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QDialogButtonBox, QFileDialog, QMessageBox

from verso.engine.project_setup import project_paths
from verso.gui.dialogs import import_quint
from verso.gui.dialogs.import_quint import ImportQuintDialog


def _png(path: Path, size: tuple[int, int]) -> None:
    Image.new("RGB", size).save(path)


def _write_json(tmp_path: Path, target: str = "allen_mouse_25um") -> Path:
    data = {
        "name": "imported",
        "target": target,
        "slices": [
            {
                "filename": "IMG_0001.png",
                "nr": 1,
                "width": 1000,
                "height": 800,
                "anchoring": [0.0, 160.0, 228.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
            },
            {
                "filename": "IMG_0002.png",
                "nr": 2,
                "width": 1000,
                "height": 800,
                "anchoring": [0.0, 160.0, 250.0, 456.0, 0.0, 0.0, 0.0, 320.0, 0.0],
            },
        ],
    }
    # Isolate the JSON in its own folder so the browse-flow tests are not
    # perturbed by the on-load auto-detection of co-located registration images.
    align = tmp_path / "align"
    align.mkdir(exist_ok=True)
    path = align / "va.json"
    path.write_text(json.dumps(data))
    return path


def _ok_enabled(dlg: ImportQuintDialog) -> bool:
    btn = dlg._buttons.button(QDialogButtonBox.StandardButton.Ok)
    return btn is not None and btn.isEnabled()


def test_load_json_populates_table_and_shows_the_atlas(tmp_path: Path):
    dlg = ImportQuintDialog()
    dlg._load_json(_write_json(tmp_path, target="ABA_Mouse_CCFv3_2017_10um.cutlas"))

    assert dlg._table.rowCount() == 2
    assert [dlg._table.item(row, 0).text() for row in range(2)] == ["1", "2"]
    assert [dlg._table.item(row, 1).text() for row in range(2)] == ["IMG_0001.png", "IMG_0002.png"]
    assert dlg._atlas_label.text() == "Allen mouse CCFv3 · 10 µm"
    # Name and location alone do not enable OK: the images are not matched yet.
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    assert not _ok_enabled(dlg)
    assert "2 registration image(s) not found" in dlg._status_label.text()


def _thumbnail_json(tmp_path: Path, flip: str = "") -> Path:
    """Write a 2-section thumbnail-style VisuAlign JSON with its sibling thumbnails.

    *flip* is the suffix VERSO gives the name of the first PNG, e.g. ``"-flipH"``.
    """
    align = tmp_path / "align"
    align.mkdir()
    data = {
        "name": "imported",
        "target": "allen_mouse_25um",
        "slices": [
            {
                "filename": f"thumbnails/IMG_0001-thumb{flip}.png",
                "nr": 1,
                "width": 1000,
                "height": 800,
                "anchoring": [0.0] * 9,
            },
            {
                "filename": "thumbnails/IMG_0002-thumb.png",
                "nr": 2,
                "width": 1000,
                "height": 800,
                "anchoring": [0.0] * 9,
            },
        ],
    }
    json_path = align / "va.json"
    json_path.write_text(json.dumps(data))
    thumbs = align / "thumbnails"
    thumbs.mkdir()
    _png(thumbs / f"IMG_0001-thumb{flip}.png", (1000, 800))
    _png(thumbs / "IMG_0002-thumb.png", (1000, 800))
    return json_path


def test_thumbnail_json_autodetects_reg_and_matches_originals_by_similarity(tmp_path, monkeypatch):
    """Thumbnails auto-resolve as registration; originals are added as files and fuzzy-matched."""
    json_path = _thumbnail_json(tmp_path)
    dlg = ImportQuintDialog()
    dlg._load_json(json_path)

    # Thumbnails auto-resolved as registration images…
    assert set(dlg._reg) == {0, 1}
    assert dlg._reg_edit.text() == str(json_path.parent)
    # …and, being thumbnails, reuse is off and the originals row is revealed.
    assert not dlg._reuse_check.isChecked()
    assert dlg._orig_row.isVisibleTo(dlg)
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    assert not _ok_enabled(dlg)  # blocked until originals are added

    # Add originals as individual files (New-Project style), shuffled; names differ
    # from the thumbnails only by the -thumb suffix and extension.
    originals = tmp_path / "originals"
    originals.mkdir()
    o1 = originals / "IMG_0001.tif"
    o2 = originals / "IMG_0002.tif"
    _png(o1, (4000, 3200))
    _png(o2, (4000, 3200))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(o2), str(o1)], ""))
    dlg._add_originals()

    assert dlg._orig[0].name == "IMG_0001.tif"  # fuzzy-matched to the right section
    assert dlg._orig[1].name == "IMG_0002.tif"
    assert _ok_enabled(dlg)


def test_flipped_export_finds_its_png_and_its_original(tmp_path, monkeypatch):
    """The flip in a PNG's name (#113) does not get in the way of the matching."""
    dlg = ImportQuintDialog()
    dlg._load_json(_thumbnail_json(tmp_path, flip="-flipH"))
    assert dlg._reg[0].name == "IMG_0001-thumb-flipH.png"
    assert not dlg._reuse_check.isChecked()

    originals = [tmp_path / "IMG_0002.tif", tmp_path / "IMG_0001.tif"]
    for path in originals:
        _png(path, (4000, 3200))
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(p) for p in originals], "")
    )
    dlg._add_originals()

    assert [dlg._orig[i].name for i in (0, 1)] == ["IMG_0001.tif", "IMG_0002.tif"]


def test_unset_originals_are_calm_not_alarming(tmp_path):
    """Before any originals are chosen the Full-res column is neutral, not a warning."""
    json_path = _thumbnail_json(tmp_path)
    dlg = ImportQuintDialog()
    dlg._load_json(json_path)

    cell = dlg._table.item(0, 3)  # column 3 = Full-res
    assert cell.foreground().color() != QColor("red")


def test_manual_original_override_moves_file_and_stays_unique(tmp_path, monkeypatch):
    """Double-clicking a Full-res cell pins a file to that section, keeping 1:1."""
    json_path = _thumbnail_json(tmp_path)
    dlg = ImportQuintDialog()
    dlg._load_json(json_path)

    a = tmp_path / "IMG_0001.tif"
    b = tmp_path / "IMG_0002.tif"
    _png(a, (10, 10))
    _png(b, (10, 10))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args, **k: ([str(a), str(b)], ""))
    dlg._add_originals()
    assert dlg._orig[0] == a and dlg._orig[1] == b

    # Pin A to section 1 → A leaves section 0, and B re-fills the freed section 0.
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **k: (str(a), ""))
    dlg._on_cell_double_clicked(1, 3)  # column 3 = Full-res

    assert dlg._orig[1] == a
    assert dlg._orig.get(0) == b
    assert len({str(p) for p in dlg._orig.values()}) == len(dlg._orig)  # unique files


def test_load_quicknii_xml_alignment(tmp_path: Path):
    """The dialog reads a QuickNII .xml alignment, not only JSON."""
    xml = tmp_path / "AL1A-quicknii.xml"
    xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<series name="AL1A" target="ABA_Mouse_CCFv3_2017_25um.cutlas">\n'
        '  <slice filename="IMG_0001.png" nr="1" width="1000" height="800" '
        'anchoring="ox=0&amp;oy=160&amp;oz=228&amp;ux=456&amp;uy=0&amp;uz=0&amp;'
        'vx=0&amp;vy=0&amp;vz=320"/>\n'
        '  <slice filename="IMG_0002.png" nr="2" width="1000" height="800" '
        'anchoring="ox=0&amp;oy=160&amp;oz=250&amp;ux=456&amp;uy=0&amp;uz=0&amp;'
        'vx=0&amp;vy=0&amp;vz=320"/>\n'
        "</series>\n"
    )

    dlg = ImportQuintDialog()
    # Not the default, so the assertion below is about what the file says.
    dlg._orientation_combo.setCurrentIndex(dlg._orientation_combo.findData("sagittal"))
    dlg._load_json(xml)

    assert dlg._table.rowCount() == 2  # both slices parsed from XML
    assert dlg._name_edit.text() == "AL1A"
    assert dlg._atlas_label.text() == "Allen mouse CCFv3 · 25 µm"
    assert dlg._orientation_combo.currentData() == "coronal"  # inferred from anchoring


def test_unsupported_target_is_refused(tmp_path: Path, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "verso.gui.dialogs.import_quint.QMessageBox.warning",
        lambda parent, title, text: warnings.append(text),
    )
    dlg = ImportQuintDialog()
    dlg._load_json(_write_json(tmp_path, target="WHS_Rat_v4_39um.cutlas"))

    assert len(warnings) == 1 and "WHS_Rat_v4_39um.cutlas" in warnings[0]
    assert dlg._json_path is None  # nothing half-loaded
    assert dlg._table.rowCount() == 0


def test_ok_enables_once_all_matched(tmp_path: Path, monkeypatch):
    json_path = _write_json(tmp_path)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    _png(imgs / "IMG_0001.png", (1000, 800))
    _png(imgs / "IMG_0002.png", (1000, 800))

    dlg = ImportQuintDialog()
    dlg._load_json(json_path)
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    assert not _ok_enabled(dlg)  # folder not chosen yet

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(imgs))
    dlg._browse_registration()

    assert _ok_enabled(dlg)  # reuse default → originals are the registration images


def test_missing_image_gates_ok_until_manual_assign(tmp_path: Path, monkeypatch):
    json_path = _write_json(tmp_path)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    _png(imgs / "IMG_0001.png", (1000, 800))  # IMG_0002 deliberately absent

    dlg = ImportQuintDialog()
    dlg._load_json(json_path)
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(imgs))
    dlg._browse_registration()
    assert not _ok_enabled(dlg)  # one slice unmatched

    other = tmp_path / "renamed_scan.png"
    _png(other, (1000, 800))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(other), ""))
    dlg._on_cell_double_clicked(1, 2)  # row 1 (nr=2), Registration column

    assert dlg._reg[1] == other
    assert _ok_enabled(dlg)


# ----------------------------------------------------------------------
# OK: what the import is started with, and when it is refused
# ----------------------------------------------------------------------


def _sagittal_json(tmp_path: Path) -> Path:
    """A one-section sagittal alignment with its registration image beside it."""
    align = tmp_path / "align"
    align.mkdir()
    data = {
        "name": "s",
        "target": "allen_mouse_25um",
        "slices": [
            {
                "filename": "IMG_0001.png",
                "nr": 1,
                "width": 1000,
                "height": 800,
                "anchoring": [0.0, 100.0, 100.0, 0.0, 300.0, 0.0, 0.0, 0.0, 300.0],
            },
        ],
    }
    json_path = align / "sag.json"
    json_path.write_text(json.dumps(data))
    _png(align / "IMG_0001.png", (1000, 800))
    return json_path


def _started_imports(dlg: ImportQuintDialog, monkeypatch) -> list[dict]:
    """Stop at the import itself: returns the arguments of each one OK would run."""
    started: list[dict] = []

    def create_project_from_quint(json_path, name, location, **kwargs):
        started.append({"json_path": json_path, "name": name, "location": location, **kwargs})

    monkeypatch.setattr(import_quint, "create_project_from_quint", create_project_from_quint)
    # Run the build inline instead of on the worker thread.
    monkeypatch.setattr(dlg, "_create", lambda create, **_titles: create(lambda *_: None))
    return started


def _click_ok(dlg: ImportQuintDialog) -> None:
    assert _ok_enabled(dlg)
    dlg._buttons.button(QDialogButtonBox.StandardButton.Ok).click()


def _answer_warnings(monkeypatch, reply=QMessageBox.StandardButton.Yes) -> list[str]:
    titles: list[str] = []

    def warning(_parent, title, _text, *_buttons):
        titles.append(title)
        return reply

    monkeypatch.setattr(import_quint.QMessageBox, "warning", warning)
    return titles


def test_ok_imports_with_the_matched_images_and_the_chosen_orientation(tmp_path, monkeypatch):
    json_path = _sagittal_json(tmp_path)
    dlg = ImportQuintDialog()
    dlg._load_json(json_path)
    dlg._name_edit.setText(" Proj ")
    dlg._location_edit.setText(str(tmp_path))
    started = _started_imports(dlg, monkeypatch)

    _click_ok(dlg)  # the orientation inferred from the file: sagittal
    dlg._orientation_combo.setCurrentIndex(dlg._orientation_combo.findData("horizontal"))
    _click_ok(dlg)  # the user's correction wins

    assert [run["interpolation_axis"] for run in started] == ["ML", "DV"]
    first = started[0]
    assert (first["json_path"], first["name"], first["location"]) == (
        json_path,
        "Proj",
        str(tmp_path),
    )
    assert first["registration_paths"] == {0: json_path.parent / "IMG_0001.png"}
    assert first["original_paths"] is None  # reuse: the registration images are the originals


def test_ok_refuses_a_project_folder_that_already_holds_files(tmp_path, monkeypatch):
    dlg = ImportQuintDialog()
    dlg._load_json(_sagittal_json(tmp_path))
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    folder, _project_file = project_paths(str(tmp_path), "Proj")
    folder.mkdir()
    (folder / "notes.txt").write_text("mine")
    started = _started_imports(dlg, monkeypatch)
    warnings = _answer_warnings(monkeypatch)

    _click_ok(dlg)

    assert warnings == ["Folder already exists"]
    assert started == []


def _dialog_with_originals(tmp_path: Path, monkeypatch, size: tuple[int, int]):
    """The thumbnail alignment (1000 x 800 sections) with originals of ``size`` assigned."""
    dlg = ImportQuintDialog()
    dlg._load_json(_thumbnail_json(tmp_path))
    dlg._name_edit.setText("Proj")
    dlg._location_edit.setText(str(tmp_path))
    originals = [tmp_path / "IMG_0001.tif", tmp_path / "IMG_0002.tif"]
    for original in originals:
        _png(original, size)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(o) for o in originals], "")
    )
    dlg._add_originals()
    return dlg, originals


def test_adding_the_same_originals_again_does_not_duplicate_them(tmp_path, monkeypatch):
    """Also when the dialog spells the path differently, as Qt does on Windows (#115)."""
    dlg, originals = _dialog_with_originals(tmp_path, monkeypatch, (4000, 3200))
    respelled = [f"{o.parent}//{o.name}" for o in originals[:1]]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (respelled, ""))

    dlg._add_originals()

    assert dlg._orig_files == originals
    assert dlg._orig == {0: originals[0], 1: originals[1]}


def test_ok_with_originals_of_the_same_shape_imports_them_unasked(tmp_path, monkeypatch):
    dlg, originals = _dialog_with_originals(tmp_path, monkeypatch, (4000, 3200))
    started = _started_imports(dlg, monkeypatch)
    warnings = _answer_warnings(monkeypatch)

    _click_ok(dlg)

    assert warnings == []
    assert [run["original_paths"] for run in started] == [{0: originals[0], 1: originals[1]}]


def test_ticking_use_as_originals_again_imports_without_the_added_originals(tmp_path, monkeypatch):
    """The user added originals, then chose to import with the registration images after all."""
    dlg, _originals = _dialog_with_originals(tmp_path, monkeypatch, (4000, 3200))
    started = _started_imports(dlg, monkeypatch)
    assert dlg._orig_row.isVisibleTo(dlg)

    dlg._reuse_check.setChecked(True)

    assert not dlg._orig_row.isVisibleTo(dlg)
    _click_ok(dlg)
    assert len(started) == 1
    assert started[0]["original_paths"] is None
    thumbs = tmp_path / "align" / "thumbnails"
    assert started[0]["registration_paths"] == {
        0: thumbs / "IMG_0001-thumb.png",
        1: thumbs / "IMG_0002-thumb.png",
    }


def test_originals_of_another_shape_are_imported_only_if_the_user_insists(tmp_path, monkeypatch):
    dlg, originals = _dialog_with_originals(tmp_path, monkeypatch, (4000, 1000))
    started = _started_imports(dlg, monkeypatch)

    warnings = _answer_warnings(monkeypatch, QMessageBox.StandardButton.No)
    _click_ok(dlg)
    assert warnings == ["Aspect ratio mismatch"]
    assert started == []

    warnings = _answer_warnings(monkeypatch, QMessageBox.StandardButton.Yes)
    _click_ok(dlg)
    assert warnings == ["Aspect ratio mismatch"]
    assert [run["original_paths"] for run in started] == [{0: originals[0], 1: originals[1]}]
