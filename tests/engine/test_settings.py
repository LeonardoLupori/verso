"""Tests for :mod:`verso.engine.settings`.

``VERSO_CONFIG_DIR`` is pointed at a tmp_path in every test, so nothing here
touches the real per-user settings file.
"""

from __future__ import annotations

import pytest

from verso.engine.settings import (
    LAST_PROJECT_DIR,
    SETTINGS_FILENAME,
    default_config_dir,
    get_last_project_dir,
    load_settings,
    save_settings,
    set_last_project_dir,
    settings_path,
    update_setting,
)


def test_config_dir_honours_the_override_and_is_created_by_a_write(_isolate_settings):
    assert default_config_dir() == _isolate_settings
    assert settings_path() == _isolate_settings / SETTINGS_FILENAME
    assert load_settings() == {}
    assert not _isolate_settings.exists()  # reading creates nothing

    save_settings({"a": 1})

    assert settings_path().is_file()


def test_missing_file_reads_as_empty():
    assert load_settings() == {}


def test_settings_round_trip():
    save_settings({"a": 1, "b": "two"})
    assert load_settings() == {"a": 1, "b": "two"}


def test_update_setting_preserves_other_keys():
    save_settings({"keep": "me"})
    update_setting("added", 5)
    assert load_settings() == {"keep": "me", "added": 5}


def test_save_leaves_no_temporary_file_behind(_isolate_settings):
    save_settings({"a": 1})
    assert [p.name for p in _isolate_settings.iterdir()] == [SETTINGS_FILENAME]


# ----------------------------------------------------------------------
# Last project folder
# ----------------------------------------------------------------------


def test_no_remembered_folder_by_default():
    assert get_last_project_dir() is None


def test_remembers_the_folder_holding_a_project_file(tmp_path):
    project = tmp_path / "experiment" / "project-verso.json"
    project.parent.mkdir()
    project.write_text("{}", encoding="utf-8")

    set_last_project_dir(project)
    assert get_last_project_dir() == project.parent.resolve()


def test_a_directory_may_be_passed_directly(tmp_path):
    folder = tmp_path / "experiment"
    folder.mkdir()
    set_last_project_dir(folder)
    assert get_last_project_dir() == folder.resolve()


def test_a_folder_that_has_gone_away_is_ignored(tmp_path):
    """An unplugged drive must not point the Open dialog at a dead path."""
    folder = tmp_path / "removable"
    folder.mkdir()
    set_last_project_dir(folder)
    assert get_last_project_dir() is not None

    folder.rmdir()
    assert get_last_project_dir() is None


def test_a_junk_value_is_ignored():
    for junk in (123, "", None, ["a"]):
        save_settings({LAST_PROJECT_DIR: junk})
        assert get_last_project_dir() is None


def test_remembering_a_folder_keeps_unrelated_settings(tmp_path):
    save_settings({"other": "value"})
    set_last_project_dir(tmp_path)
    assert load_settings() == {"other": "value", LAST_PROJECT_DIR: str(tmp_path.resolve())}


# ----------------------------------------------------------------------
# Best effort: settings can never stop VERSO
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "spoil",
    [
        lambda path: path.write_text("{not json at all", encoding="utf-8"),
        lambda path: path.write_text("[1, 2, 3]", encoding="utf-8"),
        lambda path: path.mkdir(),  # reading a directory fails with an OSError
        lambda path: path.write_text('{"a": 1}', encoding="utf-16"),
    ],
    ids=["corrupt", "not_an_object", "unreadable", "not_utf8"],
)
def test_a_bad_file_reads_as_empty_instead_of_raising(spoil, _isolate_settings):
    _isolate_settings.mkdir()
    spoil(settings_path())

    assert load_settings() == {}


def test_a_failed_write_is_swallowed_and_cleans_up(_isolate_settings):
    settings_path().mkdir(parents=True)  # the settings file cannot replace a directory

    save_settings({"a": 1})

    assert [p.name for p in _isolate_settings.iterdir()] == [SETTINGS_FILENAME]
    assert settings_path().is_dir()


def test_a_config_dir_that_cannot_be_created_is_not_an_error(tmp_path, monkeypatch):
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    monkeypatch.setenv("VERSO_CONFIG_DIR", str(blocker))  # a file is in the way

    assert load_settings() == {}
    save_settings({"a": 1})
    assert get_last_project_dir() is None
    assert blocker.read_text() == ""
