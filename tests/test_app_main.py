"""Tests for the application entry point and the ``python -m pic_utils`` shim."""

from __future__ import annotations

import logging
import multiprocessing
import runpy
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

import pic_utils.app as app_mod
from pic_utils.app import _on_setting_changed
from pic_utils.settings import Settings
from pic_utils.ui.i18n import LanguageManager

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qapp):
    """The shared QApplication, with palette and style restored after each test."""
    instance = QApplication.instance()
    saved_palette = QPalette(instance.palette())
    saved_style = instance.style().objectName()
    yield instance
    if saved_style:
        instance.setStyle(saved_style)
    instance.setPalette(saved_palette)


@pytest.fixture(autouse=True)
def _restore_root_logging():
    """Keep main()'s setup_logging from leaking handlers into other tests."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    yield
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    for handler in saved_handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(saved_level)


def _launch(monkeypatch, tmp_path, argv):
    """Run :func:`pic_utils.app.main` against tmp dirs with a stub main window.

    Returns a record of everything main() wired together, plus its exit code.
    """
    settings = Settings(path=tmp_path / "settings.ini")
    settings.set_blocks_folder(tmp_path / "blocks")
    settings.set_results_root(tmp_path / "results")
    settings.set_theme("dark")
    logs = tmp_path / "logs"
    monkeypatch.setattr(app_mod, "Settings", lambda: settings)
    monkeypatch.setattr(app_mod, "logs_dir", lambda: logs)

    record: dict = {"themes": [], "trash_roots": [], "windows": []}

    def fake_qapp(argv):
        record["argv"] = list(argv)
        return QApplication.instance()

    monkeypatch.setattr(app_mod, "QApplication", fake_qapp)
    monkeypatch.setattr(
        app_mod, "apply_theme", lambda app_, theme: record["themes"].append((app_, theme))
    )
    real_prepare_trash = app_mod.prepare_trash

    def spy_prepare_trash(results_root, session_id=None):
        record["trash_roots"].append(Path(results_root))
        return real_prepare_trash(results_root, session_id)

    monkeypatch.setattr(app_mod, "prepare_trash", spy_prepare_trash)

    class StubWindow:
        def __init__(self, settings, languages):
            self.settings = settings
            record["windows"].append((settings, languages))

        def show(self):
            # A live settings change must flow through main()'s changed-signal
            # wiring before the event loop exits.
            self.settings.set_theme("light")
            QTimer.singleShot(0, QApplication.instance().quit)

    monkeypatch.setattr(app_mod, "MainWindow", StubWindow)

    saved_start_method = multiprocessing.get_start_method()
    try:
        record["code"] = app_mod.main(argv)
    finally:
        multiprocessing.set_start_method(saved_start_method, force=True)
    record["logs"] = logs
    record["settings"] = settings
    return record


def test_main_wires_the_shell_and_returns_the_exit_code(app, monkeypatch, tmp_path):
    record = _launch(monkeypatch, tmp_path, ["pic-utils"])
    instance = QApplication.instance()

    assert record["code"] == 0
    assert record["argv"] == ["pic-utils"]
    # the theme from settings is applied, then re-applied when it changes live
    assert record["themes"] == [(instance, "dark"), (instance, "light")]
    # the session trash is prepared under the configured results root
    assert record["trash_roots"] == [tmp_path / "results"]
    trash_root = tmp_path / "results" / "trash"
    assert not trash_root.exists() or not any(trash_root.iterdir())  # cleaned on exit
    # the window receives the typed settings and the language manager
    settings, languages = record["windows"][0]
    assert settings is record["settings"]
    assert isinstance(languages, LanguageManager)
    # logging writes into the tmp log dir
    assert (record["logs"] / "app.log").is_file()
    # ensure_paths created the configured folders, seeding the example blocks file
    assert (tmp_path / "blocks" / "example_blocks.py").is_file()
    assert (tmp_path / "results").is_dir()


def test_main_defaults_to_sys_argv_when_argv_is_none(app, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["pic-utils", "--flag"])
    record = _launch(monkeypatch, tmp_path, None)

    assert record["code"] == 0
    assert record["argv"] == ["pic-utils", "--flag"]


def test_on_setting_changed_reapplies_theme_for_theme_key_only(app, tmp_path):
    settings = Settings(path=tmp_path / "settings.ini")

    settings.set_theme("dark")
    _on_setting_changed("ui/theme", settings, app, None)
    assert app.palette().color(QPalette.ColorRole.Window) == QColor(53, 53, 53)

    # a non-theme key must leave the installed palette alone
    settings.set_theme("light")
    _on_setting_changed("workers/count", settings, app, None)
    assert app.palette().color(QPalette.ColorRole.Window) == QColor(53, 53, 53)


def test_python_dash_m_propagates_the_exit_code(monkeypatch):
    calls = []

    def fake_main(argv=None):
        calls.append(argv)
        return 3

    monkeypatch.setattr(app_mod, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["pic-utils"])

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("pic_utils", run_name="__main__")
    assert excinfo.value.code == 3
    assert calls == [None]  # __main__ calls main() without arguments


def test_python_dash_m_import_without_run_name_is_inert():
    namespace = runpy.run_module("pic_utils.__main__", run_name="pic_utils.__main__")
    assert callable(namespace["main"])  # no SystemExit raised
