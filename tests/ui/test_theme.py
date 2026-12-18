"""Behavior tests for :func:`pic_utils.ui.theme.apply_theme` on a live QApplication."""

from __future__ import annotations

import pytest
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from pic_utils.ui.theme import _palette, apply_theme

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


def test_apply_theme_dark_installs_fusion_and_dark_palette(app):
    apply_theme(app, "dark")

    assert app.style().objectName().lower() == "fusion"
    palette = app.palette()
    assert palette.color(QPalette.ColorRole.Window) == QColor(53, 53, 53)
    assert palette.color(QPalette.ColorRole.Base) == QColor(35, 35, 35)
    assert palette.color(QPalette.ColorRole.AlternateBase) == QColor(53, 53, 53)
    assert palette.color(QPalette.ColorRole.WindowText) == QColor(230, 230, 230)
    assert palette.color(QPalette.ColorRole.Text) == QColor(230, 230, 230)
    assert palette.color(QPalette.ColorRole.Button) == QColor(66, 66, 66)
    assert palette.color(QPalette.ColorRole.ButtonText) == QColor(230, 230, 230)
    assert palette.color(QPalette.ColorRole.ToolTipBase) == QColor(35, 35, 35)
    assert palette.color(QPalette.ColorRole.ToolTipText) == QColor(230, 230, 230)
    assert palette.color(QPalette.ColorRole.BrightText) == QColor(255, 90, 90)
    assert palette.color(QPalette.ColorRole.Highlight) == QColor(76, 163, 224)
    assert palette.color(QPalette.ColorRole.HighlightedText) == QColor(255, 255, 255)
    assert palette.color(QPalette.ColorRole.PlaceholderText) == QColor(230, 230, 230).lighter(140)
    disabled_roles = (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    )
    for role in disabled_roles:
        assert palette.color(QPalette.ColorGroup.Disabled, role) == QColor(110, 110, 110)


def test_apply_theme_light_installs_light_palette(app):
    apply_theme(app, "light")

    assert app.style().objectName().lower() == "fusion"
    palette = app.palette()
    assert palette.color(QPalette.ColorRole.Window) == QColor(240, 240, 240)
    assert palette.color(QPalette.ColorRole.Base) == QColor(255, 255, 255)
    assert palette.color(QPalette.ColorRole.AlternateBase) == QColor(240, 240, 240)
    assert palette.color(QPalette.ColorRole.Text) == QColor(30, 30, 30)
    assert palette.color(QPalette.ColorRole.PlaceholderText) == QColor(30, 30, 30).darker(140)
    assert palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText) == QColor(
        110, 110, 110
    )


def test_apply_theme_system_restores_the_style_standard_palette(app):
    apply_theme(app, "dark")  # first install something non-standard
    apply_theme(app, "system")

    standard = app.style().standardPalette()
    roles = (
        QPalette.ColorRole.Window,
        QPalette.ColorRole.Base,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.Button,
        QPalette.ColorRole.Highlight,
    )
    for role in roles:
        assert app.palette().color(role) == standard.color(role)


def test_apply_theme_unknown_theme_falls_back_to_system(app):
    apply_theme(app, "dark")  # first install something non-standard
    apply_theme(app, "not-a-theme")

    assert app.style().objectName().lower() == "fusion"
    standard = app.style().standardPalette()
    assert app.palette().color(QPalette.ColorRole.Window) != QColor(53, 53, 53)
    for role in (
        QPalette.ColorRole.Window,
        QPalette.ColorRole.Base,
        QPalette.ColorRole.Text,
    ):
        assert app.palette().color(role) == standard.color(role)


def test_explicit_themes_differ_from_system_and_each_other(app):
    apply_theme(app, "dark")
    dark_window = app.palette().color(QPalette.ColorRole.Window)
    apply_theme(app, "light")
    light_window = app.palette().color(QPalette.ColorRole.Window)
    standard_window = app.style().standardPalette().color(QPalette.ColorRole.Window)

    assert dark_window != standard_window
    assert light_window != standard_window
    assert dark_window != light_window


def test_palette_helper_lightens_placeholder_text_for_dark_windows(app):
    palette = _palette(
        QColor(40, 40, 40), QColor(30, 30, 30), QColor(200, 200, 200), QColor(60, 60, 60)
    )
    assert palette.color(QPalette.ColorRole.PlaceholderText) == QColor(200, 200, 200).lighter(140)


def test_palette_helper_darkens_placeholder_text_for_light_windows(app):
    palette = _palette(
        QColor(240, 240, 240),
        QColor(255, 255, 255),
        QColor(30, 30, 30),
        QColor(240, 240, 240),
    )
    assert palette.color(QPalette.ColorRole.PlaceholderText) == QColor(30, 30, 30).darker(140)
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        assert palette.color(QPalette.ColorGroup.Disabled, role) == QColor(110, 110, 110)
