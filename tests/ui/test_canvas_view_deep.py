"""Deep coverage for the canvas viewport: zoom, crop, keys, background.

The view owns zoom state, rubber-band crop mode, keyboard nudges, and the
checkerboard painted behind a transparent canvas.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QGraphicsView

from pic_utils.canvas.model import CanvasDoc
from pic_utils.ui.canvas.canvas_view import CanvasView

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def wheel(delta_y: int, modifier: Qt.KeyboardModifier) -> QWheelEvent:
    return QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        modifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def release_event() -> QMouseEvent:
    return QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(5, 5),
        QPointF(5, 5),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )


def key(key: Qt.Key, modifier: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier) -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, key, modifier)


@pytest.fixture
def view(qtbot: object) -> CanvasView:
    widget = CanvasView()
    qtbot.addWidget(widget)
    return widget


class TestZoom:
    def test_initial_zoom_and_empty_fit(self, view: CanvasView) -> None:
        zooms: list[float] = []
        view.zoom_changed.connect(zooms.append)
        assert view.zoom() == 1.0
        view.fit_canvas()
        # An empty scene has nothing to fit: zoom and signal stay untouched.
        assert view.zoom() == 1.0
        assert zooms == []

    def test_fit_canvas_reports_scale(self, view: CanvasView) -> None:
        zooms: list[float] = []
        view.zoom_changed.connect(zooms.append)
        view.set_doc(CanvasDoc(size=(640, 480)))
        assert zooms
        assert view.zoom() == pytest.approx(view.transform().m11())
        assert view.zoom() != 1.0

    def test_zoom_in_out(self, view: CanvasView) -> None:
        zooms: list[float] = []
        view.zoom_changed.connect(zooms.append)
        view.zoom_in()
        assert view.zoom() == pytest.approx(1.25)
        assert zooms == [pytest.approx(1.25)]
        view.zoom_out()
        assert view.zoom() == pytest.approx(1.0)

    def test_wheel_ctrl_zooms(self, view: CanvasView) -> None:
        view.wheelEvent(wheel(120, Qt.KeyboardModifier.ControlModifier))
        assert view.zoom() == pytest.approx(1.25)
        view.wheelEvent(wheel(-120, Qt.KeyboardModifier.ControlModifier))
        assert view.zoom() == pytest.approx(1.0)

    def test_wheel_without_ctrl_scrolls(self, view: CanvasView) -> None:
        view.wheelEvent(wheel(120, Qt.KeyboardModifier.NoModifier))
        assert view.zoom() == pytest.approx(1.0)


class TestCrop:
    def test_rubber_band_records_scene_rect(self, view: CanvasView) -> None:
        view.begin_crop()
        assert view.dragMode() == QGraphicsView.DragMode.RubberBandDrag
        view._on_rubber_band(QRect(0, 0, 4, 4), QPointF(1, 1), QPointF(5, 5))
        assert view._crop_rect == QRectF(1, 1, 4, 4)
        # Reversed corners normalize; null rects are ignored.
        view._on_rubber_band(QRect(0, 0, 4, 4), QPointF(5, 5), QPointF(1, 1))
        assert view._crop_rect == QRectF(1, 1, 4, 4)
        view._on_rubber_band(QRect(), QPointF(1, 1), QPointF(1, 1))
        assert view._crop_rect == QRectF(1, 1, 4, 4)

    def test_release_emits_crop_and_leaves_mode(self, view: CanvasView) -> None:
        requested: list[QRectF] = []
        view.crop_requested.connect(requested.append)
        view.begin_crop()
        view._on_rubber_band(QRect(0, 0, 4, 4), QPointF(1, 1), QPointF(5, 5))
        view.mouseReleaseEvent(release_event())
        assert requested == [QRectF(1, 1, 4, 4)]
        assert not view._crop_mode
        assert view.dragMode() == QGraphicsView.DragMode.NoDrag

    def test_release_without_rect_emits_nothing(self, view: CanvasView) -> None:
        requested: list[QRectF] = []
        view.crop_requested.connect(requested.append)
        view.begin_crop()
        view.mouseReleaseEvent(release_event())
        assert requested == []
        assert not view._crop_mode

    def test_release_with_tiny_rect_emits_nothing(self, view: CanvasView) -> None:
        requested: list[QRectF] = []
        view.crop_requested.connect(requested.append)
        view.begin_crop()
        view._on_rubber_band(QRect(0, 0, 4, 4), QPointF(1, 1), QPointF(1.5, 1.5))
        view.mouseReleaseEvent(release_event())
        assert requested == []
        assert not view._crop_mode

    def test_rubber_band_outside_crop_mode_is_ignored(self, view: CanvasView) -> None:
        view._on_rubber_band(QRect(0, 0, 4, 4), QPointF(1, 1), QPointF(5, 5))
        assert view._crop_rect is None

    def test_release_outside_crop_mode_reaches_super(self, view: CanvasView) -> None:
        requested: list[QRectF] = []
        view.crop_requested.connect(requested.append)
        view.mouseReleaseEvent(release_event())
        assert requested == []


class TestKeyboard:
    def test_delete_and_backspace_request_delete(self, view: CanvasView) -> None:
        requested: list[bool] = []
        view.delete_requested.connect(lambda: requested.append(True))
        view.keyPressEvent(key(Qt.Key.Key_Delete))
        view.keyPressEvent(key(Qt.Key.Key_Backspace))
        assert len(requested) == 2

    def test_arrow_keys_nudge_one_pixel(self, view: CanvasView) -> None:
        nudges: list[tuple[float, float]] = []
        view.nudge_requested.connect(lambda dx, dy: nudges.append((dx, dy)))
        view.keyPressEvent(key(Qt.Key.Key_Left))
        view.keyPressEvent(key(Qt.Key.Key_Right))
        view.keyPressEvent(key(Qt.Key.Key_Up))
        view.keyPressEvent(key(Qt.Key.Key_Down))
        assert nudges == [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]

    def test_shift_scales_nudge_step(self, view: CanvasView) -> None:
        nudges: list[tuple[float, float]] = []
        view.nudge_requested.connect(lambda dx, dy: nudges.append((dx, dy)))
        shift = Qt.KeyboardModifier.ShiftModifier
        view.keyPressEvent(key(Qt.Key.Key_Left, shift))
        view.keyPressEvent(key(Qt.Key.Key_Down, shift))
        assert nudges == [(-10.0, 0.0), (0.0, 10.0)]

    def test_unhandled_key_falls_through(self, view: CanvasView) -> None:
        nudges: list[tuple[float, float]] = []
        deletes: list[bool] = []
        view.nudge_requested.connect(lambda dx, dy: nudges.append((dx, dy)))
        view.delete_requested.connect(lambda: deletes.append(True))
        view.keyPressEvent(key(Qt.Key.Key_A))
        assert nudges == []
        assert deletes == []


class TestBackground:
    def test_checkerboard_pattern(self, view: CanvasView) -> None:
        image = QImage(32, 32, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        try:
            view.drawBackground(painter, QRectF(0, 0, 32, 32))
        finally:
            painter.end()
        light, dark = "#ebebeb", "#cdcdcd"
        assert image.pixelColor(0, 0).name() == dark
        assert image.pixelColor(16, 0).name() == light
        assert image.pixelColor(0, 16).name() == light
        assert image.pixelColor(16, 16).name() == dark

    def test_doc_and_selection_delegation(self, view: CanvasView) -> None:
        doc = CanvasDoc(size=(16, 16))
        view.set_doc(doc)
        scene = view.canvas_scene()
        assert scene.sceneRect() == QRectF(0, 0, 16, 16)
        view.select_layer(None)
        assert view.selected_layer_ids() == []
        view.sync()
        assert scene.sceneRect() == QRectF(0, 0, 16, 16)
