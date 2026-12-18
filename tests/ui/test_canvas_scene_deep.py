"""Deep coverage for CanvasScene interaction: handles, drag, selection paint.

Handle mouse events forward to the layer item, drags preview transforms
through ``setTransform`` and finish with a signal, and selecting a layer
paints a dashed outline on top of its image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QGraphicsSceneMouseEvent

from pic_utils.canvas.assets import AssetStore
from pic_utils.canvas.model import CanvasDoc, CanvasLayer
from pic_utils.canvas.scene import CanvasScene, TransformHandle
from pic_utils.core.errors import CanvasFileError
from pic_utils.core.image import Image

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def solid(color: tuple[int, int, int], size: int = 8) -> Image:
    return Image.from_rgb(np.full((size, size, 3), color, dtype=np.uint8))


def make_layer(store: AssetStore, layer_id: str) -> CanvasLayer:
    return CanvasLayer(id=layer_id, name=layer_id, image_ref=store.put_image(solid((255, 0, 0))))


def render_scene(scene: CanvasScene, width: int, height: int) -> QImage:
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    try:
        scene.render(painter, QRectF(image.rect()), scene.sceneRect())
    finally:
        painter.end()
    return image


def scene_event(scene_pos: QPointF) -> QGraphicsSceneMouseEvent:
    event = QGraphicsSceneMouseEvent()
    event.setButton(Qt.MouseButton.LeftButton)
    event.setButtons(Qt.MouseButton.LeftButton)
    event.setModifiers(Qt.KeyboardModifier.NoModifier)
    event.setPos(scene_pos)
    event.setScenePos(scene_pos)
    return event


@pytest.fixture
def store(tmp_path: Path) -> AssetStore:
    return AssetStore(tmp_path / "assets")


@pytest.fixture
def scene(store: AssetStore) -> CanvasScene:
    doc = CanvasDoc(size=(8, 8), assets_dir=store.assets_dir)
    doc.add_layer(make_layer(store, "a"))
    value = CanvasScene()
    value.set_doc(doc)
    return value


def handle_for(item, role: str) -> TransformHandle:
    return next(handle for handle in item._handles if handle.role == role)


class TestTransformHandles:
    def test_mouse_events_forward_to_layer_item(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        item.setSelected(True)
        handle = handle_for(item, "se")
        received: list[tuple[str, float, float]] = []
        scene.transform_finished.connect(lambda *args: received.append(args))
        center = item.mapToScene(item.boundingRect().center())
        handle.mousePressEvent(scene_event(center + QPointF(10, 10)))
        handle.mouseMoveEvent(scene_event(center + QPointF(20, 20)))
        # The drag previews the new scale on the item itself.
        assert item.transform().m11() == pytest.approx(2.0)
        assert received == []
        handle.mouseReleaseEvent(scene_event(center + QPointF(20, 20)))
        assert received == [("a", pytest.approx(2.0), pytest.approx(0.0))]

    def test_rotate_handle_sets_rotation(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        item.setSelected(True)
        received: list[tuple[str, float, float]] = []
        scene.transform_finished.connect(lambda *args: received.append(args))
        # Start pointing straight up (rotation 0), then drag to the right.
        item.handle_press("rotate", QPointF(4, -6))
        item.handle_drag("rotate", QPointF(14, 4), final=False)
        assert not item.transform().isIdentity()
        assert received == []
        item.handle_drag("rotate", QPointF(14, 4), final=True)
        assert len(received) == 1
        layer_id, scale, rotation = received[0]
        assert layer_id == "a"
        assert scale == pytest.approx(1.0)
        assert rotation == pytest.approx(90.0)

    def test_flip_preview_negates_scale(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        layer = item.layer
        layer.flip_h = True
        center = item.mapToScene(item.boundingRect().center())
        item.handle_press("se", center + QPointF(10, 10))
        item.handle_drag("se", center + QPointF(20, 20), final=False)
        assert item.transform().m11() == pytest.approx(-2.0)

    def test_noop_release_emits_nothing(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        received: list[tuple[str, float, float]] = []
        scene.transform_finished.connect(lambda *args: received.append(args))
        center = item.mapToScene(item.boundingRect().center())
        item.handle_press("se", center + QPointF(10, 10))
        item.handle_drag("se", center + QPointF(10, 10), final=True)
        assert received == []


class TestLayerItemInteraction:
    def test_drag_release_emits_move(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        received: list[tuple[str, float, float]] = []
        scene.move_finished.connect(lambda *args: received.append(args))
        # Press and release without moving: no move request.
        item.mousePressEvent(scene_event(QPointF(1, 1)))
        item.mouseReleaseEvent(scene_event(QPointF(1, 1)))
        assert received == []
        # Press, move the item, release: one move with the final position.
        item.mousePressEvent(scene_event(QPointF(1, 1)))
        item.setPos(3.0, 4.0)
        item.mouseReleaseEvent(scene_event(QPointF(3, 4)))
        assert received == [("a", 3.0, 4.0)]

    def test_press_selects_the_item(self, scene: CanvasScene) -> None:
        item = scene.layer_item("a")
        assert item is not None
        assert not item.isSelected()
        item.mousePressEvent(scene_event(QPointF(1, 1)))
        assert item.isSelected()


class TestSelectionPaint:
    def test_selected_outline_is_painted(self, scene: CanvasScene) -> None:
        plain = render_scene(scene, 8, 8)
        item = scene.layer_item("a")
        assert item is not None
        item.setSelected(True)
        outlined = render_scene(scene, 8, 8)
        changed = [
            (x, y)
            for x in range(8)
            for y in range(8)
            if outlined.pixelColor(x, y) != plain.pixelColor(x, y)
        ]
        assert changed, "selection must change the rendering"
        # The outline (and the corner handles) are blue on a red layer.
        assert any(
            outlined.pixelColor(x, y).blue() > outlined.pixelColor(x, y).red() for x, y in changed
        )


class TestSceneGuards:
    def test_proxy_change_rebuilds_items(self, store: AssetStore) -> None:
        image = Image.from_rgb(np.full((64, 64, 3), (255, 0, 0), dtype=np.uint8))
        doc = CanvasDoc(size=(64, 64), assets_dir=store.assets_dir)
        doc.add_layer(CanvasLayer(id="a", name="a", image_ref=store.put_image(image)))
        scene = CanvasScene()
        scene.set_doc(doc)
        item = scene.layer_item("a")
        assert item is not None
        assert item.proxy_size == (64, 64)
        scene.set_proxy_long_side(8)
        assert scene.layer_item("a").proxy_size == (8, 8)
        # Unbinding the document clears every item again.
        scene.set_doc(None)
        assert scene.items() == []
        assert scene.layer_item("a") is None

    def test_proxy_long_side_must_be_positive(self) -> None:
        scene = CanvasScene()
        with pytest.raises(ValueError, match="positive"):
            scene.set_proxy_long_side(0)

    def test_layers_without_assets_folder_fail_loudly(self) -> None:
        doc = CanvasDoc(size=(4, 4))
        doc.add_layer(CanvasLayer(id="a", name="a", image_ref="a.png"))
        scene = CanvasScene()
        with pytest.raises(CanvasFileError, match="assets folder"):
            scene.set_doc(doc)
