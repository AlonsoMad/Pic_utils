"""Deep coverage for CanvasPage handlers: prompts, masks, export paths.

Every mutation flows through an undo command; these tests pin the guard
rails (locked layers, cancelled dialogs, failed loads) and the save-keep
and export path collection around them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox

import pic_utils.ui.canvas.page as page_module
from pic_utils.blocks.registry import BlockRegistry
from pic_utils.canvas.assets import AssetStore
from pic_utils.canvas.export import ExportOptions
from pic_utils.canvas.model import assets_dir_for
from pic_utils.core.errors import CanvasFileError, ImageLoadError
from pic_utils.core.image import Image, Mask
from pic_utils.io.saver import save_image
from pic_utils.runner.manifest import ResultRecord, RunStore
from pic_utils.settings import Settings
from pic_utils.ui.canvas.asset_tray import AssetTray
from pic_utils.ui.canvas.export_dialog import ExportDialog
from pic_utils.ui.canvas.layer_list import LayerListPanel
from pic_utils.ui.canvas.page import CanvasPage
from pic_utils.ui.dialogs.mask_dialog import MaskDialog

pytestmark = pytest.mark.gui


def solid(color: tuple[int, int, int], size: int = 8) -> Image:
    return Image.from_rgb(np.full((size, size, 3), color, dtype=np.uint8))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    value = Settings(path=tmp_path / "settings.ini")
    value.set_results_root(tmp_path / "results")
    return value


@pytest.fixture
def page(qtbot: object, settings: Settings) -> CanvasPage:
    widget = CanvasPage(settings, BlockRegistry(None))
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    return widget


def image_file(tmp_path: Path, name: str = "layer.png") -> Path:
    path = tmp_path / name
    save_image(solid((255, 0, 0)), path)
    return path


def add_layer(page: CanvasPage, tmp_path: Path, name: str = "layer.png") -> str:
    page._add_layer_from_path(image_file(tmp_path, name))
    assert len(page.doc().layers) == 1
    return page.doc().layers[0].id


def make_accepted_result(root: Path) -> Path:
    store = RunStore(root, "20260101-000000-abcdef")
    store.create({})
    result_path = store.result_file(1, 0)
    save_image(solid((255, 0, 0)), result_path)
    save_image(solid((255, 0, 0)), store.thumb_file(1, 0))
    record = ResultRecord(
        id="0001:00",
        experiment=1,
        layer=0,
        source=0,
        kind="image",
        path="results/result_0001_00.png",
        thumb="thumbs/result_0001_00.png",
        width=8,
        height=8,
        seed=0,
        params={},
        elapsed_ms=0,
    )
    store.append_result(record)
    store.set_curation(record.id, "accepted")
    return result_path


class TestPromptsAndSaving:
    def test_maybe_save_save_branch_saves(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        add_layer(page, tmp_path)
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Save
        )
        path = tmp_path / "saved.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        assert page.maybe_save() is True
        assert path.is_file()

    def test_open_canvas_prompt_cancel_keeps_document(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel
        )
        page.open_canvas(tmp_path / "other.pucanvas")
        assert [layer.id for layer in page.doc().layers] == [layer_id]

    def test_save_keeps_undo_restorable_assets(
        self,
        page: CanvasPage,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        qtbot: object,
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        path = tmp_path / "kept.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        with qtbot.waitSignal(page.canvas_actions().saved, timeout=10_000):  # type: ignore[attr-defined]
            page.save_canvas_as()
        reference = page.doc().layer(layer_id).image_ref
        page._select_layer(layer_id)
        page._delete_selected()
        assert page.doc().layers == []
        assert page.undo_stack().count() == 2
        # Saving again keeps the removed layer's asset restorable via undo.
        with qtbot.waitSignal(page.canvas_actions().saved, timeout=10_000):  # type: ignore[attr-defined]
            page.save_canvas()
        assert (assets_dir_for(path) / reference).is_file()
        page.undo_stack().undo()
        assert page.doc().layers[0].image_ref == reference


class TestGuards:
    def test_add_layer_missing_file_notifies(self, page: CanvasPage, tmp_path: Path) -> None:
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._add_layer_from_path(tmp_path / "missing.png")
        assert messages and "missing.png" in messages[0]
        assert page.doc().layers == []

    def test_on_layer_selected_updates_panels(self, page: CanvasPage, tmp_path: Path) -> None:
        add_layer(page, tmp_path, "first.png")
        second = image_file(tmp_path, "second.png")
        page._add_layer_from_path(second)
        second_id = page.doc().layers[-1].id
        page._on_layer_selected(second_id)
        assert page.layer_properties().selected_layer_id() == second_id
        assert page.canvas_view().selected_layer_ids() == [second_id]

    def test_move_of_locked_layer_blocked(self, page: CanvasPage, tmp_path: Path) -> None:
        first = add_layer(page, tmp_path, "first.png")
        second = image_file(tmp_path, "second.png")
        page._add_layer_from_path(second)
        ids = [layer.id for layer in page.doc().layers]
        page._on_property_changed(first, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_move_requested(0, 1)
        assert messages
        assert [layer.id for layer in page.doc().layers] == ids

    def test_group_of_locked_layers_blocked(self, page: CanvasPage, tmp_path: Path) -> None:
        first = add_layer(page, tmp_path, "first.png")
        second = image_file(tmp_path, "second.png")
        page._add_layer_from_path(second)
        ids = [layer.id for layer in page.doc().layers]
        page._on_property_changed(first, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_group_requested(ids)
        assert messages
        assert page.doc().groups == {}

    def test_ungroup_of_locked_members_blocked(self, page: CanvasPage, tmp_path: Path) -> None:
        first = add_layer(page, tmp_path, "first.png")
        second = image_file(tmp_path, "second.png")
        page._add_layer_from_path(second)
        ids = [layer.id for layer in page.doc().layers]
        page._on_group_requested(ids)
        group_id = next(iter(page.doc().groups))
        page._on_property_changed(first, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_ungroup_requested(group_id)
        assert messages
        assert group_id in page.doc().groups

    def test_group_membership_change_locked_blocked_then_applied(
        self, page: CanvasPage, tmp_path: Path
    ) -> None:
        for name in ("first.png", "second.png", "third.png"):
            page._add_layer_from_path(image_file(tmp_path, name))
        first, second, third_id = (layer.id for layer in page.doc().layers)
        page._on_group_requested([first, second])
        group_id = next(iter(page.doc().groups))
        page._on_property_changed(third_id, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_group_membership_changed(third_id, group_id)
        assert messages
        assert page.doc().layer(third_id).group_id is None
        page._on_property_changed(third_id, "locked", False)
        page._on_group_membership_changed(third_id, group_id)
        assert page.doc().layer(third_id).group_id == group_id
        members = [
            index for index, layer in enumerate(page.doc().layers) if layer.group_id == group_id
        ]
        # Joining keeps every member contiguous in the document.
        assert members == list(range(min(members), max(members) + 1))
        assert len(members) == 3
        page.undo_stack().undo()
        assert page.doc().layer(third_id).group_id is None

    def test_move_finished_respects_lock(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "locked", True)
        page._on_move_finished(layer_id, 3.0, 4.0)
        assert page.doc().layer(layer_id).x == 0.0
        page._on_property_changed(layer_id, "locked", False)
        page._on_move_finished(layer_id, 3.0, 4.0)
        assert (page.doc().layer(layer_id).x, page.doc().layer(layer_id).y) == (3.0, 4.0)
        page.undo_stack().undo()
        assert page.doc().layer(layer_id).x == 0.0

    def test_transform_finished_respects_lock(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "locked", True)
        page._on_transform_finished(layer_id, 2.0, 45.0)
        assert page.doc().layer(layer_id).scale == 1.0
        page._on_property_changed(layer_id, "locked", False)
        page._on_transform_finished(layer_id, 2.0, 45.0)
        layer = page.doc().layer(layer_id)
        assert (layer.scale, layer.rotation) == (2.0, 45.0)
        page.undo_stack().undo()
        assert page.doc().layer(layer_id).scale == 1.0

    def test_nudge_skips_locked_layers(self, page: CanvasPage, tmp_path: Path) -> None:
        first = add_layer(page, tmp_path, "first.png")
        second = image_file(tmp_path, "second.png")
        page._add_layer_from_path(second)
        second_id = page.doc().layers[-1].id
        page._on_property_changed(first, "locked", True)
        page._select_layer(first)
        before = page.undo_stack().count()
        page._on_nudge_requested(2.0, 3.0)
        assert page.doc().layer(first).x == 0.0
        assert page.undo_stack().count() == before  # the locked layer is skipped
        page._select_layer(second_id)
        page._on_nudge_requested(2.0, 3.0)
        assert page.doc().layer(second_id).x == pytest.approx(2.0)
        assert page.doc().layer(second_id).y == pytest.approx(3.0)
        page.undo_stack().undo()
        assert page.doc().layer(second_id).x == 0.0

    def test_resize_dialog_cancelled(
        self, page: CanvasPage, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        page.doc().resize(12, 12)
        monkeypatch.setattr(QInputDialog, "getInt", lambda *a, **k: (20, False))
        page._resize_canvas_dialog()
        assert page.doc().size == (12, 12)
        assert page.undo_stack().count() == 0
        answers = iter([(20, True), (30, False)])
        monkeypatch.setattr(QInputDialog, "getInt", lambda *a, **k: next(answers))
        page._resize_canvas_dialog()
        assert page.doc().size == (12, 12)
        assert page.undo_stack().count() == 0


class TestDocumentLifecycle:
    def test_panel_accessors(self, page: CanvasPage) -> None:
        assert isinstance(page.asset_tray(), AssetTray)
        assert isinstance(page.layer_list(), LayerListPanel)

    def test_maybe_save_cancel_and_discard(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        add_layer(page, tmp_path)
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel
        )
        assert page.maybe_save() is False
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard
        )
        assert page.maybe_save() is True

    def test_new_document_prompt_cancel_keeps_document(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel
        )
        page.new_document()
        assert [layer.id for layer in page.doc().layers] == [layer_id]

    def test_new_document_resets_state_and_temp_assets(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        add_layer(page, tmp_path)
        assets_dir = page.doc().assets_dir
        assert assets_dir is not None and assets_dir.exists()
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard
        )
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        page.new_document()
        assert page.doc().layers == []
        assert page.undo_stack().count() == 0
        assert not assets_dir.exists()
        assert statuses[-1] == "1 × 1"  # noqa: RUF001

    def test_open_canvas_loads_saved_file(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        add_layer(page, tmp_path)
        page.doc().dirty = True
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Save
        )
        path = tmp_path / "opened.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        assert page.maybe_save() is True
        page.open_canvas(path)
        assert len(page.doc().layers) == 1
        assert page.doc().layers[0].name == "layer"
        assert page.canvas_view().canvas_scene().sceneRect() == QRectF(0, 0, 8, 8)
        assert page.undo_stack().count() == 0
        assert statuses[-1] == "8 × 8"  # noqa: RUF001
        assert page.canvas_actions().path == path

    def test_save_canvas_reuses_current_path(
        self,
        page: CanvasPage,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        qtbot: object,
    ) -> None:
        add_layer(page, tmp_path)
        path = tmp_path / "reused.pucanvas"
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Save
        )
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        assert page.maybe_save() is True
        page.doc().dirty = True
        with qtbot.waitSignal(page.canvas_actions().saved, timeout=10_000):  # type: ignore[attr-defined]
            page.save_canvas()
        assert page.canvas_actions().path == path
        assert path.is_file()

    def test_shutdown_discards_temporary_assets(self, page: CanvasPage, tmp_path: Path) -> None:
        add_layer(page, tmp_path)
        assets_dir = page.doc().assets_dir
        assert assets_dir is not None and assets_dir.exists()
        page.shutdown()
        assert not assets_dir.exists()


class TestHandlers:
    def test_add_layer_store_failure_notifies(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(self: AssetStore, image: Image) -> str:
            raise OSError("disk full")

        monkeypatch.setattr(AssetStore, "put_image", boom)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._add_layer_from_path(image_file(tmp_path))
        assert messages and "disk full" in messages[0]
        assert page.doc().layers == []

    def test_visibility_toggle_is_undoable(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_visibility_toggled(layer_id, False)
        assert not page.doc().layer(layer_id).visible
        page.undo_stack().undo()
        assert page.doc().layer(layer_id).visible

    def test_move_requested_pushes_command(self, page: CanvasPage, tmp_path: Path) -> None:
        add_layer(page, tmp_path, "first.png")
        page._add_layer_from_path(image_file(tmp_path, "second.png"))
        ids = [layer.id for layer in page.doc().layers]
        page._on_move_requested(0, 1)
        assert [layer.id for layer in page.doc().layers] == [ids[1], ids[0]]
        page.undo_stack().undo()
        assert [layer.id for layer in page.doc().layers] == ids

    def test_ungroup_requested_pushes_command(self, page: CanvasPage, tmp_path: Path) -> None:
        add_layer(page, tmp_path, "first.png")
        page._add_layer_from_path(image_file(tmp_path, "second.png"))
        ids = [layer.id for layer in page.doc().layers]
        page._on_group_requested(ids)
        group_id = next(iter(page.doc().groups))
        page._on_ungroup_requested(group_id)
        assert page.doc().groups == {}
        page.undo_stack().undo()
        assert group_id in page.doc().groups

    def test_delete_skips_locked_layer(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "locked", True)
        page._select_layer(layer_id)
        page._delete_selected()
        assert len(page.doc().layers) == 1

    def test_locked_layer_property_edit_notifies(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_property_changed(layer_id, "opacity", 0.5)
        assert messages
        assert page.doc().layer(layer_id).opacity == 1.0

    def test_group_property_changes_are_undoable(self, page: CanvasPage, tmp_path: Path) -> None:
        add_layer(page, tmp_path, "first.png")
        page._add_layer_from_path(image_file(tmp_path, "second.png"))
        ids = [layer.id for layer in page.doc().layers]
        page._on_group_requested(ids)
        group_id = next(iter(page.doc().groups))
        page._on_property_changed(ids[0], "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_group_property_changed(group_id, "opacity", 0.5)
        assert messages
        assert page.doc().groups[group_id].opacity == 1.0
        page._on_property_changed(ids[0], "locked", False)
        messages.clear()
        page._on_group_property_changed(group_id, "opacity", 0.5)
        assert not messages
        assert page.doc().groups[group_id].opacity == pytest.approx(0.5)
        page._on_group_property_changed(group_id, "visible", False)
        assert not page.doc().groups[group_id].visible
        page.undo_stack().undo()
        assert page.doc().groups[group_id].visible
        page.undo_stack().undo()
        assert page.doc().groups[group_id].opacity == pytest.approx(1.0)

    def test_crop_requested_offsets_layers(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "x", 5.0)
        page._on_crop_requested(QRectF(2, 2, 6, 6))
        assert page.doc().size == (6, 6)
        assert page.doc().layer(layer_id).x == pytest.approx(3.0)
        page.undo_stack().undo()
        assert page.doc().size == (8, 8)

    def test_resize_dialog_accepted_pushes_command(
        self, page: CanvasPage, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers = iter([(20, True), (30, True)])
        monkeypatch.setattr(QInputDialog, "getInt", lambda *a, **k: next(answers))
        page._resize_canvas_dialog()
        assert page.doc().size == (20, 30)
        page.undo_stack().undo()
        assert page.doc().size == (1, 1)

    def test_sync_failure_notifies(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)

        def boom() -> None:
            raise CanvasFileError("asset disappeared")

        monkeypatch.setattr(page.canvas_view(), "sync", boom)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_visibility_toggled(layer_id, False)
        assert messages and "asset disappeared" in messages[0]
        # The document changed even though the scene could not re-sync.
        assert not page.doc().layer(layer_id).visible

    def test_refresh_status_emits_dimensions(self, page: CanvasPage) -> None:
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        page.refresh_status()
        assert statuses == ["1 × 1"]  # noqa: RUF001


class TestMaskHandlers:
    def test_mask_requested_missing_layer(self, page: CanvasPage) -> None:
        page._on_mask_requested("missing")
        assert page.undo_stack().count() == 0

    def test_mask_requested_locked_notifies(self, page: CanvasPage, tmp_path: Path) -> None:
        layer_id = add_layer(page, tmp_path)
        page._on_property_changed(layer_id, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_mask_requested(layer_id)
        assert messages
        assert page.doc().layer(layer_id).mask_ref is None

    def test_mask_requested_load_failure_notifies(
        self,
        page: CanvasPage,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer_id = add_layer(page, tmp_path)

        def boom(path: object) -> Image:
            raise ImageLoadError(Path(str(path)), "unreadable")

        monkeypatch.setattr(page_module, "load_image", boom)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_mask_requested(layer_id)
        assert messages and "unreadable" in messages[0]
        assert page.doc().layer(layer_id).mask_ref is None

    def test_mask_dialog_rejected_changes_nothing(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        monkeypatch.setattr(MaskDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_mask_requested(layer_id)
        assert messages == []
        assert page.doc().layer(layer_id).mask_ref is None
        assert page.undo_stack().count() == 1  # the add-layer command only

    def test_mask_dialog_without_result_changes_nothing(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        monkeypatch.setattr(MaskDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(MaskDialog, "result_mask", lambda self: None)
        page._on_mask_requested(layer_id)
        assert page.doc().layer(layer_id).mask_ref is None
        assert page.undo_stack().count() == 1

    def test_mask_store_failure_notifies(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        monkeypatch.setattr(MaskDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(
            MaskDialog, "result_mask", lambda self: Mask(np.full((8, 8), 128, dtype=np.uint8))
        )

        def boom(self: AssetStore, mask: Mask) -> str:
            raise OSError("no space")

        monkeypatch.setattr(AssetStore, "put_mask", boom)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_mask_requested(layer_id)
        assert messages and "no space" in messages[0]
        assert page.doc().layer(layer_id).mask_ref is None

    def test_mask_removed_missing_and_locked(
        self, page: CanvasPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer_id = add_layer(page, tmp_path)
        monkeypatch.setattr(MaskDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(
            MaskDialog, "result_mask", lambda self: Mask(np.full((8, 8), 128, dtype=np.uint8))
        )
        page._on_mask_requested(layer_id)
        assert page.doc().layer(layer_id).mask_ref is not None
        page._on_mask_removed("missing")
        assert page.doc().layer(layer_id).mask_ref is not None
        page._on_property_changed(layer_id, "locked", True)
        messages: list[str] = []
        page.notify.connect(messages.append)
        page._on_mask_removed(layer_id)
        assert messages
        assert page.doc().layer(layer_id).mask_ref is not None
        page._on_property_changed(layer_id, "locked", False)
        page._on_mask_removed(layer_id)
        assert page.doc().layer(layer_id).mask_ref is None


class TestExportPaths:
    def test_export_accepted_starts_worker_and_notifies(
        self,
        page: CanvasPage,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        qtbot: object,
    ) -> None:
        add_layer(page, tmp_path)
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        monkeypatch.setattr(ExportDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(ExportDialog, "options", lambda self: options)
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        messages: list[str] = []
        page.notify.connect(messages.append)
        with qtbot.waitSignal(page.canvas_actions().exported, timeout=10_000):  # type: ignore[attr-defined]
            page.export_canvas()
        assert statuses[0].startswith("Exporting")
        qtbot.waitUntil(  # type: ignore[attr-defined]
            lambda: any("Exported to" in message for message in messages), timeout=5_000
        )
        assert (tmp_path / "out").is_dir()

    def test_export_progress_updates_status(self, page: CanvasPage) -> None:
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        page._on_export_progress(1, 2)
        assert statuses == ["Exporting 1/2"]

    def test_export_dialog_rejected_starts_nothing(
        self, page: CanvasPage, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ExportDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
        statuses: list[str] = []
        page.canvas_status.connect(statuses.append)
        page.export_canvas()
        assert statuses == []
        assert page.canvas_actions()._export_task is None

    def test_run_result_paths_from_latest_run(self, page: CanvasPage, settings: Settings) -> None:
        result_path = make_accepted_result(settings.results_root)
        assert page._run_result_paths() == (result_path,)

    def test_run_result_paths_without_runs(self, page: CanvasPage) -> None:
        assert page._run_result_paths() == ()

    def test_run_result_paths_survives_unreadable_run(
        self,
        page: CanvasPage,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        make_accepted_result(settings.results_root)

        def boom(root: Path, run_id: str) -> object:
            raise OSError("manifest unreadable")

        monkeypatch.setattr(page_module, "load_run", boom)
        assert page._run_result_paths() == ()


class TestShowEvent:
    def test_show_refreshes_tray_without_rescan(self, page: CanvasPage, monkeypatch) -> None:
        calls: list[tuple[tuple, dict]] = []
        monkeypatch.setattr(page.asset_tray(), "refresh", lambda *a, **k: calls.append((a, k)))
        page.show()
        page.hide()
        assert calls == [((), {"rescan": False})]
