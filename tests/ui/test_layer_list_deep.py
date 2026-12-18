"""Deep coverage for the layer list model and panel (§13.2).

Rows are the document in reverse z-order; the model translates drag-and-drop
display rows into document-index moves, and the panel buttons emit requests
over the current selection.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QItemSelectionModel, QMimeData, QModelIndex, Qt

from pic_utils.canvas.model import CanvasDoc, CanvasLayer
from pic_utils.ui.canvas.commands import MoveLayerCommand
from pic_utils.ui.canvas.layer_list import ROLE_LAYER_ID, LayerListModel, LayerListPanel

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]

_MIME_TYPE = "application/x-pic-utils-layers"


def make_doc(*layer_ids: str) -> CanvasDoc:
    doc = CanvasDoc(size=(8, 8))
    for layer_id in layer_ids:
        doc.add_layer(
            CanvasLayer(id=layer_id, name=f"layer {layer_id}", image_ref=f"{layer_id}.png")
        )
    return doc


def layer_mime(payload: bytes) -> QMimeData:
    mime = QMimeData()
    mime.setData(_MIME_TYPE, payload)
    return mime


class TestLayerListModel:
    def test_doc_property_and_row_for(self) -> None:
        model = LayerListModel()
        assert model.doc is None
        assert model.row_for("a") == -1
        doc = make_doc("a", "b", "c")
        model.set_doc(doc)
        assert model.doc is doc
        # Reverse z-order: the bottom document layer is the last display row.
        assert model.row_for("a") == 2
        assert model.row_for("c") == 0
        assert model.row_for("missing") == -1

    def test_layer_id_at_out_of_range(self) -> None:
        model = LayerListModel()
        model.set_doc(make_doc("a"))
        assert model.layer_id_at(5) is None
        assert model.layer_id_at(-1) is None
        empty = LayerListModel()
        assert empty.layer_id_at(0) is None

    def test_row_count(self) -> None:
        empty = LayerListModel()
        assert empty.rowCount() == 0
        model = LayerListModel()
        model.set_doc(make_doc("a", "b", "c"))
        assert model.rowCount() == 3
        assert model.rowCount(model.index(0, 0)) == 0

    def test_data_roles(self) -> None:
        doc = make_doc("a", "b", "c")
        group = doc.group_layers(["a", "b"], name="Duo")
        model = LayerListModel()
        model.set_doc(doc)
        row_a = model.row_for("a")
        assert model.data(model.index(row_a, 0), Qt.ItemDataRole.DisplayRole) == "layer a"
        assert model.data(model.index(row_a, 0), ROLE_LAYER_ID) == "a"
        assert (
            model.data(model.index(row_a, 0), Qt.ItemDataRole.CheckStateRole)
            == Qt.CheckState.Checked
        )
        doc.layer("b").visible = False
        assert (
            model.data(model.index(model.row_for("b"), 0), Qt.ItemDataRole.CheckStateRole)
            == Qt.CheckState.Unchecked
        )
        assert model.data(model.index(row_a, 0), Qt.ItemDataRole.ToolTipRole) == "Duo"
        assert group.name == "Duo"
        # Ungrouped layers and unknown rows have empty/None payloads.
        assert model.data(model.index(model.row_for("c"), 0), Qt.ItemDataRole.ToolTipRole) == ""
        assert model.data(QModelIndex(), Qt.ItemDataRole.DisplayRole) is None

    def test_flags_enable_drag_drop_and_check(self) -> None:
        model = LayerListModel()
        model.set_doc(make_doc("a"))
        invalid = model.flags(QModelIndex())
        assert bool(invalid & Qt.ItemFlag.ItemIsDropEnabled)
        valid = model.flags(model.index(0, 0))
        assert bool(valid & Qt.ItemFlag.ItemIsDragEnabled)
        assert bool(valid & Qt.ItemFlag.ItemIsDropEnabled)
        assert bool(valid & Qt.ItemFlag.ItemIsUserCheckable)

    def test_set_data_emits_visibility(self) -> None:
        model = LayerListModel()
        model.set_doc(make_doc("a", "b"))
        received: list[tuple[str, bool]] = []
        model.visibility_toggled.connect(lambda *args: received.append(args))
        assert not model.setData(model.index(0, 0), "renamed", Qt.ItemDataRole.EditRole)
        assert not model.setData(
            QModelIndex(), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole
        )
        assert received == []
        assert model.setData(
            model.index(0, 0), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole
        )
        assert received == [("b", False)]

    def test_drop_actions_and_mime_types(self) -> None:
        model = LayerListModel()
        assert model.supportedDropActions() == Qt.DropAction.MoveAction
        assert model.mimeTypes() == [_MIME_TYPE]

    def test_mime_data_payload(self) -> None:
        model = LayerListModel()
        model.set_doc(make_doc("a", "b", "c"))
        assert model.mimeData([]) is None
        assert model.mimeData([QModelIndex()]) is None
        mime = model.mimeData([model.index(2, 0), model.index(0, 0)])
        assert mime is not None
        assert bytes(mime.data(_MIME_TYPE).data()) == b"0,2"

    def test_drop_rejects_invalid_payloads(self) -> None:
        model = LayerListModel()
        assert not model.dropMimeData(
            layer_mime(b"0"), Qt.DropAction.CopyAction, 0, 0, QModelIndex()
        )
        model.set_doc(make_doc("a", "b"))
        for payload in (None, b"x", b"0,1", b"9"):
            mime = QMimeData() if payload is None else layer_mime(payload)
            assert not model.dropMimeData(mime, Qt.DropAction.MoveAction, 0, 0, QModelIndex())
        # Without a document no drop can produce a move.
        model.set_doc(None)
        assert not model.dropMimeData(
            layer_mime(b"0"), Qt.DropAction.MoveAction, 0, 0, QModelIndex()
        )

    def test_drop_requests_document_move(self) -> None:
        doc = make_doc("a", "b", "c")
        model = LayerListModel()
        model.set_doc(doc)
        received: list[tuple[int, int]] = []
        model.move_requested.connect(lambda *args: received.append(args))
        # Dragging display row 1 (layer b) above display row 0 (c) lifts b.
        assert not model.dropMimeData(
            layer_mime(b"1"), Qt.DropAction.MoveAction, 0, 0, QModelIndex()
        )
        assert received == [(1, 2)]
        MoveLayerCommand(doc, *received[0]).redo()
        assert [layer.id for layer in doc.layers] == ["a", "c", "b"]

    def test_drop_noop_and_bottom_drop(self) -> None:
        doc = make_doc("a", "b", "c")
        model = LayerListModel()
        model.set_doc(doc)
        received: list[tuple[int, int]] = []
        model.move_requested.connect(lambda *args: received.append(args))
        # Dropping a row onto its own slot does not move anything.
        assert not model.dropMimeData(
            layer_mime(b"1"), Qt.DropAction.MoveAction, 1, 0, QModelIndex()
        )
        assert received == []
        # Dropping the top display row past the end sends it to the document bottom.
        assert not model.dropMimeData(
            layer_mime(b"0"), Qt.DropAction.MoveAction, -1, 0, QModelIndex()
        )
        assert received == [(2, 0)]
        MoveLayerCommand(doc, *received[0]).redo()
        assert [layer.id for layer in doc.layers] == ["c", "a", "b"]

    def test_reload_clears_view_selection(self) -> None:
        doc = make_doc("a", "b")
        panel = LayerListPanel()
        panel.set_doc(doc)
        panel.select_layer("a")
        assert panel.selected_layer_ids() == ["a"]
        doc.layer("b").name = "renamed"
        panel.reload()
        # The model reset drops the view's stale selection but keeps doc truth.
        assert panel.selected_layer_ids() == []
        model = panel.model()
        assert model.data(model.index(0, 0), Qt.ItemDataRole.DisplayRole) == "renamed"


class TestLayerListPanel:
    @pytest.fixture
    def panel(self, qtbot: object) -> LayerListPanel:
        widget = LayerListPanel()
        qtbot.addWidget(widget)
        widget.set_doc(make_doc("a", "b", "c"))
        return widget

    def test_layer_id_at_delegates(self, panel: LayerListPanel) -> None:
        assert panel.layer_id_at(0) == "c"
        assert panel.layer_id_at(9) is None

    def test_select_layer_emits_and_queries(self, panel: LayerListPanel) -> None:
        received: list[object] = []
        panel.layer_selected.connect(received.append)
        panel.select_layer("a")
        assert received == ["a"]
        assert panel.selected_layer_ids() == ["a"]
        panel.select_layer(None)
        assert received == ["a", None]
        assert panel.selected_layer_ids() == []
        # Unknown ids leave the selection untouched.
        panel.select_layer("a")
        panel.select_layer("missing")
        assert panel.selected_layer_ids() == ["a"]

    def test_selected_layer_ids_multiple(self, panel: LayerListPanel) -> None:
        selection = panel._view.selectionModel()
        model = panel.model()
        selection.select(model.index(0, 0), QItemSelectionModel.SelectionFlag.Select)
        selection.select(model.index(1, 0), QItemSelectionModel.SelectionFlag.Select)
        assert panel.selected_layer_ids() == ["c", "b"]

    def test_selected_group_id(self, panel: LayerListPanel) -> None:
        assert panel.selected_group_id() is None
        doc = panel.model().doc
        assert doc is not None
        group = doc.group_layers(["a", "b"], name="Duo")
        panel.reload()
        panel.select_layer("a")
        assert panel.selected_group_id() == group.id
        # Layers from different groups (one ungrouped) have no single group.
        selection = panel._view.selectionModel()
        selection.select(
            panel.model().index(panel.model().row_for("c"), 0),
            QItemSelectionModel.SelectionFlag.Select,
        )
        assert panel.selected_group_id() is None
        # A selection of only ungrouped layers is not a group either.
        panel.select_layer("c")
        selection = panel._view.selectionModel()
        selection.clear()
        selection.select(
            panel.model().index(panel.model().row_for("c"), 0),
            QItemSelectionModel.SelectionFlag.Select,
        )
        assert panel.selected_group_id() is None
        panel.select_layer("a")
        panel.set_doc(None)
        assert panel.selected_group_id() is None

    def test_move_up_and_down_buttons(self, panel: LayerListPanel) -> None:
        received: list[tuple[int, int]] = []
        panel.move_requested.connect(lambda *args: received.append(args))
        panel._up.click()
        panel._down.click()
        assert received == []
        # Document bottom layer (a) can move up but not down.
        panel.select_layer("a")
        panel._down.click()
        assert received == []
        panel._up.click()
        assert received == [(0, 1)]
        # Document top layer (c) cannot move up.
        received.clear()
        panel.select_layer("c")
        panel._up.click()
        assert received == []
        panel._down.click()
        assert received == [(2, 1)]
        # Multi-selections never move.
        received.clear()
        selection = panel._view.selectionModel()
        selection.select(panel.model().index(0, 0), QItemSelectionModel.SelectionFlag.Select)
        selection.select(panel.model().index(1, 0), QItemSelectionModel.SelectionFlag.Select)
        panel._up.click()
        panel._down.click()
        assert received == []

    def test_group_and_ungroup_buttons(self, panel: LayerListPanel) -> None:
        grouped: list[list[str]] = []
        ungrouped: list[str] = []
        panel.group_requested.connect(grouped.append)
        panel.ungroup_requested.connect(ungrouped.append)
        panel._group.click()
        panel._ungroup.click()
        assert grouped == []
        assert ungrouped == []
        selection = panel._view.selectionModel()
        selection.select(panel.model().index(0, 0), QItemSelectionModel.SelectionFlag.Select)
        selection.select(panel.model().index(2, 0), QItemSelectionModel.SelectionFlag.Select)
        panel._group.click()
        assert set(grouped[0]) == {"a", "c"}
        doc = panel.model().doc
        assert doc is not None
        group = doc.group_layers(grouped[0], name="Pair")
        panel.reload()
        # Re-select a grouped member after the regroup reordered the rows.
        panel.select_layer("a")
        panel._ungroup.click()
        assert ungrouped == [group.id]
        # Ungrouping an ungrouped selection emits nothing.
        doc.ungroup(group.id)
        panel.reload()
        panel.select_layer("b")
        panel._ungroup.click()
        assert ungrouped == [group.id]

    def test_delete_button_emits(self, panel: LayerListPanel) -> None:
        received: list[bool] = []
        panel.delete_requested.connect(lambda: received.append(True))
        panel._delete.click()
        assert received == [True]

    def test_button_texts(self, panel: LayerListPanel) -> None:
        buttons = (panel._up, panel._down, panel._group, panel._ungroup, panel._delete)
        assert [button.text() for button in buttons] == ["Up", "Down", "Group", "Ungroup", "Delete"]
