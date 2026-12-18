"""Deep coverage for canvas undo commands: coercion, merge guards, text().

Property commands coerce their values, consecutive edits of the same cell
merge, and every command carries a human-readable undo label.
"""

from __future__ import annotations

import pytest

from pic_utils.canvas.model import CanvasDoc, CanvasLayer
from pic_utils.ui.canvas.commands import (
    AddLayerCommand,
    ApplyMaskCommand,
    CropCanvasCommand,
    GroupCommand,
    MoveLayerCommand,
    RemoveLayerCommand,
    ResizeCanvasCommand,
    SetGroupPropertyCommand,
    SetLayerGroupCommand,
    SetLayerPropertyCommand,
    TransformLayerCommand,
    UngroupCommand,
)

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def make_doc(*layer_ids: str) -> CanvasDoc:
    doc = CanvasDoc(size=(8, 8))
    for layer_id in layer_ids:
        doc.add_layer(
            CanvasLayer(id=layer_id, name=f"layer {layer_id}", image_ref=f"{layer_id}.png")
        )
    return doc


class TestPropertyCoercion:
    def test_scale_must_be_positive(self) -> None:
        doc = make_doc("a")
        with pytest.raises(ValueError, match="positive"):
            SetLayerPropertyCommand(doc, "a", "scale", 0)
        with pytest.raises(ValueError, match="positive"):
            SetLayerPropertyCommand(doc, "a", "scale", -1.5)

    def test_name_coerced_to_string(self) -> None:
        doc = make_doc("a")
        command = SetLayerPropertyCommand(doc, "a", "name", 123)
        command.redo()
        assert doc.layer("a").name == "123"
        command.undo()
        assert doc.layer("a").name == "layer a"

    def test_opacity_clamped(self) -> None:
        doc = make_doc("a")
        command = SetLayerPropertyCommand(doc, "a", "opacity", 5)
        command.redo()
        assert doc.layer("a").opacity == 1.0

    def test_unknown_property_rejected(self) -> None:
        doc = make_doc("a")
        with pytest.raises(ValueError, match="unsupported layer property"):
            SetLayerPropertyCommand(doc, "a", "bogus", 1)

    def test_unknown_group_property_rejected(self) -> None:
        doc = make_doc("a")
        group = doc.group_layers(["a"])
        with pytest.raises(ValueError, match="unsupported group property"):
            SetGroupPropertyCommand(doc, group.id, "bogus", 1)

    def test_group_name_coerced_to_string(self) -> None:
        doc = make_doc("a")
        group = doc.group_layers(["a"], name="Old")
        command = SetGroupPropertyCommand(doc, group.id, "name", 42)
        command.redo()
        assert group.name == "42"
        command.undo()
        assert group.name == "Old"


class TestMergeGuards:
    def test_transform_refuses_foreign_commands(self) -> None:
        doc = make_doc("a", "b")
        first = TransformLayerCommand(doc, "a", 1.0, 1.0, 1.0, 0.0)
        other_layer = TransformLayerCommand(doc, "b", 1.0, 1.0, 1.0, 0.0)
        foreign = SetLayerPropertyCommand(doc, "a", "opacity", 0.5)
        assert not first.mergeWith(foreign)
        assert not first.mergeWith(other_layer)

    def test_property_refuses_foreign_commands(self) -> None:
        doc = make_doc("a", "b")
        same = SetLayerPropertyCommand(doc, "a", "opacity", 0.5)
        other_prop = SetLayerPropertyCommand(doc, "a", "visible", False)
        other_layer = SetLayerPropertyCommand(doc, "b", "opacity", 0.5)
        foreign = TransformLayerCommand(doc, "a", 1.0, 1.0, 1.0, 0.0)
        assert not same.mergeWith(foreign)
        assert not same.mergeWith(other_prop)
        assert not same.mergeWith(other_layer)

    def test_group_property_refuses_foreign_commands(self) -> None:
        doc = make_doc("a", "b")
        first = doc.group_layers(["a"])
        second = doc.group_layers(["b"])
        same = SetGroupPropertyCommand(doc, first.id, "opacity", 0.5)
        other_group = SetGroupPropertyCommand(doc, second.id, "opacity", 0.25)
        other_prop = SetGroupPropertyCommand(doc, first.id, "visible", False)
        foreign = SetLayerPropertyCommand(doc, "a", "opacity", 0.5)
        assert not same.mergeWith(foreign)
        assert not same.mergeWith(other_group)
        assert not same.mergeWith(other_prop)


class TestReferencedAssets:
    def test_remove_command_tracks_assets(self) -> None:
        doc = make_doc("a")
        doc.layer("a").mask_ref = "m.png"
        command = RemoveLayerCommand(doc, "a")
        assert command.referenced_assets() == set()
        command.redo()
        assert command.referenced_assets() == {"a.png", "m.png"}
        command.undo()
        assert [layer.id for layer in doc.layers] == ["a"]

    def test_remove_command_before_redo_has_no_assets(self) -> None:
        doc = make_doc("a")
        command = RemoveLayerCommand(doc, "a")
        assert command.referenced_assets() == set()

    def test_mask_command_restores_old_reference(self) -> None:
        doc = make_doc("a")
        doc.layer("a").mask_ref = "old.png"
        remove = ApplyMaskCommand(doc, "a", None)
        assert remove.referenced_assets() == {"old.png"}
        remove.redo()
        assert doc.layer("a").mask_ref is None
        remove.undo()
        assert doc.layer("a").mask_ref == "old.png"
        assert ApplyMaskCommand(doc, "a", "new.png").referenced_assets() == {"old.png"}

    def test_mask_command_without_old_reference(self) -> None:
        doc = make_doc("a")
        assert ApplyMaskCommand(doc, "a", "new.png").referenced_assets() == set()


class TestRoundTrips:
    def test_add_command_undo_restores_size(self) -> None:
        doc = CanvasDoc(size=(4, 4))
        layer = CanvasLayer(id="z", name="zed", image_ref="z.png")
        command = AddLayerCommand(doc, layer, natural_size=(800, 600), index=0)
        command.redo()
        assert doc.size == (800, 600)
        assert doc.layer("z") is layer
        command.undo()
        assert doc.layers == []
        assert doc.size == (4, 4)

    def test_move_command_undo(self) -> None:
        doc = make_doc("a", "b", "c")
        command = MoveLayerCommand(doc, 0, 2)
        command.redo()
        assert [layer.id for layer in doc.layers] == ["b", "c", "a"]
        command.undo()
        assert [layer.id for layer in doc.layers] == ["a", "b", "c"]

    def test_numeric_and_blend_coercion(self) -> None:
        doc = make_doc("a")
        move = SetLayerPropertyCommand(doc, "a", "x", "12.5")
        move.redo()
        assert doc.layer("a").x == 12.5
        move.undo()
        assert doc.layer("a").x == 0.0
        shrink = SetLayerPropertyCommand(doc, "a", "scale", "2")
        shrink.redo()
        assert doc.layer("a").scale == 2.0
        blend = SetLayerPropertyCommand(doc, "a", "blend", "multiply")
        blend.redo()
        assert blend.text() == "set blend on a"
        assert doc.layer("a").blend == "multiply"

    def test_transform_merge_same_fields_and_undo(self) -> None:
        doc = make_doc("a")
        first = TransformLayerCommand(doc, "a", 1.0, 1.0, 1.0, 0.0)
        first.redo()
        second = TransformLayerCommand(doc, "a", 2.0, 2.0, 1.0, 0.0)
        assert first.id() == second.id()
        assert first.mergeWith(second)
        first.redo()
        assert (doc.layer("a").x, doc.layer("a").y) == (2.0, 2.0)
        first.undo()
        assert (doc.layer("a").x, doc.layer("a").y) == (0.0, 0.0)

    def test_transform_merge_rejects_mixed_fields(self) -> None:
        doc = make_doc("a")
        move = TransformLayerCommand(doc, "a", 10.0, 10.0, 1.0, 0.0)
        scale = TransformLayerCommand(doc, "a", 10.0, 10.0, 2.0, 0.0)
        assert move.id() == scale.id()
        assert not move.mergeWith(scale)

    def test_property_merge_and_undo(self) -> None:
        doc = make_doc("a")
        first = SetLayerPropertyCommand(doc, "a", "opacity", 0.5)
        first.redo()
        second = SetLayerPropertyCommand(doc, "a", "opacity", 0.25)
        assert first.id() == second.id()
        assert first.mergeWith(second)
        first.redo()
        assert doc.layer("a").opacity == 0.25
        first.undo()
        assert doc.layer("a").opacity == 1.0

    def test_group_property_merge_and_undo(self) -> None:
        doc = make_doc("a")
        group = doc.group_layers(["a"])
        group.opacity = 0.2
        first = SetGroupPropertyCommand(doc, group.id, "opacity", 0.5)
        first.redo()
        assert group.opacity == pytest.approx(0.5)
        second = SetGroupPropertyCommand(doc, group.id, "opacity", 0.8)
        assert first.id() == second.id()
        assert first.mergeWith(second)
        first.redo()
        # Merging keeps the newest edit and undo restores the original cell.
        assert group.opacity == pytest.approx(0.8)
        first.undo()
        assert group.opacity == pytest.approx(0.2)

    def test_set_layer_group_undo_restores_order_and_groups(self) -> None:
        doc = make_doc("a", "b", "c")
        group = doc.group_layers(["a", "b"])
        command = SetLayerGroupCommand(doc, "c", group.id)
        command.redo()
        assert doc.layer("c").group_id == group.id
        command.undo()
        assert doc.layer("c").group_id is None
        assert group.id in doc.groups
        assert [layer.id for layer in doc.layers] == ["a", "b", "c"]

    def test_crop_undo_restores_positions(self) -> None:
        doc = make_doc("a")
        doc.layer("a").x, doc.layer("a").y = 10.0, 20.0
        command = CropCanvasCommand(doc, 2.0, 2.0, 50.0, 60.0)
        command.redo()
        assert doc.size == (50, 60)
        assert (doc.layer("a").x, doc.layer("a").y) == (8.0, 18.0)
        command.undo()
        assert doc.size == (8, 8)
        assert (doc.layer("a").x, doc.layer("a").y) == (10.0, 20.0)

    def test_resize_undo(self) -> None:
        doc = make_doc("a")
        command = ResizeCanvasCommand(doc, 20, 30)
        command.redo()
        assert doc.size == (20, 30)
        command.undo()
        assert doc.size == (8, 8)

    def test_group_and_ungroup_undo(self) -> None:
        doc = make_doc("a", "b", "c")
        command = GroupCommand(doc, ["a", "c"], name="Pair")
        command.redo()
        assert [layer.id for layer in doc.layers] == ["b", "a", "c"]
        assert len(doc.groups) == 1
        command.undo()
        assert [layer.id for layer in doc.layers] == ["a", "b", "c"]
        assert doc.groups == {}
        regroup = doc.group_layers(["a", "c"])
        ungroup = UngroupCommand(doc, regroup.id)
        ungroup.redo()
        assert doc.groups == {}
        ungroup.undo()
        assert [layer.id for layer in doc.layers] == ["b", "a", "c"]
        assert list(doc.groups) == [regroup.id]


class TestCommandLabels:
    def test_texts(self) -> None:
        doc = make_doc("a", "b", "c")
        add = AddLayerCommand(
            doc, CanvasLayer(id="z", name="zed", image_ref="z.png"), natural_size=(8, 8)
        )
        assert "add layer zed" in add.text()
        assert "remove layer a" in RemoveLayerCommand(doc, "a").text()
        assert "move layer" in MoveLayerCommand(doc, 0, 2).text()
        assert "transform layer a" in TransformLayerCommand(doc, "a", 1.0, 1.0, 1.0, 0.0).text()
        assert "set opacity on a" in SetLayerPropertyCommand(doc, "a", "opacity", 0.5).text()
        group = doc.group_layers(["a"])
        assert "set group opacity" in SetGroupPropertyCommand(doc, group.id, "opacity", 0.5).text()
        assert "set group membership for c" in SetLayerGroupCommand(doc, "c", group.id).text()
        assert "apply mask on a" in ApplyMaskCommand(doc, "a", "m.png").text()
        assert "remove mask on a" in ApplyMaskCommand(doc, "a", None).text()
        assert "crop canvas" in CropCanvasCommand(doc, 0, 0, 4, 4).text()
        assert "resize canvas" in ResizeCanvasCommand(doc, 4, 4).text()
        assert "group layers" in GroupCommand(doc, ["a", "b"]).text()
        assert "ungroup layers" in UngroupCommand(doc, group.id).text()
