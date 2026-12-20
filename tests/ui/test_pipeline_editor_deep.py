"""Deep pipeline-editor tests: drag/drop, data roles, guards, panel actions (§6.3, §13.2)."""

from __future__ import annotations

import dataclasses

import pytest
from PySide6.QtCore import QMimeData, QModelIndex, Qt
from PySide6.QtGui import QBrush

from pic_utils.blocks.api import BLOCK_API_VERSION
from pic_utils.blocks.registry import BlockRegistry, BlockSnapshot
from pic_utils.pipeline.model import Pipeline, PipelineStep
from pic_utils.ui.lab.pipeline_editor import (  # type: ignore[attr-defined]
    _ERROR_COLOR,
    _WARNING_COLOR,
    ROLE_BLOCK_NAME,
    ROLE_BYPASS,
    ROLE_ISSUES,
    ROLE_STEP_ID,
    PipelineEditorPanel,
    PipelineModel,
)

_MIME_TYPE = "application/x-pic-utils-steps"


@pytest.fixture
def registry() -> BlockRegistry:
    return BlockRegistry(None)


@pytest.fixture
def model(registry: BlockRegistry) -> PipelineModel:
    pipeline_model = PipelineModel(registry.snapshot)
    pipeline_model.sources_available = True
    return pipeline_model


def _names(model: PipelineModel) -> list[str]:
    return [
        model.data(model.index(row, 0), Qt.ItemDataRole.DisplayRole)
        for row in range(model.rowCount())
    ]


def _two_steps(model: PipelineModel) -> None:
    model.add_step("channel_mask")
    model.add_step("overlay")


def _mime(payload: bytes) -> QMimeData:
    mime = QMimeData()
    mime.setData(_MIME_TYPE, payload)
    return mime


def _mismatched_snapshot(registry: BlockRegistry) -> BlockSnapshot:
    """A snapshot whose ``channel_permute`` targets a future API version."""
    real = registry.snapshot()
    defs = dict(real.defs)
    defs["channel_permute"] = dataclasses.replace(
        defs["channel_permute"], api_version=BLOCK_API_VERSION + 1
    )
    return BlockSnapshot(defs, real.hash)


class TestModelState:
    def test_snapshot_returns_provider_result(self, model: PipelineModel) -> None:
        assert "channel_permute" in model.snapshot()

    def test_revalidate_picks_up_flag_changes(self, model: PipelineModel) -> None:
        model.add_step("channel_permute")
        assert not model.has_blocking_issues()
        model.sources_available = False
        model.revalidate()
        assert model.has_blocking_issues()
        assert "source.none" in {issue.code for issue in model.issues}

    def test_insert_step_clamps_index(self, model: PipelineModel) -> None:
        model.add_step("channel_mask")
        model.insert_step(PipelineStep(id="mid", block="overlay"), 99)  # clamps to append
        model.insert_step(PipelineStep(id="first", block="channel_permute"), -5)  # clamps to 0
        assert _names(model) == ["channel_permute", "channel_mask", "overlay"]

    def test_set_pipeline_replaces_steps(self, model: PipelineModel) -> None:
        model.add_step("channel_mask")
        model.set_pipeline(Pipeline.from_dict({"steps": [{"id": "b", "block": "channel_permute"}]}))
        assert _names(model) == ["channel_permute"]
        assert model.step("b") is not None


class TestDataRoles:
    def test_rowcount_with_valid_parent_is_zero(self, model: PipelineModel) -> None:
        model.add_step("channel_mask")
        assert model.rowCount(model.index(0, 0)) == 0
        assert model.rowCount(QModelIndex()) == 1

    def test_data_out_of_range_returns_none(self, model: PipelineModel) -> None:
        model.add_step("channel_mask")
        assert model.data(model.index(99, 0), ROLE_STEP_ID) is None

    def test_block_name_role(self, model: PipelineModel) -> None:
        model.add_step("overlay")
        assert model.data(model.index(0, 0), ROLE_BLOCK_NAME) == "overlay"

    def test_bypass_role_tracks_state(self, model: PipelineModel) -> None:
        step_id = model.add_step("overlay")
        assert model.data(model.index(0, 0), ROLE_BYPASS) is False
        model.set_bypass(step_id, True)
        assert model.data(model.index(0, 0), ROLE_BYPASS) is True

    def test_issues_role_scopes_to_step(self, model: PipelineModel) -> None:
        bad = model.add_step("no-such-block")
        good = model.add_step("channel_permute")
        bad_issues = model.data(model.index(0, 0), ROLE_ISSUES)
        assert [issue.step_id for issue in bad_issues] == [bad]
        assert all(issue.code == "step.unknown_block" for issue in bad_issues)
        assert model.data(model.index(1, 0), ROLE_ISSUES) == []
        assert good  # both step ids exist and differ

    def test_foreground_error_brush(self, model: PipelineModel) -> None:
        model.add_step("no-such-block")
        brush = model.data(model.index(0, 0), Qt.ItemDataRole.ForegroundRole)
        assert isinstance(brush, QBrush)
        assert brush.color() == _ERROR_COLOR

    def test_foreground_warning_brush(self, registry: BlockRegistry) -> None:
        model = PipelineModel(lambda: _mismatched_snapshot(registry))
        model.sources_available = True
        model.add_step("channel_permute")
        brush = model.data(model.index(0, 0), Qt.ItemDataRole.ForegroundRole)
        assert isinstance(brush, QBrush)
        assert brush.color() == _WARNING_COLOR
        assert not model.has_blocking_issues()

    def test_foreground_none_for_clean_step(self, model: PipelineModel) -> None:
        model.add_step("channel_permute")
        assert model.data(model.index(0, 0), Qt.ItemDataRole.ForegroundRole) is None

    def test_display_role_none_for_unhandled(self, model: PipelineModel) -> None:
        model.add_step("overlay")
        # Truly unhandled roles still return None.
        assert model.data(model.index(0, 0), Qt.ItemDataRole.WhatsThisRole) is None

    def test_tooltip_role_describes_the_block(self, model: PipelineModel) -> None:
        model.add_step("overlay")
        tooltip = model.data(model.index(0, 0), Qt.ItemDataRole.ToolTipRole)
        assert isinstance(tooltip, str)
        assert "image" in tooltip and "filter" in tooltip

    def test_tooltip_role_none_for_unknown_block(self, model: PipelineModel) -> None:
        model.add_step("no-such-block")
        assert model.data(model.index(0, 0), Qt.ItemDataRole.ToolTipRole) is None


class TestDragDrop:
    def test_flags_enable_drag_and_drop(self, model: PipelineModel) -> None:
        model.add_step("overlay")
        flags = model.flags(model.index(0, 0))
        assert flags & Qt.ItemFlag.ItemIsDragEnabled
        assert flags & Qt.ItemFlag.ItemIsDropEnabled
        empty_flags = model.flags(QModelIndex())
        assert empty_flags & Qt.ItemFlag.ItemIsDropEnabled
        assert not (empty_flags & Qt.ItemFlag.ItemIsDragEnabled)

    def test_supported_drop_actions_and_mimetypes(self, model: PipelineModel) -> None:
        assert model.supportedDropActions() == Qt.DropAction.MoveAction
        assert model.mimeTypes() == [_MIME_TYPE]

    def test_mime_data_encodes_sorted_rows(self, model: PipelineModel) -> None:
        _two_steps(model)
        mime = model.mimeData([model.index(1, 0), model.index(0, 0)])
        assert mime is not None
        assert bytes(mime.data(_MIME_TYPE).data()) == b"0,1"

    def test_mime_data_none_without_valid_indexes(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert model.mimeData([]) is None
        assert model.mimeData([QModelIndex()]) is None

    def test_drop_rejects_copy_action(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"0"), Qt.DropAction.CopyAction, 1, 0, QModelIndex()) is False
        )
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_rejects_empty_payload(self, model: PipelineModel) -> None:
        _two_steps(model)
        empty = QMimeData()
        assert model.dropMimeData(empty, Qt.DropAction.MoveAction, 1, 0, QModelIndex()) is False
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_rejects_non_numeric_payload(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"x"), Qt.DropAction.MoveAction, 1, 0, QModelIndex()) is False
        )
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_rejects_multi_row_payload(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"0,1"), Qt.DropAction.MoveAction, 1, 0, QModelIndex())
            is False
        )
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_rejects_target_equal_to_source(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"1"), Qt.DropAction.MoveAction, 1, 0, QModelIndex()) is False
        )
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_rejects_out_of_range_source(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"9"), Qt.DropAction.MoveAction, 0, 0, QModelIndex()) is False
        )
        assert _names(model) == ["channel_mask", "overlay"]

    def test_drop_appends_when_row_is_negative(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert (
            model.dropMimeData(_mime(b"0"), Qt.DropAction.MoveAction, -1, 0, QModelIndex()) is False
        )
        assert _names(model) == ["overlay", "channel_mask"]


class TestMutatorGuards:
    def test_remove_unknown_step_returns_minus_one(self, model: PipelineModel) -> None:
        _two_steps(model)
        assert model.remove_step("nope") == -1
        assert _names(model) == ["channel_mask", "overlay"]

    def test_move_step_ignores_out_of_range(self, model: PipelineModel) -> None:
        _two_steps(model)
        seen: list[Pipeline] = []
        model.pipeline_changed.connect(seen.append)
        model.move_step(5, 0)
        model.move_step(0, 5)
        model.move_step(0, 0)
        assert seen == []
        assert _names(model) == ["channel_mask", "overlay"]

    def test_set_bypass_unknown_step_is_noop(self, model: PipelineModel) -> None:
        _two_steps(model)
        model.set_bypass("nope", True)
        assert _names(model) == ["channel_mask", "overlay"]

    def test_set_bypass_same_value_emits_nothing(self, model: PipelineModel) -> None:
        step_id = model.add_step("overlay")
        seen: list[Pipeline] = []
        model.pipeline_changed.connect(seen.append)
        model.set_bypass(step_id, False)  # already False
        assert seen == []

    def test_set_param_unknown_step_is_noop(self, model: PipelineModel) -> None:
        _two_steps(model)
        model.set_param("nope", "low", 5)
        assert _names(model) == ["channel_mask", "overlay"]

    def test_set_param_same_value_emits_nothing(self, model: PipelineModel) -> None:
        step_id = model.add_step("channel_mask")
        model.set_param(step_id, "low", 5)
        seen: list[Pipeline] = []
        model.pipeline_changed.connect(seen.append)
        model.set_param(step_id, "low", 5)
        assert seen == []

    def test_delete_param_removes_explicit_value(self, model: PipelineModel) -> None:
        step_id = model.add_step("channel_mask")
        model.set_param(step_id, "low", 5)
        model.delete_param(step_id, "low")
        assert "low" not in model.step(step_id).params

    def test_delete_param_not_set_is_noop(self, model: PipelineModel) -> None:
        step_id = model.add_step("channel_mask")
        seen: list[Pipeline] = []
        model.pipeline_changed.connect(seen.append)
        model.delete_param(step_id, "low")
        assert seen == []

    def test_delete_param_unknown_step_is_noop(self, model: PipelineModel) -> None:
        _two_steps(model)
        model.delete_param("nope", "low")
        assert _names(model) == ["channel_mask", "overlay"]

    def test_set_mask_binding_unknown_step_is_noop(self, model: PipelineModel) -> None:
        mask_id = model.add_step("channel_mask")
        model.set_mask_binding("nope", "mask", mask_id)
        assert _names(model) == ["channel_mask"]

    def test_set_mask_binding_same_binding_is_noop(self, model: PipelineModel) -> None:
        mask_id = model.add_step("channel_mask")
        overlay_id = model.add_step("conditional_overlay")
        model.set_mask_binding(overlay_id, "mask", mask_id)
        seen: list[Pipeline] = []
        model.pipeline_changed.connect(seen.append)
        model.set_mask_binding(overlay_id, "mask", mask_id)
        model.set_mask_binding(overlay_id, "unbound-param", None)
        assert seen == []

    def test_step_index_and_step_lookup(self, model: PipelineModel) -> None:
        step_id = model.add_step("overlay")
        assert model.step_index(step_id) == 0
        assert model.step_index("nope") == -1
        assert model.step("nope") is None
        assert model.step(step_id) is not None

    def test_step_id_at_out_of_range(self, model: PipelineModel) -> None:
        step_id = model.add_step("overlay")
        assert model.step_id_at(0) == step_id
        assert model.step_id_at(5) is None
        assert model.step_id_at(-1) is None


@pytest.mark.gui
class TestPanelActions:
    def _panel(self, qtbot: object, model: PipelineModel) -> PipelineEditorPanel:
        panel = PipelineEditorPanel(model)
        qtbot.addWidget(panel)  # type: ignore[attr-defined]
        return panel

    def test_current_step_id_none_without_selection(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        model.add_step("overlay")
        assert panel.current_step_id() is None

    def test_model_accessor_and_add_block(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        assert panel.model() is model
        panel.add_block("channel_permute")
        assert _names(model) == ["channel_permute"]
        assert panel.undo_stack().count() == 1
        panel.undo_stack().undo()
        assert _names(model) == []

    def test_load_pipeline_replaces_steps_and_clears_stack(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        panel.add_block("channel_permute")
        panel.load_pipeline(Pipeline.from_dict({"steps": [{"id": "b", "block": "channel_mask"}]}))
        assert _names(model) == ["channel_mask"]
        assert panel.undo_stack().count() == 0
        assert not panel.undo_stack().canUndo()

    def test_remove_selected_pushes_undoable_command(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        step_id = model.add_step("channel_permute")
        panel._view.setCurrentIndex(model.index(0, 0))
        panel._remove_selected()
        assert model.rowCount() == 0
        panel.undo_stack().undo()
        assert model.step(step_id) is not None

    def test_bypass_button_bypasses_selected_step(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        step_id = model.add_step("overlay")
        panel._view.setCurrentIndex(model.index(0, 0))
        panel._bypass_button.setChecked(True)
        panel._toggle_bypass()
        assert model.step(step_id).bypass is True
        panel.undo_stack().undo()
        assert model.step(step_id).bypass is False

    def test_bypass_button_without_selection_is_noop(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        step_id = model.add_step("overlay")
        panel._bypass_button.setChecked(True)
        panel._toggle_bypass()
        assert model.step(step_id).bypass is False
        assert panel.undo_stack().count() == 0

    def test_remove_button_without_selection_is_noop(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        model.add_step("overlay")
        panel._remove_selected()
        assert model.rowCount() == 1
        assert panel.undo_stack().count() == 0

    def test_move_up_button_reorders(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        _two_steps(model)
        panel._view.setCurrentIndex(model.index(1, 0))
        panel._move_up.click()
        assert _names(model) == ["overlay", "channel_mask"]
        assert panel._view.currentIndex().row() == 0
        panel.undo_stack().undo()
        assert _names(model) == ["channel_mask", "overlay"]

    def test_move_down_button_reorders(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        _two_steps(model)
        panel._view.setCurrentIndex(model.index(0, 0))
        panel._move_down.click()
        assert _names(model) == ["overlay", "channel_mask"]
        assert panel._view.currentIndex().row() == 1

    def test_move_buttons_clamp_at_edges(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        _two_steps(model)
        panel._view.setCurrentIndex(model.index(0, 0))
        panel._move_up.click()  # already first: no move
        assert _names(model) == ["channel_mask", "overlay"]
        panel._view.setCurrentIndex(model.index(1, 0))
        panel._move_down.click()  # already last: no move
        assert _names(model) == ["channel_mask", "overlay"]
        assert panel.undo_stack().count() == 0

    def test_move_without_selection_is_noop(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        _two_steps(model)
        panel._move(-1)
        assert _names(model) == ["channel_mask", "overlay"]

    def test_issues_label_tracks_validation(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        assert panel._issues_label.text() == ""
        model.add_step("channel_permute")
        assert panel._issues_label.text() == ""
        model.add_step("no-such-block")
        assert "✗" in panel._issues_label.text()
        assert "not available" in panel._issues_label.text()
        assert _ERROR_COLOR.name() in panel._issues_label.styleSheet()

    def test_issues_label_marks_warnings(self, qtbot: object, registry: BlockRegistry) -> None:
        model = PipelineModel(lambda: _mismatched_snapshot(registry))
        model.sources_available = True
        panel = self._panel(qtbot, model)
        model.add_step("channel_permute")
        assert "⚠" in panel._issues_label.text()
        assert _WARNING_COLOR.name() in panel._issues_label.styleSheet()

    def test_blocking_style_clears_when_errors_resolve(
        self, qtbot: object, model: PipelineModel
    ) -> None:
        panel = self._panel(qtbot, model)
        model.add_step("channel_permute")
        bad = model.add_step("no-such-block")
        assert _ERROR_COLOR.name() in panel._issues_label.styleSheet()
        model.remove_step(bad)
        assert _ERROR_COLOR.name() not in panel._issues_label.styleSheet()

    def test_retranslate_sets_button_texts(self, qtbot: object, model: PipelineModel) -> None:
        panel = self._panel(qtbot, model)
        panel.retranslate()
        assert panel._remove_button.text() == "Remove"
        assert panel._bypass_button.text() == "Bypass"
