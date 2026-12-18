"""Deep results-grid tests: thumbnail loading, run selector, viewer/compare (§9.4, §13.1)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QModelIndex, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from pic_utils.results.trash import SessionTrash, prepare_trash
from pic_utils.runner.manifest import ResultRecord, RunStore
from pic_utils.ui.lab.results_grid import (
    ROLE_CURATION,
    ROLE_RECORD,
    ROLE_THUMB,
    ResultsGrid,
    ResultsGridModel,
    ThumbnailLoader,
)

(ROLE_THUMB) = ROLE_THUMB


def _write_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def _record(index: int) -> ResultRecord:
    return ResultRecord(
        id=f"000{index}:00",
        experiment=index,
        layer=0,
        source=0,
        kind="image",
        path=f"results/result_000{index}_00.png",
        thumb=f"thumbs/result_000{index}_00.png",
        width=8,
        height=8,
        seed=index,
        params={},
        elapsed_ms=1,
    )


def _make_run(results_root: Path, run_id: str, count: int = 3, thumbs: bool = True) -> RunStore:
    store = RunStore(results_root, run_id)
    header = {
        "created_at": "2026-01-01T00:00:00Z",
        "app_version": "0.1.0",
        "pipeline": {"steps": []},
    }
    store.create(header)
    for index in range(count):
        record = _record(index)
        _write_png(store.run_dir / record.path, 10 + index)
        if thumbs:
            _write_png(store.run_dir / record.thumb, 10 + index)
        store.append_result(record)
    return store


@pytest.fixture(autouse=True)
def _ensure_app(qapp: object) -> None:
    """Thumbnails build QPixmaps, which abort without a QApplication."""


@pytest.fixture
def run(tmp_path: Path) -> RunStore:
    return _make_run(tmp_path, "20260101-000000-abc123")


@pytest.fixture
def trash(tmp_path: Path) -> SessionTrash:
    return prepare_trash(tmp_path)


@pytest.fixture
def model(run: RunStore, trash: SessionTrash) -> ResultsGridModel:
    return ResultsGridModel(run, trash)


class TestThumbnailLoader:
    def test_run_emits_loaded_pixmap(self, tmp_path: Path) -> None:
        thumb = tmp_path / "t.png"
        _write_png(thumb, 200)
        seen: list[tuple[str, object]] = []
        loader = ThumbnailLoader(str(thumb), size=32)
        loader.loaded_signal().connect(lambda path, pixmap: seen.append((path, pixmap)))
        loader.run()
        assert len(seen) == 1
        path, pixmap = seen[0]
        assert path == str(thumb)
        assert not pixmap.isNull()
        assert pixmap.width() <= 32
        assert pixmap.height() <= 32

    def test_run_missing_file_emits_nothing(self, tmp_path: Path) -> None:
        seen: list[object] = []
        loader = ThumbnailLoader(str(tmp_path / "missing.png"))
        loader.loaded_signal().connect(lambda *_: seen.append(object()))
        loader.run()
        assert seen == []


class TestModelData:
    def test_store_property(self, model: ResultsGridModel, run: RunStore) -> None:
        assert model.store is run

    def test_rowcount_with_valid_parent_is_zero(self, model: ResultsGridModel) -> None:
        assert model.rowCount(model.index(0, 0)) == 0

    def test_rowcount_with_no_parent(self, model: ResultsGridModel) -> None:
        assert model.rowCount(None) == 3

    def test_data_out_of_range_returns_none(self, model: ResultsGridModel) -> None:
        assert model.data(model.index(99, 0), ROLE_RECORD) is None

    def test_tooltip_role_shows_seed(self, model: ResultsGridModel) -> None:
        tooltip = model.data(model.index(1, 0), Qt.ItemDataRole.ToolTipRole)
        assert tooltip == "seed 1"

    def test_unhandled_role_returns_none(self, model: ResultsGridModel) -> None:
        assert model.data(model.index(0, 0), Qt.ItemDataRole.WhatsThisRole) is None

    def test_records_lists_visible(self, model: ResultsGridModel, run: RunStore) -> None:
        records = model.records()
        assert [record.id for record in records] == ["0000:00", "0001:00", "0002:00"]
        run.set_curation("0000:00", "discarded")
        model.reload()
        assert [record.id for record in model.records()] == ["0001:00", "0002:00"]

    def test_show_discarded_property(self, model: ResultsGridModel) -> None:
        assert model.show_discarded is False
        model.set_show_discarded(True)
        assert model.show_discarded is True
        model.set_show_discarded(False)
        assert model.show_discarded is False

    def test_thumb_role_schedules_exactly_one_lazy_load(self, model: ResultsGridModel) -> None:
        record = model.records()[0]
        assert model.data(model.index(0, 0), (ROLE_THUMB)) is None
        assert record.thumb in model._pending
        assert model.data(model.index(0, 0), (ROLE_THUMB)) is None
        assert len(model._pending) == 1  # the second lookup scheduled no second load

    @pytest.mark.gui
    def test_on_thumb_loaded_caches_pixmap_and_refreshes_row(
        self, qtbot: object, model: ResultsGridModel
    ) -> None:
        from PySide6.QtGui import QImage, QPixmap

        record = model.records()[0]
        thumb_file = model.store.run_dir / record.thumb
        pixmap = QPixmap.fromImage(QImage(str(thumb_file)))
        changed: list[tuple[int, int]] = []
        model.dataChanged.connect(lambda top, bottom: changed.append((top.row(), bottom.row())))
        model._on_thumb_loaded(record.thumb, pixmap)
        assert not model.data(model.index(0, 0), (ROLE_THUMB)).isNull()
        assert model.data(model.index(0, 0), (ROLE_THUMB)) is pixmap  # served from the cache
        assert changed == [(0, 0)]
        # A thumbnail no visible record uses refreshes nothing.
        model._on_thumb_loaded("thumbs/unknown.png", pixmap)
        assert changed == [(0, 0)]

    def test_thumb_role_missing_file_stays_none(self, tmp_path: Path, trash: SessionTrash) -> None:
        store = _make_run(tmp_path, "no-thumbs", thumbs=False)
        model = ResultsGridModel(store, trash)
        index = model.index(0, 0)
        assert model.data(index, (ROLE_THUMB)) is None
        assert model.data(index, (ROLE_THUMB)) is None  # no pixmap for a missing file

    def test_missing_manifest_shows_empty(self, tmp_path: Path, trash: SessionTrash) -> None:
        empty = RunStore(tmp_path, "never-created")
        model = ResultsGridModel(empty, trash)
        assert model.rowCount() == 0
        assert model.records() == []

    def test_bind_run_switches_store(self, model: ResultsGridModel, tmp_path: Path) -> None:
        other = _make_run(tmp_path, "other-run", count=1)
        model.bind_run(other)
        assert model.store is other
        assert model.rowCount() == 1

    def test_append_result_grows_row_count(self, model: ResultsGridModel) -> None:
        record = _record(7)
        model.append_result(record)
        assert model.rowCount() == 4
        assert model.data(model.index(3, 0), Qt.ItemDataRole.DisplayRole) == "0007:00"


class TestCurationGuards:
    def test_accept_out_of_range_is_noop(self, model: ResultsGridModel, run: RunStore) -> None:
        model.accept(99)
        assert run.read_curation() == {}

    def test_discard_out_of_range_is_noop(self, model: ResultsGridModel, run: RunStore) -> None:
        model.discard(99)
        assert run.read_curation() == {}

    def test_restore_out_of_range_is_noop(self, model: ResultsGridModel, run: RunStore) -> None:
        model.restore(99)
        assert run.read_curation() == {}

    def test_accept_after_discard_restores_files_from_trash(
        self, model: ResultsGridModel, run: RunStore
    ) -> None:
        record = model.records()[0]
        result_file = run.run_dir / record.path
        model.discard(0)
        assert not result_file.exists()
        model.set_show_discarded(True)
        model.accept(0)
        assert result_file.exists()
        assert run.read_curation()[record.id] == "accepted"

    def test_curation_changed_emitted_on_accept(self, model: ResultsGridModel) -> None:
        count = 0

        def bump() -> None:
            nonlocal count
            count += 1

        model.curation_changed.connect(bump)
        model.accept(0)
        assert count >= 1
        assert model.data(model.index(0, 0), ROLE_CURATION) == "accepted"

    def test_discard_then_reload_keeps_state(self, model: ResultsGridModel, run: RunStore) -> None:
        model.discard(1)
        model.reload()
        assert model.rowCount() == 2
        assert model.data(model.index(1, 0), ROLE_CURATION) is None


@pytest.mark.gui
class TestGridRuns:
    def _grid(self, qtbot: object, run: RunStore, trash: SessionTrash) -> ResultsGrid:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        return grid

    def test_current_run_id_initial(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        assert grid.current_run_id() == run.run_id

    def test_set_runs_selects_current(
        self, qtbot: object, tmp_path: Path, run: RunStore, trash: SessionTrash
    ) -> None:
        other = _make_run(tmp_path, "20260102-000000-def456", count=1)
        grid = self._grid(qtbot, run, trash)
        grid.set_runs([run.run_id, other.run_id], other.run_id)
        assert grid.current_run_id() == other.run_id
        assert grid.model().store.run_id == other.run_id
        assert grid.model().rowCount() == 1

    def test_set_runs_falls_back_to_first_when_current_unknown(
        self, qtbot: object, tmp_path: Path, run: RunStore, trash: SessionTrash
    ) -> None:
        other = _make_run(tmp_path, "20260102-000000-def456", count=1)
        grid = self._grid(qtbot, run, trash)
        grid.set_runs([run.run_id, other.run_id], "not-a-run")
        assert grid.current_run_id() == run.run_id  # index -1 clamps to 0

    def test_current_record_none_without_selection(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        assert grid.current_record() is None

    def test_current_record_returns_selected_record(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid._view.setCurrentIndex(grid.model().index(1, 0))
        record = grid.current_record()
        assert record is not None and record.id == "0001:00"

    def test_full_path_joins_run_dir(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        record = grid.model().records()[0]
        assert grid._full_path(record) == run.run_dir / record.path

    def test_bind_run_adds_and_selects(
        self, qtbot: object, tmp_path: Path, run: RunStore, trash: SessionTrash
    ) -> None:
        other = _make_run(tmp_path, "20260102-000000-def456", count=1)
        grid = self._grid(qtbot, run, trash)
        grid.bind_run(other)
        assert grid.current_run_id() == other.run_id
        assert grid.model().store.run_id == other.run_id
        assert grid.model().rowCount() == 1
        grid.bind_run(other)  # binding the same run does not duplicate the entry
        assert grid._run_selector.count() == 2

    def test_refresh_runs_lists_runs_newest_first(
        self, qtbot: object, tmp_path: Path, run: RunStore, trash: SessionTrash
    ) -> None:
        other = _make_run(tmp_path, "20260102-000000-def456", count=1)
        grid = self._grid(qtbot, run, trash)
        grid.refresh_runs()
        items = [grid._run_selector.itemText(i) for i in range(grid._run_selector.count())]
        assert items == [other.run_id, run.run_id]
        assert grid.current_run_id() == run.run_id  # current run kept
        assert grid.model().rowCount() == 3

    def test_refresh_runs_falls_back_when_current_disappears(
        self, qtbot: object, tmp_path: Path, run: RunStore, trash: SessionTrash
    ) -> None:
        other = _make_run(tmp_path, "20260102-000000-def456", count=1)
        grid = self._grid(qtbot, run, trash)
        run.manifest_path.unlink()  # the current run vanished from disk
        grid.refresh_runs()
        assert grid.current_run_id() == other.run_id
        assert grid.model().store.run_id == other.run_id
        assert grid.model().rowCount() == 1


@pytest.mark.gui
class TestGridKeysAndViewer:
    def _grid(self, qtbot: object, run: RunStore, trash: SessionTrash) -> ResultsGrid:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        grid.show()
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        return grid

    @staticmethod
    def _key(key: Qt.Key) -> QKeyEvent:
        return QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)

    def test_view_current_without_selection_creates_no_viewer(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        grid._view_current()
        assert grid._viewer is None

    def test_keypress_enter_opens_viewer(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid.keyPressEvent(self._key(Qt.Key.Key_Return))
        assert grid._viewer is not None
        assert grid._viewer.isVisible()

    def test_keypress_space_opens_compare(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid.keyPressEvent(self._key(Qt.Key.Key_Space))
        assert grid._compare is not None
        assert grid._compare.isVisible()

    def test_keypress_unhandled_falls_through(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid.keyPressEvent(self._key(Qt.Key.Key_X))
        assert grid._viewer is None
        assert grid._compare is None
        assert run.read_curation() == {}

    def test_event_filter_enter_opens_viewer(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        assert grid.eventFilter(grid._view, self._key(Qt.Key.Key_Enter)) is True
        assert grid._viewer is not None and grid._viewer.isVisible()

    def test_event_filter_space_opens_compare(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        assert grid.eventFilter(grid._view, self._key(Qt.Key.Key_Space)) is True
        assert grid._compare is not None and grid._compare.isVisible()

    def test_event_filter_ignores_non_key_events(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        event = QEvent(QEvent.Type.HoverMove)
        assert grid.eventFilter(grid._view, event) is False

    def test_retranslate_sets_viewer_title(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid._view_current()
        assert grid._viewer is not None
        grid.retranslate()
        assert grid._viewer.windowTitle() == "Result"

    def test_viewer_shows_selected_result(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid._view_current()
        record = grid.model().records()[0]
        assert grid._viewer._viewer._path == run.run_dir / record.path

    def test_toggle_compare_needs_two_records(
        self, qtbot: object, tmp_path: Path, trash: SessionTrash
    ) -> None:
        single = _make_run(tmp_path, "single", count=1)
        grid = ResultsGrid(single, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        grid._toggle_compare()
        assert grid._compare is None

    def test_toggle_compare_defaults_to_first_two_records(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        records = grid.model().records()
        grid._view.setCurrentIndex(QModelIndex())  # no selection -> row 0
        grid._toggle_compare()
        assert grid._compare is not None
        left, right = grid._compare._paths
        assert left == str(run.run_dir / records[-1].path)
        assert right == str(run.run_dir / records[0].path)

    def test_toggle_compare_uses_selected_row(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid._view.setCurrentIndex(grid.model().index(2, 0))
        records = grid.model().records()
        grid._toggle_compare()
        left, right = grid._compare._paths
        assert left == str(run.run_dir / records[1].path)
        assert right == str(run.run_dir / records[2].path)

    def test_toggle_compare_swaps_when_visible(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        grid._toggle_compare()
        left, right = grid._compare._paths
        grid._toggle_compare()  # already visible -> swap
        assert grid._compare._swapped is True
        swapped_left, swapped_right = grid._compare._paths
        assert (swapped_left, swapped_right) == (left, right)

    def test_double_click_emits_view_requested(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        seen: list[tuple[str, object]] = []
        grid.view_requested.connect(lambda rid, record: seen.append((rid, record)))
        grid._on_double_clicked(grid.model().index(1, 0))
        assert len(seen) == 1
        assert seen[0][0] == "0001:00"
        assert seen[0][1].id == "0001:00"

    def test_double_click_non_record_ignored(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = self._grid(qtbot, run, trash)
        seen: list[tuple[str, object]] = []
        grid.view_requested.connect(lambda rid, record: seen.append((rid, record)))
        grid._on_double_clicked(QModelIndex())
        assert seen == []


@pytest.mark.gui
class TestGridCurrentShortcuts:
    def test_accept_discard_restore_current(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        # Each curation action resets the model, so re-select before every step.
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.accept_current()
        assert run.read_curation()["0000:00"] == "accepted"
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.discard_current()
        assert run.read_curation()["0000:00"] == "discarded"
        assert grid.model().rowCount() == 2
        grid.model().set_show_discarded(True)
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.restore_current()
        assert "0000:00" not in run.read_curation()
        assert grid.model().rowCount() == 3

    def test_keypress_a_d_r_curation_shortcuts(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        # Each curation action resets the model, so re-select before every step.
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.keyPressEvent(
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier)
        )
        assert run.read_curation()["0000:00"] == "accepted"
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.keyPressEvent(
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_D, Qt.KeyboardModifier.NoModifier)
        )
        assert run.read_curation()["0000:00"] == "discarded"
        grid.model().set_show_discarded(True)
        grid._view.setCurrentIndex(grid.model().index(0, 0))
        grid.keyPressEvent(
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier)
        )
        assert "0000:00" not in run.read_curation()

    def test_shortcuts_without_selection_are_noop(
        self, qtbot: object, run: RunStore, trash: SessionTrash
    ) -> None:
        grid = ResultsGrid(run, trash)
        qtbot.addWidget(grid)  # type: ignore[attr-defined]
        grid.accept_current()
        grid.discard_current()
        grid.restore_current()
        assert run.read_curation() == {}
        QApplication.processEvents()  # drain any queued thumbnail loads
