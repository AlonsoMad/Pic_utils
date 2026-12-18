"""Deep coverage for save/export tasks and canvas action dialog flows.

``SaveTask``/``ExportTask`` run their bodies synchronously here so the
worker paths stay deterministic and traced; dialog cancel paths and the
async failure slots are exercised with monkeypatched file dialogs.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

import pic_utils.ui.canvas.actions as actions_module
from pic_utils.canvas.assets import AssetStore
from pic_utils.canvas.export import ExportOptions
from pic_utils.canvas.model import CanvasDoc, CanvasLayer, assets_dir_for
from pic_utils.core.image import Image
from pic_utils.settings import Settings
from pic_utils.ui.canvas.actions import CanvasActions, ExportTask, SaveTask

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def solid(color: tuple[int, int, int], size: int = 8) -> Image:
    return Image.from_rgb(np.full((size, size, 3), color, dtype=np.uint8))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    value = Settings(path=tmp_path / "settings.ini")
    value.set_results_root(tmp_path / "results")
    return value


@pytest.fixture
def actions(settings: Settings) -> CanvasActions:
    return CanvasActions(settings)


@pytest.fixture
def doc(tmp_path: Path) -> CanvasDoc:
    store = AssetStore(tmp_path / "assets")
    document = CanvasDoc(size=(8, 8), assets_dir=store.assets_dir)
    document.add_layer(CanvasLayer(id="a", name="a", image_ref=store.put_image(solid((255, 0, 0)))))
    return document


class TestSaveTask:
    def test_run_saves_and_reports(self, doc: CanvasDoc, tmp_path: Path) -> None:
        path = tmp_path / "collage.pucanvas"
        reference = doc.layers[0].image_ref
        task = SaveTask(doc, path, keep={reference})
        finished: list[Path] = []
        failed: list[str] = []
        progress: list[tuple[int, int]] = []
        task.finished_ok.connect(finished.append)
        task.failed.connect(failed.append)
        task.progress.connect(lambda done, total: progress.append((done, total)))
        task.run()
        assert failed == []
        assert finished == [path]
        assert path.is_file()
        assert (assets_dir_for(path) / reference).is_file()
        assert progress

    def test_run_reports_failure(self, doc: CanvasDoc, tmp_path: Path, monkeypatch) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(actions_module, "save_canvas", boom)
        task = SaveTask(doc, tmp_path / "collage.pucanvas")
        finished: list[Path] = []
        failed: list[str] = []
        task.finished_ok.connect(finished.append)
        task.failed.connect(failed.append)
        task.run()
        assert finished == []
        assert failed == ["disk full"]


class TestExportTask:
    def test_run_exports_and_reports(self, doc: CanvasDoc, tmp_path: Path) -> None:
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        task = ExportTask(doc, options)
        reports: list[object] = []
        failed: list[str] = []
        task.finished_ok.connect(reports.append)
        task.failed.connect(failed.append)
        task.run()
        assert failed == []
        assert len(reports) == 1
        assert reports[0].files[0].is_file()

    def test_run_reports_failure(self, doc: CanvasDoc, tmp_path: Path, monkeypatch) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("render crashed")

        monkeypatch.setattr(actions_module, "export_canvas", boom)
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        task = ExportTask(doc, options)
        reports: list[object] = []
        failed: list[str] = []
        task.finished_ok.connect(reports.append)
        task.failed.connect(failed.append)
        task.run()
        assert reports == []
        assert failed == ["render crashed"]


class TestDialogFlows:
    def test_path_property_tracks_saves(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch
    ) -> None:
        assert actions.path is None
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        saved: list[Path] = []
        actions.saved.connect(saved.append)
        assert actions.save(doc) == path
        assert actions.path == path
        assert saved == [path]

    def test_cancelled_save_dialog_returns_none(
        self, actions: CanvasActions, doc: CanvasDoc, monkeypatch
    ) -> None:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
        saved: list[Path] = []
        actions.saved.connect(saved.append)
        assert actions.save(doc) is None
        assert saved == []
        assert actions.path is None

    def test_save_dialog_appends_canvas_suffix(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch
    ) -> None:
        chosen = tmp_path / "collage.txt"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(chosen), ""))
        saved = actions.save(doc)
        assert saved == tmp_path / "collage.pucanvas"
        assert saved is not None and saved.is_file()

    def test_save_failure_notifies(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("no space")

        monkeypatch.setattr(actions_module, "save_canvas", boom)
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        messages: list[str] = []
        actions.notify.connect(messages.append)
        assert actions.save(doc) is None
        assert actions.path is None
        assert messages and "no space" in messages[0]

    def test_cancelled_async_save_returns_none(
        self, actions: CanvasActions, doc: CanvasDoc, monkeypatch
    ) -> None:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
        assert actions.save_async(doc, save_as=True) is None

    def test_async_save_failure_notifies(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch, qtbot: object
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("read-only folder")

        monkeypatch.setattr(actions_module, "save_canvas", boom)
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        messages: list[str] = []
        actions.notify.connect(messages.append)
        task = actions.save_async(doc)
        assert task is not None
        qtbot.waitSignal(actions.notify, timeout=10_000)  # type: ignore[attr-defined]
        qtbot.waitUntil(lambda: bool(messages), timeout=5_000)  # type: ignore[attr-defined]
        assert "read-only folder" in messages[0]
        assert actions._save_task is None
        assert actions.wait_for_save(1_000)

    def test_open_dialog_cancelled(self, actions: CanvasActions, monkeypatch) -> None:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
        loaded: list[object] = []
        actions.loaded.connect(loaded.append)
        assert actions.open_dialog() is None
        assert loaded == []

    def test_open_failure_notifies(
        self,
        actions: CanvasActions,
        doc: CanvasDoc,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        actions.save(doc)
        reference = doc.layers[0].image_ref
        (assets_dir_for(path) / reference).unlink()
        messages: list[str] = []
        actions.notify.connect(messages.append)
        loaded: list[object] = []
        actions.loaded.connect(loaded.append)
        assert actions.open(path) is None
        assert loaded == []
        assert messages and reference in messages[0]

    def test_save_as_switches_path(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch
    ) -> None:
        first = tmp_path / "first.pucanvas"
        second = tmp_path / "second.pucanvas"
        choices = iter([(str(first), ""), (str(second), "")])
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: next(choices))
        assert actions.save(doc) == first
        assert actions.save_as(doc) == second
        assert actions.path == second
        assert second.is_file()

    def test_open_dialog_loads(
        self,
        actions: CanvasActions,
        doc: CanvasDoc,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        actions.save(doc)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
        loaded: list[object] = []
        actions.loaded.connect(loaded.append)
        opened = actions.open_dialog()
        assert opened is not None
        assert [layer.id for layer in opened.layers] == ["a"]
        assert len(loaded) == 1
        assert actions.path == path


class TestExportFlows:
    def test_sync_export_reports(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path
    ) -> None:
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        exported: list[object] = []
        actions.exported.connect(exported.append)
        report = actions.export(doc, options)
        assert report is not None
        assert exported == [report]
        assert report.files[0].is_file()

    def test_sync_export_failure_notifies(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path
    ) -> None:
        blocker = tmp_path / "not-a-folder"
        blocker.write_text("x", encoding="utf-8")
        options = ExportOptions(target_dir=blocker, fmt="png", scope="canvas")
        messages: list[str] = []
        actions.notify.connect(messages.append)
        assert actions.export(doc, options) is None
        assert messages

    def test_async_export_reports(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, qtbot: object
    ) -> None:
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        with qtbot.waitSignal(actions.exported, timeout=10_000) as blocker:  # type: ignore[attr-defined]
            actions.export_async(doc, options)
        assert blocker.args  # type: ignore[attr-defined]
        assert actions._export_task is None
        assert actions.wait_for_export(1_000)

    def test_async_export_failure_notifies(
        self, actions: CanvasActions, doc: CanvasDoc, tmp_path: Path, monkeypatch, qtbot: object
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise OSError("render crashed")

        monkeypatch.setattr(actions_module, "export_canvas", boom)
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        messages: list[str] = []
        actions.notify.connect(messages.append)
        failures: list[str] = []
        actions.export_failed.connect(failures.append)
        actions.export_async(doc, options)
        qtbot.waitSignal(actions.notify, timeout=10_000)  # type: ignore[attr-defined]
        qtbot.waitUntil(lambda: bool(messages and failures), timeout=5_000)  # type: ignore[attr-defined]
        assert "render crashed" in messages[0]
        assert actions._export_task is None


class TestLifecycle:
    def test_shutdown_waits_for_running_save(
        self,
        actions: CanvasActions,
        doc: CanvasDoc,
        tmp_path: Path,
        monkeypatch,
        qtbot: object,
    ) -> None:
        def slow_save(*args: object, **kwargs: object) -> None:
            time.sleep(0.3)

        monkeypatch.setattr(actions_module, "save_canvas", slow_save)
        path = tmp_path / "collage.pucanvas"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
        task = actions.save_async(doc)
        assert task is not None
        actions.shutdown()
        assert task.wait(10_000)
        assert actions._save_task is None
        assert actions.wait_for_save(1_000)

    def test_shutdown_interrupts_running_export(
        self,
        actions: CanvasActions,
        doc: CanvasDoc,
        tmp_path: Path,
        monkeypatch,
        qtbot: object,
    ) -> None:
        def slow_export(*args: object, **kwargs: object) -> None:
            time.sleep(0.3)

        monkeypatch.setattr(actions_module, "export_canvas", slow_export)
        options = ExportOptions(target_dir=tmp_path / "out", fmt="png", scope="canvas")
        task = actions.export_async(doc, options)
        actions.shutdown()
        assert task.wait(10_000)
        assert actions._export_task is None
        assert actions.wait_for_export(1_000)
