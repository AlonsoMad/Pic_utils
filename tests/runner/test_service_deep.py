"""Deep behavior tests for the run service backend (service.py).

Covers the failure-reporting paths, the start-sequence helpers, and the
memory-admission / recycling branches of the dispatch loop. Full-run tests
call ``_run`` directly on the calling thread so signal delivery is
synchronous and deterministic.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fixtures import rgb_gradient

from pic_utils.blocks.registry import BlockRegistry
from pic_utils.core.errors import MEMORY_LIMIT, POOL_UNSTABLE, RunError
from pic_utils.core.image import Image
from pic_utils.io.saver import save_image
from pic_utils.pipeline.model import ExperimentSpec, Pipeline, RunConfig
from pic_utils.runner.manifest import RunStore
from pic_utils.runner.memory import MemoryGuard
from pic_utils.runner.pool import SupervisedPool
from pic_utils.runner.protocol import ImageHandle
from pic_utils.runner.service import RunnerSettings, RunRequest, RunService, RunSummary
from pic_utils.runner.shm import SharedImageStore, attach_image

_TEST_BLOCKS = '''"""Deep service test blocks: invert only."""

from pic_utils.blocks import OutputKind, block
from pic_utils.core.image import Image


@block(name="deep_invert", category="test", description="inverts",
       output=OutputKind.IMAGE)
def deep_invert(image: Image) -> Image:
    return Image(255 - image.rgb, image.alpha)
'''


@pytest.fixture
def blocks_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "blocks"
    directory.mkdir()
    (directory / "deep_blocks.py").write_text(_TEST_BLOCKS, encoding="utf-8")
    return directory


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    path = tmp_path / "source.png"
    save_image(Image(rgb_gradient(8)), path)
    return path


def make_request(
    results_root: Path,
    blocks_dir: Path,
    sources: list[Path],
    *,
    second: Path | None = None,
    settings: RunnerSettings | None = None,
) -> RunRequest:
    registry = BlockRegistry(blocks_dir)
    return RunRequest(
        pipeline=Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_invert"}]}),
        snapshot=registry.snapshot(),
        sources=tuple(sources),
        second=second,
        run_config=RunConfig(mode="grid", master_seed=7),
        results_root=results_root,
        settings=settings or RunnerSettings(workers=1),
        user_blocks_dir=blocks_dir,
    )


class _Recorder:
    """Collects the service's signals; safe from any thread."""

    def __init__(self, service: RunService) -> None:
        self.lock = threading.Lock()
        self.started: list[tuple[str, int]] = []
        self.progress: list[tuple[int, int]] = []
        self.results: list[object] = []
        self.summaries: list[RunSummary] = []
        self.failures: list[tuple[str, str]] = []
        service.run_started.connect(self._started)
        service.progress.connect(self._progress)
        service.result_ready.connect(self._result)
        service.run_finished.connect(self._finished)
        service.run_failed.connect(self._failed)

    def _started(self, run_id: str, total: int) -> None:
        with self.lock:
            self.started.append((run_id, total))

    def _progress(self, done: int, total: int) -> None:
        with self.lock:
            self.progress.append((done, total))

    def _result(self, record: object) -> None:
        with self.lock:
            self.results.append(record)

    def _finished(self, summary: object) -> None:
        with self.lock:
            self.summaries.append(summary)  # type: ignore[arg-type]

    def _failed(self, code: str, message: str) -> None:
        with self.lock:
            self.failures.append((code, message))


# --- failure reporting -----------------------------------------------------------


class TestFailureReporting:
    def test_unexpected_error_reports_run_error(self, tmp_path, blocks_dir, monkeypatch):
        service = RunService()
        recorder = _Recorder(service)

        def explode(self_, request):
            raise ValueError("boom")

        monkeypatch.setattr(RunService, "_run", explode)
        request = make_request(tmp_path / "results", blocks_dir, [])
        service._run_guarded(request)

        assert recorder.failures == [("run.error", "boom")]
        assert not service.is_running

    def test_run_error_keeps_its_stable_code(self, tmp_path, blocks_dir, monkeypatch):
        service = RunService()
        recorder = _Recorder(service)

        def explode(self_, request):
            raise RunError(code="shm.unavailable")

        monkeypatch.setattr(RunService, "_run", explode)
        request = make_request(tmp_path / "results", blocks_dir, [])
        service._run_guarded(request)

        assert recorder.failures[0][0] == "shm.unavailable"
        assert not service.is_running

    def test_all_sources_unreadable_fails_with_source_none(self, tmp_path, blocks_dir):
        broken = tmp_path / "broken.png"
        broken.write_bytes(b"not an image at all")
        service = RunService()
        recorder = _Recorder(service)
        request = make_request(tmp_path / "results", blocks_dir, [broken])

        with pytest.raises(RunError) as excinfo:
            service._run(request)

        assert excinfo.value.code == "source.none"
        # The run folder and its log were created before the failure.
        runs = list((tmp_path / "results").iterdir())
        assert len(runs) == 1
        assert (runs[0] / "run.log").is_file()
        assert recorder.started == []  # the run never started


# --- start-sequence helpers -------------------------------------------------------


class TestStartSequence:
    def test_copy_user_blocks_copies_py_and_skips_pycache(self, tmp_path, blocks_dir):
        # Build the request first: BlockRegistry purges __pycache__ dirs.
        request = make_request(tmp_path, blocks_dir, [])
        (blocks_dir / "__pycache__").mkdir(exist_ok=True)  # the registry may create it
        (blocks_dir / "__pycache__" / "stale.py").write_text("# stale", encoding="utf-8")
        nested = blocks_dir / "sub"
        nested.mkdir()
        (nested / "helper.py").write_text("# helper\n", encoding="utf-8")

        service = RunService()
        disk = RunStore(tmp_path / "results", "rid")
        service._copy_user_blocks(request, disk)

        target = disk.blocks_dir()
        assert (target / "deep_blocks.py").is_file()
        assert (target / "sub" / "helper.py").is_file()  # rglob: nested files copy too
        assert not (target / "__pycache__").exists()

    def test_copy_user_blocks_noop_without_folder(self, tmp_path, blocks_dir):
        service = RunService()
        disk = RunStore(tmp_path / "results", "rid")
        # A missing folder and an explicit None both copy nothing.
        request = make_request(tmp_path, blocks_dir, [])
        service._copy_user_blocks(replace(request, user_blocks_dir=tmp_path / "missing"), disk)
        service._copy_user_blocks(replace(request, user_blocks_dir=None), disk)
        assert not disk.blocks_dir().exists()

    def test_load_second_puts_the_image_in_the_store(self, tmp_path, blocks_dir, source_file):
        second = tmp_path / "second.png"
        save_image(Image(rgb_gradient(8)), second)
        store = SharedImageStore("rid")
        try:
            service = RunService()

            none = service._load_second(make_request(tmp_path, blocks_dir, []), store)
            assert none is None  # no second image configured

            handle, image = service._load_second(
                make_request(tmp_path, blocks_dir, [], second=second), store
            )
            assert (image.width, image.height) == (8, 8)
            assert isinstance(handle, ImageHandle)
            np.testing.assert_array_equal(attach_image(handle).rgb, rgb_gradient(8))
        finally:
            store.close()

    def test_manifest_header_records_second_skipped_and_experiments(
        self, tmp_path, blocks_dir, source_file
    ):
        store = SharedImageStore("rid")
        try:
            handle = store.put(Image(rgb_gradient(8)))
            service = RunService()
            request = make_request(tmp_path, blocks_dir, [source_file])
            plan = [ExperimentSpec(index=0, source_index=0, params={}, seed=5, label="l0")]
            header = service._manifest_header(
                request,
                "rid",
                "abc123",
                [(source_file, Image(rgb_gradient(8)))],
                (handle, Image(rgb_gradient(8))),
                plan,
                [Path("broken.png")],
                MemoryGuard(),
            )
        finally:
            store.close()

        assert header["block_snapshot_hash"] == "abc123"
        assert header["second_image"]["width"] == 8
        assert header["second_image"]["height"] == 8
        assert header["skipped_sources"] == ["broken.png"]
        assert header["experiments"] == [{"index": 0, "source_index": 0, "seed": 5, "params": {}}]
        assert header["pipeline"]["steps"][0]["block"] == "deep_invert"


# --- dispatch-loop admission and recycling -----------------------------------------


class TestDispatchAdmission:
    @pytest.fixture
    def rebuild_counter(self, monkeypatch):
        """Counts SupervisedPool.rebuild calls without changing behavior."""
        counter = {"n": 0}
        real_rebuild = SupervisedPool.rebuild

        def counting_rebuild(self):
            counter["n"] += 1
            return real_rebuild(self)

        monkeypatch.setattr(SupervisedPool, "rebuild", counting_rebuild)
        return counter

    def test_workers_are_recycled_between_waves(
        self, tmp_path, blocks_dir, source_file, monkeypatch, rebuild_counter
    ):
        monkeypatch.setattr(MemoryGuard, "should_recycle", lambda self, rss, count: True)
        other = tmp_path / "other.png"
        save_image(Image(rgb_gradient(8)), other)
        results_root = tmp_path / "results"
        service = RunService()
        recorder = _Recorder(service)

        service._run(make_request(results_root, blocks_dir, [source_file, other]))

        summary = recorder.summaries[0]
        assert summary.status == "completed"
        assert summary.completed == 2  # both experiments still finished
        assert recorder.started[0][1] == 2
        assert rebuild_counter["n"] >= 1  # a recycle wave rebuilt the pool
        assert summary.cancelled == 0

    def test_deferred_admission_waits_then_dispatches(
        self, tmp_path, blocks_dir, source_file, monkeypatch, rebuild_counter
    ):
        # Defer in waves: the first two checks stall the pool start (one
        # rebuild), and four more deferrals after the first experiment
        # finish force the "dispatch despite deferral" fallback after the
        # second rebuild. Every experiment still runs.
        calls = {"n": 0}

        def fake_admission(self, estimate_mb):
            calls["n"] += 1
            return "defer" if calls["n"] in {1, 2, 4, 5, 6, 7} else "admit"

        monkeypatch.setattr(MemoryGuard, "admission", fake_admission)
        other = tmp_path / "other.png"
        save_image(Image(rgb_gradient(8)), other)
        results_root = tmp_path / "results"
        service = RunService()
        recorder = _Recorder(service)

        service._run(make_request(results_root, blocks_dir, [source_file, other]))

        summary = recorder.summaries[0]
        assert summary.status == "completed"
        assert summary.completed == 2
        assert summary.failed == 0
        assert rebuild_counter["n"] >= 1  # the stall triggered a rebuild
        run_log = (RunStore(results_root, recorder.started[0][0]).run_dir / "run.log").read_text(
            encoding="utf-8"
        )
        assert "dispatched despite a deferred admission" in run_log


# --- worker clamping and collection -------------------------------------------------


class TestClampWorkers:
    def _request(self, workers: int, tmp_path: Path, blocks_dir: Path) -> RunRequest:
        return replace(
            make_request(tmp_path, blocks_dir, []),
            settings=RunnerSettings(workers=workers),
        )

    def test_no_estimates_keeps_the_configured_count(self, tmp_path, blocks_dir):
        service = RunService()
        assert (
            service._clamp_workers(
                self._request(8, tmp_path, blocks_dir), MemoryGuard(), {}, logging.getLogger("x")
            )
            == 8
        )

    def test_budget_clamps_the_worker_count(self, tmp_path, blocks_dir, monkeypatch, caplog):
        monkeypatch.setattr(MemoryGuard, "max_workers", lambda self, estimate_mb: 3)
        service = RunService()
        with caplog.at_level(logging.WARNING):
            clamped = service._clamp_workers(
                self._request(8, tmp_path, blocks_dir),
                MemoryGuard(),
                {0: 100},
                logging.getLogger("x"),
            )
        assert clamped == 3
        assert "clamped from 8 to 3" in caplog.text

    def test_generous_budget_keeps_the_configured_count(self, tmp_path, blocks_dir, monkeypatch):
        monkeypatch.setattr(MemoryGuard, "max_workers", lambda self, estimate_mb: 16)
        service = RunService()
        assert (
            service._clamp_workers(
                self._request(8, tmp_path, blocks_dir),
                MemoryGuard(),
                {0: 100},
                logging.getLogger("x"),
            )
            == 8
        )


class TestCollect:
    SPEC = ExperimentSpec(index=0, source_index=0, params={}, seed=1, label="l")

    def _service(self) -> RunService:
        return RunService()

    def _collect(self, service, future, counts, tmp_path):
        service._collect(
            future,
            self.SPEC,
            RunStore(tmp_path / "results", "rid"),
            counts,
            set(),
            set(),
            False,
            logging.getLogger("x"),
        )

    def test_cancelled_future_counts_as_cancelled(self, tmp_path):
        future: Future = Future()
        assert future.cancel()
        counts = {"completed": 0, "failed": 0}
        self._collect(self._service(), future, counts, tmp_path)
        assert counts == {"completed": 0, "failed": 0}

    def test_pool_unstable_error_propagates(self, tmp_path):
        future: Future = Future()
        future.set_exception(RunError(code=POOL_UNSTABLE))
        with pytest.raises(RunError) as excinfo:
            self._collect(self._service(), future, {"completed": 0, "failed": 0}, tmp_path)
        assert excinfo.value.code == POOL_UNSTABLE

    def test_generic_exception_counts_as_failed(self, tmp_path):
        future: Future = Future()
        future.set_exception(ValueError("weird worker failure"))
        counts = {"completed": 0, "failed": 0}
        self._collect(self._service(), future, counts, tmp_path)
        assert counts == {"completed": 0, "failed": 1}


def test_memory_limit_preflight_code_is_memory_limit():
    # The preflight (can_hold_sources) failure uses the stable code; assert
    # the constant wiring the service reports.
    assert MEMORY_LIMIT == "memory.limit"
