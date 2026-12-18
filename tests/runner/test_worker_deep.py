"""Deep behavior tests for the worker backend (worker.py).

Covers the snapshot-construction edge cases (private/broken/duplicate
blocks, unhashable files) and the run_experiment error/cancellation
branches that the happy-path tests do not reach.
"""

from __future__ import annotations

import queue
import sys
import types
from pathlib import Path

import pytest
from fixtures import rgb_gradient

from pic_utils.blocks.registry import BlockRegistry
from pic_utils.core.errors import (
    BLOCK_RAISED,
    BLOCK_SNAPSHOT_MISMATCH,
    BLOCK_TOO_MANY_OUTPUTS,
    IO_WRITE,
    MEMORY_LIMIT,
)
from pic_utils.core.image import Image
from pic_utils.pipeline.model import ExperimentSpec, Pipeline
from pic_utils.runner import worker
from pic_utils.runner.manifest import RunStore, new_run_id
from pic_utils.runner.protocol import ExperimentTask, WorkerInit
from pic_utils.runner.shm import SharedImageStore

_TEST_BLOCKS = '''"""Deep test blocks: invert, 17 layers, BlockError raiser."""

from pic_utils.blocks import OutputKind, block
from pic_utils.core.errors import BlockError
from pic_utils.core.image import Image, Layer


@block(name="deep_invert", category="test", description="inverts",
       output=OutputKind.IMAGE)
def deep_invert(image: Image) -> Image:
    return Image(255 - image.rgb, image.alpha)


@block(name="deep_layers17", category="test", description="too many layers",
       output=OutputKind.LAYERS)
def deep_layers17(image: Image) -> list[Layer]:
    return [Layer(image, name=f"l{i}") for i in range(17)]


@block(name="deep_blockerror", category="test", description="raises BlockError",
       output=OutputKind.IMAGE)
def deep_blockerror(image: Image) -> Image:
    raise BlockError(block="deep_blockerror")
'''


def _write_block(path: Path, name: str) -> None:
    path.write_text(
        "from pic_utils.blocks import OutputKind, block\n"
        "from pic_utils.core.image import Image\n"
        "\n"
        f"@block(name={name!r}, category='test', description='deep test block',\n"
        "       output=OutputKind.IMAGE)\n"
        f"def {name}(image: Image) -> Image:\n"
        "    return image\n",
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _restore_worker_state():
    """Worker state is module-global; keep tests isolated."""
    saved_globals = (
        worker._worker_snapshot,
        worker._worker_snapshot_hash,
        worker._worker_snapshot_errors,
        worker._worker_events,
        worker._worker_pid,
    )
    saved_path = list(sys.path)
    yield
    (
        worker._worker_snapshot,
        worker._worker_snapshot_hash,
        worker._worker_snapshot_errors,
        worker._worker_events,
        worker._worker_pid,
    ) = saved_globals
    sys.path[:] = saved_path


@pytest.fixture
def blocks_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "blocks"
    directory.mkdir()
    (directory / "deep_blocks.py").write_text(_TEST_BLOCKS, encoding="utf-8")
    return directory


@pytest.fixture
def snapshot_hash(blocks_dir: Path) -> str:
    return BlockRegistry(blocks_dir).snapshot().hash


@pytest.fixture
def run(tmp_path: Path) -> RunStore:
    store = RunStore(tmp_path, new_run_id())
    store.create({})
    return store


@pytest.fixture
def store(run: RunStore) -> SharedImageStore:
    image_store = SharedImageStore(run.run_id)
    yield image_store
    image_store.close()


_ACTIVE_INIT: WorkerInit | None = None


@pytest.fixture
def worker_init(
    run: RunStore, blocks_dir: Path, snapshot_hash: str
) -> tuple[WorkerInit, queue.Queue]:
    global _ACTIVE_INIT
    events: queue.Queue = queue.Queue()
    init = WorkerInit(
        event_queue=events,
        blocks_dir=str(blocks_dir),
        run_dir=str(run.run_dir),
        block_snapshot_hash=snapshot_hash,
        log_level="DEBUG",
    )
    worker.init_worker(init, events)
    _ACTIVE_INIT = init
    return init, events


def make_task(
    run: RunStore,
    store: SharedImageStore,
    pipeline: Pipeline,
    *,
    snapshot_hash: str | None = None,
    experiment_index: int = 0,
) -> ExperimentTask:
    return ExperimentTask(
        run_id=run.run_id,
        run_dir=str(run.run_dir),
        experiment=ExperimentSpec(
            index=experiment_index,
            source_index=0,
            params={},
            seed=11,
            label=f"exp-{experiment_index}",
        ),
        pipeline=pipeline.to_dict(),
        source=store.put(Image(rgb_gradient(8))),
        second=None,
        block_snapshot_hash=(
            snapshot_hash if snapshot_hash is not None else _ACTIVE_INIT.block_snapshot_hash
        ),
    )


# --- run_experiment failure branches -------------------------------------------


class TestRunExperimentFailures:
    def test_task_hash_mismatch_fails_with_snapshot_mismatch(self, run, store, worker_init):
        _, events = worker_init
        # The worker snapshot is valid, but the task carries a different
        # run hash: the worker refuses to run stale block code.
        task = make_task(
            run,
            store,
            Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_invert"}]}),
            snapshot_hash="f" * 64,
        )

        outcome = worker.run_experiment(task)

        assert outcome.status == "failed"
        assert outcome.error_code == BLOCK_SNAPSHOT_MISMATCH
        assert outcome.results == ()
        # The started event was still published before the failure.
        kinds = [type(event).__name__ for event in drain(events)]
        assert kinds[0] == "WorkerReady"
        assert kinds[1] == "ExperimentStarted"

    def test_memory_shortage_aborts_with_memory_limit(self, run, store, worker_init, monkeypatch):
        monkeypatch.setattr(
            worker.psutil, "virtual_memory", lambda: types.SimpleNamespace(available=1)
        )
        task = make_task(
            run, store, Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_invert"}]})
        )

        outcome = worker.run_experiment(task)

        assert outcome.status == "failed"
        assert outcome.error_code == MEMORY_LIMIT
        assert "not enough available memory" in (outcome.error_message or "")
        assert "MiB estimated" in (outcome.error_message or "")
        assert outcome.results == ()
        assert outcome.elapsed_ms >= 0

    def test_seventeen_layers_fail_with_too_many_outputs(self, run, store, worker_init):
        task = make_task(
            run, store, Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_layers17"}]})
        )

        outcome = worker.run_experiment(task)

        assert outcome.status == "failed"
        assert outcome.error_code == BLOCK_TOO_MANY_OUTPUTS
        assert "too many outputs" in (outcome.error_message or "")
        assert "deep_layers17" in (outcome.error_message or "")

    def test_result_write_failure_fails_with_io_write(self, run, store, worker_init, monkeypatch):
        from pic_utils.core.errors import ExportError

        def failing_save(image, path, **kwargs):
            raise ExportError("disk full")

        monkeypatch.setattr(worker, "save_image", failing_save)
        task = make_task(
            run, store, Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_invert"}]})
        )

        outcome = worker.run_experiment(task)

        assert outcome.status == "failed"
        assert outcome.error_code == IO_WRITE
        assert "disk full" in (outcome.error_message or "")
        # Nothing was written: the results directory stays empty.
        assert not any((run.run_dir / "results").iterdir())

    def test_block_error_fails_with_block_raised(self, run, store, worker_init):
        task = make_task(
            run, store, Pipeline.from_dict({"steps": [{"id": "s1", "block": "deep_blockerror"}]})
        )

        outcome = worker.run_experiment(task)

        assert outcome.status == "failed"
        assert outcome.error_code == BLOCK_RAISED
        assert "deep_blockerror" in (outcome.error_message or "")
        assert "failed" in (outcome.error_message or "")


def drain(events: queue.Queue) -> list:
    items = []
    while True:
        try:
            items.append(events.get_nowait())
        except queue.Empty:
            return items


# --- snapshot construction edge cases -------------------------------------------


class TestSetSnapshot:
    def test_builtin_edge_cases_skip_private_and_broken_modules(self, tmp_path, monkeypatch):
        fake_root = tmp_path / "fake_builtin"
        fake_root.mkdir()
        (fake_root / "_private.py").write_text("# skipped by name\n", encoding="utf-8")
        (fake_root / "boom.py").write_text("raise ImportError('boom')\n", encoding="utf-8")
        _write_block(fake_root / "dup_one.py", "deep_dup")
        _write_block(fake_root / "dup_two.py", "deep_dup")  # duplicate name
        fake = types.ModuleType("deep_worker_builtin")
        fake.__path__ = [str(fake_root)]
        monkeypatch.setitem(sys.modules, "deep_worker_builtin", fake)
        monkeypatch.setattr(worker, "builtin_package", fake)

        worker._set_snapshot("", None)

        assert worker._worker_snapshot is not None
        names = dict(worker._worker_snapshot.defs)
        assert "deep_dup" in names  # first definition wins
        reasons = [error.reason for error in worker._worker_snapshot_errors]
        assert any("duplicate block name" in reason for reason in reasons)
        # The duplicate is reported exactly once (private/broken skipped).
        duplicates = [reason for reason in reasons if "duplicate" in reason]
        assert len(duplicates) == 1

    def test_user_folder_edge_cases(self, tmp_path, monkeypatch):
        blocks = tmp_path / "blocks"
        blocks.mkdir()
        (blocks / "_skip.py").write_text("# skipped by name\n", encoding="utf-8")
        (blocks / "broken.py").write_text("raise RuntimeError('bad module')\n", encoding="utf-8")
        _write_block(blocks / "clash_a.py", "deep_clash")
        _write_block(blocks / "clash_b.py", "deep_clash")  # duplicate name
        (blocks / "__pycache__").mkdir()
        (blocks / "__pycache__" / "p.py").write_text("# pycache: never hashed\n", encoding="utf-8")

        # One user file loads fine but cannot be hashed: the hash failure is
        # reported as an error, not a crash.
        real_hash = worker.content_hash

        def selective_hash(path):
            if Path(path).name == "broken.py":
                raise PermissionError(13, "Permission denied")
            return real_hash(path)

        monkeypatch.setattr(worker, "content_hash", selective_hash)

        worker._set_snapshot("", blocks)

        assert worker._worker_snapshot is not None
        assert "deep_clash" in dict(worker._worker_snapshot.defs)
        reasons = [error.reason for error in worker._worker_snapshot_errors]
        assert any("duplicate block name" in reason for reason in reasons)
        assert any("cannot hash user block" in reason for reason in reasons)
        # The error detail reaches the per-task mismatch message.
        assert "duplicate block name" in worker._snapshot_error_message()

    def test_expected_hash_mismatch_blocks_the_snapshot(self, tmp_path):
        blocks = tmp_path / "blocks"
        blocks.mkdir()
        _write_block(blocks / "solo.py", "deep_solo")

        worker._set_snapshot("", blocks)
        assert worker._worker_snapshot is not None
        good_hash = worker._worker_snapshot_hash

        worker._set_snapshot("0" * 64, blocks)
        assert worker._worker_snapshot is None  # mismatch refuses the snapshot
        assert worker._worker_snapshot_hash == good_hash
        assert "does not match" in worker._snapshot_error_message()
