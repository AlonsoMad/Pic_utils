"""Deep behavior tests for the preview backend (preview.py).

Covers the source/snapshot caches, the block-collection algorithm, the
server loop, and the client's process-lifecycle branches.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import sys
import threading
import types
from pathlib import Path

import pytest
from fixtures import rgb_gradient

from pic_utils.core.image import Image
from pic_utils.io.saver import save_image
from pic_utils.runner import preview
from pic_utils.runner.preview import (
    PreviewClient,
    PreviewRequest,
    PreviewResponse,
    serve_request,
)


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


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    path = tmp_path / "source.png"
    save_image(Image(rgb_gradient(8)), path)
    return path


def _request(source: Path, generation: int = 1) -> PreviewRequest:
    return PreviewRequest(
        generation=generation,
        pipeline={"steps": []},
        snapshot_dir=None,
        source_path=str(source),
        second_path=None,
        proxy_long_side=32,
        seed=3,
    )


# --- caches -------------------------------------------------------------------


class TestLoadCached:
    def test_second_call_hits_the_cache_without_loading(self, source_file, monkeypatch):
        cache: dict[str, tuple[float, Image]] = {}
        loads: list[str] = []
        real_load = preview.load_image

        def counting_load(path: str) -> Image:
            loads.append(path)
            return real_load(path)

        first = preview._load_cached(str(source_file), cache, 32)

        monkeypatch.setattr(preview, "load_image", counting_load)
        second = preview._load_cached(str(source_file), cache, 32)
        assert second is first  # cache hit: no reload, same object
        assert loads == []  # load_image was never called again

    def test_mtime_change_invalidates_the_cache(self, source_file, monkeypatch):
        import os

        cache: dict[str, tuple[float, Image]] = {}
        loads: list[str] = []
        real_load = preview.load_image

        def counting_load(path: str) -> Image:
            loads.append(path)
            return real_load(path)

        monkeypatch.setattr(preview, "load_image", counting_load)
        first = preview._load_cached(str(source_file), cache, 32)
        assert preview._load_cached(str(source_file), cache, 32) is first
        assert len(loads) == 1

        stat = source_file.stat()
        os.utime(source_file, (stat.st_atime, stat.st_mtime + 10))
        second = preview._load_cached(str(source_file), cache, 32)
        assert second is not first
        assert len(loads) == 2
        assert second.width == first.width


class TestProxyImage:
    def test_small_image_is_returned_unchanged(self):
        small = Image(rgb_gradient(8))
        assert preview._proxy_image(small, 16) is small  # never upscaled

    def test_large_image_is_downscaled_on_the_long_side(self):
        big = Image(rgb_gradient(64))
        proxy = preview._proxy_image(big, 32)
        assert (proxy.width, proxy.height) == (32, 32)


# --- snapshot building -----------------------------------------------------------


class TestSnapshotFor:
    @pytest.fixture(autouse=True)
    def no_bytecode_writes(self, monkeypatch):
        # Prevent __pycache__ creation from changing the folder's mtime
        # between the two calls below.
        monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def test_snapshot_is_cached_by_folder_mtime(self, tmp_path):
        folder = tmp_path / "blocks"
        (folder / "__pycache__").mkdir(parents=True)
        (folder / "__pycache__" / "junk.py").write_text("# not a block", encoding="utf-8")
        _write_block(folder / "deep_user_block.py", "deep_user_block")

        first = preview._snapshot_for(str(folder))
        assert "deep_user_block" in first.defs
        assert first.hash

        # Same folder mtime: the cached snapshot object is returned.
        assert preview._snapshot_for(str(folder)) is first

        # A later folder mtime rebuilds the same content hash.
        import os

        stat = folder.stat()
        os.utime(folder, (stat.st_atime, stat.st_mtime + 10))
        rebuilt = preview._snapshot_for(str(folder))
        assert rebuilt is not first
        assert rebuilt.hash == first.hash
        assert "deep_user_block" in rebuilt.defs

    def test_builtin_snapshot_used_when_dir_is_none(self):
        snapshot = preview._snapshot_for(None)
        assert snapshot.defs  # built-in blocks are always present
        assert "segment" in snapshot.defs  # a real built-in block


class TestCollectDefinitions:
    def test_skips_private_broken_and_uncollectable_modules(self, tmp_path, monkeypatch):
        import pic_utils.blocks

        # A fake builtin package with a private module, a broken module,
        # and one good module.
        fake_root = tmp_path / "fake_builtin"
        fake_root.mkdir()
        (fake_root / "_private.py").write_text("# private: skipped by name\n", encoding="utf-8")
        (fake_root / "boom.py").write_text("raise ImportError('boom')\n", encoding="utf-8")
        _write_block(fake_root / "fakeblock.py", "deep_fake_block")
        fake = types.ModuleType("deep_fake_builtin")
        fake.__path__ = [str(fake_root)]
        monkeypatch.setitem(sys.modules, "deep_fake_builtin", fake)
        monkeypatch.setattr(pic_utils.blocks, "builtin", fake)

        # A user folder with the same edge cases.
        folder = tmp_path / "blocks"
        (folder / "__pycache__").mkdir(parents=True)
        (folder / "__pycache__" / "p.py").write_text("# pycache: skipped\n", encoding="utf-8")
        (folder / "_skip.py").write_text("# private: skipped by name\n", encoding="utf-8")
        (folder / "bad_user.py").write_text(
            "raise RuntimeError('bad user block')\n", encoding="utf-8"
        )
        _write_block(folder / "deep_user_block.py", "deep_user_block")

        definitions, errors = preview._collect_definitions(folder)

        assert "deep_fake_block" in definitions
        assert "deep_user_block" in definitions
        assert all(not name.startswith("_") for name in definitions)
        assert errors == []


# --- server process --------------------------------------------------------------


class TestServeLoop:
    def test_serves_requests_then_stops(self, source_file):
        # The server loop is queue-driven, so it runs in-process on a
        # daemon thread: same contract, no spawn overhead.
        request_queue: queue.Queue = queue.Queue()
        response_queue: queue.Queue = queue.Queue()
        ready = threading.Event()
        server = threading.Thread(
            target=preview._serve, args=(request_queue, response_queue, ready), daemon=True
        )
        server.start()
        assert ready.wait(timeout=5), "server did not become ready"

        request_queue.put(_request(source_file, generation=7))
        response: PreviewResponse = response_queue.get(timeout=30)
        assert response.generation == 7
        assert response.error is None
        assert response.png_bytes is not None
        assert response.png_bytes.startswith(b"\x89PNG")

        # The stop sentinel ends the loop.
        request_queue.put(preview._STOP)
        server.join(timeout=5)
        assert not server.is_alive()


# --- client ---------------------------------------------------------------------


class _Collector:
    """Thread-safe response collector for PreviewClient callbacks."""

    def __init__(self) -> None:
        self.responses: list[PreviewResponse] = []
        self.arrived = threading.Event()

    def __call__(self, response: PreviewResponse) -> None:
        self.responses.append(response)
        self.arrived.set()

    def wait(self, timeout: float = 30.0) -> bool:
        return self.arrived.wait(timeout)


class TestPreviewClient:
    def test_submit_without_start_spawns_the_process(self, source_file):
        collector = _Collector()
        client = PreviewClient(collector)
        try:
            client.submit(_request(source_file, generation=1))  # no start(): spawns
            assert collector.wait(), "no response arrived"
            assert collector.responses[0].error is None
            assert client._process is not None and client._process.is_alive()
        finally:
            client.shutdown()
        assert client._process is None

    def test_submit_restarts_a_dead_process(self, source_file):
        collector = _Collector()
        client = PreviewClient(collector)
        try:
            client.start()
            assert client._process is not None
            dead_pid = client._process.pid
            client._process.kill()
            client._process.join(timeout=5)
            assert not client._process.is_alive()

            client.submit(_request(source_file, generation=2))
            assert collector.wait(), "no response after restart"
            response = collector.responses[0]
            assert response.generation == 2
            assert response.error is None
            assert client._process is not None
            assert client._process.pid != dead_pid  # a fresh process
        finally:
            client.shutdown()

    def test_submit_after_shutdown_is_ignored(self, source_file):
        collector = _Collector()
        client = PreviewClient(collector)
        client.start()
        client.shutdown()
        assert client._closed

        client.submit(_request(source_file))
        assert client._request_queue is None  # nothing was queued
        assert not collector.wait(timeout=1.0)  # and no response can arrive

    def test_restart_after_shutdown_does_nothing(self):
        collector = _Collector()
        client = PreviewClient(collector)
        client.start()
        client.shutdown()

        client.restart()
        assert client._process is None  # no process was spawned

    def test_restart_replaces_a_live_process(self, source_file):
        collector = _Collector()
        client = PreviewClient(collector)
        try:
            client.start()
            assert client._process is not None
            first_pid = client._process.pid

            client.restart()
            assert client._process is not None
            assert client._process.pid != first_pid

            client.submit(_request(source_file, generation=5))
            assert collector.wait(), "no response from the restarted process"
            assert collector.responses[-1].generation == 5
        finally:
            client.shutdown()

    def test_shutdown_joins_the_reader_thread(self) -> None:
        client = PreviewClient(lambda response: None)
        client.start()
        reader = client._reader
        assert reader is not None and reader.is_alive()
        client.shutdown()
        assert not reader.is_alive(), "reader thread still running after shutdown"
        assert client._reader is None

    def test_restart_stops_the_old_reader(self) -> None:
        client = PreviewClient(lambda response: None)
        try:
            client.start()
            old_reader = client._reader
            assert old_reader is not None
            client.restart()
            assert not old_reader.is_alive(), "old reader still running after restart"
            new_reader = client._reader
            assert new_reader is not None and new_reader is not old_reader
            assert new_reader.is_alive()
        finally:
            client.shutdown()

    def test_repeated_restarts_leak_no_readers(self) -> None:
        # Track only this client's readers: other tests may abandon their
        # own clients, and those threads are not this client's business.
        client = PreviewClient(lambda response: None)
        readers: list[threading.Thread] = []
        try:
            client.start()
            readers.append(client._reader)
            for _ in range(3):
                client.restart()
                readers.append(client._reader)
            assert all(reader is not None for reader in readers)
            assert all(not reader.is_alive() for reader in readers[:-1]), (
                "superseded readers still running after restart"
            )
            assert readers[-1].is_alive()
        finally:
            client.shutdown()
        assert all(not reader.is_alive() for reader in readers), (
            "reader threads still alive after shutdown"
        )


# serve_request itself is covered by the tests above end to end; assert the
# response contract once more on the direct call for the generation field.
def test_serve_request_preserves_generation(source_file):
    response = serve_request(_request(source_file, generation=42))
    assert response.generation == 42
    assert response.error is None


def test_serve_request_reports_errors_in_the_response(tmp_path):
    response = serve_request(_request(tmp_path / "missing.png"))
    assert response.png_bytes is None
    assert response.error is not None
    assert "FileNotFoundError" in response.error
    assert response.layers == 0
    assert response.elapsed_ms >= 0


def test_shutdown_kills_an_unresponsive_process():
    # A process that ignores the stop sentinel is killed after the join
    # timeout instead of blocking shutdown.
    import time

    context = mp.get_context("spawn")
    client = PreviewClient(lambda response: None)
    client._request_queue = context.Queue()
    client._process = context.Process(target=time.sleep, args=(60,), daemon=True)
    client._process.start()

    try:
        client._shutdown_process()
        assert client._process is None
        assert client._request_queue is None
    finally:
        if client._process is not None and client._process.is_alive():
            client._process.kill()
            client._process.join(timeout=5)
