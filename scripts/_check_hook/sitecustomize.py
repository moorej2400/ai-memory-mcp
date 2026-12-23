"""Hook that Python loads at the start of each process of a check run.

The runner puts this folder on PYTHONPATH, so the product code stays unchanged.
The hook does three things:

1. Only one process at a time calls the reranker model. The hook records the times.
2. The quick level reuses saved reranker scores.
3. A negative control breaks one part of the product.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import os
import sqlite3
import subprocess
import sys
import time
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from typing import Any, Callable, Iterator

import check_shared


def _append_line(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _record_stat(kind: str, value: float) -> None:
    stats_dir = os.environ.get(check_shared.STATS_DIR)
    if stats_dir:
        name = f"{os.environ[check_shared.LANE]}-{os.getpid()}.jsonl"
        _append_line(Path(stats_dir) / name, {"k": kind, "v": round(value, 6)})


@contextlib.contextmanager
def _model_lock() -> Iterator[None]:
    lock_file = os.environ.get(check_shared.LOCK_FILE)
    if not lock_file:
        yield
        return
    with open(lock_file, "a", encoding="utf-8") as handle:
        started = time.monotonic()
        fcntl.flock(handle, fcntl.LOCK_EX)  # The end of the block closes the file and frees the lock.
        _record_stat("wait", time.monotonic() - started)
        yield


def _one_at_a_time(predict: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(predict)
    def locked_predict(*args: Any, **kwargs: Any) -> Any:
        with _model_lock():
            started = time.monotonic()
            try:
                return predict(*args, **kwargs)
            finally:
                _record_stat("model", time.monotonic() - started)

    return locked_predict


@functools.cache
def _score_database() -> sqlite3.Connection:
    path = Path(os.environ[check_shared.CACHE_DB])
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("PRAGMA synchronous=NORMAL")
    database.execute("CREATE TABLE IF NOT EXISTS scores (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    return database


def _patch_reranker(module: Any) -> None:
    reranker_class = module.CrossEncoderReranker
    if os.environ.get(check_shared.SABOTAGE) == "gte_unavailable":
        reranker_class.score = _always_raise(module.RerankerUnavailable, "gte_unavailable")
        return
    product_score = reranker_class.score

    def score_with_model(self: Any, query: str, documents: list[str]) -> list[float]:
        model = self._load()
        if "predict" not in vars(model):
            model.predict = _one_at_a_time(type(model).predict.__get__(model))
        return product_score(self, query, documents)

    def score_with_cache(self: Any, query: str, documents: list[str]) -> list[float]:
        key = check_shared.score_key(os.environ[check_shared.CACHE_FINGERPRINT], self, query, documents)
        database = _score_database()
        saved = database.execute("SELECT v FROM scores WHERE k = ?", (key,)).fetchone()
        if saved is None:
            _record_stat("cache_miss", 1)
            scores = score_with_model(self, query, documents)
            database.execute("INSERT OR REPLACE INTO scores VALUES (?, ?)", (key, json.dumps(scores)))
            return scores
        _record_stat("cache_hit", 1)
        scores = json.loads(saved[0])
        hit_log_dir = os.environ.get(check_shared.CACHE_HIT_LOG_DIR)
        if hit_log_dir:
            hit = {"key": key, "query": query, "documents": documents, "scores": scores}
            _append_line(Path(hit_log_dir) / f"hits-{os.getpid()}.jsonl", hit)
        return scores

    @functools.wraps(product_score)
    def score(self: Any, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return product_score(self, query, documents)
        cache_is_on = os.environ.get(check_shared.CACHE_DB) and os.environ.get(check_shared.CACHE_FINGERPRINT)
        return (score_with_cache if cache_is_on else score_with_model)(self, query, documents)

    reranker_class.score = score


def _always_raise(error: type[Exception], sabotage: str) -> Callable[..., Any]:
    """Return a function that fails with the marker that `check_control_reason` looks for.

    The marker is also the name of the error class: the product log keeps only that name.
    """
    marker = f"check_runner sabotage: {sabotage}"
    marked_error = type(marker, (error,), {})

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise marked_error(marker)

    return broken


def _patch_enqueue_sync(module: Any) -> None:
    if os.environ.get(check_shared.SABOTAGE) == "enqueue_sync_error":
        module.enqueue_sync = _always_raise(RuntimeError, "enqueue_sync_error")


def _patch_retrieval(module: Any) -> None:
    if os.environ.get(check_shared.SABOTAGE) == "semantic_empty":
        module.RetrievalEngine._semantic = lambda *args, **kwargs: []


_PATCHES: dict[str, Callable[[Any], None]] = {
    "ai_memory_mcp.rerank": _patch_reranker,
    "ai_memory_mcp.sync_worker": _patch_enqueue_sync,
    "ai_memory_mcp.server": _patch_enqueue_sync,
    "ai_memory_mcp.retrieval": _patch_retrieval,
}


class _PatchAfterImport:
    """Import finder that patches a product module directly after Python runs it.

    The loader stays the normal one, because `python -m` needs its `get_code`.
    """

    @staticmethod
    def find_spec(name: str, path: Any, target: Any = None) -> ModuleSpec | None:
        if name not in _PATCHES:
            return None
        spec = PathFinder.find_spec(name, path)
        if spec is not None:
            run_module = spec.loader.exec_module

            def run_and_patch(module: Any) -> None:
                run_module(module)
                _PATCHES[name](module)

            spec.loader.exec_module = run_and_patch
        return spec


def _record_processes(folder: Path) -> None:
    """Record this process, and each process directly after its start. The runner stops them all."""
    start = subprocess.Popen.__init__

    @functools.wraps(start)
    def start_and_record(self: Any, *args: Any, **kwargs: Any) -> None:
        start(self, *args, **kwargs)
        (folder / f"{self.pid}.pid").touch()

    subprocess.Popen.__init__ = start_and_record
    (folder / f"{os.getpid()}.pid").touch()


sys.meta_path.insert(0, _PatchAfterImport)
if os.environ.get(check_shared.PID_DIR):
    _record_processes(Path(os.environ[check_shared.PID_DIR]))
