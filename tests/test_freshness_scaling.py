from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.freshness import (
    RECONCILIATION_INTERVAL_SECONDS,
    _MAX_FRESHNESS_MARKERS,
    _marker_path,
    markdown_freshness,
    publish_markdown_freshness,
    reconcile_markdown,
)
from ai_memory_mcp.index import MemoryIndex, current_index_path
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService


def _write_note(vault: Path, rel: str, memory_id: str, title: str, body: str) -> Path:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\n"
        f"schema_version: 2\n"
        f"memory_id: {memory_id}\n"
        f"title: {title}\n"
        f"domain: work\n"
        f"record_type: note\n"
        f"status: active\n"
        f"---\n\n{body}\n",
        encoding="utf-8",
    )
    return path


def _make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        graph_path=state / "graph.json",
        state_dir=state,
        artifact_db=state / "artifacts.sqlite",
        retrieval_sources=(),
        embedding_provider="hashed",
    )
    migrate_artifact_db(settings)
    return settings


def _worker_reconcile(
    vault_str: str,
    state_str: str,
    ready_dir_str: str,
    barrier_path_str: str,
    worker_idx: int,
    out_q: mp.Queue,
) -> None:
    settings = Settings(
        memory_root=Path(vault_str),
        graph_path=Path(state_str) / "graph.json",
        state_dir=Path(state_str),
        artifact_db=Path(state_str) / "artifacts.sqlite",
        retrieval_sources=(),
        embedding_provider="hashed",
    )
    scans = 0
    orig_stale = MemoryIndex.canonical_stale

    def counted_stale(self):
        nonlocal scans
        scans += 1
        return orig_stale(self)

    MemoryIndex.canonical_stale = counted_stale
    # Wait until the parent releases all workers together.
    (Path(ready_dir_str) / f"ready-{worker_idx}").write_text("1", encoding="utf-8")
    barrier = Path(barrier_path_str)
    while not barrier.exists():
        time.sleep(0.01)
    state = reconcile_markdown(settings, min_interval=RECONCILIATION_INTERVAL_SECONDS)
    out_q.put({"scans": scans, "stale": None if state is None else state["stale"]})


def test_shared_reconciliation_coalesces_across_eight_processes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(settings.memory_root, "Notes/one.md", "mem-one", "One", "Alpha note.")
    service = MemoryService(settings)
    assert service.sync().ok is True
    # Remove the marker written by sync so all 8 processes race on a cold marker.
    for marker in settings.state_dir.glob("markdown-freshness*.json"):
        marker.unlink()

    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    barrier = tmp_path / "go"
    q: mp.Queue = mp.Queue()
    procs = [
        mp.Process(
            target=_worker_reconcile,
            args=(str(settings.memory_root), str(settings.state_dir), str(ready_dir), str(barrier), idx, q),
        )
        for idx in range(8)
    ]
    for p in procs:
        p.start()
    deadline = time.monotonic() + 10.0
    while len(list(ready_dir.iterdir())) < 8 and time.monotonic() < deadline:
        time.sleep(0.005)
    barrier.write_text("go", encoding="utf-8")
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0

    results = [q.get() for _ in range(8)]
    assert all(r["stale"] is False for r in results)
    assert sum(r["scans"] for r in results) == 1


def test_marker_config_hash_invalidates_across_sources_and_hidden_paths(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    note = _write_note(settings.memory_root, "Notes/live.md", "mem-live", "Live", "Original text.")
    ro_root = tmp_path / "ro"
    _write_note(ro_root, "p.md", "mem-ro", "RO", "Extra source.")
    assert MemoryService(settings).sync().ok is True
    snapshot = current_index_path(settings, any_schema=True)
    assert snapshot is not None

    # Publish fresh marker for A, then verify B (extra source) and C (different hidden_paths) reject it.
    marker_a = reconcile_markdown(settings, min_interval=RECONCILIATION_INTERVAL_SECONDS)
    assert marker_a is not None and marker_a["stale"] is False
    settings_b = replace(settings, retrieval_sources=(MemorySource("ro", ro_root),))
    assert markdown_freshness(settings_b, snapshot) is None
    marker_b = reconcile_markdown(settings_b, min_interval=RECONCILIATION_INTERVAL_SECONDS)
    assert marker_b is not None and marker_b["stale"] is True

    # Item 2: publishing for B must not overwrite A's hashed marker (no flicker across configs).
    assert markdown_freshness(settings, snapshot) is not None
    assert markdown_freshness(settings, snapshot)["stale"] is False
    assert _marker_path(settings) != _marker_path(settings_b)

    # Old legacy markdown-freshness.json written by an older version must not break A's marker.
    (settings.state_dir / "markdown-freshness.json").write_text('{"snapshot":"old","stale":true,"checked_at":0}', encoding="utf-8")
    assert markdown_freshness(settings, snapshot)["stale"] is False

    settings_c = replace(settings_b, hidden_paths=(ro_root / "p.md",))
    assert markdown_freshness(settings_c, snapshot) is None

    # Item 2: hashed marker files are pruned to a bounded cap and recognized as known state files.
    from ai_memory_mcp.generation import _is_known_non_derived_state_entry
    assert _is_known_non_derived_state_entry(_marker_path(settings)) is True
    for idx in range(_MAX_FRESHNESS_MARKERS + 5):
        extra = settings.state_dir / f"markdown-freshness-{idx:016x}.json"
        extra.write_text("{}", encoding="utf-8")
    publish_markdown_freshness(settings, snapshot, False)
    hashed_markers = [p for p in settings.state_dir.glob("markdown-freshness-*.json")]
    assert len(hashed_markers) <= _MAX_FRESHNESS_MARKERS
    assert _marker_path(settings).is_file()

    # Malformed / NaN / future markers are ignored and re-scanned.
    marker_path = _marker_path(settings)
    note.write_text(note.read_text(encoding="utf-8") + "\nExternal edit.\n", encoding="utf-8")
    for payload in (
        b"",
        b"[]",
        json.dumps({"snapshot": snapshot.name, "config_hash": marker_a["config_hash"], "stale": False, "checked_at": float("nan")}).encode(),
        json.dumps({"snapshot": snapshot.name, "config_hash": marker_a["config_hash"], "stale": False, "checked_at": time.time() + 9999}).encode(),
    ):
        marker_path.write_bytes(payload)
        assert markdown_freshness(settings, snapshot) is None
        res = reconcile_markdown(settings, min_interval=RECONCILIATION_INTERVAL_SECONDS)
        assert res is not None and res["stale"] is True


@pytest.mark.quiet
def test_memory_recall_does_not_block_on_reconciliation_or_marker_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp import freshness as freshness_mod

    settings = _make_settings(tmp_path)
    _write_note(settings.memory_root, "Notes/r.md", "mem-r", "RecallNote", "Recall target text.")
    assert MemoryService(settings).sync().ok is True

    def _fail_publish(*args, **kwargs):
        raise PermissionError("marker locked")

    monkeypatch.setattr(freshness_mod, "_publish_json", _fail_publish)
    server = create_server(settings)

    async def run() -> None:
        async with server._mcp_server.lifespan(server._mcp_server):
            started = time.monotonic()
            result = await server.call_tool("memory_recall", {"query": "Recall target text"})
            elapsed = time.monotonic() - started
            payload = result[1] if isinstance(result, tuple) else result
            assert payload["execution"] == "complete"
            assert elapsed < 2.0

    asyncio.run(run())


def test_fast_canonical_stale_matches_add_edit_delete_and_hidden_paths(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    note = _write_note(settings.memory_root, "Topics/a.md", "mem-a", "A", "First.")
    ro_root = tmp_path / "readonly"
    hidden = _write_note(ro_root, "Secret/h.md", "mem-h", "H", "Hidden.")
    visible_ro = _write_note(ro_root, "Public/p.md", "mem-p", "P", "Public.")
    settings = replace(
        settings,
        retrieval_sources=(MemorySource("ro", ro_root),),
        hidden_paths=(hidden.parent,),
    )
    service = MemoryService(settings)
    assert service.sync().ok is True
    snapshot = current_index_path(settings, any_schema=True)
    assert snapshot is not None
    idx = MemoryIndex(settings, path=snapshot)
    assert idx.canonical_stale() is False

    # Editing a hidden file does not mark the vault stale.
    hidden.write_text(hidden.read_text(encoding="utf-8") + "\nStill hidden.\n", encoding="utf-8")
    assert idx.canonical_stale() is False

    # Editing a visible read-only note marks it stale.
    visible_ro.write_text(visible_ro.read_text(encoding="utf-8") + "\nUpdated.\n", encoding="utf-8")
    assert idx.canonical_stale() is True
    assert service.sync().ok is True
    idx = MemoryIndex(settings, path=current_index_path(settings, any_schema=True))
    assert idx.canonical_stale() is False

    # Editing a visible note in place marks it stale.
    note.write_text(note.read_text(encoding="utf-8") + "\nVisible edit.\n", encoding="utf-8")
    assert idx.canonical_stale() is True
    assert service.sync().ok is True
    idx = MemoryIndex(settings, path=current_index_path(settings, any_schema=True))
    assert idx.canonical_stale() is False

    # Adding a new note marks it stale.
    extra = _write_note(settings.memory_root, "Topics/b.md", "mem-b", "B", "Second.")
    assert idx.canonical_stale() is True
    assert service.sync().ok is True
    idx = MemoryIndex(settings, path=current_index_path(settings, any_schema=True))
    assert idx.canonical_stale() is False

    # Removing a note marks it stale.
    extra.unlink()
    assert idx.canonical_stale() is True


def test_server_lifespan_detects_edit_and_handles_recall(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    note = _write_note(settings.memory_root, "Notes/srv.md", "mem-srv", "Server", "Server note.")
    assert MemoryService(settings).sync().ok is True
    server = create_server(settings)

    async def run() -> None:
        async with server._mcp_server.lifespan(server._mcp_server):
            note.write_text(note.read_text(encoding="utf-8") + "\nChanged.\n", encoding="utf-8")
            deadline = time.monotonic() + 5.0
            marker = {}
            while time.monotonic() < deadline:
                marker = json.loads(
                    _marker_path(settings).read_text(encoding="utf-8")
                )
                if marker.get("stale") is True:
                    break
                await asyncio.sleep(0.05)
            assert marker.get("stale") is True

    asyncio.run(run())


def test_server_reconcile_passes_min_interval_and_lock_timeout_falls_back_to_cached_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S5: server lifespan must pass min_interval; lock TimeoutError must reuse fresh <30s marker."""
    from ai_memory_mcp import freshness as freshness_mod
    from ai_memory_mcp import server as server_mod

    settings = _make_settings(tmp_path)
    _write_note(settings.memory_root, "Notes/t.md", "mem-t", "T", "Body.")
    assert MemoryService(settings).sync().ok is True
    snapshot = current_index_path(settings, any_schema=True)
    assert snapshot is not None

    # 1. Server lifespan passes min_interval=RECONCILIATION_INTERVAL_SECONDS to reconcile_markdown.
    seen_kwargs: list[dict] = []
    orig_reconcile = server_mod.reconcile_markdown

    def _spy_reconcile(st, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return orig_reconcile(st, **kwargs)

    monkeypatch.setattr(server_mod, "reconcile_markdown", _spy_reconcile)
    server = create_server(settings)

    async def run() -> None:
        async with server._mcp_server.lifespan(server._mcp_server):
            deadline = time.monotonic() + 3.0
            while not seen_kwargs and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

    asyncio.run(run())
    assert seen_kwargs and seen_kwargs[0].get("min_interval") == RECONCILIATION_INTERVAL_SECONDS

    # 2. On file_lock TimeoutError, reconcile_markdown returns the <30s marker without scanning.
    monkeypatch.setattr(server_mod, "reconcile_markdown", orig_reconcile)
    marker_path = _marker_path(settings)
    state = json.loads(marker_path.read_text(encoding="utf-8"))
    state["checked_at"] = time.time() - 5.0  # older than 2s min_interval, younger than 30s max_age
    marker_path.write_text(json.dumps(state), encoding="utf-8")

    def _timeout_lock(*args, **kwargs):
        raise TimeoutError("busy")

    def _forbid_scan(*args, **kwargs):
        raise AssertionError("should fall back to cached <30s marker instead of scanning")

    monkeypatch.setattr(freshness_mod, "file_lock", _timeout_lock)
    monkeypatch.setattr(freshness_mod, "_scan_and_publish", _forbid_scan)
    fallback = reconcile_markdown(settings, min_interval=RECONCILIATION_INTERVAL_SECONDS)
    assert fallback is not None and fallback["snapshot"] == snapshot.name
