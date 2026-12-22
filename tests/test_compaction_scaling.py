from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts import vector_index as vector_index_module
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactReference,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import (
    COMPACTION_BASE_MAX_AGE_SECONDS,
    COMPACTION_BASE_REWRITE_RATIO,
    COMPACTION_MIN_BASE_BYTES,
    MAX_SEGMENT_FANOUT,
    _compaction_budget_seconds,
    _open_segment_slice,
    _select_compaction_range,
    artifact_segment_paths,
    build_artifact_vector_index,
    current_artifact_index_path,
    schedule_artifact_compaction,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import refresh_generation
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path) -> Settings:
    memory_root = tmp_path / "vault"
    memory_root.mkdir(parents=True, exist_ok=True)
    (memory_root / "Note.md").write_text("# Note\n\nBaseline.\n", encoding="utf-8")
    state_dir = tmp_path / "state"
    return Settings(
        memory_root=memory_root,
        state_dir=state_dir,
        graph_path=state_dir / "note-graph.json",
        artifact_db=state_dir / "artifacts.sqlite",
        embedding_provider="hashed",
        embedding_model="hashed-v1",
        semantic_dimensions=64,
        reranker="none",
        reranker_model="",
        model_host="off",
    )


def _batch(batch_id: str, events: list[ArtifactEvent]) -> ParsedArtifactBatch:
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": batch_id,
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T00:00:00Z",
            "event_count": len(events),
        }
    )
    return ParsedArtifactBatch(manifest=manifest, events=events, input_sha256="a" * 64)


def _event(
    entity: str,
    external_id: str,
    text: str,
    occurred_at: str,
    *,
    parent: tuple[str, str] | None = None,
    operation: str = "upsert",
) -> ArtifactEvent:
    if operation == "delete":
        payload_dict = None
    elif operation == "redact":
        payload_dict = {"reason": "privacy"}
    else:
        payload_dict = ArtifactPayload(
            title=text if entity == "conversation" else "",
            text="" if entity == "conversation" else text,
            occurred_at=datetime.fromisoformat(occurred_at.replace("Z", "+00:00")),
        ).model_dump()
    return ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": operation,
            "external_id": external_id,
            "parent": (
                ArtifactReference(entity=parent[0], external_id=parent[1]).model_dump()
                if parent
                else None
            ),
            "source_updated_at": occurred_at,
            "payload": payload_dict,
        }
    )


def test_tiered_compaction_preserves_large_base_and_merges_deltas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch(
            "base",
            [
                _event("conversation", "c1", "Tiered Thread", "2026-01-01T00:00:00Z"),
                *(
                    _event(
                        "message",
                        f"m-{i}",
                        f"Base message number {i} with distinct content.",
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                        parent=("conversation", "c1"),
                    )
                    for i in range(60)
                ),
            ],
        )
    )
    first = build_artifact_vector_index(settings)
    base_segment = artifact_segment_paths(Path(first.snapshot))[0]
    base_bytes = base_segment.stat().st_size

    # Treat this base segment as large (simulating a multi-GiB base segment).
    monkeypatch.setattr(vector_index_module, "COMPACTION_MIN_BASE_BYTES", base_bytes)
    monkeypatch.setattr(vector_index_module, "COMPACTION_BASE_REWRITE_RATIO", 0.90)

    # Add 3 small deltas (total 4 segments) and compact.
    for idx in range(1, 4):
        store.apply_batch(
            _batch(
                f"delta-{idx}",
                [
                    _event(
                        "message",
                        f"d-{idx}",
                        f"Small delta {idx}",
                        f"2026-01-02T00:0{idx}:00Z",
                        parent=("conversation", "c1"),
                    )
                ],
            )
        )
        snap = build_artifact_vector_index(settings)

    before = artifact_segment_paths(Path(snap.snapshot))
    assert len(before) == 4
    assert before[0] == base_segment

    compacted = vector_index_module._compact_segments(settings, Path(snap.snapshot))
    # Base segment must remain untouched at index 0; deltas 1..3 collapse into 1 segment.
    assert len(compacted) == 2
    assert compacted[0] == base_segment
    assert compacted[1] != before[1]

    # Next incremental build must reuse [base_segment, compacted_delta, new_delta].
    store.apply_batch(
        _batch(
            "delta-4",
            [
                _event(
                    "message",
                    "d-4",
                    "Small delta 4",
                    "2026-01-02T00:04:00Z",
                    parent=("conversation", "c1"),
                )
            ],
        )
    )
    after = build_artifact_vector_index(settings)
    after_segments = artifact_segment_paths(Path(after.snapshot))
    assert after_segments[:2] == compacted
    assert len(after_segments) == 3

    # Logical contents must match a full rebuild exactly.
    full = build_artifact_vector_index(settings, force=True, publish_pointer=False)
    with vector_index_module._connect(Path(after.snapshot), read_only=True) as inc, \
            vector_index_module._connect(Path(full.snapshot), read_only=True) as rebuilt:
        for table in ("bursts", "representation_dependencies", "representation_coverage"):
            assert sorted(map(tuple, inc.execute(f"SELECT * FROM {table}"))) == sorted(
                map(tuple, rebuilt.execute(f"SELECT * FROM {table}"))
            )


def test_tiered_compaction_preserves_tombstones_for_deleted_base_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch(
            "base-del",
            [
                _event("conversation", "c1", "Delete Thread", "2026-01-01T00:00:00Z"),
                *(
                    _event(
                        "message",
                        f"m-{i}",
                        f"Message {i} unique token_{i}",
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                        parent=("conversation", "c1"),
                    )
                    for i in range(60)
                ),
            ],
        )
    )
    first = build_artifact_vector_index(settings)
    base_segment = artifact_segment_paths(Path(first.snapshot))[0]
    monkeypatch.setattr(vector_index_module, "COMPACTION_MIN_BASE_BYTES", base_segment.stat().st_size)
    monkeypatch.setattr(vector_index_module, "COMPACTION_BASE_REWRITE_RATIO", 0.90)

    # Delta 1: delete m-10 from base.
    store.apply_batch(
        _batch(
            "del-1",
            [
                _event(
                    "message",
                    "m-10",
                    "",
                    "2026-01-02T00:01:00Z",
                    parent=("conversation", "c1"),
                    operation="delete",
                )
            ],
        )
    )
    build_artifact_vector_index(settings)

    # Delta 2: edit m-20 from base.
    store.apply_batch(
        _batch(
            "edit-2",
            [
                _event(
                    "message",
                    "m-20",
                    "Updated message 20 replacement",
                    "2026-01-02T00:02:00Z",
                    parent=("conversation", "c1"),
                )
            ],
        )
    )
    build_artifact_vector_index(settings)

    # Delta 3: add a new message, then compact deltas while keeping base.
    store.apply_batch(
        _batch(
            "add-3",
            [
                _event(
                    "message",
                    "m-new",
                    "New message after delete",
                    "2026-01-02T00:03:00Z",
                    parent=("conversation", "c1"),
                )
            ],
        )
    )
    snap = build_artifact_vector_index(settings)
    compacted = vector_index_module._compact_segments(settings, Path(snap.snapshot))
    assert len(compacted) == 2
    assert compacted[0] == base_segment

    # Publish a new snapshot that adopts the compacted delta segment.
    store.apply_batch(
        _batch(
            "add-4",
            [
                _event(
                    "message",
                    "m-new-2",
                    "Another message",
                    "2026-01-02T00:04:00Z",
                    parent=("conversation", "c1"),
                )
            ],
        )
    )
    after = build_artifact_vector_index(settings)
    full = build_artifact_vector_index(settings, force=True, publish_pointer=False)
    with vector_index_module._connect(Path(after.snapshot), read_only=True) as inc, \
            vector_index_module._connect(Path(full.snapshot), read_only=True) as rebuilt:
        for table in ("bursts", "representation_dependencies", "representation_coverage"):
            assert sorted(map(tuple, inc.execute(f"SELECT * FROM {table}"))) == sorted(
                map(tuple, rebuilt.execute(f"SELECT * FROM {table}"))
            )
        leaked = inc.execute(
            "SELECT count(*) FROM bursts WHERE text_content LIKE '%token_10%'"
        ).fetchone()[0]
        assert leaked == 0


def test_tiered_compaction_promotes_to_full_merge_when_deltas_reach_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch(
            "base-promote",
            [
                _event("conversation", "c1", "Promote Thread", "2026-01-01T00:00:00Z"),
                *(
                    _event(
                        "message",
                        f"m-{i}",
                        f"Base message {i}",
                        f"2026-01-01T00:00:{i:02d}Z",
                        parent=("conversation", "c1"),
                    )
                    for i in range(10)
                ),
            ],
        )
    )
    first = build_artifact_vector_index(settings)
    base_segment = artifact_segment_paths(Path(first.snapshot))[0]
    monkeypatch.setattr(vector_index_module, "COMPACTION_MIN_BASE_BYTES", base_segment.stat().st_size)
    monkeypatch.setattr(vector_index_module, "COMPACTION_BASE_REWRITE_RATIO", 0.10)

    for idx in range(1, 4):
        store.apply_batch(
            _batch(
                f"grow-{idx}",
                [
                    _event(
                        "message",
                        f"g-{idx}",
                        f"Delta growth {idx}",
                        f"2026-01-02T00:0{idx}:00Z",
                        parent=("conversation", "c1"),
                    )
                ],
            )
        )
        snap = build_artifact_vector_index(settings)

    compacted = vector_index_module._compact_segments(settings, Path(snap.snapshot))
    # Deltas exceed 10% of base_segment bytes, so full compaction runs.
    assert len(compacted) == 1
    assert compacted[0] != base_segment


def test_tiered_compaction_keeps_fanout_bounded_and_protected_by_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch(
            "base-fanout",
            [
                _event("conversation", "c1", "Fanout Thread", "2026-01-01T00:00:00Z"),
                *(
                    _event(
                        "message",
                        f"m-{i}",
                            f"Base message token_{i:03d}",
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                        parent=("conversation", "c1"),
                    )
                    for i in range(60)
                ),
            ],
        )
    )
    refresh_generation(settings)
    current = current_artifact_index_path(settings)
    assert current is not None
    base_segment = artifact_segment_paths(current)[0]
    monkeypatch.setattr(vector_index_module, "COMPACTION_MIN_BASE_BYTES", base_segment.stat().st_size)
    monkeypatch.setattr(vector_index_module, "COMPACTION_BASE_REWRITE_RATIO", 0.90)

    for idx in range(1, 15):
        store.apply_batch(
            _batch(
                f"fanout-{idx}",
                [
                    _event(
                        "message",
                        f"f-{idx}",
                        f"Fanout message {idx}",
                        f"2026-01-03T00:{idx:02d}:00Z",
                        parent=("conversation", "c1"),
                    )
                ],
            )
        )
        refresh_generation(settings)
        schedule_artifact_compaction(settings, synchronous=True)
        cur = current_artifact_index_path(settings)
        assert cur is not None
        segs = artifact_segment_paths(cur)
        assert 1 <= len(segs) <= MAX_SEGMENT_FANOUT
        # Base segment is never unnecessarily rewritten during small delta syncs.
        assert segs[0] == base_segment

    # Verify redaction still scrubs active files and invalidates compaction cache.
    store.apply_batch(
        _batch(
            "redact-check",
            [
                _event(
                    "message",
                    "m-5",
                    "",
                    "2026-01-04T00:00:00Z",
                    parent=("conversation", "c1"),
                    operation="redact",
                )
            ],
        )
    )
    refresh_generation(settings)
    cur = current_artifact_index_path(settings)
    assert cur is not None
    for seg in artifact_segment_paths(cur):
        with sqlite3.connect(seg) as conn:
            assert conn.execute(
                "SELECT count(*) FROM bursts WHERE text_content LIKE '%token_005%'"
            ).fetchone()[0] == 0
    cached = json.loads((settings.state_dir / "artifact-compaction.json").read_text(encoding="utf-8"))
    assert cached.get("compacted_segment") in (None, "")


def test_interrupted_tiered_compaction_loses_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch(
            "base-crash",
            [
                _event("conversation", "c1", "Crash Thread", "2026-01-01T00:00:00Z"),
                *(
                    _event(
                        "message",
                        f"m-{i}",
                        f"Crash base {i}",
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                        parent=("conversation", "c1"),
                    )
                    for i in range(60)
                ),
            ],
        )
    )
    refresh_generation(settings)
    base_segment = artifact_segment_paths(current_artifact_index_path(settings))[0]
    monkeypatch.setattr(vector_index_module, "COMPACTION_MIN_BASE_BYTES", base_segment.stat().st_size)
    monkeypatch.setattr(vector_index_module, "COMPACTION_BASE_REWRITE_RATIO", 0.90)

    for idx in range(1, 4):
        store.apply_batch(
            _batch(
                f"crash-delta-{idx}",
                [
                    _event(
                        "message",
                        f"cd-{idx}",
                        f"Crash delta {idx}",
                        f"2026-01-02T00:0{idx}:00Z",
                        parent=("conversation", "c1"),
                    )
                ],
            )
        )
        refresh_generation(settings)

    before_snapshot = current_artifact_index_path(settings)
    assert before_snapshot is not None
    before_segments = artifact_segment_paths(before_snapshot)
    with vector_index_module._connect(before_snapshot, read_only=True) as conn:
        before_count = conn.execute("SELECT count(*) FROM bursts").fetchone()[0]

    def _interrupt(_conn: sqlite3.Connection) -> None:
        raise RuntimeError("simulated mid-merge interruption")

    monkeypatch.setattr(vector_index_module, "_create_ann_scan_index", _interrupt)
    with pytest.raises(RuntimeError, match="simulated mid-merge interruption"):
        vector_index_module._compact_segments(settings, before_snapshot)

    assert list(settings.state_dir.glob("*.partial")) == []
    assert current_artifact_index_path(settings) == before_snapshot
    assert artifact_segment_paths(before_snapshot) == before_segments
    with vector_index_module._connect(before_snapshot, read_only=True) as conn:
        assert conn.execute("SELECT count(*) FROM bursts").fetchone()[0] == before_count
    # Recall still works cleanly after interrupted merge.
    res = MemoryService(settings).recall("Crash delta 3")
    assert any("Crash delta 3" in ev.text for ev in res.evidence)


def test_real_thresholds_16mib_25pct_and_7day_base_rewrite(tmp_path: Path) -> None:
    """Test the real 16 MiB, 25% size/anchor-replacement, and 7-day base-age thresholds."""
    assert COMPACTION_MIN_BASE_BYTES == 16 * 1024 * 1024
    assert COMPACTION_BASE_REWRITE_RATIO == 0.25
    assert COMPACTION_BASE_MAX_AGE_SECONDS == 7 * 24 * 60 * 60

    def _make_seg(name: str, size_bytes: int, anchors: list[str], updated: list[str], built_at: float) -> Path:
        path = tmp_path / name
        with sqlite3.connect(path) as conn:
            vector_index_module._create_schema(conn)
            conn.executemany(
                "INSERT INTO representation_coverage(artifact_uri, parent_artifact_id, state, reason, segment_count, missing_absolute_time) "
                "VALUES (?, 'p', 'indexed', '', 1, 0)",
                ((uri,) for uri in anchors),
            )
            conn.executemany("INSERT INTO updated_anchors VALUES (?)", ((uri,) for uri in updated))
            conn.execute(
                "INSERT INTO metadata(key, value) VALUES ('built_at', ?)",
                (datetime.fromtimestamp(built_at, timezone.utc).isoformat(),),
            )
            conn.commit()
        cur_size = path.stat().st_size
        if size_bytes > cur_size:
            with path.open("ab") as fh:
                fh.truncate(size_bytes)
        os.utime(path, (built_at, built_at))
        return path

    now = 1_800_000_000.0
    base_anchors = [f"art://{i}" for i in range(100)]

    # Under 16 MiB base -> always full compaction [0, 4).
    small_base = _make_seg("artifact-segment-small.sqlite", 16 * 1024 * 1024 - 4096, base_anchors, base_anchors, now)
    d1 = _make_seg("artifact-segment-d1.sqlite", 64 * 1024, [], [], now)
    d2 = _make_seg("artifact-segment-d2.sqlite", 64 * 1024, [], [], now)
    d3 = _make_seg("artifact-segment-d3.sqlite", 64 * 1024, [], [], now)
    assert _select_compaction_range([small_base, d1, d2, d3], now=now) == (0, 4)

    # Exactly 16 MiB base with <25% tail bytes and 0 replaced anchors -> tail-only [1, 4).
    big_base = _make_seg("artifact-segment-big.sqlite", 16 * 1024 * 1024, base_anchors, base_anchors, now)
    assert _select_compaction_range([big_base, d1, d2, d3], now=now) == (1, 4)

    # Tail reaches 25% of base bytes (4 MiB) -> full merge [0, 4).
    d_big = _make_seg("artifact-segment-dbig.sqlite", 4 * 1024 * 1024, [], [], now)
    assert _select_compaction_range([big_base, d1, d2, d_big], now=now) == (0, 4)

    # 24 replaced anchors (<25%) and fresh base -> tail-only [1, 4).
    d_rep24 = _make_seg("artifact-segment-rep24.sqlite", 64 * 1024, [], base_anchors[:24], now)
    assert _select_compaction_range([big_base, d1, d2, d_rep24], now=now) == (1, 4)

    # 25 replaced anchors (==25% of base) -> full merge [0, 4).
    d_rep25 = _make_seg("artifact-segment-rep25.sqlite", 64 * 1024, [], base_anchors[:25], now)
    assert _select_compaction_range([big_base, d1, d2, d_rep25], now=now) == (0, 4)

    # 1 replaced anchor with base >= 7 days old -> full merge [0, 4); 0 replaced -> stays tail-only [1, 4).
    d_rep1 = _make_seg("artifact-segment-rep1.sqlite", 64 * 1024, [], base_anchors[:1], now)
    week_later = now + COMPACTION_BASE_MAX_AGE_SECONDS
    assert _select_compaction_range([big_base, d1, d2, d3], now=week_later) == (1, 4)
    assert _select_compaction_range([big_base, d1, d2, d_rep1], now=now + COMPACTION_BASE_MAX_AGE_SECONDS - 1) == (1, 4)
    assert _select_compaction_range([big_base, d1, d2, d_rep1], now=week_later) == (0, 4)

    # Negative age (clock jumped back or segment built with future clock) counts as old.
    assert _select_compaction_range([big_base, d1, d2, d_rep1], now=now - 3600) == (0, 4)

    # Item 1: age rule applies to middle segments too, merging from the first old segment with replaced rows.
    mid_anchors = ["art://mid-0", "art://mid-1"]
    mid_old = _make_seg("artifact-segment-mid-old.sqlite", 2 * 1024 * 1024, mid_anchors, mid_anchors, now - COMPACTION_BASE_MAX_AGE_SECONDS - 60)
    d_mid_del = _make_seg("artifact-segment-mid-del.sqlite", 64 * 1024, [], ["art://mid-0"], now)
    assert _select_compaction_range([big_base, mid_old, d1, d_mid_del], now=now) == (1, 4)

    # S5: built_at metadata is honored even if file mtime is newer (e.g. copied file / future mtime).
    os.utime(big_base, (week_later - 60, week_later - 60))
    assert _select_compaction_range([big_base, d1, d2, d_rep1], now=week_later) == (0, 4)
    os.utime(big_base, (now, now))


def test_compacted_segment_writes_built_at_metadata(tmp_path: Path) -> None:
    """S5: a merged segment must persist metadata.built_at for age-based compaction."""
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch("b0", [_event("conversation", "c1", "BuiltAt", "2026-01-01T00:00:00Z")])
    )
    snap = build_artifact_vector_index(settings)
    compacted = vector_index_module._compact_segments(settings, Path(snap.snapshot))
    with sqlite3.connect(compacted[0]) as conn:
        row = conn.execute("SELECT value FROM metadata WHERE key = 'built_at'").fetchone()
    assert row is not None and row[0]
    assert datetime.fromisoformat(str(row[0])).tzinfo is not None


def test_open_segment_slice_uses_uri_memory_and_lock_wait_covers_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M1: verify _open_segment_slice connects to file::memory: with uri=True.
    connect_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    real_connect = sqlite3.connect

    def _spy_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        connect_calls.append((args, dict(kwargs)))
        return real_connect(*args, **kwargs)

    seg = tmp_path / "artifact-segment-uri.sqlite"
    with real_connect(seg) as conn:
        vector_index_module._create_schema(conn)
        conn.commit()

    monkeypatch.setattr(vector_index_module.sqlite3, "connect", _spy_connect)
    with _open_segment_slice([seg]) as conn:
        assert conn.execute("SELECT count(*) FROM bursts").fetchone()[0] == 0
    assert connect_calls
    args, kwargs = connect_calls[0]
    assert args[0] == "file::memory:"
    assert kwargs.get("uri") is True

    # S4: verify merge lock timeout is at least the merge budget for multi-GiB inputs.
    recorded_timeouts: list[float] = []
    real_file_lock = vector_index_module.file_lock

    def _spy_lock(path: Path, timeout_seconds: float):
        if path.name == "artifact-compaction.lock":
            recorded_timeouts.append(timeout_seconds)
        return real_file_lock(path, timeout_seconds)

    settings = _settings(tmp_path / "lock_case")
    store = ArtifactStore(settings)
    store.apply_batch(
        _batch("b0", [_event("conversation", "c1", "Lock", "2026-01-01T00:00:00Z")])
    )
    snap = build_artifact_vector_index(settings)
    giant_bytes = 2 * 1024 * 1024 * 1024
    expected_budget = _compaction_budget_seconds(giant_bytes)
    assert expected_budget > 120.0

    class _FakeStat:
        st_size = giant_bytes
        st_mtime = time.time()

    real_paths = artifact_segment_paths(Path(snap.snapshot))
    fake_seg = type("FakeSeg", (), {"stat": lambda self: _FakeStat(), "name": real_paths[0].name})()
    calls = {"n": 0}

    def _fake_segment_paths(_p: Path):
        calls["n"] += 1
        return [fake_seg] if calls["n"] == 1 else real_paths

    monkeypatch.setattr(vector_index_module, "artifact_segment_paths", _fake_segment_paths)
    monkeypatch.setattr(vector_index_module, "file_lock", _spy_lock)
    vector_index_module._compact_segments(settings, Path(snap.snapshot))
    assert recorded_timeouts and recorded_timeouts[0] >= expected_budget
