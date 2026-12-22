from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import create_model

import ai_memory_mcp.artifacts.schema as schema_module
from ai_memory_mcp.ann import available as ann_available
import ai_memory_mcp.artifacts.vector_index as vector_index_module
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactReference,
    ArtifactScope,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.vector_index import (
    build_artifact_vector_index,
    current_artifact_index_path,
    search_artifact_vectors,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService


def _event(
    entity: str,
    external_id: str,
    text: str,
    occurred_at: str,
    *,
    parent: tuple[str, str] | None = None,
) -> ArtifactEvent:
    return ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": "upsert",
            "external_id": external_id,
            "parent": (
                ArtifactReference(entity=parent[0], external_id=parent[1])
                if parent
                else None
            ),
            "source_updated_at": occurred_at,
            "payload": ArtifactPayload(
                title="Example conversation" if entity == "conversation" else None,
                text=text,
                occurred_at=occurred_at,
                content_format="plain",
                author=(
                    {"id": "actor-a", "name": "Actor A"}
                    if entity == "message"
                    else None
                ),
            ),
        }
    )


def _batch(batch_id: str, events: list[ArtifactEvent]) -> ParsedArtifactBatch:
    return ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-01-02T12:00:00Z",
                "event_count": len(events),
            }
        ),
        events=events,
        input_sha256=(batch_id * 64)[:64],
    )


def _populate(settings: Settings) -> None:
    long_text = (
        "The deployment credential rotation procedure requires validation. " * 5
    )
    events = [
        _event(
            "conversation",
            "conversation-1",
            "Operations",
            "2026-01-02T10:00:00Z",
        ),
        _event(
            "message",
            "message-1",
            long_text,
            "2026-01-02T10:01:00Z",
            parent=("conversation", "conversation-1"),
        ),
        _event(
            "message",
            "message-2",
            "Thanks.",
            "2026-01-02T10:30:00Z",
            parent=("conversation", "conversation-1"),
        ),
    ]
    ArtifactStore(settings).apply_batch(_batch("vector-batch-1", events))


def test_vector_index_publishes_revisioned_snapshot(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    assert first.bursts == 2
    assert first.embedded_bursts == 2
    assert first.unchanged is False
    snapshot = Path(first.snapshot)
    assert snapshot.is_file()
    assert current_artifact_index_path(artifact_settings) == snapshot
    pointer = json.loads(
        artifact_settings.artifact_pointer_path.read_text(encoding="utf-8")
    )
    assert pointer["snapshot"] == snapshot.name
    with sqlite3.connect(snapshot) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    assert int(metadata["artifact_change_counter"]) == first.change_counter
    assert metadata["embedding_fingerprint"] == first.embedding_fingerprint

    repeated = build_artifact_vector_index(artifact_settings)
    assert repeated.snapshot == first.snapshot
    assert repeated.unchanged is True


def test_vector_search_accepts_scope_from_before_sender_filter(artifact_settings):
    _populate(artifact_settings)
    build_artifact_vector_index(artifact_settings)
    legacy_model = create_model(
        "LegacyArtifactScope",
        **{
            name: (field.annotation, field)
            for name, field in ArtifactScope.model_fields.items()
            if name != "author_name"
        },
    )
    result = search_artifact_vectors(
        artifact_settings, "deployment credential rotation", legacy_model(), 5
    )
    assert result.hits


@pytest.mark.parametrize("author_name, expected", [("Actor A", True), ("Actor B", False)])
def test_vector_search_preserves_sender_filter(artifact_settings, author_name, expected):
    _populate(artifact_settings)
    build_artifact_vector_index(artifact_settings)
    result = search_artifact_vectors(
        artifact_settings, "deployment credential rotation",
        ArtifactScope(author_name=author_name), 5,
    )
    assert bool(result.hits) is expected


def test_vector_candidate_scans_use_compact_index_for_each_scope(artifact_settings):
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    receipt = ArtifactStore(artifact_settings).apply_batch(_batch("compact-scan-delta", [
        _event("message", "message-1", "Updated validation instructions.",
               "2026-01-02T10:02:00Z", parent=("conversation", "conversation-1")),
    ]))
    assert receipt.accepted == 1
    second = build_artifact_vector_index(artifact_settings)
    assert not second.unchanged
    assert len(vector_index_module.artifact_segment_paths(Path(second.snapshot))) == 2
    for snapshot in (first.snapshot, second.snapshot):
        with vector_index_module._connect(Path(snapshot), read_only=True) as connection:
            table_roots = {
                (database[0], connection.execute(
                    f"SELECT rootpage FROM {database[1]}.sqlite_master WHERE name = 'bursts'"
                ).fetchone()[0])
                for database in connection.execute("PRAGMA database_list").fetchall()
                if database[1].startswith("s")
            }
            for extra, params in (
                ("", ()),
                (" AND b.source = ? AND b.entity = ?", ("chat-source", "message")),
                (" AND b.meeting_artifact_uri IS NOT NULL AND b.meeting_occurred_at >= ?", ("2026-01-01",)),
                (" AND b.parent_artifact_id = ? AND b.started_at >= ? AND b.ended_at <= ?", ("parent", "2026-01-01", "2026-12-31")),
            ):
                for projection in ("count(*)", "b.burst_id, b.ann_vector"):
                    sql = "SELECT " + projection + " FROM vector_candidates b WHERE 1 = 1" + extra
                    plan = [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + sql, params)]
                    assert any("bursts_ann_scan_idx" in step for step in plan), plan
                    bytecode = connection.execute("EXPLAIN " + sql, params).fetchall()
                    table_cursors = {row[2] for row in bytecode if row[1] == "OpenRead" and (row[4], row[3]) in table_roots}
                    # An outer coroutine scan is safe. A Column instruction on a
                    # base-table cursor proves the compact scan is not covered.
                    assert not any(row[1] == "Column" and row[2] in table_cursors for row in bytecode)
                    full_sql = "SELECT " + projection + " FROM bursts b WHERE b.vector_blob IS NOT NULL" + extra
                    assert sorted(tuple(row) for row in connection.execute(sql, params)) == sorted(
                        tuple(row) for row in connection.execute(full_sql, params)
                    )


def test_old_vector_schema_rebuilds_the_compact_index(artifact_settings):
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    with sqlite3.connect(first.snapshot) as connection:
        connection.execute("UPDATE metadata SET value = '6' WHERE key = 'schema_version'")
    second = build_artifact_vector_index(artifact_settings)
    assert not second.unchanged
    assert second.snapshot != first.snapshot
    for path in vector_index_module.artifact_segment_paths(Path(second.snapshot)):
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT name FROM sqlite_master WHERE name = 'bursts_ann_scan_idx'").fetchone()


def test_vector_index_reuses_unchanged_burst_embeddings(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.embedding import HashedProvider

    provider = HashedProvider(dimensions=artifact_settings.semantic_dimensions)
    original_embed = provider.embed
    calls: list[str] = []

    def counted_embed(text: str) -> dict[int, float]:
        calls.append(text)
        return original_embed(text)

    monkeypatch.setattr(provider, "embed", counted_embed)
    monkeypatch.setattr(
        "ai_memory_mcp.artifacts.vector_index.resolve_provider",
        lambda *_args, **_kwargs: provider,
    )
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    first_call_count = len(calls)
    assert first_call_count == first.embedded_bursts == 2

    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "vector-incremental-batch",
            [
                _event(
                    "conversation",
                    "conversation-incremental",
                    "Additional operations",
                    "2026-01-03T10:00:00Z",
                ),
                _event(
                    "message",
                    "message-incremental",
                    "A separate durable procedure needs semantic retrieval. " * 5,
                    "2026-01-03T10:01:00Z",
                    parent=("conversation", "conversation-incremental"),
                ),
            ],
        )
    )
    second = build_artifact_vector_index(artifact_settings)

    assert second.unchanged is False
    assert second.embedded_updates == 1
    assert second.reused_bursts == first.bursts
    assert len(calls) == first_call_count + 1
    with sqlite3.connect(second.snapshot) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    assert metadata["publication_mode"] == "immutable-delta"
    assert metadata["segment_fanout"] == "2"


def test_vector_index_groups_only_dirty_parents_after_the_first_build(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ai_memory_mcp.artifacts.vector_index as vector_index

    _populate(artifact_settings)
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "vector-second-parent",
            [
                _event(
                    "conversation",
                    "conversation-2",
                    "Second conversation",
                    "2026-01-02T11:00:00Z",
                ),
                _event(
                    "message",
                    "message-3",
                    "A separate semantic record exists in this conversation. " * 5,
                    "2026-01-02T11:01:00Z",
                    parent=("conversation", "conversation-2"),
                ),
            ],
        )
    )
    build_artifact_vector_index(artifact_settings)
    grouped_parents: list[set[str]] = []
    original_group = vector_index.build_representations

    def capture(records, **kwargs):
        grouped_parents.append({record.parent_artifact_id for record in records})
        return original_group(records, **kwargs)

    monkeypatch.setattr(vector_index, "build_representations", capture)
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "vector-one-parent-change",
            [
                _event(
                    "message",
                    "message-4",
                    "Only the first conversation receives this semantic update. " * 5,
                    "2026-01-02T10:31:00Z",
                    parent=("conversation", "conversation-1"),
                )
            ],
        )
    )

    build_artifact_vector_index(artifact_settings)

    assert len(grouped_parents) == 1
    assert len(grouped_parents[0]) == 1


def test_incremental_record_load_stays_below_sqlite_bind_limit(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ArtifactStore(artifact_settings)
    initial_messages = [
        _event(
            "message",
            f"initial-{index}",
            f"Initial context record {index} contains useful detail.",
            f"2026-01-02T10:00:{index:02d}Z",
            parent=("conversation", "bind-limit-parent"),
        )
        for index in range(12)
    ]
    store.apply_batch(
        _batch(
            "bind-limit-initial",
            [
                _event(
                    "conversation",
                    "bind-limit-parent",
                    "Initial conversation context.",
                    "2026-01-02T10:00:00Z",
                ),
                *initial_messages,
            ],
        )
    )
    store.apply_batch(
        _batch(
            "bind-limit-meeting-initial",
            [
                _event(
                    "meeting",
                    "bind-limit-meeting",
                    "Initial meeting title.",
                    "2026-01-02T10:00:00Z",
                ),
                *[
                    _event(
                        "transcript",
                        f"trn-initial-{index}",
                        f"Initial transcript record {index} contains useful detail.",
                        f"2026-01-02T10:00:{index:02d}Z",
                        parent=("meeting", "bind-limit-meeting"),
                    )
                    for index in range(12)
                ],
            ],
        )
    )
    published = build_artifact_vector_index(artifact_settings)
    store.apply_batch(
        _batch(
            "bind-limit-container-update",
            [
                _event(
                    "conversation",
                    "bind-limit-parent",
                    "Updated conversation context.",
                    "2026-01-02T11:00:00Z",
                ),
                _event(
                    "meeting",
                    "bind-limit-meeting",
                    "Updated meeting title.",
                    "2026-01-02T11:30:00Z",
                ),
            ],
        )
    )

    canonical_connect = vector_index_module.connect_artifact_db
    index_connect = vector_index_module._connect

    def limited_canonical(*args, **kwargs):
        connection = canonical_connect(*args, **kwargs)
        connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 8)
        return connection

    def limited_index(*args, **kwargs):
        connection = index_connect(*args, **kwargs)
        connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 8)
        return connection

    # A small limit reproduces container fan-out without a large fixture.
    # Active conversation updates do not fan out, while meeting updates fan out to all 12 transcripts.
    monkeypatch.setattr(vector_index_module, "connect_artifact_db", limited_canonical)
    monkeypatch.setattr(vector_index_module, "_connect", limited_index)
    previous = Path(published.snapshot)
    _, selected, records = vector_index_module._load_records(
        artifact_settings,
        previous_counter=published.change_counter,
        current_index=previous,
    )
    assert selected is not None
    assert len(selected) == 12
    assert len(records) == 12

    new_messages = [
        _event(
            "message",
            f"new-{index}",
            f"New context record {index} contains useful detail.",
            f"2026-01-02T12:00:{index:02d}Z",
            parent=("conversation", "bind-limit-parent"),
        )
        for index in range(12)
    ]
    store.apply_batch(_batch("bind-limit-many-changes", new_messages))
    _, selected, records = vector_index_module._load_records(
        artifact_settings,
        previous_counter=published.change_counter,
        current_index=previous,
    )
    expected_new = {
        artifact_uri(
            "message",
            artifact_id("chat-source", "workspace", "message", f"new-{index}"),
        )
        for index in range(12)
    }
    assert selected is not None
    assert expected_new <= selected
    assert len(records) >= len(expected_new)


@pytest.mark.parametrize("position_key", [None, "ordinal", "message_index"])
def test_immutable_deltas_match_full_rebuild_after_edit_append_and_delete(artifact_settings, position_key):
    store = ArtifactStore(artifact_settings)
    def message(index):
        event = _event("message", f"record-{index}", f"Context record {index} contains unique detail.",
                      f"2026-01-02T10:00:{index:02d}Z", parent=("conversation", "context-parent"))
        if position_key:
            event = event.model_copy(update={"payload": event.payload.model_copy(update={
                "source_payload": {position_key: index},
                "occurred_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
            })})
        return event
    store.apply_batch(_batch("context-initial", [
        _event("conversation", "context-parent", "Context history", "2026-01-02T10:00:00Z"),
        *(message(index) for index in range(20)),
    ]))
    first = build_artifact_vector_index(artifact_settings)
    initial_segment = vector_index_module.artifact_segment_paths(Path(first.snapshot))[0]
    initial_bytes = initial_segment.read_bytes()
    edited = message(10).model_copy(update={
        "source_updated_at": datetime(2027, 1, 1, tzinfo=timezone.utc),
        "payload": message(10).payload.model_copy(update={"text": "A corrected detail about orchard links."}),
    })
    deleted = message(9).model_copy(update={
        "operation": "delete", "payload": None,
        "source_updated_at": datetime(2027, 1, 2, tzinfo=timezone.utc),
    })
    for number, event in enumerate((edited, message(20), deleted)):
        store.apply_batch(_batch(f"context-update-{number}", [event]))
        incremental = build_artifact_vector_index(artifact_settings)
        full = build_artifact_vector_index(artifact_settings, force=True, publish_pointer=False)
        with vector_index_module._connect(Path(incremental.snapshot), read_only=True) as inc, \
                vector_index_module._connect(Path(full.snapshot), read_only=True) as rebuilt:
            for table in ("bursts", "representation_dependencies", "representation_coverage"):
                assert sorted(map(tuple, inc.execute(f"SELECT * FROM {table}"))) == sorted(
                    map(tuple, rebuilt.execute(f"SELECT * FROM {table}"))
                )
        assert initial_segment.read_bytes() == initial_bytes
        assert Path(incremental.snapshot).stat().st_size < initial_segment.stat().st_size
    segments = vector_index_module.artifact_segment_paths(Path(incremental.snapshot))
    assert len(segments) == 4
    compacted = vector_index_module._compact_segments(artifact_settings, Path(incremental.snapshot))
    assert len(compacted) == 1
    store.apply_batch(_batch("context-after-compaction", [message(21)]))
    after = build_artifact_vector_index(artifact_settings)
    assert vector_index_module.artifact_segment_paths(Path(after.snapshot))[0] == compacted[0]
    assert len(vector_index_module.artifact_segment_paths(Path(after.snapshot))) == 2
    full = build_artifact_vector_index(artifact_settings, force=True, publish_pointer=False)
    with vector_index_module._connect(Path(after.snapshot), read_only=True) as inc, \
            vector_index_module._connect(Path(full.snapshot), read_only=True) as rebuilt:
        assert sorted(map(tuple, inc.execute("SELECT * FROM bursts"))) == sorted(
            map(tuple, rebuilt.execute("SELECT * FROM bursts"))
        )


@pytest.mark.parametrize("record_count", [100, 1000])
def test_neighbor_lookup_does_not_scan_the_parent_history(artifact_settings, record_count):
    from ai_memory_mcp.artifacts.schema import connect_artifact_db
    store = ArtifactStore(artifact_settings)
    events = [_event("conversation", "bounded-parent", "Bounded history", "2026-01-01T00:00:00Z")]
    for index in range(record_count):
        event = _event("message", f"bounded-{index}", "Ordered source text.", "2026-01-01T00:00:00Z",
                       parent=("conversation", "bounded-parent"))
        events.append(event.model_copy(update={"payload": event.payload.model_copy(update={
            "source_payload": {"ordinal": index},
        })}))
    store.apply_batch(_batch("bounded-parent-batch", events))
    anchor = artifact_id("chat-source", "workspace", "message", f"bounded-{record_count - 1}")
    steps = 0
    def count():
        nonlocal steps
        steps += 1
        return 0
    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as connection:
        connection.set_progress_handler(count, 1)
        neighbors = vector_index_module._context_neighbor_ids(connection, {anchor})
    assert len(neighbors) == 2
    # Include SQLite's initial schema work. A parent scan used thousands of
    # operations even at 100 rows; indexed lookups stay below this same bound.
    assert steps < 1000


def test_vector_append_reads_only_bounded_neighbor_records(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = _event(
        "conversation",
        "conversation-large",
        "Large conversation",
        "2026-01-02T10:00:00Z",
    )
    messages = [
        _event(
            "message",
            f"message-{index:03d}",
            f"Bounded history record {index} contains reusable context.",
            f"2026-01-02T10:{index // 60:02d}:{index % 60:02d}Z",
            parent=("conversation", "conversation-large"),
        )
        for index in range(100)
    ]
    ArtifactStore(artifact_settings).apply_batch(
        _batch("large-conversation", [conversation, *messages])
    )
    build_artifact_vector_index(artifact_settings)

    observed: list[tuple[int, int | None]] = []
    original = vector_index_module.build_representations

    def capture(records, *, anchor_artifact_uris=None):
        observed.append(
            (
                len(records),
                len(anchor_artifact_uris)
                if anchor_artifact_uris is not None
                else None,
            )
        )
        return original(records, anchor_artifact_uris=anchor_artifact_uris)

    monkeypatch.setattr(vector_index_module, "build_representations", capture)
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "large-conversation-append",
            [
                _event(
                    "message",
                    "message-100",
                    "The appended violet boundary marker remains searchable.",
                    "2026-01-02T10:01:40Z",
                    parent=("conversation", "conversation-large"),
                )
            ],
        )
    )

    build_artifact_vector_index(artifact_settings)

    assert observed
    loaded_records, rebuilt_anchors = observed[0]
    assert loaded_records <= 5
    assert rebuilt_anchors is not None
    assert rebuilt_anchors <= 5


def test_interrupted_pointer_publication_keeps_previous_snapshot(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "interrupted-publication",
            [
                _event(
                    "message",
                    "message-interrupted",
                    "This update must not replace the prior pointer after failure.",
                    "2026-01-02T10:31:00Z",
                    parent=("conversation", "conversation-1"),
                )
            ],
        )
    )

    def fail_pointer(*_args, **_kwargs):
        raise OSError("synthetic pointer failure")

    monkeypatch.setattr(vector_index_module, "_publish_pointer", fail_pointer)
    with pytest.raises(OSError, match="synthetic pointer failure"):
        build_artifact_vector_index(artifact_settings)

    assert current_artifact_index_path(artifact_settings) == Path(first.snapshot)


@pytest.mark.skipif(not ann_available(), reason="NumPy ANN backend is unavailable")
def test_artifact_backend_transition_rebuilds_all_ann_signatures(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    with sqlite3.connect(first.snapshot) as connection:
        connection.execute(
            "UPDATE metadata SET value = 'exact' WHERE key = 'ann_backend'"
        )
        connection.commit()
    segment = vector_index_module.artifact_segment_paths(Path(first.snapshot))[0]
    with sqlite3.connect(segment) as connection:
        connection.execute("UPDATE bursts SET ann_vector = X''")
        connection.commit()
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "vector-backend-transition",
            [
                _event(
                    "message",
                    "message-transition",
                    "A second semantic procedure needs complete ANN coverage. " * 5,
                    "2026-01-02T10:02:00Z",
                    parent=("conversation", "conversation-1"),
                )
            ],
        )
    )

    second = build_artifact_vector_index(artifact_settings)
    with vector_index_module._connect(Path(second.snapshot), read_only=True) as connection:
        vectors = int(
            connection.execute(
                "SELECT count(*) FROM bursts WHERE vector_blob IS NOT NULL"
            ).fetchone()[0]
        )
        ann_vectors = int(
            connection.execute(
                "SELECT count(*) FROM bursts WHERE vector_blob IS NOT NULL "
                "AND length(ann_vector) > 0"
            ).fetchone()[0]
        )
    assert ann_vectors == vectors


def test_vector_index_rejects_a_network_filesystem_snapshot(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate(artifact_settings)
    state_root = artifact_settings.state_dir.resolve()
    monkeypatch.setattr(
        schema_module,
        "_network_filesystem_type",
        lambda path: "nfs" if path.is_relative_to(state_root) else None,
    )

    with pytest.raises(ValueError, match="network filesystem"):
        build_artifact_vector_index(artifact_settings)


def test_force_build_preserves_previous_snapshot(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    second = build_artifact_vector_index(artifact_settings, force=True)
    assert second.snapshot != first.snapshot
    assert Path(first.snapshot).is_file()
    assert Path(second.snapshot).is_file()


def test_pointer_publication_retries_a_transient_file_lock(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_settings.state_dir.mkdir(parents=True)
    snapshot = artifact_settings.state_dir / "artifact-index-test.sqlite"
    snapshot.touch()
    real_replace = vector_index_module.os.replace
    attempts = 0

    def replace_after_transient_lock(source: Path, destination: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("Synthetic transient pointer lock.")
        real_replace(source, destination)

    monkeypatch.setattr(vector_index_module.os, "replace", replace_after_transient_lock)
    monkeypatch.setattr(vector_index_module.time, "sleep", lambda _seconds: None)

    vector_index_module._publish_pointer(artifact_settings, snapshot)

    assert attempts == 2
    assert artifact_settings.artifact_pointer_path.is_file()


def test_failed_vector_build_leaves_no_final_looking_snapshot(
    artifact_settings: Settings,
    monkeypatch,
) -> None:
    _populate(artifact_settings)

    def fail_insert(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Synthetic vector build failure.")

    monkeypatch.setattr(
        "ai_memory_mcp.artifacts.vector_index._insert_burst",
        fail_insert,
    )
    with pytest.raises(RuntimeError, match="Synthetic vector build failure"):
        build_artifact_vector_index(artifact_settings)

    assert list(artifact_settings.state_dir.glob("artifact-index-*.sqlite")) == []
    assert current_artifact_index_path(artifact_settings) is None


def test_vector_query_is_scoped_and_detects_staleness(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    build_artifact_vector_index(artifact_settings)
    result = search_artifact_vectors(
        artifact_settings,
        "credential validation procedure",
        ArtifactScope(source="chat-source", entities=("message",)),
        limit=10,
    )
    assert result.stale is False
    assert result.hits
    assert result.hits[0].evidence_class == "burst"

    newer = _event(
        "message",
        "message-3",
        "A later message.",
        "2026-01-02T10:40:00Z",
        parent=("conversation", "conversation-1"),
    )
    ArtifactStore(artifact_settings).apply_batch(
        _batch("vector-batch-2", [newer])
    )
    stale = search_artifact_vectors(
        artifact_settings,
        "credential validation procedure",
        ArtifactScope(),
        limit=10,
    )
    assert stale.stale is True
    assert stale.hits == []

    recalled = MemoryService(artifact_settings).recall(
        '"The deployment credential rotation procedure requires validation."',
        source_label="chat-source",
    )
    assert recalled.evidence[0].evidence_class == "raw"
    assert any("semantic index is stale" in value for value in recalled.warnings)


def test_vector_query_does_not_return_a_burst_across_date_boundaries(
    artifact_settings: Settings,
) -> None:
    long_text = "The bounded retrieval procedure uses exact evidence. " * 5
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "vector-date-boundary",
            [
                _event(
                    "conversation",
                    "conversation-date-boundary",
                    "Operations",
                    "2026-01-02T09:55:00Z",
                ),
                _event(
                    "message",
                    "message-date-first",
                    long_text,
                    "2026-01-02T10:00:00Z",
                    parent=("conversation", "conversation-date-boundary"),
                ),
                _event(
                    "message",
                    "message-date-second",
                    long_text,
                    "2026-01-02T10:05:00Z",
                    parent=("conversation", "conversation-date-boundary"),
                ),
            ],
        )
    )
    build_artifact_vector_index(artifact_settings)
    before_end = search_artifact_vectors(
        artifact_settings,
        "bounded retrieval exact evidence",
        ArtifactScope(
            source="chat-source",
            entities=("message",),
            date_to=datetime(2026, 1, 2, 10, 2, tzinfo=timezone.utc),
        ),
        limit=10,
    )
    after_start = search_artifact_vectors(
        artifact_settings,
        "bounded retrieval exact evidence",
        ArtifactScope(
            source="chat-source",
            entities=("message",),
            date_from=datetime(2026, 1, 2, 10, 2, tzinfo=timezone.utc),
        ),
        limit=10,
    )
    fully_contained = search_artifact_vectors(
        artifact_settings,
        "bounded retrieval exact evidence",
        ArtifactScope(
            source="chat-source",
            entities=("message",),
            date_from=datetime(2026, 1, 2, 9, 59, tzinfo=timezone.utc),
            date_to=datetime(2026, 1, 2, 10, 6, tzinfo=timezone.utc),
        ),
        limit=10,
    )

    assert before_end.hits
    assert after_start.hits
    assert fully_contained.hits


def test_burst_semantic_hit_has_the_raw_warning(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    build_artifact_vector_index(artifact_settings)
    response = MemoryService(artifact_settings).recall(
        "How should deployment access be checked?",
        source_label="chat-source",
    )
    assert response.evidence
    assert response.evidence[0].evidence_class in {"raw", "burst"}
    assert any("Raw artifact" in warning for warning in response.warnings)


def test_short_message_with_an_attachment_child_is_embedded(
    artifact_settings: Settings,
) -> None:
    events = [
        _event(
            "conversation",
            "conversation-attachment",
            "Attachment discussion",
            "2026-01-02T10:00:00Z",
        ),
        _event(
            "message",
            "message-attachment",
            "See file.",
            "2026-01-02T10:01:00Z",
            parent=("conversation", "conversation-attachment"),
        ),
        _event(
            "attachment",
            "attachment-1",
            "example.txt",
            "2026-01-02T10:01:00Z",
            parent=("message", "message-attachment"),
        ),
    ]
    ArtifactStore(artifact_settings).apply_batch(
        _batch("attachment-vector-batch", events)
    )
    result = build_artifact_vector_index(artifact_settings)
    assert result.bursts == 1
    assert result.embedded_bursts == 1


def test_sync_preserves_an_exact_external_id_raw_match(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "exact-id-vector-batch",
            [
                _event(
                    "conversation",
                    "conversation-exact",
                    "Operations",
                    "2026-01-02T10:00:00Z",
                ),
                _event(
                    "message",
                    "deployment-credential",
                    (
                        "The deployment credential requires a neutral review. "
                        * 5
                    ),
                    "2026-01-02T10:01:00Z",
                    parent=("conversation", "conversation-exact"),
                ),
            ],
        )
    )
    service = MemoryService(artifact_settings)
    before = service.recall(
        "deployment-credential",
        source_label="chat-source",
    )
    assert before.evidence[0].evidence_class == "raw"

    sync = service.sync()
    assert sync.artifact_index is not None
    after = service.recall(
        "deployment-credential",
        source_label="chat-source",
    )
    assert after.evidence[0].evidence_class == "raw"
    assert after.evidence[0].reasons == ["exact identifier"]


def test_timestamp_free_cue_is_indexed_by_source_order(
    artifact_settings: Settings,
) -> None:
    conversation = _event(
        "meeting", "meeting-order", "Order review", "2026-01-02T10:00:00Z"
    )
    transcript = _event(
        "transcript",
        "transcript-order",
        "",
        "2026-01-02T10:00:00Z",
        parent=("meeting", "meeting-order"),
    )
    cue = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "transcript-cue",
            "operation": "upsert",
            "external_id": "cue-without-time",
            "parent": {
                "entity": "transcript",
                "external_id": "transcript-order",
            },
            "source_sequence": 7,
            "payload": {
                "text": "The timestamp-free orchid marker remains searchable.",
                "content_format": "plain",
            },
        }
    )
    ArtifactStore(artifact_settings).apply_batch(
        _batch("timestamp-free-cue", [conversation, transcript, cue])
    )

    built = build_artifact_vector_index(artifact_settings)
    result = search_artifact_vectors(
        artifact_settings,
        "orchid marker",
        ArtifactScope(entities=("transcript-cue",)),
        10,
    )

    assert built.missing_absolute_time == 1
    assert result.hits[0].artifact_id == artifact_id(
        "chat-source", "workspace", "transcript-cue", "cue-without-time"
    )
    assert result.hits[0].occurred_at is None


def test_long_message_tail_keeps_offsets_and_winning_text(
    artifact_settings: Settings,
) -> None:
    tail = "The unique zircon-tail-marker closes the record."
    ArtifactStore(artifact_settings).apply_batch(
        _batch(
            "long-message-tail",
            [
                _event(
                    "conversation",
                    "conversation-long",
                    "Long record",
                    "2026-01-02T10:00:00Z",
                ),
                _event(
                    "message",
                    "message-long",
                    ("Neutral prefix content. " * 400) + tail,
                    "2026-01-02T10:01:00Z",
                    parent=("conversation", "conversation-long"),
                ),
            ],
        )
    )
    build_artifact_vector_index(artifact_settings)

    result = search_artifact_vectors(
        artifact_settings,
        "zircon tail marker",
        ArtifactScope(entities=("message",)),
        10,
    )

    assert tail in result.hits[0].text
    assert result.hits[0].segment_start is not None
    assert result.hits[0].segment_start > 0


def test_short_reply_uses_cross_speaker_context_but_cites_reply(
    artifact_settings: Settings,
) -> None:
    first = _event(
        "conversation",
        "conversation-fruit",
        "Fruit",
        "2026-01-02T10:00:00Z",
    )
    question = _event(
        "message",
        "fruit-question",
        "Where can I buy apples?",
        "2026-01-02T10:01:00Z",
        parent=("conversation", "conversation-fruit"),
    )
    reply = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "fruit-reply",
            "parent": {
                "entity": "conversation",
                "external_id": "conversation-fruit",
            },
            "source_updated_at": "2026-01-02T10:02:00Z",
            "payload": {
                "text": "Here is the link to the fruit you like: https://fruit.example",
                "occurred_at": "2026-01-02T10:02:00Z",
                "author": {"id": "actor-b", "name": "Actor B"},
                "links": [
                    {
                        "relation": "reply-to",
                        "target": {
                            "entity": "message",
                            "external_id": "fruit-question",
                        },
                    }
                ],
            },
        }
    )
    ArtifactStore(artifact_settings).apply_batch(
        _batch("reply-context", [first, question, reply])
    )
    build_artifact_vector_index(artifact_settings)

    result = search_artifact_vectors(
        artifact_settings,
        "link to buy apples",
        ArtifactScope(entities=("message",)),
        10,
    )
    reply_id = artifact_id(
        "chat-source", "workspace", "message", "fruit-reply"
    )

    assert any(hit.artifact_id == reply_id for hit in result.hits)
    reply_hit = next(hit for hit in result.hits if hit.artifact_id == reply_id)
    assert "fruit you like" in reply_hit.text
    assert "Where can I buy apples" not in reply_hit.text


@pytest.mark.parametrize("record_count", [100, 10_000])
def test_ann_hydration_reads_selected_ids_without_scanning_segments(record_count):
    # Reproduce the production UNION and tombstone shape without embeddings.
    # VM work must stay bounded as the unselected population grows.
    with sqlite3.connect(":memory:") as connection:
        connection.row_factory = sqlite3.Row
        for number in range(2):
            connection.execute(f"ATTACH ':memory:' AS s{number}")
            connection.execute(f"CREATE TABLE s{number}.bursts(burst_id TEXT PRIMARY KEY, anchor_artifact_uri TEXT, text_content TEXT)")
            connection.execute(f"CREATE TABLE s{number}.updated_anchors(artifact_uri TEXT PRIMARY KEY)")
        connection.executemany(
            "INSERT INTO s0.bursts VALUES (?, ?, ?)",
            ((f"id-{n}", f"anchor-{n}", "original") for n in range(record_count)),
        )
        connection.execute("INSERT INTO s1.updated_anchors VALUES ('anchor-0')")
        connection.execute("INSERT INTO s1.bursts VALUES ('id-0', 'anchor-0', 'updated')")
        connection.execute(
            "CREATE TEMP VIEW bursts AS SELECT r.* FROM s0.bursts r "
            "WHERE NOT EXISTS (SELECT 1 FROM s1.updated_anchors u WHERE u.artifact_uri=r.anchor_artifact_uri) "
            "UNION ALL SELECT * FROM s1.bursts"
        )
        operations = 0
        def progress():
            nonlocal operations
            operations += 1
            return 0
        connection.set_progress_handler(progress, 1)
        rows = vector_index_module._fetch_bursts_by_ids(connection, ["id-0", "id-1"])
        connection.set_progress_handler(None, 0)
    assert {row["burst_id"]: row["text_content"] for row in rows} == {"id-0": "updated", "id-1": "original"}
    assert operations < 200


def test_sync_does_not_publish_a_partial_generation(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    settings = replace(
        artifact_settings,
        memory_root=artifact_settings.memory_root.with_name("vault-unavailable"),
    )
    result = MemoryService(settings).sync()
    assert result.ok is False
    assert result.index is None
    assert result.artifact_index is None
    assert result.errors
    assert not settings.generation_pointer_path.exists()


def test_query_uses_recorded_provider_after_configuration_change(artifact_settings):
    _populate(artifact_settings)
    build_artifact_vector_index(artifact_settings)
    changed = replace(artifact_settings, embedding_provider="model2vec", embedding_model="not-a-cached-model")
    result = search_artifact_vectors(changed, "deployment credential rotation", ArtifactScope(), 8)
    assert result.hits
    assert not result.stale


def _update_vector_index_bursts(
    index_path: Path, sql: str, params: tuple[object, ...] = ()
) -> None:
    segment_names = vector_index_module.artifact_segment_names(index_path)
    if not segment_names:
        with sqlite3.connect(index_path) as connection:
            connection.execute(sql, params)
            connection.commit()
        return
    for name in segment_names:
        seg_path = index_path.parent / name
        with sqlite3.connect(seg_path) as connection:
            connection.execute(sql, params)
            connection.commit()
        stat = seg_path.stat()
        sha256 = vector_index_module._segment_full_sha256(seg_path)
        sample = vector_index_module._segment_sample_sha256(seg_path, stat.st_size)
        with sqlite3.connect(index_path) as manifest:
            manifest.execute(
                "UPDATE vector_segments SET bytes = ?, sha256 = ?, mtime_ns = ?, sample_sha256 = ? "
                "WHERE path = ?",
                (stat.st_size, sha256, stat.st_mtime_ns, sample, name),
            )
            manifest.commit()


def test_batched_validation_enforces_privacy_and_parent_uri_without_rebuild(
    artifact_settings: Settings,
) -> None:
    events = [
        _event("conversation", "conv-active", "Active chat", "2026-01-02T10:00:00Z"),
        _event("conversation", "conv-redacted-1hop", "One hop chat", "2026-01-02T10:00:00Z"),
        _event("conversation", "conv-grandparent", "Grandparent chat", "2026-01-02T10:00:00Z"),
        _event(
            "conversation",
            "conv-parent-2hop",
            "Middle thread",
            "2026-01-02T10:00:30Z",
            parent=("conversation", "conv-grandparent"),
        ),
        _event(
            "message",
            "msg-active",
            "Quartz telemetry pipeline calibration note stays active.",
            "2026-01-02T10:01:00Z",
            parent=("conversation", "conv-active"),
        ),
        _event(
            "message",
            "msg-2hop",
            "Quartz telemetry pipeline calibration note under redacted grandparent.",
            "2026-01-02T10:01:10Z",
            parent=("conversation", "conv-parent-2hop"),
        ),
        _event(
            "message",
            "msg-1hop",
            "Quartz telemetry pipeline calibration note under redacted parent.",
            "2026-01-02T10:01:20Z",
            parent=("conversation", "conv-redacted-1hop"),
        ),
        _event(
            "message",
            "msg-deleted",
            "Quartz telemetry pipeline calibration note deleted later.",
            "2026-01-02T10:01:30Z",
            parent=("conversation", "conv-active"),
        ),
        _event(
            "message",
            "msg-edited",
            "Quartz telemetry pipeline calibration note edited later.",
            "2026-01-02T10:01:40Z",
            parent=("conversation", "conv-active"),
        ),
        _event(
            "message",
            "msg-empty-deps",
            "Quartz telemetry pipeline calibration note empty dependencies.",
            "2026-01-02T10:01:50Z",
            parent=("conversation", "conv-active"),
        ),
        _event(
            "message",
            "msg-dup-deps",
            "Quartz telemetry pipeline calibration note duplicate dependencies.",
            "2026-01-02T10:02:00Z",
            parent=("conversation", "conv-active"),
        ),
        _event("conversation", "conv-ctx", "Context chat", "2026-01-02T10:00:00Z"),
        _event(
            "message",
            "ctx-question",
            "Where is the quartz telemetry pipeline calibration guide?",
            "2026-01-02T10:05:00Z",
            parent=("conversation", "conv-ctx"),
        ),
        ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "ctx-reply",
                "parent": {"entity": "conversation", "external_id": "conv-ctx"},
                "source_updated_at": "2026-01-02T10:05:30Z",
                "payload": {
                    "text": "Check the calibration guide here.",
                    "occurred_at": "2026-01-02T10:05:30Z",
                    "author": {"id": "actor-b", "name": "Actor B"},
                    "links": [
                        {
                            "relation": "reply-to",
                            "target": {
                                "entity": "message",
                                "external_id": "ctx-question",
                            },
                        }
                    ],
                },
            }
        ),
    ]
    ArtifactStore(artifact_settings).apply_batch(_batch("privacy-batch-1", events))
    build_result = build_artifact_vector_index(artifact_settings)
    index_path = current_artifact_index_path(artifact_settings)
    assert index_path is not None
    pinned_counter = build_result.change_counter

    def _id(entity: str, ext: str) -> str:
        return artifact_id("chat-source", "workspace", entity, ext)

    def _uri(entity: str, ext: str) -> str:
        return artifact_uri(entity, _id(entity, ext))

    # Corrupt dependencies_json on two specific bursts to test empty and duplicate guards.
    _update_vector_index_bursts(
        index_path,
        "UPDATE bursts SET dependencies_json = '[]' WHERE anchor_artifact_uri = ?",
        (_uri("message", "msg-empty-deps"),),
    )
    dup_uri = _uri("message", "msg-dup-deps")
    _update_vector_index_bursts(
        index_path,
        "UPDATE bursts SET dependencies_json = ? WHERE anchor_artifact_uri = ?",
        (json.dumps([dup_uri, dup_uri]), dup_uri),
    )

    # Mutate canonical DB directly without rebuilding the vector index.
    with sqlite3.connect(artifact_settings.artifact_db) as canonical:
        canonical.execute(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (_id("conversation", "conv-grandparent"),),
        )
        canonical.execute(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (_id("conversation", "conv-redacted-1hop"),),
        )
        canonical.execute(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (_id("message", "ctx-question"),),
        )
        canonical.execute(
            "UPDATE artifacts SET deleted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (_id("message", "msg-deleted"),),
        )
        canonical.execute(
            "UPDATE artifacts SET text_content = 'Edited text that breaks digest.' WHERE artifact_id = ?",
            (_id("message", "msg-edited"),),
        )
        canonical.commit()

    result = search_artifact_vectors(
        artifact_settings,
        "quartz telemetry pipeline calibration",
        ArtifactScope(entities=("message",)),
        limit=20,
        expected_change_counter=pinned_counter,
    )

    returned_ids = {hit.artifact_id for hit in result.hits}
    # Context burst for ctx-reply depends on redacted ctx-question and must be
    # excluded; ctx-reply's own base burst (whose text doesn't contain the
    # redacted question) may still match "calibration". Assert zero leaks for
    # every redacted/deleted/edited/malformed artifact AND zero context hits
    # referencing ctx-question.
    leaked_ids = {
        _id("message", "msg-2hop"),
        _id("message", "msg-1hop"),
        _id("message", "msg-deleted"),
        _id("message", "msg-edited"),
        _id("message", "msg-empty-deps"),
        _id("message", "msg-dup-deps"),
        _id("message", "ctx-question"),
    }
    assert not (returned_ids & leaked_ids)
    assert _id("message", "msg-active") in returned_ids
    # Verify ctx-reply's context representation (which depended on ctx-question)
    # was dropped even if its independent base representation matched.
    with vector_index_module._connect(index_path, read_only=True) as vec_conn:
        ctx_reply_context_ids = {
            str(r["burst_id"])
            for r in vec_conn.execute(
                "SELECT burst_id FROM bursts "
                "WHERE anchor_artifact_uri = ? AND representation_kind = 'context'",
                (_uri("message", "ctx-reply"),),
            )
        }
    assert ctx_reply_context_ids
    assert not ({hit.segment_id for hit in result.hits} & ctx_reply_context_ids)
    active_hit = next(
        hit for hit in result.hits if hit.artifact_id == _id("message", "msg-active")
    )
    assert active_hit.parent_artifact_uri == _uri("conversation", "conv-active")

    # Also verify fallback parent_artifact_uri resolution when canonical anchor
    # has NULL parent_artifact_id but burst row has parent_artifact_id, and
    # that redacted fallback parents do not resolve to a URI.
    with sqlite3.connect(artifact_settings.artifact_db) as canonical:
        canonical.execute(
            "UPDATE artifacts SET parent_artifact_id = NULL WHERE artifact_id = ?",
            (_id("message", "msg-active"),),
        )
        canonical.commit()
    fallback_result = search_artifact_vectors(
        artifact_settings,
        "quartz telemetry pipeline calibration",
        ArtifactScope(entities=("message",)),
        limit=20,
        expected_change_counter=pinned_counter,
    )
    fallback_hit = next(
        hit for hit in fallback_result.hits if hit.artifact_id == _id("message", "msg-active")
    )
    assert fallback_hit.parent_artifact_uri == _uri("conversation", "conv-active")

    with sqlite3.connect(artifact_settings.artifact_db) as canonical:
        canonical.execute(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (_id("conversation", "conv-active"),),
        )
        canonical.commit()
    redacted_fallback_result = search_artifact_vectors(
        artifact_settings,
        "quartz telemetry pipeline calibration",
        ArtifactScope(entities=("message",)),
        limit=20,
        expected_change_counter=pinned_counter,
    )
    redacted_fallback_hit = next(
        hit
        for hit in redacted_fallback_result.hits
        if hit.artifact_id == _id("message", "msg-active")
    )
    assert redacted_fallback_hit.parent_artifact_uri is None


def test_pinned_canonical_connection_remains_open_after_search(
    artifact_settings: Settings,
) -> None:
    _populate(artifact_settings)
    build_result = build_artifact_vector_index(artifact_settings)
    with schema_module.connect_artifact_db(
        artifact_settings.artifact_db, read_only=True
    ) as pinned:
        assert isinstance(pinned, schema_module.ClosingSQLiteConnection)
        result = search_artifact_vectors(
            artifact_settings,
            "deployment credential rotation procedure",
            ArtifactScope(entities=("message",)),
            limit=10,
            expected_change_counter=build_result.change_counter,
            canonical_connection=pinned,
        )
        assert result.hits
        # Connection must still be usable after search_artifact_vectors returns.
        count = pinned.execute("SELECT count(*) FROM artifacts").fetchone()[0]
        assert count >= 3


def test_batched_validation_query_count_and_chunked_backfill(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[ArtifactEvent] = []
    for conv_idx in range(16):
        conv_ext = f"conv-batch-{conv_idx}"
        events.append(
            _event(
                "conversation",
                conv_ext,
                f"Batch conversation {conv_idx}",
                f"2026-01-02T10:{conv_idx:02d}:00Z",
            )
        )
        for msg_idx in range(4):
            events.append(
                _event(
                    "message",
                    f"msg-{conv_idx}-{msg_idx}",
                    f"Cobalt telemetry calibration shard {conv_idx} entry {msg_idx} validated.",
                    f"2026-01-02T11:{conv_idx:02d}:{msg_idx:02d}Z",
                    parent=("conversation", conv_ext),
                )
            )
    ArtifactStore(artifact_settings).apply_batch(_batch("scale-batch-1", events))
    build_result = build_artifact_vector_index(artifact_settings)
    pinned_counter = build_result.change_counter

    def _trace_artifact_selects(conn: sqlite3.Connection) -> list[str]:
        seen: list[str] = []

        def _callback(statement: str) -> None:
            normalized = " ".join(statement.split()).lower()
            if normalized.startswith("select") and "from artifacts" in normalized:
                seen.append(statement)

        conn.set_trace_callback(_callback)
        return seen

    # 1) Single-chunk query with expected_change_counter: <= 1 SELECT on artifacts
    # across 64 messages and 16 distinct parent conversations.
    with schema_module.connect_artifact_db(
        artifact_settings.artifact_db, read_only=True
    ) as conn:
        queries = _trace_artifact_selects(conn)
        result = search_artifact_vectors(
            artifact_settings,
            "cobalt telemetry calibration validated",
            ArtifactScope(entities=("message",)),
            limit=64,
            expected_change_counter=pinned_counter,
            canonical_connection=conn,
        )
        conn.set_trace_callback(None)
    assert len(result.hits) == 64
    assert len(queries) == 1
    assert all(hit.parent_artifact_uri for hit in result.hits)

    # Without expected_change_counter, change_counter is read via _canonical_change_counter
    # while the pinned connection still issues only 1 batched SELECT on artifacts.
    with schema_module.connect_artifact_db(
        artifact_settings.artifact_db, read_only=True
    ) as conn:
        all_selects: list[str] = []
        conn.set_trace_callback(
            lambda s: all_selects.append(s)
            if s.lstrip().lower().startswith("select")
            else None
        )
        result_no_counter = search_artifact_vectors(
            artifact_settings,
            "cobalt telemetry calibration validated",
            ArtifactScope(entities=("message",)),
            limit=64,
            canonical_connection=conn,
        )
        conn.set_trace_callback(None)
    assert len(result_no_counter.hits) == 64
    assert len(all_selects) == 1

    # 2) Multi-chunk backfill: force scored list longer than target_hits by
    # taking the ANN/un-prescored path and redacting the first chunk's candidates.
    index_path = current_artifact_index_path(artifact_settings)
    assert index_path is not None
    with vector_index_module._connect(index_path, read_only=True) as vec_conn:
        all_burst_rows = vec_conn.execute(
            "SELECT * FROM bursts WHERE vector_blob IS NOT NULL"
        ).fetchall()
    assert len(all_burst_rows) >= 64

    # First find the top-10 hit IDs so we can redact them and force a backfill chunk.
    top10_before = search_artifact_vectors(
        artifact_settings,
        "cobalt telemetry calibration validated",
        ArtifactScope(entities=("message",)),
        limit=10,
        expected_change_counter=pinned_counter,
    )
    # Redact enough top messages so the first 10-candidate chunk cannot yield 10
    # hits and must issue a second batched query to backfill.
    redacted_ids = list(dict.fromkeys(hit.artifact_id for hit in top10_before.hits))[:5]
    assert len(redacted_ids) >= 1
    with sqlite3.connect(artifact_settings.artifact_db) as canonical:
        canonical.executemany(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            [(aid,) for aid in redacted_ids],
        )
        canonical.commit()

    # Exercise the non-prescored (len(scored) == 64 > target_hits == 10) path via
    # monkeypatching ANN shortlist + threshold so scored contains all 64 bursts.
    real_connect = vector_index_module._connect

    class _FakeTotalConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __enter__(self) -> "_FakeTotalConnection":
            self._inner.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self._inner.__exit__(*args)

        def execute(self, sql: str, params: object = ()) -> Any:
            if sql.startswith("SELECT count(*) FROM vector_candidates"):
                return self._inner.execute("SELECT 2001")
            return self._inner.execute(sql, params)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        vector_index_module,
        "_connect",
        lambda path, read_only=False: _FakeTotalConnection(
            real_connect(path, read_only=read_only)
        ),
    )
    monkeypatch.setattr(vector_index_module, "ANN_SEGMENT_CACHE_MAX_BYTES", 0)
    monkeypatch.setattr(vector_index_module, "ANN_BACKEND", "test-ann")
    real_metadata = vector_index_module._metadata(index_path)
    monkeypatch.setattr(
        vector_index_module,
        "_metadata",
        lambda _path: {**real_metadata, "ann_backend": "test-ann"},
    )
    monkeypatch.setattr(
        vector_index_module,
        "quantized_vector",
        lambda *_args, **_kwargs: b"\x01",
    )
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(
        vector_index_module,
        "quantized_score_blocks",
        lambda *_args, **_kwargs: (
            np.asarray([float(len(all_burst_rows) - i) for i in range(len(all_burst_rows))], dtype=np.float32),
            np.asarray([str(row["burst_id"]) for row in all_burst_rows], dtype=object),
        ),
    )

    with schema_module.connect_artifact_db(
        artifact_settings.artifact_db, read_only=True
    ) as conn:
        backfill_queries = _trace_artifact_selects(conn)
        backfill_result = search_artifact_vectors(
            artifact_settings,
            "cobalt telemetry calibration validated",
            ArtifactScope(entities=("message",)),
            limit=10,
            expected_change_counter=pinned_counter,
            canonical_connection=conn,
        )
        conn.set_trace_callback(None)

    assert len(backfill_result.hits) == 10
    assert not ({hit.artifact_id for hit in backfill_result.hits} & set(redacted_ids))
    assert len(backfill_queries) == 2


def _build_synthetic_large_ann_store(
    settings: Settings,
    *,
    count: int = 2_400,
    dimensions: int = 64,
) -> tuple[Path, Path]:
    """Build a synthetic multi-row artifact store + vector snapshot above the 2,000 ANN threshold."""
    import hashlib
    import numpy as np
    from ai_memory_mcp.ann import ANN_BACKEND, quantized_vector
    from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
    from ai_memory_mcp.embedding import fingerprint, resolve_provider
    from ai_memory_mcp.index import encode_vector

    settings = replace(settings, embedding_provider="hashed", semantic_dimensions=dimensions)
    ArtifactStore(settings)
    provider = resolve_provider("hashed", dimensions=dimensions)
    fp = fingerprint(provider)
    state_dir = settings.state_dir
    state_dir.mkdir(parents=True, exist_ok=True)

    # Insert canonical artifacts so validation succeeds for every shortlisted burst.
    topics = [
        "deployment credential rotation policy",
        "orchard irrigation valve schedule",
        "quarterly release readiness checklist",
        "database migration timeout mitigation",
    ]
    conv_id = artifact_id("chat-source", "workspace", "conversation", "conv-0")
    with sqlite3.connect(settings.artifact_db) as canonical:
        canonical.execute(
            "INSERT INTO artifacts("
            "artifact_id, source, source_instance, entity, external_id, "
            "parent_artifact_id, title, author_id, author_name, occurred_at, "
            "source_updated_at, text_content, payload_json, payload_sha256, "
            "first_observed_at, last_observed_at, last_event_id"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                conv_id, "chat-source", "workspace", "conversation", "conv-0",
                None, "Synthetic Thread", "", "", "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00", "", "{}", "sha-conv",
                "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", "ev-conv",
            ),
        )
        art_rows = []
        burst_rows = []
        dep_rows = []
        cov_rows = []
        # Pre-compute 4 base topic embeddings + slight deterministic perturbation
        base_vecs = [provider.embed(t) for t in topics]
        for i in range(count):
            aid = artifact_id("chat-source", "workspace", "message", f"ext-{i:05d}")
            uri = artifact_uri("message", aid)
            topic = topics[i % len(topics)]
            text = f"{topic} entry {i}"
            ev_id = f"ev-{i:05d}"
            author = "Actor A" if i % 2 == 0 else "Actor B"
            source = "chat-source" if i % 3 != 0 else "mail-source"
            occurred = f"2026-01-{(i % 28) + 1:02d}T10:00:00+00:00"
            art_rows.append((
                aid, source, "workspace", "message", f"ext-{i:05d}",
                conv_id, "", f"actor-{i % 2}", author, occurred, occurred,
                text, "{}", f"sha-{i:05d}", occurred, occurred, ev_id,
            ))
            # Perturb embedding deterministically so scores are varied and reproducible.
            vec = dict(base_vecs[i % len(topics)])
            vec[i % dimensions] = vec.get(i % dimensions, 0.0) + 0.05 * ((i % 7) + 1)
            vblob = encode_vector(vec)
            ann_blob = quantized_vector(vec, dimensions)
            text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            dep_digest = hashlib.sha256(f"{aid}:{ev_id}:{text_sha}".encode("utf-8")).hexdigest()
            bid = f"burst-{i:05d}"
            burst_rows.append((
                bid, source, "workspace", "message", conv_id, "Synthetic Thread",
                f"actor-{i % 2}", author, uri, uri, occurred, occurred, 1,
                "base", 1, uri, json.dumps([uri]), dep_digest, 0, len(text),
                i, None, None, "", None, None, text, text_sha, 1, vblob, ann_blob,
            ))
            dep_rows.append((bid, uri))
            cov_rows.append((uri, conv_id, "indexed", "", 1, 0))
        canonical.executemany(
            "INSERT INTO artifacts("
            "artifact_id, source, source_instance, entity, external_id, "
            "parent_artifact_id, title, author_id, author_name, occurred_at, "
            "source_updated_at, text_content, payload_json, payload_sha256, "
            "first_observed_at, last_observed_at, last_event_id"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            art_rows,
        )
        canonical.execute(
            "INSERT OR REPLACE INTO artifact_metadata(key, value) VALUES ('change_counter', '1')"
        )
        canonical.commit()

    seg_path = state_dir / "artifact-segment-20260101T000000000000Z-1.sqlite"
    manifest_path = state_dir / "artifact-index-20260101T000000000000Z-1.sqlite"
    with sqlite3.connect(seg_path) as seg:
        vector_index_module._create_schema(seg)
        seg.executemany(
            "INSERT INTO bursts VALUES (" + ",".join("?" for _ in range(31)) + ")",
            burst_rows,
        )
        seg.executemany("INSERT INTO representation_dependencies VALUES (?, ?)", dep_rows)
        seg.executemany("INSERT INTO representation_coverage VALUES (?, ?, ?, ?, ?, ?)", cov_rows)
        vector_index_module._create_ann_scan_index(seg)
        seg.commit()

    stat = seg_path.stat()
    sha = vector_index_module._segment_full_sha256(seg_path)
    sample = vector_index_module._segment_sample_sha256(seg_path, stat.st_size)
    metadata = {
        "schema_version": str(vector_index_module.ARTIFACT_VECTOR_SCHEMA_VERSION),
        "built_at": "2026-01-02T12:00:00+00:00",
        "artifact_change_counter": "1",
        "embedding_provider": provider.name,
        "embedding_model": provider.model,
        "embedding_dimensions": str(provider.dimensions),
        "embedding_fingerprint": fp,
        "ann_backend": ANN_BACKEND,
        "bursts": str(count),
        "embedded_bursts": str(count),
        "representation_version": "1",
        "publication_mode": "immutable-base",
        "segment_fanout": "1",
        "eligible_artifacts": str(count),
        "indexed_artifacts": str(count),
        "excluded_artifacts": "0",
        "empty_artifacts": "0",
        "failed_artifacts": "0",
        "missing_absolute_time": "0",
        "observed_from": "2026-01-01T10:00:00+00:00",
        "observed_to": "2026-01-28T10:00:00+00:00",
    }
    with sqlite3.connect(manifest_path) as m:
        m.executescript(
            "CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
            "CREATE TABLE vector_segments(ordinal INTEGER PRIMARY KEY, path TEXT NOT NULL, "
            "bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, mtime_ns INTEGER, sample_sha256 TEXT);"
        )
        m.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
        m.execute(
            "INSERT INTO vector_segments VALUES (0, ?, ?, ?, ?, ?)",
            (seg_path.name, stat.st_size, sha, stat.st_mtime_ns, sample),
        )
        m.commit()
    return manifest_path, seg_path


def test_cached_segment_matrix_matches_streaming_results_and_reuses_cache(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("numpy")
    vector_index_module._clear_ann_caches()
    settings = replace(artifact_settings, embedding_provider="hashed", semantic_dimensions=64)
    manifest_path, _seg_path = _build_synthetic_large_ann_store(settings, count=2_400, dimensions=64)

    scopes = [
        ArtifactScope(),
        ArtifactScope(source="chat-source"),
        ArtifactScope(author_name="Actor A"),
        ArtifactScope(source="chat-source", author_name="Actor B"),
    ]
    query = "deployment credential rotation policy"

    for scope in scopes:
        # Streaming baseline: force budget to 0 so matrix cache is bypassed.
        vector_index_module._clear_ann_caches()
        monkeypatch.setattr(vector_index_module, "ANN_SEGMENT_CACHE_MAX_BYTES", 0)
        baseline = search_artifact_vectors(
            settings, query, scope, limit=10, index_path=manifest_path
        )
        monkeypatch.undo()

        # Cached path: cold load + warm reuse must match baseline items, order, and scores.
        vector_index_module._clear_ann_caches()
        cold = search_artifact_vectors(
            settings, query, scope, limit=10, index_path=manifest_path
        )
        warm = search_artifact_vectors(
            settings, query, scope, limit=10, index_path=manifest_path
        )
        assert cold.backend == baseline.backend
        assert warm.backend == baseline.backend
        assert [(h.segment_id, round(h.score, 6)) for h in cold.hits] == [
            (h.segment_id, round(h.score, 6)) for h in baseline.hits
        ]
        assert [(h.segment_id, round(h.score, 6)) for h in warm.hits] == [
            (h.segment_id, round(h.score, 6)) for h in baseline.hits
        ]

    # Verify warm repeat does not re-read segment BLOBs or rebuild the mask.
    vector_index_module._clear_ann_caches()
    search_artifact_vectors(settings, query, ArtifactScope(), limit=10, index_path=manifest_path)
    assert len(vector_index_module._SEGMENT_CACHE.entries) == 1
    assert len(vector_index_module._MASK_CACHE.entries) == 1

    load_calls = 0
    mask_calls = 0
    orig_load = vector_index_module._load_segment_matrix
    orig_mask = vector_index_module._build_allowed_mask

    def count_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    def count_mask(*args, **kwargs):
        nonlocal mask_calls
        mask_calls += 1
        return orig_mask(*args, **kwargs)

    monkeypatch.setattr(vector_index_module, "_build_allowed_mask", count_mask)
    search_artifact_vectors(
        settings, "orchard irrigation valve schedule", ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert mask_calls == 0
    # Different scope builds a new mask without reloading the immutable segment matrix.
    search_artifact_vectors(
        settings, query, ArtifactScope(author_name="Actor A"), limit=10, index_path=manifest_path
    )
    assert mask_calls == 1
    assert len(vector_index_module._SEGMENT_CACHE.entries) == 1
    assert len(vector_index_module._MASK_CACHE.entries) == 2


def test_cached_ann_never_returns_deleted_or_redacted_item_after_commit(
    artifact_settings: Settings,
) -> None:
    pytest.importorskip("numpy")
    vector_index_module._clear_ann_caches()
    settings = replace(artifact_settings, embedding_provider="hashed", semantic_dimensions=64)
    manifest_path, seg_path = _build_synthetic_large_ann_store(settings, count=2_400, dimensions=64)

    query = "deployment credential rotation policy"
    before = search_artifact_vectors(
        settings, query, ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert before.hits
    top_artifact_id = before.hits[0].artifact_id
    top_uri = f"artifact://message/{top_artifact_id}"

    # Case 1: Another process redacts the top item in canonical DB without
    # publishing a new manifest yet (pinned counter / live validation path).
    with sqlite3.connect(settings.artifact_db) as canonical:
        canonical.execute(
            "UPDATE artifacts SET redacted_at = '2026-01-03T00:00:00Z' WHERE artifact_id = ?",
            (top_artifact_id,),
        )
        canonical.commit()
    after_redact = search_artifact_vectors(
        settings, query, ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert top_artifact_id not in {hit.artifact_id for hit in after_redact.hits}

    # Case 2: Another process commits a change_counter bump -> immediately stale.
    with sqlite3.connect(settings.artifact_db) as canonical:
        canonical.execute(
            "UPDATE artifact_metadata SET value = '2' WHERE key = 'change_counter'"
        )
        canonical.commit()
    stale_result = search_artifact_vectors(
        settings, query, ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert stale_result.stale is True
    assert stale_result.hits == []

    # Case 3: A delta segment tombstones the next top item and publishes a new
    # manifest at change_counter=2. The cached base segment matrix is reused,
    # while the new manifest invalidates the old mask and excludes the tombstone.
    second_artifact_id = after_redact.hits[0].artifact_id
    second_uri = f"artifact://message/{second_artifact_id}"
    delta_seg = settings.state_dir / "artifact-segment-20260101T000001000000Z-1.sqlite"
    manifest_v2 = settings.state_dir / "artifact-index-20260101T000001000000Z-1.sqlite"
    with sqlite3.connect(delta_seg) as dseg:
        vector_index_module._create_schema(dseg)
        dseg.executemany(
            "INSERT INTO updated_anchors VALUES (?)",
            [(top_uri,), (second_uri,)],
        )
        vector_index_module._create_ann_scan_index(dseg)
        dseg.commit()

    old_meta = vector_index_module._metadata(manifest_path)
    new_meta = {**old_meta, "artifact_change_counter": "2", "segment_fanout": "2"}
    with sqlite3.connect(manifest_v2) as m2:
        m2.executescript(
            "CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
            "CREATE TABLE vector_segments(ordinal INTEGER PRIMARY KEY, path TEXT NOT NULL, "
            "bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, mtime_ns INTEGER, sample_sha256 TEXT);"
        )
        m2.executemany("INSERT INTO metadata VALUES (?, ?)", new_meta.items())
        for ordinal, path in enumerate((seg_path, delta_seg)):
            st = path.stat()
            m2.execute(
                "INSERT INTO vector_segments VALUES (?, ?, ?, ?, ?, ?)",
                (
                    ordinal,
                    path.name,
                    st.st_size,
                    vector_index_module._segment_full_sha256(path),
                    st.st_mtime_ns,
                    vector_index_module._segment_sample_sha256(path, st.st_size),
                ),
            )
        m2.commit()

    after_delta = search_artifact_vectors(
        settings, query, ArtifactScope(), limit=10, index_path=manifest_v2
    )
    assert after_delta.stale is False
    returned_ids = {hit.artifact_id for hit in after_delta.hits}
    assert top_artifact_id not in returned_ids
    assert second_artifact_id not in returned_ids
    assert len(after_delta.hits) == 10


def test_segment_matrix_cache_boundary_never_discards_loaded_matrix(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cap slightly below exact manifest bytes skips loading; cap slightly above caches cleanly."""
    pytest.importorskip("numpy")
    vector_index_module._clear_ann_caches()
    settings = replace(artifact_settings, embedding_provider="hashed", semantic_dimensions=64)
    rows = 2_400
    exact_bytes = rows * (64 + 8)
    manifest_path, _seg_path = _build_synthetic_large_ann_store(settings, count=rows, dimensions=64)

    load_calls = 0
    real_load = vector_index_module._load_segment_matrix

    def counted_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(vector_index_module, "_load_segment_matrix", counted_load)

    # Slightly BELOW exact size: must never call _load_segment_matrix (zero wasted loads).
    monkeypatch.setattr(vector_index_module, "ANN_SEGMENT_CACHE_MAX_BYTES", exact_bytes - 1)
    below = search_artifact_vectors(
        settings, "deployment credential rotation policy", ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert below.backend == vector_index_module.ANN_BACKEND
    assert len(below.hits) == 10
    assert load_calls == 0
    assert vector_index_module._SEGMENT_CACHE.nbytes == 0

    # Slightly ABOVE exact size: loads once, keeps it, and second call hits cache without reloading.
    monkeypatch.setattr(vector_index_module, "ANN_SEGMENT_CACHE_MAX_BYTES", exact_bytes + 1)
    above1 = search_artifact_vectors(
        settings, "deployment credential rotation policy", ArtifactScope(), limit=10, index_path=manifest_path
    )
    above2 = search_artifact_vectors(
        settings, "deployment credential rotation policy", ArtifactScope(), limit=10, index_path=manifest_path
    )
    assert load_calls == 1
    assert vector_index_module._SEGMENT_CACHE.nbytes == exact_bytes
    assert [h.artifact_id for h in above1.hits] == [h.artifact_id for h in below.hits]
    assert [h.artifact_id for h in above2.hits] == [h.artifact_id for h in below.hits]


def _custom_event(
    entity: str,
    external_id: str,
    occurred_at: str,
    *,
    text: str = "",
    title: str | None = None,
    parent: tuple[str, str] | None = None,
    author: dict[str, str] | None = None,
    operation: str = "upsert",
    source_updated_at: str | None = None,
) -> ArtifactEvent:
    raw: dict[str, Any] = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": entity,
        "operation": operation,
        "external_id": external_id,
        "source_updated_at": source_updated_at or occurred_at,
    }
    if parent is not None:
        raw["parent"] = {"entity": parent[0], "external_id": parent[1]}
    if operation == "upsert":
        payload: dict[str, Any] = {"occurred_at": occurred_at, "text": text, "content_format": "plain"}
        if title is not None:
            payload["title"] = title
        if author is not None:
            payload["author"] = author
        raw["payload"] = payload
    elif operation == "redact":
        raw["payload"] = {"reason": "test redaction"}
    return ArtifactEvent.model_validate(raw)


def test_exact_repeat_flood_with_real_index_builder_and_context_rows(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real index builder (base + context rows) collapses repeat floods to 5 newest copies."""
    pytest.importorskip("numpy")
    import random
    from datetime import datetime, timedelta, timezone
    from ai_memory_mcp.artifacts.search import ArtifactSearch

    vector_index_module._clear_ann_caches()
    settings = replace(artifact_settings, embedding_provider="hashed", semantic_dimensions=64)
    rng = random.Random(7)
    words = "apple river stone cloud engine paper window market garden silver bridge candle".split()
    repeat_text = "Automated healthcheck canary alert deployment pipeline green status"
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events: list[ArtifactEvent] = [
        _custom_event("conversation", "conv-flood", "2026-01-01T00:00:00Z", title="Ops Thread"),
        _custom_event("conversation", "conv-other", "2026-01-01T00:00:00Z", title="Other Thread"),
    ]
    # Interleave 1,500 repeats with distinct chatter so build_representations generates
    # distinct context rows around every copy.
    for i in range(1_500):
        events.append(
            _custom_event(
                "message", f"rep-{i:04d}", (t0 + timedelta(minutes=4 * i)).isoformat().replace("+00:00", "Z"),
                parent=("conversation", "conv-flood"),
                author={"id": "bot", "name": "AlertBot"},
                text=repeat_text,
            )
        )
        events.append(
            _custom_event(
                "message", f"chat-{i:04d}", (t0 + timedelta(minutes=4 * i + 2)).isoformat().replace("+00:00", "Z"),
                parent=("conversation", "conv-flood"),
                author={"id": "xi", "name": "Xi"},
                text=" ".join(rng.choices(words, k=6)) + f" msg-{i}",
            )
        )
    # Same text by different author and in another conversation stay separate.
    events.append(
        _custom_event(
            "message", "other-author", "2026-01-06T00:00:00Z",
            parent=("conversation", "conv-flood"), author={"id": "human", "name": "HumanOps"}, text=repeat_text,
        )
    )
    events.append(
        _custom_event(
            "message", "other-conv", "2026-01-06T00:01:00Z",
            parent=("conversation", "conv-other"), author={"id": "bot", "name": "AlertBot"}, text=repeat_text,
        )
    )
    for j in range(50):
        events.append(
            _custom_event(
                "message", f"rel-{j:02d}", (t0 + timedelta(days=10, minutes=10 * j)).isoformat().replace("+00:00", "Z"),
                parent=("conversation", "conv-flood"),
                author={"id": "nora", "name": "Nora"},
                text=f"{repeat_text} root cause incident fix note-{j:02d}",
            )
        )
    ArtifactStore(settings).apply_batch(_batch("batch-flood", events))
    built = build_artifact_vector_index(settings)
    assert built.bursts > 4_000

    with sqlite3.connect(settings.artifact_db) as conn:
        ext_by_id = dict(conn.execute("SELECT artifact_id, external_id FROM artifacts"))

    # 1. Cached ANN, streaming above-cap ANN, and exact path all keep <= 5 repeat copies and all 50 relevant hits.
    vec = search_artifact_vectors(settings, repeat_text, ArtifactScope(), limit=100)
    vec_exts = [ext_by_id[h.artifact_id] for h in vec.hits]
    rep_hits = [e for e in vec_exts if e.startswith("rep-")]
    rel_hits = [e for e in vec_exts if e.startswith("rel-")]
    assert len(rep_hits) == 5
    assert set(rep_hits) == {f"rep-{i:04d}" for i in range(1_495, 1_500)}
    assert len(set(rel_hits)) == 50
    assert "other-author" in vec_exts and "other-conv" in vec_exts

    vector_index_module._clear_ann_caches()
    monkeypatch.setattr(vector_index_module, "ANN_SEGMENT_CACHE_MAX_BYTES", 0)
    vec_stream = search_artifact_vectors(settings, repeat_text, ArtifactScope(), limit=100)
    monkeypatch.undo()
    assert [h.segment_id for h in vec_stream.hits] == [h.segment_id for h in vec.hits]

    vec_exact = search_artifact_vectors(settings, repeat_text, ArtifactScope(), limit=100, force_exact=True)
    assert len([ext_by_id[h.artifact_id] for h in vec_exact.hits if ext_by_id[h.artifact_id].startswith("rep-")]) == 5
    assert len({ext_by_id[h.artifact_id] for h in vec_exact.hits if ext_by_id[h.artifact_id].startswith("rel-")}) == 50

    # 2. FTS also keeps at most 5 newest repeats and returns all 50 relevant items.
    search = ArtifactSearch(settings)
    fts = search.search(repeat_text, limit=60)
    fts_exts = [h.external_id for h in fts]
    assert len([e for e in fts_exts if e.startswith("rep-")]) == 5
    assert len({e for e in fts_exts if e.startswith("rel-")}) == 50

    # 3. Date scope keeps the newest copies INSIDE the scope.
    scoped = ArtifactScope(
        author_name="AlertBot",
        date_from=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        date_to=datetime(2026, 1, 1, 2, 0, tzinfo=timezone.utc),
    )
    vec_scoped = search_artifact_vectors(settings, repeat_text, scoped, limit=10)
    fts_scoped = search.search(repeat_text, scope=scoped, limit=10)
    assert len(vec_scoped.hits) == 5
    assert len(fts_scoped) == 5
    assert {ext_by_id[h.artifact_id] for h in vec_scoped.hits} == {f"rep-{i:04d}" for i in range(26, 31)}
    assert {h.external_id for h in fts_scoped} == {f"rep-{i:04d}" for i in range(26, 31)}


def test_index_lag_edit_delete_redact_and_mask_key_case_and_empty_attachments(
    artifact_settings: Settings,
) -> None:
    """Verify index-lag recovery (edit/delete/redact), non-ASCII mask keys, empty text, and author_id."""
    pytest.importorskip("numpy")
    from ai_memory_mcp.artifacts.search import ArtifactSearch

    vector_index_module._clear_ann_caches()
    settings = replace(artifact_settings, embedding_provider="hashed", semantic_dimensions=64)

    # 1. Index lag: edit, delete, and redact newest copies while index is pinned to old counter.
    ArtifactStore(settings).apply_batch(
        _batch(
            "batch-lag-0",
            [
                _custom_event("conversation", "conv-lag", "2026-01-01T00:00:00Z", title="Ops"),
                *[
                    _custom_event(
                        "message", f"m{i}", f"2026-01-0{i + 1}T00:00:00Z",
                        parent=("conversation", "conv-lag"),
                        author={"id": "u1", "name": "Nora"},
                        text="rotate the quartz signing key every quarter",
                    )
                    for i in range(5)
                ],
            ],
        )
    )
    old_counter = build_artifact_vector_index(settings).change_counter
    # Redact m4, delete m3, edit m2 — index is NOT rebuilt yet.
    ArtifactStore(settings).apply_batch(
        _batch(
            "batch-lag-1",
            [
                _custom_event("message", "m4", "2026-02-01T00:00:00Z", parent=("conversation", "conv-lag"), operation="redact"),
                _custom_event("message", "m3", "2026-02-01T00:01:00Z", parent=("conversation", "conv-lag"), operation="delete"),
                _custom_event(
                    "message", "m2", "2026-02-01T00:02:00Z",
                    parent=("conversation", "conv-lag"),
                    author={"id": "u1", "name": "Nora"},
                    text="completely unrelated edited body",
                    source_updated_at="2026-02-01T00:02:00Z",
                ),
            ],
        )
    )
    lag_res = search_artifact_vectors(
        settings, "rotate quartz signing key", ArtifactScope(), limit=10, expected_change_counter=old_counter
    )
    with sqlite3.connect(settings.artifact_db) as conn:
        ext_by_id = dict(conn.execute("SELECT artifact_id, external_id FROM artifacts"))
    lag_exts = {ext_by_id[h.artifact_id] for h in lag_res.hits}
    assert lag_exts == {"m0", "m1"}

    # 2. Empty-text attachments with different titles and same-name distinct author_ids never collapse.
    ArtifactStore(settings).apply_batch(
        _batch(
            "batch-keys",
            [
                _custom_event("conversation", "conv-keys", "2026-01-01T00:00:00Z", title="Finance"),
                _custom_event("message", "att-parent", "2026-01-01T00:01:00Z", parent=("conversation", "conv-keys"), text="files"),
                *[
                    _custom_event("attachment", f"f{i}", f"2026-01-0{i + 1}T00:00:00Z", parent=("message", "att-parent"), title=t)
                    for i, t in enumerate(["budget forecast.xlsx", "budget actuals.xlsx", "budget headcount.xlsx"])
                ],
                *[
                    _custom_event(
                        "message", f"auth-{i}", f"2026-01-0{i + 1}T01:00:00Z",
                        parent=("conversation", "conv-keys"),
                        author={"id": f"uid-{i}", "name": "Alex Kim"},
                        text="approve the giraffe rollout",
                    )
                    for i in range(6)
                ],
            ],
        )
    )
    search = ArtifactSearch(settings)
    assert len(search.search("budget", limit=10)) == 3
    assert len(search.search("giraffe", limit=10)) == 6

    # 3. Non-ASCII author_name mask key must not fold "JOSÉ" and "josé" into one cache entry.
    evs = [_custom_event("conversation", "conv-case", "2026-01-01T00:00:00Z", title="Case")]
    for name, pre in (("JOSÉ", "u"), ("josé", "l")):
        for i in range(1_100):
            evs.append(
                _custom_event(
                    "message", f"{pre}-{i}", "2026-01-01T00:00:00Z",
                    parent=("conversation", "conv-case"),
                    author={"id": pre, "name": name},
                    text=f"{pre} zebra crossing item {i}",
                )
            )
    ArtifactStore(settings).apply_batch(_batch("batch-case", evs))
    build_artifact_vector_index(settings)
    vector_index_module._clear_ann_caches()
    upper = search_artifact_vectors(settings, "zebra crossing", ArtifactScope(author_name="JOSÉ"), limit=10)
    lower = search_artifact_vectors(settings, "zebra crossing", ArtifactScope(author_name="josé"), limit=10)
    assert {h.author_name for h in upper.hits} == {"JOSÉ"}
    assert {h.author_name for h in lower.hits} == {"josé"}

    # 4. Raw messages starting with "Anchor | " and "\nContext | " must stay distinct (only context rows strip it).
    ArtifactStore(settings).apply_batch(
        _batch(
            "batch-raw-anchor",
            [
                _custom_event(
                    "message", f"raw-anchor-{i}", f"2026-01-04T00:{i:02d}:00Z",
                    parent=("conversation", "conv-keys"),
                    author={"id": "u-raw", "name": "Nora"},
                    text=f"Anchor | zircon status\nContext | item {i} result {'pass' if i % 2 else 'fail'}",
                )
                for i in range(20)
            ],
        )
    )
    assert len(search.search("zircon status", limit=50)) == 20
    build_artifact_vector_index(settings)
    raw_vec = search_artifact_vectors(settings, "zircon status", ArtifactScope(), limit=100)
    assert len({h.artifact_id for h in raw_vec.hits if h.text.startswith("Anchor | zircon status")}) == 20
