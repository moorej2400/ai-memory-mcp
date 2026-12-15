from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

import ai_memory_mcp.artifacts.vector_index as vector_index_module
import ai_memory_mcp.generation as generation_module
from ai_memory_mcp.artifacts.cli import main as artifact_cli_main
from ai_memory_mcp.artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactReference,
    ArtifactScope,
    ParsedArtifactBatch,
    RedactionPayload,
)
from ai_memory_mcp.artifacts.schema import (
    artifact_database_status,
    connect_artifact_db,
    migrate_artifact_db,
    rebuild_artifact_fts,
)
from ai_memory_mcp.artifacts.search import ArtifactSearch
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import (
    build_artifact_vector_index,
    search_artifact_vectors,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import build_index
from ai_memory_mcp.memory_graph import MemoryGraph
from ai_memory_mcp.models import (
    RecallCitation,
    RecallEvidence,
    RecallRelationship,
    RecallResponse,
    ScopeFilter,
    SyncResponse,
)
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import mask_secrets_in_text


def _artifact_batch(
    batch_id: str,
    events: list[ArtifactEvent],
) -> ParsedArtifactBatch:
    manifest = ArtifactBatchManifest(
        schema="ai-memory/artifact-batch@1",
        record="batch",
        batch_id=batch_id,
        source="chat-source",
        source_instance="workspace",
        observed_at=datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc),
        event_count=len(events),
    )
    digest = hashlib.sha256(batch_id.encode("utf-8")).hexdigest()
    return ParsedArtifactBatch(manifest=manifest, events=events, input_sha256=digest)


def _msg_event(
    external_id: str,
    text: str,
    *,
    parent_ext: str = "conv-1",
    author: str = "Alex Morgan",
    occurred_at: str = "2026-02-01T10:00:00Z",
    source_sequence: int = 1,
) -> ArtifactEvent:
    return ArtifactEvent(
        schema="ai-memory/artifact-event@1",
        record="event",
        entity="message",
        operation="upsert",
        external_id=external_id,
        parent=ArtifactReference(entity="conversation", external_id=parent_ext),
        source_sequence=source_sequence,
        payload=ArtifactPayload(
            title="",
            occurred_at=datetime.fromisoformat(occurred_at.replace("Z", "+00:00")),
            text=text,
            author=ArtifactActor(id="user-1", name=author),
        ),
    )


def _conv_event(external_id: str = "conv-1", title: str = "Alpha Thread") -> ArtifactEvent:
    return ArtifactEvent(
        schema="ai-memory/artifact-event@1",
        record="event",
        entity="conversation",
        operation="upsert",
        external_id=external_id,
        payload=ArtifactPayload(
            title=title,
            occurred_at=datetime(2026, 2, 1, 9, 55, tzinfo=timezone.utc),
            text="",
        ),
    )


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )


def test_active_row_update_keeps_artifacts_fts_consistent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _artifact_batch(
            "batch-fts-1",
            [
                _conv_event("conv-fts", "Release Coordination"),
                _msg_event(
                    "msg-fts-1",
                    "Original deploy checklist for alpha service",
                    parent_ext="conv-fts",
                    source_sequence=1,
                ),
            ],
        )
    )
    # Update the active message in place (previously corrupted FTS via LIFO AFTER UPDATE triggers).
    store.apply_batch(
        _artifact_batch(
            "batch-fts-2",
            [
                _msg_event(
                    "msg-fts-1",
                    "Updated canary verification for beta service",
                    parent_ext="conv-fts",
                    source_sequence=2,
                ),
            ],
        )
    )

    health = artifact_database_status(settings)
    assert health.integrity == "ok"

    search = ArtifactSearch(settings)
    updated_hits = search.search("canary verification", limit=5)
    assert len(updated_hits) == 1
    assert "beta service" in updated_hits[0].text
    assert search.search("Original deploy checklist", limit=5) == []

    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        row = conn.execute(
            "SELECT a.artifact_id, bm25(artifacts_fts, 2.0, 1.0, 5.0, 1.0) "
            "FROM artifacts_fts JOIN artifacts a ON a.rowid = artifacts_fts.rowid "
            "WHERE artifacts_fts MATCH 'canary'"
        ).fetchone()
        assert row is not None
        trigger_sql = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'trigger' AND name = 'artifacts_fts_update_delete'"
        ).fetchone()[0]
        assert "BEFORE UPDATE" in trigger_sql.upper()


def test_migrate_v7_idempotently_fixes_legacy_after_update_trigger(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    with connect_artifact_db(settings.artifact_db, read_only=False) as conn:
        conn.execute("DROP TRIGGER artifacts_fts_update_delete")
        conn.execute(
            """
            CREATE TRIGGER artifacts_fts_update_delete
            AFTER UPDATE ON artifacts
            WHEN old.deleted_at IS NULL AND old.redacted_at IS NULL
            BEGIN
                INSERT INTO artifacts_fts(
                    artifacts_fts, rowid, title, author_name,
                    text_content, external_id
                ) VALUES (
                    'delete', old.rowid, old.title, old.author_name,
                    old.text_content, old.external_id
                );
            END
            """
        )
        conn.commit()

    migrate_artifact_db(settings)

    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        trigger_sql = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'trigger' AND name = 'artifacts_fts_update_delete'"
        ).fetchone()[0]
        assert "BEFORE UPDATE" in trigger_sql.upper()


def test_rebuild_artifact_fts_handles_deleted_and_redacted_rows(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _artifact_batch(
            "batch-rebuild-1",
            [
                _conv_event("conv-r", "Rebuild Thread"),
                _msg_event("msg-keep", "Active deployment note", parent_ext="conv-r", source_sequence=1),
                _msg_event("msg-del", "Temporary note to delete", parent_ext="conv-r", source_sequence=2),
                _msg_event("msg-red", "Sensitive note to redact", parent_ext="conv-r", source_sequence=3),
            ],
        )
    )
    store.apply_batch(
        _artifact_batch(
            "batch-rebuild-2",
            [
                ArtifactEvent(
                    schema="ai-memory/artifact-event@1",
                    record="event",
                    entity="message",
                    operation="delete",
                    external_id="msg-del",
                    parent=ArtifactReference(entity="conversation", external_id="conv-r"),
                    source_sequence=4,
                ),
                ArtifactEvent(
                    schema="ai-memory/artifact-event@1",
                    record="event",
                    entity="message",
                    operation="redact",
                    external_id="msg-red",
                    parent=ArtifactReference(entity="conversation", external_id="conv-r"),
                    source_sequence=5,
                    payload=RedactionPayload(reason="policy-test"),
                ),
            ],
        )
    )

    # Deliberately corrupt FTS with an equal-count stale tombstone mismatch.
    with connect_artifact_db(settings.artifact_db, read_only=False) as conn:
        deleted_row = conn.execute(
            "SELECT rowid, title, author_name, text_content, external_id "
            "FROM artifacts WHERE external_id = 'msg-del'"
        ).fetchone()
        active_row = conn.execute(
            "SELECT rowid, title, author_name, text_content, external_id "
            "FROM artifacts WHERE external_id = 'msg-keep'"
        ).fetchone()
        conn.execute(
            "INSERT INTO artifacts_fts(artifacts_fts, rowid, title, author_name, text_content, external_id) "
            "VALUES ('delete', ?, ?, ?, ?, ?)",
            tuple(active_row),
        )
        conn.execute(
            "INSERT INTO artifacts_fts(rowid, title, author_name, text_content, external_id) "
            "VALUES (?, ?, ?, ?, ?)",
            tuple(deleted_row),
        )
        conn.commit()

    corrupted = artifact_database_status(settings)
    assert corrupted.integrity.startswith("fts_corrupt:stale_docsize=")

    service = MemoryService(settings)
    status_before = service.status(include_quality=False)
    assert status_before.artifact_database.fts_available is False

    rebuilt = rebuild_artifact_fts(settings)
    assert rebuilt["ok"] is True
    assert rebuilt["after_integrity"] == "ok"

    status_after = service.status(include_quality=False)
    assert status_after.artifact_database.fts_available is True
    hits = ArtifactSearch(settings).search("deployment", limit=5)
    assert [hit.external_id for hit in hits] == ["msg-keep"]


def test_recall_operational_error_not_misclassified_as_fts_corrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    sync_res = service.sync()
    assert sync_res.ok

    def _raise_locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ArtifactSearch, "search", _raise_locked)
    resp = service.recall("deployment status", source_label="chat-source")
    assert "artifact_unavailable" in resp._execution_state.reason_codes
    assert "artifact_fts_corrupt" not in resp._execution_state.reason_codes

    def _raise_malformed(*_args, **_kwargs):
        raise sqlite3.OperationalError("database disk image is malformed")

    monkeypatch.setattr(ArtifactSearch, "search", _raise_malformed)
    resp_corrupt = service.recall("deployment status", source_label="chat-source")
    assert "artifact_fts_corrupt" in resp_corrupt._execution_state.reason_codes


def test_vector_index_author_idx_parent_uri_and_fast_segment_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _artifact_batch(
            "batch-vec-1",
            [
                _conv_event("conv-v1", "Platform Sync"),
                _msg_event(
                    "msg-v1",
                    "Canary rollout pipeline passed staging checks cleanly",
                    parent_ext="conv-v1",
                    author="Jordan Lee",
                ),
            ],
        )
    )
    built = build_artifact_vector_index(settings, force=True)
    snapshot = Path(built.snapshot)

    segments = vector_index_module.artifact_segment_paths(snapshot)
    assert segments
    with vector_index_module._connect(segments[0], read_only=True) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert "idx_bursts_author_name" in indexes

    res = search_artifact_vectors(
        settings,
        "canary rollout pipeline staging",
        ArtifactScope(),
        limit=5,
        index_path=snapshot,
    )
    assert res.hits
    assert res.hits[0].parent_artifact_uri is not None
    assert res.hits[0].parent_artifact_uri.startswith("artifact://conversation/art_")

    # Verify _connect passes each recorded binding, so large segments can use
    # the size, mtime, and sampled hash instead of a full SHA-256 hash.
    seen_expected: list[str | None] = []
    real_verify = vector_index_module._verify_segment

    def _spy_verify(path: Path, binding):
        seen_expected.append(binding.sha256 if binding.mtime_ns is not None else None)
        return real_verify(path, binding)

    monkeypatch.setattr(vector_index_module, "_verify_segment", _spy_verify)
    # Force an incremental delta build so vector_segments manifest is created.
    store.apply_batch(
        _artifact_batch(
            "batch-vec-2",
            [
                _msg_event(
                    "msg-v2",
                    "Second staging update for rollout",
                    parent_ext="conv-v1",
                    author="Jordan Lee",
                    source_sequence=2,
                ),
            ],
        )
    )
    delta = build_artifact_vector_index(settings, force=False)
    seen_expected.clear()
    with vector_index_module._connect(Path(delta.snapshot), read_only=True):
        pass
    assert seen_expected and all(value is not None for value in seen_expected)


def test_compact_segments_cleans_up_partial_file_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _artifact_batch(
            "batch-cmp-1",
            [
                _conv_event("conv-cmp", "Compaction Thread"),
                _msg_event("msg-cmp-1", "Initial message for compaction", parent_ext="conv-cmp"),
            ],
        )
    )
    build_artifact_vector_index(settings, force=True)
    store.apply_batch(
        _artifact_batch(
            "batch-cmp-2",
            [
                _msg_event(
                    "msg-cmp-2",
                    "Delta message for compaction",
                    parent_ext="conv-cmp",
                    source_sequence=2,
                ),
            ],
        )
    )
    delta = build_artifact_vector_index(settings, force=False)

    def _boom(_conn: sqlite3.Connection) -> None:
        raise RuntimeError("simulated compaction failure")

    monkeypatch.setattr(vector_index_module, "_create_ann_scan_index", _boom)
    with pytest.raises(RuntimeError, match="simulated compaction failure"):
        vector_index_module._compact_segments(settings, Path(delta.snapshot))
    partials = list(settings.state_dir.glob("*.partial"))
    assert partials == []


def test_artifact_cli_ingest_sync_exits_nonzero_when_sync_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    batch_file = tmp_path / "batch.jsonl"
    manifest = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "cli-sync-fail-1",
        "source": "chat-source",
        "source_instance": "workspace",
        "observed_at": "2026-02-01T10:00:00Z",
        "event_count": 1,
    }
    event = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": "conversation",
        "operation": "upsert",
        "external_id": "conv-cli-1",
        "payload": {
            "title": "CLI Thread",
            "occurred_at": "2026-02-01T10:00:00Z",
            "text": "",
        },
    }
    batch_file.write_text(
        json.dumps(manifest) + "\n" + json.dumps(event) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    seen_sync_kwargs: list[dict[str, object]] = []

    def _failing_sync(self, *, synchronous_compaction: bool = False) -> SyncResponse:
        seen_sync_kwargs.append({"synchronous_compaction": synchronous_compaction})
        return SyncResponse(ok=False, errors=["simulated sync failure"])

    monkeypatch.setattr(MemoryService, "sync", _failing_sync)
    exit_code = artifact_cli_main(["ingest", "--input", str(batch_file), "--sync"])
    assert exit_code == 1
    assert seen_sync_kwargs == [{"synchronous_compaction": True}]


def test_find_identity_skips_substr_fallback_for_multiword_queries(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _artifact_batch(
            "batch-id-1",
            [
                _conv_event("namespace:hello world", "Namespaced Space Conv"),
                _conv_event("namespace:ticket-404", "Namespaced Token Conv"),
            ],
        )
    )
    search = ArtifactSearch(settings)
    # Multi-word query must not execute the unindexed substr() suffix scan.
    assert search.find_identity("hello world") == []
    # Single-token identifier suffix still matches.
    token_hits = search.find_identity("ticket-404")
    assert [hit.external_id for hit in token_hits] == ["namespace:ticket-404"]


def test_mask_secrets_hardening_and_pwd_path_exclusion() -> None:
    truncated_pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtuncatedWithoutFooter"
    slack_tok = "xoxb" + "-1234567890-abcdefghij"
    stripe_tok = "sk_live" + "_1234567890abcdef1234"
    google_tok = "AIza" + "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"
    aws_tok = "ASIA" + "1234567890ABCDEF"
    # JSON, YAML, Markdown quoted keys and quoted values with spaces
    sample = "\n".join(
        [
            '{"password": "my pass with spaces", "api_key": "value-alpha-999"}',
            "'api_key': 'yaml-secret-value'",
            "`client_secret`: md-secret-value-42",
            'password="quoted with spaces 123"',
            "secret=genericsecret99",
            "token: generictoken1234",
            "pwd=/workspace/my-project",
            "pwd=./relative/dir",
            "pwd=~/workspace/project",
            "pwd=actualSecret99",
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzNCJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
            f"slack={slack_tok}",
            f"stripe={stripe_tok}",
            f"google={google_tok}",
            f"aws={aws_tok}",
            truncated_pem,
        ]
    )
    masked, changed = mask_secrets_in_text(sample)
    assert changed is True
    assert "my pass with spaces" not in masked
    assert "value-alpha-999" not in masked
    assert "yaml-secret-value" not in masked
    assert "md-secret-value-42" not in masked
    assert "quoted with spaces 123" not in masked
    assert "genericsecret99" not in masked
    assert "generictoken1234" not in masked
    assert "actualSecret99" not in masked
    assert "eyJhbGciOiJIUzI1NiJ9" not in masked
    assert slack_tok not in masked
    assert stripe_tok not in masked
    assert google_tok not in masked
    assert aws_tok not in masked
    assert "MIIEowIBAAKCAQEAtuncatedWithoutFooter" not in masked
    assert "[REDACTED_PRIVATE_KEY]" in masked
    assert "[REDACTED_TOKEN]" in masked
    assert "[REDACTED_SECRET]" in masked
    # Filesystem paths for pwd must remain unredacted.
    assert "pwd=/workspace/my-project" in masked
    assert "pwd=./relative/dir" in masked
    assert "pwd=~/workspace/project" in masked

    only_path, path_changed = mask_secrets_in_text("pwd=/workspace/my-project")
    assert only_path == "pwd=/workspace/my-project"
    assert path_changed is False


def test_postprocess_masks_headings_titles_and_relationship_labels() -> None:
    response = RecallResponse(
        status="answered",
        intent="search",
        query="credentials",
        evidence=[
            RecallEvidence(
                memory_id="mem-1",
                source_id="core",
                heading="Token sk_live_1234567890abcdef1234",
                text="Safe body text",
                score=0.9,
            )
        ],
        citations=[
            RecallCitation(
                memory_id="mem-1",
                source_id="core",
                path="core/Notes/creds.md",
                title="Note password=topsecretvalue1",
            )
        ],
        relationships=[
            RecallRelationship(
                source_label="Source xoxb-1234567890-abcdefghij",
                target_label="Target ASIA1234567890ABCDEF",
                relation="declared-related",
                distance=1,
            )
        ],
    )
    MemoryService._postprocess_recall_response(response, include_secrets=False)
    assert "sk_live_1234567890abcdef1234" not in response.evidence[0].heading
    assert "topsecretvalue1" not in response.citations[0].title
    assert "xoxb-1234567890-abcdefghij" not in (response.relationships[0].source_label or "")
    assert "ASIA1234567890ABCDEF" not in (response.relationships[0].target_label or "")
    assert response.warnings == [
        "Secret-like values are masked as [REDACTED_...]. "
        "Set include_secrets only when the user asks for the value."
    ]


def test_memory_sync_is_async_and_compact_status_skips_vault_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    server = create_server(settings)

    sync_tool = server._tool_manager._tools["memory_sync"]
    assert inspect.iscoroutinefunction(sync_tool.fn)

    import ai_memory_mcp.intake as intake_module

    def _fail_inspect(_root: Path):
        raise AssertionError("inspect_vault should not be called in compact mode")

    monkeypatch.setattr(intake_module, "inspect_vault", _fail_inspect)
    compact_status = asyncio.run(
        server._tool_manager.call_tool("memory_status", {"compact": True})
    )
    assert isinstance(compact_status, dict)
    assert "artifact_db_integrity" in compact_status
    assert compact_status["artifact_db_integrity"] == "ok"


def test_path_prefix_accepts_both_relative_and_source_qualified_paths(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    notes_dir = settings.memory_root / "Notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    (notes_dir / "deploy.md").write_text(
        "---\nmemory_id: mem-note-deploy\ntitle: Deploy Plan\nstatus: active\n---\n\n"
        "# Deploy Plan\n\nBlue green deployment runbook.\n",
        encoding="utf-8",
    )
    projects_dir = settings.memory_root / "Projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
    (projects_dir / "other.md").write_text(
        "---\nmemory_id: mem-proj-deploy\ntitle: Project Plan\nstatus: active\n---\n\n"
        "# Project Plan\n\nBlue green deployment in another folder.\n",
        encoding="utf-8",
    )

    service = MemoryService(settings)
    assert service.sync().ok

    rel_hits = service.recall("blue green deployment", path_prefix="Notes/")
    assert [c.memory_id for c in rel_hits.citations] == ["mem-note-deploy"]

    prefixed_hits = service.recall("blue green deployment", path_prefix="core/Notes/")
    assert [c.memory_id for c in prefixed_hits.citations] == ["mem-note-deploy"]


def test_retired_generations_are_never_deleted_by_sync(
    tmp_path: Path,
) -> None:
    # Automatic retention only moves files. The user-invoked
    # ai-memory-prune-generations command reclaims retired files.
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    assert service.sync().ok

    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        file_path = archive / f"retired-{idx}.bin"
        file_path.write_bytes(b"x" * 1024)

    result = generation_module._retire_old_generations(
        settings,
        legacy_keep=set(),
        legacy_candidates=set(),
    )
    assert "pruned_retired_files" not in result
    assert all((archive / f"retired-{idx}.bin").is_file() for idx in range(4))
    assert result["retired_files"] >= 4


def test_memory_graph_edge_weight_and_hub_damping() -> None:
    assert MemoryGraph._edge_weight({"confidence": "high"}) > MemoryGraph._edge_weight(
        {"confidence": "low"}
    )
