"""Regression tests for Round 4 recall, revocation, ranking, dedup, windows, and work."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch
from ai_memory_mcp.artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactSearchHit,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.freshness import reconcile_markdown
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import document_text, rerank_hits
from ai_memory_mcp.retrieval import RetrievalEngine, merge_artifact_evidence
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path, *, reranker: str = "none") -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        reranker=reranker,
        model_host="off",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )
    migrate_artifact_db(settings)
    return settings


def _write_note(
    vault: Path,
    relative_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    status: str = "active",
    extra: list[str] | None = None,
) -> Path:
    path = vault / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        f"status: {status}",
        "created: 2026-01-01",
        "updated: 2026-06-01",
        *(extra or []),
        "---",
        "",
        f"# {title}",
        "",
        body.strip(),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class _KeywordReranker:
    name = "fake"

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        return [
            doc.casefold().count(self.keyword.casefold())
            / (doc.casefold().count(self.keyword.casefold()) + 1)
            for doc in documents
        ]


# ---------------------------------------------------------------------------
# Finding 2: Immediate revocation when a note is hidden via AI_MEMORY_HIDDEN_PATHS,
# deleted, or symlinked (exact, ranked, graph, stale, and after failed sync).
# ---------------------------------------------------------------------------


def test_hidden_path_revoked_immediately_in_exact_ranked_and_graph(
    tmp_path: Path,
) -> None:
    from dataclasses import replace
    from ai_memory_mcp.config import MemorySource

    extra_root = tmp_path / "extra"
    extra_root.mkdir()
    settings = replace(
        _settings(tmp_path),
        retrieval_sources=(MemorySource(source_id="extra", root=extra_root),),
    )
    vault = settings.memory_root
    _write_note(
        extra_root,
        "intake.md",
        memory_id="mem-intake",
        title="Intake Secret",
        body="Visibility marker: MAGENTA.",
    )
    _write_note(
        vault,
        "anchor.md",
        memory_id="mem-anchor",
        title="Anchor Note",
        body="Anchor note links to [[Intake Secret]] for reference.",
        extra=["related:", "  - mem-intake"],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Hide intake.md via hidden_paths without syncing (simulating server restart).
    hidden_settings = replace(settings, hidden_paths=(extra_root / "intake.md",))
    service = MemoryService(hidden_settings)

    # 1. Before freshness reconciliation: exact, ranked, and graph must omit it.
    exact_before = service.recall("mem-intake")
    assert "mem-intake" not in {e.memory_id for e in exact_before.evidence}
    assert "MAGENTA" not in exact_before.model_dump_json()

    ranked_before = service.recall("Visibility marker MAGENTA?")
    assert "mem-intake" not in {e.memory_id for e in ranked_before.evidence}
    assert all("MAGENTA" not in e.text for e in ranked_before.evidence)

    anchor_exact = service.recall("mem-anchor")
    assert anchor_exact.evidence and anchor_exact.evidence[0].memory_id == "mem-anchor"
    for rel in anchor_exact.relationships:
        assert "intake" not in (rel.target_path or "").casefold()
        assert "intake" not in (rel.target_label or "").casefold()

    # 2. After freshness reconciliation: still omitted, anchor still works.
    reconcile_markdown(hidden_settings)
    exact_reconciled = service.recall("mem-intake")
    assert "mem-intake" not in {e.memory_id for e in exact_reconciled.evidence}
    ranked_reconciled = service.recall("Visibility marker MAGENTA?")
    assert "mem-intake" not in {e.memory_id for e in ranked_reconciled.evidence}
    assert service.recall("mem-anchor").evidence[0].memory_id == "mem-anchor"

    # 3. After a failed sync (e.g. duplicate memory_id blocking error): still omitted, anchor still works.
    _write_note(
        vault,
        "dup.md",
        memory_id="mem-anchor",
        title="Duplicate Anchor",
        body="Duplicate ID causes sync failure.",
    )
    failed = service.sync()
    assert not failed.ok
    exact_failed = service.recall("mem-intake")
    assert "mem-intake" not in {e.memory_id for e in exact_failed.evidence}
    ranked_failed = service.recall("Visibility marker MAGENTA?")
    assert "mem-intake" not in {e.memory_id for e in ranked_failed.evidence}
    assert service.recall("mem-anchor").evidence[0].memory_id == "mem-anchor"


def test_symlinked_note_revoked_immediately(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault,
        "secret.md",
        memory_id="mem-secret",
        title="Secret Note",
        body="Confidential token MAGENTA.",
    )
    _write_note(
        vault,
        "keep.md",
        memory_id="mem-keep",
        title="Keep Note",
        body="Unaffected routine note.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    outside = tmp_path / "outside.md"
    (vault / "secret.md").rename(outside)
    (vault / "secret.md").symlink_to(outside)

    assert not any(e.memory_id == "mem-secret" for e in service.recall("mem-secret").evidence)
    assert not any(
        e.memory_id == "mem-secret"
        for e in service.recall("Confidential token MAGENTA?").evidence
    )
    assert service.recall("mem-keep").evidence[0].memory_id == "mem-keep"


# ---------------------------------------------------------------------------
# Finding 6: Bare identifier held by several notes returns 1 section per
# eligible note before any second section, plus truncation warning.
# ---------------------------------------------------------------------------


def test_bare_identifier_returns_all_eight_distinct_notes_before_second_sections(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    for i in range(8):
        body = (
            "\n".join(f"## Check {j}\nPump {j}." for j in range(3))
            if i < 7
            else "Two hundred words of procedural guidance. " * 16 + "MAGENTA."
        )
        _write_note(
            vault,
            f"shared{i}.md",
            memory_id=f"mem-shared{i}",
            title=f"shared{i}",
            body=body,
            extra=["identifiers:", "  - QZ-100"],
        )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("QZ-100", limit=8)
    returned_ids = [item.memory_id for item in response.evidence]
    assert len(set(returned_ids)) == 8
    assert "mem-shared7" in returned_ids
    assert any("MAGENTA" in item.text for item in response.evidence)
    # No truncation warning when all 8 matching notes fit in limit=8.
    assert not any("QZ-100" in w and "showing" in w.casefold() for w in response.warnings)


def test_bare_identifier_truncation_emits_warning_when_more_notes_match_than_limit(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    for i in range(10):
        _write_note(
            vault,
            f"holder{i:02d}.md",
            memory_id=f"mem-holder{i:02d}",
            title=f"holder{i:02d}",
            body="\n".join(f"## Part {j}\nStep {j}." for j in range(2)),
            extra=["identifiers:", "  - QZ-200"],
        )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("QZ-200", limit=8)
    returned_ids = [item.memory_id for item in response.evidence]
    assert len(returned_ids) == 8
    assert len(set(returned_ids)) == 8
    assert any("10" in w and "8" in w and "QZ-200" in w for w in response.warnings)


def test_bare_identifier_with_reranker_keeps_distinct_notes_in_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    for i in range(8):
        body = (
            "\n".join(f"## Check {j}\nPump {j}." for j in range(3))
            if i < 7
            else "Guidance for resolution MAGENTA."
        )
        _write_note(
            vault,
            f"shared{i}.md",
            memory_id=f"mem-shared{i}",
            title=f"shared{i}",
            body=body,
            extra=["identifiers:", "  - QZ-300"],
        )
    service = MemoryService(settings)
    assert service.sync().ok

    fake = _KeywordReranker("MAGENTA")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    response = service.recall("QZ-300", limit=8)
    returned_ids = [item.memory_id for item in response.evidence]
    assert len(set(returned_ids)) == 8
    assert "mem-shared7" in returned_ids


# ---------------------------------------------------------------------------
# Finding 7: Bare identifier vs punctuated identifier return the same current
# answer when superseded, while explicit historical lookup stays preserved.
# ---------------------------------------------------------------------------


def test_bare_identifier_redirects_superseded_to_active_successor_while_preserving_id_lookup(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault,
        "old.md",
        memory_id="mem-old",
        title="Old Valve Note",
        body="RW-517 the valve is red.",
    )
    _write_note(
        vault,
        "new.md",
        memory_id="mem-new",
        title="New Valve Note",
        body="Valve is MAGENTA.",
        extra=["supersedes:", "  - mem-old"],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    bare = service.recall("RW-517")
    punctuated = service.recall("RW-517?")
    assert bare.evidence[0].memory_id == "mem-new"
    assert "MAGENTA" in bare.evidence[0].text
    assert "redirected from superseded note" in bare.evidence[0].reasons
    assert punctuated.evidence[0].memory_id == "mem-new"
    assert "MAGENTA" in punctuated.evidence[0].text

    # Explicit lookup by memory_id, title, path, or non-active status preserves historical note.
    for query, kwargs in (
        ("mem-old", {}),
        ("Old Valve Note", {}),
        ("old.md", {}),
        ("RW-517", {"status": ""}),
    ):
        hist = service.recall(query, **kwargs)
        assert hist.evidence[0].memory_id == "mem-old"
        assert "valve is red" in hist.evidence[0].text


# ---------------------------------------------------------------------------
# Findings 8 & 9: Raw deduplication preserves distinct events & spans, and
# document_text includes occurred_at for raw artifacts.
# ---------------------------------------------------------------------------


def test_raw_dedup_preserves_identical_text_events_on_different_dates(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest(
            schema="ai-memory/artifact-batch@1",
            record="batch",
            source="chat",
            source_instance="sample",
            batch_id="batch-alarm",
            observed_at="2026-01-04T00:00:00Z",
            event_count=3,
        ),
        events=(
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="conversation",
                operation="upsert",
                external_id="thread-alarm",
                source_updated_at="2026-01-01T00:00:00Z",
                payload=ArtifactPayload(title="Shift report"),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="shift-0",
                parent={"entity": "conversation", "external_id": "thread-alarm"},
                source_updated_at="2026-01-01T14:15:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-01-01T14:15:00Z",
                    author=ArtifactActor(name="Alex"),
                    text="The furnace alarm tripped.",
                ),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="shift-1",
                parent={"entity": "conversation", "external_id": "thread-alarm"},
                source_updated_at="2026-01-03T14:15:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-01-03T14:15:00Z",
                    author=ArtifactActor(name="Alex"),
                    text="The furnace alarm tripped.",
                ),
            ),
        ),
        input_sha256="b" * 64,
    )
    ingest_artifact_batch(settings, batch)
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall(
        "When did the furnace alarm trip on 2026-01-03?",
        artifact_kind="message",
        limit=5,
    )
    dates = {item.occurred_at for item in response.evidence}
    assert any(d and d.startswith("2026-01-03") for d in dates)
    assert any(d and d.startswith("2026-01-01") for d in dates)
    assert len(response.evidence) == 2
    # The event matching the explicit date in the query should rank first.
    assert response.evidence[0].occurred_at and response.evidence[0].occurred_at.startswith(
        "2026-01-03"
    )


def test_raw_merge_preserves_distinct_spans_of_same_artifact(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    early = ArtifactSearchHit(
        artifact_id="art-1",
        artifact_uri="artifact://chat/sample/message/m1",
        source="chat",
        source_instance="sample",
        entity="message",
        title="Ops",
        text="Previous ZX-715 limit not yet agreed.",
        score=0.9,
        evidence_class="raw",
        segment_start=0,
        segment_end=5000,
        occurred_at=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
    )
    late = ArtifactSearchHit(
        artifact_id="art-1",
        artifact_uri="artifact://chat/sample/message/m1",
        source="chat",
        source_instance="sample",
        entity="message",
        title="Ops",
        text="ZX-715 limit: MAGENTA.",
        score=0.85,
        evidence_class="burst",
        segment_start=10899,
        segment_end=11241,
        occurred_at=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
    )
    packet = merge_artifact_evidence(
        "ZX-715 limit?",
        None,
        [early, late],
        settings=settings,
        now=datetime(2026, 1, 2, tzinfo=timezone.utc),
        limit=5,
    )
    assert any("MAGENTA" in hit.text for hit in packet.results)
    assert len(packet.results) == 2


def test_document_text_includes_occurred_at_for_raw_items() -> None:
    hit = SearchHit(
        memory_id="art-1",
        source_id="artifact-chat",
        path="artifact://chat/sample/message/shift-1",
        title="Shift report",
        heading="message",
        text="The furnace alarm tripped.",
        score=0.5,
        evidence_class="raw",
        author_name="Alex",
        occurred_at="2026-01-03T14:15:00+00:00",
    )
    rendered = document_text(hit)
    assert "2026-01-03" in rendered
    assert "The furnace alarm tripped." in rendered


# ---------------------------------------------------------------------------
# Finding 10: Exact note window after 20k chars, reranker window around late
# match, and post-cut context expansion.
# ---------------------------------------------------------------------------


def test_exact_note_window_centers_around_late_identifier(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "long.md",
        memory_id="mem-long",
        title="Long Procedure",
        body="routine line. " * 1700 + "TT-981 code is MAGENTA.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("TT-981")
    assert response.intent == "exact"
    assert response.evidence[0].continuation is True
    assert "TT-981" in response.evidence[0].text
    assert "MAGENTA" in response.evidence[0].text
    assert len(response.evidence[0].text) <= 20_000


def test_document_text_windows_around_late_match_for_long_and_dense_text() -> None:
    dense_table = "| 1 | 2 | 3 | 4 |\n" * 90 + "| 91 | release | code | MAGENTA |\n"
    hit = SearchHit(
        memory_id="mem-table",
        source_id="core",
        path="core/table.md",
        title="Cargo Table",
        heading="Codes",
        text=dense_table,
        score=0.5,
    )
    tok = _WhitespaceTokenizer()
    query = "Which instruction releases the cargo hold?"
    rendered = document_text(hit, query=query, tokenizer=tok, max_tokens=512)
    assert "Cargo Table" in rendered
    assert "MAGENTA" in rendered
    assert "release" in rendered
    # Window must fit inside the tokenizer's 512-token pair budget even for dense tables.
    assert len(tok(rendered)["input_ids"]) + len(tok(query)["input_ids"]) + 4 <= 512


def test_post_cut_context_expansion_includes_neighbor_after_reranker_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    # Two small sections so chunk 0 + chunk 1 fit within CONTEXT_MAX_CHARS.
    _write_note(
        settings.memory_root,
        "split.md",
        memory_id="mem-split",
        title="September Shift",
        body=(
            "## Overview\n"
            "What is the shift code for September?\n\n"
            "## Resolution\n"
            "The September shift code is MAGENTA.\n"
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Fake reranker picks Overview (chunk 0) as top-1 when search_limit=20 includes both chunks.
    fake = _KeywordReranker("What is the shift code")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    response = service.recall("shift code for September?", limit=1)
    assert len(response.evidence) == 1
    assert "MAGENTA" in response.evidence[0].text


# ---------------------------------------------------------------------------
# Finding 13: Exact Markdown lookup skips general artifact search/vector work
# while keeping E1 identifier chat attachment and collision checks.
# ---------------------------------------------------------------------------


def test_exact_markdown_id_lookup_skips_artifact_fts_and_vector_scan(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "id.md",
        memory_id="mem-id",
        title="Supervisor Note",
        body="For PQ-983 call the supervisor.",
    )
    events = [
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="conversation",
            operation="upsert",
            external_id="chan-1",
            source_updated_at="2026-06-01T10:00:00Z",
            payload=ArtifactPayload(title="Ops Channel"),
        )
    ]
    for i in range(15):
        events.append(
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id=f"m-{i}",
                parent={"entity": "conversation", "external_id": "chan-1"},
                source_updated_at=f"2026-06-01T10:{i:02d}:00Z",
                payload=ArtifactPayload(
                    occurred_at=f"2026-06-01T10:{i:02d}:00Z",
                    author=ArtifactActor(name="Sam"),
                    text=f"mem-id update {i}." if i != 7 else "PQ-983 escalation logged.",
                ),
            )
        )
    ingest_artifact_batch(
        settings,
        ParsedArtifactBatch(
            manifest=ArtifactBatchManifest(
                schema="ai-memory/artifact-batch@1",
                record="batch",
                source="chat",
                source_instance="sample",
                batch_id="batch-work",
                observed_at="2026-06-01T12:00:00Z",
                event_count=len(events),
            ),
            events=tuple(events),
            input_sha256="c" * 64,
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok

    real_connect = sqlite3.connect
    sql_log: list[str] = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(sql_log.append)
        return conn

    with patch.object(sqlite3, "connect", traced_connect):
        res_id = service.recall("mem-id")
    assert res_id.intent == "exact"
    assert res_id.evidence[0].memory_id == "mem-id"
    assert "artifact_semantic_search" not in res_id._diagnostics
    assert "artifact_fts" not in res_id._diagnostics.get("provider_latency_ms", {})
    assert "artifact_vector" not in res_id._diagnostics.get("provider_latency_ms", {})
    neighbor_queries = sum("o.order_value" in q and "ORDER BY" in q for q in sql_log)
    assert neighbor_queries == 0

    # Bare identifier lookup still attaches matching chat message, without artifact vector scan!
    sql_log.clear()
    with patch.object(sqlite3, "connect", traced_connect):
        res_ticket = service.recall("PQ-983", limit=5)
    assert res_ticket.intent == "exact"
    assert res_ticket.evidence[0].memory_id == "mem-id"
    assert any(
        e.evidence_class in {"raw", "burst"} and "PQ-983" in e.text
        for e in res_ticket.evidence[1:]
    )
    assert "artifact_semantic_search" not in res_ticket._diagnostics
    assert "artifact_vector" not in res_ticket._diagnostics.get("provider_latency_ms", {})
    # Only the 1 matching chat message needed neighbor queries, not all 15.
    neighbor_queries_ticket = sum("o.order_value" in q and "ORDER BY" in q for q in sql_log)
    assert neighbor_queries_ticket <= 4


def test_live_eligibility_blocks_revoked_wikilink_and_successor_and_unreadable(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    service = MemoryService(settings)
    _write_note(
        vault,
        "Notes/hub.md",
        memory_id="mem-hub",
        title="Hub Station",
        body="See [[Secret Station]] for valve details.",
    )
    secret_file = _write_note(
        vault,
        "Notes/secret.md",
        memory_id="mem-secret",
        title="Secret Station",
        body="Secret Station valve code is ULTRA-99.",
    )
    _write_note(
        vault,
        "Notes/old.md",
        memory_id="mem-old",
        title="Old Protocol",
        body="Superseded entry.",
        status="superseded",
        extra=["superseded_by: mem-secret"],
    )
    assert service.sync().ok

    trash_dir = vault / ".trash"
    trash_dir.mkdir()
    secret_file.rename(trash_dir / "secret.md")

    hub_res = service.recall("Hub Station valve details", limit=5)
    assert all(e.memory_id != "mem-secret" for e in hub_res.evidence)

    old_res = service.recall("mem-old")
    assert all(e.memory_id != "mem-secret" for e in old_res.evidence)

    locked = _write_note(
        vault,
        "Notes/locked.md",
        memory_id="mem-locked",
        title="Locked Note",
        body="Locked beacon QUARTZ-42.",
    )
    assert service.sync().ok
    locked.chmod(0o000)
    try:
        locked_res = service.recall("mem-locked")
        assert all(e.memory_id != "mem-locked" for e in locked_res.evidence)
    finally:
        locked.chmod(0o644)


def test_live_eligibility_allows_symlinked_vault_root(tmp_path: Path) -> None:
    real_vault = tmp_path / "real_vault"
    real_vault.mkdir()
    link_vault = tmp_path / "link_vault"
    link_vault.symlink_to(real_vault)
    _write_note(
        real_vault,
        "Notes/ok.md",
        memory_id="mem-ok",
        title="Symlink Root Note",
        body="Amber signal 77.",
    )

    settings = Settings(
        memory_root=link_vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    assert service.sync().ok
    res = service.recall("mem-ok")
    assert [e.memory_id for e in res.evidence] == ["mem-ok"]


def test_superseded_title_equals_bare_identifier_redirects_both_forms(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    service = MemoryService(settings)
    _write_note(
        vault,
        "Notes/old_rw.md",
        memory_id="mem-old-rw",
        title="RW-520",
        body="Old RW-520 value is CYAN.",
        status="superseded",
        extra=["superseded_by: mem-new-rw"],
    )
    _write_note(
        vault,
        "Notes/new_rw.md",
        memory_id="mem-new-rw",
        title="RW-520 Current",
        body="Current RW-520 value is AMBER.",
    )
    assert service.sync().ok

    bare = service.recall("RW-520")
    punct = service.recall("RW-520?")
    assert bare.evidence[0].memory_id == "mem-new-rw"
    assert punct.evidence[0].memory_id == "mem-new-rw"

    hist = service.recall("mem-old-rw", status="superseded")
    assert hist.evidence[0].memory_id == "mem-old-rw"


# ---------------------------------------------------------------------------
# Round 4b (G1): Tokenizer-measured reranker window with neighbor note sections
# ---------------------------------------------------------------------------


class _WhitespaceTokenizer:
    """Deterministic mock tokenizer implementing HuggingFace-style offsets."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        truncation: bool = False,
    ) -> dict[str, list]:
        import re

        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = list(range(len(offsets)))
        out: dict[str, list] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def test_document_text_fills_token_budget_with_matched_section_then_neighbors() -> None:
    hit = SearchHit(
        memory_id="mem-short",
        source_id="core",
        path="core/Notes/idempotency.md",
        title="Idempotency Decision",
        heading="Decision",
        text="## Decision\nUse request key dedup.",
        score=0.5,
        segment_id="mem-short#c1",
    )
    tok = _WhitespaceTokenizer()
    neighbor_sections = [
        "## Context\nDuplicate retries caused double charges during gateway timeouts.",
        "## Followup\nMonitor retry rate weekly.",
    ]
    rendered = document_text(
        hit,
        query="why did retries charge twice",
        tokenizer=tok,
        max_tokens=40,
        neighbor_sections=neighbor_sections,
    )
    assert "Use request key dedup." in rendered
    assert "Duplicate retries caused double charges" in rendered
    # Matched section stays ahead of appended neighbor sections; the CrossEncoder truncates the tail.
    assert rendered.index("Use request key dedup.") < rendered.index("Duplicate retries caused")


def test_document_text_tokenizer_centers_dense_table_without_char_guesses() -> None:
    rows = "\n".join(f"| {i} | {i + 1} | {i + 2} | {i + 3} |" for i in range(90))
    body = rows + "\n| 99 | release | code | MAGENTA |"
    hit = SearchHit(
        memory_id="mem-table",
        source_id="core",
        path="core/Notes/table.md",
        title="Release Table",
        heading="Table",
        text=body,
        score=0.5,
    )
    tok = _WhitespaceTokenizer()
    rendered = document_text(
        hit,
        query="What is the release code?",
        tokenizer=tok,
        max_tokens=60,
    )
    assert "MAGENTA" in rendered
    assert len(tok(rendered)["input_ids"]) + len(tok("What is the release code?")["input_ids"]) + 4 <= 60


def test_document_text_falls_back_to_char_budget_without_tokenizer() -> None:
    body = ("filler words " * 250) + "target token MAGENTA here"
    hit = SearchHit(
        memory_id="mem-long",
        source_id="core",
        path="core/Notes/long.md",
        title="Long Note",
        heading="Body",
        text=body,
        score=0.5,
    )
    rendered = document_text(hit, query="target token MAGENTA")
    assert "MAGENTA" in rendered
    assert len(rendered) <= 2000


def test_document_text_surfaces_tokenizer_fallback_and_handles_unicode_casefold() -> None:
    class _SlowTokenizer:
        is_fast = False

        def __call__(self, *args, **kwargs):
            raise NotImplementedError("slow tokenizer has no offset mapping")

    class _BrokenTokenizer:
        is_fast = True

        def __call__(self, *args, **kwargs):
            raise RuntimeError("broken tokenizer")

    hit = SearchHit(
        memory_id="mem-bpe",
        source_id="core",
        path="core/Notes/bpe.md",
        title="Title",
        heading="Sec",
        text="short matched body",
        score=0.5,
    )
    # Broken tokenizer records a visible fallback warning instead of failing silently.
    errors: list[str] = []
    fallback = document_text(hit, query="short", tokenizer=_BrokenTokenizer(), max_tokens=25, errors=errors)
    assert "short matched body" in fallback
    assert errors and "tokenizer window fallback" in errors[0]

    # Slow tokenizer records a fallback warning on RerankOutcome.
    class _SlowReranker:
        name = "fake"
        max_length = 25
        tokenizer = _SlowTokenizer()

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [float(i) for i in range(len(documents))]

    outcome = rerank_hits(
        "short",
        [hit, SearchHit(memory_id="mem-bpe-2", source_id="core", path="core/Notes/b2.md", title="T2", heading="S", text="other", score=0.4)],
        _SlowReranker(),
        depth=5,
        limit=2,
    )
    assert outcome.warnings and "slow tokenizer" in outcome.warnings[0]

    # Unicode length-expanding casefold ('ß' -> 'ss') must not shift match offsets.
    sharp_body = ("straße " * 200) + "TARGET_VALUE " + ("filler " * 200)
    sharp_hit = SearchHit(
        memory_id="mem-sharp",
        source_id="core",
        path="core/Notes/sharp.md",
        title="Sharp",
        heading="Body",
        text=sharp_body,
        score=0.5,
    )
    sharp_rendered = document_text(
        sharp_hit,
        query="TARGET_VALUE",
        tokenizer=_WhitespaceTokenizer(),
        max_tokens=30,
    )
    assert "TARGET_VALUE" in sharp_rendered


def test_expand_context_preserves_same_heading_continuation_when_prior_section_exists(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    body = (
        "## Intro\nShort overview.\n\n"
        "## Long Section\n"
        + " ".join(f"step{i:04d}" for i in range(215))
        + "\nSPLIT_ANSWER_MARKER_END\n"
        + "trailing detail " * 30
    )
    _write_note(vault, "Notes/long_sec.md", memory_id="mem-ls", title="Long Sec", body=body)
    service = MemoryService(settings)
    assert service.sync().ok
    res = service.recall("step0210 step0212 step0214", limit=1)
    assert len(res.evidence) == 1
    assert "SPLIT_ANSWER_MARKER_END" in res.evidence[0].text


def test_lazy_graph_eligibility_blocks_revoked_chain_and_preserves_scope_and_case(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    # Chain A -> B -> C with distinct scopes so A and C are only connected via B.
    _write_note(
        vault,
        "MixedCase/NoteA.md",
        memory_id="mem-a",
        title="Alpha MixedCase Note",
        body="Alpha anchor note.",
        extra=[
            "related:",
            "  - mem-b",
            "scope_kind: project",
            "scope_id: alpha-only",
        ],
    )
    note_b = _write_note(
        vault,
        "MixedCase/NoteB.md",
        memory_id="mem-b",
        title="Middle MixedCase Note",
        body="Middle bridge note.",
        extra=[
            "related:",
            "  - mem-c",
            "scope_kind: project",
            "scope_id: beta-only",
        ],
    )
    _write_note(
        vault,
        "MixedCase/NoteC.md",
        memory_id="mem-c",
        title="Gamma MixedCase Note",
        body="Confidential tail marker QUARTZ-TAIL.",
        extra=["scope_kind: project", "scope_id: gamma-only"],
    )
    # Separate pair sharing a scope node to confirm empty-path scope nodes still connect.
    _write_note(
        vault,
        "Shared/LeftNote.md",
        memory_id="mem-left",
        title="Left Scoped Note",
        body="Scoped left note.",
        extra=["scope_kind: project", "scope_id: shared-hub"],
    )
    _write_note(
        vault,
        "Shared/RightNote.md",
        memory_id="mem-right",
        title="Right Scoped Note",
        body="Scoped right note.",
        extra=["scope_kind: project", "scope_id: shared-hub"],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    source_roots = {
        source.source_id: source.root for source in settings.memory_sources
    }
    seen_paths: list[str] = []

    def tracking_filter(raw: str) -> bool:
        seen_paths.append(raw)
        return MemoryService._check_markdown_path_eligible(raw, source_roots)

    # Baseline before revocation: path A -> B -> C exists and preserves original case.
    before = service.engine.path("mem-a", "mem-c", path_filter=tracking_filter)
    assert before["found"] is True
    assert "core/MixedCase/NoteA.md" in seen_paths
    assert "core/MixedCase/NoteB.md" in seen_paths
    assert "core/MixedCase/NoteC.md" in seen_paths

    def _assert_revoked_blocked() -> None:
        res = service.recall("mem-a")
        assert res.evidence and res.evidence[0].memory_id == "mem-a"
        dumped = res.model_dump_json()
        assert "NoteB" not in dumped
        assert "NoteC" not in dumped
        assert "Middle MixedCase Note" not in dumped
        assert "Gamma MixedCase Note" not in dumped
        assert "mem-b" not in dumped
        assert "mem-c" not in dumped

        path_ac = service.engine.path("mem-a", "mem-c", path_filter=tracking_filter)
        assert path_ac["found"] is False
        assert path_ac.get("path", []) == []

        path_ab = service.engine.path("mem-a", "mem-b", path_filter=tracking_filter)
        assert path_ab == {"found": False, "missing": ["mem-b"]}

        # Scope node still bridges eligible notes in the shared scope.
        path_shared = service.engine.path(
            "mem-left", "mem-right", path_filter=tracking_filter
        )
        assert path_shared["found"] is True
        assert any(step["target_path"] == "" for step in path_shared["path"])

    # 1. Revoke B by moving into .trash/ post-sync.
    trash_dir = vault / ".trash"
    trash_dir.mkdir()
    trashed_b = trash_dir / "NoteB.md"
    note_b.rename(trashed_b)
    _assert_revoked_blocked()

    # 2. Revoke B by replacing with a symlink post-sync.
    outside_b = tmp_path / "outside_b.md"
    trashed_b.rename(outside_b)
    note_b.symlink_to(outside_b)
    _assert_revoked_blocked()

    # 3. Revoke B by chmod 000 post-sync.
    note_b.unlink()
    outside_b.rename(note_b)
    note_b.chmod(0o000)
    try:
        _assert_revoked_blocked()
    finally:
        note_b.chmod(0o644)


def test_lazy_graph_eligibility_bounds_check_count_in_large_scope(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault,
        "Hub/Anchor.md",
        memory_id="mem-anchor",
        title="Anchor Beacon",
        body="Anchor beacon unique marker HELIOS-771.",
        extra=["scope_kind: project", "scope_id: big-scope"],
    )
    for idx in range(210):
        _write_note(
            vault,
            f"Hub/Note_{idx:03d}.md",
            memory_id=f"mem-n-{idx:03d}",
            title=f"Routine Note {idx:03d}",
            body=f"Routine filler entry {idx:03d} in the shared project.",
            extra=["scope_kind: project", "scope_id: big-scope"],
        )
    service = MemoryService(settings)
    assert service.sync().ok

    real_check = MemoryService._check_markdown_path_eligible
    calls: list[str] = []

    def counted_check(indexed_path: str, source_roots: dict[str, Path]) -> bool:
        calls.append(indexed_path)
        return real_check(indexed_path, source_roots)

    source_roots = {
        source.source_id: source.root for source in settings.memory_sources
    }

    def filter_fn(raw: str) -> bool:
        return counted_check(raw, source_roots)

    # Direct engine.neighbors() with tight limits (as service.py passes for ranked/exact).
    calls.clear()
    pkt_one = service.engine.neighbors(
        "mem-anchor", depth=2, limit=1, path_filter=filter_fn
    )
    assert pkt_one["found"] is True
    assert len(pkt_one["graph_neighbors"]) == 1
    assert len(calls) <= 2
    assert len(calls) <= 5

    calls.clear()
    pkt_six = service.engine.neighbors(
        "mem-anchor", depth=2, limit=6, path_filter=filter_fn
    )
    assert pkt_six["found"] is True
    assert len(pkt_six["graph_neighbors"]) == 6
    assert len(calls) <= 8
    assert len(calls) <= 10

    # Exact recall on a 211-note scope must not scan the vault.
    calls.clear()
    with patch.object(
        MemoryService, "_check_markdown_path_eligible", staticmethod(counted_check)
    ):
        exact = service.recall("mem-anchor")
    assert exact.intent == "exact"
    assert exact.evidence and exact.evidence[0].memory_id == "mem-anchor"
    # Default neighbors(limit=20) checks at most ~20 paths; service.py tightens to limit=6 (<=10).
    assert len(calls) <= 25

    # Ranked recall: count calls inside engine.neighbors() specifically, and confirm
    # total checks stay far below the 211-note vault size.
    neighbor_calls: list[str] = []
    real_neighbors = RetrievalEngine.neighbors

    def wrapped_neighbors(self_engine, *args, **kwargs):
        before = len(calls)
        try:
            return real_neighbors(self_engine, *args, **kwargs)
        finally:
            neighbor_calls.extend(calls[before:])

    calls.clear()
    with (
        patch.object(
            MemoryService, "_check_markdown_path_eligible", staticmethod(counted_check)
        ),
        patch.object(RetrievalEngine, "neighbors", wrapped_neighbors),
    ):
        ranked = service.recall("HELIOS-771 beacon", limit=5)
    assert ranked.evidence and ranked.evidence[0].memory_id == "mem-anchor"
    # Default neighbors(limit=20) checks at most ~20 paths; service.py tightens to limit=1 (<=5).
    assert len(neighbor_calls) <= 25
    assert len(calls) < 80
