from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

import ai_memory_mcp.retrieval as retrieval_module
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactSearchHit,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import connect_artifact_db, migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import SCHEMA_VERSION, build_index
from ai_memory_mcp.models import EvidencePacket, ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine, merge_artifact_evidence
from ai_memory_mcp.text import parse_document


def test_rrf_normalization_and_no_intent_expansions(tmp_path: Path) -> None:
    assert not hasattr(retrieval_module, "_intent_expansions")
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Alpha.md").write_text(
        "---\nmemory_id: mem-alpha\ntitle: Alpha\nstatus: active\n---\n# Alpha\n\nAlpha note.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    hits = [
        SearchHit(
            memory_id=f"mem-{rank}",
            source_id="core",
            path=f"core/Note-{rank}.md",
            title=f"Note {rank}",
            heading="",
            text="sample",
            score=1.0 / rank,
        )
        for rank in range(1, 21)
    ]
    fused = engine._fuse({"lexical": hits, "semantic": hits, "graph": []})
    by_id = {hit.memory_id: hit for hit in fused}

    # The hashed provider is a correlated copy of the lexical channel, so its
    # semantic vote has a lower weight. The normalization keeps nominal weights.
    hashed_weight = retrieval_module.HASHED_SEMANTIC_WEIGHT
    assert by_id["mem-1"].score == pytest.approx((1.0 + hashed_weight) / 2.04)
    assert 0.0 <= by_id["mem-20"].score < by_id["mem-1"].score
    assert (by_id["mem-1"].score - by_id["mem-20"].score) > 0.15

    # Graph-only hit must stay <= 0.02 and never inflate to 1.00.
    graph_only = engine._fuse({"lexical": [], "semantic": [], "graph": [hits[0]]})
    assert graph_only[0].score <= 0.02

    # Full three-retriever agreement at rank 1 reaches the highest score.
    all_three = engine._fuse({"lexical": hits, "semantic": hits, "graph": hits})
    all_by_id = {hit.memory_id: hit for hit in all_three}
    assert all_by_id["mem-1"].score == pytest.approx((1.04 + hashed_weight) / 2.04)
    assert all_by_id["mem-1"].score <= 1.0


def test_tiered_two_band_recall_triggers_and_hygiene(
    artifact_settings: Settings,
) -> None:
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    distilled_packet = EvidencePacket(
        query="deployment procedure",
        answer_status="answered",
        results=[
            SearchHit(
                memory_id="mem-deploy",
                source_id="core",
                path="core/Deploy.md",
                title="Deployment procedure",
                heading="Steps",
                text="Run the standard deployment procedure.",
                score=0.9,
                updated="2026-08-01",
            )
        ],
        plan={"retrievers": ["lexical", "semantic", "graph"]},
        diagnostics={},
    )
    stale_raw = ArtifactSearchHit(
        artifact_id="raw-old",
        artifact_uri="artifact://message/raw-old",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        parent_artifact_uri="artifact://conversation/conv-1",
        author_name="Alex Rivera",
        text="Old deployment procedure discussion.",
        occurred_at=datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc),
        score=0.95,
    )
    # Without any trigger, answered distilled query keeps only Band 1.
    no_trigger = merge_artifact_evidence(
        "deployment procedure",
        distilled_packet,
        [stale_raw],
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    assert [hit.memory_id for hit in no_trigger.results] == ["mem-deploy"]

    # Temporal/chat trigger surfaces distilled first, then up to 2 deduplicated non-bot raw leads.
    duplicate_raw = ArtifactSearchHit(
        artifact_id="raw-dup",
        artifact_uri="artifact://message/raw-dup",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        parent_artifact_uri="artifact://conversation/conv-1",
        author_name="Alex Rivera",
        text="Old deployment procedure discussion.",
        occurred_at=datetime(2026, 7, 1, 10, 1, tzinfo=timezone.utc),
        score=0.94,
    )
    bot_echo = ArtifactSearchHit(
        artifact_id="raw-bot",
        artifact_uri="artifact://message/raw-bot",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="ai-memory-bot",
        text="[ai-memory-bot] Automatic sync summary.",
        occurred_at=datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
        score=0.99,
    )
    second_raw = ArtifactSearchHit(
        artifact_id="raw-2",
        artifact_uri="artifact://message/raw-2",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        parent_artifact_uri="artifact://conversation/conv-2",
        author_name="Jordan Lee",
        text="Yesterday we adjusted the deployment procedure timeout.",
        occurred_at=datetime(2026, 8, 9, 9, 0, tzinfo=timezone.utc),
        score=0.90,
    )
    third_raw = ArtifactSearchHit(
        artifact_id="raw-3",
        artifact_uri="artifact://message/raw-3",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        parent_artifact_uri="artifact://conversation/conv-3",
        author_name="Sam Patel",
        text="Another distinct deployment procedure note.",
        occurred_at=datetime(2026, 8, 8, 9, 0, tzinfo=timezone.utc),
        score=0.80,
    )
    triggered = merge_artifact_evidence(
        "what was said in chat yesterday about deployment procedure",
        distilled_packet,
        [bot_echo, stale_raw, duplicate_raw, second_raw, third_raw],
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    # The query asks what was said in chat, so the chat leads come first and
    # the distilled note follows them.
    assert triggered.results[0].evidence_class != "distilled"
    assert "mem-deploy" in [hit.memory_id for hit in triggered.results]
    raw_ids = [
        hit.memory_id
        for hit in triggered.results
        if hit.evidence_class != "distilled"
    ]
    assert "raw-bot" not in raw_ids
    assert len(raw_ids) == 2

    # Newer raw hit than distilled updated timestamp also triggers Band 2.
    newer_triggered = merge_artifact_evidence(
        "deployment procedure",
        distilled_packet,
        [second_raw],
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    assert [hit.memory_id for hit in newer_triggered.results] == [
        "mem-deploy",
        "raw-2",
    ]


def test_artifact_unchanged_skips_batch_event_rows_and_author_index_exists(
    artifact_settings: Settings,
) -> None:
    migrate_artifact_db(artifact_settings)
    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as conn:
        indexes = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
    assert "idx_artifacts_author_name" in indexes

    def make_batch(batch_id: str) -> ParsedArtifactBatch:
        event = ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "msg-1",
                "source_updated_at": "2026-01-02T10:00:00Z",
                "payload": ArtifactPayload(
                    text="Repeatable artifact event.",
                    occurred_at="2026-01-02T10:00:00Z",
                    content_format="plain",
                ),
            }
        )
        manifest = ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-01-02T10:00:00Z",
                "event_count": 1,
            }
        )
        return ParsedArtifactBatch(
            manifest=manifest,
            events=[event],
            input_sha256=(batch_id * 64)[:64],
        )

    store = ArtifactStore(artifact_settings)
    first = store.apply_batch(make_batch("batch-first"))
    second = store.apply_batch(make_batch("batch-second"))
    assert first.accepted == 1
    assert second.unchanged == 1

    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as conn:
        rows = conn.execute(
            "SELECT disposition FROM artifact_batch_events WHERE batch_id = ?",
            ("batch-second",),
        ).fetchall()
    assert rows == []


@pytest.mark.parametrize(
    ("raw_status", "expected"),
    [
        ("active", "active"),
        ("needs-review", "needs-review"),
        ("superseded", "superseded"),
        ("archived", "archived"),
        ("draft", "active"),
        ("living-document", "active"),
        ("in-progress", "active"),
        ("completed", "active"),
        ("current", "active"),
        ("published", "active"),
        ("verified", "active"),
        ("open", "active"),
        ("unknown-custom", "active"),
    ],
)
def test_parse_document_normalizes_status(
    tmp_path: Path,
    raw_status: str,
    expected: str,
) -> None:
    note = tmp_path / "Note.md"
    note.write_text(
        f"---\nmemory_id: mem-status\ntitle: Status Note\nstatus: {raw_status}\n---\n# Status Note\n\nBody.\n",
        encoding="utf-8",
    )
    doc = parse_document(note, tmp_path)
    assert doc.status == expected


def test_supersedes_redirect_forward_reverse_and_cycle_safe(
    tmp_path: Path,
) -> None:
    assert SCHEMA_VERSION == 17
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "OldPolicy.md").write_text(
        "---\nmemory_id: mem-old\ntitle: Old Policy\nstatus: active\n"
        "superseded_by: mem-new\n---\n# Old Policy\n\nLegacy cobalt protocol guide.\n",
        encoding="utf-8",
    )
    (vault / "NewPolicy.md").write_text(
        "---\nmemory_id: mem-new\ntitle: New Policy\nstatus: active\n"
        "supersedes:\n  - mem-old\n  - mem-legacy-rev\n---\n# New Policy\n\nModern replacement protocol.\n",
        encoding="utf-8",
    )
    (vault / "LegacyReverse.md").write_text(
        "---\nmemory_id: mem-legacy-rev\ntitle: Legacy Reverse\nstatus: active\n"
        "---\n# Legacy Reverse\n\nReverse amber token guide.\n",
        encoding="utf-8",
    )
    (vault / "CycleA.md").write_text(
        "---\nmemory_id: mem-cycle-a\ntitle: Cycle A\nstatus: active\n"
        "superseded_by: mem-cycle-b\n---\n# Cycle A\n\nCycle quartz marker.\n",
        encoding="utf-8",
    )
    (vault / "CycleB.md").write_text(
        "---\nmemory_id: mem-cycle-b\ntitle: Cycle B\nstatus: active\n"
        "superseded_by: mem-cycle-a\n---\n# Cycle B\n\nCycle second marker.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    forward = engine.search("Legacy cobalt protocol guide", limit=3)
    assert forward.results[0].memory_id == "mem-new"
    assert "redirected from superseded note" in forward.results[0].reasons

    reverse = engine.search("Reverse amber token guide", limit=3)
    assert reverse.results[0].memory_id == "mem-new"
    assert "redirected from superseded note" in reverse.results[0].reasons

    # Cycle does not hang, does not swap CycleA <-> CycleB, and keeps rank 1 untouched.
    cycled = engine.search("Cycle quartz marker", limit=3)
    assert cycled.results
    assert cycled.results[0].memory_id == "mem-cycle-a"
    assert "redirected from superseded note" not in cycled.results[0].reasons
    assert len({h.memory_id for h in cycled.results}) == len(cycled.results)
