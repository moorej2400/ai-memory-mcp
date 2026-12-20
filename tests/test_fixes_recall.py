"""Regression tests for recall, frontmatter, index, and contradiction fixes."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import constants
from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch
from ai_memory_mcp.artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import load_feedback_rollups, record_feedback
from ai_memory_mcp.index import MemoryIndex, build_index, current_index_path
from ai_memory_mcp.models import ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import parse_document, phrase_in


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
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


# --- Item 1: Contradiction visibility & boost removal ---


def test_feedback_ranking_constants_and_settings_field_removed() -> None:
    assert not hasattr(constants, "FEEDBACK_RANKING_ENABLED")
    assert not hasattr(constants, "FEEDBACK_RELEVANCE_GATE_MIN")
    assert not hasattr(constants, "FEEDBACK_MAX_POSITIVE_BOOST")
    assert "feedback_ranking_enabled" not in Settings.__dataclass_fields__


def test_contradicted_note_visible_without_score_adjustment_in_ranked_and_exact(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alpha Cache.md",
        memory_id="mem-alpha-cache",
        title="Alpha Cache",
        body="Default cache ttl is 300 seconds for alpha responses.",
    )
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 300 seconds for beta responses.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    before = RetrievalEngine(settings).search("default cache ttl 300 seconds", limit=5)
    before_scores = {h.memory_id: h.score for h in before.results}

    record_feedback(
        settings,
        target_id="mem-alpha-cache",
        outcome="validated",
        evidence="src/cache/config.py:42",
        session_id="sess-1",
    )
    record_feedback(
        settings,
        target_id="mem-beta-cache",
        outcome="contradicted",
        evidence="src/cache/config.py:99",
    )

    after = RetrievalEngine(settings).search("default cache ttl 300 seconds", limit=5)
    after_hits = {h.memory_id: h for h in after.results}
    # No feedback boost or penalty alters scores.
    assert after_hits["mem-alpha-cache"].score == pytest.approx(before_scores["mem-alpha-cache"])
    assert after_hits["mem-beta-cache"].score == pytest.approx(before_scores["mem-beta-cache"])
    assert "feedback_delta" not in after_hits["mem-alpha-cache"].signals
    assert "feedback_delta" not in after_hits["mem-beta-cache"].signals
    # Contradiction reason is visible by default without any ranking flag.
    assert "contradicted by external evidence" in after_hits["mem-beta-cache"].reasons
    assert "contradicted by external evidence" not in after_hits["mem-alpha-cache"].reasons

    ranked = service.recall("default cache ttl 300 seconds", limit=5)
    beta_ev = next(item for item in ranked.evidence if item.memory_id == "mem-beta-cache")
    assert "contradicted by external evidence" in beta_ev.reasons
    assert any("contradicted" in w.casefold() for w in ranked.warnings)

    exact = service.recall("mem-beta-cache")
    assert exact.intent == "exact"
    assert "contradicted by external evidence" in exact.evidence[0].reasons
    assert any("contradict" in w.casefold() for w in exact.warnings)

    # Editing the note body auto-clears the contradiction.
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 600 seconds for beta responses.",
    )
    assert service.sync().ok
    cleared_exact = service.recall("mem-beta-cache")
    assert "contradicted by external evidence" not in cleared_exact.evidence[0].reasons
    assert not any("contradict" in w.casefold() for w in cleared_exact.warnings)


def test_exact_recall_surfaces_slice_level_contradiction(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Deploy Guide.md",
        memory_id="mem-deploy-guide",
        title="Deploy Guide",
        body="Overview.\n\n## Rollout\n\nUse canary percentage 5.\n",
    )
    service = MemoryService(settings)
    assert service.sync().ok
    record_feedback(
        settings,
        target_id="mem-deploy-guide",
        slice_id="mem-deploy-guide#rollout",
        outcome="contradicted",
        evidence="ci/deploy.log:15",
    )
    exact = service.recall("mem-deploy-guide")
    assert exact.intent == "exact"
    assert "contradicted by external evidence" in exact.evidence[0].reasons
    assert any("contradict" in w.casefold() for w in exact.warnings)


# --- Item 2: Whole-word phrase_in & quoted-only exact phrase pinning ---


def test_phrase_in_requires_whole_word_boundaries() -> None:
    assert not phrase_in("port", "how to export csv")
    assert not phrase_in("rate limit", "corporate limitations")
    assert phrase_in("port", "use port 8080")
    assert phrase_in("rate limit", "the rate limit is 100")
    assert phrase_in("release v2.3", "release v2.3; cancel v2.30")
    assert not phrase_in("release v2.3", "release v2.30; cancel v2.3")
    assert phrase_in("src/a.py", "open ./src/a.py now")
    assert not phrase_in("src/a.py", "open x/src/a.py now")


def test_exact_phrase_reason_applies_only_to_quoted_phrases() -> None:
    hit = SearchHit(
        memory_id="mem-1",
        source_id="core",
        path="core/Notes/One.md",
        title="One",
        heading="",
        text="Use rate limit 100 on the gateway.",
        score=0.5,
        ranks={"lexical": 1},
    )
    unquoted = RetrievalEngine._rerank_hits(
        "rate limit 100", [hit], 5, datetime(2026, 8, 1, tzinfo=timezone.utc)
    )
    assert "exact phrase" not in unquoted[0].reasons

    hit2 = SearchHit(
        memory_id="mem-1",
        source_id="core",
        path="core/Notes/One.md",
        title="One",
        heading="",
        text="Use rate limit 100 on the gateway.",
        score=0.5,
        ranks={"lexical": 1},
    )
    quoted = RetrievalEngine._rerank_hits(
        '"rate limit 100"', [hit2], 5, datetime(2026, 8, 1, tzinfo=timezone.utc)
    )
    assert "exact phrase" in quoted[0].reasons


# --- Item 4: Relationship shortcut removed ---


def test_relationship_phrasing_runs_normal_search_and_returns_incident_note(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Services/Redis Cache.md",
        memory_id="mem-redis",
        title="Redis Cache",
        body="Redis Cache runs on port 6379.",
    )
    _write_note(
        settings.memory_root,
        "Services/Auth Service.md",
        memory_id="mem-auth",
        title="Auth Service",
        body="Auth Service validates bearer tokens.",
    )
    _write_note(
        settings.memory_root,
        "Incidents/Redis Auth Outage.md",
        memory_id="mem-incident",
        title="Redis Auth Connection Outage",
        body=(
            "Redis Cache failed to connect to Auth Service because the TLS "
            "certificate expired on the mutual auth proxy."
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("Why did Redis Cache fail to connect to Auth Service?", limit=5)
    assert response.intent == "search"
    assert "mem-incident" in {item.memory_id for item in response.evidence}


# --- Item 5: Note-identity route must not drop matching raw artifacts ---


def test_identity_query_returns_note_and_matching_raw_artifacts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Tickets/OPS-404.md",
        memory_id="mem-ops-404",
        title="OPS-404",
        body="OPS-404 tracks the intermittent 502 error on ingress.",
        extra=["identifiers:", "  - OPS-404"],
    )
    batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest(
            schema="ai-memory/artifact-batch@1",
            record="batch",
            source="chat",
            source_instance="sample",
            batch_id="batch-ops-404",
            observed_at="2026-06-01T12:00:00Z",
            event_count=2,
        ),
        events=(
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="conversation",
                operation="upsert",
                external_id="chan-ops",
                source_updated_at="2026-06-01T11:30:00Z",
                payload=ArtifactPayload(title="Ops Channel"),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-ops-404-1",
                parent={"entity": "conversation", "external_id": "chan-ops"},
                source_updated_at="2026-06-01T11:30:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:30:00Z",
                    author=ArtifactActor(name="Sam Patel"),
                    text="OPS-404 root cause was upstream keepalive timeout at 60s.",
                ),
            ),
        ),
        input_sha256="a" * 64,
    )
    ingest_artifact_batch(settings, batch)
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("OPS-404", limit=5)
    assert response.intent == "exact"
    assert response.evidence[0].memory_id == "mem-ops-404"
    memory_ids = {item.memory_id for item in response.evidence}
    assert "mem-ops-404" in memory_ids
    assert any(item.evidence_class in {"raw", "burst"} and "OPS-404" in item.text for item in response.evidence)


# --- Item 7: Frontmatter parse errors & per-file isolation ---


def test_malformed_frontmatter_raises_value_error(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    bad_yaml = vault / "BadYaml.md"
    bad_yaml.write_text(
        "---\nstatus: [unclosed\ntitle: Broken\n---\n\n# Broken\n\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid YAML frontmatter"):
        parse_document(bad_yaml, vault)

    non_dict = vault / "ListYaml.md"
    non_dict.write_text(
        "---\n- item1\n- item2\n---\n\n# List\n\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid YAML frontmatter"):
        parse_document(non_dict, vault)


def test_one_bad_note_is_isolated_and_other_notes_still_index_and_publish(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/GoodOne.md",
        memory_id="mem-good-1",
        title="Good One",
        body="First healthy memory about turbine startup.",
    )
    bad_schema = settings.memory_root / "Notes" / "BadSchema.md"
    bad_schema.write_text(
        "---\nschema_version: v2\nmemory_id: mem-bad-schema\ntitle: Bad Schema\n"
        "status: active\n---\n\n# Bad Schema\n\nShould fail cleanly.\n",
        encoding="utf-8",
    )
    bad_yaml = settings.memory_root / "Notes" / "BadYaml.md"
    bad_yaml.write_text(
        "---\nstatus: archived\ntitle: [broken\n---\n\n# Bad Yaml\n\nShould not become active.\n",
        encoding="utf-8",
    )

    service = MemoryService(settings)
    sync = service.sync()
    assert sync.ok is True
    assert sync.index is not None
    assert sync.index.documents == 1
    assert len(sync.index.parse_errors) == 2
    assert {e.path for e in sync.index.parse_errors} == {
        "Notes/BadSchema.md",
        "Notes/BadYaml.md",
    }

    # Good note is searchable; bad YAML note is NOT silently indexed as active.
    res = service.recall("turbine startup", limit=5)
    assert any(item.memory_id == "mem-good-1" for item in res.evidence)
    bad_res = service.recall("Should not become active", limit=5)
    assert not any("BadYaml" in c.path for c in bad_res.citations)

    # Adding another valid note still publishes cleanly while bad notes remain isolated.
    _write_note(
        settings.memory_root,
        "Notes/GoodTwo.md",
        memory_id="mem-good-2",
        title="Good Two",
        body="Second healthy memory about coolant pressure.",
    )
    sync2 = service.sync()
    assert sync2.ok is True
    assert sync2.index is not None
    assert sync2.index.documents == 2
    assert len(sync2.index.parse_errors) == 2
    res2 = service.recall("coolant pressure", limit=5)
    assert any(item.memory_id == "mem-good-2" for item in res2.evidence)


# --- Item 9: needs-review consistency ---


def test_needs_review_notes_included_in_default_recall_with_reason(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Active.md",
        memory_id="mem-active",
        title="Active Deployment Policy",
        body="Deploy window opens at 09:00 UTC on weekdays.",
        status="active",
    )
    _write_note(
        settings.memory_root,
        "Notes/Conflict.md",
        memory_id="mem-conflict",
        title="Conflicting Deployment Policy",
        body="Deploy window opens at 14:00 UTC pending confirmation.",
        status="needs-review",
    )
    _write_note(
        settings.memory_root,
        "Notes/Archived.md",
        memory_id="mem-archived",
        title="Archived Deployment Policy",
        body="Deploy window used to be 03:00 UTC.",
        status="archived",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Default status="active" returns both active and needs-review, excludes archived.
    ranked = service.recall("Deploy window opens UTC", limit=5)
    by_id = {item.memory_id: item for item in ranked.evidence}
    assert "mem-active" in by_id
    assert "mem-conflict" in by_id
    assert "mem-archived" not in by_id
    assert "needs review" in by_id["mem-conflict"].reasons
    assert "needs review" not in by_id["mem-active"].reasons

    # Explicit status="needs-review" returns only needs-review.
    only_review = service.recall("Deploy window opens UTC", status="needs-review", limit=5)
    assert {item.memory_id for item in only_review.evidence} == {"mem-conflict"}
    assert "needs review" in only_review.evidence[0].reasons

    # Exact recall on a needs-review note surfaces reason and warning.
    exact = service.recall("mem-conflict")
    assert exact.intent == "exact"
    assert "needs review" in exact.evidence[0].reasons
    assert any("needs-review" in w for w in exact.warnings)


def test_doc_level_contradiction_visible_even_with_slice_feedback(tmp_path: Path) -> None:
    from ai_memory_mcp.slices import remember_slice

    settings = _settings(tmp_path)
    res = remember_slice(
        settings,
        topic="Gateway Ports",
        heading="Ports",
        claim="Gateway listens on port 8080 for internal traffic.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    record_feedback(
        settings,
        target_id=res["memory_id"],
        outcome="contradicted",
        evidence="src/gateway/config.py:42",
        reason="Port moved to 8443",
        session_id="sess-doc-1",
    )
    record_feedback(
        settings,
        target_id=res["memory_id"],
        slice_id=res["slice_id"],
        outcome="used",
        session_id="sess-slice-1",
    )
    recalled = service.recall("Gateway listens on port 8080 internal traffic", limit=5)
    matching = [ev for ev in recalled.evidence if ev.memory_id == res["memory_id"]]
    assert matching
    assert "contradicted by external evidence" in matching[0].reasons
    assert any("contradicted" in w.casefold() for w in recalled.warnings)


def test_frontmatter_type_error_list_schema_version_does_not_block_other_notes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Good.md",
        memory_id="mem-good-type",
        title="Good Note",
        body="Stable deployment guide for service kappa.",
    )
    bad_path = settings.memory_root / "Notes" / "TypeErr.md"
    bad_path.write_text(
        "---\nschema_version: [2]\nmemory_id: mem-type-err\ntitle: Bad\nstatus: active\n---\n\n# Bad\n",
        encoding="utf-8",
    )
    service = MemoryService(settings)
    sync = service.sync()
    assert sync.ok, sync.errors
    assert sync.index is not None
    assert any("TypeErr.md" in e.path for e in sync.index.parse_errors)
    recalled = service.recall("Stable deployment guide service kappa", limit=5)
    assert any(ev.memory_id == "mem-good-type" for ev in recalled.evidence)


# --- R1: Broken note must not silently degrade every recall or mark index stale ---


def test_broken_note_warns_cleanly_without_stale_or_partial_degradation(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Good.md",
        memory_id="mem-good-r1",
        title="Good Note",
        body="Turbine runs at 300 rpm during steady state.",
    )
    bad_path = settings.memory_root / "Bad.md"
    bad_path.write_text(
        "---\nmemory_id: mem-bad-r1\ntitle: Bad: note: here\nstatus: active\n---\n\n# Bad\n\nBroken.\n",
        encoding="utf-8",
    )
    service = MemoryService(settings)
    sync = service.sync()
    assert sync.ok is True
    assert sync.errors == []
    assert sync.index is not None
    assert len(sync.index.parse_errors) == 1
    assert any("Bad.md" in w for w in sync.warnings)

    # Second sync with no file edits hits fast-path and STILL surfaces parse_errors + warnings.
    sync_repeat = service.sync()
    assert sync_repeat.ok is True
    assert sync_repeat.index is not None
    assert len(sync_repeat.index.parse_errors) == 1
    assert sync_repeat.index.parse_errors[0].path == "Bad.md"
    assert any("Bad.md" in w for w in sync_repeat.warnings)

    # Status is healthy (not stale), and surfaces the short warning naming Bad.md.
    status = service.status()
    assert status.index.stale is False
    assert status.ok is True
    assert any("Bad.md" in w for w in status.warnings)

    # Ranked recall stays execution="complete", no markdown_stale, with warning naming Bad.md.
    ranked = service.recall("Turbine runs at 300 rpm", limit=5)
    assert ranked._execution_state.execution == "complete"
    assert "markdown_stale" not in ranked._execution_state.reason_codes
    assert not any("Canonical Markdown is newer" in w for w in ranked.warnings)
    assert any("Bad.md" in w for w in ranked.warnings)

    # Exact recall also stays execution="complete", no markdown_stale, with warning naming Bad.md.
    exact = service.recall("mem-good-r1", limit=5)
    assert exact.intent == "exact"
    assert exact._execution_state.execution == "complete"
    assert "markdown_stale" not in exact._execution_state.reason_codes
    assert not any("Canonical Markdown is newer" in w for w in exact.warnings)
    assert any("Bad.md" in w for w in exact.warnings)

    # Editing another valid note while Bad.md is untouched keeps Bad.md recorded cleanly.
    _write_note(
        settings.memory_root,
        "GoodTwo.md",
        memory_id="mem-good-r1-2",
        title="Good Two",
        body="Backup generator starts at 150 rpm.",
    )
    sync_inc = service.sync()
    assert sync_inc.ok is True
    assert sync_inc.index is not None
    assert len(sync_inc.index.parse_errors) == 1
    assert any("Bad.md" in w for w in sync_inc.warnings)
    assert MemoryIndex(settings).canonical_stale() is False

    # Fixing Bad.md immediately marks canonical_stale() True until synced.
    _write_note(
        settings.memory_root,
        "Bad.md",
        memory_id="mem-bad-r1",
        title="Fixed Note",
        body="Fixed body content.",
    )
    assert MemoryIndex(settings).canonical_stale() is True
    sync_fixed = service.sync()
    assert sync_fixed.ok is True
    assert sync_fixed.warnings == []
    assert sync_fixed.index is not None
    assert sync_fixed.index.parse_errors == []
    fixed_status = service.status()
    assert fixed_status.ok is True
    assert fixed_status.index.stale is False
    assert fixed_status.warnings == []
    fixed_recall = service.recall("Turbine runs at 300 rpm", limit=5)
    assert not any("Bad.md" in w for w in fixed_recall.warnings)


def test_removing_broken_note_marks_index_stale_until_synced(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Good.md",
        memory_id="mem-good-rm",
        title="Good Note",
        body="Steady turbine metrics.",
    )
    bad_path = settings.memory_root / "Bad.md"
    bad_path.write_text(
        "---\ntitle: Bad: note: here\n---\n\nBroken.\n",
        encoding="utf-8",
    )
    service = MemoryService(settings)
    assert service.sync().ok is True
    assert MemoryIndex(settings).canonical_stale() is False
    # Move broken note out of the vault (recoverable archive outside vault).
    archive = tmp_path / "archive"
    archive.mkdir()
    bad_path.rename(archive / "Bad.md")
    assert MemoryIndex(settings).canonical_stale() is True
    sync_after = service.sync()
    assert sync_after.ok is True
    assert sync_after.warnings == []
    assert service.status().warnings == []


# --- R4: Exact route must not be skipped for unrelated chat FTS matches ---


def test_exact_route_not_skipped_by_common_word_chat_fts_hits(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Kiln Schedule.md",
        memory_id="mem-kiln-schedule",
        title="Kiln Schedule",
        body="Kiln firing runs Tuesday at 06:00 UTC.",
    )
    _write_note(
        settings.memory_root,
        "Tickets/OPS-404.md",
        memory_id="mem-ops-404-r4",
        title="OPS-404",
        body="OPS-404 tracks ingress 502 timeouts.",
        extra=["identifiers:", "  - OPS-404"],
    )
    batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest(
            schema="ai-memory/artifact-batch@1",
            record="batch",
            source="chat",
            source_instance="sample",
            batch_id="batch-r4-chat",
            observed_at="2026-06-01T12:00:00Z",
            event_count=3,
        ),
        events=(
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="conversation",
                operation="upsert",
                external_id="chan-general",
                source_updated_at="2026-06-01T11:30:00Z",
                payload=ArtifactPayload(title="General"),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-common-1",
                parent={"entity": "conversation", "external_id": "chan-general"},
                source_updated_at="2026-06-01T11:30:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:30:00Z",
                    author=ArtifactActor(name="Alex"),
                    text="Can someone get the updated schedule for next week?",
                ),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-ops-404",
                parent={"entity": "conversation", "external_id": "chan-general"},
                source_updated_at="2026-06-01T11:35:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:35:00Z",
                    author=ArtifactActor(name="Sam"),
                    text="OPS-404 was triggered by keepalive timeout at 60s.",
                ),
            ),
        ),
        input_sha256="c" * 64,
    )
    ingest_artifact_batch(settings, batch)
    service = MemoryService(settings)
    assert service.sync().ok is True

    # Common words like "get" and "schedule" match chat FTS, but title lookups MUST use exact route.
    for query in ("Kiln Schedule", "get Kiln Schedule"):
        res = service.recall(query, limit=5)
        assert res._diagnostics["route"] == "exact", f"{query!r} should take exact route"
        assert res.intent == "exact"
        assert res.evidence[0].memory_id == "mem-kiln-schedule"

    # Identifier present in both note and chat takes the exact route with note
    # first and appends matching chat messages.
    id_res = service.recall("OPS-404", limit=5)
    assert id_res.evidence[0].memory_id == "mem-ops-404-r4"
    assert "mem-ops-404-r4" in {ev.memory_id for ev in id_res.evidence}
    assert any(ev.evidence_class in {"raw", "burst"} and "OPS-404" in ev.text for ev in id_res.evidence)


def test_r1_compact_status_and_multi_source_parse_warning(tmp_path: Path) -> None:
    """R1 review fix: compact memory_status includes warnings and multi-source warnings include source_id."""
    import asyncio
    from dataclasses import replace
    from ai_memory_mcp.config import MemorySource
    from ai_memory_mcp.server import create_server

    base = _settings(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    _write_note(base.memory_root, "Good.md", memory_id="mem-good-ms", title="Good Note", body="Healthy note.")
    (docs_root / "Broken.md").write_text(
        "---\nmemory_id: mem-broken-ms\ntitle: Bad: note: here\n---\n\n# Bad\n",
        encoding="utf-8",
    )
    settings = replace(base, retrieval_sources=(MemorySource("docs", docs_root),))
    svc = MemoryService(settings)
    sync_res = svc.sync()
    assert sync_res.ok is True
    assert any("docs/Broken.md" in w for w in sync_res.warnings)

    srv = create_server(settings)
    raw = asyncio.run(srv.call_tool("memory_status", {"compact": True}))
    payload = raw[1] if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict) else raw
    if not isinstance(payload, dict):
        import json
        payload = json.loads(raw[0].text)
    assert payload["ok"] is True
    assert payload["index_stale"] is False
    assert any("docs/Broken.md" in w for w in payload["warnings"])


def test_e1_bare_identifier_keeps_single_note_first_and_appends_chat(tmp_path: Path) -> None:
    """E1: bare identifier (ticket or UPPER_SNAKE error code) with one note and chat puts note first, then chat."""
    settings = _settings(tmp_path)
    migrate_artifact_db(settings)
    _write_note(
        settings.memory_root,
        "Runbooks/Ledger Skew.md",
        memory_id="mem-skew-runbook",
        title="Ledger Skew Runbook",
        body="Use this runbook when posting rejects with `E_LEDGER_SKEW`.",
    )
    _write_note(
        settings.memory_root,
        "Incidents/Ops404.md",
        memory_id="mem-ops-404-e1",
        title="Gateway Outage",
        body="Incident OPS-404 caused a 502 spike on ingress.",
    )
    _write_note(
        settings.memory_root,
        "Incidents/Multi1.md",
        memory_id="mem-multi-1",
        title="Primary Incident",
        body="Shared reference MULTI-77 on primary node.",
    )
    _write_note(
        settings.memory_root,
        "Incidents/Multi2.md",
        memory_id="mem-multi-2",
        title="Secondary Incident",
        body="Shared reference MULTI-77 on replica node.",
    )
    batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest(
            schema="ai-memory/artifact-batch@1",
            record="batch",
            source="chat",
            source_instance="e1-test",
            batch_id="batch-e1-1",
            observed_at="2026-06-01T12:00:00Z",
            event_count=4,
        ),
        events=(
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="conversation",
                operation="upsert",
                external_id="chan-ops-e1",
                source_updated_at="2026-06-01T11:00:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:00:00Z",
                    title="Ops Channel",
                ),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-skew-1",
                parent={"entity": "conversation", "external_id": "chan-ops-e1"},
                source_updated_at="2026-06-01T11:30:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:30:00Z",
                    author=ArtifactActor(name="Alex"),
                    text="E_LEDGER_SKEW fired again on shard 3 after restart.",
                ),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-ops-404-e1",
                parent={"entity": "conversation", "external_id": "chan-ops-e1"},
                source_updated_at="2026-06-01T11:35:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:35:00Z",
                    author=ArtifactActor(name="Sam"),
                    text="OPS-404 was triggered by keepalive timeout at 60s.",
                ),
            ),
            ArtifactEvent(
                schema="ai-memory/artifact-event@1",
                record="event",
                entity="message",
                operation="upsert",
                external_id="msg-multi-77",
                parent={"entity": "conversation", "external_id": "chan-ops-e1"},
                source_updated_at="2026-06-01T11:40:00Z",
                payload=ArtifactPayload(
                    occurred_at="2026-06-01T11:40:00Z",
                    author=ArtifactActor(name="Pat"),
                    text="MULTI-77 also seen in chat.",
                ),
            ),
        ),
        input_sha256="d" * 64,
    )
    ingest_artifact_batch(settings, batch)
    service = MemoryService(settings)
    assert service.sync().ok is True

    # Single eligible note + chat for UPPER_SNAKE error code: note first, chat follows.
    # Use a fresh message timestamp (after the note) so recency would otherwise
    # let ranked search promote the chat hit above the runbook note.
    skew_res = service.recall("E_LEDGER_SKEW", limit=5)
    assert skew_res._diagnostics["route"] == "exact"
    assert skew_res.evidence[0].memory_id == "mem-skew-runbook"
    assert skew_res.evidence[0].evidence_class == "distilled"
    assert any(
        ev.evidence_class in {"raw", "burst"} and "E_LEDGER_SKEW" in ev.text
        for ev in skew_res.evidence[1:]
    )

    # Lowercase lookup of UPPER_SNAKE_CASE identifier still appends matching chat.
    skew_lower = service.recall("e_ledger_skew", limit=5)
    assert skew_lower._diagnostics["route"] == "exact"
    assert skew_lower.evidence[0].memory_id == "mem-skew-runbook"
    assert any(
        ev.evidence_class in {"raw", "burst"} and "E_LEDGER_SKEW" in ev.text
        for ev in skew_lower.evidence[1:]
    )

    # Single eligible note + chat for ticket ID: note first, chat follows.
    ops_res = service.recall("OPS-404", limit=5)
    assert ops_res._diagnostics["route"] == "exact"
    assert ops_res.evidence[0].memory_id == "mem-ops-404-e1"
    assert ops_res.evidence[0].evidence_class == "distilled"
    assert any(
        ev.evidence_class in {"raw", "burst"} and "OPS-404" in ev.text
        for ev in ops_res.evidence[1:]
    )

    # Multiple notes holding the same identifier keep ranked search (not exact route).
    multi_res = service.recall("MULTI-77", limit=5)
    assert multi_res._diagnostics["route"] == "search"
    ids = {ev.memory_id for ev in multi_res.evidence}
    assert {"mem-multi-1", "mem-multi-2"}.issubset(ids)
