from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import (
    compute_feedback_adjustment,
    load_feedback_rollups,
    record_feedback,
)
from ai_memory_mcp.graph_builder import build_memory_graph
from ai_memory_mcp.index import SCHEMA_VERSION, build_index, current_index_path
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.retrieval import MAX_SLICES_PER_DOC, RetrievalEngine
from ai_memory_mcp.server import create_server
from ai_memory_mcp.slices import read_memory_note, remember_slice
from ai_memory_mcp.wikilinks import link_target_anchor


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
    )


def _write_note(
    vault: Path,
    relative_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    related: list[str] | None = None,
) -> Path:
    path = vault / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "domain: work",
        "status: active",
        "created: 2026-01-01",
        "updated: 2026-01-02",
    ]
    if related:
        lines.append("related:")
        lines.extend(f"  - {item}" for item in related)
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_schema_v12_slices_table_populated_on_sync(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Service Architecture.md",
        memory_id="mem-service-arch",
        title="Service Architecture",
        body=(
            "## Deployment Pipeline\n"
            "%% slice: id=mem-service-arch#deploy-pipeline kind=procedure status=active %%\n"
            "Deploy service alpha using canary rollout with health checks.\n\n"
            "## Rollback Procedure\n"
            "%% slice: id=mem-service-arch#rollback kind=procedure status=superseded superseded_by=mem-service-arch#deploy-pipeline %%\n"
            "Old rollback steps for legacy cluster.\n\n"
            "### Health Probes\n"
            "Check /healthz endpoint before shifting traffic.\n"
        ),
    )

    build_index(settings, force=True)
    index_path = current_index_path(settings)
    assert index_path is not None

    with sqlite3.connect(index_path) as conn:
        conn.row_factory = sqlite3.Row
        version = conn.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 16

        rows = conn.execute(
            "SELECT * FROM slices WHERE memory_id = ? ORDER BY line_start",
            ("mem-service-arch",),
        ).fetchall()

    assert len(rows) == 3
    assert rows[0]["slice_id"] == "mem-service-arch#deploy-pipeline"
    assert rows[0]["kind"] == "procedure"
    assert rows[0]["status"] == "active"
    assert rows[0]["line_start"] < rows[0]["line_end"]
    assert len(rows[0]["slice_sha256"]) == 64

    assert rows[1]["slice_id"] == "mem-service-arch#rollback"
    assert rows[1]["status"] == "superseded"
    assert rows[1]["superseded_by"] == "mem-service-arch#deploy-pipeline"

    assert rows[2]["heading"] == "Health Probes"
    assert "Rollback Procedure > Health Probes" in rows[2]["heading_path"]


def test_multi_slice_retrieval_returns_up_to_three_slices_and_caps_at_three(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    sections = []
    filler = (
        "Operational telemetry captures latency percentiles, consumer lag, "
        "partition balance, and checkpoint durations across worker pools. "
    ) * 10
    for idx in range(1, 6):
        sections.append(
            f"## Queue Worker Section {idx}\n"
            f"The cobalt telemetry pipeline runs queue worker shard {idx} with "
            f"bounded retry backoff and dead-letter queue inspection.\n"
            f"{filler}\n"
        )
    _write_note(
        settings.memory_root,
        "Notes/Cobalt Pipeline.md",
        memory_id="mem-cobalt-pipeline",
        title="Cobalt Pipeline",
        body="\n".join(sections),
    )
    _write_note(
        settings.memory_root,
        "Notes/Unrelated Note.md",
        memory_id="mem-unrelated",
        title="Unrelated Note",
        body="## Cooking Notes\nBoil water before adding pasta.\n",
    )

    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)
    engine = RetrievalEngine(settings)

    packet = engine.search(
        "cobalt telemetry pipeline queue worker shard bounded retry backoff",
        limit=10,
    )
    cobalt_hits = [
        hit for hit in packet.results if hit.memory_id == "mem-cobalt-pipeline"
    ]
    assert len(cobalt_hits) == MAX_SLICES_PER_DOC == 3
    headings = {hit.heading for hit in cobalt_hits}
    assert len(headings) == 3


def test_graph_hit_selects_best_matching_slice_over_ordinal_zero(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    intro_padding = (
        "Standard architecture background covering regional routing tables "
        "and static configuration baselines for routine operations. "
    ) * 14
    breaker_padding = (
        "Monitor upstream response codes and fallback queues during transient "
        "network partitions across edge clusters. "
    ) * 14
    _write_note(
        settings.memory_root,
        "Notes/Gateway Overview.md",
        memory_id="mem-gateway",
        title="Gateway Overview",
        body=(
            "## Introduction\n"
            f"General gateway summary with minimal detail.\n{intro_padding}\n\n"
            "## Circuit Breaker Thresholds\n"
            "Trip the circuit breaker after five consecutive upstream timeout errors.\n"
            f"{breaker_padding}\n"
        ),
    )
    _write_note(
        settings.memory_root,
        "Notes/Incident Runbook.md",
        memory_id="mem-incident",
        title="Incident Runbook",
        body="See [[Gateway Overview]] when latency spikes.\n",
        related=["[[Gateway Overview]]"],
    )

    build_index(settings, force=True)
    graph_dir = settings.state_dir
    build_memory_graph(settings, graph_dir)
    engine = RetrievalEngine(settings, graph_path=graph_dir / "graph.json")

    seed_hit = SearchHit(
        memory_id="mem-incident",
        source_id="core",
        path="core/Notes/Incident Runbook.md",
        title="Incident Runbook",
        heading="Incident Runbook",
        text="See Gateway Overview",
        score=0.9,
        ranks={"lexical": 1},
    )
    graph_hits = engine._graph(
        "upstream timeout circuit breaker threshold",
        engine._plan("upstream timeout circuit breaker threshold", None),
        [seed_hit],
        limit=5,
    )
    gateway_hits = [h for h in graph_hits if h.memory_id == "mem-gateway"]
    assert gateway_hits
    assert gateway_hits[0].heading == "Circuit Breaker Thresholds"

    # When query has zero token overlap, fall back cleanly to ordinal = 0.
    fallback_hits = engine._graph(
        "zzzznonexistentterm",
        engine._plan("zzzznonexistentterm", None),
        [seed_hit],
        limit=5,
    )
    gateway_fallback = [h for h in fallback_hits if h.memory_id == "mem-gateway"]
    assert gateway_fallback
    assert gateway_fallback[0].segment_id == "mem-gateway:0"


def test_wikilink_heading_and_slice_anchor_preservation(tmp_path: Path) -> None:
    assert link_target_anchor("[[Runbook#Deployment Steps|deploy]]") == "#Deployment Steps"
    assert link_target_anchor("[[Runbook#^slice-alpha]]") == "#^slice-alpha"
    assert link_target_anchor("[[Runbook^slice-beta|beta]]") == "^slice-beta"
    assert link_target_anchor("[[Runbook]]") == ""

    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Target Note.md",
        memory_id="mem-target",
        title="Target Note",
        body="## Deployment Steps\nRun checks first.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Source A.md",
        memory_id="mem-source-a",
        title="Source A",
        body="Follow [[Target Note#Deployment Steps|deploy guide]].\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Source B.md",
        memory_id="mem-source-b",
        title="Source B",
        body="Reference [[Target Note#^slice-42]] for details.\n",
    )

    build_index(settings, force=True)
    summary = build_memory_graph(settings, settings.state_dir)
    assert summary["body_links"] == 2

    graph = json.loads(
        (settings.state_dir / "graph.json").read_text(encoding="utf-8")
    )
    body_edges = [
        link for link in graph["links"] if link["relation"] == "body-link"
    ]
    anchors = {link.get("anchor") for link in body_edges}
    assert anchors == {"#Deployment Steps", "#^slice-42"}


def test_read_remember_and_structured_upsert_surgical_slice_edits(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)

    # 1. Create a new note via remember_slice with non-default kind -> server-only comment header
    created = remember_slice(
        settings,
        topic="Release Policy",
        heading="Freeze Window",
        claim="Production deployments freeze on Fridays after 15:00 UTC.",
        kind="decision",
        evidence="docs/release-policy.md",
    )
    assert created["created"] is True
    assert created["slice_id"] == "mem-release-policy#freeze-window"

    note_path = settings.memory_root / "Notes/Release Policy.md"
    raw = note_path.read_text(encoding="utf-8")
    assert "%% slice: id=mem-release-policy#freeze-window kind=decision status=active" in raw

    # 2. Read full note and single slice via read_memory_note
    full_note = read_memory_note(settings, path="Notes/Release Policy.md")
    assert full_note["memory_id"] == "mem-release-policy"
    assert len(full_note["doc_sha256"]) == 64
    assert len(full_note["slices"]) == 1

    single_slice = read_memory_note(
        settings,
        path="Notes/Release Policy.md",
        slice_id="freeze-window",
    )
    assert single_slice["slice_id"] == "mem-release-policy#freeze-window"
    assert "Fridays after 15:00 UTC" in single_slice["content"]

    # 3. Wrong expected_sha256 raises conflict error
    with pytest.raises(ValueError, match="expected_sha256"):
        remember_slice(
            settings,
            topic="Release Policy",
            heading="Freeze Window",
            claim="Updated claim.",
            expected_sha256="0" * 64,
        )

    # 4. Valid expected_sha256 (using slice_sha256) surgically edits that slice
    updated = remember_slice(
        settings,
        topic="Release Policy",
        slice_id="mem-release-policy#freeze-window",
        claim="Production deployments freeze on Fridays after 14:00 UTC.",
        kind="decision",
        expected_sha256=single_slice["slice_sha256"],
    )
    assert updated["changed"] is True
    after_edit = read_memory_note(
        settings, path="Notes/Release Policy.md", slice_id="freeze-window"
    )
    assert "14:00 UTC" in after_edit["content"]

    # 5. memory_upsert structured title/body/slice_id delegates to remember_slice
    server = create_server(settings)
    upsert_tool = server._tool_manager._tools["memory_upsert"].fn
    upsert_res = upsert_tool(
        path="Notes/Release Policy.md",
        title="Release Policy",
        body="Hotfixes require two approvals during the freeze window.",
        slice_id="mem-release-policy#hotfix-exceptions",
        expected_sha256=after_edit["doc_sha256"],
    )
    assert upsert_res.changed is True
    refreshed = read_memory_note(settings, path="Notes/Release Policy.md")
    slice_ids = {s["slice_id"] for s in refreshed["slices"]}
    assert "mem-release-policy#freeze-window" in slice_ids
    assert "mem-release-policy#hotfix-exceptions" in slice_ids


def test_feedback_reinforcement_all_four_safety_rules(tmp_path: Path) -> None:
    # Ranking effects need the opt-in flag; feedback is off in ranking by default.
    settings = dataclasses.replace(_settings(tmp_path), feedback_ranking_enabled=True)
    note_a = _write_note(
        settings.memory_root,
        "Notes/Alpha Cache.md",
        memory_id="mem-alpha-cache",
        title="Alpha Cache",
        body="## Cache TTL\nDefault cache ttl is 300 seconds for alpha responses.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="## Cache TTL\nDefault cache ttl is 300 seconds for beta responses.\n",
    )
    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)

    # Safety rule 2: passive recall gives 0.0 boost and creates no feedback state
    engine = RetrievalEngine(settings)
    baseline = engine.search("default cache ttl 300 seconds", limit=5)
    assert baseline.results
    assert all(
        hit.signals.get("feedback_delta", 0.0) == 0.0 for hit in baseline.results
    )
    assert load_feedback_rollups(settings) == {}

    # Safety rule 3a: confirmed/validated requires external evidence & rejects self-citation
    with pytest.raises(ValueError, match="external evidence"):
        record_feedback(
            settings,
            target_id="mem-alpha-cache",
            outcome="confirmed",
            evidence="",
        )
    with pytest.raises(ValueError, match="self-citation"):
        record_feedback(
            settings,
            target_id="mem-alpha-cache",
            outcome="confirmed",
            evidence="memory://mem-alpha-cache",
        )

    # Safety rule 3b: 24-hour dedup prevents double-counting within same day/session
    day1 = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    r1 = record_feedback(
        settings,
        target_id="mem-alpha-cache",
        outcome="confirmed",
        evidence="src/cache/config.py:42",
        session_id="sess-1",
        now=day1,
    )
    r2 = record_feedback(
        settings,
        target_id="mem-alpha-cache",
        outcome="confirmed",
        evidence="src/cache/config.py:42",
        session_id="sess-1",
        now=day1 + timedelta(hours=2),
    )
    assert r1.validated_episodes == 1
    assert r2.validated_episodes == 1

    # Next day in a distinct session counts as a distinct episode
    r3 = record_feedback(
        settings,
        target_id="mem-alpha-cache",
        outcome="confirmed",
        evidence="src/cache/config.py:42",
        session_id="sess-2",
        now=day1 + timedelta(days=1),
    )
    assert r3.validated_episodes == 2

    # Safety rule 1: relevance gate blocks boosting an irrelevant note (< 0.15)
    low_delta, _ = compute_feedback_adjustment(r3, relevance_score=0.10)
    assert low_delta == 0.0

    # Relevant hit gets bounded positive boost <= 0.05 and reason tag
    boosted_packet = engine.search("default cache ttl 300 seconds", limit=5)
    alpha_hit = next(
        h for h in boosted_packet.results if h.memory_id == "mem-alpha-cache"
    )
    assert 0.0 < alpha_hit.signals["feedback_delta"] <= 0.05
    assert "verified by feedback" in alpha_hit.reasons

    # Safety rule 4: stale/contradicted penalizes note, and editing the note auto-clears penalty
    flagged = record_feedback(
        settings,
        target_id="mem-beta-cache",
        outcome="stale",
        evidence="src/cache/config.py:99",
    )
    assert flagged.status == "contradicted"
    assert flagged.last_contradicted_hash is not None

    penalized_packet = engine.search("default cache ttl 300 seconds", limit=5)
    beta_penalized = next(
        h for h in penalized_packet.results if h.memory_id == "mem-beta-cache"
    )
    assert beta_penalized.signals["feedback_delta"] < 0.0
    assert "flagged by feedback" in beta_penalized.reasons

    # Edit Beta Cache so its content_hash changes, then sync
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="## Cache TTL\nDefault cache ttl is 300 seconds for beta responses (verified update).\n",
    )
    build_index(settings, force=True)
    engine_after_edit = RetrievalEngine(settings)
    cleared_packet = engine_after_edit.search("default cache ttl 300 seconds", limit=5)
    beta_cleared = next(
        h for h in cleared_packet.results if h.memory_id == "mem-beta-cache"
    )
    assert beta_cleared.signals.get("feedback_delta", 0.0) >= 0.0
    assert "flagged by feedback" not in beta_cleared.reasons
    assert note_a.is_file()
