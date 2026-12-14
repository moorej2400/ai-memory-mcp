from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactReference,
    ArtifactScope,
    ArtifactSearchHit,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import (
    build_artifact_vector_index,
    search_artifact_vectors,
)
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.feedback import (
    RELEVANCE_GATE_MIN,
    FeedbackRollup,
    compute_feedback_adjustment,
)
from ai_memory_mcp.index import build_index
from ai_memory_mcp.models import EvidencePacket, ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import (
    MIXED_RRF_K,
    RetrievalEngine,
    _deduplicate_raw_hits,
    _is_bot_self_echo,
    _raw_band_triggered,
    merge_artifact_evidence,
)
from ai_memory_mcp.text import _normalize_status, parse_document


def _make_settings(
    tmp_path: Path,
    *,
    retrieval_sources: tuple[MemorySource, ...] = (),
    archive_source_ids: tuple[str, ...] = (),
) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        retrieval_sources=retrieval_sources,
        archive_source_ids=archive_source_ids,
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )


def test_merge_artifact_evidence_preserves_markdown_scores_and_band1_limit(
    artifact_settings: Settings,
) -> None:
    assert MIXED_RRF_K == 60
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    distilled_hits = [
        SearchHit(
            memory_id=f"mem-{i}",
            source_id="core",
            path=f"core/Note-{i}.md",
            title=f"Deployment Note {i}",
            heading="Steps",
            text=f"Step {i} for deployment runbook.",
            score=round(0.95 - i * 0.05, 4),
            updated="2026-08-05",
            ranks={"lexical": i, "semantic": i},
            signals={"lexical": 0.9, "semantic": 0.85, "query_coverage": 0.8},
            reasons=["lexical-semantic agreement"],
        )
        for i in range(1, 9)
    ]
    markdown_packet = EvidencePacket(
        query="deployment runbook",
        answer_status="answered",
        results=distilled_hits,
        plan={"retrievers": ["lexical", "semantic", "graph"]},
        diagnostics={},
    )
    stale_raw = ArtifactSearchHit(
        artifact_id="raw-stale",
        artifact_uri="artifact://message/raw-stale",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="Alex Rivera",
        text="Old deployment runbook note from last quarter.",
        occurred_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
        score=0.9,
    )

    # Band 2 NOT triggered -> all 8 distilled hits preserved untouched, never truncated to 5.
    merged = merge_artifact_evidence(
        "deployment runbook",
        markdown_packet,
        [stale_raw],
        settings=artifact_settings,
        now=now,
        limit=8,
    )
    assert [hit.memory_id for hit in merged.results] == [
        f"mem-{i}" for i in range(1, 9)
    ]
    for original, returned in zip(distilled_hits, merged.results):
        assert returned.score == original.score
        assert returned.ranks == original.ranks
        assert returned.signals == original.signals
        assert returned.reasons == original.reasons

    # On no_answer, distilled hits must NOT be re-sorted or have scores overwritten.
    no_answer_distilled = [
        SearchHit(
            memory_id="mem-first",
            source_id="core",
            path="core/First.md",
            title="First Note",
            heading="",
            text="Unrelated summary text.",
            score=0.52,
            updated="2026-08-05",
            ranks={"semantic": 1},
        ),
        SearchHit(
            memory_id="mem-second",
            source_id="core",
            path="core/Second.md",
            title="Deployment runbook",
            heading="",
            text="Deployment runbook exact words.",
            score=0.41,
            updated="2026-08-05",
            ranks={"lexical": 2},
        ),
    ]
    no_answer_packet = EvidencePacket(
        query="deployment runbook",
        answer_status="no_answer",
        results=no_answer_distilled,
        plan={"retrievers": ["lexical", "semantic", "graph"]},
        diagnostics={},
    )
    no_answer_merged = merge_artifact_evidence(
        "deployment runbook",
        no_answer_packet,
        [stale_raw],
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    assert [hit.memory_id for hit in no_answer_merged.results] == [
        "mem-first",
        "mem-second",
        "raw-stale",
    ]
    assert no_answer_merged.results[0].score == 0.52
    assert no_answer_merged.results[1].score == 0.41

    # Exact raw hit + non-exact raw hit at limit=2 must keep [exact_raw, distilled_1].
    exact_raw = ArtifactSearchHit(
        artifact_id="raw-exact",
        artifact_uri="artifact://message/raw-exact",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        external_id="MSG-EXACT-42",
        author_name="Jordan Lee",
        text="Reference record for MSG-EXACT-42.",
        occurred_at=datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
        score=0.95,
    )
    exact_merged = merge_artifact_evidence(
        "MSG-EXACT-42",
        markdown_packet,
        [exact_raw, stale_raw],
        settings=artifact_settings,
        now=now,
        limit=2,
    )
    assert [hit.memory_id for hit in exact_merged.results] == [
        "raw-exact",
        "mem-1",
    ]

    # 0-char whitespace-only burst hits are filtered out, and burst-only calls do not claim artifact-fts.
    whitespace_burst = ArtifactSearchHit(
        artifact_id="burst-ws",
        artifact_uri="artifact://message/burst-ws",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        evidence_class="burst",
        text="   \n\t  ",
        score=0.99,
    )
    valid_burst = ArtifactSearchHit(
        artifact_id="burst-ok",
        artifact_uri="artifact://message/burst-ok",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        evidence_class="burst",
        text="Substantive discussion about the deployment runbook checklist.",
        score=0.85,
    )
    burst_only = merge_artifact_evidence(
        "deployment runbook",
        None,
        [whitespace_burst, valid_burst],
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    assert [hit.memory_id for hit in burst_only.results] == ["burst-ok"]
    assert burst_only.plan["retrievers"] == ["artifact-vector"]


def test_fuse_configured_normalization_relevance_gate_and_rerank_hygiene(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    (settings.memory_root / "Note.md").write_text(
        "---\nmemory_id: mem-1\ntitle: Note One\nstatus: active\n---\n# Note One\n\nSample body.\n",
        encoding="utf-8",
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
        for rank in range(1, 65)
    ]

    # Graph-only hit must stay <= 0.02 (never inflate to 1.0).
    graph_only = engine._fuse({"lexical": [], "semantic": [], "graph": [hits[0]]})
    assert graph_only[0].score <= 0.02

    # Single-retriever hits stay <= 0.50 when semantic is active.
    lex_only = engine._fuse({"lexical": hits, "semantic": [], "graph": []})
    lex_by_id = {hit.memory_id: hit for hit in lex_only}
    assert lex_by_id["mem-1"].score <= 0.50
    assert lex_by_id["mem-1"].score == pytest.approx(1.0 / 2.04)
    assert lex_by_id["mem-40"].score < RELEVANCE_GATE_MIN

    # Relevance gate calibration: RELEVANCE_GATE_MIN == 0.45 blocks low-rank single-retriever noise.
    assert RELEVANCE_GATE_MIN == 0.45
    rollup = FeedbackRollup(
        target_id="mem-40",
        slice_id="",
        status="confirmed",
        validated_episodes=3,
        used_episodes=2,
        contradicted_count=0,
        pinned=True,
        superseded_by=None,
        last_content_hash=None,
        last_contradicted_hash=None,
        last_updated="2026-08-01T00:00:00Z",
    )
    blocked_delta, _ = compute_feedback_adjustment(
        rollup, relevance_score=lex_by_id["mem-40"].score, enabled=True
    )
    assert blocked_delta == 0.0
    allowed_delta, _ = compute_feedback_adjustment(
        rollup, relevance_score=lex_by_id["mem-1"].score, enabled=True
    )
    assert 0.0 < allowed_delta <= 0.05

    # _rerank_hits strips stopwords from title_overlap and surrounding quotes from exact phrase.
    stopword_hit = SearchHit(
        memory_id="mem-stop",
        source_id="core",
        path="core/Stop.md",
        title="The Guide for How to Do It",
        heading="",
        text="Unrelated content.",
        score=0.5,
        ranks={"lexical": 1},
    )
    phrase_hit = SearchHit(
        memory_id="mem-phrase",
        source_id="core",
        path="core/Phrase.md",
        title="Release Checklist",
        heading="",
        text="Run canary rollback verification before promotion.",
        score=0.5,
        ranks={"lexical": 1},
    )
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    reranked_stop = RetrievalEngine._rerank_hits(
        "how to do the", [stopword_hit], 5, now
    )
    assert "title match" not in reranked_stop[0].reasons

    reranked_phrase = RetrievalEngine._rerank_hits(
        '"canary rollback"', [phrase_hit], 5, now
    )
    assert "exact phrase" in reranked_phrase[0].reasons


def test_bot_self_echo_word_boundaries_and_pre_rank_filtering(
    artifact_settings: Settings,
) -> None:
    def _hit(author: str, text: str = "Status update on deployment.") -> SearchHit:
        return SearchHit(
            memory_id="m",
            source_id="artifact-chat",
            path="artifact://message/m",
            title="",
            heading="message",
            text=text,
            score=0.5,
            author_name=author,
        )

    # Human surnames containing "bot" must NEVER be censored.
    for human in ("Casey Abbott", "Alex Talbot", "Jordan Cabot", "Taylor Abbott-Smith"):
        assert _is_bot_self_echo(_hit(human), "deployment status") is False

    # This server's own echoes ARE filtered even when queries contain "both",
    # "bottom", or "reboot".
    for bot_author in ("ai-memory-bot", "ai-memory", "AI-Memory-Bot"):
        for non_bot_query in (
            "compare both options",
            "bottom line summary",
            "reboot procedure",
        ):
            assert _is_bot_self_echo(_hit(bot_author), non_bot_query) is True

    # Other human or CI bot accounts carry real information and are kept.
    for other_bot in (
        "deploy-bot",
        "release_bot",
        "Build Bot",
        "github-actions[bot]",
        "Copilot",
        "Automated Monitor",
    ):
        assert _is_bot_self_echo(_hit(other_bot), "compare both options") is False

    # Prefix marker still triggers bot filter.
    assert (
        _is_bot_self_echo(
            _hit("System Relay", "[ai-memory-bot] mirrored note"),
            "compare both options",
        )
        is True
    )

    # Explicit bot queries disable filtering.
    assert _is_bot_self_echo(_hit("ai-memory-bot"), "show bot messages") is False
    assert _is_bot_self_echo(_hit("deploy-bot"), "check ai-memory-bot logs") is False

    # Bot hits must be filtered BEFORE assigning producer_ranks.
    bot_raw = ArtifactSearchHit(
        artifact_id="bot-1",
        artifact_uri="artifact://message/bot-1",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="ai-memory-bot",
        text="[ai-memory-bot] Echo of deployment checklist.",
        score=0.99,
    )
    human_raw = ArtifactSearchHit(
        artifact_id="human-1",
        artifact_uri="artifact://message/human-1",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="Casey Abbott",
        text="Updated deployment checklist for both regions.",
        score=0.90,
    )
    packet = merge_artifact_evidence(
        "deployment checklist both regions",
        None,
        [bot_raw, human_raw],
        settings=artifact_settings,
        now=datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc),
        limit=5,
    )
    assert [hit.memory_id for hit in packet.results] == ["human-1"]
    assert packet.results[0].ranks["artifact-fts"] == 1


def test_deduplicate_raw_hits_whitespace_and_vector_bursts(
    tmp_path: Path,
) -> None:
    # Whitespace-normalized deduplication
    first = SearchHit(
        memory_id="raw-1",
        source_id="artifact-chat",
        path="artifact://message/raw-1",
        title="",
        heading="message",
        text="Deploy service   alpha\nwith canary checks.",
        score=0.5,
        artifact_uri="artifact://message/raw-1",
        parent_artifact_uri="artifact://conversation/conv-1",
    )
    second = SearchHit(
        memory_id="raw-2",
        source_id="artifact-chat",
        path="artifact://message/raw-2",
        title="",
        heading="message",
        text="Deploy service alpha with canary checks.",
        score=0.4,
        artifact_uri="artifact://message/raw-2",
        parent_artifact_uri="artifact://conversation/conv-1",
    )
    assert [h.memory_id for h in _deduplicate_raw_hits([first, second])] == ["raw-1"]

    # End-to-end identical burst hits from search_artifact_vectors deduplicate cleanly
    settings = _make_settings(tmp_path)
    dup_text = "Canary deployment checklist requires green health probes on staging cluster."
    events = [
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="conversation",
            operation="upsert",
            external_id="conv-dup",
            payload=ArtifactPayload(
                title="Deploy Thread",
                occurred_at=datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc),
                text="",
            ),
        ),
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="message",
            operation="upsert",
            external_id="msg-dup-1",
            parent=ArtifactReference(entity="conversation", external_id="conv-dup"),
            source_sequence=1,
            payload=ArtifactPayload(
                occurred_at=datetime(2026, 8, 1, 10, 1, tzinfo=timezone.utc),
                author=ArtifactActor(name="Alex Rivera"),
                text=dup_text,
            ),
        ),
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="message",
            operation="upsert",
            external_id="msg-dup-2",
            parent=ArtifactReference(entity="conversation", external_id="conv-dup"),
            source_sequence=2,
            payload=ArtifactPayload(
                occurred_at=datetime(2026, 8, 1, 10, 2, tzinfo=timezone.utc),
                author=ArtifactActor(name="Alex Rivera"),
                text=dup_text,
            ),
        ),
    ]
    manifest = ArtifactBatchManifest(
        schema="ai-memory/artifact-batch@1",
        record="batch",
        batch_id="batch-dup",
        source="chat-source",
        source_instance="workspace",
        observed_at=datetime(2026, 8, 1, 10, 5, tzinfo=timezone.utc),
        event_count=len(events),
    )
    ArtifactStore(settings).apply_batch(
        ParsedArtifactBatch(
            manifest=manifest,
            events=events,
            input_sha256="a" * 64,
        )
    )
    build_artifact_vector_index(settings, force=True)
    vec_res = search_artifact_vectors(
        settings,
        "canary deployment checklist green health probes",
        ArtifactScope(),
        limit=10,
    )
    assert len(vec_res.hits) >= 2
    assert all(hit.parent_artifact_uri for hit in vec_res.hits)
    merged = merge_artifact_evidence(
        "canary deployment checklist green health probes",
        None,
        vec_res.hits,
        settings=settings,
        now=datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc),
        limit=10,
    )
    assert len(merged.results) == 1


def test_raw_band_recency_trigger_checks_top_3_and_surfaces_recent_lead(
    artifact_settings: Settings,
) -> None:
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    distilled_packet = EvidencePacket(
        query="cache eviction policy",
        answer_status="answered",
        results=[
            SearchHit(
                memory_id="mem-cache",
                source_id="core",
                path="core/Cache.md",
                title="Cache Eviction Policy",
                heading="Policy",
                text="Use bounded LRU eviction.",
                score=0.92,
                updated="2026-08-01",
            )
        ],
        plan={"retrievers": ["lexical", "semantic", "graph"]},
        diagnostics={},
    )
    old_hits = [
        SearchHit(
            memory_id=f"old-{i}",
            source_id="artifact-chat",
            path=f"artifact://message/old-{i}",
            title="",
            heading="message",
            text=f"Old cache eviction note {i}.",
            score=0.05 - i * 0.005,
            occurred_at="2026-07-01T10:00:00+00:00",
            evidence_class="raw",
            artifact_uri=f"artifact://message/old-{i}",
        )
        for i in range(3)
    ]
    recent_at_rank4 = SearchHit(
        memory_id="recent-4",
        source_id="artifact-chat",
        path="artifact://message/recent-4",
        title="",
        heading="message",
        text="Recent unrelated cache note at rank 4.",
        score=0.01,
        occurred_at="2026-08-09T10:00:00+00:00",
        evidence_class="raw",
        artifact_uri="artifact://message/recent-4",
    )
    # Only rank 4 is newer than distilled updated -> must NOT trigger Band 2.
    assert (
        _raw_band_triggered(
            "cache eviction policy",
            distilled_packet,
            distilled_packet.results,
            [*old_hits, recent_at_rank4],
        )
        is False
    )

    # When rank 3 (index 2) is newer, Band 2 triggers AND surfaces the recent lead in top 2 raw leads.
    raw_artifacts = [
        ArtifactSearchHit(
            artifact_id="raw-old-1",
            artifact_uri="artifact://message/raw-old-1",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            text="Cache eviction policy uses LRU bounds.",
            occurred_at=datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc),
            score=0.99,
        ),
        ArtifactSearchHit(
            artifact_id="raw-old-2",
            artifact_uri="artifact://message/raw-old-2",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            text="Cache eviction policy caps headroom at seventy percent.",
            occurred_at=datetime(2026, 7, 2, 10, 0, tzinfo=timezone.utc),
            score=0.95,
        ),
        ArtifactSearchHit(
            artifact_id="raw-recent-3",
            artifact_uri="artifact://message/raw-recent-3",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            text="Updated cache limit to sixty percent.",
            occurred_at=datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
            score=0.50,
        ),
    ]
    merged = merge_artifact_evidence(
        "cache eviction policy",
        distilled_packet,
        raw_artifacts,
        settings=artifact_settings,
        now=now,
        limit=5,
    )
    returned_ids = [hit.memory_id for hit in merged.results]
    assert returned_ids[0] == "mem-cache"
    assert "raw-recent-3" in returned_ids


def test_expand_context_avoids_duplicate_and_empty_headings(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    long_filler = (
        "Standard operational telemetry confirms nominal worker throughput and "
        "deterministic retry checkpoints across regional staging clusters. "
    ) * 16
    (settings.memory_root / "Runbook.md").write_text(
        "---\n"
        "memory_id: mem-runbook\n"
        "title: Deploy Runbook\n"
        "status: active\n"
        "---\n"
        "Preface summary before any heading.\n\n"
        f"{long_filler}\n\n"
        "## Build Steps\n"
        "Execute build script for cobalt gateway.\n\n"
        f"{long_filler}\n\n"
        "## Short Part A\n"
        "Verify artifact checksum.\n\n"
        "## Short Part B\n"
        "Confirm canary probes pass.\n",
        encoding="utf-8",
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    packet = engine.search("cobalt gateway build script", limit=5)
    assert packet.results
    for hit in packet.results:
        assert not hit.text.startswith("## \n")
        assert "\n## \n" not in hit.text
        assert "## Build Steps\n## Build Steps" not in hit.text
        assert "## Short Part A … Short Part B\n## Short Part A" not in hit.text


def test_redirect_superseded_scope_dedup_cycles_chains_and_best_chunk(
    tmp_path: Path,
) -> None:
    core_dir = tmp_path / "vault"
    legacy_dir = tmp_path / "legacy-a"
    core_dir.mkdir()
    legacy_dir.mkdir()

    # 1. Cross-scope leak guard: OldAlpha (project=alpha) -> NewBeta (project=beta)
    (core_dir / "OldAlpha.md").write_text(
        "---\nmemory_id: mem-old-alpha\ntitle: Old Alpha\nstatus: active\n"
        "related_projects:\n  - alpha\nsuperseded_by: mem-new-beta\n---\n"
        "# Old Alpha\n\nAlpha obsidian token handling.\n",
        encoding="utf-8",
    )
    (core_dir / "NewBeta.md").write_text(
        "---\nmemory_id: mem-new-beta\ntitle: New Beta\nstatus: active\n"
        "related_projects:\n  - beta\n---\n"
        "# New Beta\n\nBeta secret replacement.\n",
        encoding="utf-8",
    )

    # 2. Archive opt-in redirect inside source_id="legacy-a"
    (legacy_dir / "LegacyOld.md").write_text(
        "---\nmemory_id: mem-legacy-old\ntitle: Legacy Old\nstatus: active\n"
        "superseded_by: mem-legacy-new\n---\n"
        "# Legacy Old\n\nLegacy bronze spool config.\n",
        encoding="utf-8",
    )
    (legacy_dir / "LegacyNew.md").write_text(
        "---\nmemory_id: mem-legacy-new\ntitle: Legacy New\nstatus: active\n---\n"
        "# Legacy New\n\nModern bronze spool config.\n",
        encoding="utf-8",
    )

    # 3. [NewPolicy, OldPolicy] dedup + preserve requested limit from extra hits
    (core_dir / "NewPolicy.md").write_text(
        "---\nmemory_id: mem-new-policy\ntitle: New Policy\nstatus: active\n"
        "supersedes:\n  - mem-old-policy\n---\n"
        "# New Policy\n\nEmerald failover quorum rule.\n",
        encoding="utf-8",
    )
    (core_dir / "OldPolicy.md").write_text(
        "---\nmemory_id: mem-old-policy\ntitle: Old Policy\nstatus: active\n"
        "superseded_by: mem-new-policy\n---\n"
        "# Old Policy\n\nEmerald failover quorum old rule.\n",
        encoding="utf-8",
    )
    (core_dir / "ThirdPolicy.md").write_text(
        "---\nmemory_id: mem-third-policy\ntitle: Third Policy\nstatus: active\n---\n"
        "# Third Policy\n\nEmerald failover companion checklist.\n",
        encoding="utf-8",
    )

    # 4. Reverse supersedes chain through intermediate superseded doc: A <- B(superseded) <- C(active)
    (core_dir / "ChainA.md").write_text(
        "---\nmemory_id: mem-chain-a\ntitle: Chain A\nstatus: active\nupdated: 2026-01-01\n---\n"
        "# Chain A\n\nSapphire ledger format version one.\n",
        encoding="utf-8",
    )
    (core_dir / "ChainB.md").write_text(
        "---\nmemory_id: mem-chain-b\ntitle: Chain B\nstatus: superseded\nupdated: 2026-02-01\n"
        "supersedes:\n  - mem-chain-a\n---\n"
        "# Chain B\n\nSapphire ledger format version two.\n",
        encoding="utf-8",
    )
    (core_dir / "ChainC.md").write_text(
        "---\nmemory_id: mem-chain-c\ntitle: Chain C\nstatus: active\nupdated: 2026-03-01\n"
        "supersedes:\n  - mem-chain-b\n---\n"
        "# Chain C\n\nSapphire ledger format version three.\n",
        encoding="utf-8",
    )

    # 5. Reverse-supersedes 2-cycle must NOT swap
    (core_dir / "RevCycleA.md").write_text(
        "---\nmemory_id: mem-rev-cycle-a\ntitle: Rev Cycle A\nstatus: active\n"
        "supersedes:\n  - mem-rev-cycle-b\n---\n"
        "# Rev Cycle A\n\nTopaz cycle alpha marker.\n",
        encoding="utf-8",
    )
    (core_dir / "RevCycleB.md").write_text(
        "---\nmemory_id: mem-rev-cycle-b\ntitle: Rev Cycle B\nstatus: active\n"
        "supersedes:\n  - mem-rev-cycle-a\n---\n"
        "# Rev Cycle B\n\nTopaz cycle beta marker.\n",
        encoding="utf-8",
    )

    # 6. Best-matching chunk selection + honest exact-identifier reasons on successor
    padding = (
        "Routine background documentation for general service configuration "
        "covering static defaults and baseline environment variables. "
    ) * 16
    (core_dir / "OldSpec.md").write_text(
        "---\nmemory_id: mem-old-spec\ntitle: Old Spec\nstatus: active\n"
        "superseded_by: mem-new-spec\n---\n"
        "# Old Spec\n\nTicket SPEC-909 covers velvet quorum recovery steps.\n",
        encoding="utf-8",
    )
    (core_dir / "NewSpec.md").write_text(
        "---\nmemory_id: mem-new-spec\ntitle: New Spec\nstatus: active\n---\n"
        "# New Spec\n\n"
        f"## Overview\n{padding}\n\n"
        "## Velvet Quorum Recovery\n"
        f"Run velvet quorum recovery with three healthy replicas.\n{padding}\n",
        encoding="utf-8",
    )

    # 7. Needs-review doc with superseded_by
    (core_dir / "NeedsReview.md").write_text(
        "---\nmemory_id: mem-needs-review\ntitle: Needs Review Note\nstatus: needs-review\n"
        "superseded_by: mem-new-policy\n---\n"
        "# Needs Review Note\n\nOpal pending audit details.\n",
        encoding="utf-8",
    )

    settings = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="legacy-a", root=legacy_dir),),
        archive_source_ids=("legacy-a",),
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    # Scope enforcement: project=alpha must NOT leak mem-new-beta
    alpha_res = engine.search(
        "Alpha obsidian token handling",
        scope=ScopeFilter(project="alpha"),
        limit=3,
    )
    assert alpha_res.results[0].memory_id == "mem-old-alpha"
    assert all(h.memory_id != "mem-new-beta" for h in alpha_res.results)

    # Archive opt-in: source_id="legacy-a" resolves redirect inside legacy-a
    legacy_res = engine.search(
        "Legacy bronze spool config",
        scope=ScopeFilter(source_id="legacy-a"),
        limit=3,
    )
    assert legacy_res.results[0].memory_id == "mem-legacy-new"
    assert "redirected from superseded note" in legacy_res.results[0].reasons

    # Skip redirection when status is needs-review
    review_res = engine.search(
        "Opal pending audit details",
        scope=ScopeFilter(status="needs-review"),
        limit=3,
    )
    assert review_res.results[0].memory_id == "mem-needs-review"

    # [NewPolicy, OldPolicy] never duplicates mem-new-policy and still returns limit=2 hits
    dedup_res = engine.search("Emerald failover quorum", limit=2)
    dedup_ids = [h.memory_id for h in dedup_res.results]
    assert len(dedup_ids) == 2
    assert len(set(dedup_ids)) == 2
    assert "mem-new-policy" in dedup_ids
    assert "mem-old-policy" not in dedup_ids
    assert "mem-third-policy" in dedup_ids

    # Reverse chain through intermediate superseded doc: A <- B(superseded) <- C(active)
    chain_res = engine.search("Sapphire ledger format version one", limit=3)
    assert chain_res.results[0].memory_id == "mem-chain-c"
    assert "redirected from superseded note" in chain_res.results[0].reasons

    # Reverse-supersedes 2-cycle keeps rank 1 untouched
    rev_cycle_res = engine.search("Topaz cycle alpha marker", limit=3)
    assert rev_cycle_res.results[0].memory_id == "mem-rev-cycle-a"
    assert "redirected from superseded note" not in rev_cycle_res.results[0].reasons

    # Best-matching chunk selected on successor, and absent exact ID is NOT falsely copied
    best_chunk_res = engine.search("SPEC-909 velvet quorum recovery", limit=3)
    assert best_chunk_res.results[0].memory_id == "mem-new-spec"
    assert best_chunk_res.results[0].heading == "Velvet Quorum Recovery"
    assert not any(
        reason.startswith("exact identifier")
        for reason in best_chunk_res.results[0].reasons
    )


@pytest.mark.parametrize(
    ("raw_status", "expected"),
    [
        ("archived", "archived"),
        ("archive", "archived"),
        ("deprecated", "archived"),
        ("obsolete", "archived"),
        ("retired", "archived"),
        ("deleted", "archived"),
        ("inactive", "archived"),
        ("stale", "archived"),
        ("superseded", "superseded"),
        ("replaced", "superseded"),
        ("needs-review", "needs-review"),
        ("needs_review", "needs-review"),
        ("needs review", "needs-review"),
        ("review", "needs-review"),
        ("active", "active"),
        ("draft", "active"),
        ("living-document", "active"),
        ("living", "active"),
        ("in-progress", "active"),
        ("in_progress", "active"),
        ("completed", "active"),
        ("complete", "active"),
        ("current", "active"),
        ("published", "active"),
        ("verified", "active"),
        ("open", "active"),
        ("wip", "active"),
        ("", "active"),
    ],
)
def test_normalize_status_terminal_and_active_synonyms(
    tmp_path: Path,
    raw_status: str,
    expected: str,
) -> None:
    assert _normalize_status(raw_status) == expected
    note = tmp_path / "Status.md"
    note.write_text(
        f"---\nmemory_id: mem-st\ntitle: Status\nstatus: {raw_status}\n---\n# Status\n\nBody.\n",
        encoding="utf-8",
    )
    assert parse_document(note, tmp_path).status == expected
