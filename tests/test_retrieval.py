from __future__ import annotations

from collections import Counter
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ai_memory_mcp.benchmark import (
    _benchmark_settings,
    run_benchmark,
    verify_contract,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import build_index, current_index_path
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.retrieval import RetrievalEngine
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.retrieval import MAX_SLICES_PER_DOC


def test_frozen_contract_is_unchanged(project_root: Path) -> None:
    lock = verify_contract(project_root / "benchmarks")
    assert lock["sha256"] == (
        "e6a13efda90f9a654b702c9c5161f2bbb97aff5e2de145bd060ab537b0753e0c"
    )


def test_frozen_benchmark_uses_isolated_artifact_paths(tmp_path: Path) -> None:
    state_dir = tmp_path / "benchmark-state"
    settings = _benchmark_settings(tmp_path / "benchmark", state_dir)

    assert settings.artifact_db == state_dir / "artifacts.sqlite3"
    assert settings.artifact_objects_dir == state_dir / "artifact-objects"
    assert settings.artifact_backup_dir == state_dir / "artifact-backups"


MIN_DISTINCT_DOCS_AT_5 = 4


def test_frozen_benchmark_exercises_the_recall_pipeline(
    tmp_path: Path,
) -> None:
    report = run_benchmark("pytest", output_root=tmp_path)
    metrics = report["metrics"]

    assert metrics["pass_rate"] == 1.0
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["scope_leakage_rate"] == 0.0
    assert metrics["citation_failure_rate"] == 0.0
    # Multi-slice recall may return several slices of one note, but never more
    # than MAX_SLICES_PER_DOC, and a full top 5 must still span several notes.
    for case in report["cases"]:
        counts = Counter(case["returned"][:5])
        assert max(counts.values(), default=0) <= MAX_SLICES_PER_DOC, case["id"]
        if len(case["returned"]) >= 5:
            assert len(counts) >= MIN_DISTINCT_DOCS_AT_5, case["id"]
    assert metrics["stale_layer_behavior"] is True
    assert "rerank" in metrics["per_layer_latency_ms"]
    assert metrics["generation_id"]


def test_all_frozen_cases_pass(
    project_root: Path, benchmark_settings: Settings
) -> None:
    service = MemoryService(benchmark_settings)
    cases = json.loads(
        (project_root / "benchmarks" / "cases.json").read_text(encoding="utf-8")
    )["cases"]
    for case in cases:
        packet = service.recall(case["query"], limit=5, **case.get("scope", {}))
        returned = {result.memory_id for result in packet.evidence}
        if not case.get("no_answer"):
            assert returned & set(case["expected_any"]), case["id"]
        assert not (returned & set(case.get("forbidden", []))), case["id"]
        if expected_path := case.get("expected_path"):
            assert any(
                citation.path.endswith(expected_path)
                for citation in packet.citations
            ), case["id"]


def test_recall_packet_hides_internal_provider_diagnostics(
    benchmark_settings: Settings,
) -> None:
    packet = MemoryService(benchmark_settings).recall("ALPHA-142", limit=1)
    payload = packet.model_dump()
    assert packet.citations[0].path.endswith("Retry Decision.md")
    assert set(payload) == {
        "intent",
        "query",
        "evidence",
        "citations",
        "relationships",
        "warnings",
    }
    assert "ranks" not in payload["evidence"][0]
    assert "signals" not in payload["evidence"][0]
    assert "diagnostics" not in payload


def test_scope_is_applied_before_ranking(benchmark_settings: Settings) -> None:
    service = MemoryService(benchmark_settings)
    beta = service.recall(
        "generation counter", repository="beta", limit=10
    )
    assert {item.memory_id for item in beta.evidence} == {"mem-beta-cache"}
    partial = service.recall(
        "generation counter", repository="alp", limit=10
    )
    assert partial.evidence == []


def test_repository_scope_accepts_canonical_and_common_aliases(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    note = (
        vault
        / "Repos"
        / "github--example-org--sample-gateway"
        / "Telemetry.md"
    )
    note.parent.mkdir(parents=True)
    note.write_text(
        """---
memory_id: mem-sample-telemetry
title: Gateway telemetry
root_scope: work
primary_scope:
  kind: repo
  id: github:Example-Org/sample-gateway
status: active
updated: 2026-08-25
---

# Gateway telemetry

The log collector receives the sample API standard output stream.
""",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    service = MemoryService(settings)

    for repository in (
        "sample-gateway",
        "Example-Org/sample-gateway",
        "github:Example-Org/sample-gateway",
        "github--example-org--sample-gateway",
    ):
        response = service.recall(
            "log collector sample API standard output",
            repository=repository,
            root_scope="work",
        )
        assert {item.memory_id for item in response.evidence} == {
            "mem-sample-telemetry"
        }

    index_path = current_index_path(settings)
    assert index_path is not None
    with sqlite3.connect(index_path) as connection:
        aliases = {
            row[0]
            for row in connection.execute(
                "SELECT alias FROM document_scope_aliases "
                "WHERE kind = 'repository'"
            )
        }
    assert "sample-gateway" in aliases
    assert "example-org/sample-gateway" in aliases


def test_narrow_scope_ranks_the_notes_that_share_the_question(
    tmp_path: Path,
) -> None:
    repository = (
        tmp_path
        / "vault"
        / "Repos"
        / "github--example-org--sample-gateway"
    )
    repository.mkdir(parents=True)
    frontmatter = """---
memory_id: {memory_id}
title: {title}
root_scope: work
primary_scope:
  kind: repo
  id: github:Example-Org/sample-gateway
status: active
updated: 2026-08-25
---

# {title}

{text}
"""
    (repository / "Runtime.md").write_text(
        frontmatter.format(
            memory_id="mem-sample-runtime",
            title="Sample runtime",
            text="DEV deployment uses zone-one and team-space for the sample API.",
        ),
        encoding="utf-8",
    )
    (repository / "Telemetry.md").write_text(
        frontmatter.format(
            memory_id="mem-sample-telemetry",
            title="Sample telemetry",
            text="The collector reads stdout and uses packet forwarding to telemetry.",
        ),
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)

    response = MemoryService(settings).recall(
        "sample-gateway DEV collector missing zone-one team-space API logs "
        "stdout packet forwarding telemetry dashboard archive shipping alerts "
        "stream agent",
        repository="sample-gateway",
        root_scope="work",
        limit=10,
    )

    # Each note holds only a part of the question. Both notes lead the evidence.
    assert {item.memory_id for item in response.evidence[:2]} == {
        "mem-sample-runtime",
        "mem-sample-telemetry",
    }


def test_general_recall_skips_exact_and_relationship_prescans(
    benchmark_settings: Settings,
    monkeypatch,
) -> None:
    service = MemoryService(benchmark_settings)

    def unexpected(*args, **kwargs):
        raise AssertionError("general recall must not run a pre-search scan")

    monkeypatch.setattr(service.engine, "get", unexpected)
    monkeypatch.setattr(service.engine, "mentioned_documents", unexpected)

    response = service.recall(
        "Explain the current authentication retry behavior and all related "
        "deployment safeguards for a transient upstream failure",
        limit=3,
    )

    assert response.evidence


def test_recall_routes_exact_neighbors_and_relationship_path(
    benchmark_settings: Settings,
) -> None:
    service = MemoryService(benchmark_settings)
    exact = service.recall("mem-demo-777")
    assert exact.intent == "exact"
    assert any(
        item.target_path == "core/Workflows/Graph Refresh.md"
        for item in exact.relationships
    )
    relationship = service.recall(
        "How is DEMO-777 Memory Refresh Safety related to "
        "Canonical Memory Authority?"
    )
    assert relationship.intent == "search"
    assert relationship.evidence
    assert any(
        item.path.endswith("Repos/demo/Tickets/DEMO-777/_ticket.md")
        or item.path.endswith("Decisions/Memory Authority.md")
        for item in relationship.citations
    )


@pytest.mark.quiet
def test_parallel_recall_is_consistent_and_fast(
    benchmark_settings: Settings,
) -> None:
    service = MemoryService(benchmark_settings)
    queries = [
        "ALPHA-142",
        "background without terminal",
        "canonical memory source of truth",
        "current credential rotation",
    ] * 10

    def run(query: str) -> tuple[list[str], float]:
        started = time.perf_counter()
        result = service.recall(query, limit=3)
        return [item.memory_id for item in result.evidence], (time.perf_counter() - started) * 1000

    expected = {query: run(query)[0] for query in set(queries)}
    assert expected["ALPHA-142"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(run, queries))
    # Parallel recall gives the same notes as serial recall.
    assert [notes for notes, _ in outcomes] == [expected[query] for query in queries]
    assert sorted(duration for _, duration in outcomes)[37] < 250


def test_an_unknown_topic_returns_the_best_leads(
    benchmark_settings: Settings,
) -> None:
    service = MemoryService(benchmark_settings)
    packet = service.recall("What is the launch date of Project Zephyr?")
    assert packet.evidence, "low-confidence recall must still return leads"
    assert packet.citations
    assert "answer" not in " ".join(packet.warnings)


def test_candidate_limits_count_documents_not_repeated_chunks(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    repeated_sections = "\n\n".join(
        f"## Section {index}\nshared deduplication phrase"
        for index in range(12)
    )
    (vault / "Long.md").write_text(
        "\n".join(
            (
                "---",
                "memory_id: mem-long",
                "title: Long record",
                "status: active",
                "---",
                "",
                "# Long record",
                repeated_sections,
            )
        ),
        encoding="utf-8",
    )
    (vault / "Short.md").write_text(
        "\n".join(
            (
                "---",
                "memory_id: mem-short",
                "title: Short record",
                "status: active",
                "---",
                "",
                "# Short record",
                "",
                "shared deduplication phrase",
            )
        ),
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
    scope = ScopeFilter(status="active")

    lexical = engine._lexical("shared deduplication phrase", scope, 2)
    semantic = engine._semantic("shared deduplication phrase", scope, 2)

    assert {hit.memory_id for hit in lexical} == {"mem-long", "mem-short"}
    assert {hit.memory_id for hit in semantic} == {"mem-long", "mem-short"}


def _quota_hit(
    memory_id: str,
    *,
    lex: int | None = None,
    sem: int | None = None,
    score: float = 0.0,
    heading: str = "Main",
    text: str = "",
    segment: str = "0",
) -> "SearchHit":
    from ai_memory_mcp.models import SearchHit

    ranks = {k: v for k, v in (("lexical", lex), ("semantic", sem)) if v is not None}
    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=f"core/{memory_id}.md",
        title=memory_id,
        heading=heading,
        # Two notes with the same text would count as a repeated text.
        text=text or f"body of {memory_id}",
        score=score,
        ranks=ranks,
        segment_id=f"{memory_id}:{segment}",
    )


def test_channel_quota_protects_single_channel_leaders_and_best_slice() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    both = [
        _quota_hit(f"both-{i:02d}", lex=i + 10, sem=i + 10, score=0.70 - i * 0.01)
        for i in range(1, 21)
    ]
    sem_lead = _quota_hit("sem-1", sem=1, score=0.45)
    lex_weak = _quota_hit("lex-1", lex=1, score=0.44, heading="Overview", text="intro", segment="0")
    lex_best = _quota_hit(
        "lex-1", lex=2, score=0.43, heading="Shutdown", text="pressure limit 410 shut down", segment="1"
    )
    results = RetrievalEngine._rerank_hits(
        "pressure shut down",
        [*both, sem_lead, lex_weak, lex_best],
        14,
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        window=10,
    )
    top_ids = [hit.memory_id for hit in results[:10]]
    # Unprotected leaders stay in their original order; promoted notes come at the end in score order.
    assert top_ids[:8] == [f"both-{i:02d}" for i in range(1, 9)]
    assert top_ids[8:10] == ["sem-1", "lex-1"]
    assert results[9].segment_id == "lex-1:1"


def test_channel_quota_counts_distinct_notes_when_one_note_has_several_slices() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    # One note holds lexical ranks 1, 2, 3, 4; a second note at lexical rank 5
    # must still count as the 2nd distinct lexical note (quota = int(5 * 0.4) = 2).
    multi = [
        _quota_hit("multi", lex=i, sem=i, score=0.90 - i * 0.01, segment=str(i))
        for i in range(1, 5)
    ]
    fillers = [
        _quota_hit(f"fill-{i}", lex=i + 10, sem=i + 10, score=0.70 - i * 0.01)
        for i in range(1, 6)
    ]
    second_lex = _quota_hit("lex-2nd-note", lex=5, score=0.40)
    results = RetrievalEngine._rerank_hits(
        "query",
        [*multi, *fillers, second_lex],
        9,
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        window=5,
    )
    top_ids = [hit.memory_id for hit in results[:5]]
    assert "lex-2nd-note" in top_ids
    assert top_ids[-1] == "lex-2nd-note"


def test_reranker_window_gives_vectors_a_larger_share() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    both = [_quota_hit(f"both-{i}", lex=20 + i, sem=20 + i, score=0.9 - i * 0.01) for i in range(10)]
    lexical = [_quota_hit(f"lex-{i}", lex=i, score=0.4) for i in range(1, 11)]
    semantic = [_quota_hit(f"sem-{i}", sem=i, score=0.4) for i in range(1, 11)]

    def window(for_reranker: bool) -> tuple[int, int]:
        results = RetrievalEngine._rerank_hits(
            "query", [*both, *lexical, *semantic], 10,
            datetime(2026, 6, 1, tzinfo=timezone.utc), window=10, for_reranker=for_reranker,
        )
        ids = [hit.memory_id for hit in results[:10]]
        return sum(i.startswith("lex-") for i in ids), sum(i.startswith("sem-") for i in ids)

    assert window(False) == (4, 4)
    assert window(True) == (2, 7)


def test_channel_quota_handles_small_limit() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    hits = [
        _quota_hit("both-1", lex=5, sem=5, score=0.80),
        _quota_hit("both-2", lex=6, sem=6, score=0.75),
        _quota_hit("lex-1", lex=1, score=0.40),
    ]
    # limit=2 -> quota=int(2 * 0.4)=0, so no promotion and order stays by score.
    results = RetrievalEngine._rerank_hits(
        "query", hits, 2, datetime(2026, 6, 1, tzinfo=timezone.utc)
    )
    assert [hit.memory_id for hit in results] == ["both-1", "both-2"]


def test_channel_quota_never_evicts_exact_identifier_or_phrase_hits() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    # Protected notes docA (2 slices) and docB (2 slices) plus rank-1 exact hit fill window=5;
    # docC (semantic #2) enters by evicting a duplicate slice of docA/docB, never the exact hit.
    exact = _quota_hit("exact-doc", lex=10, sem=10, score=0.80, text="incident INC-9999 report")
    phrase = _quota_hit("phrase-doc", lex=11, sem=11, score=0.79, text="the blue harbor key")
    doc_a = [
        _quota_hit("docA", lex=1, sem=1, score=0.78 - i * 0.01, segment=str(i))
        for i in range(2)
    ]
    doc_b = [
        _quota_hit("docB", lex=2, sem=3, score=0.75 - i * 0.01, segment=str(i))
        for i in range(2)
    ]
    doc_c = _quota_hit("docC", sem=2, score=0.40)

    res_id = RetrievalEngine._rerank_hits(
        "INC-9999",
        [exact, *doc_a, *doc_b, doc_c],
        9,
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        window=5,
    )
    assert "exact-doc" in [hit.memory_id for hit in res_id[:5]]
    assert "docC" in [hit.memory_id for hit in res_id[:5]]

    res_phrase = RetrievalEngine._rerank_hits(
        '"blue harbor key"',
        [phrase, *doc_a, *doc_b, doc_c],
        9,
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        window=5,
    )
    assert "phrase-doc" in [hit.memory_id for hit in res_phrase[:5]]
    assert "docC" in [hit.memory_id for hit in res_phrase[:5]]


def test_channel_quota_evicts_extra_slices_of_protected_notes_for_missing_protected() -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.retrieval import RetrievalEngine

    # docA (3 slices) + docB (2 slices) fill window=5; docC (protected semantic #2)
    # must enter by evicting a non-first slice while keeping docA and docB present.
    doc_a = [_quota_hit("docA", lex=1, sem=1, score=0.90 - i * 0.01, segment=str(i)) for i in range(3)]
    doc_b = [_quota_hit("docB", lex=2, sem=3, score=0.85 - i * 0.01, segment=str(i)) for i in range(2)]
    doc_c = _quota_hit("docC", sem=2, score=0.40)
    res = RetrievalEngine._rerank_hits(
        "query",
        [*doc_a, *doc_b, doc_c],
        9,
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        window=5,
    )
    top_ids = [hit.memory_id for hit in res[:5]]
    assert {"docA", "docB", "docC"} <= set(top_ids)
