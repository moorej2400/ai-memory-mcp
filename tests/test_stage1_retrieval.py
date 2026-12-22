"""Regression tests for the stage-1 retrieval candidate.

The tests cover edge subtokens, the fusion slice cap with interpolated ranks,
and the multi-hop bridge over direct note-to-note links.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.config import Settings
from ai_memory_mcp.graph_builder import build_memory_graph
from ai_memory_mcp.index import build_index
from ai_memory_mcp.memory_graph import MemoryGraph
from ai_memory_mcp.models import ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import (
    MAX_FUSION_SLICES_PER_DOC,
    MAX_SLICES_PER_DOC,
    RetrievalEngine,
)
from ai_memory_mcp.text import compound_subtokens

BRIDGE_QUERY = "Who is the backup contact for the Quillon billing service?"


# ---------------------------------------------------------------------------
# Edge subtokens
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Owner: Example Team", "owner"),
        ("Backup: on-call rotation", "backup"),
        ("Ask in #ops for help", "ops"),
        ("Use the /deploy command", "deploy"),
        ("prefix_ value", "prefix"),
    ],
)
def test_edge_punctuation_tokens_yield_plain_subtokens(text: str, expected: str) -> None:
    assert expected in compound_subtokens(text)


def test_interior_compound_tokens_still_split() -> None:
    parts = compound_subtokens("posting_batch_size and retryPolicy")
    assert {"posting", "batch", "size", "retry", "policy"} <= set(parts)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _note(
    root: Path,
    relative: str,
    memory_id: str,
    title: str,
    body: str,
    *,
    related: list[str] | None = None,
    scope: tuple[str, str] | None = None,
) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["---", f"memory_id: {memory_id}", f"title: {title}", "status: active"]
    if scope:
        lines.extend((f"scope_kind: {scope[0]}", f"scope_id: {scope[1]}"))
    if related:
        lines.append("related:")
        lines.extend(f'  - "{item}"' for item in related)
    lines.extend(("---", "", f"# {title}", "", body, ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def _engine(tmp_path: Path) -> RetrievalEngine:
    settings = Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "out" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
    )
    build_index(settings, force=True)
    build_memory_graph(settings, tmp_path / "out")
    return RetrievalEngine(settings, graph_path=tmp_path / "out" / "graph.json")


def _seed(engine: RetrievalEngine, memory_id: str, score: float = 0.8) -> SearchHit:
    with engine.index.connection() as connection:
        row = connection.execute(
            "SELECT c.*, d.updated, d.review_after FROM chunks c "
            "JOIN documents d USING(memory_id) WHERE c.memory_id = ? "
            "ORDER BY c.ordinal LIMIT 1",
            [memory_id],
        ).fetchone()
    assert row is not None, memory_id
    return SearchHit(
        memory_id=row["memory_id"],
        source_id=row["source_id"],
        path=row["path"],
        title=row["title"],
        heading=row["heading"],
        text=row["text"],
        score=score,
        ranks={"lexical": 1},
        signals={"lexical": score},
        reasons=["title match"],
        segment_id=str(row["chunk_id"]),
    )


@pytest.fixture
def bridge_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Services/Quillon Billing.md",
        "mem-quillon",
        "Quillon Billing Service",
        "The Quillon billing service runs nightly. [[Ledger Team]] owns it.",
        scope=("project", "ledger"),
    )
    _note(
        vault,
        "Teams/Ledger Team.md",
        "mem-ledger-team",
        "Ledger Team",
        "The team owns invoices.\n\n## Contact\n\nBackup: the weekly on-call engineer.",
        scope=("project", "ledger"),
    )
    # Same scope hub as the seed, but no note-to-note link.
    _note(
        vault,
        "Teams/Hub Only.md",
        "mem-hub-only",
        "Hub Only",
        "## Contact\n\nBackup contact: a different rotation.",
        scope=("project", "ledger"),
    )
    return vault


def _bridged(hits: list[SearchHit]) -> dict[str, SearchHit]:
    return {
        hit.memory_id: hit
        for hit in hits
        if "multi-hop graph bridge" in hit.reasons
    }


# ---------------------------------------------------------------------------
# Graph neighbors
# ---------------------------------------------------------------------------
def test_direct_note_neighbors_ignore_belongs_to_hubs(
    tmp_path: Path, bridge_vault: Path
) -> None:
    engine = _engine(tmp_path)
    graph = MemoryGraph(tmp_path / "out" / "graph.json")
    seed = _seed(engine, "mem-quillon")
    neighbors = graph.direct_note_neighbors(seed.path)
    paths = {item["path"] for item in neighbors}
    assert any(path.endswith("Teams/Ledger Team.md") for path in paths)
    assert not any(path.endswith("Teams/Hub Only.md") for path in paths)
    assert {item["relation"] for item in neighbors} <= {"declared-related", "body-link"}


def test_direct_note_neighbors_follow_declared_related(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(vault, "A/Alpha Note.md", "mem-alpha", "Alpha Note", "Alpha text.",
          related=["[[Beta Note]]"])
    _note(vault, "B/Beta Note.md", "mem-beta", "Beta Note", "Beta text.")
    engine = _engine(tmp_path)
    graph = MemoryGraph(tmp_path / "out" / "graph.json")
    neighbors = graph.direct_note_neighbors(_seed(engine, "mem-alpha").path)
    assert [item["relation"] for item in neighbors] == ["declared-related"]
    assert neighbors[0]["path"].endswith("B/Beta Note.md")


# ---------------------------------------------------------------------------
# Bridge expansion
# ---------------------------------------------------------------------------
def test_bridge_adds_linked_neighbor_and_ignores_scope_hub(
    tmp_path: Path, bridge_vault: Path
) -> None:
    engine = _engine(tmp_path)
    seed = _seed(engine, "mem-quillon")
    hits = engine._bridge_expand(BRIDGE_QUERY, [seed], ScopeFilter(), 8)
    bridged = _bridged(hits)
    assert "mem-ledger-team" in bridged
    assert "mem-hub-only" not in {hit.memory_id for hit in hits}
    added = bridged["mem-ledger-team"]
    assert added.heading == "Contact"
    assert added.score <= seed.score * 1.015 + 1e-9


def test_bridge_skips_a_top_hit_with_an_exact_reason(
    tmp_path: Path, bridge_vault: Path
) -> None:
    engine = _engine(tmp_path)
    seed = _seed(engine, "mem-quillon")
    seed.reasons.append("exact phrase")
    hits = engine._bridge_expand(BRIDGE_QUERY, [seed], ScopeFilter(), 8)
    assert [hit.memory_id for hit in hits] == ["mem-quillon"]


def test_bridge_respects_scope_filters(tmp_path: Path, bridge_vault: Path) -> None:
    engine = _engine(tmp_path)
    seed = _seed(engine, "mem-quillon")
    scope = ScopeFilter(path_prefix="Services")
    hits = engine._bridge_expand(BRIDGE_QUERY, [seed], scope, 8)
    assert {hit.memory_id for hit in hits} == {"mem-quillon"}


def test_bridge_never_reaches_hidden_notes(tmp_path: Path) -> None:
    from ai_memory_mcp.config import MemorySource

    vault = tmp_path / "vault"
    extra_root = tmp_path / "extra"
    hidden_dir = extra_root / "Sealed"
    _note(
        vault,
        "Services/Quillon Billing.md",
        "mem-quillon",
        "Quillon Billing Service",
        "The Quillon billing service runs nightly. [[Sealed Roster]] owns it.",
    )
    _note(
        extra_root,
        "Sealed/Sealed Roster.md",
        "mem-sealed",
        "Sealed Roster",
        "## Contact\n\nBackup: SEALED-CANARY-01 contact.",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "out" / "graph.json",
        retrieval_sources=(MemorySource(source_id="extra", root=extra_root),),
        hidden_paths=(hidden_dir,),
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
    )
    build_index(settings, force=True)
    build_memory_graph(settings, tmp_path / "out")
    engine = RetrievalEngine(settings, graph_path=tmp_path / "out" / "graph.json")
    seed = _seed(engine, "mem-quillon")
    hits = engine._bridge_expand(BRIDGE_QUERY, [seed], ScopeFilter(), 8)
    assert {hit.memory_id for hit in hits} == {"mem-quillon"}
    assert not any("SEALED-CANARY" in hit.text for hit in hits)
    packet = engine.search(BRIDGE_QUERY, limit=10)
    assert not any("SEALED-CANARY" in item.text for item in packet.results)


def test_bridge_does_not_reinsert_superseded_note_above_successor(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Services/Quillon.md",
        "mem-quillon",
        "Quillon Billing Service",
        "Quillon billing service runs nightly. Escalation owner is [[Legacy Roster]].",
    )
    _note(
        vault,
        "Teams/Legacy Roster.md",
        "mem-legacy-roster",
        "Legacy Roster",
        "## Escalation\n\nBackup pager rotation contact is Old Person.",
    )
    p = vault / "Teams/Current Roster.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "---\n"
        "memory_id: mem-current-roster\n"
        "title: Current Roster\n"
        "status: active\n"
        "updated: 2026-08-02\n"
        "supersedes:\n"
        "  - '[[Teams/Legacy Roster]]'\n"
        "---\n\n"
        "# Current Roster\n\n"
        "## Escalation\n\n"
        "Backup pager rotation contact is New Person.\n",
        encoding="utf-8",
    )
    engine = _engine(tmp_path)
    packet = engine.search(
        "who is the backup pager rotation contact for Quillon billing service?",
        limit=5,
    )
    ids = [hit.memory_id for hit in packet.results]
    assert "mem-legacy-roster" not in ids
    assert "mem-current-roster" in ids[:2]


def test_bridge_preserves_answer_slice_when_another_slice_is_already_in_hits(
    tmp_path: Path,
) -> None:
    padding = "\n\n".join(
        f"Background status note {i} covering routine quarterly checks." for i in range(1, 35)
    )
    # (a) Active multi-section linked note whose Intro/Middle slices are already
    # in hits, while the bridge finds the answer in Thresholds.
    dir_a = tmp_path / "case_a"
    vault_a = dir_a / "vault"
    _note(
        vault_a,
        "Services/Cobalt Router.md",
        "mem-cobalt",
        "Cobalt Router",
        "Cobalt Router outage failover policy uses [[Regional Runbook]] for recovery settings.",
    )
    _note(
        vault_a,
        "Ops/Regional Runbook.md",
        "mem-runbook",
        "Regional Runbook",
        "## Intro\n\nCobalt Router outage failover general overview for cobalt router outage failover.\n\n"
        "## Middle\n\nCobalt Router outage failover summary for cobalt router outage failover.\n\n"
        f"## Details\n\n{padding}\n\n"
        "## Thresholds\n\nSet draining timers to 17 seconds during recovery.",
    )
    for index in range(10):
        _note(
            vault_a,
            f"Notes/Memo {index:02d}.md",
            f"mem-dup-{index:02d}",
            f"Cobalt Router Log {index:02d}",
            f"Cobalt Router outage failover memo {index:02d} ran cleanly in staging.",
        )
    packet_a = _engine(dir_a).search("Cobalt Router outage failover drain timer", limit=5)
    keys_a = [(h.memory_id, h.segment_id) for h in packet_a.results]
    assert len(keys_a) == len(set(keys_a))
    assert any(
        h.memory_id == "mem-runbook" and h.heading == "Thresholds" and "17 seconds" in h.text
        for h in packet_a.results
    )

    # (b) Superseded linked note whose active successor already has Intro/Middle
    # in hits, while the redirected bridge targets Thresholds with the answer.
    dir_b = tmp_path / "case_b"
    vault_b = dir_b / "vault"
    _note(
        vault_b,
        "Services/Cobalt Router.md",
        "mem-cobalt",
        "Cobalt Router",
        "Cobalt Router outage failover policy uses [[Legacy Runbook]] for recovery settings.",
    )
    legacy = vault_b / "Ops/Legacy Runbook.md"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        "---\n"
        "memory_id: mem-legacy-runbook\n"
        "title: Legacy Runbook\n"
        "status: active\n"
        "superseded_by: mem-current-runbook#thresholds\n"
        "---\n\n"
        "# Legacy Runbook\n\n"
        "## Thresholds\n\nSet draining timers to 99 seconds during recovery.\n",
        encoding="utf-8",
    )
    _note(
        vault_b,
        "Ops/Current Runbook.md",
        "mem-current-runbook",
        "Current Runbook",
        "## Intro\n\nCobalt Router outage failover general overview for cobalt router outage failover.\n\n"
        "## Middle\n\nCobalt Router outage failover summary for cobalt router outage failover.\n\n"
        f"## Details\n\n{padding}\n\n"
        "## Thresholds\n\nSet draining timers to 17 seconds during recovery.",
    )
    for index in range(10):
        _note(
            vault_b,
            f"Notes/Memo {index:02d}.md",
            f"mem-dup-{index:02d}",
            f"Cobalt Router Log {index:02d}",
            f"Cobalt Router outage failover memo {index:02d} ran cleanly in staging.",
        )
    packet_b = _engine(dir_b).search("Cobalt Router outage failover drain timer", limit=5)
    keys_b = [(h.memory_id, h.segment_id) for h in packet_b.results]
    assert len(keys_b) == len(set(keys_b))
    assert "mem-legacy-runbook" not in [h.memory_id for h in packet_b.results]
    assert any(
        h.memory_id == "mem-current-runbook"
        and h.heading == "Thresholds"
        and "17 seconds" in h.text
        for h in packet_b.results
    )
# ---------------------------------------------------------------------------
# Score-margin fusion, full-title bonus, and slice coverage ordering
# ---------------------------------------------------------------------------
def test_fusion_preserves_score_margin_and_handles_edge_scores(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(vault, "Notes/A.md", "mem-a", "Note A", "Body A.")
    engine = _engine(tmp_path)
    engine.provider = object()

    def _hit(mid: str, score: float) -> SearchHit:
        return SearchHit(
            memory_id=mid,
            source_id="core",
            path=f"core/{mid}.md",
            title=mid,
            heading="",
            text="body",
            score=score,
            updated="2026-08-01",
        )

    # Tied reciprocal ranks (1+2 vs 2+1), but mem-strong dominates lexical BM25
    # while barely trailing semantic; only score-margin fusion breaks the tie.
    fused = {
        h.memory_id: h
        for h in engine._fuse(
            {
                "lexical": [_hit("mem-strong", 0.92), _hit("mem-weak", 0.55)],
                "semantic": [_hit("mem-weak", 0.80), _hit("mem-strong", 0.78)],
            }
        )
    }
    assert fused["mem-strong"].score > fused["mem-weak"].score

    # Zero scores, single-channel results, and saturated lexical scores stay bounded and ordered.
    zero = engine._fuse({"lexical": [_hit("a", 0.0)], "semantic": [_hit("a", 0.0)]})
    assert len(zero) == 1 and 0.0 < zero[0].score <= 1.0

    lex_only = {h.memory_id: h for h in engine._fuse({"lexical": [_hit("a", 0.9), _hit("b", 0.5)], "semantic": []})}
    assert lex_only["a"].score > lex_only["b"].score

    saturated = {h.memory_id: h for h in engine._fuse({"lexical": [_hit("a", 1.0), _hit("b", 0.9)], "semantic": []})}
    assert saturated["a"].score > saturated["b"].score


def test_long_section_late_variant_answer_orders_first_with_valid_slice_metadata(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    # One long note among a second note with common words so BM25 IDF is positive:
    # Overview is short and repeats exact query words ("harbor upload"), giving
    # it lexical rank #1. The late chunk of the long Operations section holds the
    # answer using word variants ("uploads", "retries", "stalling") and covers
    # more of the question, so slice-coverage ordering must promote it before
    # cutting to limit=1.
    padding = "\n\n".join(
        f"Routine harbor service status paragraph {index}: standard checks completed on schedule "
        "with normal throughput and zero queue growth across regional collectors."
        for index in range(1, 20)
    )
    body = (
        "## Overview\n\n"
        "Harbor upload summary: harbor upload queue, harbor upload status.\n\n"
        "## Operations\n\n"
        "Harbor gateway upload policy overview for regional teams.\n\n"
        f"{padding}\n\n"
        "When stalling harbor uploads hit retries, they wait 42 seconds "
        "before failing over to node beta."
    )
    _note(vault, "Ops/Harbor Gateway.md", "mem-harbor", "Harbor Gateway", body)
    for index in range(4):
        _note(
            vault,
            f"Notes/Background {index}.md",
            f"mem-bg-{index}",
            f"Background {index}",
            f"General operations memo {index} covering weekly deployments and queue health.",
        )
    engine = _engine(tmp_path)
    packet = engine.search(
        "harbor upload stalled retry wait",
        limit=1,
    )
    assert len(packet.results) == 1
    top = packet.results[0]
    assert top.memory_id == "mem-harbor"
    assert top.heading == "Operations"
    assert top.slice_id == "mem-harbor#operations"
    assert "wait 42 seconds" in top.text
    from ai_memory_mcp import constants
    assert len(top.text) <= constants.CONTEXT_MAX_CHARS
    # Verify slice hash and line span match the indexed chunk row.
    chunks = engine.index.chunks_for_memories(["mem-harbor"])["mem-harbor"]
    row = next(c for c in chunks if "wait 42 seconds" in str(c["text"]))
    assert top.segment_id == str(row["chunk_id"])
    assert top.slice_sha256 == str(row["slice_sha256"])
    assert top.line_start == int(row["line_start"])
    assert top.line_end == int(row["line_end"])
    assert top.line_start > 1 and top.line_end >= top.line_start


def test_full_two_word_title_bonus_outweighs_partial_title_match(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(vault, "Notes/A.md", "mem-a", "Note A", "Body A.")
    engine = _engine(tmp_path)
    from datetime import datetime, timezone

    now = datetime(2026, 8, 10, tzinfo=timezone.utc)
    full = SearchHit(
        memory_id="mem-full",
        source_id="core",
        path="core/Full.md",
        title="Beacon Service",
        heading="",
        text="Handles nightly sync.",
        score=0.50,
        updated="2026-08-01",
        ranks={"lexical": 1},
    )
    partial = SearchHit(
        memory_id="mem-partial",
        source_id="core",
        path="core/Partial.md",
        title="Beacon Service Operations",
        heading="",
        text="Handles nightly sync.",
        score=0.50,
        updated="2026-08-01",
        ranks={"lexical": 1},
    )
    ranked = engine._rerank_hits("beacon service timeout", [partial, full], 5, now)
    by_id = {hit.memory_id: hit for hit in ranked}
    # Full 2-word title gets +0.06 instead of partial +0.02 (delta = +0.04).
    assert by_id["mem-full"].score - by_id["mem-partial"].score == pytest.approx(0.04)


def test_generic_two_word_title_does_not_beat_note_that_answers(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Guides/Rate Limit.md",
        "mem-generic",
        "Rate Limit",
        "This page collects general background notes on HTTP traffic policies.",
    )
    _note(
        vault,
        "Services/Gateway.md",
        "mem-answer",
        "Edge Gateway Operations",
        "## Throttling\n\n"
        "Edge gateway rate limit rejects bursts above 600 requests per minute with HTTP 429 "
        "and sets a Retry-After header for rate limit callers.",
    )
    engine = _engine(tmp_path)
    packet = engine.search("what happens when edge gateway rate limit rejects bursts", limit=5)
    assert packet.results[0].memory_id == "mem-answer"


def test_exact_identifier_stays_first_above_full_title_match(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Guides/Deploy Failure.md",
        "mem-title",
        "Deploy Failure",
        "Deploy failure notes describe general rollback steps for every service.",
    )
    _note(
        vault,
        "Incidents/INC-904.md",
        "mem-id",
        "Postmortem Summary",
        "Incident INC-904 recorded a deploy failure caused by a stale lockfile.",
    )
    engine = _engine(tmp_path)
    packet = engine.search("INC-904 deploy failure", limit=5)
    assert packet.results[0].memory_id == "mem-id"
    assert any(r.startswith("exact identifier") for r in packet.results[0].reasons)


def test_joint_coverage_places_linked_note_after_top_seed_above_near_duplicates(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Services/Cobalt Router.md",
        "mem-named",
        "Cobalt Router",
        "Cobalt Router outage failover policy: cobalt router handles outage failover "
        "via [[Alpha Memo]] and [[Regional Runbook]] for recovery settings.",
    )
    _note(
        vault,
        "Ops/Alpha Memo.md",
        "mem-weaker-link",
        "Alpha Memo",
        "## Recovery Notes\n\nDrain timer guidance is listed in the runbook.",
    )
    _note(
        vault,
        "Ops/Regional Runbook.md",
        "mem-linked",
        "Regional Runbook",
        "## Recovery Settings\n\nUse a drain timer with backoff window of 17 seconds during service recovery.",
    )
    for index in range(10):
        _note(
            vault,
            f"Notes/Memo {index:02d}.md",
            f"mem-dup-{index:02d}",
            f"Cobalt Router Log {index:02d}",
            f"Cobalt Router outage failover report {index:02d}: "
            "cobalt router outage failover ran cleanly in staging.",
        )
    for index in range(30):
        _note(
            vault,
            f"Notes/Filler {index:02d}.md",
            f"mem-fill-{index:02d}",
            f"Filler {index:02d}",
            f"Quarterly office report {index:02d} on catering and building access.",
        )
    engine = _engine(tmp_path)
    packet = engine.search("Cobalt Router outage failover drain timer backoff window", limit=5)
    ids = [hit.memory_id for hit in packet.results]
    assert ids[0] == "mem-named"
    assert ids[1] == "mem-linked"
    assert ids[2] == "mem-weaker-link"


# ---------------------------------------------------------------------------
# Fusion slice cap
# ---------------------------------------------------------------------------
def test_slice_cap_interpolation_does_not_shift_other_documents(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    sections = "\n\n".join(
        f"## Section {index}\n\nThe zephyr gasket torque value {index}."
        for index in range(MAX_SLICES_PER_DOC + 4)
    )
    _note(vault, "Big/Gasket Guide.md", "mem-big", "Gasket Guide", sections)
    _note(vault, "Small/Zephyr Card.md", "mem-small", "Zephyr Card",
          "The zephyr gasket torque card.")
    _note(vault, "Other/Gasket Memo.md", "mem-other", "Gasket Memo",
          "A zephyr gasket memo.")
    engine = _engine(tmp_path)
    hits = engine._lexical("zephyr gasket torque", ScopeFilter(), 10)

    per_doc: dict[str, list[SearchHit]] = {}
    for hit in hits:
        per_doc.setdefault(hit.memory_id, []).append(hit)
    assert len(per_doc["mem-big"]) > MAX_SLICES_PER_DOC
    assert len(per_doc["mem-big"]) <= MAX_FUSION_SLICES_PER_DOC

    # Primary slices (at most MAX_SLICES_PER_DOC per note) take the ranks
    # 1..N without gaps, so extra slices never push another note down.
    primary = hits[: len(hits) - (len(per_doc["mem-big"]) - MAX_SLICES_PER_DOC)]
    assert [hit.ranks["lexical"] for hit in primary] == list(range(1, len(primary) + 1))
    for memory_id in ("mem-small", "mem-other"):
        assert all(hit in primary for hit in per_doc[memory_id])

    # Extra slices get an interpolated rank inside the primary range.
    secondary = hits[len(primary):]
    assert secondary
    assert all(hit.memory_id == "mem-big" for hit in secondary)
    assert all(1 <= hit.ranks["lexical"] <= len(primary) + 1 for hit in secondary)
