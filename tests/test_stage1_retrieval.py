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


def test_bridge_never_reaches_restricted_notes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _note(
        vault,
        "Services/Quillon Billing.md",
        "mem-quillon",
        "Quillon Billing Service",
        "The Quillon billing service runs nightly. [[Sealed Roster]] owns it.",
    )
    _note(
        vault,
        "Restricted/Sealed Roster.md",
        "mem-sealed",
        "Sealed Roster",
        "## Contact\n\nBackup: SEALED-CANARY-01 contact.",
    )
    engine = _engine(tmp_path)
    seed = _seed(engine, "mem-quillon")
    hits = engine._bridge_expand(BRIDGE_QUERY, [seed], ScopeFilter(), 8)
    assert {hit.memory_id for hit in hits} == {"mem-quillon"}
    assert not any("SEALED-CANARY" in hit.text for hit in hits)
    packet = engine.search(BRIDGE_QUERY, limit=10)
    assert not any("SEALED-CANARY" in item.text for item in packet.results)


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
