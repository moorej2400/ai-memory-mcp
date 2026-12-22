"""Round 4 tests for Findings 3, 7 (graph), 10 (chunking), and 12 (text/FTS)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_memory_mcp import retrieval_eval as eval_module
from ai_memory_mcp import text
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.graph_builder import build_memory_graph
from ai_memory_mcp import index as index_module
from ai_memory_mcp.intake import parse_markdown
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.service import MemoryService


def _make_service(tmp_path: Path) -> tuple[MemoryService, Path]:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    return MemoryService(settings), vault


def _write_note(
    vault: Path,
    relative: str,
    memory_id: str,
    title: str,
    body: str,
    *,
    header: str = "",
    status: str = "active",
) -> Path:
    path = vault / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = f"{header.strip()}\n" if header.strip() else ""
    path.write_text(
        f"---\nmemory_id: {memory_id}\ntitle: {title}\nstatus: {status}\n{extra}---\n"
        f"# {title}\n\n{body}\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Finding 3: Single scope / status eligibility rule
# ---------------------------------------------------------------------------


def test_explicit_project_metadata_overrides_folder_alias(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "Projects/North/proposal.md",
        "mem-proposal",
        "Proposal",
        "South alone owns this plan.",
        header="related_projects: [South]",
    )
    assert service.sync().ok

    north = service.recall("plan?", project="North")
    assert "mem-proposal" not in {e.memory_id for e in north.evidence}

    south = service.recall("plan?", project="South")
    assert [e.memory_id for e in south.evidence] == ["mem-proposal"]


def test_folder_alias_used_as_fallback_when_header_declares_no_project(
    tmp_path: Path,
) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "Projects/North/roadmap.md",
        "mem-north-roadmap",
        "North Roadmap",
        "North owns this roadmap.",
    )
    assert service.sync().ok

    north = service.recall("roadmap?", project="North")
    assert [e.memory_id for e in north.evidence] == ["mem-north-roadmap"]


def test_explicit_repo_metadata_overrides_folder_alias(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "Repos/old-repo/design.md",
        "mem-design",
        "Design",
        "Service moved to new-repo.",
        header="related_repos: [new-repo]",
    )
    assert service.sync().ok

    old = service.recall("service moved", repository="old-repo")
    assert "mem-design" not in {e.memory_id for e in old.evidence}

    new = service.recall("service moved", repository="new-repo")
    assert [e.memory_id for e in new.evidence] == ["mem-design"]


def test_archived_slice_ticket_does_not_match_active_ticket_filter(
    tmp_path: Path,
) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "area.md",
        "mem-area",
        "Area",
        "## New\nCurrent door code 1456.\n\n"
        "## Old\n%% slice: id=mem-area#old kind=fact status=archived %%\n"
        "Only old ID XX-751.",
    )
    assert service.sync().ok

    active_ticket = service.recall("door code?", ticket="XX-751")
    assert "mem-area" not in {e.memory_id for e in active_ticket.evidence}

    # Active section remains findable without the archived ticket filter.
    general = service.recall("door code?")
    assert [e.memory_id for e in general.evidence] == ["mem-area"]


def test_archived_whole_note_retains_its_ticket_when_querying_archived_status(
    tmp_path: Path,
) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "retired.md",
        "mem-retired",
        "Retired",
        "Legacy incident XX-902 details.",
        status="archived",
    )
    assert service.sync().ok

    active_hit = service.recall("legacy incident", ticket="XX-902")
    assert "mem-retired" not in {e.memory_id for e in active_hit.evidence}

    archived_hit = service.recall("legacy incident", ticket="XX-902", status="archived")
    assert [e.memory_id for e in archived_hit.evidence] == ["mem-retired"]


def test_malformed_frontmatter_is_rejected_consistently(tmp_path: Path) -> None:
    raw_invalid = "---\nmemory_id: mem-mist\ntitle: mist\nstatus: archived\nother: [\n---\n# mist\n\nObsolete plan 2574.\n"
    raw_non_mapping = "---\n- item1\n- item2\n---\n# List\n\nBody.\n"

    _, _, err_invalid = parse_markdown(raw_invalid)
    assert err_invalid is not None
    _, _, err_list = parse_markdown(raw_non_mapping)
    assert err_list is not None

    service, vault = _make_service(tmp_path)
    (vault / "mist.md").write_text(raw_invalid, encoding="utf-8")
    sync = service.sync()
    assert sync.ok
    assert sync.index is not None and len(sync.index.parse_errors) == 1
    recall = service.recall("Obsolete plan 2574?", path_prefix="mist")
    assert recall.evidence == []


def test_retrieval_eval_fixture_scopes_match_production_scope_rule(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    p1 = _write_note(
        vault,
        "Projects/North/proposal.md",
        "mem-proposal",
        "Proposal",
        "South owns this.",
        header="related_projects: [South]",
    )
    p2 = _write_note(
        vault,
        "Repos/github--org--svc/Tickets/TK-55/note.md",
        "mem-tk",
        "Ticket Note",
        "## Active\nCurrent.\n\n## Old\n%% slice: id=mem-tk#old kind=fact status=archived %%\nOld XX-999.",
        header="primary_scope:\n  kind: repo\n  id: github:Org/svc",
    )
    fixtures = eval_module._parse_fixture_documents(vault)
    for path, mid in ((p1, "mem-proposal"), (p2, "mem-tk")):
        doc = text.parse_document(path, vault)
        prod = index_module.document_scope_aliases(doc)
        for kind in ("project", "repository", "ticket"):
            assert fixtures[mid].scopes[kind] == frozenset(prod[kind])


# ---------------------------------------------------------------------------
# Finding 7 (graph side): Only eligible active sections build graph edges
# ---------------------------------------------------------------------------


def test_archived_slice_wikilink_does_not_create_graph_edge(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "ma.md",
        "mem-ma",
        "Orchid site",
        "## Today\nOrchid site takes its water from the municipal supply.\n\n"
        "## Past\n%% slice: id=mem-ma#past kind=fact status=archived %%\n"
        "Water used to come from [[Juniper station]].",
    )
    _write_note(
        vault,
        "mb.md",
        "mem-mb",
        "Juniper station",
        "The operator on duty uses the valve code VC-620.",
    )
    assert service.sync().ok

    out_dir = tmp_path / "graph-out"
    summary = build_memory_graph(service.settings, out_dir)
    graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
    body_edges = [link for link in graph["links"] if link["relation"] == "body-link"]
    assert body_edges == []
    assert summary["body_links"] == 0

    rel = service.recall("What is the relationship between Orchid site and Juniper station?")
    assert rel.relationships == []

    water = service.recall(
        "What is the valve code of the station that supplies water to the Orchid site?"
    )
    assert not any("graph" in r for e in water.evidence for r in e.reasons)


def test_superseded_slice_wikilink_does_not_create_graph_edge(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "source.md",
        "mem-source",
        "Source Note",
        "## Current\nNow uses [[Active Target]].\n\n"
        "## Old\n%% slice: id=mem-source#old kind=fact status=superseded %%\n"
        "Formerly linked to [[Old Target]].",
    )
    _write_note(vault, "active.md", "mem-active", "Active Target", "Active details.")
    _write_note(vault, "old.md", "mem-old", "Old Target", "Old details.")
    assert service.sync().ok

    out_dir = tmp_path / "graph-out"
    build_memory_graph(service.settings, out_dir)
    graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
    pairs = {
        (link["source"], link["target"])
        for link in graph["links"]
        if link["relation"] == "body-link"
    }
    assert ("core::mem-active", "core::mem-source") in pairs
    assert ("core::mem-old", "core::mem-source") not in pairs


def test_archived_or_superseded_note_does_not_create_active_link_edges(
    tmp_path: Path,
) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "retired.md",
        "mem-retired",
        "Retired Note",
        "Used to link to [[Active Note]].",
        header="related: ['[[Active Note]]']",
        status="archived",
    )
    _write_note(vault, "active.md", "mem-active", "Active Note", "Current note.")
    assert service.sync().ok

    out_dir = tmp_path / "graph-out"
    build_memory_graph(service.settings, out_dir)
    graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
    non_scope_edges = [
        link for link in graph["links"] if link["relation"] != "belongs-to"
    ]
    assert non_scope_edges == []


# ---------------------------------------------------------------------------
# Finding 10 (chunking side): Overlapping splits for long blocks
# ---------------------------------------------------------------------------


def test_split_long_block_overlaps_across_chunk_boundary() -> None:
    block = (
        "## Detail\n"
        + "a " * 880
        + "What is the shift code for September?\nMAGENTA. "
        + "field " * 260
    )
    pieces = text._split_long_block(block, max_chars=text.TARGET_CHUNK_CHARS)
    assert len(pieces) >= 2
    assert any("shift code for September?" in p and "MAGENTA." in p for p in pieces)


def test_boundary_answer_survives_limit_one_recall(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "part.md",
        "mem-part",
        "part",
        "## Incident\n"
        + "a " * 873
        + "The mackerel recovery secret phrase is\n"
        + "MAGENTA. "
        + "normal things " * 124,
    )
    assert service.sync().ok

    res = service.recall("mackerel recovery phrase?", limit=1, path_prefix="part")
    assert len(res.evidence) == 1
    assert "MAGENTA." in res.evidence[0].text


# ---------------------------------------------------------------------------
# Finding 12: Unicode words, C++ / C#, decimal numbers
# ---------------------------------------------------------------------------


def test_tokenize_preserves_unicode_accented_and_tech_literals() -> None:
    assert text.tokenize("東京駅の集合場所は南口です。") == ["東京駅の集合場所は南口です"]
    assert text.tokenize("安装程序") == ["安装程序"]
    assert text.tokenize("résumé café") == ["résumé", "café"]
    assert text.tokenize("C++ C# F# g++") == ["c++", "c#", "f#", "g++"]


def test_normalize_version_tokens_does_not_rewrite_decimal_numbers() -> None:
    assert text.normalize_version_tokens(["0.02"]) == ["0.02"]
    assert text.normalize_version_tokens(["0.2"]) == ["0.2"]
    assert text.normalize_version_tokens(["3.10"]) == ["3.10"]
    assert text.normalize_version_tokens(["3.1"]) == ["3.1"]
    # Genuine 3-part dotted versions still expand zero-padding variants.
    variants = text.normalize_version_tokens(["26.12.1"])
    assert "26.12.1" in variants
    assert "26.12.01" in variants


def test_decimal_lexical_search_distinguishes_0_02_from_0_2(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(vault, "a.md", "mem-a", "Rate A", "Rate is 0.02 percent.")
    _write_note(vault, "b.md", "mem-b", "Rate B", "Rate is 0.2 percent.")
    assert service.sync().ok

    with service._pin_recall_generation() as pin:
        hits_002 = [h.memory_id for h in pin.engine._lexical("0.02", ScopeFilter(), 10)]
        hits_02 = [h.memory_id for h in pin.engine._lexical("0.2", ScopeFilter(), 10)]
    assert hits_002 == ["mem-a"]
    assert hits_02 == ["mem-b"]


def test_japanese_and_chinese_and_accented_lexical_recall(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(vault, "jp.md", "mem-jp", "Tokyo", "東京駅の集合場所は南口です。")
    _write_note(vault, "cn.md", "mem-cn", "Installer", "安装程序完成后请重启。")
    _write_note(vault, "fr.md", "mem-fr", "Resume", "Send the résumé to the café.")
    assert service.sync().ok

    jp = service.recall("東京駅の集合場所は南口です。")
    assert [e.memory_id for e in jp.evidence[:1]] == ["mem-jp"]

    jp_sub = service.recall("南口")
    assert [e.memory_id for e in jp_sub.evidence[:1]] == ["mem-jp"]

    cn = service.recall("安装程序")
    assert [e.memory_id for e in cn.evidence[:1]] == ["mem-cn"]

    fr = service.recall("résumé")
    assert [e.memory_id for e in fr.evidence[:1]] == ["mem-fr"]


def test_cpp_and_csharp_lexical_search_stay_distinct(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(vault, "cpp.md", "mem-cpp", "CPP Guide", "Build the engine in C++ for speed.")
    _write_note(vault, "cs.md", "mem-cs", "CSharp Guide", "Build the tooling in C# for desktop.")
    _write_note(vault, "c.md", "mem-c", "C Guide", "Write C firmware for controllers.")
    assert service.sync().ok

    with service._pin_recall_generation() as pin:
        cpp_hits = [h.memory_id for h in pin.engine._lexical("C++", ScopeFilter(), 10)]
        cs_hits = [h.memory_id for h in pin.engine._lexical("C#", ScopeFilter(), 10)]
        c_hits = [h.memory_id for h in pin.engine._lexical("C", ScopeFilter(), 10)]

    assert cpp_hits == ["mem-cpp"]
    assert cs_hits == ["mem-cs"]
    assert c_hits == ["mem-c"]


def test_ticket_folder_fallback_preserved_when_body_mentions_other_ticket(tmp_path: Path) -> None:
    service, vault = _make_service(tmp_path)
    _write_note(
        vault,
        "Tickets/TK-10/plan.md",
        "mem-tk10",
        "TK-10 Plan",
        "Coordinate rollover with related ticket TK-99 next week.",
    )
    assert service.sync().ok
    res = service.recall("rollover", ticket="TK-10")
    assert [e.memory_id for e in res.evidence] == ["mem-tk10"]


def test_cpp_artifact_fts_matches_without_truncating_plus(tmp_path: Path) -> None:
    from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch
    from ai_memory_mcp.artifacts.models import (
        ArtifactActor,
        ArtifactBatchManifest,
        ArtifactEvent,
        ArtifactPayload,
        ParsedArtifactBatch,
    )
    from ai_memory_mcp.artifacts.schema import migrate_artifact_db

    service, _vault = _make_service(tmp_path)
    migrate_artifact_db(service.settings)
    events = (
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="conversation",
            operation="upsert",
            external_id="chan-cpp",
            source_updated_at="2026-06-01T10:00:00Z",
            payload=ArtifactPayload(title="Build Chat"),
        ),
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="message",
            operation="upsert",
            external_id="m-cpp",
            parent={"entity": "conversation", "external_id": "chan-cpp"},
            source_updated_at="2026-06-01T10:01:00Z",
            payload=ArtifactPayload(
                occurred_at="2026-06-01T10:01:00Z",
                author=ArtifactActor(name="Sam"),
                text="Compiler migration targets C++20 for the worker.",
            ),
        ),
    )
    ingest_artifact_batch(
        service.settings,
        ParsedArtifactBatch(
            manifest=ArtifactBatchManifest(
                schema="ai-memory/artifact-batch@1",
                record="batch",
                source="chat",
                source_instance="sample",
                batch_id="batch-cpp",
                observed_at="2026-06-01T10:02:00Z",
                event_count=len(events),
            ),
            events=events,
            input_sha256="d" * 64,
        ),
    )
    res = service.recall("C++20", artifact_kind="message")
    assert any("C++20" in e.text for e in res.evidence)
