"""Pin graph retrieval behavior with golden values from the benchmark vault.

These values were recorded before the Graphify removal. The native graph must
keep the same label matches, relationships, neighbors, paths, ranking, and
scope isolation for the same input.
"""

from __future__ import annotations

from collections import Counter
import json
import shutil
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.memory_graph import MemoryGraph
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.retrieval import MAX_SLICES_PER_DOC

DEMO = "core/Repos/demo/Tickets/DEMO-777/_ticket.md"
REFRESH = "core/Workflows/Graph Refresh.md"
AUTHORITY = "core/Decisions/Memory Authority.md"
RETRY = "core/Repos/alpha/Tickets/ALPHA-142/Retry Decision.md"
RECOVERY = "core/Decisions/Index Recovery.md"


@pytest.fixture(scope="module")
def synced(tmp_path_factory, project_root: Path) -> tuple[MemoryService, Path]:
    root = tmp_path_factory.mktemp("graph-baseline")
    shutil.copytree(project_root / "benchmarks" / "fixtures" / "vault", root / "vault")
    settings = Settings(
        memory_root=root / "vault",
        state_dir=root / "state",
        graph_path=root / "legacy" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=root / "logs",
        artifact_db=root / "artifacts.sqlite3",
        artifact_objects_dir=root / "objects",
        artifact_backup_dir=root / "backups",
    )
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    result = service.sync()
    assert result.ok, result.errors
    return service, settings.state_dir / str(result.graph_snapshot)


@pytest.fixture(scope="module")
def graph(synced) -> MemoryGraph:
    return MemoryGraph(synced[1])


def test_native_graph_relationships(synced) -> None:
    payload = json.loads(synced[1].read_text(encoding="utf-8"))
    declared = sorted(
        (link["source"], link["target"])
        for link in payload["links"]
        if link["relation"] == "declared-related"
    )
    assert declared == [
        ("core::mem-alpha-retry", "core::mem-graph-refresh"),
        ("core::mem-demo-777", "core::mem-graph-refresh"),
        ("core::mem-demo-777", "core::mem-memory-authority"),
        ("core::mem-graph-refresh", "core::mem-memory-authority"),
    ]
    relations = sorted({link["relation"] for link in payload["links"]})
    assert relations == ["belongs-to", "declared-related"]
    assert len(payload["nodes"]) == 26
    assert len(payload["links"]) == 17


def test_neighbors(graph: MemoryGraph) -> None:
    neighbors = graph.neighbors(DEMO, depth=2)
    assert [(item["path"], item["distance"], item["relation"]) for item in neighbors] == [
        ("", 1, "belongs-to"),
        (REFRESH, 1, "declared-related"),
        (AUTHORITY, 1, "declared-related"),
        (RETRY, 2, "declared-related"),
        ("", 2, "belongs-to"),
        ("", 2, "belongs-to"),
    ]
    assert neighbors[1]["label"] == "Guarded Graphify memory refresh"
    assert neighbors[1]["confidence"] == "DECLARED"


def test_path(graph: MemoryGraph) -> None:
    assert graph.path(REFRESH, AUTHORITY) == [
        {
            "source": "Guarded Graphify memory refresh",
            "source_path": REFRESH,
            "relation": "declared-related",
            "confidence": "DECLARED",
            "target": "Canonical memory authority",
            "target_path": AUTHORITY,
        }
    ]


def test_scope_isolation(graph: MemoryGraph) -> None:
    allowed = {DEMO, AUTHORITY}
    scoped = graph.neighbors(
        DEMO, depth=2, path_filter=lambda raw: raw in allowed
    )
    assert {item["path"] for item in scoped} == {"", AUTHORITY}
    assert (
        graph.path(
            REFRESH, AUTHORITY, path_filter=lambda raw: raw in {REFRESH}
        )
        == []
    )


def test_legacy_snapshot_compatibility(project_root: Path) -> None:
    legacy = MemoryGraph(project_root / "benchmarks" / "fixtures" / "graph.json")
    health = legacy.health()
    assert (health["available"], health["nodes"], health["edges"]) == (True, 5, 4)
    chain = legacy.path(RETRY, RECOVERY)
    assert [(step["relation"], step["confidence"]) for step in chain] == [
        ("uses_bounded_retry", "INFERRED"),
        ("preserves", "EXTRACTED"),
    ]
    assert (
        legacy.path(
            RETRY, RECOVERY, path_filter=lambda raw: raw in {RETRY, RECOVERY}
        )
        == []
    )


def test_graph_assisted_recall(synced) -> None:
    service = synced[0]
    response = service.recall(
        "What does DEMO-777 say about memory refresh safety?",
        limit=6,
    )
    paths = [citation.path for citation in response.citations]
    # A matching note may contribute up to MAX_SLICES_PER_DOC slices, so six
    # results are needed to see five distinct notes.
    assert max(Counter(paths).values()) <= MAX_SLICES_PER_DOC
    unique_paths = list(dict.fromkeys(paths))
    assert unique_paths[:5] == [
        DEMO,
        REFRESH,
        AUTHORITY,
        RECOVERY,
        RETRY,
    ]
    packet = service.engine.search("guarded refresh rollback", limit=5)
    assert packet.results[0].path == REFRESH


def test_memory_graph_neighbors_stops_at_limit_and_passes_original_case(
    tmp_path: Path,
) -> None:
    nodes = [
        {"id": "scope::shared", "label": "Shared Scope", "source_file": ""},
        {
            "id": "core::mem-start",
            "label": "Start Note",
            "source_file": "core/Notes/StartNode.md",
        },
    ]
    links = [
        {
            "source": "core::mem-start",
            "target": "scope::shared",
            "relation": "belongs-to",
            "confidence": "DECLARED",
        }
    ]
    for idx in range(60):
        node_id = f"core::mem-{idx:03d}"
        nodes.append(
            {
                "id": node_id,
                "label": f"Note {idx:03d}",
                "source_file": f"core/Notes/MixedCase_{idx:03d}.md",
            }
        )
        links.append(
            {
                "source": node_id,
                "target": "scope::shared",
                "relation": "belongs-to",
                "confidence": "DECLARED",
            }
        )
    graph_file = tmp_path / "graph.json"
    graph_file.write_text(
        json.dumps({"graph": {}, "nodes": nodes, "links": links}),
        encoding="utf-8",
    )
    graph = MemoryGraph(graph_file)

    seen_all_ok: list[str] = []

    def allow_all(raw: str) -> bool:
        seen_all_ok.append(raw)
        return True

    neighbors_ok = graph.neighbors(
        "core/Notes/StartNode.md",
        depth=2,
        limit=5,
        path_filter=allow_all,
    )
    assert len(neighbors_ok) == 5
    # Start node + at most 4 note neighbors (the 1st result is the scope node).
    assert len(seen_all_ok) <= 5
    assert "core/Notes/StartNode.md" in seen_all_ok
    assert any("MixedCase_" in raw for raw in seen_all_ok)

    revoked = {
        "core/Notes/MixedCase_000.md",
        "core/Notes/MixedCase_001.md",
        "core/Notes/MixedCase_002.md",
    }
    seen_with_revoked: list[str] = []

    def allow_unrevoked(raw: str) -> bool:
        seen_with_revoked.append(raw)
        return raw not in revoked

    neighbors_revoked = graph.neighbors(
        "core/Notes/StartNode.md",
        depth=2,
        limit=5,
        path_filter=allow_unrevoked,
    )
    assert len(neighbors_revoked) == 5
    assert all(nb["path"] not in revoked for nb in neighbors_revoked)
    assert len(seen_with_revoked) <= 5 + len(revoked)
