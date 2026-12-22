"""A reranker probability must be a finite number from 0 through 1."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import RerankerScoreError, rerank_hits
from ai_memory_mcp.service import MemoryService


class Fixed:
    name = "gte"

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def score(self, query: str, documents: list[str]) -> list[float]:
        return list(self.values)


def _hit(name: str) -> SearchHit:
    return SearchHit(
        memory_id=f"mem-{name}", source_id="core", path=f"core/{name}.md",
        title=name, heading="", text=f"text {name}", score=0.5, ranks={"lexical": 1},
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 1.5, -0.1])
def test_an_invalid_probability_is_a_score_error(bad: float) -> None:
    with pytest.raises(RerankerScoreError):
        rerank_hits("q", [_hit("a"), _hit("b")], Fixed([0.2, bad]), depth=10, limit=5)


def test_edge_probabilities_are_valid() -> None:
    outcome = rerank_hits("q", [_hit("a"), _hit("b")], Fixed([0.0, 1.0]), depth=10, limit=5)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-b", "mem-a"]


def test_service_falls_back_when_the_reranker_returns_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    for name, body in (
        ("Alpha", "The harbor crane schedule uses a weekly plan."),
        ("Beta", "The harbor crane schedule notes."),
    ):
        path = vault / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"---\nmemory_id: mem-{name.casefold()}\ntitle: {name}\nstatus: active\n---\n\n"
            f"# {name}\n\n{body}\n",
            encoding="utf-8",
        )
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        artifact_db=tmp_path / "artifacts.sqlite3",
        embedding_provider="hashed", audit_logging_enabled=False, log_dir=tmp_path / "logs",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    query = "what is the harbor crane schedule?"

    class NaNReranker:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [math.nan for _ in documents]

    monkeypatch.setattr(MemoryService, "_reranker", lambda self: NaNReranker())
    response = MemoryService(settings).recall(query, limit=2)
    assert response._diagnostics["second_stage_rerank"]["applied"] is False
    assert response._diagnostics["second_stage_rerank"]["error"] == "RerankerScoreError"
    assert any("is not available" in warning for warning in response.warnings)
