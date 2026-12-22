"""The decision order of the reranked answer status. No model is loaded."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import retrieval as retrieval_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.retrieval import rerank_answer_status
from ai_memory_mcp.service import MemoryService

THRESHOLD = retrieval_module.RERANK_ANSWER_THRESHOLDS["gte"]
HIGH = rerank_module.sigmoid(THRESHOLD + 2.0)
LOW = rerank_module.sigmoid(THRESHOLD - 4.0)


def _write_note(root: Path, folder: str, name: str, body: str) -> None:
    path = root / folder / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            "---", f"memory_id: mem-{name.casefold()}", f"title: {name}",
            "status: active", "---", "", f"# {name}", "", body, "",
        ]),
        encoding="utf-8",
    )


@pytest.fixture
def split_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write_note(vault, "Harbor", "Cranes", "HAR-11 moved the crane maintenance window to Tuesday.")
    _write_note(vault, "Harbor", "Berths", "HAR-12 set the berth tariff to forty credits.")
    _write_note(vault, "Harbor", "Pilots", "Pilot boats wait at the outer buoy.")
    _write_note(vault, "Harbor", "Winch", "Release v2.3 changed the winch drum brake.")
    _write_note(vault, "Harbor", "Beacon", "Release v4.1 changed the beacon lamp cycle.")
    _write_note(vault, "Other", "Kitchen", "The kitchen opens at noon.")
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    return settings


class CountingReranker:
    """Fake gte backend: a document with a keyword gets ``high``."""

    name = "gte"

    def __init__(self, keywords: tuple[str, ...] = ("crane", "berth"), high: float = HIGH,
                 low: float = LOW) -> None:
        self.keywords = keywords
        self.high = high
        self.low = low
        self.calls: list[list[str]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append(list(documents))
        return [
            self.high if any(word in document.casefold() for word in self.keywords)
            else self.low
            for document in documents
        ]


SPLIT_LOOKUP = "HAR-11 HAR-12"


@pytest.mark.parametrize(("limit", "status"), [(1, "no_answer"), (2, "answered"), (3, "answered")])
def test_a_pinned_lookup_with_split_identifiers_can_answer_with_the_union(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch, limit: int, status: str
) -> None:
    reranker = CountingReranker()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(split_settings).recall(
        SPLIT_LOOKUP, limit=limit, path_prefix="Harbor"
    )
    answerability = response._diagnostics["answerability"]
    assert response.evidence[0].memory_id in {"mem-cranes", "mem-berths"}
    assert any(reason.startswith("exact identifier") for reason in response.evidence[0].reasons)
    # The first note holds one identifier only, so the exact branch does
    # not decide. The union of the two notes holds both.
    assert answerability["rerank"]["union"] is not None
    assert response.status == status
    if status == "answered":
        assert answerability["decision"] == "scoped_union"
    else:
        # One returned note cannot hold both identifiers.
        assert answerability["decision"] == "identifier_veto"


@pytest.mark.parametrize("query", ("what changed in v2.3 and v4.1?", "v2.3 v4.1 release"))
@pytest.mark.parametrize(("limit", "status"), [(1, "no_answer"), (2, "answered"), (3, "answered")])
def test_unpinned_split_identifiers_use_the_same_order(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch,
    query: str, limit: int, status: str,
) -> None:
    # A version is a formal identifier, but it does not pin a note.
    reranker = CountingReranker(keywords=("winch", "beacon"))
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(split_settings).recall(query, limit=limit, path_prefix="Harbor")
    answerability = response._diagnostics["answerability"]
    assert response._diagnostics["second_stage_rerank"]["pinned"] == 0
    assert not any(
        reason.startswith("exact") for item in response.evidence for reason in item.reasons
    )
    assert response.status == status
    assert answerability["decision"] == (
        "scoped_union" if status == "answered" else "identifier_veto"
    )


@pytest.mark.parametrize(("limit", "status"), [(1, "no_answer"), (3, "answered")])
def test_a_custom_model_keeps_the_first_stage_union_of_split_identifiers(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch, limit: int, status: str
) -> None:
    # A custom model has no threshold, so the first-stage union decides. A
    # low first-stage threshold isolates the decision order.
    monkeypatch.setattr(retrieval_module, "ANSWER_SCORE_THRESHOLD", 0.1)
    settings = replace(split_settings, reranker_model="example/custom-reranker")
    reranker = CountingReranker(keywords=())
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(settings).recall(SPLIT_LOOKUP, limit=limit, path_prefix="Harbor")
    answerability = response._diagnostics["answerability"]
    assert answerability["rerank"]["threshold_source"] == "custom_model"
    assert answerability["first_stage"]["decision"] == "scoped_union"
    assert response.status == status
    if status == "answered":
        assert answerability["decision"] == "first_stage"
        assert answerability["answer_basis"] == "scoped_union"
        assert {item.memory_id for item in response.evidence[:2]} == {"mem-cranes", "mem-berths"}
    else:
        # One returned note cannot show the evidence of both identifiers.
        assert answerability["decision"] == "scoped_union_truncated"


def test_a_complete_pinned_lookup_skips_the_union_and_the_pinned_call(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reranker = CountingReranker()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(split_settings).recall(
        "HAR-11 crane window", limit=3, path_prefix="Harbor"
    )
    assert response._diagnostics["route"] == "search"
    answerability = response._diagnostics["answerability"]
    assert response.status == "answered"
    assert answerability["decision"] == "exact"
    assert "union" not in answerability["rerank"]
    # The exact branch decides, so the pinned hit gets no separate call.
    assert len(reranker.calls) == 1
    assert response._diagnostics["second_stage_rerank"]["pinned"] == 1
    assert answerability["rerank"]["score"] is None


def test_a_pinned_question_keeps_the_pinned_call(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reranker = CountingReranker()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(split_settings).recall(
        "when is the HAR-11 crane window?", limit=3, path_prefix="Harbor"
    )
    assert len(reranker.calls) == 2
    assert response._diagnostics["answerability"]["rerank"]["score"] is not None


def test_a_custom_model_without_a_threshold_skips_the_pinned_call(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reranker = CountingReranker()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    settings = replace(split_settings, reranker_model="example/custom-reranker")
    response = MemoryService(settings).recall(
        "when is the HAR-11 crane window?", limit=3, path_prefix="Harbor"
    )
    assert len(reranker.calls) == 1
    rerank = response._diagnostics["answerability"]["rerank"]
    assert rerank["threshold_source"] == "custom_model"
    assert rerank["decision"] in {"first_stage", "first_stage_changed"}


def _hit(name: str, text: str, *, reasons: list[str] | None = None,
         rerank: float | None = None) -> SearchHit:
    hit = SearchHit(
        memory_id=f"mem-{name}", source_id="core", path=f"core/{name}.md",
        title=name, heading="", text=text, score=0.5, reasons=list(reasons or []),
    )
    if rerank is not None:
        hit.signals["rerank"] = rerank
    return hit


def test_a_custom_model_falls_back_before_the_identifier_veto() -> None:
    # The first stage answered through a union of two notes. The custom
    # model keeps the same first result, so the first-stage status applies,
    # also when the first note alone does not hold every identifier.
    top = _hit("cranes", "crane window HAR-11", rerank=0.9)
    results = [top, _hit("berths", "berth tariff HAR-12", rerank=0.9)]
    status, details = rerank_answer_status(
        "crane window HAR-11 berth tariff HAR-12", results, "gte",
        first_stage_status="answered", first_stage_top=top,
        model="example/custom-reranker", first_stage_decision="scoped_union",
    )
    assert status == "answered"
    assert details["decision"] == "first_stage"
    assert details["answer_basis"] == "scoped_union"


def test_reranked_diagnostics_keep_the_first_stage_parts_apart(
    split_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: CountingReranker())
    response = MemoryService(split_settings).recall("crane maintenance window", limit=3)
    answerability = response._diagnostics["answerability"]
    first_stage = answerability["first_stage"]
    for key in ("score", "threshold", "idf_coverage", "margin", "decision"):
        assert key in first_stage
        if key != "decision":
            assert key not in answerability
    assert answerability["decision"] == answerability["rerank"]["decision"]
    without = MemoryService(split_settings)
    monkeypatch.undo()
    plain = without.recall("crane maintenance window", limit=3)._diagnostics["answerability"]
    assert "first_stage" not in plain
    assert "score" in plain


def test_the_exact_route_has_its_own_decision(split_settings: Settings) -> None:
    response = MemoryService(split_settings).recall("mem-cranes")
    assert response._diagnostics["route"] == "exact"
    answerability = response._diagnostics["answerability"]
    assert answerability["decision"] == "exact_route"
    assert answerability["answer_basis"] == "exact"
