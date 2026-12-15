"""Tests for the optional second-stage reranker. No model is loaded."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import service as service_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import (
    CrossEncoderReranker,
    NullReranker,
    Reranker,
    document_text,
    rerank_hits,
    resolve_reranker,
)
from ai_memory_mcp.service import MemoryService


class KeywordReranker:
    """Deterministic fake: the score grows with the count of a keyword.

    The score is n / (n + 1) for n occurrences, so it is a probability, as
    from a real backend.
    """

    name = "fake"

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        counts = [document.casefold().count(self.keyword) for document in documents]
        return [count / (count + 1) for count in counts]


def _hit(name: str, text: str, *, reasons: list[str] | None = None,
         evidence_class: str = "distilled", author: str = "") -> SearchHit:
    return SearchHit(
        memory_id=f"mem-{name}",
        source_id="core",
        path=f"core/{name}.md",
        title=f"Title {name}",
        heading=f"Heading {name}",
        text=text,
        score=0.5,
        reasons=list(reasons or []),
        evidence_class=evidence_class,  # type: ignore[arg-type]
        author_name=author,
    )


def test_protocol_and_null_reranker() -> None:
    assert isinstance(NullReranker(), Reranker)
    assert isinstance(KeywordReranker("x"), Reranker)
    assert NullReranker().score("q", ["a", "b"]) == [0.0, 0.0]


def test_null_reranker_keeps_order_and_cuts_to_limit() -> None:
    hits = [_hit(str(index), "text") for index in range(5)]
    outcome = rerank_hits("q", hits, NullReranker(), depth=20, limit=3)
    assert outcome.hits == hits[:3]
    assert outcome.applied is False


def test_reranker_reorders_window_and_cuts_to_limit() -> None:
    hits = [
        _hit("a", "nothing"),
        _hit("b", "kiwi"),
        _hit("c", "kiwi kiwi kiwi"),
        _hit("d", "kiwi kiwi"),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=20, limit=3)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-c", "mem-d", "mem-b"]
    assert outcome.applied is True
    assert outcome.scored == 4
    assert outcome.hits[0].signals["rerank"] == 0.75


def test_ties_keep_first_stage_order() -> None:
    hits = [_hit(str(index), "same") for index in range(4)]
    outcome = rerank_hits("q", hits, KeywordReranker("same"), depth=20, limit=4)
    assert outcome.hits == hits


def test_exact_reasons_stay_on_top_in_original_order() -> None:
    hits = [
        _hit("a", "nothing"),
        _hit("b", "nothing", reasons=["exact phrase"]),
        _hit("c", "kiwi kiwi"),
        _hit("d", "nothing", reasons=["exact identifier: ABC-1"]),
        _hit("raw", "nothing", reasons=["exact identifier"], evidence_class="raw"),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=20, limit=5)
    assert [hit.memory_id for hit in outcome.hits] == [
        "mem-b", "mem-d", "mem-raw", "mem-c", "mem-a",
    ]
    assert outcome.pinned == 3
    # The model scores the pinned hits too, but they keep their positions.
    assert outcome.scored == 5
    assert all("rerank" in hit.signals for hit in outcome.hits)


def test_metadata_hits_keep_their_first_stage_position() -> None:
    hits = [
        _hit("a", "nothing"),
        _hit("succ", "nothing", reasons=["redirected from superseded note"]),
        _hit("c", "kiwi"),
        _hit("bridge", "nothing", reasons=["multi-hop graph bridge"]),
        _hit("e", "kiwi kiwi"),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=20, limit=5)
    assert [hit.memory_id for hit in outcome.hits] == [
        "mem-e", "mem-succ", "mem-c", "mem-bridge", "mem-a",
    ]
    # Anchored hits get a score in place, for the answer status.
    assert outcome.scored == 5
    assert outcome.hits[1].signals["rerank"] == 0.0


def test_pinned_hits_lead_before_anchored_positions() -> None:
    hits = [
        _hit("succ", "nothing", reasons=["redirected from superseded note"]),
        _hit("b", "kiwi"),
        _hit("exact", "nothing", reasons=["exact phrase"]),
        _hit("d", "kiwi kiwi"),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=20, limit=4)
    assert [hit.memory_id for hit in outcome.hits] == [
        "mem-exact", "mem-succ", "mem-d", "mem-b",
    ]


def test_items_after_the_window_keep_their_order() -> None:
    hits = [_hit(str(index), "kiwi" * index) for index in range(6)]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=3, limit=6)
    assert [hit.memory_id for hit in outcome.hits] == [
        "mem-2", "mem-1", "mem-0", "mem-3", "mem-4", "mem-5",
    ]


def test_wrong_score_count_is_an_error() -> None:
    class Broken:
        name = "broken"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [1.0]

    hits = [_hit("a", "x"), _hit("b", "y")]
    with pytest.raises(ValueError):
        rerank_hits("q", hits, Broken(), depth=20, limit=2)


def test_document_text_for_notes_and_chat() -> None:
    note = _hit("n", "Body text.")
    assert document_text(note) == "Title n\nHeading n\nBody text."
    chat = _hit("c", "Ship it.", evidence_class="raw", author="Example User")
    assert document_text(chat) == "Example User: Ship it."
    long = _hit("l", "word " * 2000)
    assert len(document_text(long)) <= rerank_module.DOCUMENT_MAX_CHARACTERS


def test_resolve_reranker_is_lazy_and_validates() -> None:
    assert isinstance(resolve_reranker("none"), NullReranker)
    assert isinstance(resolve_reranker(""), NullReranker)
    gte = resolve_reranker("gte")
    assert isinstance(gte, CrossEncoderReranker)
    assert gte.model_name == rerank_module.DEFAULT_GTE_MODEL
    assert gte._model is None
    assert resolve_reranker("gte", "example/other-model").model_name == "example/other-model"
    with pytest.raises(ValueError):
        resolve_reranker("unknown")


def test_settings_read_reranker_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_MEMORY_RERANKER", raising=False)
    monkeypatch.delenv("AI_MEMORY_RERANK_DEPTH", raising=False)
    defaults = Settings.from_env()
    assert defaults.reranker == "none"
    assert defaults.rerank_depth == 20
    monkeypatch.setenv("AI_MEMORY_RERANKER", "gte")
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", "example/model")
    monkeypatch.setenv("AI_MEMORY_RERANK_DEPTH", "12")
    configured = Settings.from_env()
    assert (configured.reranker, configured.reranker_model, configured.rerank_depth) == (
        "gte", "example/model", 12,
    )
    monkeypatch.setenv("AI_MEMORY_RERANKER", "other")
    with pytest.raises(ValueError):
        Settings.from_env()


# ---------------------------------------------------------------------------
# Service integration with a fake reranker
# ---------------------------------------------------------------------------
def _write_note(root: Path, name: str, body: str) -> None:
    path = root / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            "---", f"memory_id: mem-{name.casefold()}", f"title: {name}",
            "status: active", "---", "", f"# {name}", "", body, "",
        ]),
        encoding="utf-8",
    )


@pytest.fixture
def service_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write_note(vault, "Alpha", "The harbor crane schedule uses a weekly plan.")
    _write_note(vault, "Beta", "The harbor crane schedule notes. Kiwi kiwi kiwi.")
    _write_note(vault, "Gamma", "The harbor crane schedule archive. Kiwi.")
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


def test_service_default_does_not_call_a_reranker(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("rerank_hits must not run without a reranker")

    monkeypatch.setattr(service_module, "rerank_hits", forbidden)
    response = MemoryService(service_settings).recall("schedule for the harbor crane", limit=3)
    assert response.evidence


def test_service_reranks_and_keeps_answer_status(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = MemoryService(service_settings).recall("schedule for the harbor crane", limit=2)
    fake = KeywordReranker("kiwi")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    settings = replace(service_settings, rerank_depth=10)
    response = MemoryService(settings).recall("schedule for the harbor crane", limit=2)
    assert fake.calls, "the fake reranker must run"
    assert [item.memory_id for item in response.evidence] == ["mem-beta", "mem-gamma"]
    assert response.status == baseline.status


def test_service_reranker_keeps_no_answer(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = "zzqx unrelated nonsense words"
    baseline = MemoryService(service_settings).recall(query, limit=3)
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: KeywordReranker("kiwi"))
    response = MemoryService(service_settings).recall(query, limit=3)
    assert baseline.status == "no_answer"
    assert response.status == "no_answer"


# ---------------------------------------------------------------------------
# Hardening
# ---------------------------------------------------------------------------
def test_pinned_hit_leads_and_a_single_free_hit_is_scored() -> None:
    hits = [
        _hit("a", "kiwi"),
        _hit("exact", "nothing", reasons=["exact identifier"]),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=20, limit=2)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-exact", "mem-a"]
    # The free hit and the pinned hit are scored, so that a first result
    # always has a score. The score does not move the pinned hit.
    assert outcome.applied is True
    assert outcome.scored == 2
    assert outcome.pinned == 1
    assert outcome.hits[1].signals["rerank"] == 0.5
    assert outcome.hits[0].signals["rerank"] == 0.0


def test_pinned_hit_leads_when_only_anchored_hits_remain() -> None:
    hits = [
        _hit("succ", "nothing", reasons=["redirected from superseded note"]),
        _hit("bridge", "nothing", reasons=["multi-hop graph bridge"]),
        _hit("exact", "nothing", reasons=["exact phrase"]),
        _hit("tail", "kiwi"),
    ]
    outcome = rerank_hits("q", hits, KeywordReranker("kiwi"), depth=3, limit=3)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-exact", "mem-succ", "mem-bridge"]


class FailingReranker:
    name = "gte"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def score(self, query: str, documents: list[str]) -> list[float]:
        raise self.exc


@pytest.mark.parametrize(
    "exc",
    [
        rerank_module.RerankerUnavailable("the rerank extra is not installed"),
        OSError("the model files are not in the offline cache"),
    ],
)
def test_service_falls_back_when_the_reranker_is_unavailable(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    query = "schedule for the harbor crane"
    baseline = MemoryService(service_settings).recall(query, limit=2)
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: FailingReranker(exc))
    response = MemoryService(service_settings).recall(query, limit=2)
    assert response.status == baseline.status
    assert len(response.evidence) == 2
    assert "reranker_unavailable" in response._execution_state.reason_codes
    assert any("reranker" in warning for warning in response.warnings)
    # The first-stage order at the deeper depth stays, cut to the limit.
    deep = MemoryService(replace(service_settings)).recall(query, limit=20)
    assert [item.memory_id for item in response.evidence] == [
        item.memory_id for item in deep.evidence[:2]
    ]


def test_missing_extra_raises_reranker_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(rerank_module.RerankerUnavailable):
        CrossEncoderReranker("example/model").score("q", ["a"])
