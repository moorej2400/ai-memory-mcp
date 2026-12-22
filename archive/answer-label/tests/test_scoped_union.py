"""Scoped union answer rule. No model is loaded."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import retrieval as retrieval_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import EvidencePacket, ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import (
    _raw_band_trigger_reason,
    combine_union_log_odds,
    is_narrow_scope,
    log_odds,
    rerank_answer_status,
    scoped_union_parts,
)
from ai_memory_mcp.service import MemoryService

THRESHOLD = retrieval_module.RERANK_ANSWER_THRESHOLDS["gte"]


def _hit(name: str, text: str, *, score: float = 0.5, rerank: float | None = None,
         evidence_class: str = "distilled", reasons: list[str] | None = None) -> SearchHit:
    hit = SearchHit(
        memory_id=f"mem-{name}",
        source_id="core",
        path=f"core/{name}.md",
        title="Untitled",
        heading="",
        text=text,
        score=score,
        reasons=list(reasons or []),
        evidence_class=evidence_class,  # type: ignore[arg-type]
    )
    if rerank is not None:
        hit.signals["rerank"] = rerank
    return hit


def _text(hit: SearchHit) -> str:
    return hit.text


IDF = {"crane": 2.0, "window": 1.0, "berth": 2.0, "tariff": 1.0}
QUERY = "crane window berth tariff"


# ---------------------------------------------------------------------------
# Narrow scope
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("scope", "narrow"),
    [
        (None, False),
        (ScopeFilter(), False),
        (ScopeFilter(source_id="core", root_scope="work", collection="notes"), False),
        (ScopeFilter(scope_kind="project", scope_id="harbor"), False),
        (ScopeFilter(project="harbor"), True),
        (ScopeFilter(repository="harbor-api"), True),
        (ScopeFilter(ticket="HAR-1"), True),
        (ScopeFilter(path_prefix="Harbor"), True),
    ],
)
def test_narrow_scope_names_a_repository_project_ticket_or_path(scope, narrow) -> None:
    assert is_narrow_scope(scope) is narrow


# ---------------------------------------------------------------------------
# Union parts
# ---------------------------------------------------------------------------
def test_a_lower_note_counts_only_when_it_adds_query_terms() -> None:
    hits = [
        _hit("cranes", "crane window", score=0.9),
        _hit("copy", "crane window again", score=0.8),
        _hit("berths", "berth tariff", score=0.7),
    ]
    union = scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text)
    assert [note["counted"] for note in union["notes"]] == [True, False, True]
    assert union["notes"][1]["gain"] == 0.0
    assert union["counted"] == 2
    assert union["idf_coverage"] == pytest.approx(1.0)
    # No pool: the margin is 0. Title coverage is 0.
    assert union["margin"] == 0.0
    assert union["score"] == pytest.approx(1.0)


def test_only_the_first_three_distinct_notes_are_candidates() -> None:
    hits = [
        _hit("cranes", "crane window", score=0.9),
        _hit("cranes", "crane window slice two", score=0.85),
        _hit("a", "nothing", score=0.8),
        _hit("b", "nothing", score=0.7),
        _hit("berths", "berth tariff", score=0.6),
    ]
    union = scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text)
    assert [note["memory_id"] for note in union["notes"]] == ["mem-cranes", "mem-a", "mem-b"]
    assert union["counted"] == 1
    assert union["score"] is None


def test_terms_with_zero_weight_do_not_count() -> None:
    idf = {**IDF, "unknownword": 0.0}
    hits = [_hit("cranes", "crane window berth tariff"), _hit("x", "unknownword")]
    union = scoped_union_parts(QUERY + " unknownword", hits, idf=idf, note_text=_text)
    assert union["notes"][1]["counted"] is False
    assert union["score"] is None


def test_union_margin_uses_the_lowest_counted_note_and_the_next_note() -> None:
    hits = [_hit("cranes", "crane window", score=0.9), _hit("berths", "berth tariff", score=0.7)]
    pool = hits + [_hit("other", "unrelated", score=0.4)]
    union = scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text, pool=pool)
    assert union["margin"] == pytest.approx(0.3)
    assert union["score"] == pytest.approx(1.3)


def test_union_score_has_the_form_of_the_single_note_score() -> None:
    hits = [_hit("cranes", "crane window", score=0.9), _hit("berths", "berth tariff", score=0.7)]
    hits[0].title = "Crane"
    pool = hits + [_hit("other", "unrelated", score=0.6)]
    union = scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text, pool=pool)
    expected = (
        union["idf_coverage"]
        + retrieval_module.ANSWER_TITLE_WEIGHT * union["title_idf_coverage"]
        + retrieval_module.ANSWER_MARGIN_WEIGHT * max(0.0, union["margin"])
    )
    assert union["title_idf_coverage"] == pytest.approx(2.0 / 6.0)
    assert union["score"] == pytest.approx(expected, abs=1e-6)


def test_the_identifier_veto_reads_the_union_text() -> None:
    query = "crane window and berth tariff for HAR-12"
    hits = [_hit("cranes", "crane window"), _hit("berths", "berth tariff HAR-12")]
    union = scoped_union_parts(query, hits, idf=IDF, note_text=_text)
    assert union["unmatched_identifiers"] == []
    hits[1].text = "berth tariff HAR-13"
    union = scoped_union_parts(query, hits, idf=IDF, note_text=_text)
    assert union["unmatched_identifiers"] == ["har-12"]


def test_a_raw_first_result_has_no_union() -> None:
    hits = [_hit("msg", "crane window", evidence_class="raw"), _hit("berths", "berth tariff")]
    assert scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text) is None


# ---------------------------------------------------------------------------
# Reranker combination
# ---------------------------------------------------------------------------
def test_union_combinations() -> None:
    values = [1.0, 0.0]
    assert combine_union_log_odds(values, "max") == 1.0
    assert combine_union_log_odds(values, "sum") == 1.0
    p = 1.0 - (1.0 - rerank_module.sigmoid(1.0)) * 0.5
    assert combine_union_log_odds(values, "noisy_or") == pytest.approx(log_odds(p))
    assert combine_union_log_odds([5.0], "noisy_or") == pytest.approx(5.0)
    # Noisy-OR is never below the max, and large values stay finite.
    for pair in ([-3.0, -2.0], [8.0, 9.0], [40.0, 2.0]):
        combined = combine_union_log_odds(pair, "noisy_or")
        assert math.isfinite(combined)
        assert combined >= max(pair) - 1e-9
    assert combine_union_log_odds([], "noisy_or") == -retrieval_module.UNION_LOG_ODDS_LIMIT
    with pytest.raises(ValueError):
        combine_union_log_odds(values, "mean")


def _reranked_pair(first: float, second: float) -> list[SearchHit]:
    return [
        _hit("cranes", "crane window", rerank=rerank_module.sigmoid(first)),
        _hit("berths", "berth tariff", rerank=rerank_module.sigmoid(second)),
    ]


def test_reranker_union_answers_when_the_combination_is_above_the_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(retrieval_module.RERANK_UNION_COMBINATION, "gte", "noisy_or")
    results = _reranked_pair(THRESHOLD - 0.3, THRESHOLD - 0.3)
    union = scoped_union_parts(QUERY, results, idf=IDF, note_text=_text)
    status, details = rerank_answer_status(
        QUERY, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    assert status == "answered"
    assert details["decision"] == "scoped_union"
    assert details["answer_basis"] == "scoped_union"
    assert details["union"]["method"] == "noisy_or"
    assert details["union"]["note_log_odds"] == pytest.approx(
        [THRESHOLD - 0.3, THRESHOLD - 0.3], abs=1e-5
    )
    assert details["union"]["log_odds"] > THRESHOLD
    # The single-note score stays below the threshold.
    assert details["log_odds"] < THRESHOLD


def test_reranker_union_with_max_adds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(retrieval_module.RERANK_UNION_COMBINATION, "gte", "max")
    results = _reranked_pair(THRESHOLD - 0.3, THRESHOLD - 0.3)
    union = scoped_union_parts(QUERY, results, idf=IDF, note_text=_text)
    status, details = rerank_answer_status(
        QUERY, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    assert status == "no_answer"
    assert details["answer_basis"] is None


def test_reranker_union_is_vetoed_by_an_absent_identifier() -> None:
    query = QUERY + " HAR-12"
    results = _reranked_pair(THRESHOLD + 5.0, THRESHOLD + 5.0)
    union = scoped_union_parts(query, results, idf=IDF, note_text=_text)
    status, details = rerank_answer_status(
        query, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    assert status == "no_answer"
    assert details["decision"] == "identifier_veto"


def test_reranker_union_does_not_apply_without_a_second_counted_note() -> None:
    results = [
        _hit("cranes", "crane window berth tariff", rerank=rerank_module.sigmoid(THRESHOLD - 0.3)),
        _hit("copy", "crane", rerank=rerank_module.sigmoid(THRESHOLD - 0.3)),
    ]
    union = scoped_union_parts(QUERY, results, idf=IDF, note_text=_text)
    status, details = rerank_answer_status(
        QUERY, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    assert status == "no_answer"
    assert details["union"]["log_odds"] is None


# ---------------------------------------------------------------------------
# Raw band order
# ---------------------------------------------------------------------------
def test_a_union_answer_keeps_raw_hits_as_leads() -> None:
    note = _hit("cranes", "crane window")
    raw = _hit("msg", "crane window chat", evidence_class="raw")
    packet = EvidencePacket(
        query=QUERY,
        answer_status="answered",
        results=[note],
        plan={},
        diagnostics={
            "ranking_answer_status": "answered",
            "answerability": {"decision": "scoped_union"},
        },
    )
    assert _raw_band_trigger_reason(QUERY, packet, [note], [raw]) == "leads"
    packet.diagnostics["answerability"] = {"decision": "score"}
    assert _raw_band_trigger_reason(QUERY, packet, [note], [raw]) is None


# ---------------------------------------------------------------------------
# Service integration
# ---------------------------------------------------------------------------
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
def harbor_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write_note(vault, "Harbor", "Cranes", "The crane maintenance window is every Tuesday at dawn.")
    _write_note(vault, "Harbor", "Berths", "The berth tariff is forty credits per hour.")
    _write_note(vault, "Harbor", "Pilots", "Pilot boats wait at the outer buoy.")
    _write_note(vault, "Other", "Kitchen", "The kitchen opens at noon.")
    _write_note(vault, "Other", "Garden", "The garden hose is in the shed.")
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


HARBOR_QUERY = "when is the crane maintenance window and what is the berth tariff?"


def test_service_answers_a_scoped_question_with_two_notes(harbor_settings: Settings) -> None:
    service = MemoryService(harbor_settings)
    unscoped = service.recall(HARBOR_QUERY, limit=5)
    scoped = service.recall(HARBOR_QUERY, limit=5, path_prefix="Harbor")
    assert unscoped.status == "no_answer"
    assert "union" not in unscoped._diagnostics["answerability"]
    assert scoped.status == "answered"
    answerability = scoped._diagnostics["answerability"]
    assert answerability["decision"] == "scoped_union"
    assert answerability["answer_basis"] == "scoped_union"
    union = answerability["union"]
    assert [note["memory_id"] for note in union["notes"] if note["counted"]] == [
        "mem-cranes", "mem-berths",
    ]
    assert union["score"] > union["threshold"]
    assert answerability["score"] <= retrieval_module.ANSWER_SCORE_THRESHOLD


def test_the_union_does_not_change_the_order(
    harbor_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    answered = MemoryService(harbor_settings).recall(HARBOR_QUERY, limit=5, path_prefix="Harbor")
    monkeypatch.setattr(retrieval_module, "ANSWER_SCORE_THRESHOLD", 50.0)
    unanswered = MemoryService(harbor_settings).recall(
        HARBOR_QUERY, limit=5, path_prefix="Harbor"
    )
    assert answered.status == "answered"
    assert unanswered.status == "no_answer"
    assert [item.memory_id for item in answered.evidence] == [
        item.memory_id for item in unanswered.evidence
    ]


class KeywordReranker:
    """Fake gte backend: a document with any keyword gets ``high``."""

    name = "gte"

    def __init__(self, keywords: tuple[str, ...], high: float, low: float) -> None:
        self.keywords = keywords
        self.high = high
        self.low = low

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [
            self.high if any(word in document.casefold() for word in self.keywords)
            else self.low
            for document in documents
        ]


def test_service_reranker_union_answers_in_a_narrow_scope(
    harbor_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(retrieval_module.RERANK_UNION_COMBINATION, "gte", "noisy_or")
    reranker = KeywordReranker(
        ("crane", "berth"),
        high=rerank_module.sigmoid(THRESHOLD - 0.3),
        low=rerank_module.sigmoid(-4.0),
    )
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    scoped = MemoryService(harbor_settings).recall(HARBOR_QUERY, limit=5, path_prefix="Harbor")
    unscoped = MemoryService(harbor_settings).recall(HARBOR_QUERY, limit=5)
    assert scoped.status == "answered"
    answerability = scoped._diagnostics["answerability"]
    assert answerability["answer_basis"] == "scoped_union"
    assert answerability["rerank"]["decision"] == "scoped_union"
    assert answerability["rerank"]["union"]["log_odds"] > THRESHOLD
    assert unscoped.status == "no_answer"
    assert "union" not in unscoped._diagnostics["answerability"]["rerank"]


# ---------------------------------------------------------------------------
# Review fixes: narrow scope edges, stopwords, slots, clamping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scope",
    [
        ScopeFilter(path_prefix="/"),
        ScopeFilter(path_prefix="///"),
        ScopeFilter(path_prefix="   "),
        ScopeFilter(path_prefix=" / "),
        ScopeFilter(repository="  ", project="", ticket=" "),
        ScopeFilter(path_prefix="core"),
        ScopeFilter(path_prefix="/core/"),
        ScopeFilter(source_id="team", path_prefix="team"),
    ],
)
def test_a_blank_or_source_root_scope_is_not_narrow(scope) -> None:
    assert is_narrow_scope(scope, ("core", "archive")) is False


def test_a_folder_below_a_source_root_is_narrow() -> None:
    assert is_narrow_scope(ScopeFilter(path_prefix="core/Harbor"), ("core",)) is True
    assert is_narrow_scope(ScopeFilter(path_prefix="/Harbor/"), ("core",)) is True


def test_a_question_word_alone_does_not_count_a_note() -> None:
    idf = {"when": 1.5, "crane": 2.0, "window": 1.0}
    hits = [
        _hit("cranes", "the crane window"),
        _hit("pilots", "when fog arrives, pilot boats wait"),
    ]
    union = scoped_union_parts("when is the crane window?", hits, idf=idf, note_text=_text)
    assert union["notes"][1]["counted"] is False
    assert union["notes"][1]["gain"] == 0.0
    assert union["counted"] == 1
    assert union["score"] is None


def test_raw_hits_do_not_use_union_places() -> None:
    hits = [
        _hit("cranes", "crane window", score=0.9),
        _hit("m1", "crane", evidence_class="raw"),
        _hit("m2", "window", evidence_class="raw"),
        _hit("m3", "berth", evidence_class="raw"),
        _hit("berths", "berth tariff", score=0.5),
    ]
    union = scoped_union_parts(QUERY, hits, idf=IDF, note_text=_text)
    assert [note["memory_id"] for note in union["notes"]] == ["mem-cranes", "mem-berths"]
    assert union["counted"] == 2


def test_saturated_reranker_probabilities_give_finite_json() -> None:
    import json

    for method in ("max", "sum", "noisy_or"):
        value = combine_union_log_odds([math.inf, 2.0], method)
        assert math.isfinite(value)
        assert value == retrieval_module.UNION_LOG_ODDS_LIMIT
    results = [
        _hit("cranes", "crane window", rerank=1.0),
        _hit("berths", "berth tariff", rerank=1.0),
    ]
    union = scoped_union_parts(QUERY, results, idf=IDF, note_text=_text)
    _, details = rerank_answer_status(
        QUERY, results, "qwen", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    json.dumps(details, allow_nan=False)


def test_union_combination_is_set_for_each_backend() -> None:
    assert retrieval_module.union_combination("gte") == "max"
    assert retrieval_module.union_combination("qwen") == "noisy_or"
    assert retrieval_module.union_combination("other") == "max"


def test_reranked_union_details_hold_no_first_stage_score() -> None:
    results = _reranked_pair(THRESHOLD - 0.3, THRESHOLD - 0.3)
    union = scoped_union_parts(QUERY, results, idf=IDF, note_text=_text)
    union["threshold"] = 1.0
    _, details = rerank_answer_status(
        QUERY, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    for key in ("score", "margin", "title_idf_coverage", "threshold"):
        assert key not in details["union"]
    assert details["union"]["method"] == "max"


# ---------------------------------------------------------------------------
# Union override of the identifier veto
# ---------------------------------------------------------------------------
SPLIT_QUERY = "crane window HAR-11 and berth tariff HAR-12"


def test_the_union_cannot_rescue_a_query_with_one_identifier() -> None:
    query = "crane window and berth tariff for HAR-12"
    hits = [_hit("cranes", "crane window"), _hit("berths", "berth tariff HAR-12")]
    union = scoped_union_parts(query, hits, idf=IDF, note_text=_text)
    assert union["unmatched_identifiers"] == []
    assert union["first_note_identifiers"] == 0
    assert retrieval_module.union_may_answer(union, "identifier_veto") is False
    assert retrieval_module.union_may_answer(union, "score") is True


@pytest.mark.parametrize("pinned", [False, True])
def test_the_union_rescues_identifiers_split_across_notes(pinned: bool) -> None:
    reasons = ["exact identifier: har-11"] if pinned else []
    results = [
        _hit("cranes", "crane window HAR-11", reasons=reasons,
             rerank=rerank_module.sigmoid(THRESHOLD + 1.0)),
        _hit("berths", "berth tariff HAR-12", rerank=rerank_module.sigmoid(THRESHOLD - 3.0)),
    ]
    union = scoped_union_parts(SPLIT_QUERY, results, idf=IDF, note_text=_text)
    assert union["first_note_identifiers"] == 1
    assert retrieval_module.union_may_answer(union, "identifier_veto") is True
    status, details = rerank_answer_status(
        SPLIT_QUERY, results, "gte", first_stage_status="no_answer", first_stage_top=None,
        union=union,
    )
    assert status == "answered"
    assert details["decision"] == "scoped_union"
    # The details describe the union, which holds both identifiers.
    assert details["unmatched_identifiers"] == []
    assert details["first_note_unmatched_identifiers"] == ["har-12"]


# ---------------------------------------------------------------------------
# A union answer needs all its notes in the returned evidence
# ---------------------------------------------------------------------------
class FailingReranker:
    name = "gte"

    def score(self, query: str, documents: list[str]) -> list[float]:
        raise rerank_module.RerankerUnavailable("the model is not installed")


class ConstantReranker:
    """Fake backend with one score for every document: the order stays."""

    name = "gte"

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [0.5 for _ in documents]


def _ids(response) -> list[str]:
    return [item.memory_id for item in response.evidence]


@pytest.mark.parametrize("limit", [1, 5])
def test_reranker_unavailable_keeps_a_union_answer_only_with_its_notes(
    harbor_settings: Settings, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: FailingReranker())
    response = MemoryService(harbor_settings).recall(
        HARBOR_QUERY, limit=limit, path_prefix="Harbor"
    )
    answerability = response._diagnostics["answerability"]
    assert response._diagnostics["second_stage_rerank"]["applied"] is False
    if limit == 1:
        assert _ids(response) == ["mem-cranes"]
        assert response.status == "no_answer"
        assert answerability["decision"] == "scoped_union_truncated"
        assert answerability["answer_basis"] is None
    else:
        assert {"mem-cranes", "mem-berths"} <= set(_ids(response))
        assert response.status == "answered"
        assert answerability["answer_basis"] == "scoped_union"


@pytest.mark.parametrize("limit", [1, 5])
def test_custom_reranker_model_keeps_a_union_answer_only_with_its_notes(
    harbor_settings: Settings, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    from dataclasses import replace

    settings = replace(harbor_settings, reranker_model="example/custom-reranker")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: ConstantReranker())
    response = MemoryService(settings).recall(HARBOR_QUERY, limit=limit, path_prefix="Harbor")
    answerability = response._diagnostics["answerability"]
    assert answerability["rerank"]["threshold_source"] == "custom_model"
    assert answerability["rerank"]["decision"] == "first_stage"
    # The first-stage union is kept with the other first-stage parts.
    assert "union" not in answerability
    assert answerability["first_stage"]["union"]["counted"] == 2
    if limit == 1:
        assert _ids(response) == ["mem-cranes"]
        assert response.status == "no_answer"
        assert answerability["decision"] == "scoped_union_truncated"
    else:
        assert {"mem-cranes", "mem-berths"} <= set(_ids(response))
        assert response.status == "answered"
        assert answerability["answer_basis"] == "scoped_union"


@pytest.mark.parametrize(("limit", "status"), [(1, "no_answer"), (2, "answered")])
def test_without_a_reranker_the_union_uses_only_returned_notes(
    harbor_settings: Settings, limit: int, status: str
) -> None:
    response = MemoryService(harbor_settings).recall(
        HARBOR_QUERY, limit=limit, path_prefix="Harbor"
    )
    assert response.status == status
    if status == "answered":
        assert response._diagnostics["answerability"]["answer_basis"] == "scoped_union"
        assert {"mem-cranes", "mem-berths"} <= set(_ids(response))
    else:
        assert response._diagnostics["answerability"].get("answer_basis") is None


@pytest.mark.parametrize(("limit", "status"), [(1, "no_answer"), (3, "answered")])
def test_a_merge_that_drops_a_union_note_removes_the_answer(
    tmp_path: Path, limit: int, status: str
) -> None:
    from datetime import datetime, timezone

    from ai_memory_mcp.artifacts.search import ArtifactSearchHit
    from ai_memory_mcp.retrieval import merge_artifact_evidence

    notes = [_hit("cranes", "crane window", score=0.9), _hit("berths", "berth tariff", score=0.8)]
    union = scoped_union_parts(QUERY, notes, idf=IDF, note_text=_text)
    packet = EvidencePacket(
        query=QUERY, answer_status="answered", results=notes, plan={},
        diagnostics={"answerability": {"decision": "scoped_union", "union": union}},
    )
    raw = ArtifactSearchHit(
        artifact_id="msg-1", artifact_uri="artifact://message/msg-1", entity="message",
        source="chat-source", source_instance="workspace", author_name="Sam Reed",
        text="crane window chat", occurred_at=datetime(2026, 8, 9, tzinfo=timezone.utc),
        score=0.9, evidence_class="raw",  # type: ignore[arg-type]
    )
    settings = Settings(
        memory_root=tmp_path / "vault", state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json", embedding_provider="hashed",
        artifact_db=tmp_path / "a.sqlite3", artifact_objects_dir=tmp_path / "o",
        artifact_backup_dir=tmp_path / "b",
    )
    merged = merge_artifact_evidence(
        QUERY, packet, [raw], settings=settings,
        now=datetime(2026, 9, 1, tzinfo=timezone.utc), limit=limit,
    )
    assert merged.answer_status == status
    if status == "no_answer":
        assert merged.diagnostics["answerability"]["decision"] == "scoped_union_truncated"


def test_an_unrelated_note_with_a_question_word_does_not_join_the_union(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    _write_note(vault, "Harbor", "Cranes", "The crane maintenance window is every Tuesday at dawn.")
    _write_note(vault, "Harbor", "Pilots", "When fog arrives, pilot boats wait at the outer buoy.")
    _write_note(vault, "Other", "Kitchen", "The kitchen opens at noon.")
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", audit_logging_enabled=False, log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3", artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    response = MemoryService(settings).recall(
        "when is the crane maintenance window?", limit=5, path_prefix="Harbor"
    )
    union = response._diagnostics["answerability"]["union"]
    pilots = [note for note in union["notes"] if note["memory_id"] == "mem-pilots"]
    assert pilots and pilots[0]["counted"] is False
    assert union["counted"] == 1
