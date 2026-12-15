"""Answer status with a second-stage reranker. No model is loaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import retrieval as retrieval_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import CrossEncoderReranker, rerank_hits
from ai_memory_mcp.retrieval import RAW_ARTIFACT_WARNING, rerank_answer_status
from ai_memory_mcp.service import MemoryService

from test_artifact_retrieval import _raw_batch

# The thresholds are log-odds. The fake backends return probabilities.
THRESHOLD = retrieval_module.RERANK_ANSWER_THRESHOLDS["gte"]
HIGH = rerank_module.sigmoid(THRESHOLD + 2.0)
LOW = rerank_module.sigmoid(THRESHOLD - 3.0)


class ProbabilityReranker:
    """Deterministic fake gte backend.

    A document that contains the keyword gets ``high``. Other documents get
    ``low``. The values are probabilities, as from a real backend.
    """

    def __init__(self, keyword: str, *, high: float = HIGH, low: float = LOW,
                 name: str = "gte") -> None:
        self.keyword = keyword
        self.high = high
        self.low = low
        self.name = name
        self.calls: list[list[str]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append(list(documents))
        return [
            self.high if self.keyword in document.casefold() else self.low
            for document in documents
        ]


def _hit(name: str, text: str, *, reasons: list[str] | None = None,
         evidence_class: str = "distilled", rerank: float | None = None) -> SearchHit:
    hit = SearchHit(
        memory_id=f"mem-{name}",
        source_id="core",
        path=f"core/{name}.md",
        title=f"Title {name}",
        heading=f"Heading {name}",
        text=text,
        score=0.5,
        reasons=list(reasons or []),
        evidence_class=evidence_class,  # type: ignore[arg-type]
    )
    if rerank is not None:
        hit.signals["rerank"] = rerank
    return hit


# ---------------------------------------------------------------------------
# The decision function
# ---------------------------------------------------------------------------
def test_score_above_the_threshold_answers() -> None:
    top = _hit("a", "Rotate the key.", rerank=HIGH)
    status, details = rerank_answer_status(
        "How do we rotate the key?", [top], "gte",
        first_stage_status="no_answer", first_stage_top=None,
    )
    assert status == "answered"
    assert details["answer_basis"] == "rerank"
    assert details["decision"] == "score"
    assert details["threshold"] == THRESHOLD
    assert details["threshold_source"] == "calibrated"
    assert details["score"] == pytest.approx(HIGH)
    assert details["log_odds"] == pytest.approx(THRESHOLD + 2.0, abs=1e-4)


def test_score_at_or_below_the_threshold_does_not_answer() -> None:
    for value in (rerank_module.sigmoid(THRESHOLD - 1e-6), LOW):
        top = _hit("a", "Rotate the key.", rerank=value)
        status, details = rerank_answer_status(
            "How do we rotate the key?", [top], "gte",
            first_stage_status="answered", first_stage_top=top,
        )
        assert status == "no_answer"
        assert details["answer_basis"] is None


def test_raw_message_can_answer_with_the_raw_artifact_basis() -> None:
    top = _hit("m", "Rotate the key on Monday.", evidence_class="raw", rerank=HIGH)
    status, details = rerank_answer_status(
        "When do we rotate the key?", [top], "gte",
        first_stage_status="no_answer", first_stage_top=top,
    )
    assert status == "answered"
    assert details["answer_basis"] == "raw_artifact"


def test_formal_identifier_veto_applies_to_a_high_score() -> None:
    for evidence_class in ("distilled", "raw"):
        top = _hit("a", "Deploy step for HAL-100.", evidence_class=evidence_class,
                   rerank=0.999999)
        status, details = rerank_answer_status(
            "Deploy step for HAL-205", [top], "gte",
            first_stage_status="answered", first_stage_top=top,
        )
        assert status == "no_answer"
        assert details["unmatched_identifiers"] == ["hal-205"]


def test_log_odds_keep_the_order_of_sharp_probabilities() -> None:
    # Qwen3-Reranker gives logit margins from about +5 to +12. Their
    # probabilities differ only in the fourth decimal or later.
    assert retrieval_module.log_odds(0.5) == 0.0
    assert retrieval_module.log_odds(rerank_module.sigmoid(5.13)) == pytest.approx(5.13)
    assert retrieval_module.log_odds(rerank_module.sigmoid(12.0)) == pytest.approx(12.0)
    assert retrieval_module.log_odds(1.0) == float("inf")
    assert retrieval_module.log_odds(0.0) == float("-inf")


def test_qwen_threshold_is_in_log_odds() -> None:
    threshold = retrieval_module.RERANK_ANSWER_THRESHOLDS["qwen"]
    # A probability threshold would be in (0, 1). A log-odds threshold of the
    # sharp Qwen logits is several units above 0.
    assert 1.0 < threshold < 20.0
    above = _hit("a", "Rotate the key.", rerank=rerank_module.sigmoid(threshold + 0.01))
    below = _hit("b", "Rotate the key.", rerank=rerank_module.sigmoid(threshold - 0.01))
    for hit, expected in ((above, "answered"), (below, "no_answer")):
        status, details = rerank_answer_status(
            "How do we rotate the key?", [hit], "qwen",
            first_stage_status="no_answer", first_stage_top=None,
        )
        assert status == expected
        assert details["threshold"] == threshold
        assert details["score"] is not None and details["log_odds"] is not None


def test_a_custom_model_uses_the_first_stage_status() -> None:
    top = _hit("a", "Rotate the key.", rerank=0.999999)
    status, details = rerank_answer_status(
        "How do we rotate the key?", [top], "gte",
        first_stage_status="no_answer", first_stage_top=top,
        model="example/other-reranker",
    )
    assert status == "no_answer"
    assert details["threshold"] is None
    assert details["threshold_source"] == "custom_model"
    assert details["decision"] == "first_stage"
    # The default model name is the calibrated model.
    status, details = rerank_answer_status(
        "How do we rotate the key?", [top], "gte",
        first_stage_status="no_answer", first_stage_top=top,
        model=rerank_module.DEFAULT_GTE_MODEL,
    )
    assert (status, details["threshold_source"]) == ("answered", "calibrated")


def test_the_threshold_setting_applies_to_a_custom_model() -> None:
    top = _hit("a", "Rotate the key.", rerank=rerank_module.sigmoid(1.5))
    for override, expected in ((1.0, "answered"), (2.0, "no_answer")):
        status, details = rerank_answer_status(
            "How do we rotate the key?", [top], "gte",
            first_stage_status="no_answer", first_stage_top=top,
            model="example/other-reranker", threshold_override=override,
        )
        assert status == expected
        assert details["threshold"] == override
        assert details["threshold_source"] == "setting"


def test_pinned_raw_message_with_an_absent_identifier_is_vetoed() -> None:
    raw = _hit(
        "m", "HAL-204 is fixed.", evidence_class="raw",
        reasons=["exact identifier"], rerank=0.999999,
    )
    status, details = rerank_answer_status(
        "what changed for HAL-204 in v9.1?", [raw], "gte",
        first_stage_status="answered", first_stage_top=raw,
    )
    assert status == "no_answer"
    assert details["decision"] == "identifier_veto"
    assert details["unmatched_identifiers"] == ["v9.1"]
    raw.external_id = "HAL-204 v9.1"
    # A question with an exact match answers through the reranker score.
    status, details = rerank_answer_status(
        "what changed for HAL-204 in v9.1?", [raw], "gte",
        first_stage_status="answered", first_stage_top=raw,
    )
    assert (status, details["decision"]) == ("answered", "score")
    # A lookup with an exact match answers without the score.
    status, details = rerank_answer_status(
        "HAL-204 v9.1 change", [raw], "gte",
        first_stage_status="answered", first_stage_top=raw,
    )
    assert (status, details["decision"]) == ("answered", "exact")


def test_pinned_first_result_keeps_the_exact_bypass() -> None:
    exact = _hit("a", "Unrelated text.", reasons=["exact phrase"])
    status, details = rerank_answer_status(
        '"unrelated text"', [exact], "gte",
        first_stage_status="no_answer", first_stage_top=None,
    )
    assert status == "answered"
    assert details["answer_basis"] == "exact"
    # The identifier veto still applies to a pinned note with a high score.
    vetoed = _hit("b", "Notes for HAL-100.", reasons=["exact identifier: HAL-100"],
                  rerank=HIGH)
    status, details = rerank_answer_status(
        "HAL-100 and HAL-999", [vetoed], "gte",
        first_stage_status="no_answer", first_stage_top=None,
    )
    assert (status, details["decision"]) == ("no_answer", "identifier_veto")


def test_backend_without_a_threshold_uses_the_first_stage_status() -> None:
    top = _hit("a", "Text.", rerank=0.999999)
    other = _hit("b", "Text.", rerank=0.1)
    status, details = rerank_answer_status(
        "query", [top, other], "custom",
        first_stage_status="answered", first_stage_top=top,
    )
    assert status == "answered"
    assert details["answer_basis"] == "answer_score"
    # A new first result does not inherit the first-stage status.
    status, _ = rerank_answer_status(
        "query", [top, other], "custom",
        first_stage_status="answered", first_stage_top=other,
    )
    assert status == "no_answer"


def test_empty_results_do_not_answer() -> None:
    status, details = rerank_answer_status(
        "query", [], "gte", first_stage_status="answered", first_stage_top=None,
    )
    assert status == "no_answer"
    assert details["answer_basis"] is None


# ---------------------------------------------------------------------------
# Scores for every first result
# ---------------------------------------------------------------------------
def test_a_single_hit_gets_a_score() -> None:
    hits = [_hit("a", "kiwi")]
    outcome = rerank_hits("q", hits, ProbabilityReranker("kiwi"), depth=20, limit=5)
    assert outcome.applied is True
    assert outcome.hits[0].signals["rerank"] == HIGH


def test_anchored_hits_are_scored_in_place() -> None:
    hits = [
        _hit("succ", "kiwi", reasons=["redirected from superseded note"]),
        _hit("b", "nothing"),
        _hit("c", "kiwi"),
    ]
    outcome = rerank_hits("q", hits, ProbabilityReranker("kiwi"), depth=20, limit=3)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-succ", "mem-c", "mem-b"]
    assert outcome.hits[0].signals["rerank"] == HIGH
    assert outcome.scored == 3


def test_cross_encoder_scores_are_probabilities() -> None:
    class Sigmoid:
        pass

    class Identity:
        pass

    class FakeModel:
        def __init__(self, activation: object, values: list[float]) -> None:
            self.activation_fn = activation
            self.values = values

        def predict(self, pairs, **kwargs):
            return self.values[: len(pairs)]

    assert rerank_module._applies_sigmoid(FakeModel(Sigmoid(), []))
    assert not rerank_module._applies_sigmoid(FakeModel(Identity(), []))

    reranker = CrossEncoderReranker("example/model")
    reranker._model = FakeModel(Identity(), [0.0, 4.0, -4.0])
    reranker._probability = False
    scores = reranker.score("q", ["a", "b", "c"])
    assert scores[0] == pytest.approx(0.5)
    assert scores[1] == pytest.approx(0.982014, abs=1e-6)
    assert scores[2] == pytest.approx(0.017986, abs=1e-6)
    reranker._model = FakeModel(Sigmoid(), [0.25])
    reranker._probability = True
    assert reranker.score("q", ["a"]) == [0.25]
    assert rerank_module.sigmoid(-1000.0) == 0.0
    assert rerank_module.sigmoid(1000.0) == 1.0


def test_a_functional_sigmoid_counts_as_a_probability() -> None:
    def sigmoid(values):  # the name of torch.sigmoid
        return values

    class FakeModel:
        activation_fn = staticmethod(sigmoid)

    assert rerank_module._applies_sigmoid(FakeModel())


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError, MemoryError])
def test_cross_encoder_runtime_errors_make_the_reranker_unavailable(error) -> None:
    class FailingModel:
        activation_fn = None

        def predict(self, pairs, **kwargs):
            raise error("MPS backend failure")

    reranker = CrossEncoderReranker("example/model")
    reranker._model = FailingModel()
    with pytest.raises(rerank_module.RerankerUnavailable, match="gte reranker failed"):
        reranker.score("q", ["a"])


def test_a_wrong_score_count_makes_the_reranker_unavailable() -> None:
    class Short:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [0.5]

    with pytest.raises(rerank_module.RerankerUnavailable):
        rerank_hits("q", [_hit("a", "x"), _hit("b", "y")], Short(), depth=5, limit=2)


# ---------------------------------------------------------------------------
# Service integration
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
def notes_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write_note(vault, "Alpha", "The harbor crane schedule uses a weekly plan.")
    _write_note(vault, "Beta", "The harbor crane schedule notes. Kiwi kiwi kiwi.")
    _write_note(vault, "Gamma", "The harbor crane schedule archive.")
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
        rerank_depth=10,
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    return settings


def test_service_answers_with_the_reranker_score(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = "unusual phrasing about lifting gear timing"
    baseline = MemoryService(notes_settings).recall(query, limit=3)
    assert baseline.status == "no_answer"
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: ProbabilityReranker("kiwi"))
    response = MemoryService(notes_settings).recall(query, limit=3)
    assert response.evidence[0].memory_id == "mem-beta"
    assert response.status == "answered"
    answerability = response._diagnostics["answerability"]
    assert answerability["answer_basis"] == "rerank"
    assert answerability["rerank"]["backend"] == "gte"
    assert answerability["rerank"]["score"] == pytest.approx(HIGH)


def test_service_low_reranker_score_is_no_answer(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = "schedule for the harbor crane"
    monkeypatch.setattr(
        MemoryService, "_reranker", lambda self: ProbabilityReranker("kiwi", high=LOW)
    )
    response = MemoryService(notes_settings).recall(query, limit=3)
    assert response.status == "no_answer"
    assert response._diagnostics["answerability"]["answer_basis"] is None


def test_answer_status_does_not_change_the_order(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = "schedule for the harbor crane"
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: ProbabilityReranker("kiwi"))
    answered = MemoryService(notes_settings).recall(query, limit=3)
    monkeypatch.setitem(retrieval_module.RERANK_ANSWER_THRESHOLDS, "gte", 50.0)
    unanswered = MemoryService(notes_settings).recall(query, limit=3)
    assert answered.status == "answered"
    assert unanswered.status == "no_answer"
    assert [item.memory_id for item in answered.evidence] == [
        item.memory_id for item in unanswered.evidence
    ]


def test_service_falls_back_to_the_first_stage_status(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unavailable:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            raise rerank_module.RerankerUnavailable("not installed")

    for query in ("schedule for the harbor crane", "zzqx unrelated words"):
        baseline = MemoryService(notes_settings).recall(query, limit=3)
        with monkeypatch.context() as patch:
            patch.setattr(MemoryService, "_reranker", lambda self: Unavailable())
            response = MemoryService(notes_settings).recall(query, limit=3)
        assert response.status == baseline.status


def test_raw_paraphrase_answers_with_a_reranker(
    artifact_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without a reranker the same paraphrase stays a lead. See
    # test_raw_paraphrase_is_a_lead_not_an_answer. The query does not name a
    # secret key word, so the secret request rule does not apply.
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(text="Change the badge with the documented rotation procedure.")
    )
    query = "How do we change the badge?"
    without = MemoryService(artifact_settings).recall(query, source_label="chat-source")
    assert without.status == "no_answer"
    monkeypatch.setattr(
        MemoryService, "_reranker", lambda self: ProbabilityReranker("rotation")
    )
    response = MemoryService(artifact_settings).recall(query, source_label="chat-source")
    assert response.status == "answered"
    assert response.evidence[0].evidence_class == "raw"
    assert RAW_ARTIFACT_WARNING in response.warnings
    assert response._diagnostics["answerability"]["answer_basis"] == "raw_artifact"


def test_raw_paraphrase_with_a_low_reranker_score_stays_a_lead(
    artifact_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(text="Change the badge with the documented rotation procedure.")
    )
    monkeypatch.setattr(
        MemoryService, "_reranker", lambda self: ProbabilityReranker("absent-word")
    )
    response = MemoryService(artifact_settings).recall(
        "How do we change the badge?", source_label="chat-source"
    )
    assert response.status == "no_answer"
    assert response.evidence[0].evidence_class == "raw"
    assert RAW_ARTIFACT_WARNING in response.warnings



@pytest.mark.parametrize("failure", ["runtime", "short"])
def test_service_survives_a_failing_in_process_reranker(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    class FailingModel:
        activation_fn = None

        def predict(self, pairs, **kwargs):
            if failure == "runtime":
                raise RuntimeError("MPS backend out of memory")
            return [0.5]

    reranker = CrossEncoderReranker("example/model")
    reranker._model = FailingModel()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    query = "schedule for the harbor crane"
    baseline = MemoryService(notes_settings).recall(query, limit=3)
    response = MemoryService(notes_settings).recall(query, limit=3)
    assert response.status == baseline.status
    assert [item.memory_id for item in response.evidence] == [
        item.memory_id for item in baseline.evidence
    ]
    assert any("is not available" in warning for warning in response.warnings)


def test_service_answers_with_a_limit_of_one(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reranker reads the deeper first-stage list and the packet keeps
    # one result. The status describes that result.
    fake = ProbabilityReranker("kiwi")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    response = MemoryService(notes_settings).recall(
        "unusual phrasing about lifting gear timing", limit=1
    )
    assert [item.memory_id for item in response.evidence] == ["mem-beta"]
    assert response.status == "answered"
    assert len(fake.calls[0]) >= 2
    answerability = response._diagnostics["answerability"]
    assert answerability["decision"] == "score"
    assert answerability["first_result"] == "markdown"
    low = ProbabilityReranker("kiwi", high=LOW)
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: low)
    response = MemoryService(notes_settings).recall(
        "unusual phrasing about lifting gear timing", limit=1
    )
    assert len(response.evidence) == 1
    assert response.status == "no_answer"


def test_service_uses_the_first_stage_status_for_a_custom_model(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    query = "unusual phrasing about lifting gear timing"
    settings = replace(notes_settings, reranker_model="example/other-reranker")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: ProbabilityReranker("kiwi"))
    response = MemoryService(settings).recall(query, limit=3)
    # The first result changed, so the first-stage status does not apply.
    assert response.status == "no_answer"
    details = response._diagnostics["answerability"]["rerank"]
    assert details["threshold_source"] == "custom_model"
    settings = replace(settings, rerank_answer_threshold=THRESHOLD)
    response = MemoryService(settings).recall(query, limit=3)
    assert response.status == "answered"
    details = response._diagnostics["answerability"]["rerank"]
    assert details["threshold_source"] == "setting"


def test_settings_read_the_answer_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_MEMORY_RERANK_ANSWER_THRESHOLD", raising=False)
    assert Settings.from_env().rerank_answer_threshold is None
    monkeypatch.setenv("AI_MEMORY_RERANK_ANSWER_THRESHOLD", "4.5")
    assert Settings.from_env().rerank_answer_threshold == 4.5
    for value in ("high", "nan", "99"):
        monkeypatch.setenv("AI_MEMORY_RERANK_ANSWER_THRESHOLD", value)
        with pytest.raises(ValueError, match="AI_MEMORY_RERANK_ANSWER_THRESHOLD"):
            Settings.from_env()


def test_the_answer_threshold_does_not_restart_the_model_host(tmp_path: Path) -> None:
    from dataclasses import replace

    from ai_memory_mcp.model_host import model_spec

    settings = Settings(
        memory_root=tmp_path,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        reranker="gte",
    )
    changed = replace(settings, rerank_answer_threshold=4.0)
    assert "rerank_answer_threshold" not in model_spec(changed)
    assert model_spec(changed) == model_spec(settings)


# ---------------------------------------------------------------------------
# Exact matches: the lookup rule
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("query", "lookup"),
    [
        ("HAL-204", True),
        ("HAL-204 retry budget", True),
        ('"connection reset by peer"', True),
        ('"why did the build fail?"', True),
        ("https://example.test/build?id=42", True),
        ("who resolved HAL-9?", False),
        ("what merge factor did HAL-12 ship with", False),
        ("HAL-204 status?", False),
        ("Whose change is HAL-204", False),
        ("which entry in hosts.yaml serves the import host", False),
    ],
)
def test_a_question_is_not_an_exact_lookup(query: str, lookup: bool) -> None:
    assert retrieval_module.is_exact_lookup(query) is lookup


def test_the_question_words_come_from_the_coverage_stopwords() -> None:
    assert retrieval_module.QUESTION_WORDS <= retrieval_module._COVERAGE_STOPWORDS
    # "whom" and "whose" carry no topic, like the other question words.
    assert "whose" not in retrieval_module._coverage_terms("whose change wins")
    assert retrieval_module._unmatched_query_concepts(
        "whose backup", set(), set()
    ) == []


@pytest.mark.parametrize(
    ("score", "status"), [(HIGH, "answered"), (LOW, "no_answer")]
)
def test_a_pinned_first_result_of_a_question_uses_the_reranker_score(
    score: float, status: str
) -> None:
    pinned = _hit("a", "Notes for HAL-100.", reasons=["exact identifier: hal-100"],
                  rerank=score)
    result, details = rerank_answer_status(
        "who closed HAL-100?", [pinned], "gte",
        first_stage_status="answered", first_stage_top=pinned,
    )
    assert result == status
    assert details["decision"] == "score"
    assert details["answer_basis"] == ("rerank" if status == "answered" else None)


def test_the_model_scores_pinned_hits_in_place_with_frontmatter_identifiers() -> None:
    reranker = ProbabilityReranker("kiwi")
    hits = [
        _hit("free", "kiwi kiwi"),
        # The identifier is only in the frontmatter, so the text lacks it.
        _hit("pinned", "Rollout notes.", reasons=["exact identifier: hal-7"]),
    ]
    outcome = rerank_hits("who owns HAL-7?", hits, reranker, depth=20, limit=2)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-pinned", "mem-free"]
    assert outcome.hits[0].signals["rerank"] == LOW
    # One call for the other hits and one call for the pinned hits.
    assert len(reranker.calls) == 2
    assert reranker.calls[1][0].split("\n")[1] == "Identifiers: hal-7"
    assert "Identifiers" not in reranker.calls[0][0]


def test_a_question_with_an_exact_note_keeps_the_order_and_uses_the_score(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, body in (
        ("Rollout", "HAL-7 moved the rollout to the blue cluster."),
        ("Cluster", "The blue cluster has four nodes."),
        ("Kitchen", "The kitchen opens at noon."),
    ):
        (vault / f"{name}.md").write_text(
            f"---\nmemory_id: mem-{name.casefold()}\ntitle: {name}\nstatus: active\n---\n\n"
            f"# {name}\n\n{body}\n",
            encoding="utf-8",
        )
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", audit_logging_enabled=False, log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3", artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    assert service.sync().ok
    lookup = service.recall("HAL-7 rollout", limit=3)
    question = service.recall("who approved HAL-7 for the rollout?", limit=3)
    assert lookup.evidence[0].memory_id == question.evidence[0].memory_id == "mem-rollout"
    looked_up = lookup._diagnostics["answerability"]
    asked = question._diagnostics["answerability"]
    assert looked_up["decision"] == "exact"
    assert lookup.status == "answered"
    assert asked["exact"] is True
    assert asked["exact_lookup"] is False
    assert asked["decision"] == "score"
    assert asked["score"] is not None
    # The order uses the first-note status with the exact match.
    assert asked["first_note_answered"] is True
