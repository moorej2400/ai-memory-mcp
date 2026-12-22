"""Reranker scores and recall with a reranker. No model is loaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import CrossEncoderReranker, rerank_hits
from ai_memory_mcp.service import MemoryService

HIGH = 0.9
LOW = 0.1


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


def _hit(name: str, text: str, *, reasons: list[str] | None = None) -> SearchHit:
    return SearchHit(
        memory_id=f"mem-{name}",
        source_id="core",
        path=f"core/{name}.md",
        title=f"Title {name}",
        heading=f"Heading {name}",
        text=text,
        score=0.5,
        reasons=list(reasons or []),
    )


def test_the_model_scores_only_the_movable_hits() -> None:
    reranker = ProbabilityReranker("kiwi")
    hits = [
        _hit("succ", "kiwi", reasons=["redirected from superseded note"]),
        _hit("b", "nothing"),
        _hit("pinned", "Rollout notes.", reasons=["exact identifier: hal-7"]),
        _hit("c", "kiwi"),
    ]
    outcome = rerank_hits("q", hits, reranker, depth=20, limit=4)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-pinned", "mem-succ", "mem-c", "mem-b"]
    assert reranker.calls == [["Title b\nHeading b\nnothing", "Title c\nHeading c\nkiwi"]]
    assert outcome.scored == 2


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
    query = "schedule for the harbor crane"
    baseline = MemoryService(notes_settings).recall(query, limit=3)
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: reranker)
    response = MemoryService(notes_settings).recall(query, limit=3)
    assert [item.memory_id for item in response.evidence] == [
        item.memory_id for item in baseline.evidence
    ]
    assert any("is not available" in warning for warning in response.warnings)


def test_a_limit_of_one_returns_the_best_result_of_the_deeper_list(
    notes_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = ProbabilityReranker("kiwi")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    response = MemoryService(notes_settings).recall(
        "unusual phrasing about lifting gear timing", limit=1
    )
    assert [item.memory_id for item in response.evidence] == ["mem-beta"]
    assert len(fake.calls[0]) >= 2
