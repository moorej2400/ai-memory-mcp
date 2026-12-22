"""Tests for the second-stage gte reranker. No model is loaded."""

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
    assert outcome.scored == 2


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
    assert outcome.scored == 3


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


def test_settings_from_env_always_enables_gte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "vault"))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    defaults = Settings.from_env()
    assert defaults.reranker == "gte"
    assert defaults.rerank_depth == 20
    # Settings built in code keep reranker="none" so tests never load a model by accident.
    in_code = Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
    )
    assert in_code.reranker == "none"


def test_gte_missing_cache_fails_offline_with_setup_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    def missing_cache(*, repo_id: str, filename: str):
        assert filename == "config.json"
        return None

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(try_to_load_from_cache=missing_cache),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not construct"))),
    )
    reranker = CrossEncoderReranker("example/uncached-gte")
    with pytest.raises(rerank_module.RerankerUnavailable, match="Run setup"):
        reranker.score("q", ["a", "b"])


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


def test_service_returns_the_reranked_order(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = KeywordReranker("kiwi")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    settings = replace(service_settings, rerank_depth=10)
    response = MemoryService(settings).recall("schedule for the harbor crane", limit=2)
    assert fake.calls, "the fake reranker must run"
    assert [item.memory_id for item in response.evidence] == ["mem-beta", "mem-gamma"]


# ---------------------------------------------------------------------------
# Hardening
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reason", ["exact identifier", "redirected from superseded note"])
@pytest.mark.parametrize("free", [0, 1])
def test_the_model_does_not_run_for_fewer_than_two_movable_hits(reason: str, free: int) -> None:
    reranker = KeywordReranker("kiwi")
    hits = [_hit("fixed", "nothing", reasons=[reason]), *[_hit("a", "kiwi")] * free]
    outcome = rerank_hits("q", hits, reranker, depth=20, limit=2)
    assert outcome.hits == hits
    assert reranker.calls == []
    assert (outcome.applied, outcome.scored) == (False, 0)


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
        rerank_module.RerankerUnavailable("the gte reranker model is not in the local cache"),
        OSError("the model files are not in the offline cache"),
    ],
)
def test_service_falls_back_when_the_reranker_is_unavailable(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    query = "schedule for the harbor crane"
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: FailingReranker(exc))
    response = MemoryService(service_settings).recall(query, limit=2)
    assert len(response.evidence) == 2
    assert "reranker_unavailable" in response._execution_state.reason_codes
    assert any("reranker" in warning for warning in response.warnings)
    # The first-stage order at the deeper depth stays, cut to the limit.
    deep = MemoryService(replace(service_settings)).recall(query, limit=20)
    assert [item.memory_id for item in response.evidence] == [
        item.memory_id for item in deep.evidence[:2]
    ]


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("How did we resolve PAY-311?", "exact identifier: PAY-311"),
        ('Who owns "exact phrase"?', "exact phrase"),
    ],
)
def test_question_with_repeated_pinned_match_reranks_pinned_hits(
    query: str, reason: str
) -> None:
    hits = [
        _hit("decoy1", "PAY-311 exact phrase: still investigating.", reasons=[reason]),
        _hit("decoy2", "PAY-311 exact phrase: waiting on logs.", reasons=[reason]),
        _hit("answer", "PAY-311 exact phrase resolved with kiwi pool size 80.", reasons=[reason]),
        _hit("other", "kiwi kiwi kiwi unrelated note without match"),
    ]
    outcome = rerank_hits(
        query,
        hits,
        KeywordReranker("kiwi"),
        depth=20,
        limit=4,
    )
    # Pinned matches are reranked among themselves and stay ahead of unpinned hits.
    assert [hit.memory_id for hit in outcome.hits] == [
        "mem-answer",
        "mem-decoy1",
        "mem-decoy2",
        "mem-other",
    ]
    assert outcome.applied is True
    assert outcome.scored == 3
    assert outcome.pinned == 0


@pytest.mark.parametrize("query", ("PAY-311", '"exact phrase"', '"PAY-311 update"', "Relay"))
def test_bare_lookup_keeps_pinned_order(query: str) -> None:
    hits = [
        _hit("first", "PAY-311 update: first", reasons=["exact identifier: PAY-311"]),
        _hit("second", "PAY-311 update: kiwi kiwi", reasons=["exact identifier: PAY-311"]),
    ]
    outcome = rerank_hits(query, hits, KeywordReranker("kiwi"), depth=20, limit=2)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-first", "mem-second"]
    assert outcome.applied is False
    assert outcome.pinned == 2


def test_identifier_with_extra_word_without_query_identifiers_is_not_bare_lookup() -> None:
    hits = [
        _hit("first", "ERR_SYNC_CURSOR_EXPIRED log entry", reasons=["exact identifier: ERR_SYNC_CURSOR_EXPIRED"]),
        _hit("second", "ERR_SYNC_CURSOR_EXPIRED kiwi fix", reasons=["exact identifier: ERR_SYNC_CURSOR_EXPIRED"]),
    ]
    outcome = rerank_hits(
        "ERR_SYNC_CURSOR_EXPIRED fix", hits, KeywordReranker("kiwi"), depth=20, limit=2
    )
    assert [hit.memory_id for hit in outcome.hits] == ["mem-second", "mem-first"]
    assert outcome.applied is True


def test_public_evidence_omits_score_while_diagnostics_keeps_it(
    service_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = KeywordReranker("kiwi")
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)
    response = MemoryService(service_settings).recall(
        "schedule for the harbor crane", limit=2
    )
    payload = response.model_dump(mode="json")
    assert len(payload["evidence"]) == 2
    assert all("score" not in item for item in payload["evidence"])
    assert len(response._diagnostics["evidence_scores"]) == 2


def test_missing_sentence_transformers_raises_reranker_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(rerank_module, "_resolve_cached_model_path", lambda name: name)
    with pytest.raises(rerank_module.RerankerUnavailable):
        CrossEncoderReranker("example/model").score("q", ["a"])


@pytest.mark.parametrize(
    ("requested_device", "cuda_avail", "mps_avail", "expected_device", "expected_dtype"),
    [
        (None, False, True, "mps", "fp16"),
        (None, True, False, "cuda", "fp16"),
        (None, False, False, "cpu", "fp32"),
        ("mps", False, False, "mps", "fp16"),
        ("cuda:0", False, False, "cuda:0", "fp16"),
        ("cpu", True, True, "cpu", "fp32"),
    ],
)
def test_cross_encoder_selects_float16_on_gpu_and_float32_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_device: str | None,
    cuda_avail: bool,
    mps_avail: bool,
    expected_device: str,
    expected_dtype: str,
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    captured: list[dict[str, object]] = []

    class FakeSigmoid:
        pass

    class FakeCrossEncoder:
        def __init__(self, path, *, max_length, device, local_files_only, model_kwargs=None):
            captured.append(
                {
                    "path": path,
                    "max_length": max_length,
                    "device": device,
                    "local_files_only": local_files_only,
                    "model_kwargs": model_kwargs,
                }
            )
            self.activation_fn = FakeSigmoid()

        def predict(self, pairs, *, batch_size, show_progress_bar):
            return [0.75 for _ in pairs]

    FakeSigmoid.__name__ = "Sigmoid"
    fake_st = ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: cuda_avail)  # type: ignore[attr-defined]
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: mps_avail)
    )

    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    reranker = CrossEncoderReranker(str(tmp_path), device=requested_device)
    scores = reranker.score("q", ["doc a", "doc b"])
    assert scores == [0.75, 0.75]
    assert len(captured) == 1
    assert captured[0]["device"] == expected_device
    assert captured[0]["local_files_only"] is True
    assert captured[0]["model_kwargs"] == {"dtype": expected_dtype}


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_fall_back_with_warning(
    service_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    bad_value: float,
) -> None:
    class NonFiniteReranker:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [bad_value for _ in documents]

    query = "schedule for the harbor crane"
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: NonFiniteReranker())
    response = MemoryService(service_settings).recall(query, limit=2)
    assert len(response.evidence) == 2
    assert "reranker_unavailable" in response._execution_state.reason_codes
    assert any("reranker" in warning for warning in response.warnings)
    deep = MemoryService(replace(service_settings)).recall(query, limit=20)
    assert [item.memory_id for item in response.evidence] == [
        item.memory_id for item in deep.evidence[:2]
    ]
