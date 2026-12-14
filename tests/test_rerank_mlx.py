"""Tests for the optional Qwen3-Reranker MLX backend. No model is loaded."""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import rerank_mlx
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import (
    CrossEncoderReranker,
    NullReranker,
    Reranker,
    RerankerUnavailable,
    create_reranker,
    rerank_hits,
    resolve_reranker,
)
from ai_memory_mcp.rerank_mlx import (
    PROMPT_PREFIX,
    PROMPT_SUFFIX,
    QwenMLXReranker,
    format_pair,
    yes_probability,
)


class CharTokenizer:
    """Fake tokenizer: one token for each character, and one for yes and no."""

    SPECIAL = {"yes": [1], "no": [2]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.SPECIAL:
            return list(self.SPECIAL[text])
        return [ord(character) for character in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(chr(value) for value in ids)


class FakeModel:
    """Fake scorer: the yes logit is the count of a keyword in the sequence."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.batches: list[list[list[int]]] = []
        self.widths: list[int] = []

    def __call__(self, batch, token_ids, width):
        assert token_ids == (2, 1)
        assert width >= max(len(ids) for ids in batch)
        self.batches.append([list(ids) for ids in batch])
        self.widths.append(width)
        text = [CharTokenizer().decode(ids) for ids in batch]
        return [(0.0, float(value.count(self.keyword))) for value in text]


def _reranker(model: FakeModel, **options) -> QwenMLXReranker:
    return QwenMLXReranker(
        "example/qwen-reranker",
        loader=lambda name, bits: (model, CharTokenizer()),
        **options,
    )


def _hit(name: str, text: str, *, evidence_class: str = "distilled",
         author: str = "") -> SearchHit:
    return SearchHit(
        memory_id=f"mem-{name}",
        source_id="core",
        path=f"core/{name}.md",
        title=f"Title {name}",
        heading=f"Heading {name}",
        text=text,
        score=0.5,
        evidence_class=evidence_class,  # type: ignore[arg-type]
        author_name=author,
    )


def test_prompt_follows_the_official_format() -> None:
    assert PROMPT_PREFIX.startswith("<|im_start|>system\nJudge whether the Document")
    assert 'can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n' in PROMPT_PREFIX
    assert PROMPT_SUFFIX == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert format_pair("Which port?", "Port 8443.", "Find it") == (
        "<Instruct>: Find it\n<Query>: Which port?\n<Document>: Port 8443."
    )


def test_encode_wraps_each_pair_and_cuts_to_max_length() -> None:
    reranker = _reranker(FakeModel("x"), max_length=400)
    short, long = reranker.encode("q", ["short text", "word " * 500])
    tokenizer = CharTokenizer()
    text = tokenizer.decode(short)
    assert text.startswith(PROMPT_PREFIX) and text.endswith(PROMPT_SUFFIX)
    assert "<Query>: q\n<Document>: short text" in text
    assert len(long) == 400
    assert tokenizer.decode(long).endswith(PROMPT_SUFFIX)


def test_yes_probability_is_the_two_way_softmax() -> None:
    assert yes_probability(0.0, 0.0) == pytest.approx(0.5)
    for no_logit, yes_logit in ((1.0, 3.0), (4.0, -2.0), (-800.0, 800.0), (800.0, -800.0)):
        expected_margin = yes_logit - no_logit
        value = yes_probability(no_logit, yes_logit)
        assert 0.0 <= value <= 1.0
        if abs(expected_margin) < 50:
            exp_yes, exp_no = math.exp(yes_logit), math.exp(no_logit)
            assert value == pytest.approx(exp_yes / (exp_yes + exp_no))
    assert yes_probability(-800.0, 800.0) == pytest.approx(1.0)
    assert yes_probability(800.0, -800.0) == pytest.approx(0.0)


def test_score_keeps_input_order_with_batches() -> None:
    model = FakeModel("zz")
    reranker = _reranker(model, batch_size=2)
    documents = ["zz zz zz", "none", "zz", "a much longer text without the keyword", "zz zz"]
    scores = reranker.score("q", documents)
    assert len(scores) == len(documents)
    assert [len(batch) for batch in model.batches] == [2, 2, 1]
    assert scores == [yes_probability(0.0, float(count)) for count in (3, 0, 1, 0, 2)]
    assert all(width % rerank_mlx.WIDTH_BUCKET == 0 for width in model.widths)
    order = sorted(range(len(scores)), key=lambda index: -scores[index])
    assert order[:3] == [0, 4, 2]
    assert reranker.score("q", []) == []


def test_qwen_reranker_meets_the_protocol_and_loads_lazily() -> None:
    calls: list[tuple[str, int]] = []

    def loader(name: str, bits: int):
        calls.append((name, bits))
        return FakeModel("x"), CharTokenizer()

    reranker = QwenMLXReranker("example/qwen", quantize_bits=8, loader=loader)
    assert isinstance(reranker, Reranker)
    assert reranker.name == "qwen"
    assert calls == []
    reranker.score("q", ["x"])
    reranker.score("q", ["x"])
    assert calls == [("example/qwen", 8)]


def test_qwen_document_text_labels_the_source() -> None:
    note = QwenMLXReranker.document_text(_hit("n", "Body text."))
    assert note == "Title n — Heading n\nBody text."
    chat = QwenMLXReranker.document_text(
        _hit("c", "Ship it.", evidence_class="raw", author="Example User")
    )
    assert chat == "chat message — Example User: Ship it."
    long = QwenMLXReranker.document_text(_hit("l", "word " * 2000))
    assert len(long) <= rerank_module.DOCUMENT_MAX_CHARACTERS


def test_rerank_hits_uses_the_backend_document_text() -> None:
    model = FakeModel("chat message")
    hits = [_hit("a", "note"), _hit("b", "reply", evidence_class="raw", author="Example User")]
    outcome = rerank_hits("q", hits, _reranker(model), depth=20, limit=2)
    assert [hit.memory_id for hit in outcome.hits] == ["mem-b", "mem-a"]


def test_unavailable_on_a_platform_that_is_not_apple_silicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rerank_mlx.platform, "system", lambda: "Linux")
    monkeypatch.setattr(rerank_mlx.platform, "machine", lambda: "x86_64")
    assert rerank_mlx.is_apple_silicon() is False
    with pytest.raises(RerankerUnavailable, match="Apple Silicon"):
        QwenMLXReranker().score("q", ["a", "b"])


def test_unavailable_on_an_intel_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rerank_mlx.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(rerank_mlx.platform, "machine", lambda: "x86_64")
    with pytest.raises(RerankerUnavailable):
        QwenMLXReranker().score("q", ["a", "b"])


def test_unavailable_without_the_mlx_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rerank_mlx, "is_apple_silicon", lambda: True)
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    with pytest.raises(RerankerUnavailable, match="rerank-mlx"):
        QwenMLXReranker().score("q", ["a", "b"])


def test_factory_selects_the_backend(tmp_path) -> None:
    base = Settings(
        memory_root=tmp_path,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
    )
    assert isinstance(create_reranker(base), NullReranker)
    assert isinstance(create_reranker(replace(base, reranker="gte")), CrossEncoderReranker)
    qwen = create_reranker(replace(base, reranker="qwen"))
    assert isinstance(qwen, QwenMLXReranker)
    assert qwen.model_name == rerank_mlx.DEFAULT_QWEN_MODEL
    assert qwen._runtime is None
    assert create_reranker(replace(base, reranker="qwen")) is qwen
    custom = create_reranker(replace(base, reranker="qwen", reranker_model="/models/qwen-8bit"))
    assert custom.model_name == "/models/qwen-8bit"
    assert resolve_reranker("QWEN").name == "qwen"


def test_settings_accept_qwen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_MEMORY_RERANKER", "qwen")
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", "example/qwen-model")
    settings = Settings.from_env()
    assert (settings.reranker, settings.reranker_model) == ("qwen", "example/qwen-model")


# ---------------------------------------------------------------------------
# Metal memory safety
# ---------------------------------------------------------------------------


def test_bucket_width_rounds_up_to_multiples_of_64() -> None:
    assert rerank_mlx.bucket_width(1) == 64
    assert rerank_mlx.bucket_width(64) == 64
    assert rerank_mlx.bucket_width(65) == 128
    assert rerank_mlx.bucket_width(300) == 320
    assert rerank_mlx.bucket_width(512) == 512
    widths = {rerank_mlx.bucket_width(length) for length in range(1, 513)}
    assert widths == {64 * step for step in range(1, 9)}


def test_plan_batches_keeps_the_token_budget_and_the_batch_size() -> None:
    lengths = [500, 30, 200, 70, 512, 450, 64, 129] * 5
    batches = rerank_mlx.plan_batches(lengths, batch_size=8, token_budget=1024)
    seen = sorted(index for chunk, _ in batches for index in chunk)
    assert seen == list(range(len(lengths)))
    for chunk, width in batches:
        assert 1 <= len(chunk) <= 8
        assert len(chunk) * width <= 1024
        assert width == rerank_mlx.bucket_width(max(lengths[index] for index in chunk))
    # Short sequences fill a batch; long sequences share a smaller batch.
    assert max(len(chunk) for chunk, width in batches if width == 64) == 8
    assert max(len(chunk) for chunk, width in batches if width == 512) == 2


def test_plan_batches_allows_one_sequence_over_the_budget() -> None:
    assert rerank_mlx.plan_batches([512, 512], token_budget=100) == [([0], 512), ([1], 512)]
    assert rerank_mlx.plan_batches([]) == []


def test_default_budget_bounds_each_batch_to_4096_tokens() -> None:
    model = FakeModel("x")
    reranker = _reranker(model)
    documents = [("word " * (index * 40))[:2000] for index in range(20)]
    reranker.score("q", documents)
    for batch, width in zip(model.batches, model.widths):
        assert len(batch) * width <= rerank_mlx.BATCH_TOKEN_BUDGET
        assert width in {64 * step for step in range(1, 9)}


def test_mlx_limits_follow_the_safety_plan() -> None:
    limits = rerank_mlx.mlx_limits(4096, {"max_recommended_working_set_size": 100 * 2**30})
    assert limits == {
        "memory_limit": 4096 * 2**20,
        "cache_limit": 256 * 2**20,
        "wired_limit": 4096 * 2**20,
    }
    small = rerank_mlx.mlx_limits(512, {"max_recommended_working_set_size": 2**30})
    assert small["cache_limit"] == 128 * 2**20
    assert small["wired_limit"] == 512 * 2**20
    clamped = rerank_mlx.mlx_limits(8192, {"max_recommended_working_set_size": 4 * 2**30})
    assert clamped["wired_limit"] == 3 * 2**30
    assert rerank_mlx.mlx_limits(1024, None)["wired_limit"] == 1024 * 2**20


class FakeMX:
    def __init__(self, *, wired_error: bool = False) -> None:
        self.calls: list[tuple[str, int]] = []
        self.wired_error = wired_error

    def device_info(self):
        return {"max_recommended_working_set_size": 8 * 2**30}

    def set_memory_limit(self, value: int) -> int:
        self.calls.append(("memory", value))
        return 0

    def set_cache_limit(self, value: int) -> int:
        self.calls.append(("cache", value))
        return 0

    def set_wired_limit(self, value: int) -> int:
        if self.wired_error:
            raise RuntimeError("wired limit not supported")
        self.calls.append(("wired", value))
        return 0


def test_apply_mlx_limits_sets_each_available_limit() -> None:
    mx = FakeMX()
    applied = rerank_mlx.apply_mlx_limits(mx, 4096)
    assert mx.calls == [
        ("memory", 4096 * 2**20),
        ("cache", 256 * 2**20),
        ("wired", 4096 * 2**20),
    ]
    assert set(applied) == {"memory_limit", "cache_limit", "wired_limit"}


def test_apply_mlx_limits_skips_a_missing_or_rejected_api() -> None:
    class OldMX:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def set_memory_limit(self, value: int) -> int:
            self.calls.append(value)
            return 0

    old = OldMX()
    assert rerank_mlx.apply_mlx_limits(old, 1024) == {"memory_limit": 1024 * 2**20}
    assert old.calls == [1024 * 2**20]
    rejected = FakeMX(wired_error=True)
    assert "wired_limit" not in rerank_mlx.apply_mlx_limits(rejected, 1024)


def test_score_clears_the_cache_after_each_call_and_every_few_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clears: list[int] = []
    model = FakeModel("x")
    monkeypatch.setattr(rerank_mlx, "_clear_mlx_cache", lambda: clears.append(len(model.batches)))
    reranker = _reranker(model, batch_size=1)
    reranker.score("q", [f"doc {index}" for index in range(9)])
    every = rerank_mlx.CLEAR_CACHE_EVERY_BATCHES
    assert clears == [every, 2 * every, 9]


class RecordingArray:
    """Fake MLX array that records indexing and matrix products."""

    def __init__(self, shape: tuple[int, ...], log: list[tuple]) -> None:
        self.shape = shape
        self.log = log

    def __getitem__(self, key):
        if isinstance(key, tuple) and key[0] == "rows":
            self.log.append(("slice_last", self.shape))
            return RecordingArray((self.shape[0], self.shape[2]), self.log)
        self.log.append(("take_answers", self.shape))
        return RecordingArray((self.shape[0], 2), self.log)


def test_untied_head_is_applied_after_the_last_position_slice() -> None:
    log: list[tuple] = []
    batch, length, hidden, vocabulary = 4, 128, 16, 151936

    class Backbone:
        def __call__(self, inputs):
            log.append(("backbone", inputs))
            return RecordingArray((batch, length, hidden), log)

    class Network:
        model = Backbone()

        def lm_head(self, values):
            log.append(("lm_head", values.shape))
            return RecordingArray((values.shape[0], vocabulary), log)

        def __call__(self, inputs):  # pragma: no cover - must not run
            raise AssertionError("the full forward pass must not run")

    network = Network()
    result = rerank_mlx.answer_logits(
        network, network.model, False, "inputs", "rows", "last", "answers"
    )
    assert result.shape == (batch, 2)
    assert log == [
        ("backbone", "inputs"),
        ("slice_last", (batch, length, hidden)),
        ("lm_head", (batch, hidden)),
        ("take_answers", (batch, vocabulary)),
    ]


def test_mlx_calls_are_serialized_across_instances() -> None:
    active = 0
    peak = 0
    guard = threading.Lock()

    class SlowModel(FakeModel):
        def __call__(self, batch, token_ids, width):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.01)
            with guard:
                active -= 1
            return super().__call__(batch, token_ids, width)

    rerankers = [_reranker(SlowModel("x"), batch_size=1) for _ in range(2)]
    errors: list[BaseException] = []

    def run(reranker: QwenMLXReranker) -> None:
        try:
            for _ in range(3):
                reranker.score("q", ["a", "b", "c"])
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(reranker,)) for reranker in rerankers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert peak == 1


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError, MemoryError])
def test_scoring_errors_become_reranker_unavailable(
    monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    clears: list[bool] = []
    monkeypatch.setattr(rerank_mlx, "_clear_mlx_cache", lambda: clears.append(True))

    def failing(batch, token_ids, width):
        raise error("[metal] insufficient memory")

    reranker = QwenMLXReranker("example/qwen", loader=lambda name, bits: (failing, CharTokenizer()))
    with pytest.raises(RerankerUnavailable, match="insufficient memory"):
        reranker.score("q", ["a", "b"])
    assert clears


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError, MemoryError])
def test_load_errors_become_reranker_unavailable(
    monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    clears: list[bool] = []
    monkeypatch.setattr(rerank_mlx, "_clear_mlx_cache", lambda: clears.append(True))

    def loader(name: str, bits: int):
        raise error("cannot load weights")

    reranker = QwenMLXReranker("example/qwen", loader=loader)
    with pytest.raises(RerankerUnavailable, match="cannot load weights"):
        reranker.score("q", ["a", "b"])
    assert clears
    assert reranker._runtime is None


def test_factory_passes_and_keys_the_memory_limit(tmp_path) -> None:
    base = Settings(
        memory_root=tmp_path,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        reranker="qwen",
    )
    default = create_reranker(base)
    assert default.memory_limit_mb == 4096
    larger = create_reranker(replace(base, reranker_mlx_memory_limit_mb=8192))
    assert larger is not default
    assert larger.memory_limit_mb == 8192
    assert create_reranker(replace(base, reranker_mlx_memory_limit_mb=8192)) is larger
    assert resolve_reranker("qwen").memory_limit_mb == 4096


def test_model_spec_forwards_the_memory_limit(tmp_path) -> None:
    from ai_memory_mcp.model_host import host_fingerprint, model_spec

    base = Settings(
        memory_root=tmp_path,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        reranker="qwen",
    )
    spec = model_spec(base)
    assert spec["reranker_mlx_memory_limit_mb"] == 4096
    other = model_spec(replace(base, reranker_mlx_memory_limit_mb=2048))
    assert host_fingerprint(spec) != host_fingerprint(other)


def test_settings_read_the_mlx_memory_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_MEMORY_MLX_MEMORY_LIMIT_MB", raising=False)
    assert Settings.from_env().reranker_mlx_memory_limit_mb == 4096
    monkeypatch.setenv("AI_MEMORY_MLX_MEMORY_LIMIT_MB", "2048")
    assert Settings.from_env().reranker_mlx_memory_limit_mb == 2048
    for value in ("256", "70000"):
        monkeypatch.setenv("AI_MEMORY_MLX_MEMORY_LIMIT_MB", value)
        with pytest.raises(ValueError, match="AI_MEMORY_MLX_MEMORY_LIMIT_MB"):
            Settings.from_env()
