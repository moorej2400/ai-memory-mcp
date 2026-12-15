"""Optional second-stage reranking of the unified recall list.

The reranker sees the top ``depth`` items of the merged list of notes and raw
chat evidence and scores them jointly on one scale. Each backend returns a
relevance probability in (0, 1). The service uses the probability of the
first item for the answer status (see ``retrieval.rerank_answer_status``).
Items with an exact identifier or exact phrase reason stay on top in their
original order, because a text model cannot see frontmatter identifiers. The
model also scores these items, but the score does not move them. For a
question (see ``retrieval.is_exact_lookup``), the score of a pinned first
item decides the answer status.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

from .models import SearchHit
from .text import identifier_in

DEFAULT_RERANK_DEPTH = 20
DEFAULT_GTE_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
RERANKER_CHOICES = ("none", "gte", "qwen")
# The model truncates at max_length tokens. The character cap keeps the
# tokenizer input small; about four characters make one token.
DOCUMENT_MAX_CHARACTERS = 2000
MODEL_MAX_LENGTH = 512
_PIN_PREFIXES = ("exact identifier", "exact phrase")
# The first stage adds these hits from note metadata that a text model cannot
# see: a declared successor of a superseded note, and a linked note of a
# multi-hop bridge. Such a hit keeps its first-stage position in the window.
ANCHOR_REASONS: tuple[str, ...] = (
    "redirected from superseded note",
    "multi-hop graph bridge",
)


class RerankerUnavailable(RuntimeError):
    """The configured reranker backend cannot load or cannot score."""


class RerankerScoreError(RerankerUnavailable, ValueError):
    """The reranker returned a wrong number of scores or an invalid score.

    A valid score is a finite probability from 0 through 1. Recall treats
    this error as an unavailable reranker and keeps the first-stage order.
    """


def _checked_scores(values: Sequence[float], expected: int) -> list[float]:
    """Return the scores as floats, or raise RerankerScoreError.

    The count must be ``expected``. Each score must be a finite probability
    from 0 through 1. A NaN, an infinite value, or a value outside that
    range would give a wrong answer status, so recall must not use it.
    """
    scores = list(values)
    if len(scores) != expected:
        raise RerankerScoreError("The reranker returned a wrong number of scores.")
    checked: list[float] = []
    for value in scores:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise RerankerScoreError("The reranker returned a score that is not a number.") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise RerankerScoreError(
                "The reranker returned a score that is not a probability from 0 through 1."
            )
        checked.append(number)
    return checked


# Runtime errors of an in-process model: a PyTorch or MPS runtime error, a
# bad tensor value, a file error, or an allocation failure.
_MODEL_ERRORS = (RuntimeError, ValueError, OSError, MemoryError)


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return one relevance probability in (0, 1) for each document.

        Higher is better. The answer thresholds compare these values.
        """
        ...


class NullReranker:
    """Keep the first-stage order."""

    name = "none"

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [0.0 for _ in documents]


def sigmoid(value: float) -> float:
    """Return the logistic function of ``value`` without an overflow."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _applies_sigmoid(model: Any) -> bool:
    """Return True when the CrossEncoder output is already a probability.

    sentence-transformers applies a sigmoid to a model with one output label,
    unless the model configuration sets another activation.
    """
    activation = getattr(model, "activation_fn", None)
    if activation is None:
        activation = getattr(model, "default_activation_function", None)
    # A torch.nn.Sigmoid module, or the function torch.sigmoid.
    return (
        type(activation).__name__ == "Sigmoid"
        or getattr(activation, "__name__", None) == "sigmoid"
    )


class CrossEncoderReranker:
    """Score query and document pairs with a sentence-transformers CrossEncoder.

    The score is a probability in (0, 1). A model with one output label gives
    a logit. sentence-transformers maps it with a sigmoid. For a model
    configuration without that sigmoid, this class applies the sigmoid.
    """

    name = "gte"

    def __init__(
        self,
        model: str = DEFAULT_GTE_MODEL,
        *,
        max_length: int = MODEL_MAX_LENGTH,
        device: str | None = None,
    ) -> None:
        self.model_name = model or DEFAULT_GTE_MODEL
        self.max_length = max_length
        self.device = device
        self._model = None
        self._probability = True
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:  # pragma: no cover - optional extra
                    raise RerankerUnavailable(
                        "The gte reranker needs the optional rerank extra. "
                        "Install it with: pip install 'ai-memory-mcp[rerank]'"
                    ) from exc
                try:
                    model = CrossEncoder(
                        self.model_name,
                        max_length=self.max_length,
                        device=self.device,
                    )
                except RerankerUnavailable:
                    raise
                except _MODEL_ERRORS as exc:
                    raise RerankerUnavailable(
                        f"The gte reranker cannot load: {type(exc).__name__}: {exc}"
                    ) from exc
                self._probability = _applies_sigmoid(model)
                self._model = model
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._load()
        try:
            scores = [
                float(value)
                for value in model.predict(
                    [(query, document) for document in documents],
                    batch_size=32,
                    show_progress_bar=False,
                )
            ]
        except RerankerUnavailable:
            raise
        except _MODEL_ERRORS as exc:
            # A PyTorch or MPS runtime error must not fail recall. The caller
            # keeps the first-stage order.
            raise RerankerUnavailable(
                f"The gte reranker failed: {type(exc).__name__}: {exc}"
            ) from exc
        if self._probability:
            return scores
        return [sigmoid(value) for value in scores]


_CACHE: dict[tuple[str, ...], Reranker] = {}
_CACHE_LOCK = threading.Lock()
MODEL_HOST_CHOICES = ("auto", "off")


def _configured_name(settings: Any) -> tuple[str, str]:
    name = (getattr(settings, "reranker", "none") or "none").strip().casefold()
    model = (getattr(settings, "reranker_model", "") or "").strip()
    return name, model


def create_reranker(settings: Any, *, in_process: bool = False) -> Reranker:
    """Return the reranker for ``settings``. One instance per process.

    This function is the only place that selects a reranker backend. With
    ``model_host`` ``auto`` it returns a client of the shared model host. The
    model host calls it with ``in_process=True`` to construct the backend
    itself. The model host receives every ``reranker*`` setting, so a backend
    can read new ``reranker_*`` fields from ``settings``.
    """
    name, model = _configured_name(settings)
    if name == "none":
        return NullReranker()
    if name not in RERANKER_CHOICES:
        raise ValueError(
            f"AI_MEMORY_RERANKER must be one of {', '.join(RERANKER_CHOICES)}."
        )
    model_host = (getattr(settings, "model_host", "off") or "off").strip().casefold()
    if model_host not in MODEL_HOST_CHOICES:
        raise ValueError(
            f"AI_MEMORY_MODEL_HOST must be one of {', '.join(MODEL_HOST_CHOICES)}."
        )
    if not in_process and model_host == "auto":
        from .model_host import hosted_reranker

        return hosted_reranker(settings)
    key: tuple[str, ...] = (name, model)
    if name == "qwen":
        from .rerank_mlx import DEFAULT_MLX_MEMORY_LIMIT_MB

        memory_limit_mb = int(
            getattr(settings, "reranker_mlx_memory_limit_mb", DEFAULT_MLX_MEMORY_LIMIT_MB)
            or DEFAULT_MLX_MEMORY_LIMIT_MB
        )
        # A new limit makes a new instance, so that the limit applies.
        key = (name, model, str(memory_limit_mb))
    with _CACHE_LOCK:
        reranker = _CACHE.get(key)
        if reranker is None:
            # Backend selection. Add a new backend as one more branch here.
            if name == "gte":
                reranker = CrossEncoderReranker(model or DEFAULT_GTE_MODEL)
            elif name == "qwen":
                from .rerank_mlx import DEFAULT_QWEN_MODEL, QwenMLXReranker

                reranker = QwenMLXReranker(
                    model or DEFAULT_QWEN_MODEL, memory_limit_mb=memory_limit_mb
                )
            else:  # pragma: no cover - RERANKER_CHOICES guards this
                raise ValueError(f"No reranker backend for {name!r}.")
            _CACHE[key] = reranker
        return reranker


def resolve_reranker(name: str, model: str = "") -> Reranker:
    """Return the in-process reranker for a configuration name."""
    return create_reranker(
        SimpleNamespace(reranker=name, reranker_model=model),
        in_process=True,
    )


def is_pinned(hit: SearchHit) -> bool:
    return any(reason.startswith(_PIN_PREFIXES) for reason in hit.reasons)


def is_anchored(hit: SearchHit) -> bool:
    return any(reason in ANCHOR_REASONS for reason in hit.reasons)


def document_text(hit: SearchHit) -> str:
    """Return the text that the model scores for one item."""
    if hit.evidence_class == "distilled":
        parts = [hit.title, hit.heading, hit.text]
    else:
        author = f"{hit.author_name}: " if hit.author_name else ""
        parts = [f"{author}{hit.text}"]
    text = "\n".join(part.strip() for part in parts if part and part.strip())
    return text[:DOCUMENT_MAX_CHARACTERS]


def matched_identifiers(hit: SearchHit) -> list[str]:
    """Return the identifiers of the "exact identifier: ..." reason of a hit."""
    found: list[str] = []
    for reason in hit.reasons:
        if reason.startswith("exact identifier:"):
            found.extend(
                value.strip()
                for value in reason.split(":", 1)[1].split(",")
                if value.strip()
            )
    return found


def pinned_document_text(
    hit: SearchHit, to_text: Callable[[SearchHit], str] = document_text
) -> str:
    """Return the scored text of a pinned hit.

    A note can match an identifier only in its frontmatter, so the slice
    text does not show it. The text then has an "Identifiers:" line with
    each matched identifier that the text does not show, in the spelling of
    the query. The line comes right after the title line, so a model that
    cuts a long text at its token limit still reads it. Without a title
    line, the identifier line comes first.
    """
    text = to_text(hit)
    missing = [value for value in matched_identifiers(hit) if not identifier_in(value, text)]
    if not missing:
        return text
    line = f"Identifiers: {', '.join(missing)}"[:DOCUMENT_MAX_CHARACTERS]
    head, separator, rest = text.partition("\n")
    title = (hit.title or "").strip()
    if title and head.startswith(title):
        combined = f"{head}\n{line}" + (f"\n{rest}" if separator else "")
    else:
        combined = f"{line}\n{text}"
    return combined[:DOCUMENT_MAX_CHARACTERS]


@dataclass(slots=True)
class RerankOutcome:
    hits: list[SearchHit]
    applied: bool
    scored: int
    pinned: int
    latency_ms: float


def rerank_hits(
    query: str,
    hits: Sequence[SearchHit],
    reranker: Reranker,
    *,
    depth: int,
    limit: int,
    score_pinned: bool = True,
) -> RerankOutcome:
    """Reorder the top ``depth`` hits with ``reranker`` and cut to ``limit``.

    Pinned hits keep the lead in their original order. Anchored hits keep
    their first-stage position. The model scores pinned and anchored hits in
    place, so their scores do not change the order. The model scores the
    other hits in the window jointly and they fill the remaining positions.
    Hits after the window keep their order. A tie keeps the first-stage
    order.

    Each scored hit gets its score in ``signals["rerank"]``, also when only
    one hit is in the window. The answer status of the packet uses the score
    of the first hit. For a pinned hit, the scored text also holds each
    matched identifier that the text does not show, such as a frontmatter
    identifier (see ``pinned_document_text``).

    With ``score_pinned=False``, the pinned hits get no score and the
    separate call does not occur. The caller sets it when no pinned score
    can change the answer status: an exact lookup decides, or no threshold
    applies (see ``retrieval.exact_lookup_decides``). The order is the same.
    """
    items = list(hits)
    if isinstance(reranker, NullReranker) or not items or depth < 1:
        return RerankOutcome(items[:limit], False, 0, 0, 0.0)
    window = items[:depth]
    tail = items[depth:]
    pinned = [hit for hit in window if is_pinned(hit)]
    rest = [hit for hit in window if not is_pinned(hit)]
    anchors = {
        position: hit for position, hit in enumerate(rest) if is_anchored(hit)
    }
    free = [hit for hit in rest if not is_anchored(hit)]
    ordered = free + list(anchors.values())
    # A backend can define its own document text. The default suits gte.
    to_text = getattr(reranker, "document_text", None) or document_text
    started = time.perf_counter()
    scores: list[float] = []
    if ordered:
        scores = _checked_scores(
            reranker.score(query, [to_text(hit) for hit in ordered]), len(ordered)
        )
    if pinned and score_pinned:
        # A separate call: a batch of other shape can change the low bits
        # of a score, so the pinned hits do not change the other scores.
        scores.extend(
            _checked_scores(
                reranker.score(
                    query, [pinned_document_text(hit, to_text) for hit in pinned]
                ),
                len(pinned),
            )
        )
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    scored = ordered + (pinned if score_pinned else [])
    for hit, value in zip(scored, scores):
        hit.signals["rerank"] = float(value)
    free_scores = scores[: len(free)]
    order = sorted(range(len(free)), key=lambda index: (-free_scores[index], index))
    reordered = iter(free[index] for index in order)
    middle = [
        anchors[position] if position in anchors else next(reordered)
        for position in range(len(rest))
    ]
    ranked = pinned + middle + tail
    return RerankOutcome(ranked[:limit], True, len(scored), len(pinned), latency_ms)
