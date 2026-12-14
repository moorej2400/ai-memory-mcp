"""Optional second-stage reranking of the unified recall list.

The reranker sees the top ``depth`` items of the merged list of notes and raw
chat evidence and scores them jointly on one scale. It only reorders: the
relevance gates and ``answer_status`` of the first stage stay unchanged.
Items with an exact identifier or exact phrase reason stay on top in their
original order, because a text model cannot see frontmatter identifiers.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .models import SearchHit

DEFAULT_RERANK_DEPTH = 20
DEFAULT_GTE_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
RERANKER_CHOICES = ("none", "gte")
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
    """The configured reranker backend cannot load."""


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return one relevance score for each document. Higher is better."""
        ...


class NullReranker:
    """Keep the first-stage order."""

    name = "none"

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [0.0 for _ in documents]


class CrossEncoderReranker:
    """Score query and document pairs with a sentence-transformers CrossEncoder."""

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
                self._model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                )
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._load()
        scores = model.predict(
            [(query, document) for document in documents],
            batch_size=32,
            show_progress_bar=False,
        )
        return [float(value) for value in scores]


_CACHE: dict[tuple[str, str], Reranker] = {}
_CACHE_LOCK = threading.Lock()


def resolve_reranker(name: str, model: str = "") -> Reranker:
    """Return the reranker for a configuration name. One instance per process."""
    key = ((name or "none").strip().casefold(), model.strip())
    if key[0] == "none":
        return NullReranker()
    if key[0] != "gte":
        raise ValueError(
            f"AI_MEMORY_RERANKER must be one of {', '.join(RERANKER_CHOICES)}."
        )
    with _CACHE_LOCK:
        reranker = _CACHE.get(key)
        if reranker is None:
            reranker = CrossEncoderReranker(key[1] or DEFAULT_GTE_MODEL)
            _CACHE[key] = reranker
        return reranker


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
) -> RerankOutcome:
    """Reorder the top ``depth`` hits with ``reranker`` and cut to ``limit``.

    Pinned hits keep the lead in their original order. Anchored hits keep
    their first-stage position. The model scores the other hits in the window
    jointly and they fill the remaining positions. Hits after the window keep
    their order. A tie keeps the first-stage order.
    """
    items = list(hits)
    if isinstance(reranker, NullReranker) or len(items) < 2 or depth < 2:
        return RerankOutcome(items[:limit], False, 0, 0, 0.0)
    window = items[:depth]
    tail = items[depth:]
    pinned = [hit for hit in window if is_pinned(hit)]
    rest = [hit for hit in window if not is_pinned(hit)]
    anchors = {
        position: hit for position, hit in enumerate(rest) if is_anchored(hit)
    }
    free = [hit for hit in rest if not is_anchored(hit)]
    if len(free) < 2:
        # Nothing to score, but pinned hits still take the lead.
        ranked = pinned + rest + tail
        return RerankOutcome(ranked[:limit], False, 0, len(pinned), 0.0)
    started = time.perf_counter()
    scores = reranker.score(query, [document_text(hit) for hit in free])
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    if len(scores) != len(free):
        raise ValueError("The reranker returned a wrong number of scores.")
    order = sorted(range(len(free)), key=lambda index: (-scores[index], index))
    for index in order:
        free[index].signals["rerank"] = float(scores[index])
    reordered = iter(free[index] for index in order)
    middle = [
        anchors[position] if position in anchors else next(reordered)
        for position in range(len(rest))
    ]
    ranked = pinned + middle + tail
    return RerankOutcome(ranked[:limit], True, len(free), len(pinned), latency_ms)
