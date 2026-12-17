"""Second-stage reranking of the unified recall list with the gte CrossEncoder.

The reranker sees the top ``depth`` items of the merged list of notes and raw
chat evidence and scores them jointly on one scale. The model returns a
relevance probability in (0, 1). Items with an exact identifier or exact
phrase reason stay on top in their original order, because a text model
cannot see frontmatter identifiers. The model does not score these items.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

from .constants import (
    GTE_RERANKER_MODEL as DEFAULT_GTE_MODEL,
    RERANK_DOCUMENT_MAX_CHARS as DOCUMENT_MAX_CHARACTERS,
    RERANK_MODEL_MAX_TOKENS as MODEL_MAX_LENGTH,
)
from .models import SearchHit
from .text import query_identifiers, tokenize

RERANKER_CHOICES = ("none", "gte")
_PIN_PREFIXES = ("exact identifier", "exact phrase")
_QUOTED_RE = re.compile(r'"[^"\r\n]*"|\u201c[^\u201d\r\n]*\u201d')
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
    range would give a wrong order, so recall must not use it.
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

        Higher is better.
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


def download_reranker_model(model: str = DEFAULT_GTE_MODEL) -> Path:
    """Download the gte reranker model into the local Hugging Face cache."""
    from huggingface_hub import snapshot_download

    target = (model or DEFAULT_GTE_MODEL).strip()
    local_path = Path(target)
    if local_path.is_dir():
        return local_path
    # Skip unused ONNX / quantized subdirectories so setup downloads only the
    # PyTorch weights and tokenizer files (~0.6 GB instead of multi-GB variants).
    return Path(
        snapshot_download(
            repo_id=target,
            ignore_patterns=["onnx/*", "*.onnx", "*.onnx_data"],
        )
    )


def _resolve_cached_model_path(model_name: str) -> str:
    """Resolve a local directory or cached Hugging Face snapshot without network.

    Uses ``try_to_load_from_cache`` for ``config.json`` so partial caches that
    omit unused ONNX subdirectories still load cleanly offline, while an
    uncached model fails immediately with no Hugging Face Hub attempt.
    """
    local_path = Path(model_name)
    if local_path.is_dir():
        return str(local_path)
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return model_name
    cached_config = try_to_load_from_cache(repo_id=model_name, filename="config.json")
    if not isinstance(cached_config, str):
        raise RerankerUnavailable(
            f"The gte reranker model {model_name!r} is not in the local cache. "
            "Run setup to download the models."
        )
    return str(Path(cached_config).parent)


def _selected_device_and_kwargs(device: str | None) -> tuple[str | None, dict[str, Any]]:
    """Pick float16 on MPS or CUDA and float32 on CPU."""
    try:
        import torch
    except ImportError:
        return device, {}
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dtype = torch.float16 if device.startswith(("mps", "cuda")) else torch.float32
    return device, {"dtype": dtype}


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
                cached_path = _resolve_cached_model_path(self.model_name)
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise RerankerUnavailable(
                        "The gte reranker needs sentence-transformers. "
                        "Run setup to install the dependencies and download the models."
                    ) from exc
                target_device, model_kwargs = _selected_device_and_kwargs(self.device)
                try:
                    model = CrossEncoder(
                        cached_path,
                        max_length=self.max_length,
                        device=target_device,
                        local_files_only=True,
                        model_kwargs=model_kwargs or None,
                    )
                except RerankerUnavailable:
                    raise
                except _MODEL_ERRORS as exc:
                    raise RerankerUnavailable(
                        f"The gte reranker cannot load: {type(exc).__name__}: {exc}. "
                        "Run setup to download the models."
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

    With ``model_host`` ``auto`` it returns a client of the shared model host.
    The model host calls it with ``in_process=True`` to construct the gte
    CrossEncoder itself.
    """
    name, model = _configured_name(settings)
    if name == "none":
        return NullReranker()
    if name not in RERANKER_CHOICES:
        raise ValueError(
            f"reranker must be one of {', '.join(RERANKER_CHOICES)}."
        )
    model_host = (getattr(settings, "model_host", "off") or "off").strip().casefold()
    if model_host not in MODEL_HOST_CHOICES:
        raise ValueError(
            f"model_host must be one of {', '.join(MODEL_HOST_CHOICES)}."
        )
    if not in_process and model_host == "auto":
        from .model_host import hosted_reranker

        return hosted_reranker(settings)
    key: tuple[str, ...] = (name, model)
    with _CACHE_LOCK:
        reranker = _CACHE.get(key)
        if reranker is None:
            reranker = CrossEncoderReranker(model or DEFAULT_GTE_MODEL)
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


def _is_bare_lookup(query: str) -> bool:
    """Return True when the query is only an identifier, a quoted phrase, or a short name."""
    cleaned = query.strip()
    if not cleaned:
        return True
    quoted = _QUOTED_RE.findall(cleaned)
    outside_quotes = _QUOTED_RE.sub(" ", cleaned)
    if quoted:
        return not tokenize(outside_quotes)
    ids = query_identifiers(outside_quotes)
    if not ids:
        return len(tokenize(outside_quotes)) <= 1
    id_tokens: set[str] = set()
    for identifier in ids:
        id_tokens.update(tokenize(identifier))
    extra_tokens = [token for token in tokenize(outside_quotes) if token not in id_tokens]
    return not extra_tokens


def _order_by_score(hits: list[SearchHit], scores: Sequence[float]) -> list[SearchHit]:
    return [hit for _, hit in sorted(zip(scores, hits), key=lambda pair: -pair[0])]


def document_text(hit: SearchHit) -> str:
    """Return the text that the model scores for one item."""
    if hit.evidence_class == "distilled":
        parts = [hit.title, hit.heading, hit.text]
    elif "\n" in hit.text:
        # Multi-line conversation/meeting excerpt already includes speakers and title.
        parts = [hit.text]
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

    Pinned hits stay ahead of unpinned hits. For a bare lookup, pinned hits
    keep their first-stage order. When the query has words beyond the
    identifier and more than one pinned hit matches, the model orders the
    pinned hits among themselves. Anchored hits keep their first-stage
    position. The model scores the remaining free hits jointly. Hits after the
    window keep their order. A tie keeps the first-stage order.
    """
    items = list(hits)
    if isinstance(reranker, NullReranker) or not items or depth < 1:
        return RerankOutcome(items[:limit], False, 0, 0, 0.0)
    window = items[:depth]
    tail = items[depth:]
    pinned = [hit for hit in window if is_pinned(hit)]
    rest = [hit for hit in window if not is_pinned(hit)]
    free = [hit for hit in rest if not is_anchored(hit)]
    rank_pinned = len(pinned) > 1 and not _is_bare_lookup(query)
    started = time.perf_counter()
    to_score: list[SearchHit] = []
    if rank_pinned:
        to_score.extend(pinned)
    if len(free) > 1:
        to_score.extend(free)
    scored = len(to_score)
    if scored:
        scores = _checked_scores(
            reranker.score(query, [document_text(hit) for hit in to_score]), scored
        )
        offset = 0
        if rank_pinned:
            pinned = _order_by_score(pinned, scores[: len(pinned)])
            offset = len(pinned)
        if len(free) > 1:
            free = _order_by_score(free, scores[offset:])
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    reordered = iter(free)
    middle = [hit if is_anchored(hit) else next(reordered) for hit in rest]
    ranked = pinned + middle + tail
    fixed_pinned = 0 if rank_pinned else len(pinned)
    return RerankOutcome(ranked[:limit], bool(scored), scored, fixed_pinned, latency_ms)
