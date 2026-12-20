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
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

from .constants import (
    GTE_RERANKER_MODEL as DEFAULT_GTE_MODEL,
    RERANK_DOCUMENT_MAX_CHARS as DOCUMENT_MAX_CHARACTERS,
    RERANK_MODEL_MAX_TOKENS as MODEL_MAX_LENGTH,
    RERANK_PAIR_SPECIAL_TOKENS as PAIR_SPECIAL_TOKENS,
)
from .models import SearchHit
from .text import FTS_STOPWORDS, query_identifiers, tokenize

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

    @property
    def tokenizer(self) -> Any | None:
        """Return the model's tokenizer without loading model weights if cached."""
        if self._model is not None:
            return getattr(self._model, "tokenizer", None)
        return _cached_tokenizer(self.model_name)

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
_TOKENIZER_CACHE: dict[str, Any] = {}
_TOKENIZER_LOCK = threading.Lock()
MODEL_HOST_CHOICES = ("auto", "off")


def _cached_tokenizer(model_name: str, *, errors: list[str] | None = None) -> Any | None:
    """Load and cache the local Hugging Face tokenizer without loading weights."""
    target = (model_name or DEFAULT_GTE_MODEL).strip()
    with _TOKENIZER_LOCK:
        if target in _TOKENIZER_CACHE:
            return _TOKENIZER_CACHE[target]
    try:
        cached_path = _resolve_cached_model_path(target)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cached_path, local_files_only=True)
    except Exception as exc:
        if errors is not None:
            errors.append(f"tokenizer load fallback: {type(exc).__name__}: {exc}")
        return None
    with _TOKENIZER_LOCK:
        _TOKENIZER_CACHE[target] = tokenizer
    return tokenizer


def _reranker_tokenizer(
    reranker: Reranker,
    *,
    errors: list[str] | None = None,
) -> tuple[Any | None, int]:
    """Return ``(tokenizer, max_tokens)`` for ``reranker`` when available."""
    max_tokens = int(getattr(reranker, "max_length", MODEL_MAX_LENGTH) or MODEL_MAX_LENGTH)
    tokenizer = getattr(reranker, "tokenizer", None)
    if tokenizer is None:
        model_name = getattr(reranker, "model_name", None)
        if isinstance(model_name, str) and getattr(reranker, "name", "none") != "none":
            tokenizer = _cached_tokenizer(model_name, errors=errors)
    if tokenizer is not None and not getattr(tokenizer, "is_fast", True):
        if errors is not None:
            errors.append("tokenizer fallback: slow tokenizer without offset mapping")
        return None, max_tokens
    return tokenizer, max_tokens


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


def _format_occurred_at(value: str | None, *, body: str = "") -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    date_part = cleaned[:10]
    if date_part and re.search(rf"(?:^|\n){re.escape(date_part)}T\d{{2}}:\d{{2}}", body):
        return ""
    return f"{cleaned}\n"


def _best_match_position(body: str, query: str, cluster_radius: int) -> int | None:
    """Return the character offset of the strongest query match cluster in ``body``."""
    if not query or not query.strip():
        return None
    anchors: list[int] = []
    for identifier in query_identifiers(query):
        anchors.extend(m.start() for m in re.finditer(re.escape(identifier), body, re.IGNORECASE))
    content_tokens = [token for token in tokenize(query) if token not in FTS_STOPWORDS]
    query_terms = content_tokens or tokenize(query)
    seen_terms: set[str] = set()
    for term in query_terms:
        if term in seen_terms:
            continue
        seen_terms.add(term)
        matches = [m.start() for m in re.finditer(re.escape(term), body, re.IGNORECASE)]
        if not matches and len(term) >= 5:
            # Match inflectional variants (e.g. "releases" -> "release") in dense tables.
            stem = term[: max(4, len(term) - 2)]
            matches = [m.start() for m in re.finditer(re.escape(stem), body, re.IGNORECASE)]
        anchors.extend(matches)
    if not anchors:
        return None
    # Sliding-window cluster selection in O(A log A).
    anchors.sort()
    best_pos = anchors[0]
    best_score = -1
    left = 0
    right = 0
    n = len(anchors)
    for center_idx, pos in enumerate(anchors):
        while right < n and anchors[right] <= pos + cluster_radius:
            right += 1
        while left < center_idx and anchors[left] < pos - cluster_radius:
            left += 1
        window_weight = right - left
        if window_weight > best_score or (window_weight == best_score and pos > best_pos):
            best_score = window_weight
            best_pos = pos
    return best_pos


def _snap_window_start(body: str, start: int, end: int, anchor: int) -> int:
    """Advance a mid-text window start to the next newline before ``anchor``."""
    if start <= 0:
        return 0
    nl = body.find("\n", start, min(end, anchor))
    if nl != -1 and nl + 1 < anchor:
        return nl + 1
    return start


def _char_match_window(body: str, query: str, budget: int) -> str:
    """Return a character-bounded slice of ``body`` centered on the best query match."""
    if len(body) <= budget:
        return body
    best_pos = _best_match_position(body, query, budget // 2)
    if best_pos is None or best_pos < budget // 2:
        return body[:budget]
    start = max(0, best_pos - budget // 2)
    end = min(len(body), start + budget)
    start = max(0, end - budget)
    start = _snap_window_start(body, start, end, best_pos)
    return body[start:end]


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[int, list[tuple[int, int]]]:
    """Return ``(token_count, char_offsets)`` for ``text`` without truncation."""
    if not text:
        return 0, []
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = [
        (int(span[0]), int(span[1]))
        for span in encoded.get("offset_mapping", ())
        if span[1] > span[0]
    ]
    return len(encoded["input_ids"]), offsets


def _token_count(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    return len(encoded["input_ids"])


def _token_match_window(
    body: str,
    query: str,
    tokenizer: Any,
    token_budget: int,
) -> str:
    """Center a long ``body`` around the strongest query match using token offsets."""
    if token_budget <= 0 or not body:
        return ""
    count, offsets = _tokenize_with_offsets(tokenizer, body)
    if count <= token_budget:
        return body
    if not offsets:
        raise ValueError("tokenizer returned no offset_mapping for over-budget body")
    window_half_chars = max(1, int(len(body) * (token_budget / count) / 2))
    best_pos = _best_match_position(body, query, window_half_chars)
    if best_pos is None:
        return body
    anchor_tok = 0
    for index, (start_c, end_c) in enumerate(offsets):
        if end_c > best_pos:
            anchor_tok = index
            break
    else:
        anchor_tok = len(offsets) - 1
    tok_start = max(0, anchor_tok - token_budget // 2)
    tok_end = min(len(offsets), tok_start + token_budget)
    tok_start = max(0, tok_end - token_budget)
    char_start = offsets[tok_start][0]
    char_end = offsets[tok_end - 1][1]
    char_start = _snap_window_start(body, char_start, char_end, best_pos)
    return body[char_start:char_end]


def document_text(
    hit: SearchHit,
    *,
    query: str = "",
    tokenizer: Any | None = None,
    max_tokens: int = MODEL_MAX_LENGTH,
    neighbor_sections: Sequence[str] = (),
    errors: list[str] | None = None,
) -> str:
    """Return the text that the model scores for one item.

    When ``tokenizer`` is available, long matched bodies are centered around
    the query match using token offsets; neighbor sections are appended in note
    order and the CrossEncoder's own ``max_length`` truncation cuts the tail.
    """
    if hit.evidence_class == "distilled":
        header_parts = [part.strip() for part in (hit.title, hit.heading) if part and part.strip()]
        header = "\n".join(header_parts)
        body = (hit.text or "").strip()
        matched_slice: str | None = None
        if tokenizer is not None:
            try:
                query_tokens = _token_count(tokenizer, query) if query else 0
                header_tokens = _token_count(tokenizer, header + "\n") if header else 0
                body_budget = max(1, max_tokens - query_tokens - header_tokens - PAIR_SPECIAL_TOKENS)
                matched_slice = _token_match_window(body, query, tokenizer, body_budget).strip()
            except Exception as exc:
                if errors is not None:
                    errors.append(f"tokenizer window fallback: {type(exc).__name__}: {exc}")
        if matched_slice is None:
            header_len = len(header) + 1 if header else 0
            body_budget = max(1, DOCUMENT_MAX_CHARACTERS - header_len)
            matched_slice = _char_match_window(body, query, body_budget).strip()
        assembled = "\n".join(part for part in (header, matched_slice) if part)
        extra = [section.strip() for section in neighbor_sections if section and section.strip()]
        if extra:
            assembled = f"{assembled}\n\n" + "\n\n".join(extra) if assembled else "\n\n".join(extra)
        return assembled[:DOCUMENT_MAX_CHARACTERS] if tokenizer is None else assembled
    elif "\n" in hit.text:
        # Multi-line conversation/meeting excerpt already includes speakers and title.
        raw_body = hit.text.strip()
        prefix = _format_occurred_at(hit.occurred_at, body=raw_body)
        body = f"{prefix}{raw_body}"
    else:
        author = f"{hit.author_name}: " if hit.author_name else ""
        raw_body = f"{author}{hit.text.strip()}"
        prefix = _format_occurred_at(hit.occurred_at, body=raw_body)
        body = f"{prefix}{raw_body}"
    if tokenizer is not None:
        try:
            query_tokens = _token_count(tokenizer, query) if query else 0
            doc_budget = max(1, max_tokens - query_tokens - PAIR_SPECIAL_TOKENS)
            return _token_match_window(body, query, tokenizer, doc_budget)
        except Exception as exc:
            if errors is not None:
                errors.append(f"tokenizer window fallback: {type(exc).__name__}: {exc}")
    return _char_match_window(body, query, DOCUMENT_MAX_CHARACTERS)


@dataclass(slots=True)
class RerankOutcome:
    hits: list[SearchHit]
    applied: bool
    scored: int
    pinned: int
    latency_ms: float
    warnings: list[str] = field(default_factory=list)


def rerank_hits(
    query: str,
    hits: Sequence[SearchHit],
    reranker: Reranker,
    *,
    depth: int,
    limit: int,
    neighbor_sections_by_key: dict[tuple[str, str], list[str]] | None = None,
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
    distinct_pinned_notes = {
        hit.memory_id for hit in pinned if hit.evidence_class == "distilled"
    }
    rank_pinned = len(pinned) > 1 and (
        not _is_bare_lookup(query) or len(distinct_pinned_notes) > limit
    )
    started = time.perf_counter()
    to_score: list[SearchHit] = []
    if rank_pinned:
        to_score.extend(pinned)
    if len(free) > 1:
        to_score.extend(free)
    scored = len(to_score)
    warnings: list[str] = []
    if scored:
        tokenizer, max_tokens = _reranker_tokenizer(reranker, errors=warnings)
        section_map = neighbor_sections_by_key or {}
        documents = [
            document_text(
                hit,
                query=query,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
                neighbor_sections=section_map.get((hit.memory_id, hit.segment_id), ()),
                errors=warnings,
            )
            for hit in to_score
        ]
        scores = _checked_scores(
            reranker.score(query, documents), scored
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
    return RerankOutcome(
        ranked[:limit],
        bool(scored),
        scored,
        fixed_pinned,
        latency_ms,
        warnings=warnings,
    )
