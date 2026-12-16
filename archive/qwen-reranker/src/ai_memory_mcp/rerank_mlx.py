"""Optional Qwen3-Reranker backend on Apple MLX.

Qwen3-Reranker is a causal language model. It reads a query and a document in
a fixed chat prompt and predicts the next token. The relevance score is the
probability of the token ``yes`` against the token ``no`` at the last prompt
position. The prompt format follows the official model card.

The backend needs the optional ``rerank-mlx`` extra and an Apple Silicon Mac.
The import of ``mlx`` and ``mlx_lm`` happens on the first score call.
"""

from __future__ import annotations

import functools
import math
import platform
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from .models import SearchHit
from .rerank import DOCUMENT_MAX_CHARACTERS, RerankerUnavailable

DEFAULT_QWEN_MODEL = "Qwen/Qwen3-Reranker-0.6B"
# Weight precision for the default model. 0 keeps the published bf16 weights.
# A model that is already quantized on disk is never quantized again.
DEFAULT_QUANTIZE_BITS = 0
QUANTIZE_GROUP_SIZE = 64
QWEN_MAX_LENGTH = 512
QWEN_BATCH_SIZE = 8
# Metal memory safety. MLX keeps freed buffers in a cache for reuse, but only
# a buffer of the same size is reused. A different padded width for each
# batch therefore grows the cache without a bound. Widths are rounded up to a
# few fixed buckets, the tokens in one batch have a fixed budget, and the
# process has explicit memory, cache, and wired limits.
DEFAULT_MLX_MEMORY_LIMIT_MB = 4096
MLX_MEMORY_LIMIT_MIN_MB = 512
MLX_MEMORY_LIMIT_MAX_MB = 65536
MLX_CACHE_LIMIT_MAX_BYTES = 256 * 1024 * 1024
MLX_WIRED_FRACTION = 0.75
WIDTH_BUCKET = 64
BATCH_TOKEN_BUDGET = 4096
# Release the buffer cache after this many batches of one request too.
CLEAR_CACHE_EVERY_BATCHES = 4
# All MLX work in a process goes through this lock: model load, tokenization,
# and the forward passes. Concurrent Metal command buffers from several recall
# threads must not run at the same time.
_MLX_LOCK = threading.RLock()
_MLX_ERRORS = (RuntimeError, ValueError, OSError, MemoryError)

SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
PROMPT_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = (
    "Given a question about a team's notes and chat messages, "
    "judge whether the passage answers it"
)
YES_TOKEN = "yes"
NO_TOKEN = "no"


def qwen_document_text(hit: SearchHit) -> str:
    """Return the text that Qwen scores for one item.

    A short source label tells the language model whether the text is a
    note section or a chat message.
    """
    if hit.evidence_class == "distilled":
        head = " — ".join(part.strip() for part in (hit.title, hit.heading) if part and part.strip())
        text = f"{head}\n{hit.text.strip()}" if head else hit.text.strip()
    else:
        author = f"{hit.author_name}: " if hit.author_name else ""
        text = f"chat message — {author}{hit.text.strip()}"
    return text[:DOCUMENT_MAX_CHARACTERS]


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


class PairLogits(Protocol):
    def __call__(
        self, batch: Sequence[Sequence[int]], token_ids: tuple[int, int], width: int
    ) -> list[tuple[float, float]]:
        """Return the (no, yes) logits at the last position of each sequence.

        ``width`` is the padded width of the batch. It is at least the length
        of the longest sequence.
        """
        ...


Loader = Callable[[str, int], tuple[PairLogits, Tokenizer]]


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def format_pair(query: str, document: str, instruction: str = DEFAULT_INSTRUCTION) -> str:
    """Return the user turn of the official Qwen3-Reranker prompt."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


def yes_probability(no_logit: float, yes_logit: float) -> float:
    """Return softmax([no, yes])[1]. This is the sigmoid of yes minus no."""
    margin = yes_logit - no_logit
    if margin >= 0:
        return 1.0 / (1.0 + math.exp(-margin))
    exp_margin = math.exp(margin)
    return exp_margin / (1.0 + exp_margin)


def bucket_width(length: int) -> int:
    """Return the padded width for a batch whose longest sequence is ``length``.

    The width is ``length`` rounded up to a multiple of WIDTH_BUCKET, and at
    least one bucket. Sequences are cut to max_length (512), so the widths are
    64, 128, ... 512. A small set of widths lets MLX reuse its cached Metal
    buffers.
    """
    return max(WIDTH_BUCKET, -(-length // WIDTH_BUCKET) * WIDTH_BUCKET)


def plan_batches(
    lengths: Sequence[int],
    *,
    batch_size: int = QWEN_BATCH_SIZE,
    token_budget: int = BATCH_TOKEN_BUDGET,
) -> list[tuple[list[int], int]]:
    """Group sequence indexes into batches. Return (indexes, padded width).

    Sequences are sorted by length. A batch has at most ``batch_size``
    sequences, and its size times its bucketed width is at most
    ``token_budget``. A single sequence always makes a batch.
    """
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batches: list[tuple[list[int], int]] = []
    chunk: list[int] = []
    width = 0
    for index in order:
        candidate = bucket_width(lengths[index])
        if chunk and (
            len(chunk) >= batch_size or (len(chunk) + 1) * candidate > token_budget
        ):
            batches.append((chunk, width))
            chunk = []
        chunk.append(index)
        width = candidate
    if chunk:
        batches.append((chunk, width))
    return batches


def mlx_limits(limit_mb: int, device_info: dict[str, Any] | None) -> dict[str, int]:
    """Return the MLX memory, cache, and wired limits in bytes."""
    limit_bytes = int(limit_mb) * 1024 * 1024
    wired = limit_bytes
    recommended = (device_info or {}).get("max_recommended_working_set_size")
    if isinstance(recommended, (int, float)) and recommended > 0:
        wired = min(limit_bytes, int(recommended * MLX_WIRED_FRACTION))
    return {
        "memory_limit": limit_bytes,
        "cache_limit": min(MLX_CACHE_LIMIT_MAX_BYTES, limit_bytes // 4),
        "wired_limit": wired,
    }


def apply_mlx_limits(mx: Any, limit_mb: int) -> dict[str, int]:
    """Set the process MLX limits. Skip an API that this MLX does not have.

    Return the limits that were applied.
    """
    device_info = None
    if hasattr(mx, "device_info"):
        device_info = mx.device_info()
    limits = mlx_limits(limit_mb, device_info)
    applied: dict[str, int] = {}
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(limits["memory_limit"])
        applied["memory_limit"] = limits["memory_limit"]
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(limits["cache_limit"])
        applied["cache_limit"] = limits["cache_limit"]
    if hasattr(mx, "set_wired_limit"):
        try:
            mx.set_wired_limit(limits["wired_limit"])
        except (RuntimeError, ValueError):
            # The wired limit is an optimization. An older macOS rejects it.
            pass
        else:
            applied["wired_limit"] = limits["wired_limit"]
    return applied


def _clear_mlx_cache() -> None:
    """Release the MLX buffer cache, if MLX is loaded in this process."""
    mx = sys.modules.get("mlx.core")
    clear_cache = getattr(mx, "clear_cache", None) if mx is not None else None
    if clear_cache is not None:
        try:
            clear_cache()
        except RuntimeError:  # pragma: no cover - best effort
            pass


def answer_logits(
    network: Any,
    backbone: Any,
    tied_head: bool,
    inputs: Any,
    rows: Any,
    last: Any,
    answer_ids: Any,
) -> Any:
    """Return the (no, yes) logits at the last position, with shape (B, 2).

    The full vocabulary head is applied to the last positions only. A (B, L,
    vocabulary) logits tensor needs gigabytes of Metal memory.
    """
    if backbone is None:
        # No separate backbone. Only the full forward pass is possible.
        logits = network(inputs)[rows, last]
        return logits[:, answer_ids]
    hidden = backbone(inputs)[rows, last]
    if tied_head:
        # The output head shares the embedding matrix. Only the rows of the
        # two answer tokens are necessary, not the full vocabulary.
        return hidden @ backbone.embed_tokens(answer_ids).T
    return network.lm_head(hidden)[:, answer_ids]


def _single_token_id(tokenizer: Any, token: str) -> int:
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1:
        raise RerankerUnavailable(
            f"The reranker tokenizer does not encode {token!r} as one token."
        )
    return int(ids[0])


def _load_mlx(
    model: str,
    quantize_bits: int,
    *,
    memory_limit_mb: int = DEFAULT_MLX_MEMORY_LIMIT_MB,
) -> tuple[PairLogits, Tokenizer]:
    """Load a Qwen3-Reranker with mlx_lm and return its scoring function."""
    if not is_apple_silicon():
        raise RerankerUnavailable(
            "The qwen reranker needs MLX on an Apple Silicon Mac. "
            "Use AI_MEMORY_RERANKER=gte on other platforms."
        )
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load
    except ImportError as exc:
        raise RerankerUnavailable(
            "The qwen reranker needs the optional rerank-mlx extra. "
            "Install it with: pip install 'ai-memory-mcp[rerank-mlx]'"
        ) from exc
    # Set the limits before the first allocation.
    apply_mlx_limits(mx, memory_limit_mb)
    network, tokenizer = load(model)[:2]
    quantized = any(
        isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        for _, module in network.named_modules()
    )
    if quantize_bits and not quantized:
        nn.quantize(network, group_size=QUANTIZE_GROUP_SIZE, bits=quantize_bits)
    network.eval()
    # Materialize the final weights now, so that the first recall does not
    # pay for the quantization and the full-precision copy is released.
    mx.eval(network.parameters())
    _clear_mlx_cache()
    backbone = getattr(network, "model", None)
    if backbone is not None and not callable(backbone):
        backbone = None
    has_lm_head = hasattr(network, "lm_head")
    tied_head = (
        backbone is not None and hasattr(backbone, "embed_tokens") and not has_lm_head
    )
    if backbone is not None and not tied_head and not has_lm_head:
        backbone = None

    def pair_logits(
        batch: Sequence[Sequence[int]], token_ids: tuple[int, int], width: int
    ) -> list[tuple[float, float]]:
        width = max(width, max(len(ids) for ids in batch))
        # Right padding is safe in a causal model. A pad token comes after the
        # last real token, so it cannot change that position.
        inputs = mx.array([list(ids) + [0] * (width - len(ids)) for ids in batch])
        last = mx.array([len(ids) - 1 for ids in batch])
        rows = mx.arange(len(batch))
        pair = answer_logits(
            network, backbone, tied_head, inputs, rows, last, mx.array(list(token_ids))
        )
        values = pair.astype(mx.float32).tolist()
        return [(float(no), float(yes)) for no, yes in values]

    return pair_logits, tokenizer


class QwenMLXReranker:
    """Score query and document pairs with Qwen3-Reranker on MLX."""

    name = "qwen"

    def __init__(
        self,
        model: str = DEFAULT_QWEN_MODEL,
        *,
        quantize_bits: int = DEFAULT_QUANTIZE_BITS,
        max_length: int = QWEN_MAX_LENGTH,
        batch_size: int = QWEN_BATCH_SIZE,
        token_budget: int = BATCH_TOKEN_BUDGET,
        memory_limit_mb: int = DEFAULT_MLX_MEMORY_LIMIT_MB,
        instruction: str = DEFAULT_INSTRUCTION,
        loader: Loader | None = None,
    ) -> None:
        self.model_name = model or DEFAULT_QWEN_MODEL
        self.quantize_bits = quantize_bits
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self.token_budget = max(1, token_budget)
        self.memory_limit_mb = int(memory_limit_mb)
        self.instruction = instruction
        self._loader = loader or functools.partial(
            _load_mlx, memory_limit_mb=self.memory_limit_mb
        )
        self._runtime: tuple[PairLogits, Tokenizer, list[int], list[int], tuple[int, int]] | None = None

    def _load(self):
        with _MLX_LOCK:
            if self._runtime is None:
                try:
                    pair_logits, tokenizer = self._loader(self.model_name, self.quantize_bits)
                except RerankerUnavailable:
                    _clear_mlx_cache()
                    raise
                except _MLX_ERRORS as exc:
                    _clear_mlx_cache()
                    raise RerankerUnavailable(
                        f"The qwen reranker cannot load: {type(exc).__name__}: {exc}"
                    ) from exc
                prefix = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
                suffix = tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
                if len(prefix) + len(suffix) >= self.max_length:
                    raise RerankerUnavailable("The reranker max length is too small.")
                token_ids = (
                    _single_token_id(tokenizer, NO_TOKEN),
                    _single_token_id(tokenizer, YES_TOKEN),
                )
                self._runtime = (pair_logits, tokenizer, prefix, suffix, token_ids)
            return self._runtime

    document_text = staticmethod(qwen_document_text)

    def encode(self, query: str, documents: Sequence[str]) -> list[list[int]]:
        """Return the prompt token ids for each document, cut to max_length."""
        with _MLX_LOCK:
            _, tokenizer, prefix, suffix, _ = self._load()
            budget = self.max_length - len(prefix) - len(suffix)
            sequences = []
            for document in documents:
                body = tokenizer.encode(
                    format_pair(query, document[:DOCUMENT_MAX_CHARACTERS], self.instruction),
                    add_special_tokens=False,
                )
                sequences.append(prefix + body[:budget] + suffix)
            return sequences

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        with _MLX_LOCK:
            try:
                return self._score_locked(query, documents)
            except RerankerUnavailable:
                raise
            except _MLX_ERRORS as exc:
                # A Metal allocation failure or another runtime error must
                # not fail recall. The caller keeps the first-stage order.
                raise RerankerUnavailable(
                    f"The qwen reranker failed: {type(exc).__name__}: {exc}"
                ) from exc
            finally:
                _clear_mlx_cache()

    def _score_locked(self, query: str, documents: list[str]) -> list[float]:
        pair_logits, _, _, _, token_ids = self._load()
        sequences = self.encode(query, documents)
        batches = plan_batches(
            [len(ids) for ids in sequences],
            batch_size=self.batch_size,
            token_budget=self.token_budget,
        )
        scores = [0.0] * len(sequences)
        for number, (chunk, width) in enumerate(batches, start=1):
            logits = pair_logits([sequences[index] for index in chunk], token_ids, width)
            if len(logits) != len(chunk):
                raise ValueError("The reranker returned a wrong number of logits.")
            for index, (no_logit, yes_logit) in zip(chunk, logits):
                scores[index] = yes_probability(no_logit, yes_logit)
            if number % CLEAR_CACHE_EVERY_BATCHES == 0:
                _clear_mlx_cache()
        return scores
