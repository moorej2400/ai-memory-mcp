from __future__ import annotations

import bisect
import copy
import functools
import json
import math
import re
import sqlite3
import time
from collections import OrderedDict, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from .artifacts.models import ArtifactSearchHit

from .config import Settings
from .embedding import EmbeddingProvider, EmbeddingUnavailable, resolve_provider
from .feedback import (
    BODY_HASH_PREFIX,
    FeedbackRollup,
    compute_feedback_adjustment,
    load_feedback_rollups,
    note_body_hash,
)
from .memory_graph import MemoryGraph
from .generation import current_graph_path
from .index import MemoryIndex, scope_sql
from .models import EvidencePacket, ScopeFilter, SearchHit
from .query_log import query_stage
from .rerank import DEFAULT_GTE_MODEL, is_pinned
from .rerank_mlx import DEFAULT_QWEN_MODEL
from .slices import LEGACY_PREFACE_ANCHOR, PREFACE_SLICE_ANCHOR, slugify_heading
from .text import (
    compound_subtokens,
    cosine_sparse,
    fts_expressions,
    identifier_in,
    identifier_pattern,
    phrase_in,
    query_identifiers,
    query_windows,
    tokenize,
)

RAW_LEAD_MIN_COVERAGE = 0.5
FUSION_WEIGHTS = {"lexical": 1.0, "semantic": 1.0, "graph": 0.04}
HASHED_SEMANTIC_WEIGHT = 0.5
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "do",
    "does",
    "for",
    "how",
    "in",
    "is",
    "of",
    "on",
    "the",
    "to",
    "what",
    "when",
    "which",
    "why",
    "with",
}


# Answer score without a reranker:
#   S = idf_coverage + ANSWER_TITLE_WEIGHT * title_idf_coverage
#       + ANSWER_MARGIN_WEIGHT * max(0, margin)
# A packet is answered when S > ANSWER_SCORE_THRESHOLD. Cross-validation on
# the dev split did not find better weights, so the weights stay at the
# planned values.
ANSWER_TITLE_WEIGHT = 0.5
ANSWER_MARGIN_WEIGHT = 1.0
# Scoped union answer rule (see is_narrow_scope and scoped_union_parts). In
# a narrow scope, the first two or three distinct notes can answer together.
# Without a reranker, the union score has the same form and the same weights
# as the single-note score. With a reranker, the union score combines the
# log-odds of the counted notes (RERANK_UNION_COMBINATION). A packet answers
# when the single-note score or the union score is more than the threshold,
# so one threshold applies to the larger of the two scores. The union
# changes only the answer status, never the order.
SCOPED_UNION_MAX_NOTES = 3
# Union combination with a reranker, for each backend. "max" is the highest
# log-odds of a counted note. "noisy_or" is the log-odds of the probability
# that at least one counted note answers. gte gives related notes that do
# not answer high logits (about 1.5 to 3.0), so noisy-OR adds them up and
# raises the threshold; gte uses "max". Qwen gives such notes logits near 0
# or below, so noisy-OR stays bounded; Qwen uses "noisy_or". Another backend
# uses UNION_COMBINATION_DEFAULT. Dev cross-validation on the scoped cases
# compared "max", "noisy_or", and "sum" (see benchmarks/eval/README.md).
RERANK_UNION_COMBINATION: dict[str, str] = {"gte": "max", "qwen": "noisy_or"}
UNION_COMBINATION_DEFAULT = "max"
# A log-odds value of a union note is clamped to this range, so a reranker
# probability of exactly 0 or 1 gives a finite value that JSON can hold.
UNION_LOG_ODDS_LIMIT = 50.0
# Question words. A query with one of these words or with a question mark is
# a question, not a lookup (see is_exact_lookup). Only a lookup that an exact
# identifier or an exact phrase matches answers without the answer score. A
# question with an exact match keeps its first position, but the answer score
# or the reranker score then decides its status. The words are the question
# words of _COVERAGE_STOPWORDS.
QUESTION_WORDS = frozenset(
    {"how", "what", "when", "where", "which", "who", "whom", "whose", "why"}
)

# Calibration rule for every answer threshold (decided 2026-12-14, applied
# to eval contract v5, recalibrated 2026-12-15 after the lookup rule and the
# union fixes): the split-conformal threshold tau = S_(k), the k-th smallest
# answer score of the n = 220 dev no-answer cases (200 no_answer and 20
# scoped_no_answer, benchmarks/eval/cases.json), hashed provider. k is the
# smallest k for which, under exchangeability of all no-answer cases, the
# chance that the 50 holdout no-answer cases have three or more false
# answers (accuracy below 0.95) is at most 10%. That chance is
# Beta-Binomial: the false-answer count is BetaBinomial(50, n - k + 1, k).
# k = 217 gives 7.9%; k = 216 gives 12.1%.
#
# Stratified check: the holdout has 40 no_answer and 10 scoped_no_answer
# cases (20% scoped, against 9% on dev). With exchangeability only inside
# each stratum, stratum s has k_s = the dev cases of s with a score <= tau
# and a holdout false-answer count BetaBinomial(m_s, n_s - k_s + 1, k_s);
# the calculation adds the two counts as if they were independent. The same
# threshold serves both strata, so this is an approximation, and the
# stratified risk is an estimate, not a bound. When it is more
# than 20%, the rule uses the smallest larger k that brings it to 20% or
# less. At k = 217 the stratified risk is 15.3% (none), 15.3% (gte), and
# 7.9% (qwen), so the rule keeps k = 217 for each configuration.
#
# The score of a case is the larger of the single-note score and the union
# score. A no-answer case that an exact lookup decides counts as +inf, and
# a case that the identifier veto or the secret request rule (see
# text.is_secret_request) decides counts as -inf. With the lookup
# rule (see is_exact_lookup), no dev no-answer case is +inf in any
# configuration; 54 (none), 35 (gte), and 34 (qwen) are -inf. A packet is
# answered when its score is more than tau. The stored value is S_(k)
# rounded up to four decimals; no dev score is between S_(k) and the stored
# value. Recalibrate when the score, the cases, the ranking, or the model
# changes. Contract: eval contract v5, rerank depth 20, default models.
#
# Without a reranker, S_(217) = 1.109826. Out-of-fold dev results (LOO;
# 5-fold x5, folds stratified by kind and category): no-answer 0.982; 0.983,
# answered rate 0.250; 0.248, answered precision 1.00; 1.00,
# scoped_multi_note answered 0.15; 0.15.
ANSWER_SCORE_THRESHOLD = 1.1099
# Answer thresholds with a second-stage reranker. The answer score is the
# log-odds of the reranker probability of the first result: the gte logit, or
# the Qwen3-Reranker "yes" logit minus the "no" logit. Log-odds do not
# compress the sharp Qwen probabilities near 1. Same rule as above, on the
# larger of the top-1 log-odds and the union log-odds of the dev no-answer
# cases:
# - gte (union "max"): S_(217) = 3.349460 (p = 0.9661). LOO: no-answer
#   0.982, answered 0.292, precision 1.00. 5-fold x5: 0.985, 0.293, 1.00.
# - qwen (union "noisy_or"): S_(217) = 7.0625 (p = 0.9991). The bf16 logits
#   give coarse scores, so ties occur: four dev no-answer cases have
#   7.0625. The stored value is one step of the fourth decimal above, so a
#   tie does not answer. LOO: no-answer 0.995, answered 0.358, precision
#   1.00. 5-fold x5: 0.994, 0.358, 1.00.
RERANK_ANSWER_THRESHOLDS: dict[str, float] = {
    "gte": 3.3495,
    "qwen": 7.0626,
}
# The thresholds apply only to the model that they were calibrated for. With
# another AI_MEMORY_RERANKER_MODEL, the first-stage answer status applies,
# unless AI_MEMORY_RERANK_ANSWER_THRESHOLD gives a threshold.
CALIBRATED_RERANKER_MODELS: dict[str, str] = {
    "gte": DEFAULT_GTE_MODEL,
    "qwen": DEFAULT_QWEN_MODEL,
}
NOTE_TEXT_CACHE_SIZE = 512
DOCUMENT_FREQUENCY_BATCH = 50
DOCUMENT_FREQUENCY_MAX_WORDS = 64
DOCUMENT_FREQUENCY_CACHE_SIZE = 50_000

SEMANTIC_COVERAGE_MIN = 0.20
SEMANTIC_MARGIN_MIN = 0.35
SCOPED_DISTRIBUTED_COVERAGE_MIN = 0.50
MAX_SLICES_PER_DOC = 3
MAX_FUSION_SLICES_PER_DOC = 16
FRESHNESS_CAP = 0.025
FRESHNESS_HALF_LIFE_DAYS = 180.0
REVIEW_OVERDUE_PENALTY = 0.03
RAW_FRESHNESS_CAP = 0.03
RAW_CHAT_HALF_LIFE_DAYS = 30.0
RAW_MEETING_HALF_LIFE_DAYS = 90.0
MIXED_RRF_K = 60
_BOT_QUERY_RE = re.compile(
    r"\b(?:bots?|ai-memory(?:-bot)?)\b",
    re.IGNORECASE,
)
_SELF_ECHO_TEXT_PREFIX = "[ai-memory-bot]"
SHORT_BURST_MIN_CHARACTERS = 30
_INFORMATIVE_SHORT_RE = re.compile(
    r"https?://|www\.|\d"
    # Identifier-like tokens: snake_case, kebab-case, dotted.names, paths,
    # and camelCase.
    r"|\b\w+[_.:/]\w+"
    r"|\b[A-Za-z]+-[A-Za-z0-9]+"
    r"|\b[a-z]+[A-Z]\w*"
)
_RAW_TRIGGER_TERMS = frozenset(
    {
        "said",
        "told",
        "chat",
        "meeting",
        "call",
        "transcript",
        "yesterday",
        "today",
        "now",
        "recent",
        "recently",
        "message",
        "messages",
        "spoke",
        "mentioned",
        "discussed",
        "asked",
    }
)
# These phrases name a technology or a document, not a conversation, so they
# do not show that the query asks for raw messages.
_MESSAGE_TECH_TERM_RE = re.compile(
    r"\bmessag(?:e|es|ing)[\s-]+(?:queues?|brokers?|bus(?:es)?|bodies|body|"
    r"formats?|schemas?|ids?|payloads?|handlers?|types?|sizes?|topics?)\b"
    r"|\b(?:push|error|commit|log|status|warning|alert|kafka|sqs|sns|pub/?sub|"
    r"queue|event|system|notification|webhook|protocol|grpc|protobuf|api|"
    r"validation|debug|exception|exit)[\s-]+messages?\b"
    r"|\b(?:api|rpc|grpc|http|https|function|method|system|service|network|"
    r"remote|sdk|backend|server|client)[\s-]+calls?\b"
    r"|\bcall[\s-]?(?:backs?|sites?|stacks?|graphs?|chains?)\b"
    r"|\bmeeting[\s-]+(?:notes?|minutes|templates?|rooms?)\b"
    r"|\b(?:recent|recently)[\s-]+(?:decisions?|notes?|documents?|docs|runbooks?|"
    r"postmortems?|changelogs?|releases?|incidents?|adrs?)\b",
    re.IGNORECASE,
)
# Contraction fragments and question words carry no topic.
_COVERAGE_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "an", "and", "any", "are", "as", "at",
        "be", "been", "but", "by", "can", "could", "d", "did", "didn", "do",
        "does", "doesn", "don", "for", "from", "get", "had", "has", "have",
        "how", "i", "if", "in", "into", "is", "isn", "it", "its", "ll", "m",
        "me", "my", "no", "not", "of", "on", "or", "our", "out", "re", "s",
        "should", "so", "t", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "to", "up", "us", "ve", "was", "wasn", "we",
        "were", "what", "when", "where", "which", "who", "whom", "whose", "why",
        "will", "with", "would", "you", "your",
    }
)
# A union note counts only for a new query term that is not in this set.
_UNION_STOPWORDS = frozenset(STOPWORDS | _COVERAGE_STOPWORDS | QUESTION_WORDS)
_DATE_TRIGGER_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

RAW_ARTIFACT_WARNING = (
    "Raw artifact evidence is a lead. Verify the source context or distill it "
    "before use as durable memory."
)


_QUOTED_SPAN_RE = re.compile(r'"[^"\r\n]*"|\u201c[^\u201d\r\n]*\u201d')


def _quoted_phrases(query: str) -> list[str]:
    spans = (span[1:-1].strip() for span in _QUOTED_SPAN_RE.findall(query))
    return [span for span in spans if span]


def _holds_phrase(phrase: str, texts: Iterable[str]) -> bool:
    return any(phrase_in(phrase.casefold(), text.casefold()) for text in texts)


def _matching_identifiers(query: str, texts: Iterable[str], identifiers: list[str]) -> list[str]:
    """Return the identifiers that count as an exact match of one of ``texts``.

    ``identifiers`` are those outside quotes. They count only when a text
    holds each quoted phrase of the query.
    """
    if not all(_holds_phrase(phrase, texts) for phrase in _quoted_phrases(query)):
        return []
    return [item for item in identifiers if any(identifier_in(item, text) for text in texts)]


# Raw chat is full of slash and hyphen words such as CI/CD, UTF-8, read/write,
# a/b, and tier-1. In raw evidence, only ticket, PR, and build identifiers and
# file paths count as exact identifiers.
_RAW_TICKET_RE = re.compile(r"(?<![\w/.-])[A-Z][A-Z0-9]{1,12}-\d{2,}(?![\w/-]|\.\w)")
_RAW_PR_RE = re.compile(r"(?<![\w/.-])PR(?:\s*#\s*|\s+)\d+(?![\w-]|\.\w)", re.IGNORECASE)
_RAW_PATH_RE = re.compile(
    r"(?<![\w/.-])(?:[\w.-]+/)+[\w-]+\.[A-Za-z][A-Za-z0-9]{0,7}(?![\w/-]|\.\w)"
)
# Standard names with a version number look like tickets: UTF-8, SHA-256.
_RAW_STANDARD_PREFIXES = frozenset(
    {"AES", "CP", "CRC", "ECDSA", "ED", "HTTP", "IEC", "ISO", "MD", "RSA",
     "SHA", "SSL", "TLS", "UTF"}
)


def raw_query_identifiers(query: str) -> list[str]:
    """Return the query identifiers that count as exact matches in raw text."""
    found = [
        match.group(0)
        for match in _RAW_TICKET_RE.finditer(query)
        if match.group(0).split("-", 1)[0] not in _RAW_STANDARD_PREFIXES
    ]
    found.extend(match.group(0) for match in _RAW_PR_RE.finditer(query))
    found.extend(match.group(0) for match in _RAW_PATH_RE.finditer(query))
    return list(dict.fromkeys(found))


def _raw_exact_reason(query: str, hit: ArtifactSearchHit) -> str | None:
    candidate = query.strip().strip('"').casefold()
    identifiers = {
        hit.external_id.casefold(),
        hit.artifact_id.casefold(),
        hit.artifact_uri.casefold(),
    }
    if candidate and (
        candidate in identifiers
        or candidate == hit.matched_identity.casefold()
    ):
        return "exact identifier"
    text = f"{hit.title}\n{hit.text}"
    searchable = text.casefold()
    # A ticket, build, PR, or path identifier from the query that appears as a
    # whole token in the message is an exact match. Inside quotes, the complete
    # phrase must match instead.
    if _matching_identifiers(query, [text], raw_query_identifiers(_QUOTED_SPAN_RE.sub(" ", query))):
        return "exact identifier"
    if any(phrase_in(phrase.casefold(), searchable) for phrase in _quoted_phrases(query)):
        return "exact phrase"
    return None


def _is_bot_self_echo(
    hit: SearchHit | ArtifactSearchHit,
    query: str,
    self_echo_authors: tuple[str, ...] = ("ai-memory", "ai-memory-bot"),
) -> bool:
    """Match only this server's own echoes, not human or CI bot accounts."""
    if _BOT_QUERY_RE.search(query):
        return False
    author = (hit.author_name or "").strip().strip("[]()").casefold()
    markers = {marker.strip().casefold() for marker in self_echo_authors}
    text_stripped = (hit.text or "").lstrip().casefold()
    return bool(
        (author and author in markers)
        or text_stripped.startswith(_SELF_ECHO_TEXT_PREFIX)
    )


def _is_low_information_burst(text: str) -> bool:
    """Return True for short chit-chat such as 'ok' or 'thanks'.

    A short burst stays when it has a URL, a digit, or an identifier-like token.
    """
    if len("".join(text.split())) >= SHORT_BURST_MIN_CHARACTERS:
        return False
    return _INFORMATIVE_SHORT_RE.search(text) is None


def _deduplicate_raw_hits(hits: list[SearchHit]) -> list[SearchHit]:
    seen: set[tuple[str, str]] = set()
    deduped: list[SearchHit] = []
    for hit in hits:
        norm_text = " ".join(hit.text.split()).casefold()[:160]
        dedup_key = (
            (norm_text, hit.parent_artifact_uri or hit.artifact_uri or hit.memory_id)
            if norm_text
            else ("", hit.artifact_uri or hit.memory_id)
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        deduped.append(hit)
    return deduped


def _coverage_terms(query: str) -> set[str]:
    """Return the topic terms of a query for raw and distilled coverage."""
    tokens = set(tokenize(query))
    terms = tokens - _COVERAGE_STOPWORDS - STOPWORDS
    return terms or (tokens - STOPWORDS) or tokens


def _query_coverage(query_terms: set[str], hit: SearchHit) -> float:
    """Share of query terms in a hit. Raw and distilled hits use the same fields."""
    if not query_terms:
        return 0.0
    # Path and memory_id are one token each, so their parts count as words.
    identity = re.sub(r"[/\\._:-]+", " ", f"{hit.memory_id} {hit.path}")
    text_terms = set(
        tokenize(
            f"{hit.memory_id} {hit.path} {identity} {hit.title} {hit.heading} "
            f"{hit.text} {hit.author_name or ''}"
        )
    )
    return len(query_terms & text_terms) / len(query_terms)


def _has_exact_raw_reason(hit: SearchHit) -> bool:
    return any(
        reason in {"exact identifier", "exact phrase"}
        for reason in hit.reasons
    )


def _recent_top_raw_hits(
    distilled_hits: list[SearchHit],
    raw_hits: list[SearchHit],
) -> list[SearchHit]:
    if not distilled_hits or not raw_hits:
        return []
    top_distilled_updated = _parse_utc(distilled_hits[0].updated)
    if top_distilled_updated is None:
        return []
    recent: list[SearchHit] = []
    for raw_hit in raw_hits[:3]:
        raw_time = _parse_utc(raw_hit.occurred_at or "")
        if raw_time is not None and raw_time > top_distilled_updated:
            recent.append(raw_hit)
    return recent


def _raw_band_trigger_reason(
    query: str,
    markdown_packet: EvidencePacket,
    distilled_hits: list[SearchHit],
    raw_hits: list[SearchHit],
) -> str | None:
    if not raw_hits:
        return None
    # (a) Temporal / chat / meeting / transcript / speaker intent. This comes
    # first: a query that asks for a message wants messages even when
    # Markdown also has no answer.
    query_cf = query.casefold()
    # "message queue" and similar names a technology, not a conversation.
    query_tokens = set(tokenize(_MESSAGE_TECH_TERM_RE.sub(" ", query)))
    if (
        (query_tokens & _RAW_TRIGGER_TERMS)
        or "last week" in query_cf
        or _DATE_TRIGGER_RE.search(query)
    ):
        return "intent"
    # (b) No distilled answer or no distilled hits. The band order uses the
    # older word-overlap ranking status, so the answer score does not move a
    # raw lead before a note.
    ranking_status = markdown_packet.diagnostics.get(
        "ranking_answer_status", markdown_packet.answer_status
    )
    if ranking_status == "no_answer" or not distilled_hits:
        return "no_answer"
    # (c) Exact identifier / URL / quoted phrase match
    if any(_has_exact_raw_reason(hit) for hit in raw_hits):
        return "exact"
    if "http://" in query_cf or "https://" in query_cf:
        return "url"
    # (d) One of the top 3 raw hits occurred more recently than the top distilled hit
    if _recent_top_raw_hits(distilled_hits, raw_hits):
        return "recency"
    # (e) The answer score says that Markdown has no answer, but the ranking
    # status does not. The raw hits stay in the list as leads after the notes.
    # The order uses the status of the first note alone. A scoped union
    # answer or the lookup rule for exact matches changes only the status,
    # not the order (see "first_note_answered" in RetrievalEngine.search).
    answerability = markdown_packet.diagnostics.get("answerability") or {}
    first_note_answered = answerability.get(
        "first_note_answered",
        markdown_packet.answer_status == "answered"
        and answerability.get("decision") != "scoped_union",
    )
    if not first_note_answered:
        return "leads"
    return None


def _raw_band_triggered(
    query: str,
    markdown_packet: EvidencePacket,
    distilled_hits: list[SearchHit],
    raw_hits: list[SearchHit],
) -> bool:
    return (
        _raw_band_trigger_reason(
            query,
            markdown_packet,
            distilled_hits,
            raw_hits,
        )
        is not None
    )


def merge_artifact_evidence(
    query: str,
    markdown_packet: EvidencePacket | None,
    artifact_hits: list[ArtifactSearchHit],
    *,
    settings: Settings,
    now: datetime,
    limit: int,
) -> EvidencePacket:
    """Fuse distilled and raw rankings with tiered two-band recall."""
    if not artifact_hits and markdown_packet is not None:
        return markdown_packet

    fusion_started = time.perf_counter()
    distilled_hits: list[SearchHit] = (
        [copy.deepcopy(original) for original in markdown_packet.results]
        if markdown_packet is not None
        else []
    )

    raw_combined: dict[str, SearchHit] = {}
    raw_by_uri: dict[str, ArtifactSearchHit] = {}
    records_by_uri: dict[str, list[ArtifactSearchHit]] = {}
    producer_ranks = {"artifact-fts": 0, "artifact-vector": 0}
    for raw in artifact_hits:
        # An exact identifier or quoted-phrase hit always survives the noise
        # filters: the caller asked for that artifact by name.
        exact_reason = _raw_exact_reason(query, raw)
        if exact_reason is None:
            if raw.evidence_class == "burst" and _is_low_information_burst(raw.text):
                continue
            if _is_bot_self_echo(raw, query, settings.self_echo_authors):
                continue
        ranking = (
            "artifact-fts"
            if raw.evidence_class == "raw"
            else "artifact-vector"
        )
        # Each producer owns its RRF rank sequence. A shared sequence makes
        # later producer lists weaker only because the caller concatenated them.
        producer_ranks[ranking] += 1
        rank = producer_ranks[ranking]
        score = 1.0 / (MIXED_RRF_K + rank)
        hit = SearchHit(
            memory_id=raw.artifact_id,
            source_id=f"artifact-{raw.source}",
            path=raw.artifact_uri,
            title=raw.title,
            heading=raw.entity,
            text=raw.text,
            score=score,
            ranks={ranking: rank},
            signals={ranking: raw.score},
            reasons=[],
            evidence_class=raw.evidence_class,
            artifact_uri=raw.artifact_uri,
            source_label=raw.source,
            source_instance=raw.source_instance,
            occurred_at=(
                raw.occurred_at.isoformat() if raw.occurred_at is not None else None
            ),
            author_name=raw.author_name,
            parent_artifact_uri=raw.parent_artifact_uri,
            artifact_kind=raw.entity,
            external_id=raw.external_id,
            segment_id=raw.segment_id,
            segment_start=raw.segment_start,
            segment_end=raw.segment_end,
            meeting_artifact_uri=raw.meeting_artifact_uri,
            continuation=raw.continuation,
        )
        existing = raw_combined.get(raw.artifact_uri)
        records_by_uri.setdefault(raw.artifact_uri, []).append(raw)
        if existing is None:
            raw_combined[raw.artifact_uri] = hit
            continue
        # A burst can start at the same artifact as a raw FTS hit. Preserve
        # the raw record because only it carries the external ID answer gate.
        winner, secondary = (
            (existing, hit)
            if existing.evidence_class == "raw" or hit.evidence_class != "raw"
            else (hit, existing)
        )
        producer = next(iter(secondary.ranks))
        if producer not in winner.ranks:
            winner.ranks.update(secondary.ranks)
            winner.signals.update(secondary.signals)
            # One source gets at most one vote from each producer.
            winner.score += secondary.score
        elif secondary.signals.get(producer, 0.0) > winner.signals.get(
            producer, 0.0
        ):
            winner.signals[producer] = secondary.signals[producer]
        raw_combined[raw.artifact_uri] = winner

    # Each artifact shows one record: an excerpt with an exact match first,
    # then the highest score, then a raw record before a burst. The exact
    # reason comes from that record, so the reason and the shown text agree.
    # A provider alias from the identity lookup (matched_identity) names the
    # artifact, not an excerpt, so it stays evidence for every record.
    for uri, records in records_by_uri.items():
        alias = next(
            (record.matched_identity for record in records if record.matched_identity), ""
        )
        candidates = [
            record
            if record.matched_identity or not alias
            else record.model_copy(update={"matched_identity": alias})
            for record in records
        ]
        shown = max(
            enumerate(candidates),
            key=lambda item: (
                _raw_exact_reason(query, item[1]) is not None,
                item[1].score,
                item[1].evidence_class == "raw",
                -item[0],
            ),
        )[1]
        raw_by_uri[uri] = shown
        winner = raw_combined[uri]
        winner.matched_identity = alias
        winner.title = shown.title or winner.title
        winner.text = shown.text
        winner.segment_id = shown.segment_id
        winner.segment_start = shown.segment_start
        winner.segment_end = shown.segment_end
        winner.meeting_artifact_uri = shown.meeting_artifact_uri
        winner.continuation = shown.continuation

    artifact_fusion_ms = round(
        (time.perf_counter() - fusion_started) * 1000,
        3,
    )
    rerank_started = time.perf_counter()
    query_terms = _coverage_terms(query)
    for uri, hit in raw_combined.items():
        # Correlated producers must not count as independent confirmation.
        # Preserve the strongest rank and give agreement only a small bonus.
        votes = sorted(
            (1.0 / (MIXED_RRF_K + rank) for rank in hit.ranks.values()),
            reverse=True,
        )
        hit.score = votes[0] + 0.15 * sum(votes[1:])
        coverage = _query_coverage(query_terms, hit)
        hit.signals["query_coverage"] = coverage
        hit.score += 0.02 * coverage
        if hit.author_name and set(tokenize(hit.author_name)) & query_terms:
            hit.score += 0.03
            hit.reasons.append("sender name match")
        occurred_dt = _parse_utc(hit.occurred_at or "")
        if occurred_dt is not None and coverage > 0.0:
            age_days = max(0.0, (now - occurred_dt).total_seconds() / 86400.0)
            half_life = (
                RAW_MEETING_HALF_LIFE_DAYS
                if hit.artifact_kind in {"meeting", "transcript", "transcript-cue"}
                else RAW_CHAT_HALF_LIFE_DAYS
            )
            freshness = (
                RAW_FRESHNESS_CAP * coverage * (0.5 ** (age_days / half_life))
            )
            hit.signals["freshness"] = freshness
            hit.score += freshness
        raw = raw_by_uri[uri]
        reason = _raw_exact_reason(query, raw)
        if reason is not None:
            hit.score += 0.20
            hit.reasons.append(reason)

    sorted_raw = sorted(
        raw_combined.values(),
        key=lambda hit: (
            _has_exact_raw_reason(hit),
            hit.score,
            hit.evidence_class == "raw",
            hit.title.casefold(),
        ),
        reverse=True,
    )
    deduped_raw = _deduplicate_raw_hits(sorted_raw)

    if markdown_packet is None:
        ranked = deduped_raw[:limit]
    else:
        trigger_reason = _raw_band_trigger_reason(
            query,
            markdown_packet,
            distilled_hits,
            deduped_raw,
        )
        if trigger_reason is None:
            ranked = distilled_hits[:limit]
        else:
            ordered_raw = deduped_raw
            if trigger_reason == "recency":
                recent_top = _recent_top_raw_hits(distilled_hits, deduped_raw)
                if recent_top and recent_top[0] not in deduped_raw[:2]:
                    top_recent = recent_top[0]
                    ordered_raw = [
                        deduped_raw[0],
                        top_recent,
                        *(
                            hit
                            for hit in deduped_raw[1:]
                            if hit is not top_recent
                        ),
                    ]
            exact_raw = [hit for hit in ordered_raw if _has_exact_raw_reason(hit)]
            distilled_exact = bool(distilled_hits) and any(
                reason.startswith("exact") for reason in distilled_hits[0].reasons
            )

            def coverage(hit: SearchHit) -> float:
                if hit.evidence_class == "distilled":
                    return _query_coverage(query_terms, hit)
                return hit.signals.get("query_coverage", 0.0)

            top_note_coverage = coverage(distilled_hits[0]) if distilled_hits else 0.0
            if exact_raw and distilled_exact:
                # Both a note and a message match exactly. The note keeps the
                # lead unless a message matches more of the query, or the
                # query asks for messages and the message shares a topic term.
                leaders = [
                    hit
                    for hit in exact_raw
                    if coverage(hit) > top_note_coverage
                    or (trigger_reason == "intent" and coverage(hit) > 0.0)
                ]
                others = [hit for hit in exact_raw if hit not in leaders]
                ranked = (
                    leaders[:limit]
                    + distilled_hits[:1]
                    + others[: max(0, limit - 1)]
                    + distilled_hits[1:]
                )[:limit]
            elif exact_raw:
                lead_exact = exact_raw[:limit]
                remaining = max(0, limit - len(lead_exact))
                ranked = (lead_exact + distilled_hits[:remaining])[:limit]
            elif markdown_packet.answer_status == "no_answer" and not distilled_hits:
                ranked = ordered_raw[:limit]
            elif not distilled_hits:
                ranked = ordered_raw[: min(2, limit)]
            else:
                # Order the bands as for a list of two or more, then cut the
                # list. A list of one result then still gets a strong raw lead.
                width = max(limit, 2)
                raw_cap = min(2, len(ordered_raw), width - 1)
                raw_leads = ordered_raw[:raw_cap]
                distilled_cap = max(1, width - len(raw_leads))
                band1 = distilled_hits[:distilled_cap]
                # Raw leads at the tail of a full list are rarely read. Put
                # them where the trigger says they matter: first when the
                # query asks about conversations or Markdown has no answer,
                # and right after the top note when a message is newer than it.
                # A lead moves up only when it covers most of the query;
                # otherwise it stays after the notes, as before.
                strong = [
                    hit for hit in raw_leads
                    if coverage(hit) >= RAW_LEAD_MIN_COVERAGE
                ]
                if trigger_reason == "no_answer":
                    # Markdown said it has no answer. A message leads only
                    # when it covers the query better than every top note.
                    best_note = max(
                        (coverage(hit) for hit in band1[:3]),
                        default=0.0,
                    )
                    strong = [hit for hit in strong if coverage(hit) > best_note]
                    weak = [hit for hit in raw_leads if hit not in strong]
                    ranked = strong + band1 + weak
                elif trigger_reason == "intent":
                    # The query asks for a message, meeting, or date. A raw
                    # lead comes first when it shares at least one topic term
                    # with the query. A lead with no shared term is not
                    # evidence for this query, so it follows the notes.
                    leaders = [hit for hit in raw_leads if coverage(hit) > 0.0]
                    weak = [hit for hit in raw_leads if hit not in leaders]
                    ranked = leaders + band1 + weak
                elif trigger_reason == "recency":
                    # A newer message comes right after the top note. It
                    # leads when it also matches more of the query.
                    leaders = [
                        hit for hit in strong if coverage(hit) > top_note_coverage
                    ]
                    followers = [hit for hit in strong if hit not in leaders]
                    weak = [hit for hit in raw_leads if hit not in strong]
                    ranked = leaders + band1[:1] + followers + band1[1:] + weak
                else:
                    ranked = band1 + raw_leads
                ranked = ranked[:limit]
    top = ranked[0] if ranked else None
    markdown_answer = (
        distilled_hits[0]
        if markdown_packet is not None
        and markdown_packet.answer_status == "answered"
        and distilled_hits
        else None
    )
    raw_unmatched: list[str] = []
    if top is None:
        answer_status, raw_decision = "no_answer", "empty"
    elif top.evidence_class != "distilled":
        # A raw first result answers only with an exact identifier or phrase
        # match, and only when it holds every formal identifier of the query.
        # A question with an exact match stays a lead (see is_exact_lookup).
        raw_unmatched = _unmatched_formal_identifiers(query, _evidence_text(top, None))
        if raw_unmatched:
            answer_status, raw_decision = "no_answer", "identifier_veto"
        elif any(
            reason in {"exact identifier", "exact phrase"} for reason in top.reasons
        ) and is_exact_lookup(query):
            answer_status, raw_decision = "answered", "exact"
        else:
            answer_status, raw_decision = "no_answer", "raw_lead"
    elif top is markdown_answer:
        # The packet status describes the first result. A lower note that
        # passed the answer gate does not make a raw lead an answer. A union
        # answer needs each of its counted notes in the merged list.
        markdown_answerability = markdown_packet.diagnostics.get("answerability") or {}
        if markdown_answerability.get(
            "decision"
        ) == "scoped_union" and not union_notes_returned(
            markdown_answerability.get("union"), ranked
        ):
            answer_status, raw_decision = "no_answer", "scoped_union_truncated"
        else:
            answer_status, raw_decision = "answered", None
    else:
        answer_status, raw_decision = "no_answer", None

    plan = (
        copy.deepcopy(markdown_packet.plan)
        if markdown_packet is not None
        else {
            "scope": {},
            "retrievers": [],
            "fusion": f"RRF(k={MIXED_RRF_K})",
            "rerank": True,
            "context_expansion": False,
        }
    )
    retrievers = list(plan.get("retrievers", []))
    if (
        any(hit.evidence_class == "raw" for hit in artifact_hits)
        and "artifact-fts" not in retrievers
    ):
        retrievers.append("artifact-fts")
    if (
        any(hit.evidence_class == "burst" for hit in artifact_hits)
        and "artifact-vector" not in retrievers
    ):
        retrievers.append("artifact-vector")
    plan["retrievers"] = retrievers
    diagnostics = (
        copy.deepcopy(markdown_packet.diagnostics)
        if markdown_packet is not None
        else {
            "candidate_counts": {},
            "provider_latency_ms": {},
            "route": "artifact-only",
        }
    )
    diagnostics.setdefault("candidate_counts", {})["artifact"] = len(
        artifact_hits
    )
    # The answer details describe the first result of the merged list. For a
    # raw first result, the Markdown answer score does not decide the status.
    answerability = dict(diagnostics.get("answerability") or {})
    answerability["first_result"] = (
        None if top is None else "markdown" if top.evidence_class == "distilled" else "raw"
    )
    if raw_decision is not None:
        answerability["decision"] = raw_decision
        answerability["unmatched_identifiers"] = raw_unmatched
    diagnostics["answerability"] = answerability
    diagnostics.setdefault("provider_latency_ms", {}).update(
        {
            "artifact_fusion": artifact_fusion_ms,
            "artifact_rerank": round(
                (time.perf_counter() - rerank_started) * 1000,
                3,
            ),
        }
    )
    for hit in ranked:
        # The ranking uses the raw record of an artifact. The result names the
        # class of the record that gave the shown title and text.
        shown = raw_by_uri.get(hit.artifact_uri or "")
        if shown is not None and hit.evidence_class != "distilled":
            hit.evidence_class = shown.evidence_class
    return EvidencePacket(
        query=query,
        answer_status=answer_status,
        results=ranked,
        plan=plan,
        diagnostics=diagnostics,
    )


def _parse_utc(value: str) -> datetime | None:
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _lexical_score(bm25: float) -> float:
    """Convert an FTS5 bm25() value into a bounded, higher-is-better score.

    bm25() returns negative values where a more negative value is a better
    match. Clamping the raw value at zero first (the previous behaviour)
    collapsed every hit to exactly 1.0 and destroyed the lexical signal.
    """
    relevance = max(0.0, -bm25)
    return relevance / (1.0 + relevance)


_IDENTIFIER_SEPARATOR_RE = re.compile(r"[/\\._:#-]+")


def _document_vocabulary(text: str) -> tuple[set[str], set[str]]:
    """Return the tokens and light stems of a document.

    Compound identifiers such as ``posting_batch_size`` or a path also add
    their parts, so a query word that occurs only inside an identifier still
    counts as present.
    """
    tokens = set(tokenize(text))
    tokens |= set(tokenize(_IDENTIFIER_SEPARATOR_RE.sub(" ", text)))
    tokens |= set(tokenize(text.replace("_", " ")))
    return tokens, {_light_stem(token) for token in tokens}


def _unmatched_query_concepts(
    query: str,
    tokens: set[str],
    stems: set[str],
) -> list[tuple[str, str]]:
    """Return adjacent query word pairs that the document never mentions.

    Two adjacent content words of a question usually name one concept, such
    as "phone number" or "metrics exporter". When neither word occurs
    anywhere in a note, by exact token or by light stem, the note does not
    discuss that concept. Word overlap on the other query words then shows
    only that the note is about the same subject, not that it answers the
    question.
    """
    stopwords = STOPWORDS | _COVERAGE_STOPWORDS

    def absent(term: str) -> bool:
        return (
            term not in stopwords
            and term.isalpha()
            and term not in tokens
            and _light_stem(term) not in stems
        )

    sequence = tokenize(query)
    return [
        (left, right)
        for left, right in zip(sequence, sequence[1:])
        if absent(left) and absent(right)
    ]


def _distributed_query_coverage(
    query: str,
    hits: list[SearchHit],
) -> float:
    content_query = set(tokenize(query)) - STOPWORDS
    if not content_query:
        return 0.0
    matched: set[str] = set()
    for hit in hits:
        searchable = (
            f"{hit.memory_id} {hit.path} {hit.title} {hit.heading} {hit.text} {hit.author_name}"
        )
        matched.update(content_query & set(tokenize(searchable)))
    return len(matched) / len(content_query)


# A version, a path, a ticket ID, an ISO date, or an error code in the query
# names one exact item. A token is a formal identifier when it mixes letters
# and digits, holds an inner separator, is a dotted version, an ISO date, or
# a "#" number. Everyday prose tokens that have the same form are not formal
# identifiers: see _formal_noise.
_FORMAL_IDENTIFIER_RE = re.compile(
    r"(?=[^\s]*[A-Za-z])(?=[^\s]*\d)[A-Za-z0-9][\w.:/#@+-]*[A-Za-z0-9]"
    r"|[A-Za-z0-9]+(?:[_./:#][A-Za-z0-9]+)+"
)
_DOTTED_VERSION_RE = re.compile(r"v?\d+(?:\.\d+)+", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_HASH_NUMBER_RE = re.compile(r"#\d{2,}")
_PR_NUMBER_RE = re.compile(r"pr\s*#?\s*(\d+)", re.IGNORECASE)
# Prose tokens with digits or separators that do not name one exact item:
# ordinals (3rd), quantities with a unit (30s, 100ms, 2GB, 3pm, 1.5x), clock
# times (09:00), quarters and halves (Q3, H2, FY26), percentiles (p99),
# fractions and ratios (24/7), word pairs (CI/CD, read/write, A/B), number
# words (3rd-party, 24-hour), short labels (tier-1), and standard names with
# a version (UTF-8, SHA-256, TLS1.3).
_FORMAL_NOISE_RES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\d+(?:st|nd|rd|th)",
        r"\d+(?:\.\d+)?(?:ns|us|ms|s|sec|secs|m|min|mins|h|hr|hrs|d|w|wk|wks"
        r"|mo|y|yr|yrs|b|k|kb|mb|gb|tb|pb|kib|mib|gib|tib|hz|khz|mhz|ghz|x|px"
        r"|pt|em|rem|fps|rps|qps|rpm|am|pm|c|f)",
        r"\d{1,2}(?::\d{2}){1,2}(?:am|pm)?",
        r"(?:q[1-4]|h[12])(?:[-/]?\d{2,4})?|(?:fy|cy)\d{2,4}",
        r"p\d{1,3}(?:\.\d+)?",
        r"\d+/\d+",
        r"[a-z]+/[a-z]+",
        r"\d+(?:st|nd|rd|th)?-[a-z]+(?:-[a-z]+)*",
        r"[a-z]+-\d",
        r"(?:" + "|".join(sorted(_RAW_STANDARD_PREFIXES)) + r")-?\d+(?:\.\d+)*",
    )
)


def _formal_noise(token: str) -> bool:
    """Return True for a prose token that only looks like an identifier."""
    return any(pattern.fullmatch(token) for pattern in _FORMAL_NOISE_RES)


def _formal_identifiers(query: str) -> list[str]:
    """Return the formal identifiers of a query, such as ``HAL-204`` or ``v2.3``.

    The ticket, PR, and path rules of raw evidence apply first. A query token
    then counts when it has the form of an identifier and is not prose noise.
    """
    found = [value.casefold() for value in raw_query_identifiers(query)]
    pr_numbers = {
        match.group(1) for value in found if (match := _PR_NUMBER_RE.fullmatch(value))
    }
    for token in query.split():
        token = token.strip("\"'`()[]{}<>,;!?").rstrip(".:")
        if not token:
            continue
        if _ISO_DATE_RE.fullmatch(token) or _DOTTED_VERSION_RE.fullmatch(token):
            found.append(token.casefold())
            continue
        if _HASH_NUMBER_RE.fullmatch(token):
            if token[1:] not in pr_numbers:
                found.append(token)
            continue
        parts = re.split(r"[_./:#@+-]+", token)
        # Abbreviations such as "e.g." have only one-character parts.
        if (
            _FORMAL_IDENTIFIER_RE.fullmatch(token)
            and max(map(len, parts)) >= 2
            and not _formal_noise(token)
        ):
            found.append(token.casefold())
    return list(dict.fromkeys(found))


def _formal_identifier_present(identifier: str, folded: str) -> bool:
    """Return True when a case-folded text holds a formal identifier of the query.

    Only a whole identifier counts (see ``identifier_pattern``). A PR number also matches "PR 42", "PR#42", "pull request 42", and
    "#42". A "#" number also matches the bare number. A version also matches
    with or without the "v" prefix.
    """
    if identifier_in(identifier, folded):
        return True
    pr = _PR_NUMBER_RE.fullmatch(identifier)
    if pr is not None:
        number = pr.group(1)
        return bool(
            identifier_in(f"#{number}", folded)
            or re.search(
                r"(?<![\w.-])pull request\s*#?\s*" + number + r"(?![\w-]|\.\w)", folded
            )
        )
    if _HASH_NUMBER_RE.fullmatch(identifier):
        number = identifier[1:]
        return identifier_in(number, folded) or identifier_in(f"pr {number}", folded)
    if _DOTTED_VERSION_RE.fullmatch(identifier):
        bare = identifier.removeprefix("v")
        return identifier_in(bare, folded) or identifier_in(f"v{bare}", folded)
    return False


def _unmatched_identifiers_in(query: str, folded: str) -> list[str]:
    return [
        identifier
        for identifier in _formal_identifiers(query)
        if not _formal_identifier_present(identifier, folded)
    ]


def _unmatched_formal_identifiers(query: str, text: str) -> list[str]:
    """Return the formal identifiers of ``query`` that ``text`` does not hold."""
    return _unmatched_identifiers_in(query, text.casefold())


def is_narrow_scope(
    scope: ScopeFilter | None, source_ids: Iterable[str] = ()
) -> bool:
    """Return True when a recall scope names one repository, project, ticket, or path.

    Only explicit scope arguments narrow a recall (see ``_plan``). A
    repository, a project, a ticket, or a path prefix selects a small set of
    related notes. A source, a domain, a record type, a collection, or a
    status alone does not. A blank value does not narrow. A path prefix of
    only slashes selects the full vault, and a path prefix that is only a
    source ID (from ``source_ids`` or the scope) selects the full source, so
    neither narrows.
    """
    if scope is None:
        return False
    if any(
        (value or "").strip()
        for value in (scope.repository, scope.project, scope.ticket)
    ):
        return True
    prefix = (scope.path_prefix or "").replace("\\", "/").strip().strip("/").strip()
    if not prefix:
        return False
    sources = {value.casefold() for value in source_ids if value}
    if scope.source_id:
        sources.add(scope.source_id.casefold())
    return not ("/" not in prefix and prefix.casefold() in sources)


# The punctuation at the end of a URL is not part of it, so the "?" in
# "(https://example.test/path)?" stays a question mark. A URL holds ASCII
# characters only, so the rule also works before "\u2026" or "\uff1f".
_URL_RE = re.compile(
    r"\b(?:[a-z][a-z0-9+.-]*://|www\.)[!-~]*[a-z0-9/=&#%_~+@$*-]",
    re.IGNORECASE,
)
# The question marks of Latin, CJK full-width, and Arabic script, and the
# Spanish opening question mark.
_QUESTION_MARKS = ("?", "\uff1f", "\u061f", "\u00bf")
# A lookup has at most this many words that are not identifiers.
LOOKUP_MAX_PLAIN_WORDS = 3
_LOOKUP_WORD_RE = re.compile(r"[\w'\u2019./\\:@#+-]+")
# Scripts without spaces between words. Each character counts as one word.
_UNSPACED_SCRIPT_RE = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]"
)


def _without_quotes_and_urls(query: str) -> str:
    return _URL_RE.sub(" ", _QUOTED_SPAN_RE.sub(" ", query))


def is_marked_question(query: str) -> bool:
    """Return True for a question mark or a question word in a query.

    Quoted phrases, URLs, and the words of identifiers and paths do not
    count. "/" separates words, so "when/why" has two question words.
    """
    unquoted = _without_quotes_and_urls(query)
    if any(mark in unquoted for mark in _QUESTION_MARKS):
        return True
    for identifier in raw_query_identifiers(unquoted):
        unquoted = unquoted.replace(identifier, " ")
    return any(
        part in QUESTION_WORDS for token in tokenize(unquoted) for part in token.split("/")
    )


def is_exact_lookup(query: str) -> bool:
    """Return True when a query is a lookup and not a question.

    The rule reads the query without its quoted phrases and without URLs.
    The query is a question when that text holds a question mark ("?",
    the full-width "？", the Arabic "؟", or the opening "¿") at any place,
    or a word of ``QUESTION_WORDS``. A "?" in a URL query string does not
    count. A query with more than ``LOOKUP_MAX_PLAIN_WORDS`` words that are
    not formal identifiers is not a lookup either, because a longer query
    can be a question without a mark, also in another language. Commas and
    similar marks separate words, and each character of a script without
    spaces, such as Chinese, counts as one word. When the
    rule is not sure, the query is not a lookup, so the score decides.

    Only for a lookup does an exact identifier or exact phrase match answer
    without the answer score.
    """
    if is_marked_question(query):
        return False
    unquoted = _without_quotes_and_urls(query)
    identifier_words: set[str] = set()
    for identifier in (*_formal_identifiers(unquoted), *query_identifiers(unquoted)):
        identifier_words.update(word.casefold() for word in identifier.split())
    plain = 0
    for word in _LOOKUP_WORD_RE.findall(unquoted):
        word = word.strip("'\u2019").rstrip(".:").casefold()
        if any(character.isalnum() for character in word) and word not in identifier_words:
            plain += max(1, len(_UNSPACED_SCRIPT_RE.findall(word)))
    return plain <= LOOKUP_MAX_PLAIN_WORDS


def union_combination(backend: str) -> str:
    """Return the union combination method of a reranker backend."""
    return RERANK_UNION_COMBINATION.get(backend, UNION_COMBINATION_DEFAULT)


def scoped_union_parts(
    query: str,
    results: list[SearchHit],
    *,
    idf: dict[str, float],
    note_text: Callable[[SearchHit], str],
    pool: list[SearchHit] | None = None,
    excluded_ids: set[str] | frozenset[str] = frozenset(),
    max_notes: int = SCOPED_UNION_MAX_NOTES,
) -> dict[str, Any] | None:
    """Return the union answer parts of the first distinct notes of a list.

    The candidates are the first ``max_notes`` distinct notes of
    ``results``, in rank order. A raw message is not a candidate and does
    not use a place. The first note always counts. A lower note counts only
    when it holds a query content term that no higher counted note holds. A
    stopword or a question word is not a content term, and a term with the
    IDF weight 0 does not count.

    The parts have the same form as the single-note answer score:

    - idf_coverage: the IDF-weighted share of the query terms that the
      counted notes hold together.
    - title_idf_coverage: the same share for the titles of the counted notes.
    - margin: the lowest score of a counted note minus the score of the first
      other note in ``pool``. Without ``pool`` or another note, it is 0.

    ``score`` is None when fewer than two notes count, because the union is
    then the first note alone. The formal identifier veto reads the text of
    all counted notes. ``first_note_identifiers`` is the number of formal
    identifiers of the query that the first note holds. Returns None when
    the first result is not a note or no query term has a weight.
    """
    if not results or results[0].evidence_class != "distilled":
        return None
    first_hits: list[SearchHit] = []
    seen: set[str] = set()
    for hit in results:
        if hit.evidence_class != "distilled" or hit.memory_id in seen:
            continue
        seen.add(hit.memory_id)
        first_hits.append(hit)
        if len(first_hits) >= max_notes:
            break
    weights = {term: weight for term, weight in idf.items() if weight > 0.0}
    total = sum(weights.values())
    if total <= 0.0:
        return None
    content = {term for term in weights if term not in _UNION_STOPWORDS}
    covered: set[str] = set()
    counted: list[SearchHit] = []
    counted_texts: list[str] = []
    notes: list[dict[str, Any]] = []
    first_note_identifiers = 0
    for position, hit in enumerate(first_hits):
        text = note_text(hit)
        tokens, stems = _document_vocabulary(text)
        folded = text.casefold()
        if position == 0:
            identifiers = _formal_identifiers(query)
            first_note_identifiers = len(identifiers) - len(
                _unmatched_identifiers_in(query, folded)
            )
        held = {
            term
            for term in weights
            if term in tokens or _light_stem(term) in stems
        }
        gain = sum(weights[term] for term in (held - covered) & content) / total
        counts = position == 0 or gain > 0.0
        notes.append(
            {"memory_id": hit.memory_id, "gain": round(gain, 6), "counted": counts}
        )
        if counts:
            counted.append(hit)
            counted_texts.append(folded)
            covered |= held
    idf_coverage = sum(weights[term] for term in covered) / total
    title_tokens: set[str] = set()
    title_stems: set[str] = set()
    for hit in counted:
        tokens, stems = _document_vocabulary(hit.title)
        title_tokens |= tokens
        title_stems |= stems
    title_coverage = _idf_coverage(weights, title_tokens, title_stems)
    counted_ids = {hit.memory_id for hit in counted}
    runner_up = next(
        (
            hit
            for hit in pool or []
            if hit.memory_id not in counted_ids and hit.memory_id not in excluded_ids
        ),
        None,
    )
    margin = (
        min(hit.score for hit in counted) - runner_up.score
        if runner_up is not None
        else 0.0
    )
    # Each identifier must be in one counted note. A check on the joined
    # text could find an identifier across the end of one note and the
    # start of the next.
    unmatched = [
        identifier
        for identifier in _formal_identifiers(query)
        if not any(
            _formal_identifier_present(identifier, folded) for folded in counted_texts
        )
    ]
    score = (
        idf_coverage
        + ANSWER_TITLE_WEIGHT * title_coverage
        + ANSWER_MARGIN_WEIGHT * max(0.0, margin)
    )
    return {
        "notes": notes,
        "counted": len(counted),
        "score": round(score, 6) if len(counted) >= 2 else None,
        "idf_coverage": round(idf_coverage, 6),
        "title_idf_coverage": round(title_coverage, 6),
        "margin": round(margin, 6),
        "first_note_identifiers": first_note_identifiers,
        "unmatched_identifiers": unmatched,
    }


def union_may_answer(union: dict[str, Any] | None, decision: str) -> bool:
    """Return True when a union of two or more notes can replace a decision.

    The union can replace a "score" decision of the first note. It can
    replace an "identifier_veto" decision only when the first note holds at
    least one formal identifier of the query, so that the formal identifiers
    are split across the notes. A query with one formal identifier that the
    first note does not hold stays vetoed. The rule is the same for a
    pinned first note and for another first note. The union must hold every
    formal identifier of the query.
    """
    if not union or int(union.get("counted") or 0) < 2:
        return False
    if union["unmatched_identifiers"]:
        return False
    if decision == "score":
        return True
    return decision == "identifier_veto" and int(union.get("first_note_identifiers") or 0) >= 1


def union_counted_ids(union: dict[str, Any] | None) -> list[str]:
    """Return the memory IDs of the counted notes of a union, in rank order."""
    if not union:
        return []
    return [note["memory_id"] for note in union.get("notes") or [] if note.get("counted")]


def union_notes_returned(union: dict[str, Any] | None, results: list[SearchHit]) -> bool:
    """Return True when every counted note of a union is in ``results``.

    A union answer is valid only when the returned evidence holds all of
    its notes. A small limit or a new order can drop a counted note.
    """
    returned = {hit.memory_id for hit in results}
    counted = union_counted_ids(union)
    return bool(counted) and all(memory_id in returned for memory_id in counted)


def _union_rerank_log_odds(
    union: dict[str, Any] | None, results: list[SearchHit]
) -> list[float] | None:
    """Return the reranker log-odds of each counted note of a union.

    A note has the score of its first result. Each value is clamped to
    +/- ``UNION_LOG_ODDS_LIMIT``. Returns None when fewer than two notes
    count or a counted note has no reranker score.
    """
    if not union or int(union.get("counted") or 0) < 2:
        return None
    first: dict[str, SearchHit] = {}
    for hit in results:
        first.setdefault(hit.memory_id, hit)
    values: list[float] = []
    for memory_id in union_counted_ids(union):
        hit = first.get(memory_id)
        score = hit.signals.get("rerank") if hit is not None else None
        if score is None:
            return None
        values.append(_clamp_log_odds(log_odds(float(score))))
    return values


def _clamp_log_odds(value: float) -> float:
    return max(-UNION_LOG_ODDS_LIMIT, min(UNION_LOG_ODDS_LIMIT, value))


def combine_union_log_odds(values: list[float], method: str) -> float:
    """Return the union reranker score of the counted notes.

    ``max`` is the highest note score. ``noisy_or`` is the log-odds of
    1 - prod(1 - p_i): the probability that at least one note answers, when
    the notes are independent. ``sum`` adds the log-odds. Each value and
    the result are clamped to +/- ``UNION_LOG_ODDS_LIMIT``, so the result
    is finite.
    """
    if not values:
        return -UNION_LOG_ODDS_LIMIT
    values = [_clamp_log_odds(value) for value in values]
    if method == "max":
        return max(values)
    if method == "sum":
        return _clamp_log_odds(math.fsum(values))
    if method == "noisy_or":
        # log(1 - p) = -log1p(exp(x)) for the log-odds x.
        log_none = -math.fsum(
            math.log1p(math.exp(value)) if value < 30.0 else value
            for value in values
        )
        if log_none >= 0.0:
            return -UNION_LOG_ODDS_LIMIT
        # The log-odds of 1 - q, with q = exp(log_none).
        return _clamp_log_odds(math.log(-math.expm1(log_none)) - log_none)
    raise ValueError(f"unknown union combination {method!r}")


def _first_stage_basis(
    status: str,
    top: SearchHit | None,
    decision: str | None = None,
) -> str | None:
    """Return the answer basis of a first-stage answer.

    The decision of the first stage gives the basis. A question with an
    exact match answers through the answer score, so its basis is
    "answer_score". Without a decision, an exact reason gives "exact".
    """
    if status != "answered" or top is None:
        return None
    if decision in {"exact", "scoped_union"}:
        return decision
    if decision is None and any(reason.startswith("exact") for reason in top.reasons):
        return "exact"
    return "answer_score"


def log_odds(probability: float) -> float:
    """Return the log-odds log(p / (1 - p)) of a probability.

    For gte this is the model logit. For Qwen3-Reranker it is the "yes"
    logit minus the "no" logit.
    """
    if probability <= 0.0:
        return -math.inf
    if probability >= 1.0:
        return math.inf
    return math.log(probability) - math.log1p(-probability)


def rerank_answer_threshold(
    backend: str,
    model: str = "",
    override: float | None = None,
) -> tuple[float | None, str]:
    """Return the log-odds answer threshold of a reranker and its source.

    An override from the settings applies to every model. The calibrated
    threshold applies only to the default model of its backend. Another
    model has no threshold, so the first-stage answer status applies.
    """
    if override is not None:
        return float(override), "setting"
    threshold = RERANK_ANSWER_THRESHOLDS.get(backend)
    if threshold is None:
        return None, "no_calibration"
    model = (model or "").strip()
    if model and model != CALIBRATED_RERANKER_MODELS.get(backend):
        return None, "custom_model"
    return threshold, "calibrated"


def _evidence_text(hit: SearchHit, note_text: Callable[[SearchHit], str] | None) -> str:
    """Return the text that the formal identifier veto reads for a hit.

    For a note this is every indexed slice of the note. For a raw message it
    is the artifact ID and URI, the external ID, the matched provider alias,
    the title, the heading, and the message text.
    """
    if hit.evidence_class == "distilled":
        if note_text is not None:
            return note_text(hit)
        return " ".join((hit.memory_id, hit.path, hit.title, hit.heading, hit.text))
    return " ".join(
        part or ""
        for part in (
            hit.memory_id, hit.path, hit.external_id, hit.matched_identity,
            hit.title, hit.heading, hit.text,
        )
    )


def exact_lookup_decides(
    query: str,
    top: SearchHit | None,
    note_text: Callable[[SearchHit], str] | None = None,
) -> bool:
    """Return True when the exact branch sets the status of ``top``.

    The first result must be pinned (an exact identifier or an exact
    phrase), the query must be a lookup (see ``is_exact_lookup``), and the
    first result must hold every formal identifier of the query. Then the
    status is ``answered`` without a score, and neither a reranker score nor
    a union can change it. In every other case, the score, the veto, the
    union, or the first-stage fallback decides.
    """
    if top is None or not is_pinned(top) or not is_exact_lookup(query):
        return False
    return not _unmatched_formal_identifiers(query, _evidence_text(top, note_text))


def rerank_answer_status(
    query: str,
    results: list[SearchHit],
    backend: str,
    *,
    first_stage_status: str,
    first_stage_top: SearchHit | None,
    note_text: Callable[[SearchHit], str] | None = None,
    model: str = "",
    threshold_override: float | None = None,
    union: dict[str, Any] | None = None,
    first_stage_decision: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the answer status of a reranked packet and its details.

    The status applies to the first result. The rules apply in this order:

    1. A pinned first result (an exact identifier or an exact phrase) of a
       lookup that holds every formal identifier of the query answers (see
       ``exact_lookup_decides``).
    2. Without a threshold (see ``rerank_answer_threshold``), or without a
       reranker score for the first result, the first-stage status applies
       when the first result did not change. Otherwise the status is
       ``no_answer``.
    3. A formal identifier of the query that the first result does not hold
       vetoes it, for a note and for a raw message.
    4. The first result answers when the log-odds of its reranker
       probability is more than the threshold. A raw message can answer
       this way. Its basis is then ``raw_artifact``.

    The status does not change the order of the results.

    In a narrow scope, ``union`` holds the parts of ``scoped_union_parts``
    over the reranked results. When the first result does not answer alone
    and ``union_may_answer`` allows it, the counted notes answer together
    when the combination of their reranker log-odds (``union_combination``
    of the backend) is more than the threshold. The basis is then
    ``scoped_union``. The union details keep only the note parts and the
    reranker values, not the first-stage union score.
    """
    top = results[0] if results else None
    threshold, threshold_source = rerank_answer_threshold(
        backend, model, threshold_override
    )
    details: dict[str, Any] = {
        "backend": backend,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "score": None,
        "log_odds": None,
        "unmatched_identifiers": [],
    }
    if top is None:
        details["decision"] = "empty"
        details["answer_basis"] = None
        return "no_answer", details
    distilled = top.evidence_class == "distilled"
    unmatched = _unmatched_formal_identifiers(query, _evidence_text(top, note_text))
    score = top.signals.get("rerank")
    top_log_odds: float | None = None
    if score is not None:
        top_log_odds = log_odds(float(score))
        details["score"] = round(float(score), 6)
        details["log_odds"] = round(_clamp_log_odds(top_log_odds), 6)
    # The decision order (see exact_lookup_decides): an exact lookup, then
    # the first-stage fallback without a threshold or a score, then the
    # identifier veto, then the score. The fallback comes before the veto,
    # because the first-stage status already applies the veto and the union.
    if is_pinned(top) and is_exact_lookup(query) and not unmatched:
        status, decision, basis = "answered", "exact", "exact"
    elif threshold is None or top_log_odds is None:
        if top is first_stage_top:
            status, decision = first_stage_status, "first_stage"
            basis = _first_stage_basis(status, top, first_stage_decision)
        else:
            status, decision = "no_answer", "first_stage_changed"
            basis = None
    elif unmatched:
        status, decision, basis = "no_answer", "identifier_veto", None
    else:
        answered = top_log_odds > threshold
        status = "answered" if answered else "no_answer"
        decision = "score"
        basis = "rerank" if distilled else "raw_artifact"
    if union is not None:
        method = union_combination(backend)
        union = {
            key: value
            for key, value in union.items()
            if key not in {"score", "margin", "title_idf_coverage", "threshold"}
        }
        values = _union_rerank_log_odds(union, results)
        union["method"] = method
        union["note_log_odds"] = (
            None if values is None else [round(value, 6) for value in values]
        )
        combined = None if values is None else combine_union_log_odds(values, method)
        union["log_odds"] = None if combined is None else round(combined, 6)
        details["union"] = union
        if (
            status == "no_answer"
            and threshold is not None
            and combined is not None
            and combined > threshold
            and union_may_answer(union, decision)
        ):
            status, decision, basis = "answered", "scoped_union", "scoped_union"
            # The counted notes hold every formal identifier of the query.
            details["first_note_unmatched_identifiers"] = unmatched
            unmatched = list(union["unmatched_identifiers"])
    details["unmatched_identifiers"] = unmatched
    details["decision"] = decision
    details["answer_basis"] = basis if status == "answered" else None
    return status, details


def _quoted_fts_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _bm25_plus_idf(document_count: int, document_frequency: int) -> float:
    """Return the BM25+ inverse document frequency of a term.

    A term that no document holds has the weight 0. No note can hold it, so
    it cannot tell an answer from a near miss.
    """
    if document_frequency <= 0:
        return 0.0
    return math.log((document_count + 1) / document_frequency)


def _idf_coverage(
    idf: dict[str, float],
    tokens: set[str],
    stems: set[str],
) -> float:
    """Return the IDF-weighted share of the query terms that a text holds."""
    total = sum(idf.values())
    if total <= 0.0:
        return 0.0
    matched = sum(
        weight
        for term, weight in idf.items()
        if term in tokens or _light_stem(term) in stems
    )
    return matched / total


def _row_value(row: sqlite3.Row, key: str, default: Any) -> Any:
    try:
        value = row[key]
    except (IndexError, KeyError):
        return default
    return default if value is None else value


def _lookup_feedback_rollup(
    rollups: dict[tuple[str, str], FeedbackRollup],
    hit: SearchHit,
) -> FeedbackRollup | None:
    if hit.slice_id:
        candidates = [hit.slice_id]
        if "#" in hit.slice_id:
            suffix = hit.slice_id.split("#", 1)[1]
            if suffix:
                candidates.append(suffix)
                candidates.append(f"#{suffix}")
                if suffix == PREFACE_SLICE_ANCHOR:
                    # Older feedback names the preface slice "#overview".
                    candidates.extend(
                        (
                            f"{hit.memory_id}#{LEGACY_PREFACE_ANCHOR}",
                            LEGACY_PREFACE_ANCHOR,
                            f"#{LEGACY_PREFACE_ANCHOR}",
                        )
                    )
        for slice_key in candidates:
            found = rollups.get((hit.memory_id, slice_key))
            if found is not None:
                return found
    elif hit.heading:
        slug = slugify_heading(hit.heading)
        for slice_key in (f"{hit.memory_id}#{slug}", slug):
            found = rollups.get((hit.memory_id, slice_key))
            if found is not None:
                return found
    if hit.segment_id:
        found = rollups.get((hit.memory_id, hit.segment_id))
        if found is not None:
            return found
    return rollups.get((hit.memory_id, ""))


def _short_name_keys(path: str, title: str) -> set[str]:
    """Return the ambiguous short names of a note: path suffixes and title.

    The suffixes start at the source-relative path, so a note at the vault
    root also owns its file stem. The full source path is not included.
    """
    relative = path.split("/", 1)[-1] if "/" in path else path
    parts = relative.casefold().removesuffix(".md").split("/")
    keys = {"/".join(parts[index:]) for index in range(0, len(parts))}
    keys.add(title.strip().casefold())
    return {key for key in keys if key}


_LIGHT_STEM_SUFFIXES = (
    "ings",
    "ment",
    "tion",
    "ness",
    "ers",
    "ing",
    "ies",
    "ied",
    "ed",
    "er",
    "es",
    "al",
    "s",
)


def _light_stem(token: str) -> str:
    """Lightweight deterministic stemmer for residual multi-hop matching."""
    if len(token) <= 3 or not token.isalpha():
        return token
    stem = token
    for suffix in _LIGHT_STEM_SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem = stem[: -len(suffix)]
            break
    if len(stem) >= 4 and stem.endswith("e"):
        stem = stem[:-1]
    return stem


def _matched_query_terms(
    terms: set[str],
    text_tokens: set[str],
) -> tuple[set[str], set[str]]:
    """Return (exact_matches, stem_only_matches) for query terms against tokens."""
    exact = terms & text_tokens
    remaining = terms - exact
    if not remaining or not text_tokens:
        return exact, set()
    text_stems = {_light_stem(tok) for tok in text_tokens}
    stem_only = {term for term in remaining if _light_stem(term) in text_stems}
    return exact, stem_only


def _wikilink_context_text(chunks: list[sqlite3.Row], target_title: str, target_path: str) -> str:
    """Extract sentence/chunk text around wikilinks pointing to target_title/stem."""
    target_keys = {
        target_title.strip().casefold(),
        Path(target_path).stem.strip().casefold(),
    }
    target_keys.discard("")
    if not target_keys:
        return ""
    matched_snippets: list[str] = []
    link_re = re.compile(r"\[\[([^\]]+)\]\]")
    for chunk in chunks:
        text = str(chunk["text"] or "")
        links = list(link_re.finditer(text))
        if not links:
            continue
        matching_links = []
        for m in links:
            dest = m.group(1).split("|", 1)[0].split("#", 1)[0].strip().replace("\\", "/")
            dest_cf = dest.casefold()
            dest_stem = dest_cf.rsplit("/", 1)[-1].removesuffix(".md")
            if dest_cf in target_keys or dest_stem in target_keys:
                matching_links.append(m)
        if not matching_links:
            continue
        if len(links) == 1:
            matched_snippets.append(f"{chunk['heading']} {text}")
            continue
        # Multiple links in the chunk: extract only sentences mentioning this target.
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            if any(m.group(0) in sentence for m in matching_links):
                matched_snippets.append(f"{chunk['heading']} {sentence}")
    return " ".join(matched_snippets)


def _order_note_slices(hits: list[SearchHit]) -> list[SearchHit]:
    """Order the slices of one note by lexical rank inside the note's positions."""
    positions: dict[str, list[int]] = defaultdict(list)
    for index, hit in enumerate(hits):
        positions[hit.memory_id].append(index)
    ordered = list(hits)
    for indexes in positions.values():
        if len(indexes) < 2:
            continue
        members = [hits[index] for index in indexes]
        scores = [hit.score for hit in members]
        members.sort(key=lambda hit: hit.ranks.get("lexical", 10**6))
        for index, score, hit in zip(indexes, scores, members):
            hit.score = score
            ordered[index] = hit
    return ordered


def _row_hit(row: sqlite3.Row, score: float, source: str, rank: int) -> SearchHit:
    return SearchHit(
        memory_id=row["memory_id"],
        source_id=row["source_id"],
        path=row["path"],
        title=row["title"],
        heading=row["heading"],
        text=row["text"],
        score=score,
        updated=row["updated"],
        review_after=row["review_after"],
        ranks={source: rank},
        signals={source: score},
        segment_id=str(row["chunk_id"]),
        segment_start=0,
        segment_end=len(str(row["text"])),
        slice_id=str(_row_value(row, "slice_id", "")),
        slice_kind=str(_row_value(row, "slice_kind", "fact")),
        slice_status=str(_row_value(row, "slice_status", "active")),
        slice_sha256=str(_row_value(row, "slice_sha256", "")),
        line_start=int(_row_value(row, "line_start", 0)),
        line_end=int(_row_value(row, "line_end", 0)),
    )


class RetrievalEngine:
    def __init__(
        self,
        settings: Settings,
        *,
        index_path: Path | None = None,
        graph_path: Path | None = None,
        generation_id: str | None = None,
    ):
        self.settings = settings
        self.generation_id = generation_id
        self.now = lambda: datetime.now(timezone.utc)
        self.index = MemoryIndex(settings, path=index_path)
        metadata = self.index.metadata()
        self.provider: EmbeddingProvider | None
        try:
            self.provider = resolve_provider(
                metadata.get("embedding_provider", "hashed"),
                model=metadata.get("embedding_model", ""),
                dimensions=int(
                    metadata.get(
                        "semantic_dimensions",
                        settings.semantic_dimensions,
                    )
                ),
            )
            self.provider_warning = ""
        except EmbeddingUnavailable as exc:
            # Lexical and graph retrieval still work; semantic is disabled
            # until the recorded provider is installed or the index rebuilt.
            self.provider = None
            self.provider_warning = (
                f"Semantic retrieval disabled: {exc}. "
                "Install the provider or run memory_sync to rebuild."
            )
        self.graph = MemoryGraph(
            graph_path or current_graph_path(settings),
            primary_source_id=settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in settings.retrieval_sources
            ),
        )
        self._scoped_paths_cache: dict[tuple[Any, ...], set[str]] = {}
        self._short_name_owners_cache: dict[str, set[str]] | None = None
        self._document_frequency_cache: dict[str, int] = {}

    def _plan(self, query: str, supplied: ScopeFilter | None) -> ScopeFilter:
        # Prose identifiers remain retrieval signals. Only explicit arguments
        # can narrow scope because many older notes have incomplete metadata.
        return copy.deepcopy(supplied) if supplied is not None else ScopeFilter()

    @query_stage("markdown_lexical")
    def _lexical(
        self, query: str, scope: ScopeFilter, limit: int
    ) -> list[SearchHit]:
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
            filter_chunk_status=True,
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        by_chunk: dict[str, sqlite3.Row] = {}
        with self.index.connection() as connection:
            for expression in fts_expressions(query):
                rows = connection.execute(
                    f"""
                WITH candidates AS (
                    SELECT c.*, d.identifiers_json, d.updated, d.review_after,
                           bm25(
                               chunks_fts, 0.0, 4.0, 2.0, 1.0, 7.0
                           ) AS lexical_score
                    FROM chunks_fts f
                    JOIN chunks c ON c.chunk_id = f.chunk_id
                    JOIN documents d USING(memory_id)
                    WHERE chunks_fts MATCH ?
                    {scope_clause}
                ), ranked AS (
                    SELECT *, row_number() OVER (
                        PARTITION BY memory_id
                        ORDER BY lexical_score, ordinal, chunk_id
                    ) AS document_rank
                    FROM candidates
                )
                SELECT * FROM ranked
                WHERE document_rank <= ?
                ORDER BY lexical_score
                LIMIT ?
                """,
                    [expression, *parameters, MAX_FUSION_SLICES_PER_DOC, limit * MAX_FUSION_SLICES_PER_DOC],
                ).fetchall()
                for row in rows:
                    key = str(row["chunk_id"])
                    prior = by_chunk.get(key)
                    if prior is None or float(row["lexical_score"]) < float(
                        prior["lexical_score"]
                    ):
                        by_chunk[key] = row
        sorted_rows = sorted(
            by_chunk.values(),
            key=lambda row: (float(row["lexical_score"]), str(row["chunk_id"])),
        )
        primary_rows: list[sqlite3.Row] = []
        secondary_rows: list[sqlite3.Row] = []
        seen_docs: dict[str, int] = defaultdict(int)
        for row in sorted_rows:
            memory_id = str(row["memory_id"])
            if memory_id not in seen_docs and len(seen_docs) >= limit:
                continue
            count = seen_docs[memory_id]
            if count >= MAX_FUSION_SLICES_PER_DOC:
                continue
            seen_docs[memory_id] = count + 1
            if count < MAX_SLICES_PER_DOC:
                primary_rows.append(row)
            else:
                secondary_rows.append(row)
        primary_scores = [float(row["lexical_score"]) for row in primary_rows]
        hits = [
            _row_hit(row, _lexical_score(row["lexical_score"]), "lexical", rank)
            for rank, row in enumerate(primary_rows, 1)
        ]
        for row in secondary_rows:
            interp_rank = bisect.bisect_left(primary_scores, float(row["lexical_score"])) + 1
            hits.append(
                _row_hit(row, _lexical_score(row["lexical_score"]), "lexical", interp_rank)
            )
        return hits

    @query_stage("markdown_semantic")
    def _semantic(
        self,
        query: str,
        scope: ScopeFilter,
        limit: int,
        *,
        details: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if self.provider is None:
            return []
        windows = query_windows(query)
        all_candidates: dict[str, tuple[Any, dict[int, float], float]] = {}
        backends: list[str] = []
        for window in windows:
            vector = self.provider.embed(window)
            candidates, backend = self.index.vector_candidates(
                scope,
                vector,
                limit,
                excluded_source_ids=self.settings.archive_source_ids,
            )
            backends.append(backend)
            for row, candidate in candidates:
                if (
                    scope.status == "active"
                    and str(_row_value(row, "slice_status", "active"))
                    in {"superseded", "archived"}
                ):
                    continue
                score = cosine_sparse(vector, candidate)
                key = str(row["chunk_id"])
                prior = all_candidates.get(key)
                if prior is None or score > prior[2]:
                    all_candidates[key] = (row, candidate, score)
        if details is not None:
            details["backend"] = "+".join(dict.fromkeys(backends))
            details["candidates"] = len(all_candidates)
            details["query_windows"] = len(windows)
            details["budget_exhausted"] = any(
                "budget-exhausted" in backend for backend in backends
            )
        by_memory: dict[str, list[tuple[float, str, Any]]] = defaultdict(list)
        for row, _candidate, score in all_candidates.values():
            if score <= 0:
                continue
            memory_id = str(row["memory_id"])
            by_memory[memory_id].append((score, str(row["chunk_id"]), row))
        scored: list[tuple[float, Any]] = []
        for items in by_memory.values():
            items.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for score, _chunk_id, row in items[:MAX_FUSION_SLICES_PER_DOC]:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        primary: list[tuple[float, Any]] = []
        secondary: list[tuple[float, Any]] = []
        seen_docs: dict[str, int] = defaultdict(int)
        for score, row in scored:
            if score <= 0:
                continue
            memory_id = str(row["memory_id"])
            if memory_id not in seen_docs and len(seen_docs) >= limit:
                continue
            count = seen_docs[memory_id]
            if count >= MAX_FUSION_SLICES_PER_DOC:
                continue
            seen_docs[memory_id] = count + 1
            if count < MAX_SLICES_PER_DOC:
                primary.append((score, row))
            else:
                secondary.append((score, row))
        primary_neg_scores = [-score for score, _ in primary]
        hits = [
            _row_hit(row, score, "semantic", rank)
            for rank, (score, row) in enumerate(primary, 1)
        ]
        for score, row in secondary:
            interp_rank = bisect.bisect_left(primary_neg_scores, -score) + 1
            hits.append(_row_hit(row, score, "semantic", interp_rank))
        return hits

    @query_stage("graph")
    def _graph(
        self,
        query: str,
        scope: ScopeFilter,
        seeds: list[SearchHit],
        limit: int,
    ) -> list[SearchHit]:
        allowed_paths = self._scoped_paths(scope)
        seed_scores: dict[str, float] = defaultdict(float)
        canonical_paths: dict[str, str] = {}
        for seed in seeds:
            key = seed.path.casefold()
            canonical_paths.setdefault(key, seed.path)
            for rank in seed.ranks.values():
                seed_scores[key] += 1.0 / (self.settings.rrf_k + rank)
        ranked_seeds = [
            canonical_paths[key]
            for key in sorted(
                seed_scores,
                key=lambda item: (-seed_scores[item], item),
            )[:20]
        ]
        ranked_paths = self.graph.rank(
            query,
            ranked_seeds,
            limit=limit,
            allowed_paths=allowed_paths,
            max_depth=self.settings.graph_depth,
        )
        if not ranked_paths:
            return []
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
            filter_chunk_status=True,
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        placeholders = ", ".join("?" for _ in ranked_paths)
        with self.index.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT c.*, d.updated, d.review_after FROM documents d
                JOIN chunks c USING(memory_id)
                WHERE d.path IN ({placeholders})
                {scope_clause}
                ORDER BY c.ordinal ASC
                """,
                [*ranked_paths, *parameters],
            ).fetchall()
        chunks_by_path: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in rows:
            chunks_by_path[str(row["path"]).casefold()].append(row)
        query_tokens = set(tokenize(query)) - STOPWORDS
        if not query_tokens:
            query_tokens = set(tokenize(query))
        results: list[SearchHit] = []
        for graph_rank, path in enumerate(ranked_paths, 1):
            doc_chunks = chunks_by_path.get(path.casefold())
            if not doc_chunks:
                continue
            best_row = doc_chunks[0]
            if query_tokens and len(doc_chunks) > 1:
                best_overlap = -1
                for candidate in doc_chunks:
                    chunk_tokens = set(
                        tokenize(f"{candidate['heading']} {candidate['text']}")
                    )
                    overlap = len(query_tokens & chunk_tokens)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_row = candidate
            results.append(
                _row_hit(best_row, 1.0 / graph_rank, "graph", graph_rank)
            )
        return results

    def _scoped_paths(self, scope: ScopeFilter) -> set[str]:
        cache_key = (
            scope.source_id,
            scope.root_scope,
            scope.record_type,
            scope.collection,
            scope.scope_kind,
            scope.scope_id,
            scope.repository,
            scope.project,
            scope.ticket,
            scope.status,
            scope.path_prefix,
            tuple(self.settings.archive_source_ids),
        )
        cached = self._scoped_paths_cache.get(cache_key)
        if cached is not None:
            return cached
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        with self.index.connection() as connection:
            paths = {
                str(row[0])
                for row in connection.execute(
                    f"SELECT d.path FROM documents d {where}",
                    parameters,
                )
            }
        self._scoped_paths_cache[cache_key] = paths
        return paths

    @staticmethod
    def _declared_target_keys(value: object) -> set[str]:
        target = str(value or "").strip()
        if target.startswith("[[") and target.endswith("]]"):
            target = target[2:-2]
        destination, separator, label = target.partition("|")
        destination = destination.strip().replace("\\", "/")
        keys = {
            destination.casefold(),
            destination.rsplit("/", 1)[-1].removesuffix(".md").casefold(),
        }
        if separator and label.strip():
            keys.add(label.strip().casefold())
        return {key for key in keys if key}

    @staticmethod
    def _supersedes_target_keys(value: object) -> set[str]:
        """Keys for a declared `supersedes` target: the full destination only.

        A bare label or file stem is not added here. A bare destination still
        matches a note, but only when that name is unique in the vault.
        """
        target = str(value or "").strip()
        if target.startswith("[[") and target.endswith("]]"):
            target = target[2:-2]
        destination = target.partition("|")[0].partition("#")[0]
        destination = destination.strip().replace("\\", "/").strip("/").casefold()
        if not destination:
            return set()
        return {destination, destination.removesuffix(".md")}

    def _fuse(
        self,
        rankings: dict[str, list[SearchHit]],
    ) -> list[SearchHit]:
        by_key: dict[tuple[str, str], SearchHit] = {}
        keys_by_memory: dict[str, list[tuple[str, str]]] = defaultdict(list)
        k = self.settings.rrf_k
        source_weights = dict(FUSION_WEIGHTS)
        # The normalization uses the nominal weights, so a score keeps the
        # same scale for every provider and the relevance gates stay calibrated.
        normalization_weights = dict(FUSION_WEIGHTS)
        if getattr(getattr(self, "provider", None), "name", "") == "hashed":
            # The hashed provider embeds the same words that the lexical
            # channel matches. It is a correlated copy of lexical evidence,
            # not an independent semantic vote, so it gets half a vote.
            source_weights["semantic"] = HASHED_SEMANTIC_WEIGHT
        semantic_configured = (
            self.provider is not None
            if hasattr(self, "provider")
            else "semantic" in rankings
        )
        graph_configured = (
            getattr(self, "graph", None) is not None
            if hasattr(self, "graph")
            else "graph" in rankings
        )
        configured_sources = ["lexical"]
        if semantic_configured:
            configured_sources.append("semantic")
        if graph_configured:
            configured_sources.append("graph")
        for source in rankings:
            if source not in source_weights and source not in configured_sources:
                configured_sources.append(source)
        max_rrf = (
            sum(
                normalization_weights.get(source, 1.0) / (k + 1)
                for source in configured_sources
            )
            if configured_sources
            else 1.0
        )
        ordered_sources = [
            *(source for source in rankings if source != "graph"),
            *(["graph"] if "graph" in rankings else []),
        ]
        for source in ordered_sources:
            hits = rankings[source]
            weight = source_weights.get(source, 1.0)
            for pos, hit in enumerate(hits, 1):
                rank = hit.ranks.get(source, pos)
                seg_key = hit.segment_id or f"{hit.heading}\n{hit.text}"
                key = (hit.memory_id, seg_key)
                if (
                    source == "graph"
                    and key not in by_key
                    and hit.memory_id in keys_by_memory
                ):
                    key = max(
                        keys_by_memory[hit.memory_id],
                        key=lambda existing_key: by_key[existing_key].score,
                    )
                fused = by_key.get(key)
                if fused is None:
                    fused = SearchHit(
                        memory_id=hit.memory_id,
                        source_id=hit.source_id,
                        path=hit.path,
                        title=hit.title,
                        heading=hit.heading,
                        text=hit.text,
                        score=0.0,
                        updated=hit.updated,
                        review_after=hit.review_after,
                        segment_id=hit.segment_id,
                        segment_start=hit.segment_start,
                        segment_end=hit.segment_end,
                        slice_id=hit.slice_id,
                        slice_kind=hit.slice_kind,
                        slice_status=hit.slice_status,
                        slice_sha256=hit.slice_sha256,
                        line_start=hit.line_start,
                        line_end=hit.line_end,
                    )
                    by_key[key] = fused
                    keys_by_memory[hit.memory_id].append(key)
                if source in fused.ranks:
                    fused.signals[source] = max(
                        fused.signals.get(source, 0.0), hit.score
                    )
                    continue
                fused.score += weight / (k + rank)
                fused.ranks[source] = rank
                fused.signals[source] = hit.score
        for fused in by_key.values():
            fused.score = min(1.0, max(0.0, fused.score / max_rrf))
        return list(by_key.values())

    def _content_hashes_for_memories(
        self, memory_ids: list[str]
    ) -> dict[str, tuple[str, str]]:
        """Map memory_id to (legacy whole-file hash, normalized body hash)."""
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        with self.index.connection() as connection:
            rows = connection.execute(
                f"SELECT memory_id, content_hash, body FROM documents WHERE memory_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        return {
            str(row["memory_id"]): (
                str(row["content_hash"]),
                note_body_hash(str(row["body"] or "")),
            )
            for row in rows
        }

    @property
    def _note_text_cache(self) -> OrderedDict[tuple[str, bool], str]:
        cache: OrderedDict[tuple[str, bool], str] | None = self.__dict__.get(
            "_note_text_lru"
        )
        if cache is None:
            cache = OrderedDict()
            self.__dict__["_note_text_lru"] = cache
        return cache

    def _load_note_slices(
        self, memory_ids: list[str], *, active_slices_only: bool = True
    ) -> None:
        """Read the slice text of the notes that are not in the cache.

        One query reads all of them, in place of one query for each note.
        The cache is a bounded LRU cache. A load never removes a note of the
        same load, so the caller can read each of them after the load.

        With ``active_slices_only``, a superseded or archived slice does not
        count, as in active retrieval (see ``scope_sql``).
        """
        cache = self._note_text_cache
        requested = list(dict.fromkeys(memory_ids))
        missing = [
            memory_id
            for memory_id in requested
            if (memory_id, active_slices_only) not in cache
        ]
        if missing:
            status_clause = (
                "AND slice_status NOT IN ('superseded', 'archived') "
                if active_slices_only
                else ""
            )
            parts: dict[str, list[str]] = {memory_id: [] for memory_id in missing}
            with self.index.connection() as connection:
                rows = connection.execute(
                    "SELECT memory_id, title, heading, text, identifiers FROM chunks "
                    f"WHERE memory_id IN ({', '.join('?' for _ in missing)}) "
                    f"{status_clause}ORDER BY memory_id, ordinal",
                    missing,
                ).fetchall()
            for row in rows:
                parts[str(row["memory_id"])].extend(
                    str(row[key] or "")
                    for key in ("title", "heading", "text", "identifiers")
                )
            for memory_id, values in parts.items():
                cache[(memory_id, active_slices_only)] = " ".join(values)
        for memory_id in requested:
            cache.move_to_end((memory_id, active_slices_only))
        # The notes of this load are at the end, so they stay.
        while len(cache) > max(NOTE_TEXT_CACHE_SIZE, len(requested)):
            cache.popitem(last=False)

    def _note_text(self, hit: SearchHit, *, active_slices_only: bool = True) -> str:
        """Return the text of every eligible indexed slice of the hit's note.

        One engine reads one index snapshot, so the engine keeps the slice
        text of recent notes. The search and the reranked answer status then
        read the chunks of a note once. With ``active_slices_only`` (the
        default, as for a recall of active memory), a superseded or archived
        slice does not count.
        """
        cache = self._note_text_cache
        key = (hit.memory_id, active_slices_only)
        slices = cache.get(key)
        if slices is None:
            self._load_note_slices(
                [hit.memory_id], active_slices_only=active_slices_only
            )
            slices = cache[key]
        else:
            cache.move_to_end(key)
        return " ".join((hit.memory_id, hit.path, hit.title, hit.heading, hit.text, slices))

    def note_text_for(self, scope: ScopeFilter | None) -> Callable[[SearchHit], str]:
        """Return the note text function for the slice eligibility of a scope.

        A recall of active memory reads only active slices. A recall with
        another status reads every slice, as retrieval does.
        """
        active_only = scope is None or scope.status == "active"
        return functools.partial(self._note_text, active_slices_only=active_only)

    def _query_term_idf(self, terms: list[str]) -> dict[str, float]:
        """Return the BM25+ IDF of each query term over the active notes.

        A note holds a term when it holds the term or a word with the same
        light stem, as in ``_idf_coverage``. Only active notes outside the
        archive sources count. One engine reads one index snapshot, so the
        engine keeps the document frequencies of earlier queries. A query
        whose terms are all in that cache does not open the index.
        """
        cache: dict[str, int] | None = getattr(self, "_document_frequency_cache", None)
        if cache is None or len(cache) > DOCUMENT_FREQUENCY_CACHE_SIZE:
            cache = {}
            self._document_frequency_cache = cache
        missing = [term for term in terms if term not in cache]
        if missing or "" not in cache:
            with self.index.connection() as connection:
                cache.update(self._document_frequencies(connection, missing))
        return {term: _bm25_plus_idf(cache[""], cache[term]) for term in terms}

    def _document_frequencies(
        self, connection: sqlite3.Connection, terms: list[str]
    ) -> dict[str, int]:
        """Return the active note count (key "") and the frequency of each term."""
        archive = tuple(self.settings.archive_source_ids)
        active = "d.status = 'active'"
        parameters: list[Any] = []
        if archive:
            active += f" AND d.source_id NOT IN ({', '.join('?' for _ in archive)})"
            parameters.extend(archive)
        # A term counts only in an eligible slice, as in active retrieval: a
        # superseded or archived slice of an active note does not count.
        eligible = f"{active} AND c.slice_status NOT IN ('superseded', 'archived')"
        result = {
            "": int(
                connection.execute(
                    f"SELECT COUNT(*) FROM documents d WHERE {active}", parameters
                ).fetchone()[0]
            )
        }
        expressions: dict[str, str] = {}
        # A word of three or more letters can share its light stem with a
        # longer word, such as "listen" and "listens". Other terms match
        # only themselves.
        stemmed = [term for term in terms if len(term) >= 3 and term.isalpha()]
        if stemmed:
            connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.chunks_fts_terms "
                "USING fts5vocab(main, chunks_fts, row)"
            )
        for term in terms:
            if term not in stemmed:
                expressions[term] = _quoted_fts_term(term)
                continue
            stem = _light_stem(term)
            # Every word with the light stem of the term starts with that stem.
            words = [term] + [
                str(row[0])
                for row in connection.execute(
                    "SELECT term FROM temp.chunks_fts_terms WHERE term >= ? AND term < ?",
                    (stem, stem + "\U0010ffff"),
                )
                if str(row[0]) != term and _light_stem(str(row[0])) == stem
            ]
            expressions[term] = " OR ".join(
                _quoted_fts_term(word) for word in words[:DOCUMENT_FREQUENCY_MAX_WORDS]
            )
        # One statement counts the notes of every term.
        pending = list(expressions)
        for start in range(0, len(pending), DOCUMENT_FREQUENCY_BATCH):
            batch = pending[start : start + DOCUMENT_FREQUENCY_BATCH]
            statement = " UNION ALL ".join(
                f"SELECT {index} AS position, COUNT(DISTINCT c.memory_id) "
                "FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id "
                "JOIN documents d ON d.memory_id = c.memory_id "
                f"WHERE chunks_fts MATCH ? AND {eligible}"
                for index in range(len(batch))
            )
            values: list[Any] = []
            for term in batch:
                values.append(expressions[term])
                values.extend(parameters)
            try:
                rows = connection.execute(statement, values).fetchall()
            except sqlite3.OperationalError:
                rows = []
                for index, term in enumerate(batch):
                    try:
                        count = connection.execute(
                            "SELECT COUNT(DISTINCT c.memory_id) FROM chunks_fts f "
                            "JOIN chunks c ON c.chunk_id = f.chunk_id "
                            "JOIN documents d ON d.memory_id = c.memory_id "
                            f"WHERE chunks_fts MATCH ? AND {eligible}",
                            [expressions[term], *parameters],
                        ).fetchone()[0]
                    except sqlite3.OperationalError:
                        count = 0
                    rows.append((index, count))
            for position, count in rows:
                result[batch[int(position)]] = int(count)
        return result

    def _answerability(
        self,
        query: str,
        top: SearchHit,
        note_text: str,
        vocabulary: tuple[set[str], set[str]],
        pool: list[SearchHit],
        excluded_ids: set[str],
        *,
        exact: bool = False,
    ) -> dict[str, Any]:
        """Return the answer score of the first result and its parts.

        The score has three language-independent parts:

        - idf_coverage: the share of the query term weight that the note
          holds. Each query term has its BM25+ IDF over the notes as weight,
          so a common word adds almost nothing and a rare word adds much. A
          term that no note holds has the weight 0.
        - title_idf_coverage: the same share for the note title.
        - margin: the score lead of the first result over the first result
          of a different note. Without such a result the margin is 0, so a
          scope with one note does not get a free lead.

        An exact match decides the status without the score, so the score
        parts are None and the index is not read for them.
        """
        tokens, _ = vocabulary
        unmatched = _unmatched_identifiers_in(query, note_text.casefold())
        if exact:
            return {
                "score": None,
                "idf_coverage": None,
                "title_idf_coverage": None,
                "margin": None,
                "unmatched_identifiers": unmatched,
            }
        idf = self._query_term_idf(list(dict.fromkeys(tokenize(query))))
        idf_coverage = _idf_coverage(idf, *vocabulary)
        title_coverage = _idf_coverage(idf, *_document_vocabulary(top.title))
        runner_up = next(
            (hit for hit in pool if hit.memory_id not in excluded_ids),
            None,
        )
        margin = top.score - runner_up.score if runner_up is not None else 0.0
        score = (
            idf_coverage
            + ANSWER_TITLE_WEIGHT * title_coverage
            + ANSWER_MARGIN_WEIGHT * max(0.0, margin)
        )
        return {
            "score": round(score, 6),
            "idf_coverage": round(idf_coverage, 6),
            "title_idf_coverage": round(title_coverage, 6),
            "margin": round(margin, 6),
            "unmatched_identifiers": unmatched,
        }

    def is_narrow_scope(self, scope: ScopeFilter | None) -> bool:
        """Return ``is_narrow_scope`` with the source IDs of this engine."""
        return is_narrow_scope(scope, self._source_ids())

    def _source_ids(self) -> tuple[str, ...]:
        return (
            self.settings.primary_source_id,
            *(source.source_id for source in self.settings.memory_sources),
        )

    def scoped_union(
        self,
        query: str,
        results: list[SearchHit],
        *,
        pool: list[SearchHit] | None = None,
        excluded_ids: set[str] | frozenset[str] = frozenset(),
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any] | None:
        """Return the scoped union answer parts of a result list.

        See ``scoped_union_parts``. The IDF weights and the note texts come
        from the index snapshot of this engine. One query reads the slices
        of the candidate notes that are not in the cache. The slice
        eligibility follows the status of ``scope`` (see ``note_text_for``).
        """
        if not results or results[0].evidence_class != "distilled":
            return None
        candidates = list(
            dict.fromkeys(
                hit.memory_id for hit in results if hit.evidence_class == "distilled"
            )
        )[:SCOPED_UNION_MAX_NOTES]
        active_only = scope is None or scope.status == "active"
        self._load_note_slices(candidates, active_slices_only=active_only)
        idf = self._query_term_idf(list(dict.fromkeys(tokenize(query))))
        return scoped_union_parts(
            query,
            results,
            idf=idf,
            note_text=self.note_text_for(scope),
            pool=pool,
            excluded_ids=excluded_ids,
        )

    def _rerank(
        self,
        query: str,
        hits: list[SearchHit],
        limit: int,
        *,
        feedback_rollups: dict[tuple[str, str], FeedbackRollup] | None = None,
        content_hashes: dict[str, tuple[str, str]] | None = None,
    ) -> list[SearchHit]:
        return self._rerank_hits(
            query,
            hits,
            limit,
            self.now(),
            feedback_rollups=feedback_rollups,
            content_hashes=content_hashes,
            feedback_enabled=self.settings.feedback_ranking_enabled,
            chunk_identifiers=(
                self._chunk_identifiers(hits) if query_identifiers(query) else None
            ),
        )

    def _chunk_identifiers(self, hits: list[SearchHit]) -> dict[str, str]:
        """Return the indexed identifiers of each hit chunk."""
        chunk_ids = list(dict.fromkeys(hit.segment_id for hit in hits if hit.segment_id))
        if not chunk_ids or getattr(self, "index", None) is None:
            return {}
        placeholders = ", ".join("?" for _ in chunk_ids)
        try:
            with self.index.connection() as connection:
                rows = connection.execute(
                    f"SELECT chunk_id, identifiers FROM chunks WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                ).fetchall()
        except sqlite3.OperationalError:
            return {}
        return {str(row[0]): str(row[1] or "") for row in rows}

    @staticmethod
    def _rerank_hits(
        query: str,
        hits: list[SearchHit],
        limit: int,
        now: datetime,
        *,
        feedback_rollups: dict[tuple[str, str], FeedbackRollup] | None = None,
        content_hashes: dict[str, tuple[str, str]] | None = None,
        feedback_enabled: bool = False,
        chunk_identifiers: dict[str, str] | None = None,
    ) -> list[SearchHit]:
        query_casefold = query.casefold()
        cleaned_phrase = query_casefold.strip('"')
        query_tokens = set(tokenize(query))
        content_query = query_tokens - STOPWORDS
        # Inside quotes, the complete phrase must match, not an identifier of it.
        identifiers = query_identifiers(_QUOTED_SPAN_RE.sub(" ", query))
        phrases = [cleaned_phrase, *_quoted_phrases(query)]
        for hit in hits:
            searchable = f"{hit.memory_id} {hit.path} {hit.title} {hit.heading} {hit.text} {hit.author_name}".casefold()
            title = hit.title.casefold()
            # The lexical index files a chunk under declared frontmatter
            # identifiers too, so they are exact evidence for that chunk.
            indexed_ids = (chunk_identifiers or {}).get(hit.segment_id or "", "")
            texts = [searchable, *indexed_ids.splitlines()]
            matched_ids = _matching_identifiers(query, texts, identifiers)
            if matched_ids:
                hit.score += 0.15
                # The reason keeps the spelling of the query.
                hit.reasons.append(f"exact identifier: {', '.join(matched_ids)}")
                if any(
                    identifier_in(identifier, title) or identifier_in(identifier, hit.path)
                    for identifier in matched_ids
                ):
                    hit.score += 0.06
                    hit.reasons.append("identifier in title or path")
            if any(len(phrase) >= 4 and _holds_phrase(phrase, texts) for phrase in phrases):
                hit.score += 0.08
                hit.reasons.append("exact phrase")
            title_tokens = set(tokenize(title))
            title_overlap = len(content_query & title_tokens)
            if title_overlap:
                hit.score += min(0.04, title_overlap * 0.01)
                hit.reasons.append("title match")
            if hit.heading:
                heading_tokens = set(tokenize(hit.heading)) - title_tokens
                h_exact, h_stem = _matched_query_terms(content_query, heading_tokens)
                heading_overlap = len(h_exact) + 0.75 * len(h_stem)
                if heading_overlap > 0 and heading_tokens:
                    heading_precision = heading_overlap / len(heading_tokens)
                    hit.score += min(0.03, 0.02 * heading_precision)
                    hit.reasons.append("heading match")
            if "lexical" in hit.ranks and "semantic" in hit.ranks:
                hit.score += 0.03
                hit.reasons.append("lexical-semantic agreement")
            if "graph" in hit.ranks:
                hit.reasons.append("graph relationship signal")
            base_relevance = hit.score
            content_overlap = len(content_query & set(tokenize(searchable)))
            hit.signals["query_coverage"] = (
                content_overlap / len(content_query) if content_query else 0.0
            )
            # Freshness is a tiebreaker, not a relevance signal: the cap sits
            # below every exact-match bonus so it only reorders near-equals.
            updated_at = _parse_utc(hit.updated)
            if updated_at is not None:
                age_days = max(
                    0.0, (now - updated_at).total_seconds() / 86400.0
                )
                freshness = FRESHNESS_CAP * 0.5 ** (
                    age_days / FRESHNESS_HALF_LIFE_DAYS
                )
                hit.score += freshness
                hit.signals["freshness"] = freshness
                if freshness > 0.015:
                    hit.reasons.append("recently updated")
            review_at = _parse_utc(hit.review_after)
            if review_at is not None and review_at < now:
                hit.score -= REVIEW_OVERDUE_PENALTY
                hit.reasons.append("review overdue")
            if feedback_enabled and feedback_rollups:
                rollup = _lookup_feedback_rollup(feedback_rollups, hit)
                if rollup is not None:
                    legacy_hash, body_hash = (content_hashes or {}).get(
                        hit.memory_id, ("", "")
                    )
                    reference = rollup.last_contradicted_hash or ""
                    # Compare like with like: new document-level feedback
                    # stores a normalized body hash; older rows and slice
                    # feedback store a raw file or slice digest.
                    if reference.startswith(BODY_HASH_PREFIX):
                        current_hash = body_hash or None
                    elif rollup.slice_id and hit.slice_sha256:
                        current_hash = hit.slice_sha256
                    else:
                        current_hash = legacy_hash or None
                    delta, fb_reasons = compute_feedback_adjustment(
                        rollup,
                        relevance_score=base_relevance,
                        current_content_hash=current_hash,
                        enabled=True,
                    )
                    hit.signals["feedback_delta"] = delta
                    if delta != 0.0:
                        hit.score += delta
                        if delta > 0.0:
                            hit.reasons.append("verified by feedback")
                        else:
                            hit.reasons.append("flagged by feedback")
                        for reason in fb_reasons:
                            if reason not in hit.reasons:
                                hit.reasons.append(reason)
            hit.score = max(0.0, hit.score)
        ranked = sorted(
            hits,
            key=lambda hit: (hit.score, -min(hit.ranks.values()), hit.title.casefold()),
            reverse=True,
        )
        capped: list[SearchHit] = []
        per_doc: dict[str, int] = defaultdict(int)
        for hit in ranked:
            if per_doc[hit.memory_id] >= MAX_SLICES_PER_DOC:
                continue
            per_doc[hit.memory_id] += 1
            capped.append(hit)
            if len(capped) >= limit:
                break
        # Note-level signals (title, freshness, graph, a broad preface) are
        # the same for every slice of a note. The lexical rank tells which
        # section holds the query terms, so it orders the slices of one note.
        return _order_note_slices(capped)

    def _redirect_superseded(
        self,
        hits: list[SearchHit],
        scope: ScopeFilter | None = None,
        *,
        query: str = "",
        feedback_rollups: dict[tuple[str, str], FeedbackRollup] | None = None,
    ) -> list[SearchHit]:
        """Resolve superseded_by and reverse supersedes links to active successors."""
        if not hits:
            return hits
        active_scope = copy.deepcopy(scope) if scope is not None else ScopeFilter()
        if active_scope.status in {"superseded", "archived", "needs-review"}:
            return hits
        chain_scope = copy.deepcopy(active_scope)
        chain_scope.status = ""
        excluded = self.settings.archive_source_ids
        where, scope_params = scope_sql(
            chain_scope,
            excluded_source_ids=excluded,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        with self.index.connection() as connection:
            # Build reverse supersedes map across all statuses within scope so chains
            # like A <- B (superseded) <- C (active) resolve cleanly to C.
            reverse_rows = connection.execute(
                f"""
                SELECT d.memory_id, d.supersedes_json
                FROM documents d
                WHERE d.supersedes_json != '[]'
                  {scope_clause}
                ORDER BY d.updated DESC, d.memory_id ASC
                """,
                scope_params,
            ).fetchall()
            reverse_map: dict[str, str] = {}
            for row in reverse_rows:
                successor_id = str(row["memory_id"])
                try:
                    targets = json.loads(str(row["supersedes_json"]))
                except (TypeError, ValueError):
                    continue
                for target in targets:
                    for key in self._supersedes_target_keys(target):
                        reverse_map.setdefault(key, successor_id)

            # Short names (a file stem, a partial path, or a title) identify a
            # note only when exactly one note has that name. Without this,
            # superseding [[proj-a/README]] or [[README]] hijacks every README.
            short_name_owners: dict[str, set[str]] = {}
            if reverse_map:
                cached = getattr(self, "_short_name_owners_cache", None)
                if cached is None:
                    owners: dict[str, set[str]] = defaultdict(set)
                    for row in connection.execute(
                        "SELECT memory_id, path, title FROM documents"
                    ):
                        owner = str(row["memory_id"])
                        for key in _short_name_keys(
                            str(row["path"]), str(row["title"])
                        ):
                            owners[key].add(owner)
                    cached = dict(owners)
                    self._short_name_owners_cache = cached
                short_name_owners = cached

            hit_ids = list(dict.fromkeys(hit.memory_id for hit in hits))
            placeholders = ", ".join("?" for _ in hit_ids)
            superseded_by_map = {
                str(row["memory_id"]): str(row["superseded_by"] or "").strip()
                for row in connection.execute(
                    f"SELECT memory_id, superseded_by FROM documents WHERE memory_id IN ({placeholders})",
                    hit_ids,
                ).fetchall()
            }

        def _identity_keys(memory_id: str, path: str, title: str) -> set[str]:
            relative = path.split("/", 1)[-1] if "/" in path else path
            keys = {memory_id.casefold()}
            for full in (path.casefold(), relative.casefold()):
                keys.update({full, full.removesuffix(".md")})
            keys.update(
                key
                for key in _short_name_keys(path, title)
                if short_name_owners.get(key) == {memory_id}
            )
            return {k for k in keys if k}

        def _resolve_target(target: str) -> dict[str, object] | None:
            cleaned = target.strip()
            if cleaned.startswith("[[") and cleaned.endswith("]]"):
                cleaned = cleaned[2:-2].split("|", 1)[0].strip()
            if not cleaned:
                return None
            doc = self.index.document(
                cleaned,
                chain_scope,
                excluded_source_ids=excluded,
            )
            if doc is None and "#" in cleaned:
                doc_part = cleaned.split("#", 1)[0].strip()
                if doc_part:
                    doc = self.index.document(
                        doc_part,
                        chain_scope,
                        excluded_source_ids=excluded,
                    )
            return doc

        def _feedback_superseded_by(
            memory_id: str,
            hit_obj: SearchHit | None = None,
        ) -> str:
            if not feedback_rollups:
                return ""
            rollup = (
                _lookup_feedback_rollup(feedback_rollups, hit_obj)
                if hit_obj is not None
                else feedback_rollups.get((memory_id, ""))
            )
            if (
                rollup is not None
                and rollup.status == "superseded"
                and rollup.superseded_by
            ):
                return rollup.superseded_by.strip()
            return ""

        def _find_successor(hit: SearchHit) -> tuple[dict[str, object] | None, str]:
            visited: set[str] = {hit.memory_id}
            current_id = hit.memory_id
            current_path = hit.path
            current_title = hit.title
            current_superseded_by = (
                superseded_by_map.get(hit.memory_id, "")
                or _feedback_superseded_by(hit.memory_id, hit)
            )
            final_doc: dict[str, object] | None = None
            target_slice_hint = ""

            for _ in range(10):
                next_doc: dict[str, object] | None = None
                if current_superseded_by:
                    if "#" in current_superseded_by:
                        target_slice_hint = current_superseded_by
                    next_doc = _resolve_target(current_superseded_by)
                if next_doc is None and reverse_map:
                    keys = _identity_keys(current_id, current_path, current_title)
                    for key in keys:
                        successor_id = reverse_map.get(key)
                        if not successor_id or successor_id == current_id:
                            continue
                        if successor_id in visited:
                            return None, ""
                        next_doc = self.index.document(
                            successor_id,
                            chain_scope,
                            excluded_source_ids=excluded,
                        )
                        if next_doc is not None:
                            break
                if next_doc is None:
                    break
                next_id = str(next_doc["memory_id"])
                if next_id in visited:
                    return None, ""
                visited.add(next_id)
                final_doc = next_doc
                current_id = next_id
                current_path = str(next_doc["path"])
                current_title = str(next_doc["title"])
                current_superseded_by = (
                    str(next_doc.get("superseded_by") or "").strip()
                    or _feedback_superseded_by(next_id)
                )
            else:
                return None, ""

            if final_doc is not None and str(final_doc.get("status", "")) == "active":
                return final_doc, target_slice_hint
            return None, ""

        query_tokens = set(tokenize(query)) - STOPWORDS
        if not query_tokens and query:
            query_tokens = set(tokenize(query))
        cleaned_phrase = query.strip().casefold().strip('"')
        query_ids = query_identifiers(_QUOTED_SPAN_RE.sub(" ", query))

        redirected: list[SearchHit] = []
        seen_keys: set[tuple[str, str]] = set()
        seen_memory_ids: set[str] = set()
        seen_redirected_ids: set[str] = set()
        for hit in hits:
            successor, target_slice_hint = _find_successor(hit)
            if successor is None:
                if hit.memory_id in seen_redirected_ids:
                    continue
                hit_key = (hit.memory_id, hit.segment_id or hit.heading)
                if hit_key not in seen_keys:
                    seen_keys.add(hit_key)
                    seen_memory_ids.add(hit.memory_id)
                    redirected.append(hit)
                continue
            successor_id = str(successor["memory_id"])
            if successor_id in seen_memory_ids or successor_id in seen_redirected_ids:
                continue
            seen_memory_ids.add(successor_id)
            seen_redirected_ids.add(successor_id)
            all_chunks = self.index.chunks_for_memories([successor_id]).get(successor_id, [])
            active_chunks = [
                c
                for c in all_chunks
                if str(_row_value(c, "slice_status", "active"))
                not in {"superseded", "archived"}
            ]
            chunks = active_chunks or all_chunks
            selected_chunk = chunks[0] if chunks else None
            if target_slice_hint and chunks:
                hint_match = next(
                    (
                        c
                        for c in chunks
                        if str(_row_value(c, "slice_id", "")) == target_slice_hint
                    ),
                    None,
                )
                if hint_match is not None:
                    selected_chunk = hint_match
            elif query_tokens and len(chunks) > 1:
                best_overlap = -1
                for candidate in chunks:
                    chunk_tokens = set(
                        tokenize(f"{candidate['heading']} {candidate['text']}")
                    )
                    overlap = len(query_tokens & chunk_tokens)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        selected_chunk = candidate
            heading = str(selected_chunk["heading"]) if selected_chunk else ""
            text = str(selected_chunk["text"]) if selected_chunk else str(successor["body"])
            segment_id = str(selected_chunk["chunk_id"]) if selected_chunk else None
            seen_keys.add((successor_id, segment_id or heading))
            successor_searchable = (
                f"{successor_id} {successor['path']} {successor['title']} {heading} {text}"
            ).casefold()
            successor_title_path = f"{successor['title']} {successor['path']}".casefold()
            reasons: list[str] = []
            for reason in hit.reasons:
                if reason == "flagged by feedback" or reason.startswith("superseded by "):
                    continue
                if reason.startswith("exact identifier"):
                    matched_ids = _matching_identifiers(query, [successor_searchable], query_ids)
                    if matched_ids:
                        reasons.append(f"exact identifier: {', '.join(matched_ids)}")
                    continue
                if reason == "identifier in title or path":
                    if any(
                        identifier_in(identifier, successor_title_path)
                        for identifier in query_ids
                    ):
                        reasons.append(reason)
                    continue
                if reason == "exact phrase":
                    if (
                        len(cleaned_phrase) >= 4
                        and phrase_in(cleaned_phrase, successor_searchable)
                    ):
                        reasons.append(reason)
                    continue
                reasons.append(reason)
            if "redirected from superseded note" not in reasons:
                reasons.append("redirected from superseded note")
            redirected.append(
                SearchHit(
                    memory_id=successor_id,
                    source_id=str(successor["source_id"]),
                    path=str(successor["path"]),
                    title=str(successor["title"]),
                    heading=heading,
                    text=text,
                    score=hit.score,
                    updated=str(successor.get("updated") or ""),
                    review_after=str(successor.get("review_after") or ""),
                    ranks=dict(hit.ranks),
                    signals=dict(hit.signals),
                    reasons=reasons,
                    segment_id=segment_id,
                    segment_start=0,
                    segment_end=len(text),
                    slice_id=str(_row_value(selected_chunk, "slice_id", ""))
                    if selected_chunk is not None
                    else "",
                    slice_kind=str(_row_value(selected_chunk, "slice_kind", "fact"))
                    if selected_chunk is not None
                    else "fact",
                    slice_status=str(_row_value(selected_chunk, "slice_status", "active"))
                    if selected_chunk is not None
                    else "active",
                    slice_sha256=str(_row_value(selected_chunk, "slice_sha256", ""))
                    if selected_chunk is not None
                    else "",
                    line_start=int(_row_value(selected_chunk, "line_start", 0))
                    if selected_chunk is not None
                    else 0,
                    line_end=int(_row_value(selected_chunk, "line_end", 0))
                    if selected_chunk is not None
                    else 0,
                )
            )
        return redirected

    @staticmethod
    def _format_chunk_text(chunk: sqlite3.Row) -> str:
        heading = str(chunk["heading"] or "").strip()
        text = str(chunk["text"] or "").strip()
        if not heading:
            return text
        first_line = text.splitlines()[0].strip() if text else ""
        if first_line.startswith("#"):
            first_heading = first_line.lstrip("#").strip()
            if (
                first_heading == heading
                or heading.startswith(f"{first_heading} … ")
                or first_line.startswith("## ")
            ):
                return text
        return f"## {heading}\n{text}".strip()

    def _bridge_expand(
        self,
        query: str,
        hits: list[SearchHit],
        scope: ScopeFilter,
        limit: int,
    ) -> list[SearchHit]:
        """Two-stage multi-hop bridge expansion over direct note-to-note links."""
        if not hits:
            return hits
        content_query = _coverage_terms(query)
        if len(content_query) < 3:
            return hits
        top = hits[0]
        if top.score < 0.45:
            return hits
        top_has_exact = any(
            reason.startswith(("exact identifier", "exact phrase"))
            for reason in top.reasons
        )
        if top_has_exact:
            return hits

        # Select up to 3 distinct top-ranked seed documents with strong lexical/semantic signal.
        seeds: list[SearchHit] = []
        seen_seed_docs: set[str] = set()
        for hit in hits:
            if hit.memory_id in seen_seed_docs:
                continue
            if hit.score < 0.45:
                continue
            if "lexical" not in hit.ranks and "semantic" not in hit.ranks:
                continue
            seen_seed_docs.add(hit.memory_id)
            seeds.append(hit)
            if len(seeds) >= 3:
                break
        if not seeds:
            return hits

        allowed_paths = self._scoped_paths(scope)
        seed_chunks_map = self.index.chunks_for_memories([s.memory_id for s in seeds])

        # Collect direct note-to-note neighbors from incomplete seed bridges.
        neighbor_edges: dict[str, list[tuple[SearchHit, dict[str, Any], set[str], str]]] = defaultdict(list)
        for seed in seeds:
            seed_doc_chunks = seed_chunks_map.get(seed.memory_id, [])
            preface_text = next(
                (
                    str(c["text"] or "")
                    for c in seed_doc_chunks
                    if int(c["ordinal"]) == 0 and not str(c["heading"] or "")
                ),
                "",
            )
            seed_raw = f"{seed.title} {seed.heading} {seed.text} {preface_text}"
            seed_slice_tokens = set(tokenize(seed_raw)) | set(compound_subtokens(seed_raw))
            seed_exact, seed_stem = _matched_query_terms(content_query, seed_slice_tokens)
            seed_covered = seed_exact | seed_stem
            if not seed_covered:
                if "redirected from superseded note" not in seed.reasons:
                    continue
                residual = set(content_query)
            else:
                residual = content_query - seed_covered
            if not residual:
                continue
            if len(seed_covered) / len(content_query) >= 0.75:
                continue
            direct = self.graph.direct_note_neighbors(
                seed.path,
                allowed_paths=allowed_paths,
            )
            if not direct:
                continue
            for nb in direct:
                nb_path = nb["path"]
                ctx_text = _wikilink_context_text(
                    seed_doc_chunks,
                    nb["label"],
                    nb_path,
                )
                neighbor_edges[nb_path].append((seed, nb, residual, ctx_text))

        if not neighbor_edges:
            return hits

        where, parameters = scope_sql(
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
            filter_chunk_status=True,
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        nb_paths = list(neighbor_edges.keys())
        placeholders = ", ".join("?" for _ in nb_paths)
        with self.index.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT c.*, d.updated, d.review_after FROM documents d
                JOIN chunks c USING(memory_id)
                WHERE d.path IN ({placeholders})
                {scope_clause}
                ORDER BY c.ordinal ASC
                """,
                [*nb_paths, *parameters],
            ).fetchall()
        chunks_by_path: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in rows:
            chunks_by_path[str(row["path"])].append(row)

        existing_by_key: dict[tuple[str, str], SearchHit] = {
            (hit.memory_id, hit.segment_id or hit.heading): hit
            for hit in hits
        }
        existing_by_memory: dict[str, list[SearchHit]] = defaultdict(list)
        for hit in hits:
            existing_by_memory[hit.memory_id].append(hit)

        added: list[SearchHit] = []
        for nb_path, edge_records in neighbor_edges.items():
            nb_chunks = chunks_by_path.get(nb_path)
            if not nb_chunks:
                continue
            best_score = 0.0
            best_row: sqlite3.Row | None = None
            best_detail: tuple[float, float, str] = (0.0, 0.0, "")

            for seed, nb_info, residual, ctx_text in edge_records:
                ctx_tokens = set(tokenize(ctx_text)) if ctx_text else set()
                ctx_exact, ctx_stem = _matched_query_terms(residual, ctx_tokens)
                ctx_weight = (len(ctx_exact) + 0.75 * len(ctx_stem)) / len(content_query)
                anchor_slug = slugify_heading(nb_info.get("anchor", "")) if nb_info.get("anchor") else ""

                # Document-level residual coverage across the neighbor's chunks
                # (e.g. preface has "Owns [[Quillon]]" and #Contact has "Backup:").
                doc_tokens = set(
                    tokenize(
                        " ".join(
                            f"{c['title']} {c['heading']} {c['text']}"
                            for c in nb_chunks
                        )
                    )
                )
                doc_exact, doc_stem = _matched_query_terms(residual, doc_tokens)
                if not doc_exact and not doc_stem:
                    continue

                for chunk in nb_chunks:
                    chunk_tokens = set(
                        tokenize(f"{chunk['title']} {chunk['heading']} {chunk['text']}")
                    )
                    c_exact, c_stem = _matched_query_terms(residual, chunk_tokens)
                    if not c_exact and not c_stem:
                        continue
                    chunk_res = (len(c_exact) + 0.75 * len(c_stem)) / len(content_query)
                    doc_res = (len(doc_exact) + 0.75 * len(doc_stem)) / len(content_query)
                    res_signal = 0.7 * chunk_res + 0.3 * doc_res
                    heading_tokens = set(tokenize(str(chunk["heading"] or "")))
                    h_exact, h_stem = _matched_query_terms(residual, heading_tokens)
                    heading_boost = 0.04 if (h_exact or h_stem) else 0.0
                    anchor_boost = (
                        0.05
                        if anchor_slug
                        and slugify_heading(str(chunk["heading"] or "")) == anchor_slug
                        else 0.0
                    )
                    # Require meaningful residual evidence; dual confirmation
                    # (both the wikilink context in the seed and the target
                    # chunk match residual query terms) strongly signals a true
                    # multi-hop bridge rather than an incidental link.
                    dual_bonus = 0.30 if (ctx_weight > 0.0 and res_signal > 0.0) else 0.0
                    strength = min(
                        1.0,
                        res_signal * 2.2
                        + ctx_weight * 1.8
                        + dual_bonus
                        + heading_boost
                        + anchor_boost,
                    )
                    seed_cov = seed.signals.get("query_coverage", 0.0)
                    max_mult = 0.92 if seed_cov >= 0.65 else 1.015
                    mult = 0.84 + (max_mult - 0.84) * strength
                    candidate_score = seed.score * mult
                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_row = chunk
                        best_detail = (res_signal, ctx_weight, seed.memory_id)

            if best_row is None or best_score <= 0.0:
                continue
            mid = str(best_row["memory_id"])
            seg = str(best_row["chunk_id"])
            key = (mid, seg)
            if key in existing_by_key:
                existing = existing_by_key[key]
                if best_score > existing.score:
                    existing.score = best_score
                existing.signals["bridge_residual"] = best_detail[0]
                if "multi-hop graph bridge" not in existing.reasons:
                    existing.reasons.append("multi-hop graph bridge")
            else:
                new_hit = _row_hit(best_row, best_score, "graph", 1)
                new_hit.ranks = {"graph": 1}
                new_hit.signals["bridge_residual"] = best_detail[0]
                new_hit.signals["bridge_context"] = best_detail[1]
                new_hit.reasons.append("multi-hop graph bridge")
                added.append(new_hit)

        if not added and all("multi-hop graph bridge" not in h.reasons for h in hits):
            return hits

        combined = list(hits) + added
        combined.sort(
            key=lambda hit: (
                hit.score,
                -min(hit.ranks.values()) if hit.ranks else -10**6,
                hit.title.casefold(),
            ),
            reverse=True,
        )
        capped: list[SearchHit] = []
        per_doc: dict[str, int] = defaultdict(int)
        for hit in combined:
            if per_doc[hit.memory_id] >= MAX_SLICES_PER_DOC:
                continue
            per_doc[hit.memory_id] += 1
            capped.append(hit)
            if len(capped) >= limit:
                break
        return capped

    def _expand_context(
        self,
        hits: list[SearchHit],
        scope: ScopeFilter,
    ) -> None:
        # One query avoids a database round trip for each fused result.
        chunks_by_memory = self.index.chunks_for_memories(
            [hit.memory_id for hit in hits]
        )
        allowed_paths = self._scoped_paths(scope)
        present_chunk_ids = {hit.segment_id for hit in hits if hit.segment_id}
        for hit in hits:
            chunks = chunks_by_memory.get(hit.memory_id, [])
            selected = next(
                (
                    chunk
                    for chunk in chunks
                    if str(chunk["chunk_id"]) == hit.segment_id
                ),
                chunks[0] if chunks else None,
            )
            if not selected:
                continue
            relevant = [
                chunk
                for chunk in chunks
                if abs(int(chunk["ordinal"]) - int(selected["ordinal"])) <= 1
            ]
            winning = self._format_chunk_text(selected)
            neighbors = [
                self._format_chunk_text(chunk)
                for chunk in relevant
                if str(chunk["chunk_id"]) != str(selected["chunk_id"])
                and str(chunk["chunk_id"]) not in present_chunk_ids
                and not (
                    scope.status == "active"
                    and str(_row_value(chunk, "slice_status", "active"))
                    in {"superseded", "archived"}
                )
            ]
            expanded = winning
            for neighbor in neighbors:
                remaining = self.settings.context_max_characters - len(expanded) - 2
                if remaining <= 0:
                    break
                expanded += "\n\n" + neighbor[:remaining]
            hit.text = expanded[: self.settings.context_max_characters]
            hit.continuation = any(
                len(neighbor) > max(0, self.settings.context_max_characters - len(winning))
                for neighbor in neighbors
            )
            hit.graph_neighbors = [
                str(item.get("path") or item.get("label"))
                for item in self.graph.neighbors(
                    hit.path,
                    depth=self.settings.graph_depth,
                    limit=6,
                    allowed_paths=allowed_paths,
                )
                if item.get("path") or item.get("label")
            ]

    def search(
        self,
        query: str,
        *,
        scope: ScopeFilter | None = None,
        limit: int | None = None,
        explain: bool = True,
    ) -> EvidencePacket:
        started = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        requested_limit = max(1, min(limit or self.settings.result_limit, 25))
        planned_scope = self._plan(query, scope)
        candidate_limit = max(requested_limit * 8, 40)
        provider_latency_ms: dict[str, float] = {}
        provider_started = time.perf_counter()
        lexical = self._lexical(query, planned_scope, candidate_limit)
        provider_latency_ms["lexical"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        semantic_details: dict[str, Any] = {}
        semantic = self._semantic(
            query,
            planned_scope,
            candidate_limit,
            details=semantic_details,
        )
        provider_latency_ms["semantic"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        graph = self._graph(
            query, planned_scope, lexical[:20] + semantic[:20], candidate_limit
        )
        provider_latency_ms["graph"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        fused = self._fuse(
            {"lexical": lexical, "semantic": semantic, "graph": graph},
        )
        provider_latency_ms["fusion"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        # Feedback is always recorded, but it affects ranking and the
        # superseded redirect only when the operator turns the flag on.
        feedback_rollups = (
            load_feedback_rollups(self.settings)
            if self.settings.feedback_ranking_enabled
            else {}
        )
        content_hashes = (
            self._content_hashes_for_memories([hit.memory_id for hit in fused])
            if feedback_rollups
            else None
        )
        ranked_pool = self._rerank(
            query,
            fused,
            max(requested_limit + 4, 8),
            feedback_rollups=feedback_rollups,
            content_hashes=content_hashes,
        )
        original_top_id = ranked_pool[0].memory_id if ranked_pool else None
        if planned_scope.status not in {"superseded", "archived", "needs-review"}:
            redirected_pool = self._redirect_superseded(
                ranked_pool,
                planned_scope,
                query=query,
                feedback_rollups=feedback_rollups,
            )
        else:
            redirected_pool = ranked_pool
        bridged_pool = self._bridge_expand(
            query,
            redirected_pool,
            planned_scope,
            max(requested_limit + 4, 8),
        )
        hits = bridged_pool[:requested_limit]
        provider_latency_ms["rerank"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        self._expand_context(hits, planned_scope)
        provider_latency_ms["context"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        # The ranking status below is the older word-overlap gate. It only
        # selects the raw band order in merge_artifact_evidence, so that the
        # answer score changes the answer status and never the result order.
        # Normalized RRF scores lie in [0, 1].
        top_score = hits[0].score if hits else 0.0
        top = hits[0] if hits else None
        corroborated_text = bool(
            top and "lexical" in top.ranks and "semantic" in top.ranks
        )
        exact_evidence = bool(
            top
            and any(
                reason.startswith(("exact identifier", "exact phrase"))
                for reason in top.reasons
            )
        )
        # A paraphrase answer shares few query tokens, so query_coverage alone
        # rejects it. A semantic margin alone is also unsafe: on a small corpus
        # one note leads the ranking even when nothing answers the question.
        # Requiring a lexical anchor AND a clear semantic lead separates a real
        # paraphrase match from a confident-looking miss.
        excluded_top_ids = {
            value
            for value in (
                top.memory_id if top is not None else None,
                original_top_id
                if top is not None
                and "redirected from superseded note" in top.reasons
                else None,
            )
            if value
        }
        top_semantic = top.signals.get("semantic", 0.0) if top else 0.0
        runner_up_semantic = max(
            (
                hit.signals.get("semantic", 0.0)
                for hit in redirected_pool[1:]
                if hit.memory_id not in excluded_top_ids
            ),
            default=0.0,
        )
        semantic_margin = (
            (top_semantic - runner_up_semantic) / top_semantic
            if top_semantic > 0
            else 0.0
        )
        semantic_evidence = bool(
            top
            and semantic_margin >= SEMANTIC_MARGIN_MIN
            and top.signals.get("query_coverage", 0.0) >= SEMANTIC_COVERAGE_MIN
        )
        corroborating_hits = [
            hit
            for hit in hits[:3]
            if "lexical" in hit.ranks and "semantic" in hit.ranks
        ]
        narrow_scope = self.is_narrow_scope(planned_scope)
        # A narrow query can require facts from multiple notes. Aggregate only
        # independently corroborated hits so broad corpus noise cannot answer it.
        distributed_evidence = bool(
            narrow_scope
            and len(corroborating_hits) >= 2
            and top_score >= 0.50
            and _distributed_query_coverage(query, corroborating_hits)
            >= SCOPED_DISTRIBUTED_COVERAGE_MIN
        )
        lexical_evidence = bool(
            top
            and corroborated_text
            and top_score >= 0.45
            and top.signals.get("query_coverage", 0.0) >= 0.34
        )
        note_text_of = self.note_text_for(planned_scope)
        note_text = note_text_of(top) if top is not None else ""
        vocabulary = _document_vocabulary(note_text)
        unmatched_concepts: list[tuple[str, str]] = []
        if (
            lexical_evidence
            and top is not None
            and not (exact_evidence or semantic_evidence or distributed_evidence)
        ):
            unmatched_concepts = _unmatched_query_concepts(query, *vocabulary)
            lexical_evidence = not unmatched_concepts
        ranking_answered = bool(top) and (
            exact_evidence
            or semantic_evidence
            or distributed_evidence
            or lexical_evidence
        )
        # The answer status. For a lookup (see is_exact_lookup), an exact
        # identifier or exact phrase match answers. For a question, the exact
        # match keeps its first position, but the answer score decides. A
        # formal identifier of the query that the note does not hold vetoes
        # the answer, also after an exact match of another identifier.
        # Otherwise the answer score must exceed the threshold.
        exact_bypass = exact_evidence and is_exact_lookup(query)
        answerability: dict[str, Any] = {"score": None, "unmatched_identifiers": []}
        if top is not None:
            answerability = self._answerability(
                query,
                top,
                note_text,
                vocabulary,
                bridged_pool,
                excluded_top_ids,
                exact=exact_bypass,
            )
            for name in ("score", "idf_coverage", "title_idf_coverage", "margin"):
                if answerability[name] is not None:
                    top.signals[f"answer_{name}"] = answerability[name]
        answerability["exact"] = exact_evidence
        answerability["exact_lookup"] = exact_bypass
        answerability["threshold"] = ANSWER_SCORE_THRESHOLD
        if top is None:
            answered, decision = False, "empty"
        elif answerability["unmatched_identifiers"]:
            answered, decision = False, "identifier_veto"
        elif exact_bypass:
            answered, decision = True, "exact"
        else:
            answered = answerability["score"] > ANSWER_SCORE_THRESHOLD
            decision = "score"
        # The raw band order uses the status of the first note alone, as
        # before the scoped union and the lookup rule: an exact match counts
        # as an answer unless the veto applies. So neither rule changes the
        # order.
        answerability["first_note_answered"] = bool(
            top is not None
            and not answerability["unmatched_identifiers"]
            and (
                exact_evidence
                or (
                    answerability["score"] is not None
                    and answerability["score"] > ANSWER_SCORE_THRESHOLD
                )
            )
        )
        # In a narrow scope, the first distinct notes can answer together.
        # The union changes only the status, never the order.
        if narrow_scope and top is not None and decision != "exact":
            union = self.scoped_union(
                query,
                hits,
                pool=bridged_pool,
                excluded_ids=excluded_top_ids,
                scope=planned_scope,
            )
            if union is not None:
                union["threshold"] = ANSWER_SCORE_THRESHOLD
                answerability["union"] = union
                if (
                    not answered
                    and union["score"] is not None
                    and union["score"] > ANSWER_SCORE_THRESHOLD
                    and union_may_answer(union, decision)
                ):
                    answered, decision = True, "scoped_union"
                    # The counted notes hold every formal identifier.
                    answerability["first_note_unmatched_identifiers"] = answerability[
                        "unmatched_identifiers"
                    ]
                    answerability["unmatched_identifiers"] = list(
                        union["unmatched_identifiers"]
                    )
        answerability["decision"] = decision
        return EvidencePacket(
            query=query,
            answer_status="answered" if answered else "no_answer",
            results=hits,
            plan={
                "scope": asdict(planned_scope),
                "retrievers": ["lexical", "semantic", "graph"],
                "fusion": f"RRF(k={self.settings.rrf_k})",
                "rerank": True,
                "context_expansion": True,
            },
            diagnostics={
                "candidate_counts": {
                    "lexical": len(lexical),
                    "semantic": len(semantic),
                    "graph": len(graph),
                },
                "unmatched_query_concepts": [
                    " ".join(pair) for pair in unmatched_concepts
                ],
                "answerability": answerability,
                "ranking_answer_status": (
                    "answered" if ranking_answered else "no_answer"
                ),
                "provider_latency_ms": provider_latency_ms,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "index_snapshot": self.index.path.name,
                "generation_id": self.generation_id,
                "semantic_search": semantic_details,
                "graph": self.graph.health(),
            },
        )

    def get(
        self,
        identity: str,
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any]:
        document = self.index.document(
            identity,
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            eligible_identifiers_only=scope is not None and scope.status == "active",
        )
        if not document:
            return {"found": False, "identity": identity}
        return {
            "found": True,
            "memory": document,
            "citation": {
                "path": document["path"],
                "memory_id": document["memory_id"],
            },
        }

    def neighbors(
        self,
        identity: str,
        depth: int = 1,
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any]:
        document = self.index.document(
            identity,
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        if not document:
            return {"found": False, "identity": identity, "neighbors": []}
        selected_scope = scope or ScopeFilter(status="")
        scoped_identities = self.index.scoped_identities(
            selected_scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        return {
            "found": True,
            "memory": {
                "memory_id": document["memory_id"],
                "path": document["path"],
                "title": document["title"],
            },
            "declared_related": [
                value
                for value in document["related"]
                if self._declared_target_keys(value) & scoped_identities
            ],
            "graph_neighbors": self.graph.neighbors(
                str(document["path"]),
                depth=max(1, min(depth, 4)),
                allowed_paths=self._scoped_paths(selected_scope),
            ),
        }

    def path(
        self,
        source: str,
        target: str,
        scope: ScopeFilter | None = None,
    ) -> dict[str, Any]:
        left = self.index.document(
            source,
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        right = self.index.document(
            target,
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        if not left or not right:
            return {
                "found": False,
                "missing": [
                    name
                    for name, value in ((source, left), (target, right))
                    if value is None
                ],
            }
        selected_scope = scope or ScopeFilter(status="")
        chain = self.graph.path(
            str(left["path"]),
            str(right["path"]),
            allowed_paths=self._scoped_paths(selected_scope),
        )
        return {
            "found": bool(chain),
            "source": {"memory_id": left["memory_id"], "path": left["path"]},
            "target": {"memory_id": right["memory_id"], "path": right["path"]},
            "path": chain,
        }

    def mentioned_documents(
        self,
        query: str,
        scope: ScopeFilter,
        *,
        limit: int = 3,
    ) -> list[dict[str, object]]:
        return self.index.mentioned_documents(
            query,
            scope,
            limit=limit,
            excluded_source_ids=self.settings.archive_source_ids,
        )
