from __future__ import annotations

import bisect
import copy
import functools
import json
import re
import sqlite3
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .artifacts.models import ArtifactSearchHit
from .artifacts.search import is_self_echo as _is_self_echo_row, parse_utc as _parse_utc

from . import constants
from .config import Settings
from .constants import (
    BM25_NOTE_WEIGHTS,
    CHANNEL_QUOTA_SHARES,
    FRESHNESS_CAP,
    FRESHNESS_HALF_LIFE_DAYS,
    FUSION_SCORE_BLEND,
    HASHED_SEMANTIC_WEIGHT,
    MAX_SLICES_PER_DOC,
    RAW_CHAT_HALF_LIFE_DAYS,
    RAW_FRESHNESS_CAP,
    RAW_LEAD_MIN_COVERAGE,
    RAW_MEETING_HALF_LIFE_DAYS,
    RERANK_EXTRA_RAW_MAX,
    RERANK_QUOTA_SHARES,
    REVIEW_OVERDUE_PENALTY,
    RRF_K as MIXED_RRF_K,
    SEMANTIC_COVERAGE_MIN,
    SEMANTIC_MARGIN_MIN,
    STRONG_HIT_MIN_SCORE,
)
from .embedding import EmbeddingProvider, EmbeddingUnavailable, resolve_provider
from .feedback import (
    BODY_HASH_PREFIX,
    FeedbackRollup,
    contradiction_reason,
    load_feedback_rollups,
    note_body_hash,
    resolve_feedback_rollup,
)
from .memory_graph import MemoryGraph
from .generation import current_graph_path
from .index import MemoryIndex, scope_sql
from .models import EvidencePacket, ScopeFilter, SearchHit
from .query_log import query_stage
from .slices import LEGACY_PREFACE_ANCHOR, PREFACE_SLICE_ANCHOR, slugify_heading
from .text import (
    compound_subtokens,
    cosine_sparse,
    fts_expressions,
    identifier_in,
    phrase_in,
    query_identifiers,
    query_windows,
    tokenize,
)

FUSION_WEIGHTS = {"lexical": 1.0, "semantic": 1.0}
FULL_TITLE_BONUS = 0.06
EXACT_ID_BONUS = 0.15
EXACT_ID_TITLE_BONUS = 0.06
EXACT_PHRASE_BONUS = 0.08
PARTIAL_TITLE_BONUS_CAP = 0.04
PARTIAL_TITLE_BONUS_PER_TERM = 0.01
HEADING_BONUS_CAP = 0.03
HEADING_BONUS_SCALE = 0.02
LEX_SEM_AGREEMENT_BONUS = 0.03
RAW_VOTE_DECAY = 0.15
RAW_COVERAGE_BONUS = 0.02
RAW_SENDER_BONUS = 0.03
RAW_EXACT_BONUS = 0.20
_BM25_NOTE_WEIGHTS_SQL = ", ".join(str(weight) for weight in BM25_NOTE_WEIGHTS)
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

MAX_FUSION_SLICES_PER_DOC = 16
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
    # Only the identity lookup sets matched_identity, and only for a match.
    if candidate and (candidate in identifiers or hit.matched_identity):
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
    self_echo_authors: tuple[str, ...] = constants.SELF_ECHO_AUTHORS,
) -> bool:
    """Match only this server's own echoes, not human or CI bot accounts."""
    return _is_self_echo_row(hit.author_name, hit.text, query, self_echo_authors)


def _is_low_information_burst(text: str) -> bool:
    """Return True for short chit-chat such as 'ok' or 'thanks'.

    A short burst stays when it has a URL, a digit, or an identifier-like token.
    """
    if len("".join(text.split())) >= SHORT_BURST_MIN_CHARACTERS:
        return False
    return _INFORMATIVE_SHORT_RE.search(text) is None


def _deduplicate_raw_hits(hits: list[SearchHit]) -> list[SearchHit]:
    # Collapse immediate duplicate retries from the same author in the same
    # conversation (same text + same author within 5 minutes, or timestamp-less
    # identical copies), while preserving separate events from different authors
    # or separated in time and distinct text spans of the same artifact.
    kept_by_scope: dict[tuple[str, str, str, int, int], list[datetime | None]] = defaultdict(list)
    deduped: list[SearchHit] = []
    for hit in hits:
        norm_text = " ".join(hit.text.split()).casefold()
        scope_id = (
            hit.parent_artifact_uri or hit.artifact_uri or hit.memory_id
            if norm_text
            else (hit.artifact_uri or hit.memory_id)
        )
        dedup_key = (
            norm_text,
            scope_id,
            (hit.author_name or "").strip().casefold(),
            int(hit.segment_start or 0),
            int(hit.segment_end or 0),
        )
        hit_dt = _parse_utc(hit.occurred_at or "")
        prior_times = kept_by_scope[dedup_key]
        duplicate = False
        for prior_dt in prior_times:
            if prior_dt is None or hit_dt is None:
                duplicate = True
                break
            if abs((hit_dt - prior_dt).total_seconds()) <= constants.RAW_DEDUP_WINDOW_SECONDS:
                duplicate = True
                break
        if duplicate:
            continue
        prior_times.append(hit_dt)
        deduped.append(hit)
    return deduped


def _raw_rerank_candidate(hit: SearchHit) -> bool:
    """Return True when a raw hit is strong enough to share the rerank window."""
    return (
        _has_exact_raw_reason(hit)
        or hit.signals.get("query_coverage", 0.0) > 0.0
        or hit.signals.get("artifact-fts", 0.0) > 0.0
        or hit.signals.get("artifact-vector", 0.0) >= SEMANTIC_MARGIN_MIN
    )


def _append_raw_for_rerank(
    distilled: list[SearchHit],
    ordered_raw: list[SearchHit],
    exact_raw: list[SearchHit],
    exact_leaders: list[SearchHit],
    limit: int,
) -> list[SearchHit]:
    """Keep the full note window, all exact raw hits (up to limit), and bounded non-exact raw."""
    notes = distilled[:limit]
    kept_exact = exact_raw[:limit]
    leader_ids = {id(hit) for hit in exact_leaders}
    ahead = [hit for hit in kept_exact if id(hit) in leader_ids]
    rest_exact = [hit for hit in kept_exact if id(hit) not in leader_ids]
    non_exact = [hit for hit in ordered_raw if not _has_exact_raw_reason(hit)]
    qualified = [hit for hit in non_exact if _raw_rerank_candidate(hit)]
    non_exact_budget = max(RERANK_EXTRA_RAW_MAX, limit - len(notes) - len(kept_exact))
    extras = qualified[:non_exact_budget]
    deficit = limit - len(notes) - len(kept_exact) - len(extras)
    if deficit > 0:
        seen = {id(hit) for hit in extras}
        extras.extend([hit for hit in non_exact if id(hit) not in seen][:deficit])
    return ahead + notes + rest_exact + extras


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


def _note_time(updated: str) -> datetime | None:
    """Parse a note `updated` value. A 10-char date is a local date (date.today())."""
    raw = (updated or "").strip()
    if len(raw) == 10:
        try:
            return datetime.fromisoformat(raw).astimezone()
        except ValueError:
            return None
    return _parse_utc(raw)


def _recent_top_raw_hits(
    distilled_hits: list[SearchHit],
    raw_hits: list[SearchHit],
) -> list[SearchHit]:
    if not distilled_hits or not raw_hits:
        return []
    top_distilled_updated = _note_time(distilled_hits[0].updated)
    if top_distilled_updated is None:
        return []
    recent: list[SearchHit] = []
    for raw_hit in raw_hits[:3]:
        raw_time = _parse_utc(raw_hit.occurred_at or "")
        if raw_time is not None and raw_time > top_distilled_updated:
            recent.append(raw_hit)
    return recent


def mark_newer_message_notes(
    query: str,
    hits: list[SearchHit],
    supporting_by_memory: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Flag returned notes when a returned message covers the query and is newer."""
    query_terms = _coverage_terms(query)
    if not query_terms or not hits:
        return
    messages: list[tuple[datetime, str | None]] = []
    for hit in hits:
        if hit.evidence_class not in {"raw", "burst"}:
            continue
        raw_time = _parse_utc(hit.occurred_at or "")
        if raw_time is None:
            continue
        if _query_coverage(query_terms, hit) < RAW_LEAD_MIN_COVERAGE:
            continue
        messages.append((raw_time, hit.artifact_uri))
    if not messages:
        return
    for hit in hits:
        if hit.evidence_class != "distilled":
            continue
        note_time = _note_time(hit.updated)
        if note_time is None or _query_coverage(query_terms, hit) < RAW_LEAD_MIN_COVERAGE:
            continue
        cited = (
            set(supporting_by_memory.get(hit.memory_id, ()))
            if supporting_by_memory is not None
            else set()
        )
        if any(
            raw_time > note_time
            and (not message_uri or message_uri not in cited)
            for raw_time, message_uri in messages
        ):
            hit.reasons.append("newer message")


def _raw_band_trigger_reason(
    query: str,
    markdown_packet: EvidencePacket,
    distilled_hits: list[SearchHit],
    raw_hits: list[SearchHit],
) -> str:
    """Return the reason that sets the place of the raw hits among the notes."""
    # (a) Temporal / chat / meeting / transcript / speaker intent. This comes
    # first: a query that asks for a message wants messages even when
    # the notes also match weakly.
    query_cf = query.casefold()
    # "message queue" and similar names a technology, not a conversation.
    query_tokens = set(tokenize(_MESSAGE_TECH_TERM_RE.sub(" ", query)))
    if (
        (query_tokens & _RAW_TRIGGER_TERMS)
        or "last week" in query_cf
        or _DATE_TRIGGER_RE.search(query)
    ):
        return "intent"
    # (b) No note, or only notes that match the query weakly.
    if not markdown_packet.notes_match or not distilled_hits:
        return "weak_notes"
    # (c) One of the top 3 raw hits is newer than the first note. This does not
    # apply to an exact message match, which has its own order, or to a URL query.
    if (
        not any(_has_exact_raw_reason(hit) for hit in raw_hits)
        and "http://" not in query_cf
        and "https://" not in query_cf
        and _recent_top_raw_hits(distilled_hits, raw_hits)
    ):
        return "recency"
    return "leads"


def merge_artifact_evidence(
    query: str,
    markdown_packet: EvidencePacket | None,
    artifact_hits: list[ArtifactSearchHit],
    *,
    settings: Settings,
    now: datetime,
    limit: int,
    for_rerank: bool = False,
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

    def _span_overlaps(left: ArtifactSearchHit, right: ArtifactSearchHit) -> bool:
        left_start = left.segment_start
        left_end = left.segment_end
        right_start = right.segment_start
        right_end = right.segment_end
        if (
            left_start is None
            or left_end is None
            or right_start is None
            or right_end is None
            or left_end == 0
            or right_end == 0
        ):
            return True
        return left_start < right_end and right_start < left_end

    raw_combined: dict[tuple[str, int], SearchHit] = {}
    raw_by_key: dict[tuple[str, int], ArtifactSearchHit] = {}
    records_by_key: dict[tuple[str, int], list[ArtifactSearchHit]] = {}
    groups_by_uri: dict[str, list[int]] = defaultdict(list)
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
            segment_id=raw.segment_id,
            segment_start=raw.segment_start,
            segment_end=raw.segment_end,
            meeting_artifact_uri=raw.meeting_artifact_uri,
            continuation=raw.continuation,
            supporting_artifact_uris=list(raw.supporting_artifact_uris),
        )
        matched_group: int | None = None
        for group_idx in groups_by_uri.get(raw.artifact_uri, ()):
            group_records = records_by_key[(raw.artifact_uri, group_idx)]
            if any(_span_overlaps(raw, prior) for prior in group_records):
                matched_group = group_idx
                break
        if matched_group is None:
            matched_group = len(groups_by_uri[raw.artifact_uri])
            groups_by_uri[raw.artifact_uri].append(matched_group)
        group_key = (raw.artifact_uri, matched_group)
        existing = raw_combined.get(group_key)
        records_by_key.setdefault(group_key, []).append(raw)
        if existing is None:
            raw_combined[group_key] = hit
            continue
        # A burst can start at the same artifact as a raw FTS hit. Preserve
        # the raw record because only it carries the exact provider identity.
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
        raw_combined[group_key] = winner

    # Each artifact shows one record: an excerpt with an exact match first,
    # then the highest score, then a raw record before a burst. The exact
    # reason comes from that record, so the reason and the shown text agree.
    # A provider alias from the identity lookup (matched_identity) names the
    # artifact, not an excerpt, so it stays evidence for every record.
    for group_key, records in records_by_key.items():
        uri = group_key[0]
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
        raw_by_key[group_key] = shown
        winner = raw_combined[group_key]
        winner.signals["_group_idx"] = float(group_key[1])
        winner.title = shown.title or winner.title
        winner.text = shown.text
        winner.segment_id = shown.segment_id
        winner.segment_start = shown.segment_start
        winner.segment_end = shown.segment_end
        winner.meeting_artifact_uri = shown.meeting_artifact_uri
        winner.continuation = shown.continuation
        winner.supporting_artifact_uris = list(
            dict.fromkeys(s for s in shown.supporting_artifact_uris if s != uri)
        )

    artifact_fusion_ms = round(
        (time.perf_counter() - fusion_started) * 1000,
        3,
    )
    rerank_started = time.perf_counter()
    query_terms = _coverage_terms(query)
    query_dates = set(_DATE_TRIGGER_RE.findall(query))
    for group_key, hit in raw_combined.items():
        # Correlated producers must not count as independent confirmation.
        # Preserve the strongest rank and give agreement only a small bonus.
        votes = sorted(
            (1.0 / (MIXED_RRF_K + rank) for rank in hit.ranks.values()),
            reverse=True,
        )
        hit.score = votes[0] + RAW_VOTE_DECAY * sum(votes[1:])
        coverage = _query_coverage(query_terms, hit)
        hit.signals["query_coverage"] = coverage
        hit.score += RAW_COVERAGE_BONUS * coverage
        if hit.author_name and set(tokenize(hit.author_name)) & query_terms:
            hit.score += RAW_SENDER_BONUS
            hit.reasons.append("sender name match")
        if query_dates and hit.occurred_at and hit.occurred_at[:10] in query_dates:
            hit.score += RAW_SENDER_BONUS
            hit.reasons.append("date match")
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
        raw = raw_by_key[group_key]
        reason = _raw_exact_reason(query, raw)
        if reason is not None:
            hit.score += RAW_EXACT_BONUS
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
    first_stage_ranked: list[SearchHit] | None = None

    if markdown_packet is None:
        ranked = deduped_raw[:limit]
    else:
        trigger_reason = _raw_band_trigger_reason(
            query,
            markdown_packet,
            distilled_hits,
            deduped_raw,
        )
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
        exact_leaders: list[SearchHit] = []
        if exact_raw and distilled_exact:
            # Both a note and a message match exactly. The note keeps the
            # lead unless a message matches more of the query, or the
            # query asks for messages and the message shares a topic term.
            exact_leaders = [
                hit
                for hit in exact_raw
                if coverage(hit) > top_note_coverage
                or (trigger_reason == "intent" and coverage(hit) > 0.0)
            ]
            others = [hit for hit in exact_raw if hit not in exact_leaders]
            ranked = (
                exact_leaders[:limit]
                + distilled_hits[:1]
                + others[: max(0, limit - 1)]
                + distilled_hits[1:]
            )
        elif exact_raw:
            exact_leaders = exact_raw[:limit]
            ranked = exact_raw[:limit] + distilled_hits[:limit]
        elif not distilled_hits:
            ranked = ordered_raw[:limit]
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
            # query asks about conversations or the notes match weakly,
            # and right after the top note when a message is newer than it.
            # A lead moves up only when it covers most of the query;
            # otherwise it stays after the notes, as before.
            strong = [
                hit for hit in raw_leads
                if coverage(hit) >= RAW_LEAD_MIN_COVERAGE
            ]
            if trigger_reason == "weak_notes":
                # A message leads only when it covers the query better
                # than every top note.
                best_note = max(
                    (coverage(hit) for hit in band1[:3]),
                    default=0.0,
                )
                strong = [hit for hit in strong if coverage(hit) > best_note]
                weak = [hit for hit in raw_leads if hit not in strong]
                matched_count = sum(coverage(hit) > 0.0 for hit in weak)
                band1 = distilled_hits[:max(1, width - len(strong) - matched_count)]
                ranked = strong + band1 + sorted(weak, key=lambda hit: coverage(hit) <= 0.0)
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
                # The notes match, so the top note keeps its place. A message
                # comes next only when it covers the query better than every
                # shown note. Another lead takes only a place that stays empty.
                best_note = max(coverage(hit) for hit in distilled_hits[:limit])
                followers = [hit for hit in strong if coverage(hit) > best_note]
                weak = [hit for hit in raw_leads if hit not in followers]
                ranked = (
                    distilled_hits[:1] + followers + distilled_hits[1:limit] + weak
                )
        if distilled_hits and ordered_raw:
            seen_raw = {id(hit) for hit in ranked}
            extra_raw = [hit for hit in ordered_raw if id(hit) not in seen_raw]
            if extra_raw and len(ranked) < limit:
                ranked = ranked + extra_raw[: limit - len(ranked)]
            first_stage = ranked[:limit]
            if for_rerank:
                first_stage_ranked = first_stage
                ranked = _append_raw_for_rerank(
                    distilled_hits, ordered_raw, exact_raw, exact_leaders, limit
                )
            else:
                ranked = first_stage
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
    diagnostics.setdefault("provider_latency_ms", {}).update(
        {
            "artifact_fusion": artifact_fusion_ms,
            "artifact_rerank": round(
                (time.perf_counter() - rerank_started) * 1000,
                3,
            ),
        }
    )
    for hit in (*ranked, *(first_stage_ranked or ())):
        # The ranking uses the raw record of an artifact. The result names the
        # class of the record that gave the shown title and text.
        group_idx = int(hit.signals.get("_group_idx", -1))
        shown = raw_by_key.get((hit.artifact_uri or "", group_idx))
        if shown is not None and hit.evidence_class != "distilled":
            hit.evidence_class = shown.evidence_class
    for hit in raw_combined.values():
        hit.signals.pop("_group_idx", None)
    return EvidencePacket(
        query=query,
        results=ranked,
        plan=plan,
        diagnostics=diagnostics,
        fallback_results=list(first_stage_ranked) if markdown_packet is not None and first_stage_ranked is not None else [],
    )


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


def _row_value(row: sqlite3.Row, key: str, default: Any) -> Any:
    try:
        value = row[key]
    except (IndexError, KeyError):
        return default
    return default if value is None else value


def _candidate_feedback_rollups(
    rollups: dict[tuple[str, str], FeedbackRollup],
    hit: SearchHit,
) -> list[FeedbackRollup]:
    found: list[FeedbackRollup] = []
    seen: set[tuple[str, str]] = set()

    def _add(rollup: FeedbackRollup | None) -> None:
        if rollup is None:
            return
        key = (rollup.target_id, rollup.slice_id)
        if key not in seen:
            seen.add(key)
            found.append(rollup)

    if hit.slice_id:
        _add(resolve_feedback_rollup(rollups, hit.memory_id, hit.slice_id))
        if "#" in hit.slice_id:
            suffix = hit.slice_id.split("#", 1)[1]
            if suffix == PREFACE_SLICE_ANCHOR:
                # Older feedback names the preface slice "#overview".
                for slice_key in (
                    f"{hit.memory_id}#{LEGACY_PREFACE_ANCHOR}",
                    LEGACY_PREFACE_ANCHOR,
                    f"#{LEGACY_PREFACE_ANCHOR}",
                ):
                    _add(rollups.get((hit.memory_id, slice_key)))
    elif hit.heading:
        slug = slugify_heading(hit.heading)
        for slice_key in (f"{hit.memory_id}#{slug}", slug):
            _add(rollups.get((hit.memory_id, slice_key)))
    if hit.segment_id:
        _add(rollups.get((hit.memory_id, hit.segment_id)))
    _add(rollups.get((hit.memory_id, "")))
    return found


def _lookup_feedback_rollup(
    rollups: dict[tuple[str, str], FeedbackRollup],
    hit: SearchHit,
) -> FeedbackRollup | None:
    candidates = _candidate_feedback_rollups(rollups, hit)
    return candidates[0] if candidates else None


def _hit_contradiction_reason(
    hit: SearchHit,
    rollups: dict[tuple[str, str], FeedbackRollup],
    content_hashes: dict[str, tuple[str, str]] | None,
) -> str | None:
    legacy_hash, body_hash = (content_hashes or {}).get(hit.memory_id, ("", ""))
    for rollup in _candidate_feedback_rollups(rollups, hit):
        reference = rollup.last_contradicted_hash or ""
        # Compare like with like: new document-level feedback stores a
        # normalized body hash; older rows and slice feedback store a raw file
        # or slice digest.
        if reference.startswith(BODY_HASH_PREFIX):
            current_hash = body_hash or None
        elif rollup.slice_id and hit.slice_sha256:
            current_hash = hit.slice_sha256
        else:
            current_hash = legacy_hash or None
        reason = contradiction_reason(rollup, current_hash)
        if reason:
            return reason
    return None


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


@functools.lru_cache(maxsize=8192)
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


def _has_exact_match(hit: SearchHit) -> bool:
    return any(r.startswith(("exact identifier", "exact phrase")) for r in hit.reasons)


def _raw_channel_score(source: str, score: float) -> float:
    """Undo lexical squash so fusion compares channel scores on a linear scale."""
    value = max(0.0, score)
    if source == "lexical":
        return min(0.999999, value) / (1.0 - min(0.999999, value))
    return value


def _slice_coverage(hit: SearchHit, content_query: set[str]) -> float:
    exact, stem = _matched_query_terms(content_query, set(tokenize(f"{hit.heading} {hit.text}")))
    return len(exact) + 0.75 * len(stem)


def _order_note_slices(hits: list[SearchHit], content_query: set[str]) -> list[SearchHit]:
    """Order the slices of one note by own query coverage, then lexical rank."""
    positions: dict[str, list[int]] = defaultdict(list)
    for index, hit in enumerate(hits):
        positions[hit.memory_id].append(index)
    ordered = list(hits)
    for indexes in positions.values():
        if len(indexes) < 2:
            continue
        members = [hits[index] for index in indexes]
        scores = [hit.score for hit in members]
        members.sort(
            key=lambda hit: (
                -_slice_coverage(hit, content_query),
                hit.ranks.get("lexical", 10**6),
            )
        )
        for index, score, hit in zip(indexes, scores, members):
            hit.score = score
            ordered[index] = hit
    return ordered


def _row_hit(row: sqlite3.Row, score: float, source: str, rank: int) -> SearchHit:
    reasons: list[str] = []
    if str(_row_value(row, "status", "")) == "needs-review":
        reasons.append("needs review")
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
        reasons=reasons,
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
        self._scoped_paths_stamp: tuple[int, int] | None = None
        self._scoped_paths_cache: dict[tuple[Any, ...], frozenset[str]] = {}
        self._short_name_owners_cache: dict[str, set[str]] | None = None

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
                    SELECT c.chunk_id, c.memory_id, c.ordinal,
                           bm25(
                               chunks_fts, {_BM25_NOTE_WEIGHTS_SQL}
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
                ), selected AS (
                    SELECT chunk_id, lexical_score FROM ranked
                    WHERE document_rank <= ?
                    ORDER BY lexical_score, chunk_id
                    LIMIT ?
                )
                SELECT c.*, d.status, d.identifiers_json, d.updated, d.review_after,
                       s.lexical_score
                FROM selected s
                JOIN chunks c USING(chunk_id)
                JOIN documents d USING(memory_id)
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

    def _index_file_stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.index.path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _scoped_paths(self, scope: ScopeFilter) -> frozenset[str]:
        stamp = self._index_file_stamp()
        if stamp != self._scoped_paths_stamp:
            self._scoped_paths_cache.clear()
            self._scoped_paths_stamp = stamp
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
            paths = frozenset(
                self.graph._path_key(row[0])
                for row in connection.execute(
                    f"SELECT d.path FROM documents d {where}",
                    parameters,
                )
            )
        self._scoped_paths_cache[cache_key] = paths
        return paths

    def _graph_path_filter(
        self,
        scope: ScopeFilter,
        path_filter: Callable[[str], bool] | None,
    ) -> Callable[[str], bool]:
        allowed_paths = self._scoped_paths(scope)
        path_key = self.graph._path_key
        if path_filter is None:
            return lambda raw: path_key(raw) in allowed_paths
        return lambda raw: path_key(raw) in allowed_paths and path_filter(raw)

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
        k = constants.RRF_K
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
        configured_sources = ["lexical"]
        if semantic_configured:
            configured_sources.append("semantic")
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
        for source, hits in rankings.items():
            weight = source_weights.get(source, 1.0)
            for pos, hit in enumerate(hits, 1):
                rank = hit.ranks.get(source, pos)
                seg_key = hit.segment_id or f"{hit.heading}\n{hit.text}"
                key = (hit.memory_id, seg_key)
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
                    if "needs review" in hit.reasons:
                        fused.reasons.append("needs review")
                    by_key[key] = fused
                if source in fused.ranks:
                    fused.signals[source] = max(
                        fused.signals.get(source, 0.0), hit.score
                    )
                    continue
                fused.score += weight / (k + rank)
                fused.ranks[source] = rank
                fused.signals[source] = hit.score
        # Blend rank fusion with channel scores relative to each channel's top hit.
        top_signal = {
            s: max((_raw_channel_score(s, h.score) for h in rankings.get(s, ())), default=0.0)
            for s in configured_sources
        }
        max_weight = sum(normalization_weights.get(s, 1.0) for s in configured_sources) or 1.0
        for fused in by_key.values():
            rrf_part = min(1.0, max(0.0, fused.score / max_rrf))
            rel_sum = sum(
                source_weights.get(s, 1.0) * _raw_channel_score(s, sig) / top_signal[s]
                for s, sig in fused.signals.items()
                if top_signal.get(s, 0.0) > 0.0
            )
            score_part = min(1.0, rel_sum / max_weight)
            fused.score = (1.0 - FUSION_SCORE_BLEND) * rrf_part + FUSION_SCORE_BLEND * score_part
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

    def _attach_contradiction_reasons(
        self,
        hits: list[SearchHit],
        feedback_rollups: dict[tuple[str, str], FeedbackRollup],
        content_hashes: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        if not feedback_rollups or not hits:
            return
        hashes = dict(content_hashes or {})
        missing = [hit.memory_id for hit in hits if hit.memory_id not in hashes]
        if missing:
            hashes.update(self._content_hashes_for_memories(missing))
        for hit in hits:
            if "contradicted by external evidence" in hit.reasons:
                continue
            reason = _hit_contradiction_reason(hit, feedback_rollups, hashes)
            if reason:
                hit.reasons.append(reason)

    def _note_text(self, hit: SearchHit, *, active_slices_only: bool) -> str:
        """Return the text of every eligible indexed slice of the hit's note.

        With ``active_slices_only``, a superseded or archived slice does not
        count, as in active retrieval (see ``scope_sql``).
        """
        status_clause = (
            "AND slice_status NOT IN ('superseded', 'archived') " if active_slices_only else ""
        )
        with self.index.connection() as connection:
            rows = connection.execute(
                "SELECT title, heading, text, identifiers FROM chunks "
                f"WHERE memory_id = ? {status_clause}ORDER BY ordinal",
                (hit.memory_id,),
            ).fetchall()
        slices = " ".join(str(value or "") for row in rows for value in row)
        return " ".join((hit.memory_id, hit.path, hit.title, hit.heading, hit.text, slices))

    def _rerank(
        self,
        query: str,
        hits: list[SearchHit],
        limit: int,
        *,
        window: int | None = None,
        for_reranker: bool = False,
        feedback_rollups: dict[tuple[str, str], FeedbackRollup] | None = None,
        content_hashes: dict[str, tuple[str, str]] | None = None,
    ) -> list[SearchHit]:
        return self._rerank_hits(
            query,
            hits,
            limit,
            self.now(),
            window=window,
            for_reranker=for_reranker,
            feedback_rollups=feedback_rollups,
            content_hashes=content_hashes,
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
        window: int | None = None,
        for_reranker: bool = False,
        feedback_rollups: dict[tuple[str, str], FeedbackRollup] | None = None,
        content_hashes: dict[str, tuple[str, str]] | None = None,
        chunk_identifiers: dict[str, str] | None = None,
    ) -> list[SearchHit]:
        query_tokens = set(tokenize(query))
        content_query = query_tokens - STOPWORDS
        # Inside quotes, the complete phrase must match, not an identifier of it.
        identifiers = query_identifiers(_QUOTED_SPAN_RE.sub(" ", query))
        phrases = _quoted_phrases(query)
        for hit in hits:
            searchable = f"{hit.memory_id} {hit.path} {hit.title} {hit.heading} {hit.text} {hit.author_name}".casefold()
            title = hit.title.casefold()
            # The lexical index files a chunk under declared frontmatter
            # identifiers too, so they are exact evidence for that chunk.
            indexed_ids = (chunk_identifiers or {}).get(hit.segment_id or "", "")
            texts = [searchable, *indexed_ids.splitlines()]
            matched_ids = _matching_identifiers(query, texts, identifiers)
            if matched_ids:
                hit.score += EXACT_ID_BONUS
                # The reason keeps the spelling of the query.
                hit.reasons.append(f"exact identifier: {', '.join(matched_ids)}")
                if any(
                    identifier_in(identifier, title) or identifier_in(identifier, hit.path)
                    for identifier in matched_ids
                ):
                    hit.score += EXACT_ID_TITLE_BONUS
                    hit.reasons.append("identifier in title or path")
            if any(len(phrase) >= 4 and _holds_phrase(phrase, texts) for phrase in phrases):
                hit.score += EXACT_PHRASE_BONUS
                hit.reasons.append("exact phrase")
            title_tokens = set(tokenize(title))
            title_overlap = len(content_query & title_tokens)
            if title_overlap:
                content_title = title_tokens - STOPWORDS
                full_title = len(content_title) >= 2 and content_title.issubset(content_query)
                hit.score += (
                    FULL_TITLE_BONUS
                    if full_title
                    else min(PARTIAL_TITLE_BONUS_CAP, title_overlap * PARTIAL_TITLE_BONUS_PER_TERM)
                )
                hit.reasons.append("title match")
            if hit.heading:
                heading_tokens = set(tokenize(hit.heading)) - title_tokens
                h_exact, h_stem = _matched_query_terms(content_query, heading_tokens)
                heading_overlap = len(h_exact) + 0.75 * len(h_stem)
                if heading_overlap > 0 and heading_tokens:
                    heading_precision = heading_overlap / len(heading_tokens)
                    hit.score += min(HEADING_BONUS_CAP, HEADING_BONUS_SCALE * heading_precision)
                    hit.reasons.append("heading match")
            if "lexical" in hit.ranks and "semantic" in hit.ranks:
                hit.score += LEX_SEM_AGREEMENT_BONUS
                hit.reasons.append("lexical-semantic agreement")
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
            if feedback_rollups:
                reason = _hit_contradiction_reason(hit, feedback_rollups, content_hashes)
                if reason and reason not in hit.reasons:
                    hit.reasons.append(reason)
            hit.score = max(0.0, hit.score)
        ranked = sorted(
            hits,
            key=lambda hit: (hit.score, -min(hit.ranks.values()), hit.title.casefold()),
            reverse=True,
        )
        # Protect each channel's top N distinct notes so single-channel leaders
        # are not crowded out of the window by mediocre two-channel hits.
        quota_window = limit if window is None else min(window, limit)
        protected: set[str] = set()
        shares = RERANK_QUOTA_SHARES if for_reranker else CHANNEL_QUOTA_SHARES
        for channel, share in shares.items():
            quota = int(quota_window * share)
            best_rank: dict[str, int] = {}
            for hit in ranked:
                rank = hit.ranks.get(channel)
                if rank is not None and rank < best_rank.get(hit.memory_id, 10**9):
                    best_rank[hit.memory_id] = rank
            protected.update(
                doc for doc, _ in sorted(best_rank.items(), key=lambda pair: pair[1])[:quota]
            )
        id_tokens: set[str] = set()
        for identifier in identifiers:
            id_tokens.update(tokenize(identifier))
        is_bare_identifier = bool(
            identifiers
            and not phrases
            and not (content_query - id_tokens)
        )
        if is_bare_identifier:
            # For a bare identifier held by several notes, emit one best matching
            # section per distinct eligible note before any second section while
            # preserving the channel-quota pass below for non-exact hits.
            exact_hits = [hit for hit in ranked if _has_exact_match(hit)]
            other_hits = [hit for hit in ranked if not _has_exact_match(hit)]
            ordered_exact = _order_note_slices(exact_hits, content_query)
            primary_exact: list[SearchHit] = []
            extra_exact: list[SearchHit] = []
            seen_exact_docs: set[str] = set()
            for hit in ordered_exact:
                if hit.memory_id not in seen_exact_docs:
                    seen_exact_docs.add(hit.memory_id)
                    primary_exact.append(hit)
                else:
                    extra_exact.append(hit)
            ranked = [*primary_exact, *extra_exact, *other_hits]
        # Note-level signals (title, freshness, a broad preface) are the same
        # for every slice of a note. Only notes that can reach the limit (or
        # are protected by channel quota) need slices ordered by query coverage.
        top_docs: dict[str, int] = defaultdict(int)
        for hit in ranked:
            if top_docs[hit.memory_id] < MAX_SLICES_PER_DOC:
                top_docs[hit.memory_id] += 1
                if sum(top_docs.values()) >= limit:
                    break
        candidates = [
            hit for hit in ranked if hit.memory_id in top_docs or hit.memory_id in protected
        ]
        capped: list[SearchHit] = []
        per_doc: dict[str, int] = defaultdict(int)
        best_by_doc: dict[str, SearchHit] = {}
        ordered_candidates = (
            candidates
            if is_bare_identifier
            else _order_note_slices(candidates, content_query)
        )
        for hit in ordered_candidates:
            best_by_doc.setdefault(hit.memory_id, hit)
            if hit.memory_id not in top_docs or per_doc[hit.memory_id] >= MAX_SLICES_PER_DOC:
                continue
            per_doc[hit.memory_id] += 1
            if len(capped) < limit:
                capped.append(hit)
        if protected and len(capped) >= quota_window:
            # Protected notes below the window replace its last unprotected hits.
            head = capped[:quota_window]
            present = {hit.memory_id for hit in head}
            missing = [
                hit
                for doc, hit in best_by_doc.items()
                if doc in protected and doc not in present
            ]
            seen_protected: set[str] = set()
            keep = [
                _has_exact_match(hit)
                or (hit.memory_id in protected and hit.memory_id not in seen_protected and not seen_protected.add(hit.memory_id))
                for hit in head
            ]
            spare = [
                index
                for index in reversed(range(len(head)))
                if not keep[index]
            ][: len(missing)]
            head = [hit for index, hit in enumerate(head) if index not in spare]
            head += missing[: len(spare)]
            keys = {(hit.memory_id, hit.segment_id) for hit in head}
            rest = [hit for hit in capped if (hit.memory_id, hit.segment_id) not in keys]
            capped = (head + rest)[:limit]
        return capped

    def _resolve_active_successors(
        self,
        items: list[tuple[str, str, str, SearchHit | None]],
        scope: ScopeFilter | None = None,
    ) -> dict[str, tuple[dict[str, object], list[Any], str]]:
        """Resolve each source memory_id to its active successor (doc, active_chunks, slice_hint)."""
        if not items:
            return {}
        active_scope = copy.deepcopy(scope) if scope is not None else ScopeFilter()
        if active_scope.status in {"superseded", "archived", "needs-review"}:
            return {}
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
        item_ids = list(dict.fromkeys(memory_id for memory_id, _, _, _ in items))
        with self.index.connection() as connection:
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

            placeholders = ", ".join("?" for _ in item_ids)
            superseded_by_map = {
                str(row["memory_id"]): str(row["superseded_by"] or "").strip()
                for row in connection.execute(
                    f"SELECT memory_id, superseded_by FROM documents WHERE memory_id IN ({placeholders})",
                    item_ids,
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

        resolved: dict[str, tuple[dict[str, object], list[Any], str]] = {}
        for memory_id, path, title, _hit_obj in items:
            if memory_id in resolved:
                continue
            visited: set[str] = {memory_id}
            current_id = memory_id
            current_path = path
            current_title = title
            current_superseded_by = superseded_by_map.get(memory_id, "")
            final_doc: dict[str, object] | None = None
            target_slice_hint = ""

            for _ in range(10):
                next_doc: dict[str, object] | None = None
                if current_superseded_by:
                    if "#" in current_superseded_by:
                        target_slice_hint = current_superseded_by
                    next_doc = _resolve_target(current_superseded_by)
                if next_doc is None and reverse_map:
                    for key in _identity_keys(current_id, current_path, current_title):
                        successor_id = reverse_map.get(key)
                        if not successor_id or successor_id == current_id:
                            continue
                        if successor_id in visited:
                            final_doc = None
                            break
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
                    final_doc = None
                    break
                visited.add(next_id)
                final_doc = next_doc
                current_id = next_id
                current_path = str(next_doc["path"])
                current_title = str(next_doc["title"])
                current_superseded_by = str(next_doc.get("superseded_by") or "").strip()
            else:
                final_doc = None

            if final_doc is None or str(final_doc.get("status", "")) != "active":
                continue
            successor_id = str(final_doc["memory_id"])
            all_chunks = self.index.chunks_for_memories([successor_id]).get(successor_id, [])
            active_chunks = [
                c
                for c in all_chunks
                if str(_row_value(c, "slice_status", "active"))
                not in {"superseded", "archived"}
            ]
            if active_chunks:
                resolved[memory_id] = (final_doc, active_chunks, target_slice_hint)
        return resolved

    def _redirect_superseded(
        self,
        hits: list[SearchHit],
        scope: ScopeFilter | None = None,
        *,
        query: str = "",
    ) -> list[SearchHit]:
        """Resolve superseded_by and reverse supersedes links to active successors."""
        if not hits:
            return hits
        successors = self._resolve_active_successors(
            [(hit.memory_id, hit.path, hit.title, hit) for hit in hits],
            scope,
        )
        if not successors:
            return hits

        query_tokens = set(tokenize(query)) - STOPWORDS
        if not query_tokens and query:
            query_tokens = set(tokenize(query))
        quoted_phrases = _quoted_phrases(query)
        query_ids = query_identifiers(_QUOTED_SPAN_RE.sub(" ", query))

        redirected: list[SearchHit] = []
        seen_keys: set[tuple[str, str]] = set()
        seen_memory_ids: set[str] = set()
        seen_redirected_ids: set[str] = set()
        for hit in hits:
            resolved = successors.get(hit.memory_id)
            if resolved is None:
                if hit.memory_id in seen_redirected_ids:
                    continue
                hit_key = (hit.memory_id, hit.segment_id or hit.heading)
                if hit_key not in seen_keys:
                    seen_keys.add(hit_key)
                    seen_memory_ids.add(hit.memory_id)
                    redirected.append(hit)
                continue
            successor, chunks, target_slice_hint = resolved
            successor_id = str(successor["memory_id"])
            if successor_id in seen_memory_ids or successor_id in seen_redirected_ids:
                continue
            seen_memory_ids.add(successor_id)
            seen_redirected_ids.add(successor_id)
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
                if (
                    reason in {"flagged by feedback", "needs review", "contradicted by external evidence"}
                    or reason.startswith("superseded by ")
                ):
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
                    if any(
                        len(phrase) >= 4 and phrase_in(phrase, successor_searchable)
                        for phrase in quoted_phrases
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

    def active_successor(
        self,
        document: dict[str, object],
        scope: ScopeFilter | None = None,
    ) -> dict[str, object] | None:
        """Return the active successor of a superseded document, if one exists."""
        active_scope = copy.deepcopy(scope) if scope is not None else ScopeFilter()
        active_scope.status = "active"
        memory_id = str(document["memory_id"])
        resolved = self._resolve_active_successors(
            [(memory_id, str(document.get("path") or ""), str(document.get("title") or ""), None)],
            active_scope,
        ).get(memory_id)
        if resolved is None:
            return None
        successor = resolved[0]
        return {
            "memory_id": str(successor["memory_id"]),
            "path": str(successor["path"]),
            "title": str(successor["title"]),
        }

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
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> list[SearchHit]:
        """Two-stage multi-hop bridge expansion over direct note-to-note links."""
        if not hits:
            return hits
        content_query = _coverage_terms(query)
        if len(content_query) < 3:
            return hits
        top = hits[0]
        if top.score < STRONG_HIT_MIN_SCORE:
            return hits
        if _has_exact_match(top):
            return hits

        # Select up to 3 distinct top-ranked seed documents with strong lexical/semantic signal.
        seeds: list[SearchHit] = []
        seen_seed_docs: set[str] = set()
        for hit in hits:
            if hit.memory_id in seen_seed_docs:
                continue
            if hit.score < STRONG_HIT_MIN_SCORE:
                continue
            if "lexical" not in hit.ranks and "semantic" not in hit.ranks:
                continue
            seen_seed_docs.add(hit.memory_id)
            seeds.append(hit)
            if len(seeds) >= 3:
                break
        if not seeds:
            return hits

        graph_filter = self._graph_path_filter(scope, path_filter)
        seed_chunks_map = self.index.chunks_for_memories([s.memory_id for s in seeds])

        # Collect direct note-to-note neighbors from incomplete seed bridges.
        neighbor_edges: dict[str, list[tuple[SearchHit, dict[str, Any], set[str], set[str], str]]] = defaultdict(list)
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
                path_filter=graph_filter,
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
                neighbor_edges[nb_path].append((seed, nb, seed_covered, residual, ctx_text))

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
                SELECT c.*, d.status, d.updated, d.review_after FROM documents d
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

        best_single_cov = max((h.signals.get("query_coverage", 0.0) for h in hits), default=0.0)
        existing_by_key: dict[tuple[str, str], SearchHit] = {
            (hit.memory_id, hit.segment_id or hit.heading): hit
            for hit in hits
        }
        added: list[SearchHit] = []
        for nb_path, edge_records in neighbor_edges.items():
            nb_chunks = chunks_by_path.get(nb_path)
            if not nb_chunks:
                continue
            best_score = 0.0
            best_row: sqlite3.Row | None = None
            best_detail: tuple[float, float, str] = (0.0, 0.0, "")

            for seed, nb_info, seed_covered, residual, ctx_text in edge_records:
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
                    if (
                        seed is top
                        and len(c_exact | c_stem) >= 2
                        and len(seed_covered | c_exact | c_stem) / len(content_query) > best_single_cov
                    ):
                        mult = 0.998 + 0.001 * min(1.0, res_signal)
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

        if added and scope.status not in {"superseded", "archived", "needs-review"}:
            added = self._redirect_superseded(added, scope, query=query)
            kept: list[SearchHit] = []
            for hit in added:
                existing = existing_by_key.get((hit.memory_id, hit.segment_id or hit.heading))
                if existing is not None:
                    existing.score = max(existing.score, hit.score)
                    if "multi-hop graph bridge" not in existing.reasons:
                        existing.reasons.append("multi-hop graph bridge")
                else:
                    kept.append(hit)
            added = kept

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
        if not hits:
            return
        # Keep only one best section per note for bare identifier queries when
        # _bridge_expand is not adding anything; context expansion itself runs
        # on the final hits selected for display.
        # One query avoids a database round trip for each fused result.
        chunks_by_memory = self.index.chunks_for_memories(
            [hit.memory_id for hit in hits]
        )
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
            selected_ordinal = int(selected["ordinal"])
            selected_heading = str(selected["heading"] or "")
            neighbor_rows = [
                chunk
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
            omitted_neighbor_text = False
            appended_chunk_ids: set[str] = set()
            for chunk in neighbor_rows:
                neighbor = self._format_chunk_text(chunk)
                remaining = constants.CONTEXT_MAX_CHARS - len(expanded) - 2
                if remaining <= 0:
                    omitted_neighbor_text = True
                    break
                if len(neighbor) > remaining:
                    omitted_neighbor_text = True
                expanded += "\n\n" + neighbor[:remaining]
                appended_chunk_ids.add(str(chunk["chunk_id"]))
            # Preserve a sentence split across same-heading chunks even when
            # the winning chunk itself fills CONTEXT_MAX_CHARS (and regardless
            # of whether an ordinal - 1 neighbor also existed).
            next_same_heading = next(
                (
                    chunk
                    for chunk in neighbor_rows
                    if int(chunk["ordinal"]) == selected_ordinal + 1
                    and str(chunk["heading"] or "") == selected_heading
                    and str(chunk["chunk_id"]) not in appended_chunk_ids
                ),
                None,
            )
            if next_same_heading is not None:
                next_text = str(next_same_heading["text"] or "")
                overlap_len = constants.CHUNK_OVERLAP_CHARS
                sel_text = str(selected["text"] or "").rstrip()
                max_ol = min(len(sel_text), len(next_text), overlap_len)
                ol = 0
                for k in range(max_ol, 0, -1):
                    if next_text.startswith(sel_text[-k:]):
                        ol = k
                        break
                fresh = next_text[ol:].lstrip()
                if fresh:
                    expanded += "\n" + fresh[:overlap_len]
            # The matching section is always complete. The limit applies only to
            # the text of its neighbors.
            hit.text = expanded
            hit.continuation = omitted_neighbor_text

    def expand_context(
        self,
        hits: list[SearchHit],
        scope: ScopeFilter,
    ) -> None:
        """Expand adjacent note chunks for the final selected hits."""
        distilled = [hit for hit in hits if hit.evidence_class == "distilled"]
        if distilled:
            self._expand_context(distilled, self._plan("", scope))

    def rerank_neighbor_sections(
        self,
        hits: list[SearchHit],
        scope: ScopeFilter,
    ) -> dict[tuple[str, str], list[str]]:
        """Return active neighbor sections in note order for each distilled hit."""
        distilled = [hit for hit in hits if hit.evidence_class == "distilled"]
        if not distilled:
            return {}
        planned = self._plan("", scope)
        chunks_by_memory = self.index.chunks_for_memories(
            [hit.memory_id for hit in distilled]
        )
        present_chunk_ids = {hit.segment_id for hit in distilled if hit.segment_id}
        result: dict[tuple[str, str], list[str]] = {}
        for hit in distilled:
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
            selected_id = str(selected["chunk_id"])
            selected_ordinal = int(selected["ordinal"])
            neighbors: list[str] = []
            for chunk in chunks:
                chunk_id = str(chunk["chunk_id"])
                if chunk_id == selected_id or chunk_id in present_chunk_ids:
                    continue
                if abs(int(chunk["ordinal"]) - selected_ordinal) > 1:
                    continue
                if planned.status == "active" and str(
                    _row_value(chunk, "slice_status", "active")
                ) in {"superseded", "archived"}:
                    continue
                neighbors.append(self._format_chunk_text(chunk))
            if neighbors:
                result[(hit.memory_id, hit.segment_id)] = neighbors
        return result
    def count_identifier_holders(
        self,
        identifier: str,
        scope: ScopeFilter,
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> int:
        """Return how many distinct indexed notes hold ``identifier`` in ``scope``."""
        from .index import IDENTIFIER_ALIAS_PRIORITY, INELIGIBLE_IDENTIFIER_PRIORITY

        where, parameters = scope_sql(
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        max_priority = (
            IDENTIFIER_ALIAS_PRIORITY
            if scope.status == "active"
            else INELIGIBLE_IDENTIFIER_PRIORITY
        )
        with self.index.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT DISTINCT d.memory_id, d.path
                FROM document_identity_aliases i
                JOIN documents d USING(memory_id)
                WHERE i.identity = ? COLLATE NOCASE AND i.priority <= ?
                {scope_clause}
                """,
                (identifier, max_priority, *parameters),
            ).fetchall()
        if path_filter is None:
            return len(rows)
        return sum(1 for row in rows if path_filter(str(row["path"])))

    def search(
        self,
        query: str,
        *,
        scope: ScopeFilter | None = None,
        limit: int | None = None,
        explain: bool = True,
        expand_context: bool = True,
        for_reranker: bool = False,
        path_filter: Callable[[str], bool] | None = None,
    ) -> EvidencePacket:
        started = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        requested_limit = max(
            1, min(limit or constants.DEFAULT_RESULT_LIMIT, constants.RERANK_MAX_DEPTH)
        )
        planned_scope = self._plan(query, scope)
        candidate_limit = max(
            requested_limit * constants.CANDIDATE_MULTIPLIER, constants.CANDIDATE_MIN
        )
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
        fused = self._fuse(
            {"lexical": lexical, "semantic": semantic},
        )
        if path_filter is not None:
            fused = [hit for hit in fused if path_filter(hit.path)]
        provider_latency_ms["fusion"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        feedback_rollups = load_feedback_rollups(self.settings)
        content_hashes = (
            self._content_hashes_for_memories([hit.memory_id for hit in fused])
            if feedback_rollups
            else None
        )
        ranked_pool = self._rerank(
            query,
            fused,
            max(requested_limit + 4, 8),
            window=requested_limit,
            for_reranker=for_reranker,
            feedback_rollups=feedback_rollups,
            content_hashes=content_hashes,
        )
        original_top_id = ranked_pool[0].memory_id if ranked_pool else None
        if planned_scope.status not in {"superseded", "archived", "needs-review"}:
            redirected_pool = self._redirect_superseded(
                ranked_pool,
                planned_scope,
                query=query,
            )
        else:
            redirected_pool = ranked_pool
        if path_filter is not None:
            redirected_pool = [hit for hit in redirected_pool if path_filter(hit.path)]
        bridged_pool = self._bridge_expand(
            query,
            redirected_pool,
            planned_scope,
            max(requested_limit + 4, 8),
            path_filter=path_filter,
        )
        if path_filter is not None:
            bridged_pool = [hit for hit in bridged_pool if path_filter(hit.path)]
        hits = bridged_pool[:requested_limit]
        if feedback_rollups and hits:
            self._attach_contradiction_reasons(hits, feedback_rollups, content_hashes)
        provider_latency_ms["rerank"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        provider_started = time.perf_counter()
        if expand_context:
            self._expand_context(hits, planned_scope)
        provider_latency_ms["context"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        # The word-overlap gate below selects where merge_artifact_evidence puts
        # the raw messages. Blended fusion scores lie in [0, 1].
        top_score = hits[0].score if hits else 0.0
        top = hits[0] if hits else None
        corroborated_text = bool(
            top and "lexical" in top.ranks and "semantic" in top.ranks
        )
        exact_evidence = bool(top and _has_exact_match(top))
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
        lexical_evidence = bool(
            top
            and corroborated_text
            and top_score >= STRONG_HIT_MIN_SCORE
            and top.signals.get("query_coverage", 0.0) >= 0.34
        )
        if (
            lexical_evidence
            and top is not None
            and not (exact_evidence or semantic_evidence)
        ):
            note_text = self._note_text(
                top, active_slices_only=planned_scope.status == "active"
            )
            lexical_evidence = not _unmatched_query_concepts(
                query, *_document_vocabulary(note_text)
            )
        notes_match = exact_evidence or semantic_evidence or lexical_evidence
        return EvidencePacket(
            query=query,
            results=hits,
            plan={
                "scope": asdict(planned_scope),
                "retrievers": ["lexical", "semantic"],
                "fusion": f"RRF(k={constants.RRF_K})",
                "rerank": True,
                "context_expansion": True,
            },
            diagnostics={
                "candidate_counts": {
                    "lexical": len(lexical),
                    "semantic": len(semantic),
                },
                "provider_latency_ms": provider_latency_ms,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "index_snapshot": self.index.path.name,
                "generation_id": self.generation_id,
                "semantic_search": semantic_details,
                "graph": self.graph.health(),
            },
            notes_match=notes_match,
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
            unique_name_only=True,
        )
        if not document:
            return {"found": False, "identity": identity}
        match_priority = self._identity_match_priority(identity, str(document["memory_id"]))
        return {
            "found": True,
            "memory": document,
            "match_priority": match_priority,
            "citation": {
                "path": document["path"],
                "memory_id": document["memory_id"],
            },
        }

    def _identity_match_priority(self, identity: str, memory_id: str) -> int:
        with self.index.connection() as connection:
            row = connection.execute(
                "SELECT MIN(priority) FROM document_identity_aliases "
                "WHERE memory_id = ? AND identity = ? COLLATE NOCASE",
                (memory_id, identity),
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def active_successor_document(
        self,
        document: dict[str, object],
        scope: ScopeFilter | None = None,
    ) -> dict[str, object] | None:
        """Return the full active successor document of a superseded document, if any."""
        active_scope = copy.deepcopy(scope) if scope is not None else ScopeFilter()
        active_scope.status = "active"
        memory_id = str(document["memory_id"])
        resolved = self._resolve_active_successors(
            [(memory_id, str(document.get("path") or ""), str(document.get("title") or ""), None)],
            active_scope,
        ).get(memory_id)
        if resolved is None:
            return None
        return resolved[0]

    def neighbors(
        self,
        identity: str,
        depth: int = 1,
        scope: ScopeFilter | None = None,
        *,
        limit: int = 20,
        path_filter: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        document = self.index.document(
            identity,
            scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        if not document:
            return {"found": False, "identity": identity, "neighbors": []}
        if path_filter is not None and not path_filter(str(document["path"])):
            return {"found": False, "identity": identity, "neighbors": []}
        selected_scope = scope or ScopeFilter(status="")
        target_keys = {
            value: self._declared_target_keys(value) for value in document["related"]
        }
        known = self.index.known_identities(
            set().union(*target_keys.values()),
            selected_scope,
            excluded_source_ids=self.settings.archive_source_ids,
        )
        declared_related: list[str] = []
        for value in document["related"]:
            if not (target_keys[value] & known):
                continue
            if path_filter is not None:
                matched_keys = target_keys[value] & known
                ineligible = False
                for candidate_key in matched_keys:
                    target_doc = self.index.document(
                        candidate_key,
                        selected_scope,
                        excluded_source_ids=self.settings.archive_source_ids,
                    )
                    if target_doc is not None and not path_filter(
                        str(target_doc["path"])
                    ):
                        ineligible = True
                        break
                if ineligible:
                    continue
            declared_related.append(value)
        graph_filter = self._graph_path_filter(selected_scope, path_filter)
        graph_neighbors = self.graph.neighbors(
            str(document["path"]),
            depth=max(1, min(depth, 4)),
            limit=limit,
            path_filter=graph_filter,
        )
        return {
            "found": True,
            "memory": {
                "memory_id": document["memory_id"],
                "path": document["path"],
                "title": document["title"],
            },
            "declared_related": declared_related,
            "graph_neighbors": graph_neighbors,
        }

    def path(
        self,
        source: str,
        target: str,
        scope: ScopeFilter | None = None,
        *,
        path_filter: Callable[[str], bool] | None = None,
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
        if path_filter is not None:
            if left is not None and not path_filter(str(left["path"])):
                left = None
            if right is not None and not path_filter(str(right["path"])):
                right = None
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
        graph_filter = self._graph_path_filter(selected_scope, path_filter)
        chain = self.graph.path(
            str(left["path"]),
            str(right["path"]),
            path_filter=graph_filter,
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
