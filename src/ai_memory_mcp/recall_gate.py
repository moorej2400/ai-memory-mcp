"""The final check of every text that recall or a briefing returns.

Evidence, neighbor text, relationship targets, and briefing lines all use
``check_item``. Thus each path has the same rules for status, contradiction,
overdue review, newer messages, and dates.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Literal

from .artifacts.search import parse_utc
from .config import Settings
from .constants import RAW_LEAD_MIN_COVERAGE
from .feedback import (
    BODY_HASH_PREFIX,
    CONTRADICTION_REASON,
    FeedbackRollup,
    contradiction_reason,
    load_feedback_rollups,
    note_body_hash,
    resolve_feedback_rollup,
)
from .models import ChangedSections, ScopeFilter, SearchHit
from .slices import LEGACY_PREFACE_ANCHOR, PREFACE_SLICE_ANCHOR, slugify_heading
from .text import _coverage_terms, _query_coverage

RETIRED_STATUSES = frozenset({"superseded", "archived"})
FEEDBACK_UNREADABLE_WARNING = (
    "Feedback database could not be read; contradiction marks were not checked."
)


@dataclass(frozen=True, slots=True)
class Section:
    """One section of a note.

    Without a slice ID and a heading, it is the complete note. ``kind`` tells
    where the text goes: a result, extra text beside a result, or a briefing.
    """

    memory_id: str
    slice_id: str = ""
    status: str = ""
    sha256: str = ""
    updated: str = ""
    heading: str = ""
    segment_id: str | None = None
    text: str = ""
    kind: Literal["evidence", "neighbor", "briefing"] = "evidence"

    @classmethod
    def from_row(
        cls, row: sqlite3.Row, kind: Literal["evidence", "neighbor"] = "evidence"
    ) -> Section:
        """Build a section from a row of the ``chunks`` table."""
        return cls(
            memory_id=str(row["memory_id"]),
            slice_id=str(row["slice_id"] or ""),
            status=str(row["slice_status"] or ""),
            sha256=str(row["slice_sha256"] or ""),
            updated=str(row["slice_updated"] or ""),
            heading=str(row["heading"] or ""),
            segment_id=str(row["chunk_id"]),
            text=str(row["text"] or ""),
            kind=kind,
        )

    @classmethod
    def from_hit(cls, hit: SearchHit) -> Section:
        return cls(
            memory_id=hit.memory_id,
            slice_id=hit.slice_id,
            status=hit.slice_status,
            sha256=hit.slice_sha256,
            updated=hit.slice_updated,
            heading=hit.heading,
            segment_id=hit.segment_id,
            text=hit.text,
        )


@dataclass(slots=True)
class NoteFacts:
    """The values of a complete note that apply to all its sections."""

    status: str = "active"
    created: str = ""
    updated: str = ""
    review_after: str = ""
    file_hash: str = ""
    body_hash: str = ""


@dataclass(slots=True)
class GateContext:
    now: datetime
    scope_status: str = "active"
    rollups: dict[tuple[str, str], FeedbackRollup] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: dict[str, NoteFacts] = field(default_factory=dict)
    index: Any | None = None
    # The sections that changed in the requested period. None means no period.
    changed: ChangedSections | None = None

    def note(self, memory_id: str) -> NoteFacts:
        return self.notes.get(memory_id) or NoteFacts()

    def load(self, memory_ids: Iterable[str]) -> None:
        """Read the facts of the notes that the context does not have yet."""
        missing = [mid for mid in dict.fromkeys(memory_ids) if mid not in self.notes]
        if self.index is None or not missing:
            return
        with self.index.connection() as connection:
            rows = connection.execute(
                "SELECT memory_id, status, created, updated, review_after, content_hash, body "
                f"FROM documents WHERE memory_id IN ({', '.join('?' for _ in missing)})",
                missing,
            ).fetchall()
        for row in rows:
            memory_id, status, created, updated, review_after, file_hash, body = (
                str(value or "") for value in row
            )
            self.notes[memory_id] = NoteFacts(
                status or "active", created, updated, review_after, file_hash, note_body_hash(body)
            )


@dataclass(slots=True)
class GateDecision:
    """``reasons`` holds the marks of an item that is shown with a warning."""

    show: bool = True
    reasons: list[str] = field(default_factory=list)
    date: str | None = None
    date_scope: Literal["note"] | None = None


def build_gate_context(
    settings: Settings,
    *,
    now: datetime,
    index: Any | None = None,
    memory_ids: Iterable[str] = (),
    scope: ScopeFilter | None = None,
) -> GateContext:
    """Build the context of one recall or one briefing."""
    errors: list[str] = []
    context = GateContext(
        now=now,
        scope_status=scope.status if scope is not None else "active",
        rollups=load_feedback_rollups(settings, errors=errors),
        warnings=[FEEDBACK_UNREADABLE_WARNING] if errors else [],
        index=index,
        changed=scope.changed if scope is not None else None,
    )
    context.load(memory_ids)
    return context


def parse_note_time(value: str) -> datetime | None:
    """Parse a date of a note.

    A date without a time was written as a local date, so it starts at local
    midnight. A chat message from before that moment is not newer.
    """
    raw = value.strip()
    if len(raw) == 10:
        try:
            return datetime.fromisoformat(raw).astimezone()
        except ValueError:
            return None
    return parse_utc(raw)


def valid_date(value: str, now: datetime) -> str:
    """Return an ISO date or datetime, or "" for other text and a future date."""
    moment = parse_note_time(value)
    # A date can come from a time zone that is up to 26 hours ahead of this one.
    return value.strip() if moment and moment <= now + timedelta(hours=26) else ""


def item_date(item: Section, context: GateContext) -> tuple[str | None, Literal["note"] | None]:
    """Return the date of an item, and "note" when a section has no own date."""
    own = valid_date(item.updated, context.now)
    if own:
        return own, None
    note = context.note(item.memory_id)
    date = valid_date(note.updated, context.now) or valid_date(note.created, context.now)
    return date or None, "note" if date and (item.slice_id or item.heading) else None


def period_bound(value: str | date | None, *, end: bool = False) -> datetime | None:
    """Return the first or the last moment of a period.

    A date without a time is a complete local day, as in a note.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        value = date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text)
    try:
        if not isinstance(value, datetime):
            # A clock change can repeat the last hour of a day, so a day ends
            # when the next day starts.
            day = datetime.combine(value + timedelta(days=int(end)), time.min).astimezone()
            return day.astimezone(timezone.utc) - timedelta(microseconds=int(end))
        moment = value.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise ValueError("date_from or date_to is too far in the past or the future.") from None
    if value.tzinfo is None:
        raise ValueError("date_from and date_to must be a date or a time with a timezone.")
    return moment


def in_period(value: str, start: datetime | None, end: datetime | None) -> bool:
    """Tell if the time of a note is in the period. For a date, a part of the day is enough."""
    first = parse_note_time(value)
    if first is None:
        return False
    last = period_bound(value, end=True) if len(value.strip()) == 10 else first
    return (end is None or first <= end) and (start is None or last >= start)


def candidate_feedback_rollups(
    rollups: dict[tuple[str, str], FeedbackRollup], item: Section
) -> list[FeedbackRollup]:
    """Return the feedback that applies to an item, the most specific first."""
    names = [item.slice_id or (slugify_heading(item.heading) if item.heading else "")]
    if item.slice_id.endswith(f"#{PREFACE_SLICE_ANCHOR}"):
        # Earlier releases used another anchor for the text above the sections.
        names.append(f"{item.memory_id}#{LEGACY_PREFACE_ANCHOR}")
    names += [item.segment_id or "", ""]
    found = (resolve_feedback_rollup(rollups, item.memory_id, name) for name in names)
    unique = {rollup.slice_id: rollup for rollup in found if rollup is not None}
    note_level = unique.pop("", None)
    return [*unique.values(), *([note_level] if note_level else [])]


def _contradicted(item: Section, note: NoteFacts, context: GateContext) -> bool:
    for rollup in candidate_feedback_rollups(context.rollups, item) if context.rollups else ():
        if (rollup.last_contradicted_hash or "").startswith(BODY_HASH_PREFIX):
            current_hash = note.body_hash
        else:
            current_hash = (rollup.slice_id and item.sha256) or note.file_hash
        if contradiction_reason(rollup, current_hash or None):
            return True
    return False


def _status_allowed(item: Section, note: NoteFacts, scope_status: str) -> bool:
    if item.kind == "briefing":
        return note.status == "active" and item.status in {"", "active"}
    if scope_status not in {"active", "needs-review"}:
        return item.kind == "neighbor" or not scope_status or note.status == scope_status
    if item.status in RETIRED_STATUSES:
        return False
    if item.kind == "neighbor":
        return True
    return note.status in {"active", "needs-review"} and (
        scope_status == "active" or "needs-review" in {note.status, item.status}
    )


def check_item(item: Section, context: GateContext) -> GateDecision:
    """Decide for one item: show it, show it with reasons, or drop it."""
    if context.changed is not None and item.segment_id not in context.changed.sections:
        return GateDecision(show=False)
    note = context.note(item.memory_id)
    contradicted = _contradicted(item, note, context)
    if not _status_allowed(item, note, context.scope_status) or (
        contradicted and item.kind != "evidence"
    ):
        return GateDecision(show=False)
    reasons = ["needs review"] if "needs-review" in {note.status, item.status} else []
    review_at = parse_note_time(note.review_after)
    if review_at is not None and review_at < context.now:
        # A section that changed after the review date does not need this review.
        own = parse_note_time(valid_date(item.updated, context.now))
        if own is None or own < review_at:
            reasons.append("review overdue")
    if contradicted:
        reasons.append(CONTRADICTION_REASON)
    return GateDecision(True, reasons, *item_date(item, context))


def check_note(
    memory_id: str, sections: Sequence[Section], context: GateContext
) -> tuple[GateDecision, list[Section]]:
    """Check a complete note: each section with its own date, then one common decision.

    Also return the sections that recall can show.
    """
    checked = [(item, check_item(item, context)) for item in sections]
    shown = [(item, decision) for item, decision in checked if decision.show]
    reasons = dict.fromkeys(reason for _, decision in shown for reason in decision.reasons)
    date = item_date(Section(memory_id), context)
    return GateDecision(bool(shown), list(reasons), *date), [item for item, _ in shown]


def _newer_message(
    hit: SearchHit,
    sections: Iterable[Section],
    messages: list[tuple[datetime, str | None]],
    terms: set[str],
    context: GateContext,
) -> bool:
    """Tell if a message is newer than a section that also covers the query."""
    for item in sections:
        changed = parse_note_time(item_date(item, context)[0] or "")
        if changed is None or not any(sent > changed for sent, _ in messages):
            continue
        part = replace(hit, heading=item.heading, text=item.text)
        if _query_coverage(terms, part) >= RAW_LEAD_MIN_COVERAGE:
            return True
    return False


def _replacement_warnings(hits: Sequence[SearchHit]) -> list[str]:
    """Report each replacement that needs review, from the notes that are returned."""
    shown = {hit.memory_id for hit in hits}
    warnings = []
    for pair in dict.fromkeys(hit.unreviewed_replacement for hit in hits):
        if pair is None:
            continue
        old_id, new_id, new_path = pair
        missing = [memory_id for memory_id in (old_id, new_id) if memory_id not in shown]
        result = (
            f"this result does not include {' and '.join(missing)}"
            if missing
            else "both notes are returned"
        )
        warnings.append(
            f"Replacement note {new_id} ({new_path}) for {old_id} "
            f"has status needs-review; {result}."
        )
    return warnings


def gate_hits(
    query: str,
    hits: Sequence[SearchHit],
    context: GateContext,
    *,
    supporting: Mapping[str, Sequence[str]] | None = None,
    note_rows: Mapping[str, Sequence[Any]] | None = None,
) -> tuple[list[tuple[SearchHit, GateDecision]], list[str]]:
    """Check all hits. Return the hits to show with their decisions, and the warnings.

    ``note_rows`` holds the sections of each note when the hits show complete
    notes. ``supporting`` holds the messages that each note already cites.
    """
    terms = _coverage_terms(query)
    messages = [
        (sent, hit.artifact_uri)
        for hit in hits
        if hit.evidence_class != "distilled"
        and (sent := parse_utc(hit.occurred_at)) is not None
        and _query_coverage(terms, hit) >= RAW_LEAD_MIN_COVERAGE
    ]
    context.load(hit.memory_id for hit in hits if hit.evidence_class == "distilled")
    kept: list[tuple[SearchHit, GateDecision]] = []
    warnings = list(context.warnings)
    for hit in hits:
        if hit.evidence_class != "distilled":
            kept.append((hit, GateDecision()))
            continue
        sections = [Section.from_hit(hit)]
        if note_rows is None:
            decision = check_item(sections[0], context)
        else:
            rows = [Section.from_row(row) for row in note_rows.get(hit.memory_id, ())]
            decision, sections = check_note(hit.memory_id, rows or sections, context)
        if not decision.show:
            continue
        cited = set((supporting or {}).get(hit.memory_id, ()))
        uncited = [message for message in messages if message[1] not in cited]
        if _newer_message(hit, sections, uncited, terms, context):
            decision.reasons.append("newer message")
        hit.reasons = list(dict.fromkeys([*hit.reasons, *decision.reasons]))
        warnings.extend(hit.warnings)
        if note_rows is not None and context.note(hit.memory_id).status == "needs-review":
            warnings.append(f"Note {hit.memory_id} is marked needs-review.")
        if CONTRADICTION_REASON in decision.reasons:
            warnings.append(
                "One or more returned memories are flagged as contradicted by external evidence."
                if note_rows is None
                else f"Note {hit.memory_id} has an active contradiction from external evidence."
            )
        kept.append((hit, decision))
    warnings.extend(_replacement_warnings([hit for hit, _ in kept]))
    return kept, list(dict.fromkeys(warnings))
