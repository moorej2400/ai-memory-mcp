"""Layer 4 bounded startup context generator (`MEMORY.md` and scoped briefings).

Enforces strict size budgets (MEMORY.md <= 200 lines and <= 20 KB;
Briefings/<scope>.md <= 120 lines and <= 12 KB) so startup context never
suffers context rot.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .capture import capture_lock
from .config import Settings
from .feedback import (
    count_distinct_episodes,
    feedback_db_path,
    note_body_hash,
)
from .index import PrimaryNote, is_generated_briefing, primary_notes
from .models import MemoryDocument
from .note_store import atomic_write_bytes
from .recall_gate import GateContext, NoteFacts, Section, build_gate_context, check_item
from .recall_masking import mask_text, note_masker
from .slices import parse_note_parts, slugify_heading
from .text import parse_document

MAX_GLOBAL_LINES = 200
MAX_GLOBAL_BYTES = 20 * 1024
MAX_SCOPED_LINES = 120
MAX_SCOPED_BYTES = 12 * 1024
# A note or slice promotes into MEMORY.md only after this many validated
# episodes. An episode needs a new session id and a 24-hour gap from the
# previous counted episode (the feedback rollup rule). Pinning bypasses it.
PROMOTION_MIN_VALIDATED_EPISODES = 2


def is_briefing_excluded_path(rel: str) -> bool:
    """Return True for vault paths that must never feed generated briefings."""
    return rel.startswith((".", "Archive/")) or "/." in rel


def _distinct_validated_episode_counts(
    settings: Settings,
) -> dict[tuple[str, str, str], int]:
    """Count validated episodes per `(target_id, slice_id, content_hash)`.

    Two signals are distinct episodes only when they come from different
    sessions and at least 24 hours apart (`count_distinct_episodes`). Grouping
    by `content_hash` ensures a rewritten note or slice does not inherit
    validations recorded against older text.
    """
    path = feedback_db_path(settings)
    if not path.is_file():
        return {}
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return {}
    try:
        rows = conn.execute(
            """
            SELECT target_id, COALESCE(slice_id, ''), COALESCE(content_hash, ''), session_id, timestamp
            FROM feedback_events
            WHERE outcome = 'validated'
            ORDER BY event_id ASC
            """
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    grouped: dict[tuple[str, str, str], list[tuple[Any, Any]]] = {}
    for target_id, slice_id, content_hash, session_id, timestamp in rows:
        grouped.setdefault((str(target_id), str(slice_id), str(content_hash)), []).append(
            (session_id, timestamp)
        )
    return {key: count_distinct_episodes(events) for key, events in grouped.items()}


def scope_slug(scope: str) -> str:
    """Return a filesystem-safe deterministic slug that avoids non-ASCII/punctuation collisions."""
    cleaned = scope.strip()
    slug = slugify_heading(cleaned)
    if slug == "section" and cleaned.casefold() != "section":
        digest = hashlib.sha256(cleaned.casefold().encode("utf-8")).hexdigest()[:8]
        return f"section-{digest}"
    return slug


def _first_nonempty_line(masked_text: str, fallback: str) -> str:
    lines = [line.strip() for line in masked_text.splitlines() if line.strip()]
    body = [line for line in lines if not line.startswith(("#", "%%"))]
    return next(iter(body or lines), fallback)[:140]


def _frontmatter_lines(
    *,
    memory_id: str,
    title: str,
    reference: str,
    today: str,
) -> list[str]:
    return [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {json.dumps(title)}",
        "type: memory",
        "record_type: summary",
        "domain: work",
        "status: active",
        f"created: {today}",
        f"updated: {today}",
        "provenance:",
        "  - source: system",
        f"    reference: {reference}",
        f"    verified: {today}",
        "---",
        "",
    ]


def _bound_sections(
    header_lines: list[str],
    entry_lines: list[str],
    *,
    max_lines: int,
    max_bytes: int,
) -> tuple[str, int]:
    bounded: list[str] = []
    byte_total = 0
    header_complete = True
    for line in header_lines:
        if len(bounded) >= max_lines:
            header_complete = False
            break
        encoded = (line + "\n").encode("utf-8")
        if byte_total + len(encoded) > max_bytes:
            header_complete = False
            break
        bounded.append(line)
        byte_total += len(encoded)

    retained_entries = 0
    if header_complete:
        for line in entry_lines:
            if len(bounded) >= max_lines:
                break
            encoded = (line + "\n").encode("utf-8")
            if byte_total + len(encoded) > max_bytes:
                break
            bounded.append(line)
            byte_total += len(encoded)
            retained_entries += 1

    content = "\n".join(bounded).rstrip() + "\n"
    return content, retained_entries


@dataclass(slots=True)
class BriefingEntry:
    """One note in a briefing. The text comes from one of its sections."""

    title: str
    text: str
    pinned: bool
    validated: int


def _briefing_notes(settings: Settings) -> Iterator[tuple[str, PrimaryNote | MemoryDocument]]:
    root = settings.memory_root
    if root.is_dir():
        for path, doc in primary_notes(settings):
            rel = path.relative_to(root).as_posix()
            if not is_briefing_excluded_path(rel):
                yield rel, doc


def briefing_entry(
    doc: PrimaryNote | MemoryDocument,
    rel: str,
    context: GateContext,
    episode_counts: dict[tuple[str, str, str], int] | None = None,
) -> BriefingEntry | None:
    """Return the entry of a note, or None when no text of it can be shown.

    The text is the first section that has text. With ``episode_counts``, a
    pinned section replaces it, or else the section with the most validations.
    """
    memory_id = doc.memory_id
    body_hash = note_body_hash(doc.body)
    context.notes[memory_id] = NoteFacts(
        status=doc.status,
        created=doc.created,
        updated=doc.updated,
        file_hash=doc.content_hash,
        body_hash=body_hash,
    )
    sections = [
        Section(
            memory_id=memory_id,
            slice_id=item.slice_id,
            status=item.status,
            sha256=item.slice_sha256,
            updated=item.updated or "",
            heading=item.heading,
            text=item.body,
            kind="briefing",
        )
        for item in parse_note_parts(memory_id, doc.title, doc.body, default_status=doc.status)
    ]
    checked = [(section, check_item(section, context)) for section in sections]
    shown = [(section, decision) for section, decision in checked if decision.show]
    if not shown:
        return None
    mask = note_masker(doc.title, doc.body)
    title = mask(doc.title)
    lead = next((pair for pair in shown if _first_nonempty_line(pair[0].text, "")), shown[0])
    note_feedback = context.rollups.get((memory_id, ""))
    pinned = note_feedback is not None and note_feedback.pinned
    counts = episode_counts or {}
    validated = counts.get((memory_id, "", body_hash), 0)
    best = (False, validated)
    for section, decision in shown if episode_counts is not None else ():
        slug = section.slice_id.partition("#")[2]
        # Feedback can name a section as `mem#slug`, `slug`, or `#slug`.
        names = (section.slice_id, slug, f"#{slug}")
        rollups = [context.rollups.get((memory_id, name)) for name in names]
        rank = (
            any(rollup is not None and rollup.pinned for rollup in rollups),
            max(counts.get((memory_id, name, section.sha256), 0) for name in names),
        )
        pinned, validated = pinned or rank[0], max(validated, rank[1])
        if rank > best:
            best, lead = rank, (section, decision)
    section, decision = lead
    date = f" ({'note: ' if decision.date_scope else ''}{decision.date})" if decision.date else ""
    summary = _first_nonempty_line(mask(section.text), mask(section.heading) or title)
    text = f"[[{title}]] (`{mask(rel, reference=True)}`){date}: {summary}"
    return BriefingEntry(title, text, pinned, validated)


def read_generated_file(settings: Settings, target: Path) -> tuple[bytes | None, str]:
    """Return the bytes of a stored briefing, or a warning when it is not generated.

    Only a generated file can be written again without a loss. A file that the
    server cannot read counts as hand-written, and so does a symbolic link.
    """
    if not os.path.lexists(target):
        return None, ""
    try:
        data = target.read_bytes()
        document = parse_document(target, settings.memory_root, settings.primary_source_id)
        if is_generated_briefing(document) and not target.is_symlink():
            return data, ""
    except (OSError, ValueError, TypeError):
        pass
    name = target.relative_to(settings.memory_root).as_posix()
    return None, f"{name} is not a generated briefing, so the server did not write to it."


def _write_generated_file(
    settings: Settings, target: Path, content: str, warnings: list[str]
) -> None:
    with capture_lock(settings.memory_root):
        before, warning = read_generated_file(settings, target)
        if warning:
            warnings.append(warning)
        else:
            atomic_write_bytes(target, content.encode("utf-8"), before)


def _briefing_result(
    scope: str, path: str, content: str, entry_count: int, context: GateContext
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "scope": scope,
        "path": path,
        "lines": len(content.splitlines()),
        "bytes": len(content.encode("utf-8")),
        "entry_count": entry_count,
        "content": content,
    }
    if context.warnings:
        result["warnings"] = list(context.warnings)
    return result


def generate_global_memory_index(
    settings: Settings,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Build bounded `MEMORY.md` from pinned and repeatedly validated notes/slices."""
    context = build_gate_context(settings, now=datetime.now(timezone.utc))
    episode_counts = _distinct_validated_episode_counts(settings)
    candidate_ids = {key[0] for key in (*context.rollups, *episode_counts)}
    root = settings.memory_root
    candidates: list[BriefingEntry] = []
    for rel, doc in _briefing_notes(settings):
        if doc.memory_id not in candidate_ids:
            continue
        entry = briefing_entry(doc, rel, context, episode_counts)
        if entry and (entry.pinned or entry.validated >= PROMOTION_MIN_VALIDATED_EPISODES):
            candidates.append(entry)
    candidates.sort(key=lambda item: (not item.pinned, -item.validated, item.title.casefold()))
    today = date.today().isoformat()
    header_lines = [
        *_frontmatter_lines(
            memory_id="mem-briefing-global",
            title="Memory Index",
            reference="briefing:global",
            today=today,
        ),
        "# Memory Index",
        "",
        f"Generated: {today}. Bounded Layer 4 pointer map (maximum {MAX_GLOBAL_LINES} lines and 20 KB).",
        "",
        "## Verified Core Entries",
        "",
    ]
    entry_lines: list[str] = []
    if not candidates:
        header_lines.append(
            "- No pinned or validated entries yet. Use `memory_feedback` as agents verify notes."
        )
    else:
        for entry in candidates:
            badge = "[pinned]" if entry.pinned else f"[validated:{entry.validated}]"
            entry_lines.append(f"- {badge} {entry.text}")

    content, retained_count = _bound_sections(
        header_lines,
        entry_lines,
        max_lines=MAX_GLOBAL_LINES,
        max_bytes=MAX_GLOBAL_BYTES,
    )
    target = root / "MEMORY.md"
    if write:
        _write_generated_file(settings, target, content, context.warnings)
    return _briefing_result("global", str(target), content, retained_count, context)


def generate_scoped_briefing(
    settings: Settings,
    scope: str,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Build bounded `Briefings/<scope>.md` (<=120 lines / <=12 KB)."""
    context = build_gate_context(settings, now=datetime.now(timezone.utc))
    slug = scope_slug(scope)
    safe_scope = " ".join(mask_text(scope).split()) or slug
    title_text = f"Briefing: {safe_scope}"
    today = date.today().isoformat()
    root = settings.memory_root
    needle = scope.strip().casefold()
    header_lines: list[str] = [
        *_frontmatter_lines(
            memory_id=f"mem-briefing-scope-{slug}",
            title=title_text,
            reference=f"briefing:{slug}",
            today=today,
        ),
        f"# {title_text}",
        "",
        f"Scoped working brief (maximum {MAX_SCOPED_LINES} lines and 12 KB).",
        "",
        "## Relevant Notes",
        "",
    ]
    entry_lines: list[str] = []
    for rel, doc in _briefing_notes(settings) if needle else ():
        haystack = " ".join(
            [doc.title, doc.path, doc.scope_id or "", *doc.projects, *doc.repos]
        ).casefold()
        entry = briefing_entry(doc, rel, context) if needle in haystack else None
        if entry is not None:
            entry_lines.append(f"- {entry.text}")

    if not entry_lines:
        header_lines.append(f"- No active notes matched scope `{safe_scope}`.")

    content, retained_count = _bound_sections(
        header_lines,
        entry_lines,
        max_lines=MAX_SCOPED_LINES,
        max_bytes=MAX_SCOPED_BYTES,
    )
    target = root / "Briefings" / f"{slug}.md"
    if write:
        _write_generated_file(settings, target, content, context.warnings)
    return _briefing_result(scope, str(target), content, retained_count, context)


def read_briefing(settings: Settings, scope: str | None = None) -> dict[str, Any]:
    """Build the global index or a scoped briefing in memory. This never writes a file.

    A stored file can be older than its notes and their feedback, so it is not used.
    """
    cleaned_scope = (scope or "").strip()
    if not cleaned_scope or cleaned_scope.casefold() == "global":
        return generate_global_memory_index(settings, write=False)
    return generate_scoped_briefing(settings, cleaned_scope, write=False)
