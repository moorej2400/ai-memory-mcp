"""Layer 4 bounded startup context generator (`MEMORY.md` and scoped briefings).

Enforces strict size budgets (MEMORY.md <= 200 lines and <= 20 KB;
Briefings/<scope>.md <= 120 lines and <= 12 KB) so startup context never
suffers context rot.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

from .config import Settings
from .feedback import (
    count_distinct_episodes,
    feedback_db_path,
    is_contradiction_active,
    load_feedback_rollups,
    note_body_hash,
)
from .index import _eligible_markdown
from .slices import active_sections, parse_markdown_slices, slugify_heading
from .recall_masking import mask_text, note_masker
from .text import parse_document

MAX_GLOBAL_LINES = 200
MAX_GLOBAL_BYTES = 20 * 1024
MAX_SCOPED_LINES = 120
MAX_SCOPED_BYTES = 12 * 1024
# A note or slice promotes into MEMORY.md only after this many validated
# episodes. An episode needs a new session id and a 24-hour gap from the
# previous counted episode (the feedback rollup rule). Pinning bypasses it.
PROMOTION_MIN_VALIDATED_EPISODES = 2


def is_restricted_path(rel: str) -> bool:
    """Return True when any segment of a vault-relative path is `restricted`.

    This matches the indexer and capture rule: a directory named
    `Restricted` (in any letter case) at any depth hides its notes.
    """
    normalized = rel.replace("\\", "/")
    return any(part.casefold() == "restricted" for part in PurePosixPath(normalized).parts)


def is_briefing_excluded_path(rel: str) -> bool:
    """Return True for vault paths that must never feed generated briefings."""
    return (
        rel.startswith(".")
        or "/." in rel
        or rel == "MEMORY.md"
        or rel.startswith("Archive/")
        or rel.startswith("Briefings/")
        or is_restricted_path(rel)
    )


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


def _bound_markdown(lines: list[str], *, max_lines: int, max_bytes: int) -> str:
    content, _ = _bound_sections(
        lines,
        [],
        max_lines=max_lines,
        max_bytes=max_bytes,
    )
    return content


def generate_global_memory_index(
    settings: Settings,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Build bounded `MEMORY.md` from pinned and repeatedly validated notes/slices."""
    rollups = load_feedback_rollups(settings)
    episode_counts = _distinct_validated_episode_counts(settings)
    candidates: list[tuple[int, int, str, str, str]] = []
    root = settings.memory_root
    if root.is_dir():
        for path in _eligible_markdown(root):
            rel = path.relative_to(root).as_posix()
            if is_briefing_excluded_path(rel):
                continue
            try:
                doc = parse_document(path, root, source_id=settings.primary_source_id)
            except Exception:
                continue
            if doc.status != "active":
                continue
            current_body_hash = note_body_hash(doc.body)
            doc_rollup = rollups.get((doc.memory_id, ""))
            if is_contradiction_active(doc_rollup, current_body_hash):
                continue
            pinned = 1 if (doc_rollup and doc_rollup.pinned) else 0
            validated = episode_counts.get((doc.memory_id, "", current_body_hash), 0)
            slices = parse_markdown_slices(
                doc.memory_id, doc.title, doc.body, default_status=doc.status
            )
            mask = note_masker(doc.title, doc.body)
            safe_title = mask(doc.title)
            best_summary = _first_nonempty_line(mask(active_sections(doc.body)[0]), safe_title)
            pinned_slice_best: tuple[int, str] | None = None
            for s in slices:
                if s.status != "active":
                    continue
                # Feedback can name a slice as `mem#slug`, `slug`, or `#slug`.
                slice_keys: list[str] = [s.slice_id]
                if "#" in s.slice_id:
                    short_slug = s.slice_id.split("#", 1)[1]
                    if short_slug:
                        slice_keys.extend((short_slug, f"#{short_slug}"))
                matching_rollups = [
                    (key, rollups[(doc.memory_id, key)])
                    for key in slice_keys
                    if (doc.memory_id, key) in rollups
                ]
                if not matching_rollups:
                    continue
                if any(
                    is_contradiction_active(sr, s.slice_sha256)
                    for _, sr in matching_rollups
                ):
                    continue
                slice_validated = max(
                    (
                        episode_counts.get((doc.memory_id, key, s.slice_sha256), 0)
                        for key, _ in matching_rollups
                    ),
                    default=0,
                )
                slice_pinned = any(sr.pinned for _, sr in matching_rollups)
                if slice_pinned:
                    pinned = 1
                    slice_summary = _first_nonempty_line(mask(s.body), mask(s.heading))
                    if (
                        pinned_slice_best is None
                        or slice_validated > pinned_slice_best[0]
                    ):
                        pinned_slice_best = (slice_validated, slice_summary)
                    if slice_validated > validated:
                        validated = slice_validated
                elif slice_validated > validated:
                    validated = slice_validated
                    best_summary = _first_nonempty_line(mask(s.body), mask(s.heading))
            if pinned_slice_best is not None:
                best_summary = pinned_slice_best[1]
            if pinned or validated >= PROMOTION_MIN_VALIDATED_EPISODES:
                candidates.append(
                    (
                        pinned,
                        validated,
                        safe_title,
                        mask(rel, reference=True),
                        best_summary,
                    )
                )

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2].casefold()))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    header_lines = [
        *_frontmatter_lines(
            memory_id="mem-briefing-global",
            title="Memory Index",
            reference="briefing:global",
            today=now,
        ),
        "# Memory Index",
        "",
        f"Generated: {now}. Bounded Layer 4 pointer map (maximum {MAX_GLOBAL_LINES} lines and 20 KB).",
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
        for pinned, validated, title, rel, summary in candidates:
            badge = "[pinned]" if pinned else f"[validated:{validated}]"
            entry_lines.append(f"- {badge} [[{title}]] (`{rel}`): {summary}")

    content, retained_count = _bound_sections(
        header_lines,
        entry_lines,
        max_lines=MAX_GLOBAL_LINES,
        max_bytes=MAX_GLOBAL_BYTES,
    )
    target = root / "MEMORY.md"
    if write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return {
        "scope": "global",
        "path": str(target),
        "lines": len(content.splitlines()),
        "bytes": len(content.encode("utf-8")),
        "entry_count": retained_count,
        "content": content,
    }


def generate_scoped_briefing(
    settings: Settings,
    scope: str,
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Build bounded `Briefings/<scope>.md` (<=120 lines / <=12 KB)."""
    rollups = load_feedback_rollups(settings)
    slug = scope_slug(scope)
    safe_scope = " ".join(mask_text(scope).split()) or slug
    title_text = f"Briefing: {safe_scope}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    root = settings.memory_root
    header_lines: list[str] = [
        *_frontmatter_lines(
            memory_id=f"mem-briefing-scope-{slug}",
            title=title_text,
            reference=f"briefing:{slug}",
            today=now,
        ),
        f"# {title_text}",
        "",
        f"Scoped working brief (maximum {MAX_SCOPED_LINES} lines and 12 KB).",
        "",
        "## Relevant Notes",
        "",
    ]
    entry_lines: list[str] = []
    needle = scope.strip().casefold()
    if root.is_dir() and needle:
        for path in _eligible_markdown(root):
            rel = path.relative_to(root).as_posix()
            if is_briefing_excluded_path(rel):
                continue
            try:
                doc = parse_document(path, root, source_id=settings.primary_source_id)
            except Exception:
                continue
            if doc.status != "active":
                continue
            current_body_hash = note_body_hash(doc.body)
            doc_rollup = rollups.get((doc.memory_id, ""))
            if is_contradiction_active(doc_rollup, current_body_hash):
                continue
            haystack = " ".join(
                [doc.title, doc.path, doc.scope_id or "", *doc.projects, *doc.repos]
            ).casefold()
            if needle in haystack:
                mask = note_masker(doc.title, doc.body)
                safe_title = mask(doc.title)
                summary = _first_nonempty_line(mask(active_sections(doc.body)[0]), safe_title)
                entry_lines.append(f"- [[{safe_title}]] (`{mask(rel, reference=True)}`): {summary}")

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
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return {
        "scope": scope,
        "path": str(target),
        "lines": len(content.splitlines()),
        "bytes": len(content.encode("utf-8")),
        "entry_count": retained_count,
        "content": content,
    }


def read_briefing(settings: Settings, scope: str | None = None) -> dict[str, Any]:
    """Read or generate the global `MEMORY.md` or a scoped briefing."""
    cleaned_scope = (scope or "").strip()
    if not cleaned_scope or cleaned_scope.casefold() == "global":
        target = settings.memory_root / "MEMORY.md"
        if target.is_file():
            raw = target.read_text(encoding="utf-8")
            content = _bound_markdown(
                note_masker(raw)(raw).splitlines(),
                max_lines=MAX_GLOBAL_LINES,
                max_bytes=MAX_GLOBAL_BYTES,
            )
            return {
                "scope": "global",
                "path": str(target),
                "lines": len(content.splitlines()),
                "bytes": len(content.encode("utf-8")),
                "content": content,
            }
        return generate_global_memory_index(settings, write=False)
    slug = scope_slug(cleaned_scope)
    target = settings.memory_root / "Briefings" / f"{slug}.md"
    if target.is_file():
        raw = target.read_text(encoding="utf-8")
        content = _bound_markdown(
            note_masker(raw)(raw).splitlines(),
            max_lines=MAX_SCOPED_LINES,
            max_bytes=MAX_SCOPED_BYTES,
        )
        return {
            "scope": cleaned_scope,
            "path": str(target),
            "lines": len(content.splitlines()),
            "bytes": len(content.encode("utf-8")),
            "content": content,
        }
    return generate_scoped_briefing(settings, cleaned_scope, write=False)
