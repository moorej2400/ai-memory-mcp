"""Vertical addressable memory slices inside Obsidian-readable Markdown.

Every CommonMark H2/H3 section is automatically an implicit slice
(`mem-id#heading-slug`). When a slice needs independent status, kind,
provenance, or supersession metadata, ONLY the server writes a single
Obsidian-hidden comment line (`%% slice: ... %%`) directly under the heading.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml

from .artifacts.schema import ClosingSQLiteConnection
from .capture import safe_memory_path
from .config import Settings
from .frontmatter import plain_lines, split_frontmatter, split_lines
from .intake import is_iso_date, parse_markdown
from .note_store import (
    BOM,
    find_version,
    note_digest,
    note_id_of,
    note_versions,
    version_bytes,
    write_note_locked,
)
from .recall_masking import reject_masked_references
from .text import (
    HEADING_RE,
    _strip_slice_comments,
    content_hash,
    iter_fence_lines,
    load_yaml_frontmatter,
    normalize_status_checked,
    query_identifiers,
    read_note_header,
    unclosed_fence_marker,
)


class SliceNotFoundError(LookupError):
    """Raised when a memory note exists but the requested slice_id is absent."""

SliceKind = Literal["fact", "preference", "procedure", "decision", "state", "episode"]
VALID_SLICE_KINDS = frozenset(
    {"fact", "preference", "procedure", "decision", "state", "episode"}
)
SLICE_COMMENT_RE = re.compile(r"^\s*%%\s*slice:\s*(.+?)\s*%%\s*$")
# The ID of a note without a memory_id is `path:` and its path. A path can contain spaces,
# so this value ends at the next key that `format_slice_comment` writes.
_KV_RE = re.compile(
    r"([a-z_]+)=(path:.*?(?=\s+(?:kind|status|verified|superseded_by|source|updated)=|\s*$)|\S+)"
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
# The heading-less preface slice uses an anchor that no heading slug can
# produce (`slugify_heading` never emits `_`), so it cannot collide with a
# real `## Overview` section. `overview` stays a read alias for old ids.
PREFACE_SLICE_ANCHOR = "_overview"
LEGACY_PREFACE_ANCHOR = "overview"
SLICE_BOUNDARY_LEVELS = (1, 2, 3)
H1_LINE_RE = re.compile(r"#\s+")
_INACTIVE_SLICE_STATUSES = frozenset({"superseded", "archived"})
_FILENAME_UNSAFE_RE = re.compile(r'[<>:"/\\|?*]+')
_UPDATED_KEY_RE = re.compile(r"\s+updated=[^\s%]+")
_EMPTY_COMMENT = "%% slice: %%"


def undated_comment(line: str) -> str:
    """Return a slice comment without its date, or "" when it holds only a date.

    A date is not text: the same text on another day has the same hash.
    """
    undated = _UPDATED_KEY_RE.sub("", line) if SLICE_COMMENT_RE.match(line) else line
    return "" if undated == _EMPTY_COMMENT != line else undated


def _line_ending(line: str) -> str:
    return line[len(line.rstrip("\r\n")) :]


def _today_iso() -> str:
    # Recall reads a date without a time as a local date, so write a local date.
    return date.today().isoformat()


@dataclass(frozen=True, slots=True)
class MarkdownSlice:
    slice_id: str
    memory_id: str
    heading: str
    heading_path: str
    kind: str
    status: str
    line_start: int
    line_end: int
    body: str
    slice_sha256: str
    identifiers: tuple[str, ...]
    superseded_by: str | None = None
    source_ref: str | None = None
    verified_count: int = 0
    status_warning: str | None = None
    updated: str | None = None


def slugify_heading(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().casefold()).strip("-")
    return slug or "section"


def _topic_code(topic: str) -> str:
    """Return a short stable hex code derived from the exact normalized topic."""
    folded = " ".join(topic.strip().split()).casefold()
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()[:6]


def _topic_needs_code(topic: str, base_slug: str) -> bool:
    """Return True when the slug or filename loses characters from ``topic``."""
    folded = " ".join(topic.strip().split()).casefold()
    return (
        bool(re.search(r"[^a-z0-9\s-]", folded))
        or (base_slug == "section" and folded != "section")
    )


def _sanitize_heading(raw: str) -> str:
    """Normalize a section heading to one clean line without Markdown markers."""
    cleaned = " ".join(raw.replace("\r", " ").replace("\n", " ").split())
    cleaned = re.sub(r"^(?:#+|%%)\s*", "", cleaned).strip()
    cleaned = cleaned.replace("%%", "").strip()
    cleaned = " ".join(cleaned.split())
    return cleaned


def _sanitize_slice_id(raw: str, *, default_memory_id: str) -> str:
    """Canonicalize an explicit slice_id so metadata comments round-trip verbatim."""
    text = " ".join(raw.replace("\r", " ").replace("\n", " ").split()).strip()
    bare = text.lstrip("#")
    if not bare:
        return ""
    if "#" in bare:
        owner, frag = bare.split("#", 1)
        owner_clean = owner.strip()
        frag_clean = (
            PREFACE_SLICE_ANCHOR
            if frag.strip() == PREFACE_SLICE_ANCHOR
            else slugify_heading(frag)
        )
        return f"{owner_clean or default_memory_id}#{frag_clean}"
    frag_clean = (
        PREFACE_SLICE_ANCHOR
        if bare == PREFACE_SLICE_ANCHOR
        else slugify_heading(bare)
    )
    return f"{default_memory_id}#{frag_clean}"


def _sanitize_claim(claim: str) -> str:
    """Demote H2/H3 headings outside code fences and reject raw slice markers."""
    unclosed = unclosed_fence_marker(claim)
    if unclosed is not None:
        raise ValueError(
            f"Unclosed code fence ({unclosed}). Close every fenced code block before saving."
        )
    lines = plain_lines(claim.strip())
    out: list[str] = []
    for line, in_fence in iter_fence_lines(lines):
        if not in_fence:
            if SLICE_COMMENT_RE.match(line) or re.match(r"^\s*%%\s*slice:", line):
                raise ValueError(
                    "Claim text cannot contain raw '%% slice:' metadata markers."
                )
            heading_match = HEADING_RE.match(line)
            if heading_match is not None and len(heading_match.group(1)) in SLICE_BOUNDARY_LEVELS:
                out.append(f"#### {heading_match.group(2).strip()}")
                continue
        out.append(line)
    return "\n".join(out).strip()


def parse_slice_comment(line: str) -> dict[str, str]:
    match = SLICE_COMMENT_RE.match(line)
    if not match:
        return {}
    return {k: v for k, v in _KV_RE.findall(match.group(1))}


def format_slice_comment(
    *,
    slice_id: str,
    kind: str = "fact",
    status: str = "active",
    superseded_by: str | None = None,
    source_ref: str | None = None,
    verified: int | None = None,
    updated: str | None = None,
) -> str:
    """Server-only formatter for Obsidian-hidden slice metadata comments."""
    parts = [f"id={slice_id}", f"kind={kind}", f"status={status}"]
    if verified is not None and verified > 0:
        parts.append(f"verified={verified}")
    if superseded_by:
        parts.append(f"superseded_by={superseded_by}")
    if source_ref:
        safe_ref = re.sub(r"\s+", "_", source_ref.replace("%%", "").strip())
        if safe_ref:
            parts.append(f"source={safe_ref}")
    if is_iso_date(updated):
        parts.append(f"updated={updated}")
    return f"%% slice: {' '.join(parts)} %%"


def _unique_slice_id(memory_id: str, base_slug: str, used_ids: set[str]) -> str:
    """Return the first `memory_id#base`, `#base-2`, ... that no slice uses yet."""
    candidate = f"{memory_id}#{base_slug}"
    counter = 1
    while candidate in used_ids:
        counter += 1
        candidate = f"{memory_id}#{base_slug}-{counter}"
    return candidate


def parse_markdown_slices(
    memory_id: str,
    title: str,
    body: str,
    *,
    default_status: str = "active",
    line_offset: int = 0,
) -> list[MarkdownSlice]:
    """Parse fence-aware H2/H3 slices with exact 1-based line spans.

    `line_offset` is the number of file lines before `body` (the frontmatter
    block and any stripped blank lines). With it, `line_start`/`line_end` are
    real 1-based line numbers of the Markdown file.

    Slice boundaries are H1, H2, and H3 headings. H4-H6 headings stay inside
    their parent slice. H1 headings before the first H2/H3 heading are the
    note title and preface. A later H1 starts its own top-level slice, so it
    is never folded silently into the previous slice.
    """
    lines = plain_lines(body)
    heading_rows: list[tuple[int, int, str]] = []  # (0-idx, level, text)

    for idx, (line, in_fence) in enumerate(iter_fence_lines(lines)):
        if not in_fence:
            match = HEADING_RE.match(line)
            if match is not None:
                level = len(match.group(1))
                if level in SLICE_BOUNDARY_LEVELS:
                    heading_rows.append((idx, level, match.group(2).strip()))

    first_section = next(
        (pos for pos, row in enumerate(heading_rows) if row[1] in (2, 3)),
        None,
    )
    heading_rows = [] if first_section is None else heading_rows[first_section:]

    if not heading_rows:
        body_clean = "\n".join(lines).strip()
        if not body_clean:
            return []
        sid = f"{memory_id}#{PREFACE_SLICE_ANCHOR}"
        # Count from the first non-blank line. The indexer gets a body without
        # the blank lines after the frontmatter, and `memory_read` gets them,
        # so both callers then report the same file line.
        leading_blank = next(
            (idx for idx, line in enumerate(lines) if line.strip()), 0
        )
        return [
            MarkdownSlice(
                slice_id=sid,
                memory_id=memory_id,
                heading=title,
                heading_path=title,
                kind="fact",
                status=default_status,
                line_start=line_offset + leading_blank + 1,
                line_end=line_offset + max(1, len(lines)),
                body=body_clean,
                slice_sha256=content_hash(body_clean),
                identifiers=tuple(query_identifiers(body_clean)),
            )
        ]

    # Pass 1: read the server-written metadata comment of each section.
    sections: list[tuple[int, int, int, str, dict[str, str], list[str], str]] = []
    for pos, (start_idx, level, heading_text) in enumerate(heading_rows):
        end_idx = (
            heading_rows[pos + 1][0] if pos + 1 < len(heading_rows) else len(lines)
        )
        section_lines = lines[start_idx + 1 : end_idx]
        meta: dict[str, str] = {}
        body_lines = section_lines
        hashed_lines = lines[start_idx:end_idx]
        for i, sline in enumerate(section_lines):
            if not sline.strip():
                continue
            parsed = parse_slice_comment(sline)
            if parsed:
                meta = parsed
                body_lines = section_lines[:i] + section_lines[i + 1 :]
                hashed_lines[i + 1 : i + 2] = filter(None, [undated_comment(sline)])
            break
        raw_block = "\n".join(hashed_lines).strip()
        sections.append((start_idx, end_idx, level, heading_text, meta, body_lines, raw_block))

    # Pass 2: issue ids. Explicit ids are reserved first so that an implicit
    # heading slug never takes an id that a metadata comment already claims.
    # A manual id that an earlier section already claims is a duplicate. The
    # later section gets its own derived id, so one id never names two slices.
    used_ids: set[str] = {
        meta["id"] for *_, meta, _, _ in sections if meta.get("id")
    }
    claimed_explicit: set[str] = set()
    slices: list[MarkdownSlice] = []
    parent_h2 = ""
    for start_idx, end_idx, level, heading_text, meta, body_lines, raw_block in sections:
        if level <= 2:
            parent_h2 = heading_text
            heading_path = f"{title} > {heading_text}"
        else:
            heading_path = (
                f"{title} > {parent_h2} > {heading_text}"
                if parent_h2
                else f"{title} > {heading_text}"
            )
        explicit_id = meta.get("id")
        if explicit_id and explicit_id not in claimed_explicit:
            slice_id = explicit_id
            claimed_explicit.add(explicit_id)
        else:
            slice_id = _unique_slice_id(
                memory_id, slugify_heading(heading_text), used_ids
            )
            used_ids.add(slice_id)
        kind = meta.get("kind", "fact")
        if kind not in VALID_SLICE_KINDS:
            kind = "fact"
        raw_slice_status = meta.get("status")
        status_warning: str | None = None
        if raw_slice_status is not None:
            status, known = normalize_status_checked(raw_slice_status)
            if not known:
                status_warning = (
                    f"Unknown status {raw_slice_status!r} in slice {slice_id!r}; "
                    "indexed as 'needs-review'."
                )
        else:
            status = default_status
        verified_count = 0
        if "verified" in meta:
            try:
                verified_count = int(meta["verified"])
            except ValueError:
                verified_count = 0
        text_body = "\n".join(body_lines).strip()
        slices.append(
            MarkdownSlice(
                slice_id=slice_id,
                memory_id=memory_id,
                heading=heading_text,
                heading_path=heading_path,
                kind=kind,
                status=status,
                line_start=line_offset + start_idx + 1,
                line_end=line_offset + end_idx,
                body=text_body,
                slice_sha256=content_hash(raw_block),
                identifiers=tuple(query_identifiers(f"{heading_text}\n{text_body}")),
                superseded_by=meta.get("superseded_by"),
                source_ref=meta.get("source"),
                verified_count=verified_count,
                status_warning=status_warning,
                updated=meta["updated"] if is_iso_date(meta.get("updated")) else None,
            )
        )
    return slices


def own_preface(body: str, slices: list[MarkdownSlice], *, line_offset: int = 0) -> str:
    """Return the text between the title and the first section.

    Earlier releases copied the first claim line there. Text that a section
    also holds is such a copy. It belongs to the section, and takes its
    status, so the result is then empty.
    """
    if not slices:
        return ""
    lines = plain_lines(body)[: slices[0].line_start - 1 - line_offset]
    text = _strip_slice_comments(
        "\n".join(line for line in lines if not H1_LINE_RE.match(line)), SLICE_COMMENT_RE
    )
    return "" if any(text in item.body for item in slices) else text


def preface_slice(
    body: str, slices: list[MarkdownSlice], *, status: str = "active", line_offset: int = 0
) -> MarkdownSlice | None:
    """Return the own text above the first section as a slice.

    A note without sections has no such slice. Its complete text is a slice already.
    """
    text = own_preface(body, slices, line_offset=line_offset)
    if not text:
        return None
    return replace(
        slices[0],
        slice_id=f"{slices[0].memory_id}#{PREFACE_SLICE_ANCHOR}",
        heading=PREFACE_SLICE_ANCHOR,
        heading_path=PREFACE_SLICE_ANCHOR,
        kind="fact",
        status=status,
        line_start=line_offset + 1,
        line_end=slices[0].line_start - 1,
        body=text,
        slice_sha256=content_hash(text),
        identifiers=(),
        superseded_by=None,
        source_ref=None,
        verified_count=0,
        status_warning=None,
        updated=None,
    )


def parse_note_parts(
    memory_id: str, title: str, body: str, *, default_status: str = "active"
) -> list[MarkdownSlice]:
    """Return every part of a note that recall can show: the preface and the sections."""
    slices = parse_markdown_slices(memory_id, title, body, default_status=default_status)
    preface = preface_slice(body, slices, status=default_status)
    return [preface, *slices] if preface else slices


def active_sections(body: str) -> tuple[str, bool]:
    """Return a note body without its superseded and archived sections.

    The second value is True when the body has no such section. The body then
    comes back unchanged.
    """
    slices = parse_markdown_slices("", "", body)
    active = [item for item in slices if item.status not in _INACTIVE_SLICE_STATUSES]
    if len(active) == len(slices):
        return body, True
    lines = split_lines(body)
    kept = lines[: slices[0].line_start - 1]
    if not own_preface(body, slices):
        kept = [line for line in kept if H1_LINE_RE.match(line)]
    for item in active:
        kept.extend(lines[item.line_start - 1 : item.line_end])
    return "".join(kept), False


def _split_frontmatter_with_offset(raw: str) -> tuple[list[str], int, str]:
    """Return `(all_lines_with_endings, body_start_idx, body_text)` with exact line alignment."""
    raw_lines = split_lines(raw)
    if raw_lines and raw_lines[0].rstrip() == "---":
        for index in range(1, len(raw_lines)):
            if raw_lines[index].rstrip() in {"---", "..."}:
                body_start = index + 1
                return raw_lines, body_start, "".join(raw_lines[body_start:])
    return raw_lines, 0, "".join(raw_lines)


def _find_matching_slice(
    slices: list[MarkdownSlice],
    selector: str,
) -> MarkdownSlice | None:
    clean = selector.strip()
    if not clean:
        return None
    bare = clean.lstrip("#")
    for s in slices:
        if s.slice_id == clean or s.slice_id == bare:
            return s
    if bare:
        for s in slices:
            if "#" in s.slice_id and s.slice_id.split("#", 1)[1] == bare:
                return s
    slug_source = bare.split("#", 1)[1] if "#" in bare else bare
    # No heading has the anchor `_overview`, so it never selects an `Overview` section.
    slug = "" if slug_source == PREFACE_SLICE_ANCHOR else slugify_heading(slug_source)
    for s in slices:
        if "#" in s.slice_id and s.slice_id.split("#", 1)[1] == slug:
            return s
    for s in slices:
        if slugify_heading(s.heading) == slug:
            return s
    if slug_source in {LEGACY_PREFACE_ANCHOR, PREFACE_SLICE_ANCHOR}:
        # Old ids used `#overview` for the heading-less preface slice.
        return next((s for s in slices if s.slice_id.endswith(f"#{PREFACE_SLICE_ANCHOR}")), None)
    return None


_FALLBACK_SCAN_MAX_FILES = 20_000
_FALLBACK_HEAD_BYTES = 16_384


def _slice_owner(selector: str | None) -> str:
    """Return the memory ID in front of `#`, or an empty string."""
    return (selector or "").strip().lstrip("#").rpartition("#")[0]


def _require_slice_owner(
    selectors: Iterable[str | None], memory_id: str, slices: list[MarkdownSlice]
) -> None:
    """Raise ValueError when a slice ID names a section of a different note."""
    for selector in selectors:
        owner = _slice_owner(selector)
        bare = (selector or "").strip().lstrip("#")
        if owner and owner != memory_id and all(s.slice_id != bare for s in slices):
            raise ValueError(
                f"The slice {selector!r} does not belong to the note {memory_id!r}. "
                "Nothing was written. Recall again and use a slice_id from the result."
            )


def _find_unindexed_memory_id(
    settings: Settings, memory_id: str
) -> tuple[str, Path, Path] | None:
    """Find a note that the derived index does not contain yet.

    First check the capture write record, then scan the vault with the same
    eligibility rules as the indexer (no dot-directories, no `.trash`, and
    no configured hidden paths). The scan reads only the file head and stops
    after a fixed number of files.
    """
    from .capture import recent_capture_path
    from .index import _eligible_markdown

    recent = recent_capture_path(settings.memory_root, memory_id)
    if recent is not None:
        return settings.primary_source_id, settings.memory_root, recent

    needle = memory_id.encode("utf-8")
    scanned = 0
    for source in settings.memory_sources:
        for path in _eligible_markdown(source.root, hidden_paths=settings.hidden_paths):
            scanned += 1
            if scanned > _FALLBACK_SCAN_MAX_FILES:
                return None
            try:
                with path.open("rb") as stream:
                    head = stream.read(_FALLBACK_HEAD_BYTES)
                if needle not in head:
                    continue
                raw = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            header, _ = split_frontmatter(raw)
            if header is None:
                continue
            try:
                metadata = load_yaml_frontmatter(header) or {}
            except yaml.YAMLError:
                continue
            if isinstance(metadata, dict) and str(metadata.get("memory_id") or "") == memory_id:
                return source.source_id, source.root, path
    return None


def _find_existing_primary_note(
    settings: Settings,
    *,
    memory_id: str,
    title: str,
    legacy_memory_id: str | None = None,
) -> str | None:
    """Find an existing unique primary-vault note by hashed ID, title, or active alias."""
    from .capture import recent_capture_path
    from .index import _eligible_markdown, current_index_path

    root = settings.memory_root.resolve()
    prefix = f"{settings.primary_source_id}/"
    folded_title = title.strip().casefold()
    has_hashed_id = bool(memory_id and memory_id != legacy_memory_id)

    own_ids = {cid for cid in (memory_id, legacy_memory_id) if cid}

    def _classify(note_path: Path) -> tuple[str, bool, bool] | None:
        header = read_note_header(note_path)
        if header is None:
            return None
        note_id, note_title, aliases, status = header
        active = status not in _INACTIVE_SLICE_STATUSES
        if has_hashed_id and note_id == memory_id:
            return ("hashed_id", active, True)
        if note_title.casefold() == folded_title:
            return ("title", active, note_id in own_ids)
        if active and any(a.casefold() == folded_title for a in aliases):
            return ("alias", True, note_id in own_ids)
        return None

    def _pick(buckets: dict[str, dict[str, tuple[bool, bool]]]) -> str | None:
        for kind in ("hashed_id", "title", "alias"):
            items = buckets[kind]
            paths = list(items)
            if len(paths) == 1:
                return paths[0]
            if len(paths) > 1 and kind == "title":
                # Prefer active notes over retired ones, then the topic's own ID.
                active_paths = [p for p, (active, _) in items.items() if active]
                if len(active_paths) == 1:
                    return active_paths[0]
                pool = active_paths or paths
                own_paths = [p for p in pool if items[p][1]]
                if len(own_paths) == 1:
                    return own_paths[0]
            if len(paths) > 1 and kind != "alias":
                return None
        return None

    # Fast path: check recent captures for hashed ID or title match.
    recent_buckets: dict[str, dict[str, tuple[bool, bool]]] = {"hashed_id": {}, "title": {}, "alias": {}}
    for cid in dict.fromkeys(cid for cid in (memory_id, legacy_memory_id) if cid):
        recent = recent_capture_path(root, cid)
        if recent is not None and (match := _classify(recent)) and match[0] in ("hashed_id", "title"):
            recent_buckets[match[0]][recent.relative_to(root).as_posix()] = (match[1], match[2])
    if hit := _pick(recent_buckets):
        return hit

    index_path = current_index_path(settings, any_schema=True)
    if index_path is not None and index_path.is_file():
        try:
            with sqlite3.connect(
                index_path.resolve().as_uri() + "?mode=ro",
                uri=True,
                timeout=5.0,
                factory=ClosingSQLiteConnection,
            ) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT DISTINCT d.path FROM documents d "
                    "LEFT JOIN document_identities i ON i.memory_id = d.memory_id "
                    "WHERE d.source_id = ? "
                    "AND (d.memory_id = ? OR lower(d.title) = ? "
                    "OR (i.identity = ? AND i.priority IN (2, 3)))",
                    (settings.primary_source_id, memory_id, folded_title, folded_title),
                ).fetchall()
                idx_buckets: dict[str, dict[str, tuple[bool, bool]]] = {"hashed_id": {}, "title": {}, "alias": {}}
                for row in rows:
                    rel = str(row["path"])
                    rel_local = rel[len(prefix) :] if rel.startswith(prefix) else rel
                    cand = (root / rel_local).resolve()
                    if cand.is_file() and cand.is_relative_to(root) and (match := _classify(cand)):
                        idx_buckets[match[0]][cand.relative_to(root).as_posix()] = (match[1], match[2])
                if hit := _pick(idx_buckets):
                    return hit
        except sqlite3.Error:
            pass

    if not root.is_dir():
        return None
    buckets: dict[str, dict[str, tuple[bool, bool]]] = {"hashed_id": {}, "title": {}, "alias": {}}
    for scanned, path in enumerate(_eligible_markdown(root), start=1):
        if scanned > _FALLBACK_SCAN_MAX_FILES:
            break
        if match := _classify(path):
            buckets[match[0]][path.relative_to(root).as_posix()] = (match[1], match[2])
    return _pick(buckets)


def _parse_text(
    raw: str, memory_id: str, title: str, status: str
) -> tuple[list[str], int, list[MarkdownSlice]]:
    """Return `(lines, body_start, sections)` of a complete note text."""
    lines, body_start, body = _split_frontmatter_with_offset(raw)
    return lines, body_start, parse_markdown_slices(
        memory_id, title, body, default_status=status, line_offset=body_start
    )


def _read_version(
    root: Path, doc: Any, version: str
) -> tuple[dict[str, Any], bytes, str, list[str], list[MarkdownSlice]]:
    """Return `(version entry, bytes, status, lines, sections)` of one saved old text."""
    item = find_version(note_versions(root, doc.memory_id), version)
    data = version_bytes(item)
    text = data.decode("utf-8-sig")
    status = normalize_status_checked(parse_markdown(text)[0].get("status"))[0]
    lines, _, slices = _parse_text(text, doc.memory_id, doc.title, status)
    if item["legacy"]:  # The text is one section. The entry names its slice ID.
        slices = [replace(part, slice_id=item["section"]) for part in slices[:1]]
    return item, data, status, lines, slices


def read_note_by_identity(settings: Settings, identity: str, **options: Any) -> dict[str, Any]:
    """Read one note by its path or its memory ID."""
    looks_like_path = (
        "/" in identity
        or "\\" in identity
        or identity.casefold().endswith(".md")
        or identity.startswith(".")
    )
    if looks_like_path:
        try:
            return read_memory_note(settings, path=identity, **options)
        except FileNotFoundError:
            pass
    return read_memory_note(settings, memory_id=identity, **options)


def read_memory_note(
    settings: Settings,
    *,
    memory_id: str | None = None,
    path: str | None = None,
    slice_id: str | None = None,
    history: bool = False,
    version: str | None = None,
    history_limit: int = 50,
) -> dict[str, Any]:
    """Read full unmasked Markdown note or one slice, returning sha256 digests."""
    from .config import is_path_hidden
    from .index import current_index_path
    from .text import parse_document

    if not memory_id and not path:
        raise ValueError("Provide memory_id or path to memory_read.")
    reject_masked_references(memory_id, path, slice_id)

    resolved_path: Path | None = None
    source_id = settings.primary_source_id
    rel_path = ""

    if path:
        norm = path.strip().replace("\\", "/")
        matched_source = None
        for src in settings.retrieval_sources:
            if norm.startswith(f"{src.source_id}/"):
                matched_source = src
                break
        if matched_source is not None:
            cand = safe_memory_path(
                matched_source.root,
                norm,
                primary_source_id=matched_source.source_id,
            )
            if cand.is_file():
                resolved_path = cand
                source_id = matched_source.source_id
                rel_path = cand.relative_to(matched_source.root.resolve()).as_posix()
        else:
            direct = safe_memory_path(
                settings.memory_root,
                norm,
                primary_source_id=settings.primary_source_id,
            )
            if direct.is_file():
                resolved_path = direct
                rel_path = direct.relative_to(settings.memory_root.resolve()).as_posix()
            elif not norm.startswith(f"{settings.primary_source_id}/"):
                for src in settings.retrieval_sources:
                    cand = safe_memory_path(
                        src.root,
                        norm,
                        primary_source_id=src.source_id,
                    )
                    if cand.is_file():
                        resolved_path = cand
                        source_id = src.source_id
                        rel_path = cand.relative_to(src.root.resolve()).as_posix()
                        break

    if resolved_path is None:
        index_path = current_index_path(settings, any_schema=True)
        if index_path is not None:
            with sqlite3.connect(
                index_path.resolve().as_uri() + "?mode=ro",
                uri=True,
                timeout=5.0,
                factory=ClosingSQLiteConnection,
            ) as conn:
                conn.row_factory = sqlite3.Row
                row = None
                if memory_id:
                    row = conn.execute(
                        "SELECT memory_id, source_id, path FROM documents WHERE memory_id = ?",
                        (memory_id,),
                    ).fetchone()
                elif path:
                    norm_lookup = path.strip().replace("\\", "/")
                    prefixed_lookup = (
                        norm_lookup
                        if "/" in norm_lookup
                        and any(
                            norm_lookup.startswith(f"{sid}/")
                            for sid in (
                                settings.primary_source_id,
                                *(s.source_id for s in settings.retrieval_sources),
                            )
                        )
                        else f"{settings.primary_source_id}/{norm_lookup}"
                    )
                    row = conn.execute(
                        "SELECT memory_id, source_id, path FROM documents WHERE path = ? OR path = ?",
                        (norm_lookup, prefixed_lookup),
                    ).fetchone()
                if row is not None:
                    source_id = str(row["source_id"])
                    full_rel = str(row["path"])
                    root_map = {
                        settings.primary_source_id: settings.memory_root,
                        **{src.source_id: src.root for src in settings.retrieval_sources},
                    }
                    base = root_map.get(source_id)
                    if base is not None:
                        cand = safe_memory_path(
                            base,
                            full_rel,
                            primary_source_id=source_id,
                        )
                        # After the last sync, another note can take this path.
                        if cand.is_file() and (
                            (settings.hidden_paths and is_path_hidden(cand, settings.hidden_paths))
                            or memory_id in (None, parse_document(cand, base.resolve(), source_id=source_id).memory_id)
                        ):
                            resolved_path = cand
                            rel_path = cand.relative_to(base.resolve()).as_posix()

    if resolved_path is None and memory_id:
        found = _find_unindexed_memory_id(settings, memory_id)
        if found is not None:
            source_id, base, resolved_path = found
            rel_path = resolved_path.relative_to(base.resolve()).as_posix()

    if (
        resolved_path is None
        or not resolved_path.is_file()
        or (settings.hidden_paths and is_path_hidden(resolved_path, settings.hidden_paths))
    ):
        raise FileNotFoundError(
            f"Memory note not found for memory_id={memory_id!r}, path={path!r}."
        )

    data = resolved_path.read_bytes()
    raw = data.decode("utf-8-sig")
    root = next(s.root for s in settings.memory_sources if s.source_id == source_id).resolve()
    doc = parse_document(resolved_path, root, source_id=source_id)
    if history and version:
        raise ValueError("Provide either history=true or version, not both.")
    versions = note_versions(root, doc.memory_id)
    payload: dict[str, Any] = {
        "memory_id": doc.memory_id,
        "source_id": source_id,
        "path": f"{source_id}/{rel_path}",
        "relative_path": rel_path,
        "title": doc.title,
        "doc_sha256": note_digest(data),
        "history_count": len(versions),
    }
    if history:
        internal = {"source", "digests"}
        payload["versions"] = [
            {key: value for key, value in item.items() if key not in internal}
            for item in versions[:history_limit]
        ]
        payload["truncated"] = len(versions) > history_limit
        return payload
    status = doc.status
    if version:
        item, data, status, _, slices = _read_version(root, doc, version)
        raw = data.decode("utf-8-sig")
        payload.update(
            version=item["version"],
            version_sha256=note_digest(data),
            version_time=item["time"],
            version_action=item["action"],
            legacy=item["legacy"],
        )
    else:
        slices = _parse_text(raw, doc.memory_id, doc.title, status)[2]

    from .feedback import (
        BODY_HASH_PREFIX,
        is_contradiction_active,
        load_feedback_rollups,
        note_body_hash,
    )
    from .recall_gate import Section, candidate_feedback_rollups

    rollups = load_feedback_rollups(settings)
    note_rollup = rollups.get((doc.memory_id, ""))
    marked_hash = note_rollup and (
        note_rollup.last_contradicted_hash or note_rollup.last_content_hash
    )
    if marked_hash and not marked_hash.startswith(BODY_HASH_PREFIX):
        # An earlier release stored the digest of the file text with LF line endings.
        lf_text = raw.replace("\r\n", "\n").replace("\r", "\n")
        note_hashes = {note_digest(data), content_hash(lf_text)}
    else:
        note_hashes = {note_body_hash(split_frontmatter(raw)[1])}
    note_contradicted = any(is_contradiction_active(note_rollup, value) for value in note_hashes)

    def describe(part: MarkdownSlice) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "slice_id": part.slice_id,
            "heading": part.heading,
            "kind": part.kind,
            "status": part.status,
            "updated": part.updated,
            "line_start": part.line_start,
            "line_end": part.line_end,
            "slice_sha256": part.slice_sha256,
        }
        marks = candidate_feedback_rollups(rollups, Section(doc.memory_id, part.slice_id))
        if any(m.slice_id and is_contradiction_active(m, part.slice_sha256) for m in marks):
            entry["contradicted"] = True
        return entry

    # In a note with sections, the ID of the preface opens the complete note.
    wants_preface = (slice_id or "").strip().rpartition("#")[2] == PREFACE_SLICE_ANCHOR
    if slice_id and (not wants_preface or any(map(_is_preface_slice, slices))):
        matched = _find_matching_slice(slices, slice_id)
        if matched is None:
            place = f"version {version!r} of " if version else ""
            raise SliceNotFoundError(
                f"Slice '{slice_id}' not found in {place}'{doc.memory_id}'."
            )
        payload.update(
            describe(matched), heading_path=matched.heading_path, content=matched.body
        )
        contradicted = payload.get("contradicted", False)
    else:
        entries = [describe(part) for part in slices]
        payload.update(status=status, content=raw, slices=entries)
        _, body_start, body = _split_frontmatter_with_offset(raw)
        preface = preface_slice(body, slices, status=status, line_offset=body_start)
        if preface:
            payload["preface"] = describe(preface)
        contradicted = any("contradicted" in part for part in (*entries, payload.get("preface", {})))
    if contradicted or note_contradicted:
        payload["contradicted"] = True
        payload["warnings"] = ["This memory is contradicted by external evidence."]
    return payload


RememberMode = Literal["append", "replace", "supersede"]
VALID_REMEMBER_MODES = frozenset({"append", "replace", "supersede"})
# Kinds that describe one current value default to an in-place replace.
# Kinds that accumulate (facts, decisions, episodes) default to append.
_REPLACE_DEFAULT_KINDS = frozenset({"state", "preference", "procedure"})


def default_remember_mode(kind: str | None) -> str:
    """Return the write mode that `memory_remember` uses when no mode is given."""
    return "replace" if kind in _REPLACE_DEFAULT_KINDS else "append"


def _is_preface_slice(doc_slice: MarkdownSlice) -> bool:
    return doc_slice.slice_id.endswith(f"#{PREFACE_SLICE_ANCHOR}")


def _follow_supersede_chain(
    slices: list[MarkdownSlice], start: MarkdownSlice
) -> tuple[MarkdownSlice | None, bool]:
    """Follow ``superseded_by`` links from ``start`` to the current active slice.

    Returns ``(current_slice, had_loop)``. Protects against cycles in
    ``superseded_by`` chains.
    """
    by_id = {s.slice_id: s for s in slices}
    visited: set[str] = {start.slice_id}
    cursor = start
    while cursor.superseded_by:
        next_id = cursor.superseded_by
        if next_id in visited:
            return None, True
        nxt = by_id.get(next_id)
        if nxt is None:
            return None, False
        visited.add(next_id)
        cursor = nxt
        if cursor.status not in _INACTIVE_SLICE_STATUSES:
            return cursor, False
    return None, False


def _retired_conflict_message(
    target_slice: MarkdownSlice,
    slices: list[MarkdownSlice],
    *,
    operation: str,
    doc: Any | None = None,
) -> str:
    if doc is not None and getattr(doc, "status", "") in _INACTIVE_SLICE_STATUSES:
        replacement = str(getattr(doc, "superseded_by", "") or "").strip()
        suffix = f" Replacement note: {replacement!r}." if replacement else ""
        return (
            f"Conflict: cannot {operation} slice {target_slice.slice_id!r} because "
            f"note {doc.memory_id!r} is retired ({doc.status}).{suffix}"
        )
    current, had_loop = _follow_supersede_chain(slices, target_slice)
    suffix = (
        f" The current slice is {current.slice_id!r} with text: {current.body!r}. "
        f"Read and target {current.slice_id!r} instead."
        if current is not None
        else " (its supersede chain contains a loop)"
        if had_loop
        else ""
    )
    return (
        f"Conflict: cannot {operation} slice {target_slice.slice_id!r} because it is "
        f"already {target_slice.status}.{suffix}"
    )


def _slice_matches_payload(
    doc_slice: MarkdownSlice,
    *,
    clean_claim: str,
    desired_heading: str | None = None,
    kind: str | None = None,
    evidence: str | None = None,
) -> bool:
    """Return True when ``doc_slice`` already holds the same claim and metadata."""
    norm_claim = " ".join(clean_claim.split())
    if " ".join(doc_slice.body.split()) != norm_claim:
        return False
    if (
        desired_heading is not None
        and doc_slice.heading.strip().casefold() != desired_heading.casefold()
    ):
        return False
    if kind is not None and doc_slice.kind != kind:
        return False
    if evidence is not None:
        norm_evidence = re.sub(r"\s+", "_", evidence.replace("%%", "").strip())
        if (doc_slice.source_ref or "") != norm_evidence:
            return False
    return True


def _write_result(
    result: dict[str, Any], section: MarkdownSlice | None, **details: Any
) -> dict[str, Any]:
    """Build the reply of a section write or a restore."""
    payload = {**result, "doc_sha256": result["sha256"], "applied": True}
    if section is not None:
        payload.update(
            slice_id=section.slice_id, slice_sha256=section.slice_sha256, kind=section.kind
        )
    return {**payload, **details}


def _set_note_date(lines: list[str], body_start: int, today: str) -> None:
    for index in range(1, body_start - 1):
        if lines[index].startswith("updated:"):
            lines[index] = f"updated: {today}{_line_ending(lines[index])}"


def _comment_index(section: list[str]) -> int | None:
    """Return the index of the slice comment: the first text line below the heading."""
    first = next((i for i, line in enumerate(section[1:], start=1) if line.strip()), None)
    return first if first and SLICE_COMMENT_RE.match(section[first]) else None


def _with_comment(section: list[str], comment: str, newline: str) -> list[str]:
    """Return the lines of a section with `comment` as its slice comment."""
    index = _comment_index(section)
    if index is not None:
        line = comment + (_line_ending(section[index]) or newline)
        return [*section[:index], line, *section[index + 1 :]]
    heading = section[0] if _line_ending(section[0]) else section[0] + newline
    return [heading, comment + newline, *section[1:]]


def _claim_block(marker: str, heading: str, comment: str, claim: str) -> list[str]:
    """Return the lines of a section. One layout gives the same claim the same hash."""
    return [f"{marker} {heading}", comment, "", *claim.split("\n")]


def _splice_section(
    lines: list[str], block: list[str], section: MarkdownSlice | None, newline: str
) -> int:
    """Put `block` in place of `section`, or at the end of the note when it is None.

    `block` has no line endings. The blank lines after the section and the
    presence of a final line ending stay. Return the index of the heading.
    """
    while block and not block[-1].strip():
        block = block[:-1]
    if section is not None:
        start, end = section.line_start - 1, section.line_end
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        last_ending = _line_ending(lines[end - 1])
    else:
        last_ending = _line_ending(lines[-1]) if lines else newline
        if lines and not last_ending:
            lines[-1] += newline
        if lines and lines[-1].strip():
            lines.append(newline)
        start = end = len(lines)
    lines[start:end] = [*(line + newline for line in block[:-1]), block[-1] + last_ending]
    return start


def _verify_other_sections_preserved(
    before_slices: list[MarkdownSlice],
    after_slices: list[MarkdownSlice],
    *,
    edited_ids: set[str],
    added_id: str | None,
) -> None:
    """Refuse a write if any untouched section disappeared or changed ID/text."""
    before = {
        s.slice_id: (s.heading, s.body, s.status)
        for s in before_slices
        if not _is_preface_slice(s) and s.slice_id not in edited_ids
    }
    skip = edited_ids | ({added_id} if added_id else set())
    after = {
        s.slice_id: (s.heading, s.body, s.status)
        for s in after_slices
        if not _is_preface_slice(s) and s.slice_id not in skip
    }
    if after != before:
        raise ValueError(
            "Section integrity check failed: untouched sections would disappear "
            "or change after this edit. Nothing was written."
        )


def remember_slice(
    settings: Settings,
    *,
    claim: str,
    topic: str,
    kind: str | None = None,
    heading: str | None = None,
    evidence: str | None = None,
    domain: str = "work",
    supersedes_slice_id: str | None = None,
    expected_sha256: str | None = None,
    slice_id: str | None = None,
    relative_path: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Write one claim as a slice. See `_remember_slice_locked` for the modes.

    The capture lock covers the read of the note, the digest check, the
    validation, the write, and the `.history/` archive. Concurrent writers on
    one note therefore run one after the other.
    """
    from .capture import capture_lock

    with capture_lock(settings.memory_root):
        return _remember_slice_locked(
            settings,
            claim=claim,
            topic=topic,
            kind=kind,
            heading=heading,
            evidence=evidence,
            domain=domain,
            supersedes_slice_id=supersedes_slice_id,
            expected_sha256=expected_sha256,
            slice_id=slice_id,
            relative_path=relative_path,
            mode=mode,
        )


def _remember_slice_locked(
    settings: Settings,
    *,
    claim: str,
    topic: str,
    kind: str | None = None,
    heading: str | None = None,
    evidence: str | None = None,
    domain: str = "work",
    supersedes_slice_id: str | None = None,
    expected_sha256: str | None = None,
    slice_id: str | None = None,
    relative_path: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Zero-ceremony memory writer with server-generated YAML and slice headers.

    Write modes:

    - `append` adds the claim as a new section. Existing text is kept.
    - `replace` rewrites one existing section in place. It requires the current
      slice digest (or note digest) in `expected_sha256`. A missing or stale
      digest returns `applied: False` with the current slice text and digest,
      and writes nothing. The old text goes to `.history/`.
    - `supersede` appends the claim as a new section and marks the old slice
      `status=superseded` with `superseded_by=<new slice>`. The old text stays.

    Without `mode`: `supersedes_slice_id` selects supersede, an explicit
    `slice_id` selects replace, and otherwise the kind decides (state,
    preference, procedure: replace; fact, decision, episode, none: append).
    A replace never rewrites a heading-less note or the note preface, and a
    replace without a matching section appends a new section instead.
    """
    from . import capture as _capture

    clean_topic = " ".join(topic.split())
    clean_claim = _sanitize_claim(claim)
    if not clean_topic or not clean_claim:
        raise ValueError("Both topic and claim must be non-empty.")
    if kind is not None and kind not in VALID_SLICE_KINDS:
        raise ValueError(f"Invalid kind '{kind}'. Expected one of {sorted(VALID_SLICE_KINDS)}.")
    if mode is not None and mode not in VALID_REMEMBER_MODES:
        raise ValueError(
            f"Invalid mode '{mode}'. Expected one of {sorted(VALID_REMEMBER_MODES)}."
        )

    clean_heading = _sanitize_heading(heading) if heading is not None else None
    if heading is not None and not clean_heading:
        raise ValueError("Heading must contain visible text.")

    reject_masked_references(slice_id, supersedes_slice_id, relative_path)
    explicit_slice_id = (slice_id or "").strip()
    bare_explicit = explicit_slice_id.lstrip("#")
    if mode is not None:
        requested_mode = mode
    elif supersedes_slice_id:
        requested_mode = "supersede"
    elif explicit_slice_id:
        requested_mode = "replace"
    else:
        requested_mode = default_remember_mode(kind)

    slug = slugify_heading(clean_topic)
    code = _topic_code(clean_topic)
    needs_code = _topic_needs_code(clean_topic, slug)
    legacy_memory_id = f"mem-{slug}"
    coded_memory_id = f"mem-{slug}-{code}"
    memory_id = coded_memory_id if needs_code else legacy_memory_id
    selectors = (explicit_slice_id, supersedes_slice_id)
    if not relative_path and (owner := next(filter(None, map(_slice_owner, selectors)), "")):
        # The slice ID names its note. The topic can have a different file name.
        try:
            note = read_memory_note(settings, memory_id=owner)
        except FileNotFoundError:
            pass
        else:
            if note["source_id"] != settings.primary_source_id:
                raise ValueError(f"The note {note['path']} is in a read-only source.")
            relative_path = str(note["relative_path"])
    if not relative_path:
        existing_rel = _find_existing_primary_note(
            settings,
            memory_id=coded_memory_id,
            legacy_memory_id=legacy_memory_id,
            title=clean_topic,
        )
        if existing_rel is not None:
            relative_path = existing_rel
    if relative_path:
        norm_rel = relative_path.strip().replace("\\", "/")
        prefix = f"{settings.primary_source_id}/"
        resolved_rel_path = norm_rel[len(prefix) :] if norm_rel.startswith(prefix) else norm_rel
    else:
        safe_filename = _FILENAME_UNSAFE_RE.sub("-", clean_topic).strip(" .-")
        if not safe_filename or not re.search(r"[A-Za-z0-9]", safe_filename):
            safe_filename = slug
            use_code_in_path = True
        else:
            use_code_in_path = bool(_FILENAME_UNSAFE_RE.search(clean_topic))
        candidate_rel = (
            f"Notes/{safe_filename}-{code}.md"
            if use_code_in_path
            else f"Notes/{safe_filename}.md"
        )
        candidate_target = safe_memory_path(
            settings.memory_root,
            candidate_rel,
            primary_source_id=settings.primary_source_id,
        )
        id_collision = bool(
            _capture._existing_identity_paths(
                settings.memory_root.resolve(),
                memory_id,
                candidate_target,
                state_dir=settings.state_dir,
                primary_source_id=settings.primary_source_id,
            )
        )
        if candidate_target.exists() or id_collision:
            memory_id = coded_memory_id
            resolved_rel_path = f"Notes/{safe_filename}-{code}.md"
        else:
            resolved_rel_path = candidate_rel

    target = safe_memory_path(
        settings.memory_root,
        resolved_rel_path,
        primary_source_id=settings.primary_source_id,
    )
    resolved_rel_path = target.relative_to(settings.memory_root.resolve()).as_posix()

    today = _today_iso()

    target_slug = (
        slugify_heading(bare_explicit.split("#", 1)[1])
        if "#" in bare_explicit
        else slugify_heading(bare_explicit)
        if bare_explicit
        else ""
    )

    if not target.exists():
        _require_slice_owner(selectors, memory_id, [])
        if expected_sha256:
            raise ValueError("expected_sha256 was provided, but the target note does not exist.")
        if requested_mode == "supersede":
            raise ValueError(
                "mode=supersede needs an existing slice in the same note, "
                f"but the note {resolved_rel_path} does not exist."
            )
        effective_kind = kind or "fact"
        section_heading = (
            clean_heading
            if clean_heading
            else target_slug.replace("-", " ").title()
            if target_slug
            else clean_topic
        )
        default_slice_id = f"{memory_id}#{slugify_heading(section_heading)}"
        resolved_slice_id = (
            _sanitize_slice_id(explicit_slice_id, default_memory_id=memory_id)
            if bare_explicit
            else default_slice_id
        )
        header_line = format_slice_comment(
            slice_id=resolved_slice_id,
            kind=effective_kind,
            status="active",
            source_ref=evidence,
            updated=today,
        )
        prov_ref = (evidence or "agent:memory_remember").strip()
        frontmatter_payload = {
            "schema_version": 2,
            "memory_id": memory_id,
            "title": clean_topic,
            "type": "memory",
            "record_type": "note",
            "domain": (domain or "work").strip() or "work",
            "status": "active",
            "created": today,
            "updated": today,
            "provenance": [
                {
                    "source": "agent",
                    "reference": prov_ref,
                    "verified": today,
                }
            ],
        }
        yaml_block = yaml.safe_dump(
            frontmatter_payload,
            sort_keys=False,
            allow_unicode=True,
        ).rstrip("\n")
        note_lines = split_lines(f"---\n{yaml_block}\n---\n\n# {clean_topic}\n")
        _splice_section(
            note_lines, _claim_block("##", section_heading, header_line, clean_claim), None, "\n"
        )
        markdown = "".join(note_lines)
        result = write_note_locked(
            settings.memory_root,
            relative_path=resolved_rel_path,
            new_bytes=markdown.encode("utf-8"),
            action="create",
            state_dir=settings.state_dir,
            primary_source_id=settings.primary_source_id,
        )
        created = _parse_text(markdown, memory_id, clean_topic, "active")[2]
        return _write_result(result, created[0], mode="append", requested_mode=requested_mode)

    existing_bytes = target.read_bytes()
    existing_raw = existing_bytes.decode("utf-8-sig")
    current_sha = note_digest(existing_bytes)
    note_nl = "\r\n" if "\r\n" in existing_raw else "\n"

    from .text import parse_document

    existing_doc = parse_document(
        target, settings.memory_root.resolve(), source_id=settings.primary_source_id
    )
    memory_id = existing_doc.memory_id
    lines, body_start, existing_slices = _parse_text(
        existing_raw, memory_id, existing_doc.title, existing_doc.status
    )
    used_ids = {s.slice_id for s in existing_slices}
    _require_slice_owner(selectors, memory_id, existing_slices)

    matched_slice: MarkdownSlice | None = None
    if explicit_slice_id:
        matched_slice = _find_matching_slice(existing_slices, explicit_slice_id)
    else:
        # A heading or topic match targets the current section only. A
        # superseded or archived section keeps its old text and status.
        wanted_slug = slugify_heading(clean_heading if clean_heading else clean_topic)
        matched_slice = next(
            (
                s
                for s in existing_slices
                if slugify_heading(s.heading) == wanted_slug
                and s.status not in _INACTIVE_SLICE_STATUSES
            ),
            None,
        )
    # The preface can be the whole body of a heading-less note. One claim never
    # replaces a whole note, so this target is never rewritten.
    preface_target = bare_explicit.rpartition("#")[2] == PREFACE_SLICE_ANCHOR or (
        matched_slice is not None and _is_preface_slice(matched_slice)
    )
    if preface_target:
        matched_slice = None

    def unchanged(section: MarkdownSlice, mode: str, **details: Any) -> dict[str, Any]:
        result = {
            "path": resolved_rel_path,
            "memory_id": memory_id,
            "sha256": current_sha,
            "created": False,
            "changed": False,
            "indexed": False,
        }
        return _write_result(
            result, section, mode=mode, requested_mode=requested_mode, **details
        )

    applied_mode = requested_mode
    notes: list[str] = []
    old_slice: MarkdownSlice | None = None
    if requested_mode == "supersede":
        old_slice = (
            _find_matching_slice(existing_slices, supersedes_slice_id)
            if supersedes_slice_id
            else matched_slice
        )
        if old_slice is None or _is_preface_slice(old_slice):
            raise ValueError(
                "mode=supersede needs an existing section in this note. No section "
                f"matches {supersedes_slice_id or explicit_slice_id or heading or clean_topic!r}."
            )
        if old_slice.status in _INACTIVE_SLICE_STATUSES:
            desired_heading = clean_heading if clean_heading else old_slice.heading
            successor = (
                next((s for s in existing_slices if s.slice_id == old_slice.superseded_by), None)
                if old_slice.status == "superseded" and old_slice.superseded_by
                else None
            )
            if (
                successor is not None
                and successor.status not in _INACTIVE_SLICE_STATUSES
                and _slice_matches_payload(
                    successor,
                    clean_claim=clean_claim,
                    desired_heading=desired_heading,
                    kind=kind,
                    evidence=evidence,
                )
            ):
                return unchanged(
                    successor, "supersede", superseded_slice_id=old_slice.slice_id
                )
            raise ValueError(
                _retired_conflict_message(
                    old_slice, existing_slices, operation="supersede", doc=existing_doc
                )
            )
        # Idempotent retry of mode=supersede by heading when the active section
        # already holds the same claim.
        if _slice_matches_payload(
            old_slice,
            clean_claim=clean_claim,
            desired_heading=clean_heading if clean_heading else old_slice.heading,
            kind=kind,
            evidence=evidence,
        ):
            return unchanged(old_slice, "supersede")
    elif requested_mode == "replace" and matched_slice is None:
        applied_mode = "append"
        notes.append(
            "The note preface is never replaced, so the claim was appended as a "
            "new section."
            if preface_target
            else "No matching section exists, so the claim was appended as a new section."
        )
    elif requested_mode == "replace" and matched_slice is not None:
        if matched_slice.status in _INACTIVE_SLICE_STATUSES:
            raise ValueError(
                _retired_conflict_message(
                    matched_slice, existing_slices, operation="replace", doc=existing_doc
                )
            )

    # Idempotency: a repeated identical call does not append a duplicate section.
    if (
        (applied_mode == "append" or (applied_mode == "replace" and mode is None))
        and not explicit_slice_id
        and not expected_sha256
    ):
        desired_heading = clean_heading if clean_heading else clean_topic
        identical_slice = next(
            (
                s
                for s in existing_slices
                if s.status not in _INACTIVE_SLICE_STATUSES
                and not _is_preface_slice(s)
                and _slice_matches_payload(
                    s,
                    clean_claim=clean_claim,
                    desired_heading=desired_heading,
                    kind=kind,
                    evidence=evidence,
                )
            ),
            None,
        )
        if identical_slice is not None:
            return unchanged(identical_slice, applied_mode)

    allowed_shas = {current_sha}
    for candidate in (matched_slice, old_slice):
        if candidate is not None:
            allowed_shas.add(candidate.slice_sha256)

    if applied_mode == "replace":
        assert matched_slice is not None
        if expected_sha256 not in allowed_shas:
            # Retry after a lost reply: if the caller repeats the exact same
            # replace that is already applied, return the normal idempotent result.
            desired_heading = clean_heading if clean_heading else matched_slice.heading
            if expected_sha256 and _slice_matches_payload(
                matched_slice,
                clean_claim=clean_claim,
                desired_heading=desired_heading,
                kind=kind,
                evidence=evidence,
            ):
                return unchanged(matched_slice, "replace")
            reason = (
                "mode=replace requires expected_sha256 with the current slice_sha256. "
                if not expected_sha256
                else "expected_sha256 does not match the current slice. "
            ) + (
                "Nothing was written. Read current_slice_content first, then decide "
                "whether to keep it, replace it using expected_sha256=current_slice_sha256, "
                "or use mode=append or mode=supersede."
            )
            return {
                "applied": False,
                "changed": False,
                "created": False,
                "indexed": False,
                "mode": "replace",
                "requested_mode": requested_mode,
                "reason": reason,
                "memory_id": memory_id,
                "path": resolved_rel_path,
                "sha256": current_sha,
                "doc_sha256": current_sha,
                "slice_id": matched_slice.slice_id,
                "slice_sha256": matched_slice.slice_sha256,
                "kind": matched_slice.kind,
                "current_slice_heading": matched_slice.heading,
                "current_slice_sha256": matched_slice.slice_sha256,
                "current_slice_content": matched_slice.body,
            }
    elif expected_sha256 and expected_sha256 not in allowed_shas:
        current_hint = ""
        if matched_slice is not None:
            current_hint = (
                f" Current section {matched_slice.slice_id!r} text: "
                f"{matched_slice.body!r}."
            )
        raise ValueError(
            "expected_sha256 does not match the current note content. "
            f"Read the current text first, then decide whether to write.{current_hint}"
        )

    replacing = applied_mode == "replace"
    base_slice = matched_slice if replacing else None
    effective_kind = (
        kind
        if kind is not None
        else base_slice.kind
        if base_slice is not None
        else old_slice.kind
        if old_slice is not None
        else "fact"
    )
    effective_source_ref = (
        evidence
        if evidence is not None
        else base_slice.source_ref
        if base_slice is not None
        else None
    )
    effective_verified = base_slice.verified_count if base_slice is not None else 0

    # When superseding with a claim and heading matching another active section,
    # mark old_slice superseded by that section instead of creating a duplicate.
    reused_active_slice: MarkdownSlice | None = None
    if applied_mode == "supersede" and old_slice is not None:
        desired_sup_heading = clean_heading if clean_heading else old_slice.heading
        reused_active_slice = next(
            (
                s
                for s in existing_slices
                if s.slice_id != old_slice.slice_id
                and s.status not in _INACTIVE_SLICE_STATUSES
                and not _is_preface_slice(s)
                and _slice_matches_payload(
                    s,
                    clean_claim=clean_claim,
                    desired_heading=desired_sup_heading,
                    kind=kind,
                    evidence=evidence,
                )
            ),
            None,
        )

    if base_slice is not None:
        section_heading = clean_heading if clean_heading else base_slice.heading
        resolved_slice_id = base_slice.slice_id
    elif reused_active_slice is not None:
        section_heading = reused_active_slice.heading
        resolved_slice_id = reused_active_slice.slice_id
    else:
        section_heading = (
            clean_heading
            if clean_heading
            else old_slice.heading
            if old_slice is not None
            else target_slug.replace("-", " ").title()
            if target_slug and (applied_mode != "supersede" or supersedes_slice_id)
            else clean_topic
        )
        # The preface id names the existing preface. An append never reuses
        # it, so the new section gets a heading-derived id instead.
        wants_explicit = (
            bool(bare_explicit)
            and not preface_target
            and (applied_mode != "supersede" or bool(supersedes_slice_id))
        )
        if wants_explicit:
            resolved_slice_id = _sanitize_slice_id(
                explicit_slice_id, default_memory_id=memory_id
            )
            if resolved_slice_id in used_ids:
                raise ValueError(
                    f"Slice {resolved_slice_id!r} already exists. "
                    "Use mode=replace or mode=supersede to change it."
                )
        else:
            resolved_slice_id = _unique_slice_id(
                memory_id, slugify_heading(section_heading), used_ids
            )

    if base_slice is None and reused_active_slice is None and existing_slices:
        tail_slice = existing_slices[-1]
        probe_state: list[str | None] = [None]
        body = "".join(lines[body_start:])
        probe_lines = [*plain_lines(body), "", f"## {section_heading}"]
        last_in_fence = False
        for _, last_in_fence in iter_fence_lines(probe_lines, state=probe_state):
            pass
        if last_in_fence:
            tail_fence = probe_state[0] or "```"
            raise ValueError(
                f"Cannot append a new section because the last section {tail_slice.heading!r} "
                f"({tail_slice.slice_id}) has an unclosed code fence ({tail_fence}). "
                "Close that fence first, or update that section."
            )

    _set_note_date(lines, body_start, today)
    if old_slice is not None:
        span = slice(old_slice.line_start - 1, old_slice.line_end)
        retired = format_slice_comment(
            slice_id=old_slice.slice_id,
            kind=old_slice.kind,
            status="superseded",
            superseded_by=resolved_slice_id,
            source_ref=old_slice.source_ref,
            verified=old_slice.verified_count,
            updated=old_slice.updated,
        )
        lines[span] = _with_comment(lines[span], retired, note_nl)
    if base_slice is not None:
        # Earlier releases copied the first claim line below the title. Blank
        # the copy, so that the line numbers of the sections do not change.
        claim_lines = (line.strip()[:240] for line in plain_lines(base_slice.body))
        copied = next((x for x in claim_lines if x and not x.startswith(("#", "%%"))), "")
        for idx in range(body_start, existing_slices[0].line_start - 1):
            if copied and lines[idx].strip() == copied:
                lines[idx] = _line_ending(lines[idx])
    if reused_active_slice is None:
        heading_match = base_slice and HEADING_RE.match(lines[base_slice.line_start - 1])
        header_line = format_slice_comment(
            slice_id=resolved_slice_id,
            kind=effective_kind,
            source_ref=effective_source_ref,
            verified=effective_verified,
            updated=today,
        )
        marker = heading_match[1] if heading_match else "##"
        block = _claim_block(marker, section_heading, header_line, clean_claim)
        _splice_section(lines, block, base_slice, note_nl)

    updated_markdown = "".join(lines)
    post_slices = _parse_text(
        updated_markdown, memory_id, existing_doc.title, existing_doc.status
    )[2]
    new_slice = next((s for s in post_slices if s.slice_id == resolved_slice_id), None)
    if new_slice is None:
        raise RuntimeError(f"Could not place slice {resolved_slice_id!r} in {resolved_rel_path}.")
    _verify_other_sections_preserved(
        existing_slices,
        post_slices,
        edited_ids={s.slice_id for s in (base_slice, old_slice) if s is not None},
        added_id=None if base_slice or reused_active_slice else resolved_slice_id,
    )
    result = write_note_locked(
        settings.memory_root,
        relative_path=resolved_rel_path,
        new_bytes=(BOM if existing_bytes.startswith(BOM) else b"") + updated_markdown.encode(),
        expected_sha256=current_sha,
        action=applied_mode,
        section_id=resolved_slice_id,
        state_dir=settings.state_dir,
        primary_source_id=settings.primary_source_id,
    )
    payload = _write_result(result, new_slice, mode=applied_mode, requested_mode=requested_mode)
    if old_slice is not None:
        payload["superseded_slice_id"] = old_slice.slice_id
    if notes:
        payload["notes"] = notes
    return payload


def restore_memory_note(
    settings: Settings,
    *,
    identity: str,
    version: str,
    expected_sha256: str,
    slice_id: str | None = None,
) -> dict[str, Any]:
    """Restore a complete note, or only one section, from a saved version.

    The restore is a normal write, so the replaced text goes to the history and
    a caller can undo the undo. A section is matched only by its exact slice ID.
    When the current note does not have it, it goes to the end of the note.
    """
    from .capture import capture_lock
    from .text import parse_document

    reject_masked_references(identity, version, slice_id)
    with capture_lock(settings.memory_root):
        info = read_note_by_identity(settings, identity)
        if info["source_id"] != settings.primary_source_id:
            raise ValueError(f"The note {info['path']} is in a read-only source.")
        memory_id, path = str(info["memory_id"]), str(info["relative_path"])
        root = settings.memory_root.resolve()
        current = (root / path).read_bytes()
        text = current.decode("utf-8-sig")
        doc = parse_document(root / path, root, source_id=settings.primary_source_id)
        lines, body_start, slices = _parse_text(text, memory_id, doc.title, doc.status)
        old, old_bytes, _, old_lines, old_slices = _read_version(root, doc, version)

        def exact(items: list[MarkdownSlice]) -> MarkdownSlice | None:
            bare = (slice_id or "").strip().lstrip("#")
            return next((s for s in items if s.slice_id in {bare, f"{memory_id}#{bare}"}), None)

        target = exact(slices)
        allowed = [note_digest(current), *([target.slice_sha256] if target else [])]
        if expected_sha256 not in allowed:
            hint = f" Current text of {target.slice_id!r}: {target.body!r}." if target else ""
            raise ValueError(
                "The note changed before this restore. Nothing was written. Read the current "
                f"text with memory_read first, then decide whether to restore.{hint}"
            )
        new_bytes, section = current, target
        if slice_id is None:
            if old["legacy"]:
                raise ValueError(
                    f"Version {version!r} holds only the section {old['section']!r}. "
                    "Give this slice_id to restore the section."
                )
            old_id = note_id_of(old_bytes, path, settings.primary_source_id)
            if old_id != memory_id:
                raise ValueError(
                    f"Version {version!r} would change memory_id from {memory_id!r} to "
                    f"{old_id!r}. Nothing was written. Give a slice_id to restore one section."
                )
            new_bytes = old_bytes
            section = next(iter(old_slices), None)
        else:
            source = exact(old_slices)
            if source is None or _is_preface_slice(source):
                raise ValueError(
                    f"Section {slice_id!r} did not exist in version {version!r}. Nothing was "
                    "written. Read the version with memory_read to get its slice IDs."
                )
            if target is None or target.slice_sha256 != source.slice_sha256:
                newline = "\r\n" if "\r\n" in text else "\n"
                today = _today_iso()
                block = plain_lines("".join(old_lines[source.line_start - 1 : source.line_end]))
                index = _comment_index(block)
                old_comment = block[index] if index is not None else _EMPTY_COMMENT
                undated = _UPDATED_KEY_RE.sub("", old_comment).rstrip().removesuffix("%%")
                block = _with_comment(block, f"{undated.rstrip()} updated={today} %%", "")
                _set_note_date(lines, body_start, today)
                start = _splice_section(lines, block, target, newline)
                new_text = "".join(lines)
                post_slices = _parse_text(new_text, memory_id, doc.title, doc.status)[2]
                section = next((s for s in post_slices if s.line_start == start + 1), None)
                _verify_other_sections_preserved(
                    slices,
                    post_slices,
                    edited_ids={target.slice_id} if target else set(),
                    added_id=section.slice_id if section and not target else None,
                )
                new_bytes = (BOM if current.startswith(BOM) else b"") + new_text.encode()
        result = write_note_locked(
            root,
            relative_path=path,
            new_bytes=new_bytes,
            expected_sha256=note_digest(current),
            action="restore",
            section_id=section.slice_id if section and slice_id else None,
            state_dir=settings.state_dir,
            primary_source_id=settings.primary_source_id,
            validate=slice_id is not None,  # A complete old text was already in the vault.
        )
        return _write_result(result, section, mode="restore", restored_version=old["version"])
