"""Vertical addressable memory slices inside Obsidian-readable Markdown.

Every CommonMark H2/H3 section is automatically an implicit slice
(`mem-id#heading-slug`). When a slice needs independent status, kind,
provenance, or supersession metadata, ONLY the server writes a single
Obsidian-hidden comment line (`%% slice: ... %%`) directly under the heading.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml

from .artifacts.schema import ClosingSQLiteConnection
from .audit import file_lock
from .capture import safe_memory_path
from .config import Settings
from .recall_masking import reject_masked_references
from .text import (
    FENCE_RE,
    HEADING_RE,
    _strip_slice_comments,
    content_hash,
    load_yaml_frontmatter,
    query_identifiers,
)


class SliceNotFoundError(LookupError):
    """Raised when a memory note exists but the requested slice_id is absent."""

SliceKind = Literal["fact", "preference", "procedure", "decision", "state", "episode"]
VALID_SLICE_KINDS = frozenset(
    {"fact", "preference", "procedure", "decision", "state", "episode"}
)
SLICE_COMMENT_RE = re.compile(r"^\s*%%\s*slice:\s*(.+?)\s*%%\s*$")
_KV_RE = re.compile(r"([a-z_]+)=([^\s]+)")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
# The heading-less preface slice uses an anchor that no heading slug can
# produce (`slugify_heading` never emits `_`), so it cannot collide with a
# real `## Overview` section. `overview` stays a read alias for old ids.
PREFACE_SLICE_ANCHOR = "_overview"
LEGACY_PREFACE_ANCHOR = "overview"
SLICE_BOUNDARY_LEVELS = (1, 2, 3)
H1_LINE_RE = re.compile(r"#\s+")
_INACTIVE_SLICE_STATUSES = frozenset({"superseded", "archived"})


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


def slugify_heading(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().casefold()).strip("-")
    return slug or "section"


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
    lines = claim.strip().splitlines()
    out: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0
    for line in lines:
        fence_match = FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            char = marker[0]
            length = len(marker)
            if in_fence_char is None:
                in_fence_char = char
                in_fence_len = length
            elif (
                char == in_fence_char
                and length >= in_fence_len
                and line[fence_match.end() :].strip() == ""
            ):
                in_fence_char = None
                in_fence_len = 0
            out.append(line)
            continue
        if in_fence_char is None:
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
    lines = body.splitlines()
    heading_rows: list[tuple[int, int, str]] = []  # (0-idx, level, text)
    in_fence_char: str | None = None
    in_fence_len = 0

    for idx, line in enumerate(lines):
        fence_match = FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            char = marker[0]
            length = len(marker)
            if in_fence_char is None:
                in_fence_char = char
                in_fence_len = length
            elif (
                char == in_fence_char
                and length >= in_fence_len
                and line[fence_match.end() :].strip() == ""
            ):
                in_fence_char = None
                in_fence_len = 0
        elif in_fence_char is None:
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
        body_clean = body.strip()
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
    sections: list[tuple[int, int, int, str, dict[str, str], list[str]]] = []
    for pos, (start_idx, level, heading_text) in enumerate(heading_rows):
        end_idx = (
            heading_rows[pos + 1][0] if pos + 1 < len(heading_rows) else len(lines)
        )
        section_lines = lines[start_idx + 1 : end_idx]
        meta: dict[str, str] = {}
        body_lines = section_lines
        for i, sline in enumerate(section_lines):
            if not sline.strip():
                continue
            parsed = parse_slice_comment(sline)
            if parsed:
                meta = parsed
                body_lines = section_lines[:i] + section_lines[i + 1 :]
            break
        sections.append((start_idx, end_idx, level, heading_text, meta, body_lines))

    # Pass 2: issue ids. Explicit ids are reserved first so that an implicit
    # heading slug never takes an id that a metadata comment already claims.
    # A manual id that an earlier section already claims is a duplicate. The
    # later section gets its own derived id, so one id never names two slices.
    used_ids: set[str] = {
        meta["id"] for *_, meta, _ in sections if meta.get("id")
    }
    claimed_explicit: set[str] = set()
    slices: list[MarkdownSlice] = []
    parent_h2 = ""
    for start_idx, end_idx, level, heading_text, meta, body_lines in sections:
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
        status = meta.get("status", default_status)
        verified_count = 0
        if "verified" in meta:
            try:
                verified_count = int(meta["verified"])
            except ValueError:
                verified_count = 0
        text_body = "\n".join(body_lines).strip()
        raw_block = "\n".join(lines[start_idx:end_idx]).strip()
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
    lines = body.splitlines()[: slices[0].line_start - 1 - line_offset]
    text = _strip_slice_comments(
        "\n".join(line for line in lines if not H1_LINE_RE.match(line)), SLICE_COMMENT_RE
    )
    return "" if any(text in item.body for item in slices) else text


def active_sections(body: str) -> tuple[str, bool]:
    """Return a note body without its superseded and archived sections.

    The second value is True when the body has no such section. The body then
    comes back unchanged.
    """
    slices = parse_markdown_slices("", "", body)
    active = [item for item in slices if item.status not in _INACTIVE_SLICE_STATUSES]
    if len(active) == len(slices):
        return body, True
    lines = body.splitlines(keepends=True)
    kept = lines[: slices[0].line_start - 1]
    if not own_preface(body, slices):
        kept = [line for line in kept if H1_LINE_RE.match(line)]
    for item in active:
        kept.extend(lines[item.line_start - 1 : item.line_end])
    return "".join(kept), False


def _split_frontmatter_with_offset(raw: str) -> tuple[list[str], int, str]:
    """Return `(all_lines, body_start_idx, body_text)` with exact line alignment."""
    lines = raw.splitlines()
    if lines and lines[0].rstrip() == "---":
        for index in range(1, len(lines)):
            if lines[index].rstrip() in {"---", "..."}:
                body_start = index + 1
                return lines, body_start, "\n".join(lines[body_start:])
    return lines, 0, "\n".join(lines)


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
    slug = slugify_heading(slug_source)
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
    from .frontmatter import split_frontmatter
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
) -> str | None:
    """Find an existing unique primary-vault note by memory_id or title."""
    from .capture import recent_capture_path
    from .frontmatter import split_frontmatter
    from .index import _eligible_markdown, current_index_path

    root = settings.memory_root.resolve()
    prefix = f"{settings.primary_source_id}/"
    folded_title = title.strip().casefold()

    recent = recent_capture_path(root, memory_id)
    if recent is not None:
        return recent.relative_to(root).as_posix()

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
                by_id = conn.execute(
                    "SELECT path FROM documents WHERE source_id = ? AND memory_id = ?",
                    (settings.primary_source_id, memory_id),
                ).fetchall()
                valid_id: list[str] = []
                for row in by_id:
                    rel = str(row["path"])
                    rel_local = rel[len(prefix) :] if rel.startswith(prefix) else rel
                    cand = (root / rel_local).resolve()
                    if cand.is_file() and cand.is_relative_to(root):
                        valid_id.append(cand.relative_to(root).as_posix())
                if len(valid_id) == 1:
                    return valid_id[0]
                by_title = conn.execute(
                    "SELECT path FROM documents WHERE source_id = ? AND lower(title) = ?",
                    (settings.primary_source_id, folded_title),
                ).fetchall()
                valid_title: list[str] = []
                for row in by_title:
                    rel = str(row["path"])
                    rel_local = rel[len(prefix) :] if rel.startswith(prefix) else rel
                    cand = (root / rel_local).resolve()
                    if cand.is_file() and cand.is_relative_to(root):
                        valid_title.append(cand.relative_to(root).as_posix())
                if len(valid_title) == 1:
                    return valid_title[0]
        except sqlite3.Error:
            pass

    if not root.is_dir():
        return None
    id_matches: list[str] = []
    title_matches: list[str] = []
    scanned = 0
    for path in _eligible_markdown(root):
        scanned += 1
        if scanned > _FALLBACK_SCAN_MAX_FILES:
            break
        try:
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
        if not isinstance(metadata, dict):
            continue
        rel = path.relative_to(root).as_posix()
        if str(metadata.get("memory_id") or "") == memory_id:
            id_matches.append(rel)
        elif str(metadata.get("title") or "").strip().casefold() == folded_title:
            title_matches.append(rel)
    if len(id_matches) == 1:
        return id_matches[0]
    if len(title_matches) == 1:
        return title_matches[0]
    return None


def _doc_rollup_hash(rollup: Any, body_hash: str, doc_sha: str) -> str:
    from .feedback import BODY_HASH_PREFIX

    ref = getattr(rollup, "last_contradicted_hash", None) or getattr(
        rollup, "last_content_hash", None
    )
    if isinstance(ref, str) and not ref.startswith(BODY_HASH_PREFIX):
        return doc_sha
    return body_hash


def read_memory_note(
    settings: Settings,
    *,
    memory_id: str | None = None,
    path: str | None = None,
    slice_id: str | None = None,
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

    raw = resolved_path.read_text(encoding="utf-8-sig")
    doc_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    root_for_parse = (
        settings.memory_root
        if source_id == settings.primary_source_id
        else next(src.root for src in settings.retrieval_sources if src.source_id == source_id)
    )
    doc = parse_document(resolved_path, root_for_parse.resolve(), source_id=source_id)
    _, body_start, body_exact = _split_frontmatter_with_offset(raw)
    slices = parse_markdown_slices(
        doc.memory_id,
        doc.title,
        body_exact,
        default_status=doc.status,
        line_offset=body_start,
    )

    from .feedback import (
        is_contradiction_active,
        load_feedback_rollups,
        note_body_hash,
        resolve_feedback_rollup,
    )

    rollups = load_feedback_rollups(settings)
    body_hash = note_body_hash(doc.body)
    doc_rollup = resolve_feedback_rollup(rollups, doc.memory_id, None)
    doc_contradicted = is_contradiction_active(
        doc_rollup, _doc_rollup_hash(doc_rollup, body_hash, doc_sha)
    )
    contradiction_warning = "This memory is contradicted by external evidence."

    # In a note with sections, the preface is not a section. Its ID opens the
    # complete note.
    wants_preface = (slice_id or "").strip().rpartition("#")[2] == PREFACE_SLICE_ANCHOR
    if slice_id and (not wants_preface or any(map(_is_preface_slice, slices))):
        matched = _find_matching_slice(slices, slice_id)
        if matched is None:
            raise SliceNotFoundError(
                f"Slice '{slice_id}' not found in '{doc.memory_id}'."
            )
        matched_rollup = resolve_feedback_rollup(rollups, doc.memory_id, matched.slice_id)
        matched_hash = (
            matched.slice_sha256
            if matched_rollup is not None and matched_rollup.slice_id
            else _doc_rollup_hash(matched_rollup, body_hash, doc_sha)
        )
        matched_contradicted = (
            is_contradiction_active(matched_rollup, matched_hash) or doc_contradicted
        )
        payload: dict[str, Any] = {
            "memory_id": doc.memory_id,
            "source_id": source_id,
            "path": f"{source_id}/{rel_path}",
            "relative_path": rel_path,
            "title": doc.title,
            "status": matched.status,
            "doc_sha256": doc_sha,
            "slice_id": matched.slice_id,
            "slice_sha256": matched.slice_sha256,
            "heading": matched.heading,
            "heading_path": matched.heading_path,
            "kind": matched.kind,
            "line_start": matched.line_start,
            "line_end": matched.line_end,
            "content": matched.body,
        }
        if matched_contradicted:
            payload["contradicted"] = True
            payload["warnings"] = [contradiction_warning]
        return payload

    any_slice_contradicted = False
    slice_entries: list[dict[str, Any]] = []
    for s in slices:
        s_rollup = resolve_feedback_rollup(rollups, doc.memory_id, s.slice_id)
        s_is_slice_rollup = s_rollup is not None and bool(s_rollup.slice_id)
        s_contradicted = (
            is_contradiction_active(s_rollup, s.slice_sha256)
            if s_is_slice_rollup
            else False
        )
        if s_contradicted:
            any_slice_contradicted = True
        entry: dict[str, Any] = {
            "slice_id": s.slice_id,
            "heading": s.heading,
            "kind": s.kind,
            "status": s.status,
            "line_start": s.line_start,
            "line_end": s.line_end,
            "slice_sha256": s.slice_sha256,
        }
        if s_contradicted:
            entry["contradicted"] = True
        slice_entries.append(entry)

    full_payload: dict[str, Any] = {
        "memory_id": doc.memory_id,
        "source_id": source_id,
        "path": f"{source_id}/{rel_path}",
        "relative_path": rel_path,
        "title": doc.title,
        "status": doc.status,
        "doc_sha256": doc_sha,
        "content": raw,
        "slices": slice_entries,
    }
    if doc_contradicted or any_slice_contradicted:
        full_payload["contradicted"] = True
        full_payload["warnings"] = [contradiction_warning]
    return full_payload


RememberMode = Literal["append", "replace", "supersede"]
VALID_REMEMBER_MODES = frozenset({"append", "replace", "supersede"})
# Kinds that describe one current value default to an in-place replace.
# Kinds that accumulate (facts, decisions, episodes) default to append.
_REPLACE_DEFAULT_KINDS = frozenset({"state", "preference", "procedure"})
HISTORY_DIR_NAME = ".history"


def default_remember_mode(kind: str | None) -> str:
    """Return the write mode that `memory_remember` uses when no mode is given."""
    return "replace" if kind in _REPLACE_DEFAULT_KINDS else "append"


def _is_preface_slice(doc_slice: MarkdownSlice) -> bool:
    return doc_slice.slice_id.endswith(f"#{PREFACE_SLICE_ANCHOR}")


def history_relative_path(memory_id: str) -> str:
    """Vault-relative path of the append-only replace history for one note."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", memory_id).strip(".-") or "memory"
    return f"{HISTORY_DIR_NAME}/{safe}.md"


def _archive_replaced_slice(
    settings: Settings,
    *,
    memory_id: str,
    note_path: str,
    slice_id: str,
    old_sha256: str,
    new_sha256: str,
    old_text: str,
) -> str:
    """Append the replaced slice text to `.history/<memory_id>.md`.

    The indexer, intake, briefing, and dream scanners skip dot-directories,
    so this history never enters recall. Entries are only ever appended.
    """
    rel = history_relative_path(memory_id)
    root = settings.memory_root.resolve()
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    longest_tilde_run = max((len(run) for run in re.findall(r"~+", old_text)), default=0)
    fence = "~" * max(4, longest_tilde_run + 1)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = "\n".join(
        [
            f"## {stamp} replace {slice_id}",
            "",
            f"- timestamp: {stamp}",
            f"- note: {note_path}",
            f"- slice_id: {slice_id}",
            f"- old_sha256: {old_sha256}",
            f"- new_sha256: {new_sha256}",
            "",
            f"{fence}markdown",
            old_text,
            fence,
            "",
            "",
        ]
    )
    with file_lock(root / ".ai-memory" / "history.lock", 30.0):
        with target.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(entry)
            stream.flush()
            os.fsync(stream.fileno())
    return rel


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
      and writes nothing. The old text goes to `.history/<memory_id>.md`.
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
            settings, memory_id=f"mem-{slug}", title=clean_topic
        )
        if existing_rel is not None:
            relative_path = existing_rel
    if relative_path:
        norm_rel = relative_path.strip().replace("\\", "/")
        prefix = f"{settings.primary_source_id}/"
        resolved_rel_path = norm_rel[len(prefix) :] if norm_rel.startswith(prefix) else norm_rel
    else:
        safe_filename = re.sub(r'[<>:"/\\|?*]+', "-", clean_topic).strip(" .-")
        if not safe_filename or not re.search(r"[A-Za-z0-9]", safe_filename):
            safe_filename = slug
        resolved_rel_path = f"Notes/{safe_filename}.md"

    target = safe_memory_path(
        settings.memory_root,
        resolved_rel_path,
        primary_source_id=settings.primary_source_id,
    )
    resolved_rel_path = target.relative_to(settings.memory_root.resolve()).as_posix()

    today = date.today().isoformat()
    memory_id = f"mem-{slug}"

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
        needs_header = (
            effective_kind != "fact"
            or bool(evidence)
            or resolved_slice_id != default_slice_id
        )
        header_line = (
            format_slice_comment(
                slice_id=resolved_slice_id,
                kind=effective_kind,
                status="active",
                source_ref=evidence,
            )
            if needs_header
            else ""
        )
        slice_block = (
            f"## {section_heading}\n{header_line}\n{clean_claim}"
            if header_line
            else f"## {section_heading}\n\n{clean_claim}"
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
        markdown = "\n".join(
            [
                "---",
                yaml_block,
                "---",
                "",
                f"# {clean_topic}",
                "",
                slice_block,
                "",
            ]
        )
        result = _capture.upsert_memory_locked(
            settings.memory_root,
            relative_path=resolved_rel_path,
            markdown=markdown,
            state_dir=settings.state_dir,
            primary_source_id=settings.primary_source_id,
        )
        return {
            **result,
            "slice_id": resolved_slice_id,
            "kind": effective_kind,
            "mode": "append",
            "requested_mode": requested_mode,
            "applied": True,
        }

    existing_raw = target.read_text(encoding="utf-8-sig")
    current_sha = hashlib.sha256(existing_raw.encode("utf-8")).hexdigest()

    from .text import parse_document

    existing_doc = parse_document(
        target, settings.memory_root.resolve(), source_id=settings.primary_source_id
    )
    memory_id = existing_doc.memory_id
    lines, body_start, body_exact = _split_frontmatter_with_offset(existing_raw)
    existing_slices = parse_markdown_slices(
        existing_doc.memory_id,
        existing_doc.title,
        body_exact,
        default_status=existing_doc.status,
        line_offset=body_start,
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
    preface_target = False
    if matched_slice is not None and _is_preface_slice(matched_slice):
        # The preface is the whole body of a heading-less note. One claim
        # never replaces a whole note, so this target is never rewritten.
        matched_slice = None
        preface_target = True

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
    elif requested_mode == "replace" and matched_slice is None:
        applied_mode = "append"
        notes.append(
            "The note preface is never replaced, so the claim was appended as a "
            "new section."
            if preface_target
            else "No matching section exists, so the claim was appended as a new section."
        )

    # Idempotency: a repeated identical call does not append a duplicate section.
    if (
        (applied_mode == "append" or (applied_mode == "replace" and mode is None))
        and not explicit_slice_id
        and not expected_sha256
    ):
        desired_heading = clean_heading if clean_heading else clean_topic
        norm_claim = " ".join(clean_claim.split())
        norm_evidence = (
            re.sub(r"\s+", "_", evidence.replace("%%", "").strip())
            if evidence is not None
            else None
        )
        identical_slice = next(
            (
                s
                for s in existing_slices
                if s.status not in _INACTIVE_SLICE_STATUSES
                and not _is_preface_slice(s)
                and s.heading.strip().casefold() == desired_heading.casefold()
                and " ".join(s.body.split()) == norm_claim
                and (kind is None or s.kind == kind)
                and (norm_evidence is None or (s.source_ref or "") == norm_evidence)
            ),
            None,
        )
        if identical_slice is not None:
            return {
                "path": resolved_rel_path,
                "memory_id": memory_id,
                "sha256": current_sha,
                "doc_sha256": current_sha,
                "created": False,
                "changed": False,
                "indexed": False,
                "slice_id": identical_slice.slice_id,
                "slice_sha256": identical_slice.slice_sha256,
                "kind": identical_slice.kind,
                "mode": applied_mode,
                "requested_mode": requested_mode,
                "applied": True,
            }

    allowed_shas = {current_sha}
    for candidate in (matched_slice, old_slice):
        if candidate is not None:
            allowed_shas.add(candidate.slice_sha256)

    if applied_mode == "replace":
        assert matched_slice is not None
        if expected_sha256 not in allowed_shas:
            reason = (
                "mode=replace requires expected_sha256 with the current slice_sha256. "
                if not expected_sha256
                else "expected_sha256 does not match the current slice. "
            ) + (
                "Nothing was written. Read current_slice_content, then retry with "
                "expected_sha256=current_slice_sha256, or use mode=append or mode=supersede."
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
                "kind": matched_slice.kind,
                "current_slice_heading": matched_slice.heading,
                "current_slice_sha256": matched_slice.slice_sha256,
                "current_slice_content": matched_slice.body,
            }
    elif expected_sha256 and expected_sha256 not in allowed_shas:
        raise ValueError("expected_sha256 does not match the current note content.")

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

    if base_slice is not None:
        section_heading = clean_heading if clean_heading else base_slice.heading
        resolved_slice_id = base_slice.slice_id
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

    # Update `updated:` date strictly within YAML frontmatter if present.
    if body_start > 1:
        for idx in range(1, body_start - 1):
            if lines[idx].startswith("updated:"):
                lines[idx] = f"updated: {today}"

    appended_heading_idx: list[int] = []

    def compose(header_line: str) -> list[str]:
        appended_heading_idx.clear()
        out = list(lines)
        edits: list[tuple[int, int, list[str]]] = []
        if old_slice is not None:
            sup_start = old_slice.line_start - 1
            sup_end = old_slice.line_end
            sup_lines = list(out[sup_start:sup_end])
            sup_header = format_slice_comment(
                slice_id=old_slice.slice_id,
                kind=old_slice.kind,
                status="superseded",
                superseded_by=resolved_slice_id,
                source_ref=old_slice.source_ref,
                verified=old_slice.verified_count if old_slice.verified_count > 0 else None,
            )
            replaced_comment = False
            for rel_i in range(1, len(sup_lines)):
                if not sup_lines[rel_i].strip():
                    continue
                if SLICE_COMMENT_RE.match(sup_lines[rel_i]):
                    sup_lines[rel_i] = sup_header
                    replaced_comment = True
                break
            if not replaced_comment:
                sup_lines.insert(1, sup_header)
            edits.append((sup_start, sup_end, sup_lines))
        if base_slice is not None:
            file_start = base_slice.line_start - 1
            file_end = base_slice.line_end
            hm = HEADING_RE.match(out[file_start])
            marker = hm.group(1) if hm is not None else "##"
            replacement = [f"{marker} {section_heading}"]
            if header_line:
                replacement.append(header_line)
            replacement.extend(["", clean_claim, ""])
            edits.append((file_start, file_end, replacement))
            # Earlier releases copied the first claim line below the title. Blank
            # the copy, so that the line numbers of the sections do not change.
            claim_lines = (line.strip()[:240] for line in base_slice.body.splitlines())
            copied = next((x for x in claim_lines if x and not x.startswith(("#", "%%"))), "")
            for idx in range(body_start, existing_slices[0].line_start - 1):
                if out[idx].strip() == copied:
                    out[idx] = ""
        # Apply span edits in reverse line order so earlier edits never shift later spans.
        for start_idx, end_idx, new_lines in sorted(edits, key=lambda item: item[0], reverse=True):
            out[start_idx:end_idx] = new_lines
        if base_slice is None:
            if out and out[-1].strip():
                out.append("")
            appended_heading_idx.append(len(out))
            out.append(f"## {section_heading}")
            if header_line:
                out.append(header_line)
            out.extend(["", clean_claim, ""])
        return out

    def header(force: bool) -> str:
        needed = (
            force
            or effective_kind != "fact"
            or bool(effective_source_ref)
            or effective_verified > 0
        )
        if not needed:
            return ""
        return format_slice_comment(
            slice_id=resolved_slice_id,
            kind=effective_kind,
            status="active",
            source_ref=effective_source_ref,
            verified=effective_verified if effective_verified > 0 else None,
        )

    def written_slice(out_lines: list[str]) -> MarkdownSlice | None:
        _, new_body_start, new_body = _split_frontmatter_with_offset("\n".join(out_lines))
        parsed = parse_markdown_slices(
            memory_id,
            existing_doc.title,
            new_body,
            default_status=existing_doc.status,
            line_offset=new_body_start,
        )
        if base_slice is not None:
            return next(
                (s for s in parsed if s.line_start == base_slice.line_start), None
            )
        # The claim can hold its own H2/H3 headings, so the new section is
        # not always the last slice. Find it by its heading line.
        if not appended_heading_idx:
            return None
        start_line = appended_heading_idx[0] + 1
        return next((s for s in parsed if s.line_start == start_line), None)

    # Add an id comment only when the parser would not derive the same id.
    new_lines = compose(header(False))
    new_slice = written_slice(new_lines)
    if new_slice is None or new_slice.slice_id != resolved_slice_id:
        new_lines = compose(header(True))
        new_slice = written_slice(new_lines)
    if new_slice is None or new_slice.slice_id != resolved_slice_id:
        raise RuntimeError(f"Could not place slice {resolved_slice_id!r} in {resolved_rel_path}.")

    updated_markdown = "\n".join(new_lines).rstrip() + "\n"
    old_block = (
        "\n".join(lines[base_slice.line_start - 1 : base_slice.line_end]).strip()
        if base_slice is not None
        else ""
    )
    new_block = (
        "\n".join(new_lines[new_slice.line_start - 1 : new_slice.line_end]).strip()
        if base_slice is not None
        else ""
    )
    result = _capture.upsert_memory_locked(
        settings.memory_root,
        relative_path=resolved_rel_path,
        markdown=updated_markdown,
        expected_sha256=current_sha,
        state_dir=settings.state_dir,
        primary_source_id=settings.primary_source_id,
    )
    # Archive only after the note write succeeds. A failed digest check or
    # validation error must not leave a history entry for a change that never
    # happened.
    history_path: str | None = None
    if base_slice is not None and old_block != new_block:
        try:
            history_path = _archive_replaced_slice(
                settings,
                memory_id=memory_id,
                note_path=resolved_rel_path,
                slice_id=base_slice.slice_id,
                old_sha256=base_slice.slice_sha256,
                new_sha256=new_slice.slice_sha256,
                old_text=old_block,
            )
        except OSError:
            notes.append(
                "The note was written, but the old slice text could not be "
                "added to the .history file."
            )
    payload: dict[str, Any] = {
        **result,
        "slice_id": resolved_slice_id,
        "slice_sha256": new_slice.slice_sha256,
        "kind": effective_kind,
        "mode": applied_mode,
        "requested_mode": requested_mode,
        "applied": True,
    }
    if old_slice is not None:
        payload["superseded_slice_id"] = old_slice.slice_id
    if history_path is not None:
        payload["history_path"] = history_path
    if notes:
        payload["notes"] = notes
    return payload
