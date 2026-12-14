from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml

from .frontmatter import split_frontmatter
from .models import MemoryChunk, MemoryDocument
from .wikilinks import related_values

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/#@+-]*")
IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9]{1,12}-\d+|PR\s*#?\d+|#[0-9]{2,}|"
    r"[A-Za-z]:\\[^\s`]+|(?:[\w.-]+/)+[\w.-]+)\b",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
TARGET_CHUNK_CHARS = 1800
MAX_CHUNK_CHARS = 5000
MAX_FTS_TERMS = 24
MAX_FTS_GROUPS = 8
FTS_GROUP_OVERLAP = 6
MAX_EMBED_QUERY_CHARACTERS = 5000
EMBED_QUERY_OVERLAP_CHARACTERS = 500


def normalize_token(value: str) -> str:
    return value.casefold().strip("._:/#@+-")


def tokenize(value: str) -> list[str]:
    return [
        normalized
        for match in TOKEN_RE.finditer(value)
        if (normalized := normalize_token(match.group(0)))
    ]


def _quoted_term(term: str) -> str:
    return f'"{term.replace(chr(34), chr(34) * 2)}"'


FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did",
        "do", "does", "for", "from", "had", "has", "have", "how", "i", "if",
        "in", "into", "is", "it", "its", "me", "my", "no", "not", "of", "on",
        "or", "our", "out", "so", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "to", "us", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "you",
        "your",
    }
)


def normalize_version_tokens(tokens: list[str]) -> list[str]:
    """Add zero-padded / unpadded dotted version variants (e.g. 26.12.1 <-> 26.12.01)."""
    expanded: list[str] = list(tokens)
    for token in tokens:
        if "." in token and all(part.isdigit() for part in token.split(".")):
            parts = token.split(".")
            if len(parts) >= 2:
                unpadded = ".".join(str(int(part)) for part in parts)
                padded2 = ".".join(part.zfill(2) if len(part) == 1 else part for part in parts)
                for variant in (unpadded, padded2):
                    if variant not in expanded:
                        expanded.append(variant)
    return expanded


def fts_expressions(query: str) -> list[str]:
    """Build bounded alternative FTS groups across the complete query, stripping stopwords."""
    raw_terms = list(dict.fromkeys(tokenize(query)))
    if not raw_terms:
        return ['""']
    content_terms = [t for t in raw_terms if t not in FTS_STOPWORDS]
    terms = normalize_version_tokens(content_terms or raw_terms)
    if len(terms) <= MAX_FTS_TERMS:
        return [" OR ".join(_quoted_term(term) for term in terms)]
    step = MAX_FTS_TERMS - FTS_GROUP_OVERLAP
    starts = list(range(0, len(terms), step))
    # Sampling window positions loses unique lexical anchors. The accepted
    # query size bounds work; every accepted term must reach a producer.
    groups = []
    for start in starts:
        window = terms[start : start + MAX_FTS_TERMS]
        if window:
            groups.append(" OR ".join(_quoted_term(term) for term in window))
    return groups


def fts_expression(query: str) -> str:
    """Build one bounded expression that includes the final query terms."""
    groups = fts_expressions(query)
    if len(groups) == 1:
        return groups[0]
    terms = list(dict.fromkeys(tokenize(query)))
    if len(terms) <= MAX_FTS_TERMS:
        selected = terms
    else:
        selected = [
            terms[round(index * (len(terms) - 1) / (MAX_FTS_TERMS - 1))]
            for index in range(MAX_FTS_TERMS)
        ]
    return " OR ".join(_quoted_term(term) for term in selected)


def query_windows(query: str) -> list[str]:
    """Return overlapping semantic inputs without discarding the query tail."""
    if len(query) <= MAX_EMBED_QUERY_CHARACTERS:
        return [query]
    result: list[str] = []
    start = 0
    while start < len(query):
        end = min(len(query), start + MAX_EMBED_QUERY_CHARACTERS)
        if end < len(query):
            boundary = query.rfind(" ", start + 1, end)
            if boundary > start:
                end = boundary
        result.append(query[start:end])
        if end >= len(query):
            break
        start = max(start + 1, end - EMBED_QUERY_OVERLAP_CHARACTERS)
    return result


# The lexical index keeps "_", "-", ":", "/", and "#" inside a token, so a
# key such as posting_batch_size is one token. These patterns find compound
# tokens whose parts must also be searchable as plain words.
_COMPOUND_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[_\-:/#][A-Za-z0-9]+)+"
    r"|[A-Za-z][a-z0-9]*(?:[A-Z][a-z0-9]+)+"
    r"|[_\-:/#]+[A-Za-z0-9]+"
    r"|[A-Za-z0-9]+[_\-:/#]+"
)
_COMPOUND_PART_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")


def compound_subtokens(value: str) -> list[str]:
    """Return the parts of snake_case, kebab-case, path, and camelCase tokens."""
    parts: dict[str, None] = {}
    for match in _COMPOUND_TOKEN_RE.finditer(value):
        for part in _COMPOUND_PART_RE.findall(match.group(0)):
            normalized = part.casefold()
            if len(normalized) > 1:
                parts[normalized] = None
    return list(parts)


def query_identifiers(value: str) -> list[str]:
    return list(dict.fromkeys(match.group(0).strip() for match in IDENTIFIER_RE.finditer(value)))


def content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


CANONICAL_STATUSES = frozenset({"active", "needs-review", "superseded", "archived"})
_ARCHIVED_STATUSES = frozenset(
    {
        "archived",
        "archive",
        "deprecated",
        "obsolete",
        "retired",
        "deleted",
        "inactive",
        "stale",
    }
)
_SUPERSEDED_STATUSES = frozenset({"superseded", "replaced"})
_NEEDS_REVIEW_STATUSES = frozenset(
    {"needs-review", "needs_review", "needs review", "review"}
)
_ACTIVE_STATUSES = frozenset(
    {
        "",
        "active",
        "draft",
        "living-document",
        "living",
        "in-progress",
        "in_progress",
        "completed",
        "complete",
        "current",
        "published",
        "verified",
        "open",
        "wip",
    }
)


def _normalize_status(value: Any) -> str:
    raw = str(value or "").strip().casefold()
    if raw in _ARCHIVED_STATUSES:
        return "archived"
    if raw in _SUPERSEDED_STATUSES:
        return "superseded"
    if raw in _NEEDS_REVIEW_STATUSES:
        return "needs-review"
    if raw in _ACTIVE_STATUSES:
        return "active"
    return "active"


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    header, body = split_frontmatter(raw)
    if header is None:
        return {}, raw
    try:
        metadata = yaml.safe_load(header) or {}
    except yaml.YAMLError:
        metadata = {}
    return metadata if isinstance(metadata, dict) else {}, body


def parse_document(path: Path, root: Path, source_id: str = "core") -> MemoryDocument:
    raw = path.read_text(encoding="utf-8-sig")
    metadata, body = _frontmatter(raw)
    # `body` is a suffix of `raw`. Count the file lines before it so slice
    # spans can report real 1-based file line numbers.
    body_prefix = raw[: len(raw) - len(body)]
    body_line_offset = len(body_prefix.splitlines())
    if body_prefix and not body_prefix.endswith(("\n", "\r")):
        body_line_offset -= 1
    relative = path.relative_to(root).as_posix()
    source_path = f"{source_id}/{relative}"
    h1 = re.search(r"^#\s+(.+?)\s*$", body, re.MULTILINE)
    title = str(metadata.get("title") or (h1.group(1) if h1 else path.stem))
    primary = metadata.get("primary_scope") or {}
    if not isinstance(primary, dict):
        primary = {}
    related = related_values(metadata.get("related"))
    scope_kind = str(metadata.get("scope_kind") or primary.get("kind") or "reference")
    scope_id = str(metadata.get("scope_id") or primary.get("id") or "")
    identifiers = query_identifiers(raw)
    identifiers.extend(
        str(primary.get("id", "")).split()
        if primary.get("id")
        else []
    )
    # Only the fields that declare identifiers describe the whole note.
    # Values in supersedes, aliases, repos, or provenance are not identifiers
    # of this note's content.
    declared_identifiers = [
        value
        for item in _as_strings(metadata.get("identifiers"))
        for value in item.split()
        if value
    ]
    declared_identifiers.extend(
        str(primary.get("id", "")).split() if primary.get("id") else []
    )
    supersedes = [
        item.strip()
        for item in _as_strings(metadata.get("supersedes"))
        if item.strip()
    ]
    raw_superseded_by = metadata.get("superseded_by")
    if isinstance(raw_superseded_by, list):
        superseded_by = next(
            (str(item).strip() for item in raw_superseded_by if str(item).strip()),
            "",
        )
    else:
        superseded_by = str(raw_superseded_by or "").strip()
    return MemoryDocument(
        memory_id=str(metadata.get("memory_id") or f"path:{source_path.casefold()}"),
        source_id=source_id,
        path=source_path,
        title=title,
        body=body,
        artifact_references=list(dict.fromkeys(re.findall(r"artifact://[a-z][a-z0-9-]*/art_[a-z0-9]{20,80}", raw)))[:50],
        status=_normalize_status(metadata.get("status")),
        root_scope=str(metadata.get("domain") or metadata.get("root_scope") or "general"),
        schema_version=int(metadata.get("schema_version") or 1),
        record_type=str(metadata.get("record_type") or metadata.get("type") or "note"),
        collection=str(metadata.get("collection") or ""),
        scope_kind=scope_kind,
        scope_id=scope_id,
        updated=str(metadata.get("updated") or ""),
        review_after=str(metadata.get("review_after") or ""),
        related=related,
        aliases=_as_strings(metadata.get("aliases")),
        identifiers=list(dict.fromkeys(identifiers)),
        projects=_as_strings(metadata.get("related_projects")),
        repos=_as_strings(metadata.get("related_repos")),
        tools=_as_strings(metadata.get("related_tools")),
        content_hash=content_hash(raw),
        mtime_ns=path.stat().st_mtime_ns,
        supersedes=supersedes,
        superseded_by=superseded_by,
        body_line_offset=body_line_offset,
        declared_identifiers=list(dict.fromkeys(declared_identifiers)),
    )


FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\b(?:gh[opusr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:"
            r"sk_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|AIza[0-9A-Za-z\-_]{35}"
            r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
            r")(?![A-Za-z0-9_-])"
        ),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
        r"\1[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)"),
        r"\1[REDACTED_SECRET]\3",
    ),
)

_KV_SECRET_RE = re.compile(
    r"""(?ix)
    (?P<prefix>
        (?P<key_quote>['"`]?)
        \b(?P<key>
            password|passwd|pwd|client[_-]?secret|api[_-]?key|
            access[_-]?token|refresh[_-]?token|actorToken|
            secret[_-]?key|auth[_-]?token|secret|token
        )\b
        (?P=key_quote)
        \s*[:=]\s*
    )
    (?:
        "(?P<dval>(?:[^"\\\r\n]|\\.){6,})"
        | '(?P<sval>(?:[^'\\\r\n]|\\.){6,})'
        | `(?P<bval>[^`\r\n]{6,})`
        | (?P<uval>[^\s'"`,;}{]{6,})
    )
    """
)


def mask_secrets_in_text(text: str) -> tuple[str, bool]:
    """Mask secret-like values in recall snippets while leaving stored data unchanged."""
    if not text:
        return text, False
    masked = text
    changed = False
    for pattern, replacement in _SECRET_PATTERNS:
        updated, count = pattern.subn(replacement, masked)
        if count:
            masked = updated
            changed = True

    def _replace_kv(match: re.Match[str]) -> str:
        nonlocal changed
        key = match.group("key").casefold()
        for group_name, quote in (
            ("dval", '"'),
            ("sval", "'"),
            ("bval", "`"),
            ("uval", ""),
        ):
            value = match.group(group_name)
            if value is not None:
                if value.startswith("[REDACTED_") and value.endswith("]"):
                    return match.group(0)
                if key == "pwd" and value.startswith(("/", "./", "~/")):
                    return match.group(0)
                changed = True
                return f"{match.group('prefix')}{quote}[REDACTED_SECRET]{quote}"
        return match.group(0)

    masked = _KV_SECRET_RE.sub(_replace_kv, masked)
    return masked, changed


def deduplicate_leading_heading(text: str) -> str:
    """Collapse accidental duplicate leading Markdown heading lines."""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("#") and lines[0].strip() == lines[1].strip():
        return "\n".join([lines[0], *lines[2:]])
    return text


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading, content) sections while ignoring fenced code blocks."""
    lines = body.splitlines(keepends=True)
    heading_spans: list[tuple[int, int, str]] = []
    offset = 0
    in_fence_char: str | None = None
    in_fence_len = 0

    for line in lines:
        line_len = len(line)
        stripped_line = line.rstrip("\r\n")
        fence_match = FENCE_RE.match(stripped_line)
        if fence_match is not None:
            marker = fence_match.group(1)
            char = marker[0]
            length = len(marker)
            if in_fence_char is None:
                in_fence_char = char
                in_fence_len = length
            elif char == in_fence_char and length >= in_fence_len and stripped_line[fence_match.end():].strip() == "":
                in_fence_char = None
                in_fence_len = 0
        elif in_fence_char is None:
            match = HEADING_RE.match(stripped_line)
            if match is not None:
                heading_spans.append((offset, offset + line_len, match.group(2).strip()))
        offset += line_len

    if not heading_spans:
        return [("", body.strip())] if body.strip() else []
    sections: list[tuple[str, str]] = []
    preface = body[: heading_spans[0][0]].strip()
    if preface:
        sections.append(("", preface))
    for index, (start, end_of_heading, heading_text) in enumerate(heading_spans):
        end = heading_spans[index + 1][0] if index + 1 < len(heading_spans) else len(body)
        text = body[end_of_heading:end].strip()
        if text or heading_text:
            sections.append((heading_text, text))
    return sections


def semantic_vector(text: str, dimensions: int) -> dict[int, float]:
    """Create deterministic sparse semantic features without a model dependency.

    Word unigrams preserve entities while character trigrams recover spelling and
    inflection variants. An embedding provider can replace this function later
    without changing the retrieval or MCP contracts.
    """
    words = tokenize(text)
    features: Counter[int] = Counter()
    for word in words:
        variants = [f"w:{word}"]
        padded = f"  {word} "
        variants.extend(f"c:{padded[i:i + 3]}" for i in range(max(1, len(padded) - 2)))
        for feature in variants:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            features[int.from_bytes(digest, "little") % dimensions] += 1
    norm = math.sqrt(sum(value * value for value in features.values())) or 1.0
    return {key: value / norm for key, value in features.items()}


def _split_long_block(value: str, *, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    parts: list[str] = []
    remaining = value
    while len(remaining) > max_chars:
        minimum = max_chars // 2
        cut = remaining.rfind("\n", minimum, max_chars)
        if cut < minimum:
            cut = remaining.rfind(" ", minimum, max_chars)
        if cut < minimum:
            cut = max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _strip_slice_comments(text: str, comment_re: re.Pattern[str]) -> str:
    """Remove Obsidian-hidden `%% slice: ... %%` lines outside fenced code blocks."""
    kept: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0
    for line in text.splitlines():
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
            kept.append(line)
            continue
        if in_fence_char is None and comment_re.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _bounded_sections(body: str) -> list[tuple[str, str]]:
    # Legacy helper kept for compatibility; chunk_document aligns directly with slices.
    chunks: list[tuple[str, str]] = []
    blocks: list[str] = []
    headings: list[str] = []
    length = 0

    def flush() -> None:
        nonlocal length
        if not blocks:
            return
        named = [heading for heading in headings if heading]
        heading = named[0] if named else ""
        if len(named) > 1 and named[-1] != heading:
            heading = f"{heading} … {named[-1]}"
        chunks.append((heading, "\n\n".join(blocks)))
        blocks.clear()
        headings.clear()
        length = 0

    for heading, text in split_sections(body):
        block = f"## {heading}\n{text}".strip() if heading else text.strip()
        for piece in _split_long_block(block):
            added = len(piece) + (2 if blocks else 0)
            if blocks and length + added > MAX_CHUNK_CHARS:
                flush()
            blocks.append(piece)
            headings.append(heading)
            length += len(piece) + (2 if len(blocks) > 1 else 0)
            if length >= TARGET_CHUNK_CHARS:
                flush()
    flush()
    return chunks


def chunk_document(document: MemoryDocument, provider) -> list[MemoryChunk]:
    """`provider` satisfies embedding.EmbeddingProvider (duck-typed to avoid
    an import cycle: embedding.py imports semantic_vector from this module).

    Aligns chunks directly with `parse_markdown_slices` so distinct H2/H3
    sections are never coalesced across slice boundaries and slice metadata
    comments never leak into FTS, vectors, or snippets.
    """
    from .slices import PREFACE_SLICE_ANCHOR, SLICE_COMMENT_RE, parse_markdown_slices

    line_offset = document.body_line_offset
    doc_slices = parse_markdown_slices(
        document.memory_id,
        document.title,
        document.body,
        default_status=document.status,
        line_offset=line_offset,
    )
    chunks: list[MemoryChunk] = []
    ordinal = 0

    # Preserve substantive non-H1 preface text before the first H2/H3 heading
    # so document summaries remain searchable without coalescing into section 1.
    if doc_slices and doc_slices[0].line_start > line_offset + 1:
        body_lines = document.body.splitlines()
        preface_lines = body_lines[: doc_slices[0].line_start - 1 - line_offset]
        non_h1_lines = [
            line
            for line in preface_lines
            if not re.match(r"^#\s+", line)
        ]
        preface_clean = _strip_slice_comments(
            "\n".join(non_h1_lines), SLICE_COMMENT_RE
        )
        if preface_clean:
            preface_sha = content_hash(preface_clean)
            preface_slice_id = f"{document.memory_id}#{PREFACE_SLICE_ANCHOR}"
            preface_line_end = doc_slices[0].line_start - 1
            for piece in _split_long_block(
                preface_clean, max_chars=TARGET_CHUNK_CHARS
            ):
                contextual = "\n".join(
                    part for part in (document.title, piece) if part
                )
                chunks.append(
                    MemoryChunk(
                        chunk_id=f"{document.memory_id}:{ordinal}",
                        memory_id=document.memory_id,
                        source_id=document.source_id,
                        path=document.path,
                        title=document.title,
                        heading="",
                        ordinal=ordinal,
                        text=piece,
                        vector=provider.embed(contextual),
                        slice_id=preface_slice_id,
                        slice_kind="fact",
                        slice_status=document.status,
                        slice_sha256=preface_sha,
                        line_start=line_offset + 1,
                        line_end=preface_line_end,
                    )
                )
                ordinal += 1

    for doc_slice in doc_slices:
        clean_body = _strip_slice_comments(doc_slice.body, SLICE_COMMENT_RE)
        if not clean_body and not doc_slice.heading:
            continue
        if clean_body.startswith("#"):
            block = clean_body
        elif doc_slice.heading:
            block = f"## {doc_slice.heading}\n{clean_body}".strip()
        else:
            block = clean_body
        for piece in _split_long_block(block, max_chars=TARGET_CHUNK_CHARS):
            contextual = "\n".join(
                part
                for part in (document.title, doc_slice.heading, piece)
                if part
            )
            chunks.append(
                MemoryChunk(
                    chunk_id=f"{document.memory_id}:{ordinal}",
                    memory_id=document.memory_id,
                    source_id=document.source_id,
                    path=document.path,
                    title=document.title,
                    heading=doc_slice.heading,
                    ordinal=ordinal,
                    text=piece,
                    vector=provider.embed(contextual),
                    slice_id=doc_slice.slice_id,
                    slice_kind=doc_slice.kind,
                    slice_status=doc_slice.status,
                    slice_sha256=doc_slice.slice_sha256,
                    line_start=doc_slice.line_start,
                    line_end=doc_slice.line_end,
                )
            )
            ordinal += 1
    return chunks


def cosine_sparse(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())
