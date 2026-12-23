from __future__ import annotations

import functools
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
try:
    _YAML_C_LOADER = yaml.CSafeLoader
except AttributeError:  # pragma: no cover - PyYAML built without LibYAML
    _YAML_C_LOADER = None

from .constants import CHUNK_OVERLAP_CHARS
from .frontmatter import plain_lines, split_frontmatter, split_lines
from .masking import mask_secrets_in_text as mask_secrets_in_text
from .models import MemoryChunk, MemoryDocument, SearchHit
from .wikilinks import related_values

TOKEN_RE = re.compile(r"[^\W_](?:[^\W_]|[_.:/#@+-])*", re.UNICODE)
_CJK_RUN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)
IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9]{1,12}-\d+|PR\s*#?\d+|#[0-9]{2,}|"
    r"[A-Za-z]:\\[^\s`]+|(?:[\w.-]+/)+[\w.-]+|"
    r"(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+))\b",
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
    cleaned = value.casefold().lstrip("._:/#@+-")
    # Keep trailing '+' / '#' so literals such as C++, C#, F#, and g++ stay distinct.
    return cleaned.rstrip("._:/@-")


def tokenize(value: str) -> list[str]:
    return [
        normalized
        for match in TOKEN_RE.finditer(value)
        if (normalized := normalize_token(match.group(0)))
    ]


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
            if len(parts) >= 3:
                unpadded = ".".join(str(int(part)) for part in parts)
                padded2 = ".".join(part.zfill(2) if len(part) == 1 else part for part in parts)
                for variant in (unpadded, padded2):
                    if variant not in expanded:
                        expanded.append(variant)
    return expanded


def cjk_bigrams(value: str) -> list[str]:
    """Return overlapping 2-character shingles for unspaced CJK runs."""
    shingles: dict[str, None] = {}
    for match in _CJK_RUN_RE.finditer(value):
        run = match.group(0)
        if len(run) >= 2:
            for index in range(len(run) - 1):
                shingles[run[index : index + 2]] = None
    return list(shingles)


def fts_expressions(query: str) -> list[str]:
    """Build bounded alternative FTS groups across the complete query, stripping stopwords."""
    raw_terms = list(dict.fromkeys(tokenize(query)))
    if not raw_terms:
        return ['""']
    content_terms = [t for t in raw_terms if t not in FTS_STOPWORDS]
    terms = normalize_version_tokens(content_terms or raw_terms)
    for bigram in cjk_bigrams(query):
        if bigram not in terms:
            terms.append(bigram)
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


def index_subtokens(value: str) -> list[str]:
    """Return searchable subtokens (compound parts and CJK bigrams) for FTS indexing."""
    subtokens: dict[str, None] = dict.fromkeys(compound_subtokens(value))
    for bigram in cjk_bigrams(value):
        subtokens[bigram] = None
    return list(subtokens)


_PR_IDENTIFIER_RE = re.compile(r"PR\s*#?\s*(\d+)", re.IGNORECASE)


@functools.lru_cache(maxsize=1024)
def identifier_pattern(identifier: str) -> re.Pattern[str]:
    """Return the pattern that finds a whole identifier in a text.

    One matcher serves the index, notes, and raw messages. A letter, a
    digit, "_", ".", or "-" next to the identifier makes it part of a longer
    one, so EX-12 does not match EX-123 or EX-12_debug, #42 does not match
    #420, and v2.3 does not match v2.30. A "." before an end of sentence does
    not count. For a path, "/" is also part of the boundary, so src/a.py does
    not match x/src/a.py. It matches ./src/a.py and /src/a.py. A ticket ID
    next to "/", as in a URL, still matches. A PR number matches "PR 42",
    "PR#42", and "PR #42". The match ignores case.
    """
    identifier = identifier.strip()
    path = "/" in identifier or "\\" in identifier
    if identifier.startswith("#"):
        # The text before "#" names the tracker, as in PR#42 or sample#42.
        before = ""
    else:
        before = r"(?<![\w/.-])(?:\.{0,2}/)?" if path else r"(?<![\w.-])"
    after = r"(?![\w/\\-]|\.\w)" if path else r"(?![\w-]|\.\w)"
    pr = _PR_IDENTIFIER_RE.fullmatch(identifier)
    body = r"PR\s*#?\s*" + pr.group(1) if pr is not None else re.escape(identifier)
    return re.compile(before + body + after, re.IGNORECASE)


def identifier_in(identifier: str, text: str) -> bool:
    """Return True when ``text`` holds ``identifier`` as a whole identifier."""
    return bool(identifier.strip()) and identifier_pattern(identifier).search(text) is not None


def phrase_in(phrase: str, folded: str) -> bool:
    """Return True when a case-folded text holds a case-folded phrase.

    Every alphanumeric phrase edge must fall on a whole-word boundary, so
    "port" does not match "export", "rate limit" does not match "corporate
    limitations", "release v2.3" does not match "release v2.30", and
    "src/a.py" does not match "x/src/a.py".
    """
    words = phrase.split()
    if not words:
        return False
    first, last = words[0], words[-1]
    check_start = first[0].isalnum()
    check_end = last[-1].isalnum()
    first_is_path = "/" in first or "\\" in first
    last_is_path = "/" in last or "\\" in last
    first_has_non_alpha = any(not ch.isalpha() for ch in first)
    last_has_non_alpha = any(not ch.isalpha() for ch in last)
    if first_is_path:
        before = r"(?:^|[^\w/.-])(?:\.{0,2}/)?$"
    elif first_has_non_alpha:
        before = r"(?:^|[^\w.-])$"
    else:
        before = r"(?:^|[^\w])$"
    if last_is_path:
        after = r"[\w/\\-]|\.\w"
    elif last_has_non_alpha:
        after = r"[\w-]|\.\w"
    else:
        after = r"\w"
    start = folded.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        if not (
            check_start and re.search(before, folded[max(0, start - 4) : start]) is None
        ) and not (check_end and re.match(after, folded[end : end + 2])):
            return True
        start = folded.find(phrase, start + 1)
    return False


def query_identifiers(value: str) -> list[str]:
    """Return the whole identifiers of a text, in the spelling of the text.

    A part of a longer identifier does not count, so EX-12-3 does not give
    EX-12. A path keeps its full form.
    """
    found: dict[str, None] = {}
    for match in IDENTIFIER_RE.finditer(value):
        identifier = match.group(0).strip()
        if "/" in identifier or "\\" in identifier or identifier_pattern(
            identifier
        ).match(value, match.start()):
            found[identifier] = None
    return list(found)


def normalized_text(value: str) -> str:
    """Return the text without differences in white space and letter case."""
    return " ".join(value.split()).casefold()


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
ALLOWED_STATUS_LIST = ", ".join(sorted(CANONICAL_STATUSES))


def normalize_status_checked(value: Any) -> tuple[str, bool]:
    """Normalize a status value and report whether it was recognized.

    Recognizes canonical statuses and known synonyms regardless of letter case
    or ``-`` vs ``_`` separators. An unknown non-empty status maps to
    ``needs-review`` with ``known=False`` so external typos are never silently
    treated as active.
    """
    raw = str(value or "").strip().casefold()
    if not raw:
        return "active", True
    dashed = re.sub(r"[\s_]+", "-", raw)
    underscored = dashed.replace("-", "_")
    for candidate in (raw, dashed, underscored):
        if candidate in _ARCHIVED_STATUSES:
            return "archived", True
        if candidate in _SUPERSEDED_STATUSES:
            return "superseded", True
        if candidate in _NEEDS_REVIEW_STATUSES:
            return "needs-review", True
        if candidate in _ACTIVE_STATUSES:
            return "active", True
    return "needs-review", False


def is_allowed_write_status(value: Any) -> bool:
    """Return True when ``value`` is valid on a tool write."""
    raw = str(value or "").strip()
    return bool(raw) and normalize_status_checked(raw)[1]


def _normalize_status(value: Any) -> str:
    return normalize_status_checked(value)[0]


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def load_yaml_frontmatter(header: str) -> Any:
    """Parse YAML frontmatter with the fast C loader.

    Tabs, backslashes and errors go to SafeLoader. The C loader still accepts a few
    headers that SafeLoader rejects.
    """
    if _YAML_C_LOADER is None or "\t" in header or "\\" in header:
        return yaml.safe_load(header)
    try:
        return yaml.load(header, Loader=_YAML_C_LOADER)
    except (yaml.YAMLError, UnicodeEncodeError):
        return yaml.safe_load(header)


def _frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    header, body = split_frontmatter(raw)
    if header is None:
        return {}, raw
    try:
        metadata = load_yaml_frontmatter(header)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML frontmatter: {exc}") from exc
    if metadata is None:
        return {}, body
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Invalid YAML frontmatter: expected a mapping, got {type(metadata).__name__}"
        )
    return metadata, body


def note_title(metadata: dict[str, Any], body: str, path: Path) -> str:
    h1 = re.search(r"^#\s+(.+?)\s*$", body, re.MULTILINE)
    return str(metadata.get("title") or (h1.group(1) if h1 else path.stem)).strip()


def read_note_header(path: Path) -> tuple[str, str, list[str], str] | None:
    """Read ``(memory_id, title, aliases, status)`` from a Markdown file."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
        metadata, body = _frontmatter(raw)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return (
        str(metadata.get("memory_id") or ""),
        note_title(metadata, body, path),
        [a.strip() for a in _as_strings(metadata.get("aliases")) if a.strip()],
        _normalize_status(metadata.get("status")),
    )


def parse_document(path: Path, root: Path, source_id: str = "core") -> MemoryDocument:
    raw = path.read_text(encoding="utf-8-sig")
    metadata, body = _frontmatter(raw)
    # `body` is a suffix of `raw`. Count the file lines before it so slice
    # spans can report real 1-based file line numbers.
    body_prefix = raw[: len(raw) - len(body)]
    body_line_offset = len(split_lines(body_prefix))
    if body_prefix and not body_prefix.endswith(("\n", "\r")):
        body_line_offset -= 1
    relative = path.relative_to(root).as_posix()
    source_path = f"{source_id}/{relative}"
    title = note_title(metadata, body, path)
    primary = metadata.get("primary_scope") or {}
    if not isinstance(primary, dict):
        primary = {}
    related = related_values(metadata.get("related"))
    scope_kind = str(metadata.get("scope_kind") or primary.get("kind") or "reference")
    scope_id = str(metadata.get("scope_id") or primary.get("id") or "")
    # Only the fields that declare identifiers describe the whole note.
    # Values in supersedes, aliases, repos, or provenance are not identifiers
    # of this note's content. A value with spaces, as in "PR 42", is one
    # identifier.
    primary_id = str(primary.get("id") or "").strip()
    ticket_primary_id = primary_id if scope_kind.casefold() == "ticket" else ""
    declared_identifiers = [
        value
        for item in (*_as_strings(metadata.get("identifiers")), ticket_primary_id)
        for value in (item.strip(), *query_identifiers(item))
        if value
    ]
    raw_status = metadata.get("status")
    status, status_known = normalize_status_checked(raw_status)
    status_warnings: list[str] = []
    if not status_known:
        status_warnings.append(
            f"Unknown status {str(raw_status).strip()!r} in frontmatter; indexed as 'needs-review'."
        )
    if status in {"archived", "superseded"}:
        eligible_body = body
    else:
        from .slices import active_sections

        eligible_body, _ = active_sections(body)
    identifiers = [
        value
        for value in (
            *declared_identifiers,
            *query_identifiers(title),
            *query_identifiers(eligible_body),
            ticket_primary_id,
        )
        if value
    ]
    projects = [
        item
        for item in (
            *_as_strings(metadata.get("projects")),
            *_as_strings(metadata.get("related_projects")),
        )
        if item.strip()
    ]
    repos = [
        item
        for item in (
            *_as_strings(metadata.get("repos")),
            *_as_strings(metadata.get("related_repos")),
        )
        if item.strip()
    ]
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
        status=status,
        root_scope=str(metadata.get("domain") or metadata.get("root_scope") or "general"),
        schema_version=int(metadata.get("schema_version") or 1),
        record_type=str(metadata.get("record_type") or metadata.get("type") or "note"),
        collection=str(metadata.get("collection") or ""),
        scope_kind=scope_kind,
        scope_id=scope_id,
        created=str(metadata.get("created") or ""),
        updated=str(metadata.get("updated") or ""),
        review_after=str(metadata.get("review_after") or ""),
        related=related,
        aliases=_as_strings(metadata.get("aliases")),
        identifiers=list(dict.fromkeys(identifiers)),
        projects=list(dict.fromkeys(projects)),
        repos=list(dict.fromkeys(repos)),
        tools=_as_strings(metadata.get("related_tools")),
        content_hash=content_hash(raw),
        mtime_ns=path.stat().st_mtime_ns,
        supersedes=supersedes,
        superseded_by=superseded_by,
        body_line_offset=body_line_offset,
        declared_identifiers=list(dict.fromkeys(declared_identifiers)),
        status_warnings=status_warnings,
    )


FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
# Matches fences at top level (0-3 leading spaces) or nested inside list items.
_LIST_FENCE_RE = re.compile(r"^[ \t]{0,3}(?:(?:[-+*]|\d+[.)])[ \t]+)+(?:[ \t]*)(`{3,}|~{3,})(.*)$")
_INDENT_IN_LIST_FENCE_RE = re.compile(r"^[ \t]+(`{3,}|~{3,})(.*)$")
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-+*]|\d+[.)])[ \t]+")
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*$")
_H2_HEADING_RE = re.compile(r"^##\s+")


def iter_fence_lines(
    lines: list[str],
    *,
    state: list[str | None] | None = None,
):
    """Yield ``(line, in_fence)`` for each line, tracking fenced code blocks.

    Top-level fences allow 0-3 leading spaces. Inside a list item, indented
    fences are recognized and end on any non-blank line dedented past the item.
    When ``state`` is given, ``state[:] = [unclosed_marker]`` is set on exit.
    """
    in_fence_char: str | None = None
    in_fence_len = 0
    list_content_col: int | None = None
    fence_list_col: int | None = None
    next_close: list[tuple[int, int]] = []
    next_tildes = next_ticks = 0
    for line in reversed(lines):
        if _H2_HEADING_RE.match(line):
            next_ticks = next_tildes = 0
        elif (cm := _CLOSE_FENCE_RE.match(line)) is not None:
            marker = cm.group(1)
            if marker[0] == "`":
                next_ticks = max(next_ticks, len(marker))
            else:
                next_tildes = max(next_tildes, len(marker))
        next_close.append((next_ticks, next_tildes))
    next_close.reverse()
    for idx, line in enumerate(lines):
        stripped = line.lstrip(" \t")
        indent = len(line[: len(line) - len(stripped)].expandtabs(4))
        if in_fence_char is not None and fence_list_col is not None and stripped and indent < fence_list_col:
            # End an open list fence on dedent only when no matching closing
            # fence follows before the next `## ` heading or end of text.
            max_close = next_close[idx][0 if in_fence_char == "`" else 1]
            if max_close < in_fence_len:
                in_fence_char = fence_list_col = None
                in_fence_len = 0
        if in_fence_char is None:
            if not stripped:
                yield line, False
                continue
            if (list_item := _LIST_ITEM_RE.match(line)) is not None:
                list_content_col = len(line[: list_item.end()].expandtabs(4))
            elif list_content_col is not None and indent < list_content_col:
                list_content_col = None
            in_item = list_content_col is not None and indent >= list_content_col
            match = (
                _LIST_FENCE_RE.match(line)
                or FENCE_RE.match(line)
                or (_INDENT_IN_LIST_FENCE_RE.match(line) if in_item else None)
            )
            if match is not None:
                marker, trailing = match.group(1), match.group(2)
                if not (marker[0] == "`" and "`" in trailing):
                    in_fence_char = marker[0]
                    in_fence_len = len(marker)
                    fence_list_col = list_content_col if (in_item or _LIST_FENCE_RE.match(line)) else None
                    yield line, True
                    continue
            yield line, False
        else:
            match = (
                FENCE_RE.match(line)
                or (_INDENT_IN_LIST_FENCE_RE.match(line) if fence_list_col is not None else None)
            )
            if match is not None:
                marker, trailing = match.group(1), match.group(2)
                if marker[0] == in_fence_char and len(marker) >= in_fence_len and trailing.strip() == "":
                    in_fence_char = fence_list_col = None
                    in_fence_len = 0
            yield line, True
    if state is not None:
        state[:] = [(in_fence_char * in_fence_len) if in_fence_char is not None else None]


def unclosed_fence_marker(text: str) -> str | None:
    """Return the opening fence marker if ``text`` ends inside an unclosed fence."""
    state: list[str | None] = [None]
    for _ in iter_fence_lines(plain_lines(text), state=state):
        pass
    return state[0]


def deduplicate_leading_heading(text: str) -> str:
    """Collapse accidental duplicate leading Markdown heading lines."""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("#") and lines[0].strip() == lines[1].strip():
        return "\n".join([lines[0], *lines[2:]])
    return text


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


def _split_long_block(
    value: str,
    *,
    max_chars: int = MAX_CHUNK_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    if len(value) <= max_chars:
        stripped = value.strip()
        return [stripped] if stripped else []
    overlap = min(max(0, overlap_chars), max_chars // 4)
    parts: list[str] = []
    start = 0
    length = len(value)
    while start < length:
        if length - start <= max_chars:
            piece = value[start:].strip()
            if piece:
                parts.append(piece)
            break
        end_limit = start + max_chars
        minimum = start + max_chars // 2
        cut = value.rfind("\n", minimum, end_limit)
        if cut < minimum:
            cut = value.rfind(" ", minimum, end_limit)
        if cut < minimum:
            cut = end_limit
        piece = value[start:cut].strip()
        if piece:
            parts.append(piece)
        next_start = max(start + 1, cut - overlap)
        if next_start < cut:
            newline = value.find("\n", next_start, cut)
            space = value.find(" ", next_start, cut)
            if newline != -1 and newline + 1 < cut:
                next_start = newline + 1
            elif space != -1 and space + 1 < cut:
                next_start = space + 1
        while next_start < length and value[next_start] in " \t\r\n":
            next_start += 1
        if next_start <= start:
            next_start = cut
        start = next_start
    return parts


def _strip_slice_comments(text: str, comment_re: re.Pattern[str]) -> str:
    """Remove Obsidian-hidden `%% slice: ... %%` lines outside fenced code blocks."""
    kept: list[str] = []
    for line, in_fence in iter_fence_lines(plain_lines(text)):
        if not in_fence and comment_re.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def chunk_document(document: MemoryDocument, provider) -> list[MemoryChunk]:
    """`provider` satisfies embedding.EmbeddingProvider (duck-typed to avoid
    an import cycle: embedding.py imports semantic_vector from this module).

    Aligns chunks directly with `parse_markdown_slices` so distinct H2/H3
    sections are never coalesced across slice boundaries and slice metadata
    comments never leak into FTS, vectors, or snippets.
    """
    from .slices import (
        SLICE_COMMENT_RE,
        parse_markdown_slices,
        preface_slice,
    )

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
    preface = preface_slice(
        document.body, doc_slices, status=document.status, line_offset=line_offset
    )
    if preface:
        for piece in _split_long_block(preface.body, max_chars=TARGET_CHUNK_CHARS):
            contextual = "\n".join(part for part in (document.title, piece) if part)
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
                    slice_id=preface.slice_id,
                    slice_kind=preface.kind,
                    slice_status=preface.status,
                    slice_sha256=preface.slice_sha256,
                    line_start=preface.line_start,
                    line_end=preface.line_end,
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
                    slice_updated=doc_slice.updated or "",
                )
            )
            ordinal += 1
    return chunks


def cosine_sparse(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())
