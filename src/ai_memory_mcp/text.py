from __future__ import annotations

import functools
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml

from .frontmatter import split_frontmatter
from .masking import SECRET_KEY_TERMS
from .masking import mask_secrets_in_text as mask_secrets_in_text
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


_IDENTIFIER_EDGE_RE = re.compile(r"[^A-Za-z\u2019'-]")


def phrase_in(phrase: str, folded: str) -> bool:
    """Return True when a case-folded text holds a case-folded phrase.

    A first or last word of the phrase with a digit, "_", "/", or another
    character that is not a letter can be an identifier. Such a word must be
    whole at the matched position. Thus "release v2.3" does not match
    "release v2.30; cancel v2.3", and "pr 42" does not match "pr 420".
    """
    words = phrase.split()
    if not words:
        return False
    first, last = words[0], words[-1]
    check_start = first[0].isalnum() and _IDENTIFIER_EDGE_RE.search(first) is not None
    check_end = last[-1].isalnum() and _IDENTIFIER_EDGE_RE.search(last) is not None
    before = (
        r"(?:^|[^\w/.-])(?:\.{0,2}/)?$" if "/" in first or "\\" in first else r"(?:^|[^\w.-])$"
    )
    after = r"[\w/\\-]|\.\w" if "/" in last or "\\" in last else r"[\w-]|\.\w"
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
    # Only the fields that declare identifiers describe the whole note.
    # Values in supersedes, aliases, repos, or provenance are not identifiers
    # of this note's content. A value with spaces, as in "PR 42", is one
    # identifier.
    primary_id = str(primary.get("id") or "").strip()
    declared_identifiers = [
        value
        for item in (*_as_strings(metadata.get("identifiers")), primary_id)
        for value in (item.strip(), *query_identifiers(item))
        if value
    ]
    identifiers = [value for value in (*query_identifiers(raw), primary_id) if value]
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

_SECRET_QUERY_WORD_RE = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*(?:'s\b)?|[?!;\r\n]|[.:,](?=\s|$)")
# Each key of SECRET_KEY_TERMS without separators, such as "apikey".
_SECRET_KEY_WORDS = frozenset(
    "".join(words) + ending for words in SECRET_KEY_TERMS for ending in ("", "s")
)
_SECRET_REQUEST_RE = re.compile(
    rf"""(?x)
    (?:please\ )?
    (?:
        what(?:'s|\ is|\ are)\ (?:(?:the|my|our|your)\ |(?=\S+'s\ ))
        | (?:show|give|tell|send|get)(?:\ me|\ us)?\ (?:(?:the|my|our|your)\ )?
    )
    (?:(?!(?:{"|".join(sorted(FTS_STOPWORDS))}|<key>)\ )\S+\ ){{0,4}}
    <key>(?:\ values?)?(?:\ please)?(?:\ for\ .+)?
    """
)
_ANSWER_QUESTION_WORDS = frozenset({"how", "why", "when", "who", "whom", "whose"})


def _secret_query_words(query: str) -> list[str]:
    """Return the words of a query in lower case, with ``<key>`` for a key.

    A key is a key of ``SECRET_KEY_TERMS`` as separate words (API key), as
    one word in any spelling (api_key, APIKEY), or at the end of a name with
    "_" (DEPLOY_TOKEN). A name with "-", such as deployment-credential, can
    be an identifier, so it stays a word.
    """
    words: list[str] = []
    for word in _SECRET_QUERY_WORD_RE.findall(query.casefold().replace("\u2019", "'")):
        parts = re.split(r"[_-]", word)
        joined = "".join(parts)
        if (
            joined in _SECRET_KEY_WORDS
            or ("_" in word and {parts[-1], "".join(parts[-2:])} & _SECRET_KEY_WORDS)
        ):
            words.append("<key>")
        elif words and words[-1] + word in _SECRET_KEY_WORDS:
            words[-1] = "<key>"
        else:
            words.append(word)
    return words


def is_secret_request(query: str) -> bool:
    """Return True when a query clearly asks for a secret value.

    This is a small grammar for obvious requests: "what is" with a definite
    word, or "show", "give", "tell", "send", or "get", and then a secret key,
    as in "What is the production database password?" and "show APIKey". It
    does not try to know each form. ``redaction_hides_answer`` finds the
    other requests from the returned evidence.
    """
    if query.strip().casefold().startswith("artifact://"):
        return False
    clauses = re.split(r" ?[?!;\r\n.:,] ?", " ".join(_secret_query_words(query)))
    return any(_SECRET_REQUEST_RE.fullmatch(clause.strip()) for clause in clauses)


def redaction_hides_answer(query: str, masked_text: str) -> bool:
    """Return True when the query names a secret key and masking hid its answer.

    ``masked_text`` is returned evidence that masking changed. A query with
    "how", "why", "when", or "who" does not ask for the value itself, so the
    other text can answer it. Masking then hides the answer only when a
    redacted line holds more words of the query than each other line.
    """
    if query.strip().casefold().startswith("artifact://"):
        return False
    words = _secret_query_words(query)
    if "<key>" not in words:
        return False
    if not _ANSWER_QUESTION_WORDS & set(words):
        return True
    terms = set(words) - FTS_STOPWORDS - _ANSWER_QUESTION_WORDS
    best = {True: 0, False: 0}
    for line in masked_text.splitlines():
        readable = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", line)
        redacted = readable != line
        held = len(terms & set(_secret_query_words(readable)))
        best[redacted] = max(best[redacted], held)
    return best[True] > best[False]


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
    from .slices import (
        PREFACE_SLICE_ANCHOR,
        SLICE_COMMENT_RE,
        own_preface,
        parse_markdown_slices,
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
    if doc_slices and doc_slices[0].line_start > line_offset + 1:
        preface_clean = own_preface(document.body, doc_slices, line_offset=line_offset)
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
