from __future__ import annotations

import functools
import hashlib
import heapq
import json
import math
import os
import re
import sqlite3
import struct
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

from .audit import append_event, file_lock
from .ann import (
    ANN_BACKEND,
    available as ann_available,
    quantized_shortlist,
    quantized_vector,
)
from .artifacts.schema import ClosingSQLiteConnection
from . import constants
from .config import Settings, hidden_file_ids, is_path_hidden
from .embedding import fingerprint, resolve_provider
from .models import MemoryChunk, MemoryDocument, ScopeFilter
from .slices import parse_markdown_slices
from .text import (
    chunk_document,
    cosine_sparse,
    index_subtokens,
    parse_document,
    query_identifiers,
)

# Version 10 adds generic collection and record metadata.
# Version 11 re-parses every note after the frontmatter and link parser fixes.
# Version 12 adds supersedes/superseded_by metadata and canonical status normalization.
# Version 13 adds slice metadata columns to chunks and composite PK (memory_id, slice_id) on slices.
# Incremental sync reuses unchanged notes, so only a new version rebuilds them.
# Version 14 rebuilds slices with unique ids, file line spans, H2/H3 boundaries,
# and frontmatter identifiers restored to the lexical index.
# Version 15 broadcasts only declared frontmatter identifiers to every chunk,
# stores the indexed identifiers of each chunk for the reranker, and indexes
# the parts of compound tokens such as snake_case keys.
# Version 17 stores whole identifiers only, keeps each declared identifier on
# every chunk, separates the identifiers of superseded and archived sections
# (INELIGIBLE_IDENTIFIER_PRIORITY), and omits a copied claim (own_preface).
# Version 18 records file_size and ctime_ns alongside mtime_ns on documents so
# edits with preserved mtime_ns are detected without reading unchanged notes.
# Version 19 indexes UPPER_SNAKE_CASE error-code identifiers alongside tickets.
# Version 20 re-indexes unknown statuses as needs-review and uses list-aware fence rules.
SCHEMA_VERSION = 21
# The identity priorities of a title, and of a file name or an alias.
NAME_PRIORITIES = (2, 3)
# The identity priority of an identifier that the frontmatter declares or an
# active section holds. Lower values are the memory ID, the path, the title,
# the file name, and the aliases.
IDENTIFIER_ALIAS_PRIORITY = 4
# An identifier that only a superseded or archived section, or another
# frontmatter field, holds. A recall of active notes does not use it.
INELIGIBLE_IDENTIFIER_PRIORITY = 5
_VECTOR_ITEM = struct.Struct("<He")
_REPOSITORY_SCOPE_KINDS = frozenset({"repo", "repository"})
INELIGIBLE_DIRS = frozenset({".trash"})


def is_generated_briefing(document: MemoryDocument | PrimaryNote) -> bool:
    """Return True for a briefing that this server wrote.

    A briefing repeats other notes, so it is never evidence. A note that a
    person wrote at the same path is a normal note.
    """
    relative = document.path.partition("/")[2].casefold()
    return (relative == "memory.md" or relative.startswith("briefings/")) and (
        document.memory_id == "mem-briefing-global"
        or document.memory_id.startswith("mem-briefing-scope-")
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        connection = sqlite3.connect(
            f"file:{path.as_posix()}?mode=ro",
            uri=True,
            factory=ClosingSQLiteConnection,
        )
    else:
        connection = sqlite3.connect(path, factory=ClosingSQLiteConnection)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            memory_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            status TEXT NOT NULL,
            root_scope TEXT NOT NULL,
            memory_schema_version INTEGER NOT NULL,
            record_type TEXT NOT NULL,
            collection TEXT NOT NULL,
            scope_kind TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            created TEXT NOT NULL DEFAULT '',
            updated TEXT NOT NULL,
            review_after TEXT NOT NULL,
            related_json TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            identifiers_json TEXT NOT NULL,
            projects_json TEXT NOT NULL,
            repos_json TEXT NOT NULL,
            tools_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            ctime_ns INTEGER NOT NULL,
            artifact_references_json TEXT NOT NULL,
            supersedes_json TEXT NOT NULL DEFAULT '[]',
            superseded_by TEXT NOT NULL DEFAULT '',
            status_warning TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL REFERENCES documents(memory_id) ON DELETE CASCADE,
            source_id TEXT NOT NULL,
            path TEXT NOT NULL,
            title TEXT NOT NULL,
            heading TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector_blob BLOB NOT NULL,
            ann_vector BLOB NOT NULL,
            slice_id TEXT NOT NULL DEFAULT '',
            slice_kind TEXT NOT NULL DEFAULT 'fact',
            slice_status TEXT NOT NULL DEFAULT 'active',
            slice_sha256 TEXT NOT NULL DEFAULT '',
            line_start INTEGER NOT NULL DEFAULT 0,
            line_end INTEGER NOT NULL DEFAULT 0,
            identifiers TEXT NOT NULL DEFAULT '',
            slice_updated TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_memory ON chunks(memory_id, ordinal);
        CREATE TABLE IF NOT EXISTS slices (
            slice_id TEXT NOT NULL,
            memory_id TEXT NOT NULL REFERENCES documents(memory_id) ON DELETE CASCADE,
            heading TEXT NOT NULL,
            heading_path TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'fact',
            status TEXT NOT NULL DEFAULT 'active',
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            slice_sha256 TEXT NOT NULL,
            identifiers TEXT NOT NULL DEFAULT '',
            superseded_by TEXT NOT NULL DEFAULT '',
            slice_updated TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (memory_id, slice_id)
        );
        CREATE INDEX IF NOT EXISTS idx_slices_memory ON slices(memory_id, line_start);
        CREATE INDEX IF NOT EXISTS idx_documents_scope
            ON documents(source_id, root_scope, status, scope_kind, scope_id);
        CREATE INDEX IF NOT EXISTS idx_documents_collection
            ON documents(source_id, collection, record_type, status);
        CREATE TABLE IF NOT EXISTS document_identity_aliases (
            identity TEXT COLLATE NOCASE NOT NULL,
            memory_id TEXT NOT NULL REFERENCES documents(memory_id) ON DELETE CASCADE,
            priority INTEGER NOT NULL,
            PRIMARY KEY(identity, memory_id)
        );
        CREATE INDEX IF NOT EXISTS idx_document_identity_memory
            ON document_identity_aliases(memory_id);
        CREATE TABLE IF NOT EXISTS document_scope_aliases (
            kind TEXT NOT NULL,
            alias TEXT COLLATE NOCASE NOT NULL,
            memory_id TEXT NOT NULL REFERENCES documents(memory_id) ON DELETE CASCADE,
            PRIMARY KEY(kind, alias, memory_id)
        );
        CREATE INDEX IF NOT EXISTS idx_document_scope_alias_memory
            ON document_scope_aliases(memory_id, kind);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            title,
            heading,
            text,
            identifiers,
            tokenize='unicode61 remove_diacritics 2 tokenchars ''_-:/#+'''
        );
        """
    )


def _normalized_alias(value: str) -> str:
    return value.strip().replace("\\", "/").strip("/").casefold()


def _repository_aliases(value: str) -> set[str]:
    normalized = _normalized_alias(value)
    if not normalized:
        return set()
    aliases = {normalized}
    repository = normalized
    if ":" in repository:
        provider, candidate = repository.split(":", 1)
        if "/" in candidate:
            repository = candidate.strip("/")
            aliases.add(repository)
            aliases.add(f"{provider}--{repository.replace('/', '--')}")
    parts = [part for part in repository.split("--") if part] if "--" in repository else []
    if len(parts) >= 2:
        aliases.add("/".join(parts[1:]))
        aliases.add(parts[-1])
    if "/" in repository:
        aliases.add(repository.rsplit("/", 1)[-1])
    return aliases


def _path_scope_aliases(path: str) -> dict[str, set[str]]:
    parts = path.replace("\\", "/").split("/")
    aliases: dict[str, set[str]] = {
        "repository": set(),
        "project": set(),
        "ticket": set(),
        "collection": set(),
        "record_type": set(),
        "scope_kind": set(),
        "scope_id": set(),
    }
    markers = {
        "repos": "repository",
        "projects": "project",
        "tickets": "ticket",
    }
    for index, part in enumerate(parts[:-1]):
        kind = markers.get(part.casefold())
        if kind:
            value = _normalized_alias(parts[index + 1])
            if value:
                aliases[kind].add(value)
    return aliases


def document_scope_aliases(document: MemoryDocument) -> dict[str, set[str]]:
    """Compute canonical scope aliases for a parsed document.

    Explicit header metadata takes precedence over folder-path aliases for each
    scope kind (project, repository, ticket). Folder-path aliases apply only as
    a fallback when the note header declares nothing for that scope kind.
    """
    path_aliases = _path_scope_aliases(document.path)
    aliases: dict[str, set[str]] = {
        "repository": set(),
        "project": set(),
        "ticket": set(),
        "collection": set(),
        "record_type": set(),
        "scope_kind": set(),
        "scope_id": set(),
    }
    scope_kind = document.scope_kind.casefold()
    if scope_kind in _REPOSITORY_SCOPE_KINDS:
        aliases["repository"].update(_repository_aliases(document.scope_id))
    elif scope_kind in aliases and document.scope_id:
        aliases[scope_kind].add(_normalized_alias(document.scope_id))
    if document.collection:
        aliases["collection"].add(_normalized_alias(document.collection))
    if document.record_type:
        aliases["record_type"].add(_normalized_alias(document.record_type))
    if document.scope_kind:
        aliases["scope_kind"].add(_normalized_alias(document.scope_kind))
    if document.scope_id:
        aliases["scope_id"].add(_normalized_alias(document.scope_id))
    for value in document.repos:
        aliases["repository"].update(_repository_aliases(value))
    for value in document.projects:
        if alias := _normalized_alias(value):
            aliases["project"].add(alias)
    # Explicit ticket metadata (scope_kind=ticket or frontmatter identifiers)
    # wins over folder path; active-section body identifiers still contribute
    # ticket aliases without suppressing a Tickets/<id>/ folder fallback when
    # the header declares no ticket.
    explicit_tickets: set[str] = set()
    if scope_kind == "ticket" and document.scope_id:
        if alias := _normalized_alias(document.scope_id):
            explicit_tickets.add(alias)
    for value in document.declared_identifiers:
        if alias := _normalized_alias(value):
            explicit_tickets.add(alias)
    aliases["ticket"].update(explicit_tickets)
    for value in document.identifiers:
        if alias := _normalized_alias(value):
            aliases["ticket"].add(alias)
    if not explicit_tickets:
        aliases["ticket"].update(path_aliases["ticket"])
    for kind in ("project", "repository"):
        if not aliases[kind]:
            if kind == "repository":
                for value in path_aliases[kind]:
                    aliases[kind].update(_repository_aliases(value))
            else:
                aliases[kind].update(path_aliases[kind])
    return aliases


def _scope_alias_rows(document: MemoryDocument) -> list[tuple[str, str, str]]:
    aliases = document_scope_aliases(document)
    return [
        (kind, alias, document.memory_id)
        for kind, values in aliases.items()
        for alias in sorted(values)
    ]


def _identity_alias_rows(
    document: MemoryDocument, eligible_identifiers: set[str]
) -> list[tuple[str, str, int]]:
    """Return the identities of a note.

    ``eligible_identifiers`` holds the case-folded identifiers that can
    select the note in a recall of active notes.
    """
    relative_path = document.path.split("/", 1)[-1]
    candidates = (
        (document.memory_id, 0),
        (document.path, 1),
        (relative_path, 1),
        (document.title, 2),
        (Path(document.path).stem, 3),
        *((alias, 3) for alias in document.aliases),
        *(
            (
                identifier,
                IDENTIFIER_ALIAS_PRIORITY
                if identifier.casefold() in eligible_identifiers
                else INELIGIBLE_IDENTIFIER_PRIORITY,
            )
            for identifier in (
                *document.identifiers,
                *document.declared_identifiers,
                *query_identifiers(document.body),
            )
        ),
    )
    priorities: dict[str, int] = {}
    for value, priority in candidates:
        identity = _normalized_alias(value)
        if identity:
            priorities[identity] = min(priority, priorities.get(identity, priority))
    return [
        (identity, document.memory_id, priority)
        for identity, priority in priorities.items()
    ]


_FileFacts = tuple[int, int, int]


def _facts(stat_result: os.stat_result) -> _FileFacts:
    return (stat_result.st_mtime_ns, stat_result.st_size, stat_result.st_ctime_ns)


def _source_label(location: Path | str, source_id: str | None) -> str:
    return f"source {source_id} at {location}" if source_id else str(location)


def _scan_error(target: Path, exc: OSError, *, source_id: str | None = None) -> OSError:
    """Build an OSError that names the unreadable folder or source."""
    message = (
        f"The scanner cannot read {_source_label(target, source_id)}: "
        f"{exc.strerror or str(exc) or type(exc).__name__}. "
        "Correct folder permissions or availability. Then run sync again."
    )
    try:
        return type(exc)(exc.errno, message) if exc.errno is not None else type(exc)(message)
    except TypeError:
        return OSError(message)


def _walk_markdown_source(
    root: Path,
    *,
    source_id: str | None = None,
    strict: bool = True,
    hidden_paths: tuple[Path, ...] = (),
) -> Iterator[tuple[str, _FileFacts]]:
    """Yield `(entry_path, file_facts)` for eligible notes in one source (never symlinks)."""
    if not root.is_dir():
        if not strict:
            return
        raise FileNotFoundError(
            f"The scanner cannot find {_source_label(root, source_id)}. "
            "Restore the folder. Then run sync again."
        )
    hidden_ids = hidden_file_ids(hidden_paths) if hidden_paths else frozenset()
    if hidden_paths and is_path_hidden(root, hidden_paths):
        return
    root_str = os.fspath(root)
    is_nt = os.name == "nt"
    stack: list[str] = [root_str]
    while stack:
        current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as iterator:
                entries = list(iterator)
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) and current_dir != root_str:
                continue  # A subfolder removed mid-scan is a normal removal.
            if strict:
                raise _scan_error(Path(current_dir), exc, source_id=source_id) from exc
            continue
        for entry in entries:
            name = entry.name
            if name[0] == ".":
                continue
            try:
                if entry.is_symlink():
                    continue
                if hidden_ids:
                    st = entry.stat(follow_symlinks=False)
                    if is_nt or (st.st_dev == 0 and st.st_ino == 0):
                        st = os.stat(entry.path, follow_symlinks=False)
                    if (st.st_dev, st.st_ino) in hidden_ids:
                        continue
                if entry.is_dir(follow_symlinks=False):
                    if name.casefold() not in INELIGIBLE_DIRS:
                        stack.append(entry.path)
                    continue
                if not name.casefold().endswith(".md") or not entry.is_file(follow_symlinks=False):
                    continue
                if not hidden_ids:
                    st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                if strict and not isinstance(exc, FileNotFoundError):
                    raise _scan_error(Path(entry.path), exc, source_id=source_id) from exc
                continue
            yield entry.path, (st.st_mtime_ns, st.st_size, st.st_ctime_ns)


def _scan_markdown_source(
    root: Path,
    *,
    source_id: str | None = None,
    strict: bool = True,
    hidden_paths: tuple[Path, ...] = (),
) -> list[tuple[Path, _FileFacts]]:
    """Return eligible notes and file facts for one source (never symlinks)."""
    items = [
        (Path(entry_path), facts)
        for entry_path, facts in _walk_markdown_source(
            root, source_id=source_id, strict=strict, hidden_paths=hidden_paths
        )
    ]
    items.sort(key=lambda item: item[0].as_posix().casefold())
    return items


def _eligible_markdown(
    root: Path,
    *,
    strict: bool = False,
    hidden_paths: tuple[Path, ...] = (),
) -> list[Path]:
    """Return the notes of one source. A symbolic link is never a note, because
    its target can be a hidden file or a file outside the source."""
    return [
        path
        for path, _facts in _scan_markdown_source(
            root, strict=strict, hidden_paths=hidden_paths
        )
    ]


def _row_facts(row: sqlite3.Row) -> _FileFacts:
    return (int(row["mtime_ns"]), int(row["file_size"]), int(row["ctime_ns"]))


def _parse_error_records(connection: sqlite3.Connection) -> list[dict[str, object]]:
    """Read the files that have no document from snapshot metadata.

    A record without an ``error`` is a generated briefing.
    """
    row = connection.execute(
        "SELECT value FROM metadata WHERE key = 'parse_errors_json'"
    ).fetchone()
    if not row or not row["value"]:
        return []
    try:
        data = json.loads(str(row["value"]))
    except (TypeError, ValueError):
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def _indexed_file_facts(connection: sqlite3.Connection) -> dict[str, _FileFacts]:
    facts = {
        str(row["path"]): _row_facts(row)
        for row in connection.execute(
            "SELECT path, mtime_ns, file_size, ctime_ns FROM documents"
        )
    }
    for item in _parse_error_records(connection):
        source_path = item.get("source_path")
        if (
            isinstance(source_path, str)
            and source_path
            and all(k in item for k in ("mtime_ns", "file_size", "ctime_ns"))
        ):
            facts[source_path] = (
                int(item["mtime_ns"]),
                int(item["file_size"]),
                int(item["ctime_ns"]),
            )
    return facts


def _insert_document(
    connection: sqlite3.Connection,
    document: MemoryDocument,
    chunks: list[MemoryChunk],
    *,
    semantic_dimensions: int,
    file_facts: _FileFacts,
) -> None:
    values = asdict(document)
    mtime_ns, file_size, ctime_ns = file_facts
    parsed_slices = parse_markdown_slices(
        document.memory_id,
        document.title,
        document.body,
        default_status=document.status,
        line_offset=document.body_line_offset,
    )
    doc_warnings = [
        *document.status_warnings,
        *(s.status_warning for s in parsed_slices if s.status_warning),
    ]
    connection.execute(
        """
        INSERT INTO documents (
            memory_id, source_id, path, title, body, status, root_scope,
            memory_schema_version, record_type, collection, scope_kind,
            scope_id, created, updated, review_after, related_json, aliases_json,
            identifiers_json, projects_json, repos_json, tools_json,
            content_hash, mtime_ns, file_size, ctime_ns,
            artifact_references_json, supersedes_json, superseded_by,
            status_warning
        ) VALUES (
            :memory_id, :source_id, :path, :title, :body, :status, :root_scope,
            :schema_version, :record_type, :collection, :scope_kind, :scope_id,
            :created, :updated, :review_after, :related_json, :aliases_json,
            :identifiers_json, :projects_json, :repos_json, :tools_json,
            :content_hash, :mtime_ns, :file_size, :ctime_ns,
            :artifact_references_json, :supersedes_json, :superseded_by,
            :status_warning
        )
        """,
        {
            **values,
            "mtime_ns": mtime_ns,
            "file_size": file_size,
            "ctime_ns": ctime_ns,
            "related_json": json.dumps(document.related),
            "aliases_json": json.dumps(document.aliases),
            "identifiers_json": json.dumps(document.identifiers),
            "projects_json": json.dumps(document.projects),
            "repos_json": json.dumps(document.repos),
            "tools_json": json.dumps(document.tools),
            "artifact_references_json": json.dumps(document.artifact_references),
            "supersedes_json": json.dumps(document.supersedes),
            "superseded_by": document.superseded_by,
            "status_warning": "; ".join(doc_warnings),
        },
    )
    # Compact aliases keep scoped misses off document bodies and JSON fields.
    connection.executemany(
        "INSERT INTO document_scope_aliases VALUES (?, ?, ?)",
        _scope_alias_rows(document),
    )
    for doc_slice in parsed_slices:
        connection.execute(
            "INSERT OR REPLACE INTO slices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                doc_slice.slice_id,
                doc_slice.memory_id,
                doc_slice.heading,
                doc_slice.heading_path,
                doc_slice.kind,
                doc_slice.status,
                doc_slice.line_start,
                doc_slice.line_end,
                doc_slice.slice_sha256,
                " ".join(sorted(set(doc_slice.identifiers))),
                doc_slice.superseded_by or "",
                doc_slice.updated or "",
            ),
        )
    frontmatter_identifiers = set(
        query_identifiers(
            "\n".join(
                [
                    document.memory_id,
                    document.title,
                    document.path,
                    *document.aliases,
                    *document.projects,
                    *document.repos,
                    *document.tools,
                    *document.supersedes,
                ]
            )
        )
    )
    # Frontmatter can declare identifiers that the body never repeats, such as
    # scope_id, primary_scope.id, identifiers, and related. They describe the
    # whole document, so every chunk keeps them searchable, as in schema v11.
    # Other frontmatter values name other notes or sources. Only the first
    # chunk has supersedes, aliases, and repos. Provenance is not indexed.
    # A superseded or archived section does not count as the body here, so an
    # identifier that only such a section repeats stays on the active chunks.
    body_identifiers = {
        identifier.casefold()
        for chunk in chunks
        if chunk.slice_status not in {"superseded", "archived"}
        for identifier in query_identifiers(f"{chunk.heading}\n{chunk.text}")
    }
    document_identifiers = {
        identifier
        for identifier in (
            *document.declared_identifiers,
            *query_identifiers(
                "\n".join([document.scope_id, *document.related])
            ),
        )
        if identifier and identifier.casefold() not in body_identifiers
    }
    eligible_identifiers = {
        identifier.casefold()
        for identifier in (
            *body_identifiers,
            *document_identifiers,
            *document.declared_identifiers,
            *frontmatter_identifiers,
        )
    }
    connection.executemany(
        "INSERT INTO document_identity_aliases VALUES (?, ?, ?)",
        _identity_alias_rows(document, eligible_identifiers),
    )
    for chunk in chunks:
        chunk_identifiers = set(
            query_identifiers(f"{chunk.heading}\n{chunk.text}")
        )
        chunk_identifiers.update(document_identifiers)
        if chunk.ordinal == 0:
            chunk_identifiers.update(frontmatter_identifiers)
        # One identifier on each line, because an identifier can have spaces.
        identifiers = "\n".join(sorted(chunk_identifiers))
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                chunk.memory_id,
                chunk.source_id,
                chunk.path,
                chunk.title,
                chunk.heading,
                chunk.ordinal,
                chunk.text,
                encode_vector(chunk.vector),
                quantized_vector(chunk.vector, semantic_dimensions),
                chunk.slice_id,
                chunk.slice_kind,
                chunk.slice_status,
                chunk.slice_sha256,
                chunk.line_start,
                chunk.line_end,
                identifiers,
                chunk.slice_updated,
            ),
        )
        # The parts of compound tokens follow the text, so "batch size"
        # finds posting_batch_size. The stored chunk text does not change.
        subtokens = " ".join(index_subtokens(f"{chunk.heading}\n{chunk.text}"))
        connection.execute(
            "INSERT INTO chunks_fts VALUES (?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                chunk.title,
                chunk.heading,
                f"{chunk.text}\n{subtokens}" if subtokens else chunk.text,
                identifiers,
            ),
        )


def _query_status_warnings(connection: sqlite3.Connection) -> list[dict[str, str]]:
    """Read non-empty status warnings directly from the documents table."""
    rows = connection.execute(
        "SELECT source_id, path, status_warning FROM documents WHERE status_warning != '' ORDER BY path"
    ).fetchall()
    out: list[dict[str, str]] = []
    for row in rows:
        src = str(row["source_id"])
        full = str(row["path"])
        prefix = f"{src}/"
        rel = full[len(prefix) :] if full.startswith(prefix) else full
        out.append({"source_id": src, "path": rel, "warning": str(row["status_warning"])})
    return out


def encode_vector(vector: dict[int, float]) -> bytes:
    items = sorted(vector.items())
    return struct.pack("<" + "He" * len(items), *chain.from_iterable(items))


def decode_vector(payload: bytes) -> dict[int, float]:
    if len(payload) % _VECTOR_ITEM.size:
        raise ValueError("Stored semantic vector has an invalid byte length.")
    return {
        index: value
        for index, value in _VECTOR_ITEM.iter_unpack(payload)
    }


def _remove_document(connection: sqlite3.Connection, memory_id: str) -> None:
    chunk_ids = [
        row["chunk_id"]
        for row in connection.execute(
            "SELECT chunk_id FROM chunks WHERE memory_id = ?", (memory_id,)
        )
    ]
    for chunk_id in chunk_ids:
        connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,))
    connection.execute("DELETE FROM documents WHERE memory_id = ?", (memory_id,))


def current_index_path(settings: Settings, *, any_schema: bool = False) -> Path | None:
    """Return the published Markdown index, or None.

    A build can fail or stop after it wrote a snapshot, so a snapshot that is
    not published never counts. With ``any_schema``, the index of an earlier
    release also counts. Its note IDs, paths, and metadata stay correct during
    an upgrade.
    """
    from .generation import generation_component_path

    candidates = [generation_component_path(settings, "markdown_snapshot")]
    try:
        pointer = json.loads(settings.pointer_path.read_text(encoding="utf-8"))
        candidates.append(settings.state_dir / pointer["snapshot"])
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return next(
        (
            path
            for path in candidates
            if path is not None and path.is_file() and (any_schema or index_schema_matches(path))
        ),
        None,
    )


@dataclass(slots=True)
class PrimaryNote:
    memory_id: str
    path: str
    title: str
    body: str
    status: str
    scope_id: str
    projects: list[str]
    repos: list[str]
    created: str = ""
    updated: str = ""
    content_hash: str = ""


def primary_notes(settings: Settings) -> Iterator[tuple[Path, PrimaryNote | MemoryDocument]]:
    """Yield each readable note of the primary vault, in path order.

    A note whose file facts match the index comes from its index row. A new or
    changed note is parsed from disk, so the result never waits for a sync.
    """
    root, source_id = settings.memory_root, settings.primary_source_id
    rows: dict[str, sqlite3.Row] = {}
    index_path = current_index_path(settings)
    if index_path is not None:
        try:
            with _connect(index_path, read_only=True) as connection:
                rows = {str(row["path"]): row for row in connection.execute(
                    "SELECT memory_id, path, title, body, status, scope_id, projects_json, "
                    "repos_json, created, updated, content_hash, mtime_ns, file_size, ctime_ns "
                    "FROM documents WHERE source_id = ?",
                    (source_id,),
                )}
        except (OSError, sqlite3.DatabaseError):
            rows = {}
    for path, facts in _scan_markdown_source(
        root, strict=False, hidden_paths=settings.hidden_paths
    ):
        row = rows.get(f"{source_id}/{path.relative_to(root).as_posix()}")
        if row is not None and _row_facts(row) == facts:
            try:
                projects = json.loads(row["projects_json"])
                repos = json.loads(row["repos_json"])
                if isinstance(projects, list) and isinstance(repos, list):
                    yield path, PrimaryNote(
                        *(str(row[name]) for name in ("memory_id", "path", "title", "body", "status", "scope_id")),
                        [str(item) for item in projects], [str(item) for item in repos],
                        str(row["created"]),
                        str(row["updated"]),
                        str(row["content_hash"]),
                    )
                    continue
            except (ValueError, TypeError):
                pass
        try:
            document = parse_document(path, root, source_id=source_id)
        except Exception:
            continue
        if not is_generated_briefing(document):
            yield path, document


def index_schema_matches(path: Path) -> bool:
    """Return whether a Markdown index snapshot uses the current schema."""
    return _index_metadata_value(path, "schema_version") == str(SCHEMA_VERSION)


def _index_metadata_value(path: Path, key: str) -> str | None:
    try:
        with _connect(path, read_only=True) as connection:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None
    except (OSError, sqlite3.DatabaseError):
        return None


def _build_index(
    settings: Settings,
    *,
    force: bool = False,
    publish_pointer: bool = True,
) -> dict[str, object]:
    started = time.perf_counter()
    sources = settings.memory_sources
    missing = [source for source in sources if not source.root.is_dir()]
    if missing:
        unavailable = ", ".join(
            f"{source.source_id}={source.root}" for source in missing
        )
        raise FileNotFoundError(
            f"The scanner cannot find memory source: {unavailable}. "
            "Restore the folder. Then run sync again."
        )
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(
        settings.state_dir / "index.lock",
        settings.index_lock_timeout_seconds,
    ) as lock_wait_ms:
        current = current_index_path(settings)
        provider_started = time.perf_counter()
        configured_provider = settings.embedding_provider
        previous = current_index_path(settings, any_schema=True)
        if (
            previous
            and configured_provider.casefold() == "auto"
            and _index_metadata_value(previous, "embedding_provider") == "model2vec"
        ):
            # A missing model cache must not turn one-note incremental sync
            # into a full hashed-vector rebuild of an existing model2vec index.
            configured_provider = "model2vec"
        provider = resolve_provider(
            configured_provider,
            model=settings.embedding_model,
            dimensions=settings.semantic_dimensions,
        )
        provider_load_ms = round((time.perf_counter() - provider_started) * 1000, 3)
        provider_fingerprint = fingerprint(provider)
        target_ann_backend = ANN_BACKEND if ann_available() else "exact"
        if current and _index_metadata_value(
            current, "embedding_fingerprint"
        ) != provider_fingerprint:
            # A provider change invalidates every stored vector. This must run
            # before the mtime fast path below: unchanged files still need new
            # vectors when the embedding provider changes.
            current = None
        eligible_by_source = {
            source.source_id: _scan_markdown_source(
                source.root,
                source_id=source.source_id,
                hidden_paths=settings.hidden_paths,
            )
            for source in sources
        }
        if current and not force:
            with _connect(current, read_only=True) as connection:
                existing_facts = _indexed_file_facts(connection)
                recorded_parse_errors = _parse_error_records(connection)
                recorded_status_warnings = _query_status_warnings(connection)
                counts = connection.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM documents) AS documents,
                        (SELECT COUNT(*) FROM chunks) AS chunks
                    """
                ).fetchone()
            current_facts = {
                f"{source.source_id}/{path.relative_to(source.root).as_posix()}":
                    facts
                for source in sources
                for path, facts in eligible_by_source[source.source_id]
            }
            if (
                current_facts == existing_facts
                and _index_metadata_value(current, "ann_backend")
                == target_ann_backend
            ):
                preserved_errors = [
                    {
                        "source_id": str(item["source_id"]),
                        "path": str(item["path"]),
                        "error": str(item["error"]),
                    }
                    for item in recorded_parse_errors
                    if "source_id" in item and "path" in item and "error" in item
                ]
                errors_by_source: dict[str, int] = {}
                for item in preserved_errors:
                    errors_by_source[item["source_id"]] = (
                        errors_by_source.get(item["source_id"], 0) + 1
                    )
                without_document = Counter(
                    str(item["source_path"]).partition("/")[0] for item in recorded_parse_errors
                )
                source_stats = [
                    {
                        "source_id": source.source_id,
                        "files": len(eligible_by_source[source.source_id]),
                        "added": 0,
                        "changed": 0,
                        "unchanged": len(
                            eligible_by_source[source.source_id]
                        )
                        - without_document[source.source_id],
                        "parse_errors": errors_by_source.get(source.source_id, 0),
                        "elapsed_ms": 0.0,
                    }
                    for source in sources
                ]
                return {
                    "snapshot": str(current),
                    "documents": int(counts["documents"]),
                    "chunks": int(counts["chunks"]),
                    "added": 0,
                    "changed": 0,
                    "unchanged": int(counts["documents"]),
                    "removed": 0,
                    "parse_errors": preserved_errors,
                    "status_warnings": recorded_status_warnings,
                    "_source_stats": source_stats,
                    "_lock_wait_ms": lock_wait_ms,
                    "_provider_load_ms": provider_load_ms,
                    "elapsed_ms": round(
                        (time.perf_counter() - started) * 1000,
                        2,
                    ),
                }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        snapshot = settings.state_dir / f"index-{stamp}-{os.getpid()}.sqlite"
        if current and not force and index_schema_matches(current):
            # SQLite backup produces a consistent new snapshot while preserving
            # every previously published snapshot for recovery and comparison.
            with _connect(current, read_only=True) as source, _connect(snapshot) as target:
                source.backup(target)
        with _connect(snapshot) as connection:
            _create_schema(connection)
            rebuild_ann = bool(
                current
                and _index_metadata_value(current, "ann_backend")
                != target_ann_backend
            )
            existing = {
                row["path"]: (row["memory_id"], row["content_hash"], _row_facts(row))
                for row in connection.execute(
                    "SELECT path, memory_id, content_hash, mtime_ns, file_size, ctime_ns FROM documents"
                )
            }
            current_paths = {
                f"{source.source_id}/{path.relative_to(source.root).as_posix()}"
                for source in sources
                for path, _facts in eligible_by_source[source.source_id]
            }
            stale_paths = set(existing) - current_paths
            seen: set[str] = set()
            added = changed = unchanged = removed = 0
            parse_errors: list[dict[str, str]] = []
            parse_error_records: list[dict[str, object]] = []
            blocking_errors: list[dict[str, str]] = []
            source_stats: list[dict[str, object]] = []
            for source in sources:
                source_started = time.perf_counter()
                source_added = added
                source_changed = changed
                source_unchanged = unchanged
                source_error_count = len(parse_errors)
                eligible_paths = eligible_by_source[source.source_id]
                for path, facts in eligible_paths:
                    relative = path.relative_to(source.root).as_posix()
                    source_path = f"{source.source_id}/{relative}"
                    old = existing.get(source_path)
                    if (
                        old
                        and old[2] == facts
                        and not force
                    ):
                        seen.add(source_path)
                        unchanged += 1
                        continue
                    try:
                        document = parse_document(path, source.root, source.source_id)
                        post_facts = _facts(path.stat())
                        if post_facts != facts:
                            # The file changed during parse; re-read once to keep facts consistent.
                            document = parse_document(path, source.root, source.source_id)
                            post_facts = _facts(path.stat())
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        err = {
                            "source_id": source.source_id,
                            "path": relative,
                            "error": str(exc),
                        }
                        parse_errors.append(err)
                        blocking_errors.append(err)
                        seen.add(source_path)
                        continue
                    except (UnicodeError, ValueError, TypeError) as exc:
                        err_msg = str(exc)
                        parse_errors.append(
                            {
                                "source_id": source.source_id,
                                "path": relative,
                                "error": err_msg,
                            }
                        )
                        try:
                            err_facts = _facts(path.stat())
                        except OSError:
                            err_facts = facts
                        parse_error_records.append(
                            {
                                "source_id": source.source_id,
                                "path": relative,
                                "source_path": source_path,
                                "error": err_msg,
                                "mtime_ns": err_facts[0],
                                "file_size": err_facts[1],
                                "ctime_ns": err_facts[2],
                            }
                        )
                        # Remove any previously indexed copy so a broken file
                        # cannot linger as stale active memory while other notes
                        # continue to index cleanly.
                        if old:
                            _remove_document(connection, old[0])
                            removed += 1
                        seen.add(source_path)
                        continue
                    seen.add(source_path)
                    if is_generated_briefing(document):
                        # Keep the file facts. Then the next sync sees no change.
                        parse_error_records.append(
                            {
                                "source_path": source_path,
                                "mtime_ns": post_facts[0],
                                "file_size": post_facts[1],
                                "ctime_ns": post_facts[2],
                            }
                        )
                        if old:
                            _remove_document(connection, old[0])
                            removed += 1
                        continue
                    if old and old[1] == document.content_hash and not force:
                        if old[2] != post_facts:
                            connection.execute(
                                "UPDATE documents "
                                "SET mtime_ns = ?, file_size = ?, ctime_ns = ? "
                                "WHERE path = ?",
                                (*post_facts, source_path),
                            )
                        unchanged += 1
                        continue
                    # Check the new ID before removing the previous record. This
                    # preserves the last valid indexed version after a collision.
                    row = connection.execute(
                        "SELECT source_id, path FROM documents "
                        "WHERE memory_id = ? AND path <> ?",
                        (document.memory_id, source_path),
                    ).fetchone()
                    moved_from = None
                    if row and str(row["path"]) in stale_paths:
                        # A path move keeps memory_id stable. Remove only the
                        # stale indexed path after the new file parsed safely.
                        moved_from = str(row["path"])
                        _remove_document(connection, document.memory_id)
                        existing.pop(moved_from, None)
                        stale_paths.discard(moved_from)
                        row = None
                    if row:
                        err = {
                            "source_id": source.source_id,
                            "path": relative,
                            "error": (
                                f"memory_id '{document.memory_id}' "
                                f"already exists in source "
                                f"'{row['source_id']}' at {row['path']}"
                            ),
                        }
                        parse_errors.append(err)
                        blocking_errors.append(err)
                        continue
                    if old:
                        _remove_document(connection, old[0])
                        changed += 1
                    elif moved_from is not None:
                        changed += 1
                    else:
                        added += 1
                    _insert_document(
                        connection,
                        document,
                        chunk_document(document, provider),
                        semantic_dimensions=provider.dimensions,
                        file_facts=post_facts,
                    )
                source_stats.append(
                    {
                        "source_id": source.source_id,
                        "files": len(eligible_paths),
                        "added": added - source_added,
                        "changed": changed - source_changed,
                        "unchanged": unchanged - source_unchanged,
                        "parse_errors": len(parse_errors) - source_error_count,
                        "elapsed_ms": round(
                            (time.perf_counter() - source_started) * 1000,
                            3,
                        ),
                    }
                )
            for path, (memory_id, _, _) in existing.items():
                if path not in seen:
                    _remove_document(connection, memory_id)
                    removed += 1
            counts = connection.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM documents) AS documents,
                    (SELECT COUNT(*) FROM chunks) AS chunks
                """
            ).fetchone()
            if rebuild_ann:
                for row in connection.execute(
                    "SELECT chunk_id, vector_blob FROM chunks"
                ):
                    vector = decode_vector(bytes(row["vector_blob"]))
                    connection.execute(
                        "UPDATE chunks SET ann_vector = ? WHERE chunk_id = ?",
                        (
                            quantized_vector(vector, provider.dimensions),
                            str(row["chunk_id"]),
                        ),
                    )
            metadata = {
                "schema_version": str(SCHEMA_VERSION),
                "built_at": _utc_now(),
                "memory_root": str(settings.memory_root.resolve()),
                "memory_sources": json.dumps(
                    [source.source_id for source in sources],
                    separators=(",", ":"),
                ),
                "semantic_dimensions": str(provider.dimensions),
                "embedding_provider": provider.name,
                "embedding_model": provider.model,
                "embedding_fingerprint": provider_fingerprint,
                "ann_backend": target_ann_backend,
                "documents": str(counts["documents"]),
                "chunks": str(counts["chunks"]),
                "parse_errors_json": json.dumps(
                    parse_error_records,
                    separators=(",", ":"),
                ),
            }
            connection.executemany(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                metadata.items(),
            )
            status_warnings = _query_status_warnings(connection)
            if removed or changed:
                # Merge FTS5 tombstones before VACUUM so deleted notes leave no
                # residual tokens in chunks_fts_data.
                connection.execute(
                    "INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')"
                )
            connection.commit()
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"SQLite integrity check failed: {integrity}")
            connection.execute("VACUUM")
        # Block publication on I/O failures or duplicate memory_id collisions
        # (e.g. an unreadable file during upgrade), while allowing per-file
        # frontmatter/value parse errors to be isolated and reported.
        if publish_pointer and not blocking_errors:
            _publish_index_pointer(settings, snapshot)
    return {
        "snapshot": str(snapshot),
        "documents": int(counts["documents"]),
        "chunks": int(counts["chunks"]),
        "added": added,
        "changed": changed,
        "unchanged": unchanged,
        "removed": removed,
        "parse_errors": parse_errors,
        "status_warnings": status_warnings,
        "_blocking_errors": blocking_errors,
        "_source_stats": source_stats,
        "_lock_wait_ms": lock_wait_ms,
        "_provider_load_ms": provider_load_ms,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def _publish_index_pointer(settings: Settings, snapshot: Path) -> None:
    pointer = {
        "snapshot": snapshot.name,
        "published_at": _utc_now(),
        "schema_version": SCHEMA_VERSION,
    }
    temporary = settings.pointer_path.with_name(
        f".{settings.pointer_path.name}.partial-{os.getpid()}-{time.time_ns()}"
    )
    temporary.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    os.replace(temporary, settings.pointer_path)


def _mark_published_stale(settings: Settings) -> None:
    from .freshness import publish_markdown_freshness

    published = current_index_path(settings, any_schema=True)
    if published is not None:
        try:
            publish_markdown_freshness(settings, published, stale=True)
        except OSError:
            pass


def build_index(
    settings: Settings,
    *,
    force: bool = False,
    publish_pointer: bool = True,
) -> dict[str, object]:
    started = time.perf_counter()
    append_event(
        settings,
        "index",
        "index_started",
        {
            "force": force,
            "source_ids": [
                source.source_id for source in settings.memory_sources
            ],
        },
    )
    try:
        result = _build_index(
            settings,
            force=force,
            publish_pointer=publish_pointer,
        )
    except Exception as exc:
        _mark_published_stale(settings)
        append_event(
            settings,
            "index",
            "index_failed",
            {
                "force": force,
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "error_type": type(exc).__name__,
                "error_sha256": hashlib.sha256(
                    str(exc).encode("utf-8")
                ).hexdigest(),
            },
        )
        raise
    if result.get("_blocking_errors"):
        _mark_published_stale(settings)
    source_stats = result.pop("_source_stats")
    lock_wait_ms = result.pop("_lock_wait_ms")
    provider_load_ms = result.pop("_provider_load_ms")
    blocking_errors = result.pop("_blocking_errors", [])
    telemetry_result = {
        key: value
        for key, value in result.items()
        if key not in {"parse_errors", "status_warnings"}
    }
    telemetry_result["parse_error_count"] = len(result.get("parse_errors", []))
    telemetry_result["status_warning_count"] = len(result.get("status_warnings", []))
    append_event(
        settings,
        "index",
        "index_completed",
        {
            **telemetry_result,
            "source_stats": source_stats,
            "lock_wait_ms": lock_wait_ms,
            "provider_load_ms": provider_load_ms,
        },
    )
    if blocking_errors:
        result["_blocking_errors"] = blocking_errors
    return result


class MemoryIndex:
    def __init__(self, settings: Settings, path: Path | None = None):
        self.settings = settings
        self.path = path or current_index_path(settings)
        if self.path is None:
            raise FileNotFoundError(
                "Memory index is not available. Call memory_sync before recall."
            )
        self._ann_cache_path: Path | None = None
        self._ann_matrix: object | None = None
        self._ann_chunk_ids: list[str] = []
        self._ann_chunk_index: dict[str, int] = {}
        self._ann_dimensions: int = 0

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with _connect(self.path, read_only=True) as connection:
            yield connection

    def metadata(self) -> dict[str, str]:
        with self.connection() as connection:
            return {
                row["key"]: row["value"]
                for row in connection.execute("SELECT key, value FROM metadata")
            }

    def _filter_visible(self, records: list[dict[str, str]]) -> list[dict[str, str]]:
        if not self.settings.hidden_paths:
            return records
        source_roots = {source.source_id: source.root for source in self.settings.memory_sources}
        return [
            item
            for item in records
            if (root := source_roots.get(item["source_id"])) is None
            or not is_path_hidden(root / item["path"], self.settings.hidden_paths)
        ]

    def parse_errors(self) -> list[dict[str, str]]:
        """Return recorded non-blocking Markdown parse errors from this snapshot."""
        with self.connection() as connection:
            records = [
                {"source_id": str(i["source_id"]), "path": str(i["path"]), "error": str(i["error"])}
                for i in _parse_error_records(connection)
                if "source_id" in i and "path" in i and "error" in i
            ]
        return self._filter_visible(records)

    def status_warnings(self) -> list[dict[str, str]]:
        """Return recorded unknown-status warnings from this snapshot."""
        with self.connection() as connection:
            records = _query_status_warnings(connection)
        return self._filter_visible(records)

    def canonical_stale(self) -> bool:
        """Return true when canonical Markdown differs from this snapshot."""
        try:
            sep = os.sep
            current: dict[str, _FileFacts] = {}
            for source in self.settings.memory_sources:
                root_str = os.fspath(source.root)
                prefix_len = len(root_str) if root_str.endswith(sep) else len(root_str) + 1
                key_prefix = f"{source.source_id}/"
                for entry_path, facts in _walk_markdown_source(
                    source.root,
                    source_id=source.source_id,
                    hidden_paths=self.settings.hidden_paths,
                ):
                    rel = entry_path[prefix_len:]
                    if sep != "/":
                        rel = rel.replace(sep, "/")
                    current[key_prefix + rel] = facts
        except OSError:
            return True
        try:
            with self.connection() as connection:
                indexed = _indexed_file_facts(connection)
        except sqlite3.OperationalError:
            return True
        return current != indexed

    def sources(self, memory_ids: list[str]) -> dict[str, tuple[str, str, str]]:
        """Return the title, the path, and the body of each indexed note."""
        with self.connection() as connection:
            return {
                str(row["memory_id"]): (str(row["title"]), str(row["path"]), str(row["body"]))
                for row in connection.execute(
                    "SELECT memory_id, title, path, body FROM documents WHERE memory_id IN ("
                    + ", ".join("?" for _ in memory_ids)
                    + ")",
                    memory_ids,
                )
            }

    def document(
        self,
        identity: str,
        scope: ScopeFilter | None = None,
        *,
        excluded_source_ids: tuple[str, ...] = (),
        eligible_identifiers_only: bool = False,
        unique_name_only: bool = False,
        path_filter: Callable[[str], bool] | None = None,
    ) -> dict[str, object] | None:
        """Return the document with an identity, or None.

        An identity is a memory ID, a path, a title, a file name, an alias,
        or an identifier that occurs in the note. With
        ``eligible_identifiers_only``, an identifier counts only when the
        frontmatter declares it or an active section holds it. With
        ``unique_name_only``, a title, a file name, an alias, or an
        identifier counts only when no other note in the scope has it at the
        same level. An identifier that several notes hold names none of them.
        A note that ``path_filter`` refuses does not count at all.
        """
        find = functools.partial(
            self._identity_rows,
            identity,
            scope or ScopeFilter(status=""),
            excluded_source_ids,
            IDENTIFIER_ALIAS_PRIORITY
            if eligible_identifiers_only
            else INELIGIBLE_IDENTIFIER_PRIORITY,
        )
        rows = find(limit=2)
        if path_filter is not None and not all(path_filter(row["path"]) for row in rows):
            rows = [row for row in find(limit=-1) if path_filter(row["path"])][:2]
        if not rows or (
            unique_name_only
            and len(rows) == 2
            and (
                all(row["priority"] in NAME_PRIORITIES for row in rows)
                or rows[0]["priority"] == rows[1]["priority"] >= IDENTIFIER_ALIAS_PRIORITY
            )
        ):
            return None
        return decode_document(rows[0])

    def documents_with_identity(
        self,
        identity: str,
        scope: ScopeFilter,
        *,
        excluded_source_ids: tuple[str, ...] = (),
    ) -> list[sqlite3.Row]:
        """Return all notes that have an identity, each with its ``priority``, best first."""
        return self._identity_rows(
            identity, scope, excluded_source_ids, INELIGIBLE_IDENTIFIER_PRIORITY, limit=-1
        )

    def _identity_rows(
        self,
        identity: str,
        scope: ScopeFilter,
        excluded_source_ids: tuple[str, ...],
        max_priority: int,
        *,
        limit: int,
    ) -> list[sqlite3.Row]:
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=excluded_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        with self.connection() as connection:
            return connection.execute(
                f"""
                SELECT i.priority, d.* FROM document_identity_aliases i
                JOIN documents d USING(memory_id)
                WHERE i.identity = ? COLLATE NOCASE AND i.priority <= ?
                {scope_clause}
                ORDER BY i.priority, length(d.path)
                LIMIT ?
                """,
                (identity, max_priority, *parameters, limit),
            ).fetchall()

    def mentioned_documents(
        self,
        query: str,
        scope: ScopeFilter,
        *,
        limit: int = 3,
        excluded_source_ids: tuple[str, ...] = (),
    ) -> list[dict[str, object]]:
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=excluded_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        with self.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT i.identity, i.memory_id, i.priority
                FROM document_identity_aliases i
                JOIN documents d USING(memory_id)
                WHERE i.priority <= 3
                {scope_clause}
                """,
                parameters,
            ).fetchall()
        query_text = query.casefold()
        matches: list[tuple[int, int, int, str]] = []
        for row in rows:
            identity = str(row["identity"])
            if len(identity) < 4 or identity not in query_text:
                continue
            # A title such as "port" is not a mention in "export".
            mention = re.search(rf"(?<!\w){re.escape(identity)}(?!\w)", query_text)
            if mention:
                matches.append(
                    (
                        mention.start(),
                        -len(identity),
                        int(row["priority"]),
                        str(row["memory_id"]),
                    )
                )
        matches.sort(key=lambda item: item[:3])
        memory_ids = list(
            dict.fromkeys(match[3] for match in matches)
        )[: max(1, limit)]
        if not memory_ids:
            return []
        placeholders = ", ".join("?" for _ in memory_ids)
        with self.connection() as connection:
            documents = {
                str(row["memory_id"]): decode_document(row)
                for row in connection.execute(
                    f"SELECT d.* FROM documents d "
                    f"WHERE d.memory_id IN ({placeholders})",
                    memory_ids,
                )
            }
        return [documents[memory_id] for memory_id in memory_ids]

    def known_identities(
        self,
        identities: set[str],
        scope: ScopeFilter,
        *,
        excluded_source_ids: tuple[str, ...] = (),
    ) -> set[str]:
        """Return the given identities that a note inside the scope has."""
        wanted = {_normalized_alias(value): value for value in identities}
        if not wanted:
            return set()
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=excluded_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
        )
        scope_clause = where.replace("WHERE", "AND", 1) if where else ""
        placeholders = ", ".join("?" for _ in wanted)
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT i.identity FROM document_identity_aliases i "
                "JOIN documents d USING(memory_id) "
                # Priorities above 3 are identifiers in the text, not note names.
                f"WHERE i.priority <= 3 AND i.identity IN ({placeholders}) {scope_clause}",
                [*wanted, *parameters],
            ).fetchall()
        return {wanted[str(row["identity"])] for row in rows}

    def _ensure_ann_cache(self, dimensions: int) -> bool:
        if (
            self._ann_cache_path == self.path
            and self._ann_matrix is not None
            and self._ann_dimensions == dimensions
        ):
            return True
        from .ann import _numpy

        numpy = _numpy()
        if numpy is None or dimensions <= 0:
            return False
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT chunk_id, ann_vector FROM chunks ORDER BY rowid"
            ).fetchall()
        chunk_ids: list[str] = []
        blobs: list[bytes] = []
        for row in rows:
            raw = row["ann_vector"]
            if raw and len(raw) == dimensions:
                chunk_ids.append(str(row["chunk_id"]))
                blobs.append(bytes(raw))
        if not chunk_ids:
            self._ann_cache_path = self.path
            self._ann_matrix = numpy.empty((0, dimensions), dtype=numpy.int8)
            self._ann_chunk_ids = []
            self._ann_chunk_index = {}
            self._ann_dimensions = dimensions
            return True
        payload = b"".join(blobs)
        self._ann_matrix = numpy.frombuffer(payload, dtype=numpy.int8).reshape(
            len(chunk_ids), dimensions
        )
        self._ann_chunk_ids = chunk_ids
        self._ann_chunk_index = {
            chunk_id: idx for idx, chunk_id in enumerate(chunk_ids)
        }
        self._ann_dimensions = dimensions
        self._ann_cache_path = self.path
        return True

    def vector_candidates(
        self,
        scope: ScopeFilter,
        query_vector: dict[int, float],
        limit: int,
        *,
        excluded_source_ids: tuple[str, ...] = (),
    ) -> tuple[list[tuple[sqlite3.Row, dict[int, float]]], str]:
        metadata = self.metadata()
        if metadata.get("ann_backend") != ANN_BACKEND:
            return self._exact_vector_candidates(
                scope,
                query_vector,
                limit,
                excluded_source_ids=excluded_source_ids,
            )
        dimensions = int(metadata.get("semantic_dimensions", "0"))
        ann_query = quantized_vector(query_vector, dimensions)
        if not ann_query:
            return self._exact_vector_candidates(
                scope,
                query_vector,
                limit,
                excluded_source_ids=excluded_source_ids,
            )
        where, scope_parameters = scope_sql(
            scope,
            excluded_source_ids=excluded_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
            filter_chunk_status=True,
        )
        if self._ensure_ann_cache(dimensions):
            from .ann import _numpy

            numpy = _numpy()
            if numpy is not None and self._ann_matrix is not None:
                matrix = self._ann_matrix
                if where:
                    if scope.changed is not None:
                        # The period already gave the sections of this scope.
                        scoped_ids = list(scope.changed.sections)
                    else:
                        with self.connection() as connection:
                            scoped_ids = [
                                str(row[0])
                                for row in connection.execute(
                                    f"SELECT c.chunk_id FROM chunks c "
                                    f"JOIN documents d USING(memory_id) {where}",
                                    scope_parameters,
                                )
                            ]
                    indices = [
                        self._ann_chunk_index[cid]
                        for cid in scoped_ids
                        if cid in self._ann_chunk_index
                    ]
                    if not indices:
                        return [], ANN_BACKEND
                    idx_array = numpy.asarray(indices, dtype=numpy.intp)
                    sub_matrix = matrix[idx_array]
                    candidate_ids = [self._ann_chunk_ids[i] for i in indices]
                else:
                    if len(self._ann_chunk_ids) == 0:
                        return [], ANN_BACKEND
                    sub_matrix = matrix
                    candidate_ids = self._ann_chunk_ids
                total = len(candidate_ids)
                candidate_limit = min(
                    total,
                    max(
                        limit * 4,
                        min(
                            constants.ANN_CANDIDATE_LIMIT,
                            max(2_000, math.ceil(math.sqrt(total)) * 40),
                        ),
                    ),
                )
                query_arr = numpy.frombuffer(ann_query, dtype=numpy.int8).astype(
                    numpy.float32
                )
                scores = sub_matrix @ query_arr
                if candidate_limit < total:
                    selected = numpy.argpartition(scores, -candidate_limit)[
                        -candidate_limit:
                    ]
                    sel_scores = scores[selected]
                    sel_ids = [candidate_ids[int(i)] for i in selected]
                    order = numpy.lexsort((sel_ids, -sel_scores))
                    shortlist = [
                        (-float(sel_scores[int(i)]), sel_ids[int(i)])
                        for i in order
                    ]
                else:
                    order = numpy.lexsort((candidate_ids, -scores))
                    shortlist = [
                        (-float(scores[int(i)]), candidate_ids[int(i)])
                        for i in order
                    ]
                with self.connection() as connection:
                    connection.execute(
                        "CREATE TEMP TABLE query_ann_candidates("
                        "chunk_id TEXT PRIMARY KEY, distance REAL NOT NULL) WITHOUT ROWID"
                    )
                    connection.executemany(
                        "INSERT INTO query_ann_candidates VALUES (?, ?)",
                        ((identity, distance) for distance, identity in shortlist),
                    )
                    rows = connection.execute(
                        """
                        SELECT c.*, d.status, d.root_scope, d.scope_kind, d.scope_id,
                               d.projects_json, d.repos_json, d.updated, d.review_after
                        FROM query_ann_candidates AS candidate
                        JOIN chunks c ON c.chunk_id = candidate.chunk_id
                        JOIN documents d ON d.memory_id = c.memory_id
                        ORDER BY candidate.distance, c.chunk_id
                        """,
                    ).fetchall()
                return (
                    [(row, decode_vector(row["vector_blob"])) for row in rows],
                    ANN_BACKEND,
                )
        with self.connection() as connection:
            total = int(
                connection.execute(
                    f"SELECT count(*) FROM chunks c "
                    f"JOIN documents d USING(memory_id) {where}",
                    scope_parameters,
                ).fetchone()[0]
            )
            if total <= 2_000:
                candidates, _backend = self._exact_vector_candidates(
                    scope,
                    query_vector,
                    limit,
                    excluded_source_ids=excluded_source_ids,
                )
                return candidates, "exact-small-corpus"
            candidate_limit = min(
                total,
                constants.ANN_CANDIDATE_LIMIT,
                max(2_000, math.ceil(math.sqrt(total)) * 40),
            )
            ann_rows = connection.execute(
                f"SELECT c.chunk_id, c.ann_vector FROM chunks c "
                f"JOIN documents d USING(memory_id) {where}",
                scope_parameters,
            )
            shortlist = quantized_shortlist(
                ann_rows,
                ann_query,
                dimensions,
                candidate_limit,
                block_size=max(8192, constants.VECTOR_BLOCK_SIZE),
            )
            connection.execute(
                "CREATE TEMP TABLE query_ann_candidates("
                "chunk_id TEXT PRIMARY KEY, distance REAL NOT NULL) WITHOUT ROWID"
            )
            connection.executemany(
                "INSERT INTO query_ann_candidates VALUES (?, ?)",
                ((identity, distance) for distance, identity in shortlist),
            )
            rows = connection.execute(
                """
                SELECT c.*, d.status, d.root_scope, d.scope_kind, d.scope_id,
                       d.projects_json, d.repos_json, d.updated, d.review_after
                FROM query_ann_candidates AS candidate
                JOIN chunks c ON c.chunk_id = candidate.chunk_id
                JOIN documents d ON d.memory_id = c.memory_id
                ORDER BY candidate.distance, c.chunk_id
                """,
            ).fetchall()
        minimum = min(total, 20)
        if len(rows) < minimum:
            return self._exact_vector_candidates(
                scope,
                query_vector,
                limit,
                excluded_source_ids=excluded_source_ids,
            )
        return (
            [(row, decode_vector(row["vector_blob"])) for row in rows],
            ANN_BACKEND,
        )

    def _exact_vector_candidates(
        self,
        scope: ScopeFilter,
        query_vector: dict[int, float],
        limit: int,
        *,
        excluded_source_ids: tuple[str, ...] = (),
    ) -> tuple[list[tuple[sqlite3.Row, dict[int, float]]], str]:
        """Score compact vector blocks with fixed work and memory bounds."""
        where, parameters = scope_sql(
            scope,
            excluded_source_ids=excluded_source_ids,
            primary_source_id=self.settings.primary_source_id,
            source_ids=tuple(
                source.source_id for source in self.settings.memory_sources
            ),
            filter_chunk_status=True,
        )
        top_by_memory: dict[str, list[tuple[float, str, sqlite3.Row, dict[int, float]]]] = {}
        max_per_doc = 16
        scored = 0
        started = time.monotonic()
        target_docs = max(1, min(limit, 2_000))
        exhausted = False
        with self.connection() as connection:
            cursor = connection.execute(
                f"""
                SELECT c.*, d.status, d.root_scope, d.scope_kind, d.scope_id,
                       d.projects_json, d.repos_json, d.updated, d.review_after
                FROM chunks c JOIN documents d USING(memory_id)
                {where}
                """,
                parameters,
            )
            while True:
                rows = cursor.fetchmany(constants.VECTOR_BLOCK_SIZE)
                if not rows:
                    break
                for row in rows:
                    if (
                        scored >= self.settings.vector_max_vectors
                        or time.monotonic() - started >= self.settings.vector_max_seconds
                    ):
                        exhausted = True
                        break
                    vector = decode_vector(row["vector_blob"])
                    score = cosine_sparse(query_vector, vector)
                    scored += 1
                    memory_id = str(row["memory_id"])
                    item = (score, str(row["chunk_id"]), row, vector)
                    bucket = top_by_memory.get(memory_id)
                    if bucket is None:
                        top_by_memory[memory_id] = [item]
                    elif len(bucket) < max_per_doc:
                        heapq.heappush(bucket, item)
                    elif item[:2] > bucket[0][:2]:
                        heapq.heapreplace(bucket, item)
                if exhausted:
                    break
        ranked_docs = sorted(
            top_by_memory.values(),
            key=lambda bucket: max((item[0], item[1]) for item in bucket),
            reverse=True,
        )[:target_docs]
        flattened = sorted(
            (item for bucket in ranked_docs for item in bucket),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )
        candidates = [
            (row, vector)
            for _score, _identity, row, vector in flattened
        ]
        return candidates, "exact-budget-exhausted" if exhausted else "exact-budgeted"

    def chunks_for_memories(
        self,
        memory_ids: list[str],
    ) -> dict[str, list[sqlite3.Row]]:
        if not memory_ids:
            return {}
        placeholders = ", ".join("?" for _ in memory_ids)
        with self.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM chunks
                WHERE memory_id IN ({placeholders})
                ORDER BY memory_id, ordinal
                """,
                memory_ids,
            ).fetchall()
        grouped: dict[str, list[sqlite3.Row]] = {
            memory_id: [] for memory_id in memory_ids
        }
        for row in rows:
            grouped[str(row["memory_id"])].append(row)
        return grouped


def decode_document(row: sqlite3.Row) -> dict[str, object]:
    result = dict(row)
    for key in (
        "related_json",
        "aliases_json",
        "identifiers_json",
        "projects_json",
        "repos_json",
        "tools_json",
        "artifact_references_json",
        "supersedes_json",
    ):
        result[key.removesuffix("_json")] = json.loads(result.pop(key))
    return result


def scope_sql(
    scope: ScopeFilter,
    *,
    excluded_source_ids: tuple[str, ...] = (),
    primary_source_id: str = "core",
    source_ids: tuple[str, ...] = (),
    filter_chunk_status: bool = False,
) -> tuple[str, list[str]]:
    clauses: list[str] = []
    parameters: list[str] = []
    if scope.source_id:
        clauses.append("d.source_id = ?")
        parameters.append(scope.source_id)
    elif excluded_source_ids:
        placeholders = ", ".join("?" for _ in excluded_source_ids)
        clauses.append(f"d.source_id NOT IN ({placeholders})")
        parameters.extend(excluded_source_ids)
    if scope.root_scope:
        clauses.append("d.root_scope = ?")
        parameters.append(scope.root_scope)
    if scope.record_type:
        clauses.append("d.record_type = ? COLLATE NOCASE")
        parameters.append(scope.record_type)
    if scope.collection:
        clauses.append("d.collection = ? COLLATE NOCASE")
        parameters.append(scope.collection)
    if scope.scope_kind:
        clauses.append("d.scope_kind = ? COLLATE NOCASE")
        parameters.append(scope.scope_kind)
    if scope.scope_id:
        clauses.append("d.scope_id = ? COLLATE NOCASE")
        parameters.append(scope.scope_id)
    if scope.status:
        if scope.status == "active":
            clauses.append("d.status IN ('active', 'needs-review')")
            if filter_chunk_status:
                clauses.append("c.slice_status NOT IN ('superseded', 'archived')")
        elif scope.status == "needs-review":
            # A section that needs review can be in an active note.
            clauses.append("d.status IN ('active', 'needs-review')")
            if filter_chunk_status:
                clauses.append("'needs-review' IN (d.status, c.slice_status)")
                clauses.append("c.slice_status NOT IN ('superseded', 'archived')")
            else:
                clauses.append(
                    "(d.status = 'needs-review' OR EXISTS (SELECT 1 FROM chunks c WHERE "
                    "c.memory_id = d.memory_id AND c.slice_status = 'needs-review'))"
                )
        else:
            clauses.append("d.status = ?")
            parameters.append(scope.status)
    prefix = (scope.path_prefix or "").replace("\\", "/").strip("/ ")
    if prefix:
        known_sources = {
            primary_source_id.casefold(),
            *(source_id.casefold() for source_id in source_ids),
        }
        if scope.source_id:
            known_sources.add(scope.source_id.casefold())
        first_segment = prefix.split("/", 1)[0].casefold()
        if first_segment not in known_sources:
            prefix = f"{scope.source_id or primary_source_id}/{prefix}"
        # The prefix is a folder or one note, so "Teams/A" never selects "Teams/Ab".
        literal = _like_literal(prefix)
        patterns = [literal, f"{literal}.md", f"{literal}/%"]
        clauses.append(
            "(" + " OR ".join(["d.path LIKE ? ESCAPE '\\'"] * len(patterns)) + ")"
        )
        parameters.extend(patterns)
    if scope.repository:
        clauses.append(
            """
            EXISTS (
                SELECT 1 FROM document_scope_aliases a
                WHERE a.memory_id = d.memory_id
                AND a.kind = 'repository'
                AND a.alias = ? COLLATE NOCASE
            )
            """
        )
        parameters.append(_normalized_alias(scope.repository))
    if scope.project:
        clauses.append(
            """
            EXISTS (
                SELECT 1 FROM document_scope_aliases a
                WHERE a.memory_id = d.memory_id
                AND a.kind = 'project'
                AND a.alias = ? COLLATE NOCASE
            )
            """
        )
        parameters.append(_normalized_alias(scope.project))
    if scope.ticket:
        clauses.append(
            """
            EXISTS (
                SELECT 1 FROM document_scope_aliases a
                WHERE a.memory_id = d.memory_id
                AND a.kind = 'ticket'
                AND a.alias = ? COLLATE NOCASE
            )
            """
        )
        parameters.append(_normalized_alias(scope.ticket))
    if scope.changed is not None and filter_chunk_status:
        # The date of a section, in the order of recall_gate.item_date.
        invalid = "(SELECT value FROM json_each(?))"
        clauses.append(
            f"CASE WHEN c.slice_updated NOT IN {invalid} THEN c.slice_updated "
            f"WHEN d.updated NOT IN {invalid} THEN d.updated ELSE d.created END "
            "IN (SELECT value FROM json_each(?))"
        )
        invalid_dates = json.dumps(scope.changed.invalid_dates)
        parameters.extend([invalid_dates, invalid_dates, json.dumps(scope.changed.dates)])
        if scope.changed.replaced:
            clauses.append("c.memory_id NOT IN (SELECT value FROM json_each(?))")
            parameters.append(json.dumps(list(scope.changed.replaced)))
    return (f"WHERE {' AND '.join(clauses)}" if clauses else "", parameters)


def _like_literal(value: str) -> str:
    """Escape user scope text before it enters a SQLite LIKE pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
