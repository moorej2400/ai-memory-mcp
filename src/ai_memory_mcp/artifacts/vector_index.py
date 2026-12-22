from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator

from ai_memory_mcp.audit import file_lock
from ai_memory_mcp.ann import (
    ANN_BACKEND, _numpy, available as ann_available,
    quantized_score_blocks, quantized_vector, row_blocks,
)
from ai_memory_mcp import constants
from ai_memory_mcp.config import Settings
from ai_memory_mcp.embedding import fingerprint, resolve_provider
from ai_memory_mcp.index import decode_vector, encode_vector
from ai_memory_mcp.models import ArtifactIndexResult
from ai_memory_mcp.query_log import query_stage
from ai_memory_mcp.text import cosine_sparse

from .bursts import REPRESENTATION_VERSION, build_representations
from .ordering import position_signals as _position_signals
from .context import active_ancestor_predicate
from .identity import artifact_uri, parse_artifact_uri
from .models import ArtifactBurst, ArtifactBurstRecord, ArtifactScope, ArtifactSearchHit, ArtifactVectorSearchResult
from .schema import ClosingSQLiteConnection, connect_artifact_db, require_local_database_path
from .search import MAX_EXACT_REPEAT_COPIES, MAX_EXACT_REPEAT_SCAN, _bounded_search_span, repeat_dedup_key

ARTIFACT_VECTOR_SCHEMA_VERSION = 7
MAX_SEGMENT_FANOUT = 8
COMPACTION_THRESHOLD = 4
COMPACTION_BASE_REWRITE_RATIO = 0.25
COMPACTION_MIN_BASE_BYTES = 16 * 1024 * 1024
COMPACTION_BASE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
COMPACTION_MIN_BUDGET_SECONDS = 120.0
COMPACTION_BYTES_PER_SECOND = 8 * 1024 * 1024
COMPACTION_BLOCK_ROWS = 512
_COMPACTION_THREADS: dict[str, threading.Thread] = {}
_COMPACTION_LOCK = threading.Lock()
POINTER_REPLACE_RETRY_SECONDS = 1.0
POINTER_REPLACE_RETRY_INTERVAL_SECONDS = 0.05
_NUMPY_VECTOR_DTYPE = [("index", "<u2"), ("value", "<f2")]
_ANN_SCAN_COLUMNS = (
    "source", "source_instance", "entity", "parent_artifact_id", "started_at", "ended_at",
    "meeting_artifact_uri", "meeting_occurred_at", "anchor_artifact_uri", "burst_id", "ann_vector",
)

# Hard per-process memory budgets for cached immutable segment matrices and
# allowed-row masks. Manifests above the matrix cap use the covering-index scan.
ANN_SEGMENT_CACHE_MAX_BYTES = 256 * 1024 * 1024
ANN_MASK_CACHE_MAX_BYTES = 16 * 1024 * 1024
ANN_MASK_CACHE_MAX_ENTRIES = 64
_META_COLS = (
    "burst_id, parent_artifact_id, entity, parent_title, author_id, author_name, "
    "representation_kind, text_content, started_at, anchor_artifact_uri"
)

class _ByteLRU:
    def __init__(self, max_entries: int | None = None) -> None:
        self._lock = threading.Lock()
        self._max_entries, self.entries, self.nbytes = max_entries, OrderedDict(), 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            if (item := self.entries.get(key)) is None:
                return None
            self.entries.move_to_end(key)
            return item[1]

    def put(self, key: Any, value: Any, nbytes: int, max_bytes: int) -> bool:
        if nbytes > max_bytes:
            return False
        with self._lock:
            if (old := self.entries.pop(key, None)) is not None:
                self.nbytes -= old[0]
            while self.entries and (
                self.nbytes + nbytes > max_bytes
                or (self._max_entries and len(self.entries) >= self._max_entries)
            ):
                self.nbytes -= self.entries.popitem(last=False)[1][0]
            self.entries[key] = (nbytes, value)
            self.nbytes += nbytes
            return True

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
            self.nbytes = 0


@dataclass(frozen=True, slots=True)
class _CachedSegment:
    matrix: Any
    rowids: Any
    nbytes: int


_SEGMENT_CACHE = _ByteLRU()
_MASK_CACHE = _ByteLRU(max_entries=ANN_MASK_CACHE_MAX_ENTRIES)
_SEGMENT_COUNTS: dict[tuple[Any, ...], int] = {}
_SEGMENT_LOAD_LOCK = threading.Lock()


def _clear_ann_caches() -> None:
    for store in (_SEGMENT_CACHE, _MASK_CACHE, _SEGMENT_COUNTS):
        store.clear()


def _load_segment_matrix(
    key: tuple[Any, ...], connection: sqlite3.Connection, alias: str, ann_rows: int,
) -> _CachedSegment | None:
    if (cached := _SEGMENT_CACHE.get(key)) is not None:
        return cached
    numpy, dims = _numpy(), int(key[4])
    if numpy is None or dims <= 0:
        return None
    prefix = f"{alias}." if alias else ""
    with _SEGMENT_LOAD_LOCK:
        if (cached := _SEGMENT_CACHE.get(key)) is not None:
            return cached
        matrix = numpy.empty((ann_rows, dims), dtype=numpy.int8)
        rowids, pos = numpy.empty(ann_rows, dtype=numpy.int64), 0
        cursor = connection.execute(
            f"SELECT rowid, ann_vector FROM {prefix}bursts "
            "WHERE vector_blob IS NOT NULL AND ann_vector IS NOT NULL ORDER BY rowid"
        )
        while batch := cursor.fetchmany(8192):
            if not (valid := [r for r in batch if r[1]]):
                continue
            n, payload = len(valid), b"".join(bytes(r[1]) for r in valid)
            if len(payload) != n * dims:
                raise ValueError("Stored ANN vector has an invalid byte length.")
            if pos + n > ann_rows:
                return None
            matrix[pos : pos + n] = numpy.frombuffer(payload, dtype=numpy.int8).reshape(n, dims)
            rowids[pos : pos + n] = numpy.fromiter((int(r[0]) for r in valid), dtype=numpy.int64, count=n)
            pos += n
        if pos != ann_rows:
            matrix, rowids = numpy.ascontiguousarray(matrix[:pos]), numpy.ascontiguousarray(rowids[:pos])
        nbytes = int(matrix.nbytes + rowids.nbytes)
        entry = _CachedSegment(matrix, rowids, nbytes)
        return entry if _SEGMENT_CACHE.put(key, entry, nbytes, ANN_SEGMENT_CACHE_MAX_BYTES) else None


def _manifest_cache_context(
    current: Path, connection: sqlite3.Connection, canonical_counter: int, dimensions: int,
) -> tuple[tuple[Any, ...], list[tuple[str, tuple[Any, ...]]]] | None:
    try:
        resolved = current.resolve()
        st = resolved.stat()
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'").fetchone():
            specs = []
            for i, b in enumerate(_manifest_segment_bindings(connection)):
                sp = (resolved.parent / b.name).resolve()
                sst = sp.stat()
                specs.append((f"s{i}", (sp, sst.st_size, sst.st_mtime_ns, b.sha256, dimensions)))
        elif connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'bursts'").fetchone():
            specs = [("", (resolved, st.st_size, st.st_mtime_ns, "", dimensions))]
        else:
            return None
    except OSError:
        return None
    return (resolved, st.st_size, st.st_mtime_ns, canonical_counter, tuple(k for _, k in specs)), specs


def _build_allowed_mask(
    connection: sqlite3.Connection, segment_specs: list[tuple[str, tuple[Any, ...]]],
    segments: list[_CachedSegment], seg_conditions: list[str], parameters: list[Any],
) -> tuple[int, tuple[Any | None, ...], int]:
    numpy, seg_count, masks, total_eligible = _numpy(), len(segments), [], 0
    for idx, ((alias, _), seg) in enumerate(zip(segment_specs, segments)):
        prefix = f"{alias}." if alias else ""
        conds = [
            "b.vector_blob IS NOT NULL",
            *seg_conditions,
            *(
                f"NOT EXISTS (SELECT 1 FROM s{later}.updated_anchors u WHERE u.artifact_uri = b.anchor_artifact_uri)"
                for later in range(idx + 1, seg_count)
            ),
        ]
        matched = connection.execute(
            f"SELECT b.rowid FROM {prefix}bursts b WHERE " + " AND ".join(conds), parameters,
        ).fetchall()
        total_eligible, n = total_eligible + len(matched), len(seg.rowids)
        if n == 0 or not matched:
            masks.append(None if n == 0 else numpy.zeros(n, dtype=numpy.bool_))
            continue
        ids = numpy.fromiter((int(r[0]) for r in matched), dtype=numpy.int64, count=len(matched))
        pos = numpy.searchsorted(seg.rowids, ids)
        mask = numpy.zeros(n, dtype=numpy.bool_)
        mask[pos[(pos < n) & (seg.rowids[numpy.minimum(pos, n - 1)] == ids)]] = True
        masks.append(None if mask.all() else mask)
    return total_eligible, tuple(masks), sum(int(m.nbytes) for m in masks if m is not None)


def _row_repeat_key(row: sqlite3.Row) -> tuple[str, ...]:
    return repeat_dedup_key(
        row["parent_artifact_id"], row["entity"], row["parent_title"],
        row["author_id"], row["author_name"], row["text_content"],
        representation_kind=str(row["representation_kind"] or ""), unique_id=row["anchor_artifact_uri"],
    )


def _collapse_scored_ann(
    scores: Any, ids: Any, candidate_limit: int, fetch_rows: Any,
) -> list[sqlite3.Row]:
    """Walk int8 candidates by descending score, keeping at most 5 newest copies per repeat key."""
    if not len(scores) or candidate_limit <= 0:
        return []
    total_n = min(len(scores), MAX_EXACT_REPEAT_SCAN)
    k_step = min(total_n, max(candidate_limit, 1024))
    scanned, key_counts, winners, pos = 0, {}, [], 0
    while len(winners) < candidate_limit and scanned < MAX_EXACT_REPEAT_SCAN and pos < total_n:
        cap = MAX_EXACT_REPEAT_SCAN - scanned
        end = min(total_n, pos + min(k_step, cap))
        while end < total_n and end - pos < cap and scores[end] == scores[end - 1]:
            end += 1
        band_ids, band_scores, pos = [ids[i] for i in range(pos, end)], [float(scores[i]) for i in range(pos, end)], end
        scanned += len(band_ids)
        fetched, i, n = fetch_rows(band_ids), 0, len(band_ids)
        while i < n and len(winners) < candidate_limit:
            j = i + 1
            while j < n and band_scores[j] == band_scores[i]:
                j += 1
            group = [fetched[band_ids[p]] for p in range(i, j) if band_ids[p] in fetched]
            if len(group) > 1:
                group.sort(key=lambda r: (str(r["started_at"] or ""), str(r["burst_id"])), reverse=True)
            for row in group:
                if (cnt := key_counts.get(rkey := _row_repeat_key(row), 0)) < MAX_EXACT_REPEAT_COPIES:
                    key_counts[rkey] = cnt + 1
                    winners.append(row)
                    if len(winners) >= candidate_limit:
                        break
            i = j
    return winners


def _fetch_segment_rows(
    connection: sqlite3.Connection, segment_specs: list[tuple[str, tuple[Any, ...]]],
    encoded_ids: list[Any], columns: str,
) -> dict[int, sqlite3.Row]:
    by_seg: dict[int, list[tuple[int, int]]] = {}
    for enc in encoded_ids:
        key = int(enc)
        by_seg.setdefault(key >> 40, []).append((key & ((1 << 40) - 1), key))
    out: dict[int, sqlite3.Row] = {}
    for si, pairs in by_seg.items():
        prefix, rid_to_enc = (f"{segment_specs[si][0]}." if segment_specs[si][0] else ""), dict(pairs)
        rids = list(rid_to_enc)
        for start in range(0, len(rids), 500):
            batch = rids[start : start + 500]
            ph = ", ".join("?" for _ in batch)
            for r in connection.execute(f"SELECT rowid, {columns} FROM {prefix}bursts WHERE rowid IN ({ph})", batch):
                out[rid_to_enc[int(r[0])]] = r
    return out


def _scope_conditions(scope: ArtifactScope) -> tuple[list[str], list[str], list[Any], tuple[Any, ...]]:
    view_conds, seg_conds, params = ["1 = 1"], [], []
    def _add(cond: str, *vals: Any) -> None:
        view_conds.append(cond)
        seg_conds.append(cond)
        params.extend(vals)
    if scope.source is not None:
        _add("b.source = ?", scope.source)
    if scope.source_instance is not None:
        _add("b.source_instance = ?", scope.source_instance)
    if (author_name := getattr(scope, "author_name", None)) is not None:
        view_conds.append("b.burst_id IN (SELECT burst_id FROM bursts WHERE author_name = ? COLLATE NOCASE)")
        seg_conds.append("b.author_name = ? COLLATE NOCASE")
        params.append(author_name)
    meeting_scope = scope.entities == ("meeting",)
    if scope.entities:
        _add("b.meeting_artifact_uri IS NOT NULL") if meeting_scope else _add(
            f"b.entity IN ({', '.join('?' for _ in scope.entities)})", *scope.entities
        )
    if (parent := scope.parent) is not None:
        parent = parse_artifact_uri(parent)[1] if parent.startswith("artifact://") else parent
        _add("b.parent_artifact_id = ?", parent)
    date_from = _utc_iso(scope.date_from) if scope.date_from is not None else None
    if date_from is not None:
        _add("b.meeting_occurred_at >= ?" if meeting_scope else "b.started_at >= ?", date_from)
    date_to = _utc_iso(scope.date_to) if scope.date_to is not None else None
    if date_to is not None:
        _add("b.meeting_occurred_at <= ?" if meeting_scope else "b.ended_at <= ?", date_to)
    key = (
        scope.source, scope.source_instance, author_name if isinstance(author_name, str) else None,
        tuple(scope.entities), parent, date_from, date_to,
    )
    return view_conds, seg_conds, params, key


@lru_cache(maxsize=16)
def _query_provider(name: str, model: str, dimensions: int) -> Any:
    """Keep the query model warm inside each supervised worker process."""
    return resolve_provider(name, model=model, dimensions=dimensions)


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _dense_query_vector(
    vector: dict[int, float], dimensions: int
) -> Any | None:
    numpy = _numpy()
    if numpy is None:
        return None
    dense = numpy.zeros(dimensions, dtype=numpy.float32)
    for index, value in vector.items():
        if 0 <= index < dimensions:
            dense[index] = value
    return dense


def _vector_blob_score(
    query_vector: dict[int, float],
    query_dense: Any | None,
    payload: bytes,
) -> float:
    numpy = _numpy()
    if numpy is None or query_dense is None:
        return cosine_sparse(query_vector, decode_vector(payload))
    values = numpy.frombuffer(payload, dtype=_NUMPY_VECTOR_DTYPE)
    if not len(values):
        return 0.0
    stored = values["value"].astype(numpy.float32, copy=False)
    norm = float(numpy.linalg.norm(stored))
    if norm == 0:
        return 0.0
    return float(numpy.dot(query_dense[values["index"]], stored) / norm)


def _vector_block_scores(
    query_vector: dict[int, float],
    query_dense: Any | None,
    rows: list[sqlite3.Row],
    dimensions: int,
) -> list[float]:
    """Score a dense provider block in NumPy and preserve sparse fallback behavior."""
    numpy = _numpy()
    payloads = [bytes(row["vector_blob"]) for row in rows]
    expected_bytes = dimensions * numpy.dtype(_NUMPY_VECTOR_DTYPE).itemsize if numpy else 0
    if (
        numpy is None
        or query_dense is None
        or dimensions <= 0
        or not payloads
        or any(len(payload) != expected_bytes for payload in payloads)
    ):
        return [
            _vector_blob_score(query_vector, query_dense, payload)
            for payload in payloads
        ]
    encoded = numpy.frombuffer(b"".join(payloads), dtype=_NUMPY_VECTOR_DTYPE).reshape(
        len(rows), dimensions
    )
    values = encoded["value"].astype(numpy.float32, copy=False)
    norms = numpy.linalg.norm(values, axis=1)
    query_norm = float(numpy.linalg.norm(query_dense))
    denominators = norms * query_norm
    scores = numpy.divide(
        values @ query_dense,
        denominators,
        out=numpy.zeros(len(rows), dtype=numpy.float32),
        where=denominators != 0,
    )
    return [float(value) for value in scores]


def _attach_segments(connection: sqlite3.Connection, segments: list[Path]) -> None:
    for number, segment_path in enumerate(segments):
        uri = segment_path.resolve().as_uri() + "?mode=ro"
        connection.execute(f"ATTACH DATABASE ? AS s{number}", (uri,))
    # Later segments replace an anchor completely, including deletion tombstones.
    # Readers pin only the small manifest; its immutable segments never change.
    for table, anchor in (
        ("bursts", "r.anchor_artifact_uri"),
        ("vector_candidates", "r.anchor_artifact_uri"),
        ("representation_coverage", "r.artifact_uri"),
        ("representation_dependencies", "b.anchor_artifact_uri"),
    ):
        parts = []
        for number in range(len(segments)):
            join = (f" JOIN s{number}.bursts b USING(burst_id)"
                    if table == "representation_dependencies" else "")
            conditions = [
                f"NOT EXISTS (SELECT 1 FROM s{later}.updated_anchors u "
                f"WHERE u.artifact_uri = {anchor})"
                for later in range(number + 1, len(segments))
            ]
            compact = table == "vector_candidates"
            if compact:
                # An outer count over the full UNION view reads vector_blob
                # from every arm. Project only covered columns after checking
                # vector eligibility inside each arm; preserve all tombstones.
                conditions.insert(0, "r.vector_blob IS NOT NULL")
            where = " WHERE " + " AND ".join(conditions) if conditions else ""
            projection = ", ".join(f"r.{column}" for column in _ANN_SCAN_COLUMNS) if compact else "r.*"
            source_table = "bursts" if compact else table
            parts.append(f"SELECT {projection} FROM s{number}.{source_table} r{join}{where}")
        connection.execute(f"CREATE TEMP VIEW {table} AS " + " UNION ALL ".join(parts))
    connection.execute(
        "CREATE TEMP VIEW updated_anchors_union AS "
        + " UNION ".join(f"SELECT artifact_uri FROM s{number}.updated_anchors" for number in range(len(segments)))
    )


def _connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    path = require_local_database_path(path)
    if read_only:
        connection = sqlite3.connect(
            f"file:{path.resolve().as_posix()}?mode=ro",
            uri=True,
            factory=ClosingSQLiteConnection,
        )
    else:
        connection = sqlite3.connect(path, factory=ClosingSQLiteConnection)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'"
    ).fetchone():
        names = [str(row[0]) for row in connection.execute(
            "SELECT path FROM vector_segments ORDER BY ordinal"
        )]
        for binding in _manifest_segment_bindings(connection):
            if Path(binding.name).name != binding.name:
                connection.close()
                raise ValueError("The vector segment path is not valid.")
            try:
                valid = _verify_segment(path.parent / binding.name, binding)
            except BaseException:
                connection.close()
                raise
            if not valid:
                connection.close()
                raise ValueError("The vector segment integrity check failed.")
        if not 1 <= len(names) <= MAX_SEGMENT_FANOUT:
            connection.close()
            raise ValueError("The vector segment count is not valid.")
        segment_paths: list[Path] = []
        for name in names:
            if Path(name).name != name or not name.startswith("artifact-segment-"):
                connection.close()
                raise ValueError("The vector segment path is not valid.")
            segment_paths.append(path.parent / name)
        _attach_segments(connection, segment_paths)
    elif connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'bursts'").fetchone():
        connection.execute(
            "CREATE TEMP VIEW vector_candidates AS SELECT " + ", ".join(_ANN_SCAN_COLUMNS)
            + " FROM bursts WHERE vector_blob IS NOT NULL"
        )
    return connection


def _schema_matches(path: Path) -> bool:
    try:
        with _connect(path, read_only=True) as connection:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone()
            return bool(row and int(row[0]) == ARTIFACT_VECTOR_SCHEMA_VERSION)
    except (OSError, sqlite3.DatabaseError, TypeError, ValueError):
        return False


def current_artifact_index_path(settings: Settings) -> Path | None:
    from ai_memory_mcp.generation import generation_component_path

    # Validate the index root even when it has no snapshot to inspect.
    require_local_database_path(settings.state_dir / "artifact-index.sqlite")
    generated = generation_component_path(settings, "artifact_snapshot")
    if generated is not None and _schema_matches(generated):
        return generated
    pointer = settings.artifact_pointer_path
    if pointer.is_file():
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
            candidate = settings.state_dir / payload["snapshot"]
            if candidate.is_file() and _schema_matches(candidate):
                return candidate
        except (json.JSONDecodeError, KeyError, OSError, TypeError):
            pass
    snapshots = sorted(
        settings.state_dir.glob("artifact-index-*.sqlite"),
        reverse=True,
    )
    return next((path for path in snapshots if _schema_matches(path)), None)


def _metadata(path: Path) -> dict[str, str]:
    with _connect(path, read_only=True) as connection:
        return {
            str(row["key"]): str(row["value"])
            for row in connection.execute("SELECT key, value FROM metadata")
        }


def _canonical_change_counter(settings: Settings) -> int:
    with connect_artifact_db(
        settings.artifact_db,
        read_only=True,
    ) as connection:
        row = connection.execute(
            "SELECT value FROM artifact_metadata WHERE key = 'change_counter'"
        ).fetchone()
    if row is None:
        raise RuntimeError("The artifact database has no change counter.")
    return int(row[0])


def _observed_bounds(settings: Settings) -> tuple[str, str]:
    with connect_artifact_db(settings.artifact_db, read_only=True) as connection:
        row = connection.execute(
            "SELECT min(occurred_at), max(occurred_at) FROM artifacts "
            "WHERE entity IN ('message', 'transcript', 'transcript-cue') "
            "AND deleted_at IS NULL AND redacted_at IS NULL "
            "AND last_event_id != ''"
        ).fetchone()
    return str(row[0] or ""), str(row[1] or "")


def _participant_names(payload_json: str) -> tuple[str, ...]:
    try:
        payload = json.loads(payload_json)
    except (json.JSONDecodeError, TypeError):
        return ()
    participants = payload.get("participants", []) if isinstance(payload, dict) else []
    if not isinstance(participants, list):
        return ()
    return tuple(
        str(participant.get("name") or "")
        for participant in participants
        if isinstance(participant, dict) and participant.get("name")
    )


def _payload_signals(payload_json: str) -> tuple[str, tuple[str, ...], bool]:
    try:
        payload = json.loads(payload_json)
    except (json.JSONDecodeError, TypeError):
        return "", (), False
    if not isinstance(payload, dict):
        return "", (), False
    reactions = payload.get("reactions", [])
    links = payload.get("links", [])
    has_attachment_link = bool(
        isinstance(links, list)
        and any(
            isinstance(link, dict)
            and isinstance(link.get("target"), dict)
            and link["target"].get("entity") == "attachment"
            for link in links
        )
    )
    return (
        str(payload.get("classification") or ""),
        tuple(str(value) for value in reactions) if isinstance(reactions, list) else (),
        bool(payload.get("object")) or has_attachment_link,
    )


def _context_neighbor_ids(
    connection: sqlite3.Connection, anchor_ids: set[str]
) -> set[str]:
    neighbors: set[str] = set()
    for anchor_id in anchor_ids:
        anchor = connection.execute(
            "SELECT * FROM artifact_source_order WHERE artifact_id = ?",
            (anchor_id,),
        ).fetchone()
        if anchor is None or anchor["parent_artifact_id"] is None:
            continue
        if anchor["entity"] not in {"message", "transcript-cue", "transcript"}:
            continue
        for comparison, direction in (("<", "DESC"), (">", "ASC")):
            rows = connection.execute(
                "SELECT artifact_id FROM artifact_source_order "
                "WHERE parent_artifact_id = ? AND entity = ? AND active = 1 "
                f"AND (order_group, order_value, artifact_id) {comparison} (?, ?, ?) "
                f"ORDER BY order_group {direction}, order_value {direction}, artifact_id {direction} LIMIT 2",
                (anchor["parent_artifact_id"], anchor["entity"], anchor["order_group"], anchor["order_value"], anchor_id),
            )
            neighbors.update(str(row[0]) for row in rows)
    return neighbors


def _rows_for_ids(
    connection: sqlite3.Connection,
    sql_template: str,
    ids: Iterable[str],
) -> Iterator[sqlite3.Row]:
    unique_ids = sorted(set(ids))
    if not unique_ids:
        return
    # Changed containers can expand to tens of thousands of descendants.
    # Bound each ID-only query below SQLite's runtime limit and the older 999 cap.
    batch_size = min(
        900,
        connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER),
    )
    if batch_size < 1:
        raise RuntimeError("SQLite does not allow bound query parameters.")
    for offset in range(0, len(unique_ids), batch_size):
        batch = unique_ids[offset : offset + batch_size]
        placeholders = ", ".join("?" for _ in batch)
        yield from connection.execute(
            sql_template.format(ids=placeholders),
            batch,
        )


def _conversations_with_stale_children(
    connection: sqlite3.Connection,
    changed_ids: set[str],
    current_index: Path | None,
) -> set[str]:
    """Return changed active conversations whose child bursts are out of date.

    The previous derived snapshot records the parent title of each burst. A
    conversation fans out when that title differs from the canonical title,
    or when the snapshot has no coverage for its active children because an
    earlier deletion or redaction removed them.
    """
    active = {
        str(row["artifact_id"]): str(row["title"] or "")
        for row in _rows_for_ids(
            connection,
            "SELECT artifact_id, title FROM artifacts WHERE artifact_id IN ({ids}) "
            "AND entity = 'conversation' AND deleted_at IS NULL AND redacted_at IS NULL",
            changed_ids,
        )
    }
    if not active or current_index is None or not current_index.is_file():
        return set()
    stale: set[str] = set()
    with _connect(current_index, read_only=True) as derived:
        for conversation_id, title in active.items():
            # Use only indexed lookups. A scan of the burst table reads every
            # vector in a multi-GiB segment.
            sample_uris = [
                str(row[0])
                for direction in ("ASC", "DESC")
                for row in derived.execute(
                    "SELECT artifact_uri FROM representation_coverage "
                    "WHERE parent_artifact_id = ? AND state = 'indexed' "
                    f"ORDER BY artifact_uri {direction} LIMIT 1",
                    (conversation_id,),
                )
            ]
            indexed_titles = {
                str(row[0])
                for uri in dict.fromkeys(sample_uris)
                for row in derived.execute(
                    "SELECT parent_title FROM bursts WHERE anchor_artifact_uri = ? "
                    "AND parent_artifact_id = ?",
                    (uri, conversation_id),
                )
            }
            if indexed_titles and indexed_titles != {title}:
                stale.add(conversation_id)
                continue
            covered = derived.execute(
                "SELECT 1 FROM representation_coverage WHERE parent_artifact_id = ? LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if covered is not None:
                continue
            # Restored after deletion or redaction: unchanged children need
            # their representations again. A new conversation also matches,
            # and its children are new records in this same change set.
            has_active_child = connection.execute(
                "SELECT 1 FROM artifacts WHERE parent_artifact_id = ? "
                "AND deleted_at IS NULL AND redacted_at IS NULL "
                "AND last_event_id != '' "
                "AND entity IN ('message', 'transcript-cue', 'transcript') LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if has_active_child is not None:
                stale.add(conversation_id)
    return stale


def _load_records(
    settings: Settings,
    previous_counter: int | None = None,
    current_index: Path | None = None,
) -> tuple[int, set[str] | None, list[ArtifactBurstRecord]]:
    records: list[ArtifactBurstRecord] = []
    with connect_artifact_db(
        settings.artifact_db,
        read_only=True,
    ) as connection:
        connection.execute("BEGIN")
        counter_row = connection.execute(
            "SELECT value FROM artifact_metadata WHERE key = 'change_counter'"
        ).fetchone()
        if counter_row is None:
            raise RuntimeError("The artifact database has no change counter.")
        change_counter = int(counter_row[0])
        selected_anchors: set[str] | None = None
        record_ids: set[str] | None = None
        if previous_counter is not None and previous_counter != change_counter:
            journal_rows = connection.execute(
                "SELECT artifact_id, affected_parent_id, operation "
                "FROM artifact_change_journal "
                "WHERE revision > ? AND revision <= ? "
                "ORDER BY revision, ordinal",
                (previous_counter, change_counter),
            ).fetchall()
            has_redaction = any(
                str(row["operation"]) == "redact" for row in journal_rows
            )
            if has_redaction:
                # Redaction must scrub redacted text from active immutable
                # segments rather than hiding it behind a delta tombstone.
                selected_anchors = None
                record_ids = None
            elif journal_rows:
                changed_ids = {str(row["artifact_id"]) for row in journal_rows}
                affected_ids = {
                    str(row["affected_parent_id"]) for row in journal_rows
                }
                selected_ids = set(changed_ids)
                selected_ids.update(affected_ids)
                searchable = {
                    str(row["artifact_id"])
                    for row in _rows_for_ids(
                        connection,
                        "SELECT artifact_id FROM artifacts WHERE artifact_id IN ({ids}) "
                        "AND entity IN ('message', 'transcript-cue', 'transcript')",
                        selected_ids,
                    )
                }
                # Expand container descendants only when the container was deleted/redacted
                # or is a meeting (whose title/date propagates to transcript cues).
                # Active conversation metadata updates do not invalidate unchanged child messages.
                containers = {
                    str(row["artifact_id"])
                    for row in _rows_for_ids(
                        connection,
                        "SELECT artifact_id FROM artifacts WHERE artifact_id IN ({ids}) "
                        "AND (entity = 'meeting' OR (entity = 'conversation' "
                        "AND (deleted_at IS NOT NULL OR redacted_at IS NOT NULL)))",
                        changed_ids,
                    )
                }
                # An active conversation also fans out when a rendered field of its
                # children changed: the title, or a restore after deletion or
                # redaction. A source_updated_at-only update re-embeds nothing.
                containers.update(
                    _conversations_with_stale_children(
                        connection,
                        changed_ids,
                        current_index,
                    )
                )
                for container in containers:
                    searchable.update(
                        str(row[0])
                        for row in connection.execute(
                            "WITH RECURSIVE descendants(artifact_id) AS ("
                            "SELECT artifact_id FROM artifacts WHERE parent_artifact_id = ? "
                            "UNION SELECT child.artifact_id FROM artifacts AS child "
                            "JOIN descendants ON child.parent_artifact_id = descendants.artifact_id) "
                            "SELECT artifact_id FROM artifacts WHERE artifact_id IN descendants "
                            "AND entity IN ('message', 'transcript-cue', 'transcript')",
                            (container,),
                        )
                    )
                # A reply target can change the searchable context of its replies.
                if changed_ids:
                    searchable.update(
                        str(row[0])
                        for row in _rows_for_ids(
                            connection,
                            "SELECT source_artifact_id FROM artifact_links "
                            "WHERE target_artifact_id IN ({ids}) "
                            "AND relation IN ('reply', 'reply-to', 'in-reply-to')",
                            changed_ids,
                        )
                    )
                if current_index is not None and current_index.is_file():
                    changed_uris = []
                    for artifact_id in changed_ids:
                        entity_row = connection.execute(
                            "SELECT entity FROM artifacts WHERE artifact_id = ?",
                            (artifact_id,),
                        ).fetchone()
                        if entity_row is not None:
                            changed_uris.append(
                                artifact_uri(str(entity_row[0]), artifact_id)
                            )
                    if changed_uris:
                        with _connect(current_index, read_only=True) as derived:
                            searchable.update(
                                parse_artifact_uri(str(row[0]))[1]
                                for row in _rows_for_ids(
                                    derived,
                                    "SELECT DISTINCT b.anchor_artifact_uri "
                                    "FROM representation_dependencies AS dependency "
                                    "JOIN bursts AS b USING(burst_id) "
                                    "WHERE dependency.artifact_uri IN ({ids})",
                                    changed_uris,
                                )
                            )
                # New records have no stored dependencies yet. Their direct
                # neighbors still need new context after an append or insertion.
                searchable.update(_context_neighbor_ids(connection, changed_ids))
                record_ids = set(searchable)
                neighbor_ids = _context_neighbor_ids(connection, searchable)
                # These rows supply context for affected anchors. Rebuilding
                # them would require another ring and would erase outer context.
                record_ids.update(neighbor_ids)
                selected_anchors = {
                    artifact_uri(str(row["entity"]), str(row["artifact_id"]))
                    for row in _rows_for_ids(
                        connection,
                        "SELECT artifact_id, entity FROM artifacts "
                        "WHERE artifact_id IN ({ids})",
                        searchable,
                    )
                }
                if record_ids:
                    record_ids.update(
                        str(row[0])
                        for row in _rows_for_ids(
                            connection,
                            "SELECT target_artifact_id FROM artifact_links "
                            "WHERE source_artifact_id IN ({ids}) "
                            "AND relation IN ('reply', 'reply-to', 'in-reply-to')",
                            record_ids,
                        )
                    )
            else:
                # A missing journal range indicates legacy or damaged metadata.
                # Rebuild fully instead of advancing incomplete coverage.
                selected_anchors = None
                record_ids = None
        if record_ids is not None:
            connection.execute(
                "CREATE TEMP TABLE selected_vector_records("
                "artifact_id TEXT PRIMARY KEY)"
            )
            connection.executemany(
                "INSERT INTO selected_vector_records VALUES (?)",
                ((value,) for value in sorted(record_ids)),
            )
        parent_filter = (
            "AND child.artifact_id IN (SELECT artifact_id FROM selected_vector_records)"
            if record_ids is not None
            else ""
        )
        rows = connection.execute(
            f"""
            SELECT child.*, parent.title AS parent_title,
                   parent.payload_json AS parent_payload_json,
                   (
                       SELECT batch_event.ordinal
                       FROM artifact_batch_events AS batch_event
                       WHERE batch_event.event_id = child.last_event_id
                       ORDER BY batch_event.batch_id, batch_event.ordinal
                       LIMIT 1
                   ) AS import_ordinal,
                   (
                       WITH RECURSIVE lineage(
                           artifact_id, entity, parent_artifact_id, depth
                       ) AS (
                           SELECT child.artifact_id, child.entity,
                                  child.parent_artifact_id, 0
                           UNION ALL
                           SELECT ancestor.artifact_id, ancestor.entity,
                                  ancestor.parent_artifact_id, lineage.depth + 1
                           FROM artifacts AS ancestor
                           JOIN lineage
                             ON ancestor.artifact_id = lineage.parent_artifact_id
                           WHERE lineage.depth < 8
                             AND ancestor.deleted_at IS NULL
                             AND ancestor.redacted_at IS NULL
                       )
                       SELECT artifact_id FROM lineage
                       WHERE entity = 'meeting' ORDER BY depth LIMIT 1
                   ) AS meeting_artifact_id,
                   (
                       WITH RECURSIVE lineage(
                           artifact_id, entity, parent_artifact_id,
                           occurred_at, depth
                       ) AS (
                           SELECT child.artifact_id, child.entity,
                                  child.parent_artifact_id, child.occurred_at, 0
                           UNION ALL
                           SELECT ancestor.artifact_id, ancestor.entity,
                                  ancestor.parent_artifact_id,
                                  ancestor.occurred_at, lineage.depth + 1
                           FROM artifacts AS ancestor
                           JOIN lineage
                             ON ancestor.artifact_id = lineage.parent_artifact_id
                           WHERE lineage.depth < 8
                             AND ancestor.deleted_at IS NULL
                             AND ancestor.redacted_at IS NULL
                       )
                       SELECT occurred_at FROM lineage
                       WHERE entity = 'meeting' ORDER BY depth LIMIT 1
                   ) AS meeting_occurred_at,
                   (
                       SELECT link.target_artifact_id
                       FROM artifact_links AS link
                       WHERE link.source_artifact_id = child.artifact_id
                         AND link.relation IN ('reply', 'reply-to', 'in-reply-to')
                       ORDER BY CASE link.relation
                           WHEN 'reply-to' THEN 0
                           WHEN 'in-reply-to' THEN 1
                           ELSE 2
                       END, link.target_artifact_id
                       LIMIT 1
                   ) AS reply_target_artifact_id,
                   EXISTS(
                       SELECT 1 FROM artifact_object_links AS object_link
                       WHERE object_link.artifact_id = child.artifact_id
                   ) AS has_object,
                   EXISTS(
                       SELECT 1
                       FROM artifacts AS attachment
                       WHERE attachment.parent_artifact_id = child.artifact_id
                         AND attachment.entity = 'attachment'
                         AND attachment.deleted_at IS NULL
                         AND attachment.redacted_at IS NULL
                         AND attachment.last_event_id != ''
                   ) AS has_attachment_child
            FROM artifacts AS child
            JOIN artifacts AS parent
              ON parent.artifact_id = child.parent_artifact_id
            WHERE (
                    child.entity IN ('message', 'transcript-cue')
                    OR (
                        child.entity = 'transcript'
                        AND NOT EXISTS(
                            SELECT 1 FROM artifacts AS cue
                            WHERE cue.parent_artifact_id = child.artifact_id
                              AND cue.entity = 'transcript-cue'
                              AND cue.deleted_at IS NULL
                              AND cue.redacted_at IS NULL
                              AND cue.last_event_id != ''
                        )
                    )
                  )
              AND child.deleted_at IS NULL AND child.redacted_at IS NULL
              AND child.last_event_id != ''
              AND parent.deleted_at IS NULL AND parent.redacted_at IS NULL
              AND {active_ancestor_predicate("child")}
              {parent_filter}
            ORDER BY child.parent_artifact_id, child.artifact_id
            """
        ).fetchall()
        for row in rows:
            classification, reactions, attachment = _payload_signals(
                str(row["payload_json"])
            )
            position, relative_start, relative_end = _position_signals(
                str(row["payload_json"]),
                entity=str(row["entity"]),
                source_sequence=(
                    int(row["source_sequence"])
                    if row["source_sequence"] is not None
                    else None
                ),
                import_ordinal=(
                    int(row["import_ordinal"])
                    if row["import_ordinal"] is not None
                    else None
                ),
                occurred_at=row["occurred_at"],
            )
            records.append(
                ArtifactBurstRecord(
                    artifact_id=str(row["artifact_id"]),
                    artifact_uri=artifact_uri(
                        str(row["entity"]),
                        str(row["artifact_id"]),
                    ),
                    parent_artifact_id=str(row["parent_artifact_id"]),
                    parent_title=str(row["parent_title"] or ""),
                    source=str(row["source"]),
                    source_instance=str(row["source_instance"]),
                    entity=str(row["entity"]),
                    author_id=str(row["author_id"]),
                    author_name=str(row["author_name"]),
                    participant_names=_participant_names(
                        str(row["parent_payload_json"])
                    ),
                    occurred_at=row["occurred_at"],
                    source_position=position,
                    relative_start_ms=relative_start,
                    relative_end_ms=relative_end,
                    reply_target_artifact_id=(
                        str(row["reply_target_artifact_id"])
                        if row["reply_target_artifact_id"] is not None
                        else None
                    ),
                    source_revision=str(row["last_event_id"]),
                    meeting_artifact_id=(
                        str(row["meeting_artifact_id"])
                        if row["meeting_artifact_id"] is not None
                        else None
                    ),
                    meeting_occurred_at=row["meeting_occurred_at"],
                    text=str(row["text_content"]),
                    classification=classification,
                    reactions=reactions,
                    attachment_link=(
                        bool(row["has_object"])
                        or bool(row["has_attachment_child"])
                        or attachment
                    ),
                )
            )
        connection.rollback()
    return change_counter, selected_anchors, records


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE updated_anchors (artifact_uri TEXT PRIMARY KEY);
        CREATE TABLE bursts (
            burst_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            source_instance TEXT NOT NULL,
            entity TEXT NOT NULL,
            parent_artifact_id TEXT NOT NULL,
            parent_title TEXT NOT NULL,
            author_id TEXT NOT NULL,
            author_name TEXT NOT NULL,
            first_artifact_uri TEXT NOT NULL,
            last_artifact_uri TEXT NOT NULL,
            started_at TEXT,
            ended_at TEXT,
            record_count INTEGER NOT NULL,
            representation_kind TEXT NOT NULL,
            representation_version INTEGER NOT NULL,
            anchor_artifact_uri TEXT NOT NULL,
            dependencies_json TEXT NOT NULL,
            dependency_digest TEXT NOT NULL,
            segment_start INTEGER NOT NULL,
            segment_end INTEGER NOT NULL,
            source_position INTEGER,
            relative_start_ms INTEGER,
            relative_end_ms INTEGER,
            exclusion_reason TEXT NOT NULL,
            meeting_artifact_uri TEXT,
            meeting_occurred_at TEXT,
            text_content TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            embed INTEGER NOT NULL CHECK(embed IN (0, 1)),
            vector_blob BLOB,
            ann_vector BLOB
        );
        CREATE INDEX bursts_scope_idx
            ON bursts(source, source_instance, entity, started_at, burst_id);
        CREATE INDEX bursts_anchor_idx
            ON bursts(anchor_artifact_uri, representation_kind, segment_start);
        CREATE INDEX IF NOT EXISTS idx_bursts_author_name
            ON bursts(author_name COLLATE NOCASE);
        CREATE TABLE representation_dependencies (
            burst_id TEXT NOT NULL REFERENCES bursts(burst_id) ON DELETE CASCADE,
            artifact_uri TEXT NOT NULL,
            PRIMARY KEY(burst_id, artifact_uri)
        );
        CREATE INDEX representation_dependency_idx
            ON representation_dependencies(artifact_uri, burst_id);
        CREATE TABLE representation_coverage (
            artifact_uri TEXT PRIMARY KEY,
            parent_artifact_id TEXT NOT NULL,
            state TEXT NOT NULL,
            reason TEXT NOT NULL,
            segment_count INTEGER NOT NULL,
            missing_absolute_time INTEGER NOT NULL CHECK(missing_absolute_time IN (0, 1))
        );
        CREATE INDEX representation_coverage_parent_idx
            ON representation_coverage(parent_artifact_id, state, artifact_uri);
        """
    )


def _create_ann_scan_index(connection: sqlite3.Connection) -> None:
    # Candidate counting and int8 scanning must not read source text or full
    # vectors. Include every scope and tombstone key used by the segment view.
    connection.execute(
        "CREATE INDEX bursts_ann_scan_idx ON bursts(" + ", ".join(_ANN_SCAN_COLUMNS) + ") "
        "WHERE vector_blob IS NOT NULL"
    )


def _burst_digest(burst: ArtifactBurst) -> str:
    payload = {
        "burst_id": burst.burst_id,
        "source": burst.source,
        "source_instance": burst.source_instance,
        "entity": burst.entity,
        "parent_artifact_id": burst.parent_artifact_id,
        "parent_title": burst.parent_title,
        "author_id": burst.author_id,
        "author_name": burst.author_name,
        "first_artifact_uri": burst.first_artifact_uri,
        "last_artifact_uri": burst.last_artifact_uri,
        "started_at": _utc_iso(burst.started_at) if burst.started_at else None,
        "ended_at": _utc_iso(burst.ended_at) if burst.ended_at else None,
        "record_count": burst.record_count,
        "representation_kind": burst.representation_kind,
        "representation_version": burst.representation_version,
        "anchor_artifact_uri": burst.anchor_artifact_uri,
        "dependencies": burst.dependency_artifact_uris,
        "dependency_digest": burst.dependency_digest,
        "segment_start": burst.segment_start,
        "segment_end": burst.segment_end,
        "source_position": burst.source_position,
        "relative_start_ms": burst.relative_start_ms,
        "relative_end_ms": burst.relative_end_ms,
        "exclusion_reason": burst.exclusion_reason,
        "meeting_artifact_uri": burst.meeting_artifact_uri,
        "meeting_occurred_at": (
            _utc_iso(burst.meeting_occurred_at)
            if burst.meeting_occurred_at else None
        ),
        "text": burst.text,
        "embed": burst.embed,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _insert_burst(
    connection: sqlite3.Connection,
    burst: ArtifactBurst,
    content_sha256: str,
    vector_blob: bytes | None,
    vector: dict[int, float] | None,
    semantic_dimensions: int,
    *,
    ann_vector: bytes | None = None,
) -> None:
    if ann_vector is None and vector is not None:
        ann_vector = quantized_vector(vector, semantic_dimensions)
    connection.execute(
        """
        INSERT INTO bursts(
            burst_id, source, source_instance, entity, parent_artifact_id,
            parent_title, author_id, author_name, first_artifact_uri,
            last_artifact_uri, started_at, ended_at, record_count,
            representation_kind, representation_version, anchor_artifact_uri,
            dependencies_json, dependency_digest, segment_start, segment_end,
            source_position, relative_start_ms, relative_end_ms,
            exclusion_reason, meeting_artifact_uri, meeting_occurred_at, text_content,
            content_sha256, embed, vector_blob, ann_vector
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            burst.burst_id,
            burst.source,
            burst.source_instance,
            burst.entity,
            burst.parent_artifact_id,
            burst.parent_title,
            burst.author_id,
            burst.author_name,
            burst.first_artifact_uri,
            burst.last_artifact_uri,
            _utc_iso(burst.started_at) if burst.started_at else None,
            _utc_iso(burst.ended_at) if burst.ended_at else None,
            burst.record_count,
            burst.representation_kind,
            burst.representation_version,
            burst.anchor_artifact_uri or burst.first_artifact_uri,
            json.dumps(burst.dependency_artifact_uris, ensure_ascii=False),
            burst.dependency_digest,
            burst.segment_start,
            burst.segment_end,
            burst.source_position,
            burst.relative_start_ms,
            burst.relative_end_ms,
            burst.exclusion_reason,
            burst.meeting_artifact_uri,
            _utc_iso(burst.meeting_occurred_at) if burst.meeting_occurred_at else None,
            burst.text,
            content_sha256,
            int(burst.embed),
            vector_blob,
            ann_vector,
        ),
    )
    connection.executemany(
        "INSERT INTO representation_dependencies(burst_id, artifact_uri) "
        "VALUES (?, ?)",
        (
            (burst.burst_id, dependency)
            for dependency in burst.dependency_artifact_uris
        ),
    )


def _publish_pointer(settings: Settings, snapshot: Path) -> None:
    pointer = settings.artifact_pointer_path
    temporary = pointer.with_name(
        f".{pointer.name}.partial-{os.getpid()}-{time.time_ns()}"
    )
    payload = {
        "snapshot": snapshot.name,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": ARTIFACT_VECTOR_SCHEMA_VERSION,
    }
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    deadline = time.monotonic() + POINTER_REPLACE_RETRY_SECONDS
    while True:
        try:
            os.replace(temporary, pointer)
            break
        except PermissionError:
            # Windows scanners can briefly hold the prior pointer after reads.
            # Retry only the atomic replace; the validated snapshot is unchanged.
            if time.monotonic() >= deadline:
                raise
            time.sleep(POINTER_REPLACE_RETRY_INTERVAL_SECONDS)


def _publish_snapshot_no_overwrite(temporary: Path, snapshot: Path) -> None:
    os.link(temporary, snapshot)
    temporary.unlink()


def artifact_segment_names(snapshot: Path) -> list[str]:
    """Read the segment names of one manifest without any integrity check."""
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True,
                         factory=ClosingSQLiteConnection) as connection:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'"
        ).fetchone():
            return []
        names = [str(row[0]) for row in connection.execute(
            "SELECT path FROM vector_segments ORDER BY ordinal"
        )]
    if len(names) > MAX_SEGMENT_FANOUT or any(
        Path(name).name != name or not name.startswith("artifact-segment-")
        for name in names
    ):
        raise ValueError("The vector segment references are not valid.")
    return names


def artifact_segment_paths(snapshot: Path) -> list[Path]:
    """Read manifest references and check each referenced segment."""
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True,
                         factory=ClosingSQLiteConnection) as connection:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'"
        ).fetchone():
            return []
        names = [str(row[0]) for row in connection.execute(
            "SELECT path FROM vector_segments ORDER BY ordinal"
        )]
        bindings = _manifest_segment_bindings(connection)
    if len(names) > MAX_SEGMENT_FANOUT or any(
        Path(name).name != name or not name.startswith("artifact-segment-")
        for name in names
    ):
        raise ValueError("The vector segment references are not valid.")
    for binding in bindings:
        if not _verify_segment(snapshot.parent / binding.name, binding):
            raise ValueError("The vector segment integrity check failed.")
    return [snapshot.parent / name for name in names]


# Segments up to this size get a complete SHA-256 check on each cold start.
FAST_SEGMENT_CHECK_BYTES = 32 * 1024 * 1024
SEGMENT_SAMPLE_BLOCK_BYTES = 64 * 1024
SEGMENT_SAMPLE_INTERIOR_BLOCKS = 8
SEGMENT_BINDINGS_FILE = "segment-bindings.json"
SEGMENT_BINDINGS_SCHEMA = "ai-memory/segment-bindings@1"
_SEGMENT_BINDINGS_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class SegmentBinding:
    name: str
    bytes: int
    sha256: str
    mtime_ns: int | None = None
    sample_sha256: str | None = None


def _manifest_segment_bindings(connection: sqlite3.Connection) -> list[SegmentBinding]:
    columns = {
        str(row[1])
        for row in connection.execute("PRAGMA table_info(vector_segments)")
    }
    # Manifests from earlier releases have no mtime or sample columns.
    extended = {"mtime_ns", "sample_sha256"} <= columns
    query = (
        "SELECT path, bytes, sha256, mtime_ns, sample_sha256 FROM vector_segments"
        if extended
        else "SELECT path, bytes, sha256, NULL, NULL FROM vector_segments"
    )
    return [
        SegmentBinding(
            name=str(row[0]),
            bytes=int(row[1]),
            sha256=str(row[2]),
            mtime_ns=int(row[3]) if row[3] is not None else None,
            sample_sha256=str(row[4]) if row[4] is not None else None,
        )
        for row in connection.execute(query)
    ]


def _segment_full_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _segment_sample_sha256(path: Path, size: int) -> str:
    """Hash the head, the tail, and evenly spaced interior blocks of a file."""
    block = SEGMENT_SAMPLE_BLOCK_BYTES
    offsets = {0, max(0, size - block)}
    for number in range(1, SEGMENT_SAMPLE_INTERIOR_BLOCKS + 1):
        offsets.add((size * number) // (SEGMENT_SAMPLE_INTERIOR_BLOCKS + 1))
    digest = hashlib.sha256(f"{size}:{block}".encode("ascii"))
    with path.open("rb") as stream:
        for offset in sorted(offsets):
            stream.seek(offset)
            digest.update(offset.to_bytes(8, "big"))
            digest.update(stream.read(block))
    return digest.hexdigest()


def _read_recorded_bindings(directory: Path) -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads((directory / SEGMENT_BINDINGS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("schema") != SEGMENT_BINDINGS_SCHEMA:
        return {}
    segments = payload.get("segments")
    return segments if isinstance(segments, dict) else {}


def _record_segment_binding(path: Path, record: dict[str, Any]) -> None:
    """Record verified fields for a segment whose manifest cannot hold them.

    Manifests are immutable. This cache lets an old manifest or a restored
    segment skip a full hash on the next cold start.
    """
    directory = path.parent
    with _SEGMENT_BINDINGS_LOCK:
        segments = {
            name: value
            for name, value in _read_recorded_bindings(directory).items()
            if (directory / name).is_file()
        }
        segments[path.name] = record
        target = directory / SEGMENT_BINDINGS_FILE
        temporary = directory / f".{SEGMENT_BINDINGS_FILE}.partial-{os.getpid()}-{time.time_ns()}"
        try:
            temporary.write_text(
                json.dumps({"schema": SEGMENT_BINDINGS_SCHEMA, "segments": segments},
                           indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, target)
        except OSError:
            # The cache is optional. The next cold start hashes the file again.
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


@lru_cache(maxsize=64)
def _checked_segment(
    path: Path,
    size: int,
    modified_ns: int,
    binding: SegmentBinding,
) -> bool:
    # A file identity (path, size, mtime) is checked once in each process.
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, factory=ClosingSQLiteConnection) as connection:
        for table in ("bursts", "representation_dependencies", "representation_coverage", "updated_anchors"):
            connection.execute(f"SELECT * FROM {table} LIMIT 0")
    if size != binding.bytes:
        return False
    if size <= FAST_SEGMENT_CHECK_BYTES:
        return _segment_full_sha256(path) == binding.sha256
    trusted: list[tuple[int, str]] = []
    if binding.mtime_ns is not None and binding.sample_sha256:
        trusted.append((binding.mtime_ns, binding.sample_sha256))
    recorded = _read_recorded_bindings(path.parent).get(path.name)
    if (
        isinstance(recorded, dict)
        and recorded.get("sha256") == binding.sha256
        and recorded.get("bytes") == size
        and isinstance(recorded.get("mtime_ns"), int)
        and isinstance(recorded.get("sample_sha256"), str)
    ):
        trusted.append((int(recorded["mtime_ns"]), str(recorded["sample_sha256"])))
    sample = _segment_sample_sha256(path, size)
    for trusted_mtime, trusted_sample in trusted:
        if trusted_mtime == modified_ns:
            # Same size and modification time: the sampled blocks must match.
            # A difference proves that the content changed.
            return sample == trusted_sample
    # No recorded fields, or the file has a new modification time. Only a
    # complete hash can prove the content.
    if _segment_full_sha256(path) != binding.sha256:
        return False
    _record_segment_binding(path, {
        "bytes": size,
        "sha256": binding.sha256,
        "mtime_ns": modified_ns,
        "sample_sha256": sample,
    })
    return True


def _verify_segment(path: Path, binding: SegmentBinding) -> bool:
    status = path.stat()
    return _checked_segment(path.resolve(), status.st_size, status.st_mtime_ns, binding)


def _segment_record(path: Path, *, expected: SegmentBinding | None = None) -> tuple[int, str, int, str]:
    """Return (bytes, sha256, mtime_ns, sample_sha256) for a manifest row."""
    status = path.stat()
    if expected is not None:
        if not _verify_segment(path, expected):
            raise ValueError("The vector segment integrity check failed.")
        digest = expected.sha256
    else:
        digest = _segment_full_sha256(path)
    return (
        status.st_size,
        digest,
        status.st_mtime_ns,
        _segment_sample_sha256(path, status.st_size),
    )


def _find_segment_sublist(names: list[str], target: list[str]) -> int:
    limit = len(names) - len(target)
    if not target or limit < 0:
        return -1
    for index in range(limit + 1):
        if names[index:index + len(target)] == target:
            return index
    return -1


def _compacted_prefix(settings: Settings, segments: list[Path]) -> list[Path]:
    try:
        cached = json.loads((settings.state_dir / "artifact-compaction.json").read_text())
        source = cached["source_segments"]
        name = cached["compacted_segment"]
        pos = _find_segment_sublist([path.name for path in segments], source)
        if (pos >= 0 and Path(name).name == name and name.startswith("artifact-segment-")
                and (settings.state_dir / name).is_file()):
            return [*segments[:pos], settings.state_dir / name, *segments[pos + len(source):]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return segments


def _invalidate_compaction_cache(settings: Settings) -> None:
    """Clear cached compaction references when rebuilding a clean base segment."""
    from ai_memory_mcp.generation import _publish_json

    cache_path = settings.state_dir / "artifact-compaction.json"
    if not cache_path.is_file():
        return
    with file_lock(
        settings.state_dir / "generation-retention.lock",
        settings.index_lock_timeout_seconds,
    ):
        _publish_json(
            cache_path,
            {
                "source_segments": [],
                "compacted_segment": None,
            },
        )


def _open_segment_slice(segments: list[Path]) -> sqlite3.Connection:
    connection = sqlite3.connect("file::memory:", uri=True, factory=ClosingSQLiteConnection)
    connection.row_factory = sqlite3.Row
    try:
        _attach_segments(connection, segments)
    except BaseException:
        connection.close()
        raise
    return connection


def _segment_created_at(path: Path) -> float | None:
    try:
        mtime = float(path.stat().st_mtime)
    except OSError:
        return None
    built_at: float | None = None
    try:
        with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, factory=ClosingSQLiteConnection) as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = 'built_at'").fetchone()
            if row and row[0]:
                built_at = datetime.fromisoformat(str(row[0])).timestamp()
    except (OSError, sqlite3.DatabaseError, ValueError, TypeError):
        pass
    return min(mtime, built_at) if built_at is not None else mtime


def _base_replacement_counts(segments: list[Path]) -> tuple[int, int]:
    try:
        with _open_segment_slice(segments) as connection:
            base_anchors = int(connection.execute("SELECT count(*) FROM s0.representation_coverage").fetchone()[0])
            if base_anchors <= 0:
                return 0, 0
            tail_union = " UNION ".join(
                f"SELECT artifact_uri FROM s{number}.updated_anchors"
                for number in range(1, len(segments))
            )
            replaced = int(connection.execute(
                f"SELECT count(*) FROM s0.representation_coverage r WHERE r.artifact_uri IN ({tail_union})"
            ).fetchone()[0])
            return base_anchors, replaced
    except (OSError, sqlite3.DatabaseError, ValueError):
        return 0, 0


def _select_compaction_range(
    segments: list[Path], *, now: float | None = None
) -> tuple[int, int]:
    """Return `[start, end)` to compact: merge small tail tiers before rewriting a large base."""
    count = len(segments)
    if count <= 2:
        return 0, count
    sizes = [path.stat().st_size for path in segments]
    if sizes[0] < COMPACTION_MIN_BASE_BYTES:
        return 0, count
    current_time = time.time() if now is None else now
    for start in range(count - 1):
        anchors, replaced = _base_replacement_counts(segments[start:])
        if not replaced:
            continue
        if start == 0 and replaced >= anchors * COMPACTION_BASE_REWRITE_RATIO:
            return 0, count
        created_at = _segment_created_at(segments[start])
        if created_at is not None and not 0 <= current_time - created_at < COMPACTION_BASE_MAX_AGE_SECONDS:
            return start, count
    for start in range(count - 2, 0, -1):
        if sum(sizes[start:]) < sizes[start - 1] * COMPACTION_BASE_REWRITE_RATIO:
            return start, count
    return 0, count


def _compaction_budget_seconds(total_bytes: int) -> float:
    return max(COMPACTION_MIN_BUDGET_SECONDS, total_bytes / COMPACTION_BYTES_PER_SECOND)


def _compact_segments(settings: Settings, snapshot: Path) -> list[Path]:
    from ai_memory_mcp.generation import _publish_json

    try:
        lock_bytes = sum(path.stat().st_size for path in artifact_segment_paths(snapshot))
    except (OSError, sqlite3.DatabaseError, ValueError):
        lock_bytes = 0
    lock_timeout = _compaction_budget_seconds(lock_bytes) + 10.0
    with file_lock(settings.state_dir / "artifact-compaction.lock", lock_timeout):
        segments = artifact_segment_paths(snapshot)
        reduced = _compacted_prefix(settings, segments)
        if len(reduced) < len(segments):
            return reduced
        start, end = _select_compaction_range(segments)
        selected = segments[start:end]
        started = time.monotonic()
        slice_bytes = sum(path.stat().st_size for path in selected)
        deadline = started + _compaction_budget_seconds(slice_bytes)
        target = settings.state_dir / f"artifact-segment-compact-{time.time_ns()}.sqlite"
        temporary = target.with_name("." + target.name + ".partial")
        rows_copied = 0
        try:
            with _open_segment_slice(selected) as source, _connect(temporary) as dest:
                _create_schema(dest)
                source.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
                dest.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
                for table in ("bursts", "representation_dependencies", "representation_coverage"):
                    cursor = source.execute(f"SELECT * FROM {table}")
                    while rows := cursor.fetchmany(COMPACTION_BLOCK_ROWS):
                        if time.monotonic() >= deadline or rows_copied > 20_000_000:
                            raise RuntimeError("Vector compaction exceeded its resource budget.")
                        placeholders = ",".join("?" for _ in rows[0])
                        dest.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
                        rows_copied += len(rows)
                if start > 0:
                    cursor = source.execute("SELECT artifact_uri FROM updated_anchors_union")
                    while rows := cursor.fetchmany(COMPACTION_BLOCK_ROWS):
                        dest.executemany("INSERT INTO updated_anchors VALUES (?)", rows)
                else:
                    dest.execute("INSERT INTO updated_anchors SELECT artifact_uri FROM representation_coverage")
                dest.execute(
                    "INSERT OR REPLACE INTO metadata(key, value) VALUES ('built_at', ?)",
                    (datetime.now(timezone.utc).isoformat(),),
                )
                _create_ann_scan_index(dest)
                dest.commit()
                if dest.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise RuntimeError("Vector compaction failed its integrity check.")
            with file_lock(settings.state_dir / "generation-retention.lock", settings.index_lock_timeout_seconds):
                _publish_snapshot_no_overwrite(temporary, target)
                _publish_json(settings.state_dir / "artifact-compaction.json", {
                    "source_segments": [path.name for path in selected],
                    "compacted_segment": target.name,
                    "rows_copied": rows_copied,
                    "block_rows": COMPACTION_BLOCK_ROWS,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
                })
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return [*segments[:start], target, *segments[end:]]


def schedule_artifact_compaction(
    settings: Settings,
    *,
    synchronous: bool = False,
) -> None:
    """Coalesce compaction; run synchronously inside short-lived sync workers."""
    from ai_memory_mcp.generation import lease_current_generation, _publish_json

    key = str(settings.state_dir.resolve())

    def run() -> None:
        try:
            with lease_current_generation(settings) as generation:
                snapshot = (settings.state_dir / generation["artifact_snapshot"]
                            if generation else current_artifact_index_path(settings))
                if snapshot and len(artifact_segment_paths(snapshot)) >= COMPACTION_THRESHOLD:
                    _compact_segments(settings, snapshot)
        except (OSError, sqlite3.Error, ValueError, RuntimeError, TimeoutError) as exc:
            # A failed compaction never changes the active manifest. The hard fan-out
            # limit retries synchronously and reports failure instead of dropping data.
            _publish_json(settings.state_dir / "artifact-compaction-health.json", {
                "ok": False, "error_type": type(exc).__name__,
            })

    if synchronous:
        run()
        return
    with _COMPACTION_LOCK:
        active = _COMPACTION_THREADS.get(key)
        if active is not None and active.is_alive():
            return
        thread = threading.Thread(target=run, name="artifact-compaction", daemon=True)
        _COMPACTION_THREADS[key] = thread
        thread.start()


def acknowledge_artifact_vector_changes(
    settings: Settings,
    change_counter: int,
) -> None:
    """Remove only dirty roots included in a published vector generation."""
    with connect_artifact_db(settings.artifact_db) as connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT value FROM artifact_metadata WHERE key = 'change_counter'"
        ).fetchone()
        if current is None or int(current[0]) < change_counter:
            connection.rollback()
            raise RuntimeError("The artifact change counter is not valid.")
        connection.execute(
            "DELETE FROM artifact_vector_dirty WHERE change_counter <= ?",
            (change_counter,),
        )
        connection.commit()


def build_artifact_vector_index(
    settings: Settings,
    force: bool = False,
    *,
    publish_pointer: bool = True,
) -> ArtifactIndexResult:
    started = time.perf_counter()
    require_local_database_path(settings.state_dir / "artifact-index.sqlite")
    if not settings.artifact_db.is_file():
        raise FileNotFoundError("Artifact database is not available.")
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        settings.state_dir.chmod(0o700)
    with file_lock(
        settings.state_dir / "artifact-index.lock",
        settings.index_lock_timeout_seconds,
    ):
        provider = resolve_provider(
            settings.embedding_provider,
            model=settings.embedding_model,
            dimensions=settings.semantic_dimensions,
        )
        provider_fingerprint = fingerprint(provider)
        target_ann_backend = ANN_BACKEND if ann_available() else "exact"
        change_counter = _canonical_change_counter(settings)
        current = current_artifact_index_path(settings)
        current_metadata: dict[str, str] = {}
        if current is not None and not force:
            current_metadata = _metadata(current)
            if (
                int(current_metadata.get("artifact_change_counter", "-1"))
                == change_counter
                and current_metadata.get("embedding_fingerprint")
                == provider_fingerprint
                and current_metadata.get("ann_backend") == target_ann_backend
            ):
                if publish_pointer:
                    acknowledge_artifact_vector_changes(
                        settings,
                        change_counter,
                    )
                return ArtifactIndexResult(
                    snapshot=str(current),
                    change_counter=change_counter,
                    bursts=int(current_metadata.get("bursts", "0")),
                    embedded_bursts=int(
                        current_metadata.get("embedded_bursts", "0")
                    ),
                    embedding_provider=provider.name,
                    embedding_model=provider.model,
                    embedding_fingerprint=provider_fingerprint,
                    unchanged=True,
                    reused_bursts=int(current_metadata.get("bursts", "0")),
                    eligible_artifacts=int(
                        current_metadata.get("eligible_artifacts", "0")
                    ),
                    indexed_artifacts=int(
                        current_metadata.get("indexed_artifacts", "0")
                    ),
                    excluded_artifacts=int(
                        current_metadata.get("excluded_artifacts", "0")
                    ),
                    empty_artifacts=int(
                        current_metadata.get("empty_artifacts", "0")
                    ),
                    failed_artifacts=int(
                        current_metadata.get("failed_artifacts", "0")
                    ),
                    missing_absolute_time=int(
                        current_metadata.get("missing_absolute_time", "0")
                    ),
                    ann_backend=current_metadata.get("ann_backend", "exact"),
                    elapsed_ms=round(
                        (time.perf_counter() - started) * 1000,
                        3,
                    ),
                )

        reuse_snapshot = bool(
            current is not None
            and not force
            and current_metadata.get("embedding_fingerprint")
            == provider_fingerprint
            and current_metadata.get("ann_backend") == target_ann_backend
        )
        previous_counter = (
            int(current_metadata.get("artifact_change_counter", "-1"))
            if reuse_snapshot
            else None
        )
        change_counter, selected_anchors, records = _load_records(
            settings,
            previous_counter,
            current,
        )
        if selected_anchors is None:
            reuse_snapshot = False
        bursts = build_representations(
            records,
            anchor_artifact_uris=selected_anchors,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        snapshot = settings.state_dir / (
            f"artifact-index-{stamp}-{os.getpid()}.sqlite"
        )
        temporary = settings.state_dir / (
            f".artifact-index.partial-{os.getpid()}-{time.time_ns()}.sqlite"
        )
        segment = settings.state_dir / f"artifact-segment-{stamp}-{os.getpid()}.sqlite"
        segments = artifact_segment_paths(current) if reuse_snapshot else []
        prior_bindings: dict[str, SegmentBinding] = {}
        if reuse_snapshot:
            with sqlite3.connect(current.as_uri() + "?mode=ro", uri=True,
                                 factory=ClosingSQLiteConnection) as manifest_reader:
                if manifest_reader.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'"
                ).fetchone():
                    prior_bindings = {
                        binding.name: binding
                        for binding in _manifest_segment_bindings(manifest_reader)
                    }
        if reuse_snapshot:
            segments = _compacted_prefix(settings, segments)
        else:
            _invalidate_compaction_cache(settings)
        if len(segments) >= MAX_SEGMENT_FANOUT:
            segments = _compact_segments(settings, current)
        publication_mode = "immutable-delta" if reuse_snapshot else "immutable-base"
        existing: dict[str, sqlite3.Row] = {}
        old_coverage: dict[str, int] = {}
        old_missing = 0
        if reuse_snapshot:
            with _connect(current, read_only=True) as previous:
                previous.execute("CREATE TEMP TABLE changed_anchors(artifact_uri TEXT PRIMARY KEY)")
                previous.executemany("INSERT INTO changed_anchors VALUES (?)",
                                     ((value,) for value in selected_anchors or ()))
                existing = {str(row["burst_id"]): row for row in previous.execute(
                    "SELECT * FROM bursts WHERE anchor_artifact_uri IN "
                    "(SELECT artifact_uri FROM changed_anchors)"
                )}
                old_coverage = {str(row[0]): int(row[1]) for row in previous.execute(
                    "SELECT state, count(*) FROM representation_coverage WHERE artifact_uri "
                    "IN (SELECT artifact_uri FROM changed_anchors) GROUP BY state"
                )}
                old_missing = int(previous.execute(
                    "SELECT count(*) FROM representation_coverage WHERE missing_absolute_time = 1 "
                    "AND artifact_uri IN (SELECT artifact_uri FROM changed_anchors)"
                ).fetchone()[0])
        try:
            with _connect(temporary) as connection:
                _create_schema(connection)
                connection.executemany("INSERT INTO updated_anchors VALUES (?)", (
                    (value,) for value in (selected_anchors if selected_anchors is not None
                                          else {record.artifact_uri for record in records})
                ))
                initial_total = int(current_metadata.get("bursts", "0")) if reuse_snapshot else 0
                desired_ids = {burst.burst_id for burst in bursts}
                removed = len(set(existing) - desired_ids)
                embedded_updates = 0
                reused = initial_total - len(existing)
                for burst in bursts:
                    digest = _burst_digest(burst)
                    prior = existing.get(burst.burst_id)
                    if prior is not None and prior["content_sha256"] == digest:
                        connection.execute(
                            "INSERT INTO bursts VALUES (" + ",".join("?" for _ in prior) + ")", tuple(prior)
                        )
                        connection.executemany(
                            "INSERT INTO representation_dependencies VALUES (?, ?)",
                            ((burst.burst_id, uri) for uri in burst.dependency_artifact_uris),
                        )
                        reused += 1
                        continue
                    if (
                        prior is not None
                        and prior["text_content"] == burst.text
                        and bool(prior["embed"]) == burst.embed
                        and (not burst.embed or prior["vector_blob"] is not None)
                    ):
                        # Only row metadata changed, for example the parent title
                        # after a rename. The embedded text is the same, so keep
                        # the stored vectors instead of a new embedding call.
                        _insert_burst(
                            connection,
                            burst,
                            digest,
                            prior["vector_blob"],
                            None,
                            provider.dimensions,
                            ann_vector=prior["ann_vector"],
                        )
                        reused += 1
                        continue
                    vector = None
                    vector_blob = None
                    if burst.embed:
                        vector = provider.embed(burst.text)
                        vector_blob = encode_vector(vector)
                        embedded_updates += 1
                    _insert_burst(
                        connection,
                        burst,
                        digest,
                        vector_blob,
                        vector,
                        provider.dimensions,
                    )
                base_counts: dict[str, int] = {}
                for burst in bursts:
                    if burst.representation_kind == "base":
                        anchor = burst.anchor_artifact_uri or burst.first_artifact_uri
                        base_counts[anchor] = base_counts.get(anchor, 0) + 1
                for record in records:
                    if (
                        selected_anchors is not None
                        and record.artifact_uri not in selected_anchors
                    ):
                        continue
                    if not record.text.strip():
                        state, reason = "empty_content", "empty_content"
                    elif record.classification.casefold() == "system":
                        state, reason = "excluded", "system_noise"
                    else:
                        state, reason = "indexed", ""
                    connection.execute(
                        "INSERT OR REPLACE INTO representation_coverage("
                        "artifact_uri, parent_artifact_id, state, reason, "
                        "segment_count, missing_absolute_time) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            record.artifact_uri,
                            record.parent_artifact_id,
                            state,
                            reason,
                            base_counts.get(record.artifact_uri, 0),
                            int(record.occurred_at is None),
                        ),
                    )
                # Build once after the batch to avoid maintaining a wide B-tree
                # for each inserted representation. Published segments are immutable.
                _create_ann_scan_index(connection)
                embedded = int(
                    connection.execute(
                        "SELECT count(*) FROM bursts "
                        "WHERE vector_blob IS NOT NULL"
                    ).fetchone()[0]
                )
                total_bursts = int(
                    connection.execute("SELECT count(*) FROM bursts").fetchone()[0]
                )
                coverage = {
                    str(row["state"]): int(row["count"])
                    for row in connection.execute(
                        "SELECT state, count(*) AS count "
                        "FROM representation_coverage GROUP BY state"
                    )
                }
                missing_absolute_time = int(
                    connection.execute(
                        "SELECT count(*) FROM representation_coverage "
                        "WHERE missing_absolute_time = 1"
                    ).fetchone()[0]
                )
                if reuse_snapshot:
                    total_bursts += initial_total - len(existing)
                    embedded += int(current_metadata["embedded_bursts"]) - sum(
                        row["vector_blob"] is not None for row in existing.values()
                    )
                    for state, key in (("indexed", "indexed_artifacts"), ("excluded", "excluded_artifacts"),
                                       ("empty_content", "empty_artifacts"), ("failed", "failed_artifacts")):
                        coverage[state] = (coverage.get(state, 0) + int(current_metadata.get(key, "0"))
                                           - old_coverage.get(state, 0))
                    missing_absolute_time += int(current_metadata["missing_absolute_time"]) - old_missing
                observed_from, observed_to = _observed_bounds(settings)
                metadata = {
                    "schema_version": str(ARTIFACT_VECTOR_SCHEMA_VERSION),
                    "built_at": datetime.now(timezone.utc).isoformat(),
                    "artifact_change_counter": str(change_counter),
                    "embedding_provider": provider.name,
                    "embedding_model": provider.model,
                    "embedding_dimensions": str(provider.dimensions),
                    "embedding_fingerprint": provider_fingerprint,
                    "ann_backend": target_ann_backend,
                    "bursts": str(total_bursts),
                    "embedded_bursts": str(embedded),
                    "representation_version": str(REPRESENTATION_VERSION),
                    "publication_mode": publication_mode,
                    "segment_fanout": str(len(segments) + 1),
                    "eligible_artifacts": str(
                        coverage.get("indexed", 0)
                        + coverage.get("pending", 0)
                        + coverage.get("failed", 0)
                    ),
                    "indexed_artifacts": str(coverage.get("indexed", 0)),
                    "excluded_artifacts": str(coverage.get("excluded", 0)),
                    "empty_artifacts": str(coverage.get("empty_content", 0)),
                    "failed_artifacts": str(coverage.get("failed", 0)),
                    "missing_absolute_time": str(missing_absolute_time),
                    "observed_from": observed_from,
                    "observed_to": observed_to,
                }
                connection.execute("DELETE FROM metadata")
                connection.executemany(
                    "INSERT INTO metadata(key, value) VALUES (?, ?)",
                    metadata.items(),
                )
                connection.commit()
                integrity = str(connection.execute("PRAGMA quick_check").fetchone()[0])
                if integrity != "ok":
                    raise RuntimeError(
                        f"Artifact vector index integrity check failed: {integrity}"
                    )
            if _canonical_change_counter(settings) != change_counter:
                raise RuntimeError(
                    "The artifact database changed during semantic index publication."
                )
            if os.name != "nt":
                temporary.chmod(0o600)
            _publish_snapshot_no_overwrite(temporary, segment)
            # Only this tiny manifest is new for unchanged vectors. Never clone the
            # old corpus merely to append or edit a small number of source anchors.
            with _connect(temporary) as manifest:
                manifest.executescript(
                    "CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                    "CREATE TABLE vector_segments(ordinal INTEGER PRIMARY KEY, path TEXT NOT NULL, "
                    "bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, "
                    "mtime_ns INTEGER, sample_sha256 TEXT);"
                )
                manifest.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
                # A reused segment keeps its verified digest. Only a new or a
                # compacted segment needs a complete hash here.
                manifest.executemany("INSERT INTO vector_segments VALUES (?, ?, ?, ?, ?, ?)",
                                     ((i, path.name, *_segment_record(
                                         path, expected=prior_bindings.get(path.name)))
                                      for i, path in enumerate([*segments, segment])))
                manifest.commit()
            _publish_snapshot_no_overwrite(temporary, snapshot)
            if publish_pointer:
                _publish_pointer(settings, snapshot)
                acknowledge_artifact_vector_changes(settings, change_counter)
        except BaseException:
            if temporary.exists():
                temporary.unlink()
            raise
    return ArtifactIndexResult(
        snapshot=str(snapshot),
        change_counter=change_counter,
        bursts=total_bursts,
        embedded_bursts=embedded,
        embedding_provider=provider.name,
        embedding_model=provider.model,
        embedding_fingerprint=provider_fingerprint,
        unchanged=False,
        embedded_updates=embedded_updates,
        reused_bursts=reused,
        removed_bursts=removed,
        eligible_artifacts=int(metadata["eligible_artifacts"]),
        indexed_artifacts=int(metadata["indexed_artifacts"]),
        excluded_artifacts=int(metadata["excluded_artifacts"]),
        empty_artifacts=int(metadata["empty_artifacts"]),
        failed_artifacts=int(metadata["failed_artifacts"]),
        missing_absolute_time=int(metadata["missing_absolute_time"]),
        ann_backend=metadata["ann_backend"],
        elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
    )


@query_stage("candidate_fetch")
def _fetch_bursts_by_ids(
    connection: sqlite3.Connection, burst_ids: list[Any], columns: str = "b.*"
) -> list[sqlite3.Row]:
    rows: list[sqlite3.Row] = []
    for start in range(0, len(burst_ids), 500):
        batch = [str(cid) for cid in burst_ids[start : start + 500]]
        ph = ", ".join("?" for _ in batch)
        rows.extend(connection.execute(f"SELECT {columns} FROM bursts b WHERE b.burst_id IN ({ph})", batch))
    return rows


@query_stage("artifact_semantic")
def search_artifact_vectors(
    settings: Settings,
    query: str,
    scope: ArtifactScope,
    limit: int,
    *,
    index_path: Path | None = None,
    expected_change_counter: int | None = None,
    force_exact: bool = False,
    canonical_connection: sqlite3.Connection | None = None,
) -> ArtifactVectorSearchResult:
    current = index_path or current_artifact_index_path(settings)
    if current is None:
        return ArtifactVectorSearchResult()
    metadata = _metadata(current)
    # A newly installed model must not change queries against an older index.
    provider = _query_provider(
        metadata.get("embedding_provider", "hashed"),
        metadata.get("embedding_model", ""),
        int(metadata.get("embedding_dimensions", settings.semantic_dimensions)),
    )
    if not settings.artifact_db.is_file():
        return ArtifactVectorSearchResult(available=True, stale=True)
    if expected_change_counter is not None:
        canonical_counter = expected_change_counter
    else:
        canonical_counter = _canonical_change_counter(settings)
    if (
        int(metadata.get("artifact_change_counter", "-1"))
        != canonical_counter
        or metadata.get("embedding_fingerprint") != fingerprint(provider)
    ):
        return ArtifactVectorSearchResult(available=True, stale=True)

    conditions, seg_conditions, parameters, scope_key = _scope_conditions(scope)
    query_vector = provider.embed(query)
    query_dense = _dense_query_vector(query_vector, provider.dimensions)
    backend = "exact"
    blocks_read = 0
    vectors_scored = 0
    budget_exhausted = False
    prescored: list[tuple[float, sqlite3.Row]] | None = None
    with _connect(current, read_only=True) as connection:
        rows: list[sqlite3.Row] = []
        ann_query = quantized_vector(
            query_vector,
            int(metadata.get("embedding_dimensions", "0")),
        )
        use_ann_candidate = (
            not force_exact
            and metadata.get("ann_backend") == ANN_BACKEND
            and bool(ann_query)
        )
        cached_mask: tuple[int, tuple[Any | None, ...], int] | None = None
        cached_segments: list[_CachedSegment] | None = None
        segment_specs: list[tuple[str, tuple[Any, ...]]] = []
        if use_ann_candidate and int(metadata.get("embedded_bursts", "0")) > 2_000 and (
            manifest_ctx := _manifest_cache_context(current, connection, canonical_counter, provider.dimensions)
        ) is not None:
            manifest_key, segment_specs = manifest_ctx
            total_bytes, plan = 0, []
            for al, sk in segment_specs:
                if (hit := _SEGMENT_CACHE.get(sk)) is not None:
                    total_bytes += hit.nbytes
                    plan.append((al, sk, hit, None))
                else:
                    if (cnt := _SEGMENT_COUNTS.get(sk)) is None:
                        pfx = f"{al}." if al else ""
                        cnt = _SEGMENT_COUNTS.setdefault(sk, int(connection.execute(
                            f"SELECT count(*) FROM {pfx}bursts "
                            "WHERE vector_blob IS NOT NULL AND ann_vector IS NOT NULL AND length(ann_vector) > 0"
                        ).fetchone()[0]))
                    total_bytes += cnt * (provider.dimensions + 8)
                    plan.append((al, sk, None, cnt))
            if total_bytes <= ANN_SEGMENT_CACHE_MAX_BYTES:
                loaded = [
                    s for al, sk, hit, cnt in plan
                    if (s := hit or _load_segment_matrix(sk, connection, al, cnt)) is not None
                ]
                if loaded and len(loaded) == len(plan):
                    cached_segments, mask_key = loaded, (manifest_key, scope_key)
                    if (cached_mask := _MASK_CACHE.get(mask_key)) is None:
                        cached_mask = _build_allowed_mask(connection, segment_specs, loaded, seg_conditions, parameters)
                        _MASK_CACHE.put(mask_key, cached_mask, cached_mask[2], ANN_MASK_CACHE_MAX_BYTES)
        total = cached_mask[0] if cached_mask is not None else int(
            connection.execute(
                "SELECT count(*) FROM vector_candidates b WHERE " + " AND ".join(conditions),
                parameters,
            ).fetchone()[0]
        )
        if use_ann_candidate and total > 2_000:
            candidate_limit = min(total, constants.ANN_CANDIDATE_LIMIT, max(2_000, math.ceil(math.sqrt(total)) * 40))
            block_size = max(8192, constants.VECTOR_BLOCK_SIZE)
            if cached_segments is not None and cached_mask is not None:
                blocks = [
                    (seg.matrix, seg.rowids | (si << 40), mask)
                    for si, (seg, mask) in enumerate(zip(cached_segments, cached_mask[1]))
                ]
                scores, encoded_ids = quantized_score_blocks(
                    blocks, ann_query, provider.dimensions,
                    limit=min(total, MAX_EXACT_REPEAT_SCAN), block_size=block_size,
                )
                rows = _collapse_scored_ann(
                    scores, encoded_ids, candidate_limit,
                    lambda cids: _fetch_segment_rows(connection, segment_specs, cids, "*"),
                )
            else:
                # Covering-index scan of 01aa814 when manifest exceeds the matrix cap.
                ann_cursor = connection.execute(
                    "SELECT b.burst_id, b.ann_vector FROM vector_candidates b WHERE "
                    + " AND ".join(conditions) + " AND b.ann_vector IS NOT NULL",
                    parameters,
                )
                scores, burst_ids = quantized_score_blocks(
                    row_blocks(ann_cursor, provider.dimensions, block_size), ann_query, provider.dimensions,
                    limit=min(total, MAX_EXACT_REPEAT_SCAN), block_size=block_size,
                )
                rows = _collapse_scored_ann(
                    scores, burst_ids, candidate_limit,
                    lambda cids: {str(r["burst_id"]): r for r in _fetch_bursts_by_ids(connection, cids)},
                )
            if rows:
                backend = ANN_BACKEND
        if backend != ANN_BACKEND:
            if cached_segments is not None and cached_mask is not None and total > 0:
                matched_ids = [
                    int(rid) | (si << 40)
                    for si, (seg, mask) in enumerate(zip(cached_segments, cached_mask[1]))
                    for rid in (seg.rowids if mask is None else seg.rowids[mask])
                ]
                block_iter: Iterator[list[sqlite3.Row]] = (
                    list(_fetch_segment_rows(
                        connection, segment_specs,
                        matched_ids[s : s + constants.VECTOR_BLOCK_SIZE], f"{_META_COLS}, vector_blob",
                    ).values())
                    for s in range(0, len(matched_ids), constants.VECTOR_BLOCK_SIZE)
                )
            else:
                cursor = connection.execute(
                    f"SELECT {_META_COLS}, b.vector_blob FROM bursts b WHERE b.vector_blob IS NOT NULL AND "
                    + " AND ".join(conditions),
                    parameters,
                )
                block_iter = iter(lambda: cursor.fetchmany(constants.VECTOR_BLOCK_SIZE), [])
            by_repeat: dict[tuple[str, ...], list[tuple[float, str, str]]] = {}
            started, top_size = time.monotonic(), max(1, min(limit, 100))
            prune_at = max(top_size * 8, 1024)
            for block in block_iter:
                blocks_read += 1
                scores_b = _vector_block_scores(query_vector, query_dense, block, provider.dimensions)
                for row, score in zip(block, scores_b):
                    if (
                        vectors_scored >= settings.vector_max_vectors
                        or time.monotonic() - started >= settings.vector_max_seconds
                    ):
                        budget_exhausted = True
                        break
                    vectors_scored += 1
                    bid, started_at, rkey = str(row["burst_id"]), str(row["started_at"] or ""), _row_repeat_key(row)
                    bucket = by_repeat.setdefault(rkey, [])
                    bucket.append((score, started_at, bid))
                    if len(bucket) > MAX_EXACT_REPEAT_COPIES:
                        bucket.sort(reverse=True)
                        del bucket[MAX_EXACT_REPEAT_COPIES:]
                    if len(by_repeat) > prune_at:
                        keep_keys = set(
                            sorted(by_repeat, key=lambda k: max(by_repeat[k]), reverse=True)[:top_size]
                        )
                        by_repeat = {k: by_repeat[k] for k in keep_keys}
                if budget_exhausted:
                    break
            top_pairs = sorted(
                ((sc, bid) for bucket in by_repeat.values() for sc, _st, bid in bucket[:MAX_EXACT_REPEAT_COPIES]),
                reverse=True,
            )[:top_size]
            fetched = {str(r["burst_id"]): r for r in _fetch_bursts_by_ids(connection, [bid for _, bid in top_pairs])}
            prescored = [(sc, fetched[bid]) for sc, bid in top_pairs if bid in fetched]
            backend = "exact-small-corpus" if total <= 2_000 else "exact-budgeted"
    if prescored is None:
        scored = sorted(
            zip(_vector_block_scores(query_vector, query_dense, rows, provider.dimensions), rows),
            key=lambda item: (item[0], str(item[1]["burst_id"])),
            reverse=True,
        )
        vectors_scored = len(rows)
        blocks_read = (len(rows) + constants.VECTOR_BLOCK_SIZE - 1) // constants.VECTOR_BLOCK_SIZE
    else:
        scored = prescored
    hits: list[ArtifactSearchHit] = []
    target_hits = max(1, min(limit, 100))
    row_cache: dict[str, sqlite3.Row | None] = {}
    parent_entity_cache: dict[str, str | None] = {}
    active_rows_sql = (
        "SELECT a.artifact_id, a.last_event_id, a.text_content, a.author_name, "
        "a.occurred_at, a.parent_artifact_id, p.entity AS parent_entity FROM artifacts AS a "
        "LEFT JOIN artifacts AS p ON p.artifact_id = a.parent_artifact_id AND p.last_event_id != '' "
        "WHERE a.artifact_id IN ({ids}) AND a.deleted_at IS NULL AND a.redacted_at IS NULL "
        "AND a.last_event_id != '' AND " + active_ancestor_predicate("a")
    )
    canonical_context = (
        contextlib.nullcontext(canonical_connection)
        if canonical_connection is not None
        else connect_artifact_db(settings.artifact_db, read_only=True)
    )
    with canonical_context as canonical:
        offset, scored_len = 0, len(scored)
        while offset < scored_len and len(hits) < target_hits:
            chunk_size = target_hits if offset == 0 else max(target_hits - len(hits), 16)
            chunk: list[tuple[float, sqlite3.Row, list[str]]] = []
            needed_ids: set[str] = set()
            stop_scoring = False
            chunk_end = min(scored_len, offset + chunk_size)
            for score, row in scored[offset:chunk_end]:
                if score <= 0:
                    stop_scoring = True
                    break
                dependency_ids = [parse_artifact_uri(value)[1] for value in json.loads(str(row["dependencies_json"]))]
                chunk.append((score, row, dependency_ids))
                for dep_id in dependency_ids:
                    if dep_id not in row_cache:
                        needed_ids.add(dep_id)
            offset = chunk_end
            if needed_ids:
                for dep_id in needed_ids:
                    row_cache[dep_id] = None
                for current_row in _rows_for_ids(canonical, active_rows_sql, needed_ids):
                    row_cache[str(current_row["artifact_id"])] = current_row
            validated: list[tuple[float, sqlite3.Row, sqlite3.Row, str, str, str]] = []
            fallback_parent_ids: set[str] = set()
            remaining = target_hits - len(hits)
            for score, row, dependency_ids in chunk:
                if len(validated) >= remaining:
                    break
                if not dependency_ids or len(set(dependency_ids)) != len(dependency_ids):
                    continue
                if any(row_cache.get(dep_id) is None for dep_id in dependency_ids):
                    continue
                current_digest = hashlib.sha256(
                    "\n".join(
                        f"{dep_id}:{row_cache[dep_id]['last_event_id']}:"
                        f"{hashlib.sha256(str(row_cache[dep_id]['text_content']).encode('utf-8')).hexdigest()}"
                        for dep_id in dependency_ids
                    ).encode("utf-8")
                ).hexdigest()
                if current_digest != str(row["dependency_digest"]):
                    continue
                anchor_uri = str(row["anchor_artifact_uri"])
                entity, artifact_id = parse_artifact_uri(anchor_uri)
                if artifact_id not in dependency_ids:
                    continue
                if (anchor := row_cache.get(artifact_id)) is None:
                    continue
                validated.append((score, row, anchor, anchor_uri, entity, artifact_id))
                if not anchor["parent_artifact_id"] and row["parent_artifact_id"]:
                    fallback_parent_id = str(row["parent_artifact_id"])
                    if fallback_parent_id not in parent_entity_cache:
                        fallback_parent_ids.add(fallback_parent_id)
            if fallback_parent_ids:
                for pid in fallback_parent_ids:
                    parent_entity_cache[pid] = None
                for parent_row in _rows_for_ids(
                    canonical,
                    "SELECT artifact_id, entity FROM artifacts "
                    "WHERE artifact_id IN ({ids}) AND deleted_at IS NULL AND redacted_at IS NULL AND last_event_id != ''",
                    fallback_parent_ids,
                ):
                    parent_entity_cache[str(parent_row["artifact_id"])] = str(parent_row["entity"])
            for score, row, anchor, anchor_uri, entity, artifact_id in validated:
                source_text = str(anchor["text_content"])
                if str(row["representation_kind"]) in {"base", "context"}:
                    segment_start = min(int(row["segment_start"]), len(source_text))
                    segment_end = min(int(row["segment_end"]), len(source_text))
                    excerpt = source_text[segment_start:segment_end]
                else:
                    excerpt, segment_start, segment_end = _bounded_search_span(source_text, query)
                anchor_parent_id = str(anchor["parent_artifact_id"] or "")
                parent_uri: str | None = None
                if anchor_parent_id:
                    if parent_entity := anchor["parent_entity"]:
                        parent_uri = artifact_uri(str(parent_entity), anchor_parent_id)
                elif row["parent_artifact_id"]:
                    fallback_parent_id = str(row["parent_artifact_id"])
                    if parent_entity := parent_entity_cache.get(fallback_parent_id):
                        parent_uri = artifact_uri(parent_entity, fallback_parent_id)
                hits.append(
                    ArtifactSearchHit(
                        artifact_id=artifact_id, artifact_uri=anchor_uri, entity=entity,
                        source=str(row["source"]), source_instance=str(row["source_instance"]),
                        title=str(row["parent_title"]), text=excerpt, author_name=str(anchor["author_name"]),
                        occurred_at=anchor["occurred_at"], score=score, evidence_class="burst",
                        segment_id=str(row["burst_id"]), segment_start=segment_start, segment_end=segment_end,
                        anchor_artifact_uri=anchor_uri, parent_artifact_uri=parent_uri,
                        meeting_artifact_uri=(str(row["meeting_artifact_uri"]) if row["meeting_artifact_uri"] else None),
                        continuation=bool(segment_start > 0 or segment_end < len(source_text)),
                    )
                )
            if stop_scoring:
                break
    return ArtifactVectorSearchResult(
        hits=hits, available=True, stale=False, backend=backend,
        candidate_count=(len(rows) if prescored is None else vectors_scored),
        vectors_scored=vectors_scored, blocks_read=blocks_read, budget_exhausted=budget_exhausted,
    )
