from __future__ import annotations

import base64
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Literal

from ai_memory_mcp import constants
from ai_memory_mcp.config import Settings
from ai_memory_mcp.query_log import query_stage
from ai_memory_mcp.text import fts_expressions, query_identifiers, tokenize

from .identity import (
    ARTIFACT_ID_PATTERN,
    artifact_uri,
    canonical_json,
    parse_artifact_uri,
)
from .context import (
    CONVERSATION_CONTEXT_SQL,
    MEETING_CONTEXT_SQL,
    active_ancestor_predicate,
)
from .models import (
    ArtifactReadRecord,
    ArtifactReadResponse,
    ArtifactScope,
    ArtifactSearchHit,
)
from .schema import connect_artifact_db, require_current_artifact_schema

ReadDirection = Literal["around", "before", "after"]
MAX_SEARCH_HIT_TEXT = 5000
QUOTED_PHRASE_RE = re.compile(r'"([^"\r\n]{1,2000})"')
_REPLY_RELATIONS = ("reply", "reply-to", "in-reply-to")
_EXCERPT_MAX_GAP = timedelta(seconds=constants.EXCERPT_MAX_GAP_SECONDS)
BOT_QUERY_RE = re.compile(r"\b(?:bots?|ai-memory(?:-bot)?)\b", re.IGNORECASE)


def parse_utc(value: object) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _format_utc_stamp(value: object) -> str:
    parsed = parse_utc(value)
    if parsed is None:
        return ""
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_multiline_text(text: str) -> str:
    """Preserve internal newlines and indentation while trimming outer blank lines."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _hit_span(hit: ArtifactSearchHit, full_len: int) -> tuple[int, int]:
    start = hit.segment_start if hit.segment_start is not None else 0
    end = (
        hit.segment_end
        if hit.segment_end is not None
        else (start + len(hit.text) if hit.text else full_len)
    )
    if end < start:
        end = start
    return start, end


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _hit_is_subspan(hit: ArtifactSearchHit, full_text: str) -> bool:
    if not full_text:
        return False
    start, end = _hit_span(hit, len(full_text))
    return start > 0 or (end < len(full_text) and len(full_text) > constants.RERANK_DOCUMENT_MAX_CHARS)


def is_self_echo(
    author_name: object,
    text: object,
    query: str,
    self_echo_authors: tuple[str, ...] = constants.SELF_ECHO_AUTHORS,
) -> bool:
    """Match only this server's own echoes, not human or CI bot accounts."""
    if BOT_QUERY_RE.search(query):
        return False
    author = str(author_name or "").strip().strip("[]()").casefold()
    markers = {m.strip().casefold() for m in self_echo_authors if m.strip()}
    return bool(
        (author and author in markers)
        or str(text or "").lstrip().casefold().startswith(constants.SELF_ECHO_TEXT_PREFIX)
    )


def _parent_id(reference: str) -> str:
    if reference.startswith("artifact://"):
        return parse_artifact_uri(reference)[1]
    if not ARTIFACT_ID_PATTERN.fullmatch(reference):
        raise ValueError("The artifact parent reference has an invalid format.")
    return reference


def _bounded_search_span(text: str, query: str | None) -> tuple[str, int, int]:
    if len(text) <= MAX_SEARCH_HIT_TEXT:
        return text, 0, len(text)
    if query:
        for quoted in QUOTED_PHRASE_RE.finditer(query):
            phrase = quoted.group(1).strip()
            if not phrase:
                continue
            match = re.search(re.escape(phrase), text, re.IGNORECASE)
            if match is None:
                continue
            available = MAX_SEARCH_HIT_TEXT - (match.end() - match.start())
            start = max(0, match.start() - (available // 2))
            end = min(len(text), start + MAX_SEARCH_HIT_TEXT)
            start = max(0, end - MAX_SEARCH_HIT_TEXT)
            return text[start:end], start, end
        terms = sorted(set(tokenize(query)), key=lambda value: (-len(value), value))
        occurrences: list[int] = []
        folded = text.casefold()
        for term in terms[:64]:
            offset = folded.find(term.casefold())
            if offset >= 0:
                occurrences.append(offset)
        if occurrences:
            best: tuple[int, int, int] | None = None
            for offset in occurrences:
                start = max(0, offset - MAX_SEARCH_HIT_TEXT // 2)
                end = min(len(text), start + MAX_SEARCH_HIT_TEXT)
                start = max(0, end - MAX_SEARCH_HIT_TEXT)
                window = folded[start:end]
                score = sum(term.casefold() in window for term in terms)
                candidate = (score, offset, start)
                if best is None or candidate > best:
                    best = candidate
            assert best is not None
            start = best[2]
            end = min(len(text), start + MAX_SEARCH_HIT_TEXT)
            return text[start:end], start, end
    return text[:MAX_SEARCH_HIT_TEXT], 0, MAX_SEARCH_HIT_TEXT


def _meeting_ancestor_expression(alias: str, column: str) -> str:
    return f"""
        (WITH RECURSIVE lineage(artifact_id, entity, parent_artifact_id, occurred_at, depth) AS (
            SELECT {alias}.artifact_id, {alias}.entity, {alias}.parent_artifact_id,
                   {alias}.occurred_at, 0
            UNION ALL
            SELECT parent.artifact_id, parent.entity, parent.parent_artifact_id,
                   parent.occurred_at, lineage.depth + 1
            FROM artifacts AS parent
            JOIN lineage ON parent.artifact_id = lineage.parent_artifact_id
            WHERE lineage.depth < 8
              AND parent.deleted_at IS NULL
              AND parent.redacted_at IS NULL
        ) SELECT {column} FROM lineage WHERE entity = 'meeting'
          ORDER BY depth LIMIT 1)
    """


def _cursor_encode(row: sqlite3.Row) -> str:
    payload = canonical_json(
        {
            "artifact_id": str(row["artifact_id"]),
            "occurred_at": str(row["occurred_at"] or ""),
        }
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _cursor_decode(value: str) -> tuple[str, str]:
    try:
        padding = "=" * (-len(value) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode(value + padding).decode("utf-8")
        )
        artifact_value = payload["artifact_id"]
        occurred_at = payload["occurred_at"]
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError("The artifact cursor has an invalid format.") from exc
    if (
        not isinstance(artifact_value, str)
        or not ARTIFACT_ID_PATTERN.fullmatch(artifact_value)
        or not isinstance(occurred_at, str)
    ):
        raise ValueError("The artifact cursor has an invalid format.")
    return occurred_at, artifact_value


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _scope_where(
    scope: ArtifactScope,
    alias: str,
    *,
    meeting_lineage: bool = True,
) -> tuple[list[str], list[object]]:
    """Build SQL scope predicates and parameters for an ``artifacts`` table alias."""
    p = f"{alias}." if alias else ""
    conditions: list[str] = []
    parameters: list[object] = []
    if scope.source is not None:
        conditions.append(f"{p}source = ?")
        parameters.append(scope.source)
    if scope.source_instance is not None:
        conditions.append(f"{p}source_instance = ?")
        parameters.append(scope.source_instance)
    if scope.author_name is not None:
        conditions.append(f"{p}author_name = ? COLLATE NOCASE")
        parameters.append(scope.author_name)
    use_meeting = meeting_lineage and scope.entities == ("meeting",)
    if scope.entities:
        if use_meeting:
            conditions.append(f"{_meeting_ancestor_expression(alias, 'artifact_id')} IS NOT NULL")
        else:
            placeholders = ", ".join("?" for _ in scope.entities)
            conditions.append(f"{p}entity IN ({placeholders})")
            parameters.extend(scope.entities)
    if scope.parent is not None:
        conditions.append(f"{p}parent_artifact_id = ?")
        parameters.append(_parent_id(scope.parent))
    date_expr = (
        _meeting_ancestor_expression(alias, "occurred_at") if use_meeting else f"{p}occurred_at"
    )
    if scope.date_from is not None:
        conditions.append(f"{date_expr} >= ?")
        parameters.append(_utc_iso(scope.date_from))
    if scope.date_to is not None:
        conditions.append(f"{date_expr} <= ?")
        parameters.append(_utc_iso(scope.date_to))
    return conditions, parameters


MAX_EXACT_REPEAT_COPIES = 5
MAX_EXACT_REPEAT_SCAN = 20_000


def repeat_dedup_key(
    parent_id: Any, entity: Any, title: Any, author_id: Any, author_name: Any, text: Any,
    *, representation_kind: str = "", unique_id: Any = "",
) -> tuple[str, ...]:
    """Return the exact-repeat grouping key; empty text never collapses."""
    body = str(text or "")
    if representation_kind == "context" and body.startswith("Anchor | "):
        body = body.split("\nContext | ", 1)[0][len("Anchor | ") :]
    if not body.strip():
        return ("unique", str(unique_id))
    return (
        str(parent_id or "") or str(unique_id),
        str(entity or ""), str(title or ""), str(author_id or ""), str(author_name or "").casefold(), body,
    )


class ArtifactSearch:
    """Search and read canonical raw artifacts without using Markdown state."""

    def __init__(
        self,
        settings: Settings,
        *,
        connection: sqlite3.Connection | None = None,
    ):
        self.settings = settings
        self._external_connection = connection
        require_current_artifact_schema(settings)

    @property
    def connection(self) -> sqlite3.Connection | None:
        return self._external_connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._external_connection is not None:
            yield self._external_connection
            return
        with connect_artifact_db(
            self.settings.artifact_db,
            read_only=True,
        ) as connection:
            yield connection

    @query_stage("artifact_lexical")
    def search(
        self,
        query: str,
        scope: ArtifactScope | None = None,
        limit: int = 20,
    ) -> list[ArtifactSearchHit]:
        if limit <= 0:
            raise ValueError("The artifact search limit must be positive.")
        limit = min(limit, 100)
        if not tokenize(query):
            return []
        selected_scope = scope or ArtifactScope()
        scope_conditions, parameters = _scope_where(selected_scope, "a")
        conditions = [
            "artifacts_fts MATCH ?",
            "a.deleted_at IS NULL",
            "a.redacted_at IS NULL",
            "a.last_event_id != ''",
            active_ancestor_predicate("a"),
            *scope_conditions,
        ]

        with self._connection() as connection:
            by_id: dict[str, Any] = {}
            expressions = list(fts_expressions(query))
            # artifacts_fts includes ':' in tokenchars, so prose like "INC-742:"
            # indexes as "inc-742:". A prefix query for query identifiers lets
            # FTS match trailing-colon mentions while boundary checks still run
            # downstream.
            id_terms = [
                f'"{item.casefold().replace(chr(34), chr(34) * 2)}"*'
                for item in dict.fromkeys(query_identifiers(query))
            ]
            if id_terms:
                expressions.append(" OR ".join(id_terms))
            weights = ", ".join(str(w) for w in constants.BM25_ARTIFACT_WEIGHTS)
            per_expr_limit = max(limit * 4, 40)
            base_order_sql = (
                f"SELECT a.rowid, bm25(artifacts_fts, {weights}) AS lexical_score "
                f"FROM artifacts_fts "
                f"JOIN artifacts AS a ON a.rowid = artifacts_fts.rowid "
                f"WHERE {' AND '.join(conditions)} "
                f"ORDER BY lexical_score, a.occurred_at DESC, a.artifact_id DESC"
            )
            winner_scores: dict[int, float] = {}
            def _collect(cursor: sqlite3.Cursor) -> tuple[list[tuple[int, float]], int]:
                key_counts: dict[tuple[str, ...], int] = {}
                kept_rows, scanned = [], 0
                while len(kept_rows) < per_expr_limit and scanned < MAX_EXACT_REPEAT_SCAN:
                    if not (batch := cursor.fetchmany(500)):
                        break
                    scanned += len(batch)
                    meta = {
                        int(r[0]): r
                        for r in connection.execute(
                            "SELECT rowid, parent_artifact_id, entity, title, author_id, author_name, "
                            "text_content, artifact_id FROM artifacts "
                            f"WHERE rowid IN ({', '.join('?' for _ in batch)})",
                            [int(r[0]) for r in batch],
                        )
                    }
                    for rid, score in batch:
                        r = meta[int(rid)]
                        key = repeat_dedup_key(r[1], r[2], r[3], r[4], r[5], r[6], unique_id=r[7])
                        if (count := key_counts.get(key, 0)) >= MAX_EXACT_REPEAT_COPIES:
                            continue
                        key_counts[key] = count + 1
                        kept_rows.append((int(rid), float(score)))
                        if len(kept_rows) >= per_expr_limit:
                            break
                return kept_rows, scanned

            for expression in expressions:
                first_limit = max(per_expr_limit, 5_000)
                cursor = connection.execute(base_order_sql + " LIMIT ?", [expression, *parameters, first_limit])
                kept_rows, scanned = _collect(cursor)
                cursor.close()
                if len(kept_rows) < per_expr_limit and scanned == first_limit:
                    cursor = connection.execute(base_order_sql, [expression, *parameters])
                    kept_rows, _ = _collect(cursor)
                    cursor.close()
                for rid, score in kept_rows:
                    if rid not in winner_scores or score < winner_scores[rid]:
                        winner_scores[rid] = score
            for start in range(0, len(winner_scores), 500):
                batch = list(winner_scores)[start : start + 500]
                for row in connection.execute(
                    "SELECT a.rowid AS _rowid, a.*, "
                    "(SELECT entity FROM artifacts AS direct_parent "
                    " WHERE direct_parent.artifact_id = a.parent_artifact_id "
                    "   AND direct_parent.last_event_id != '') AS parent_entity, "
                    f"{_meeting_ancestor_expression('a', 'artifact_id')} AS meeting_artifact_id "
                    f"FROM artifacts AS a WHERE a.rowid IN ({', '.join('?' for _ in batch)})",
                    batch,
                ):
                    row_dict = dict(row)
                    row_dict["lexical_score"] = winner_scores[int(row["_rowid"])]
                    by_id[str(row["artifact_id"])] = row_dict
        ordered = sorted(
            by_id.values(),
            key=lambda r: (str(r["occurred_at"] or ""), str(r["artifact_id"])),
            reverse=True,
        )
        ordered.sort(key=lambda r: float(r["lexical_score"]))
        rows, seen_counts = [], {}
        for row in ordered:
            key = repeat_dedup_key(
                row["parent_artifact_id"], row["entity"], row["title"],
                row["author_id"], row["author_name"], row["text_content"], unique_id=row["artifact_id"],
            )
            if (count := seen_counts.get(key, 0)) >= MAX_EXACT_REPEAT_COPIES:
                continue
            seen_counts[key] = count + 1
            rows.append(row)
            if len(rows) >= limit:
                break
        return [self._search_hit(row, query=query) for row in rows]

    @query_stage("artifact_identity")
    def sources(self, artifact_ids: list[str]) -> dict[str, tuple[str, str, str]]:
        """Return the title, the URI, and the complete text of each artifact."""
        with self._connection() as connection:
            return {
                str(row["artifact_id"]): (
                    str(row["title"]),
                    artifact_uri(str(row["entity"]), str(row["artifact_id"])),
                    str(row["text_content"]),
                )
                for row in connection.execute(
                    "SELECT artifact_id, entity, title, text_content FROM artifacts "
                    f"WHERE artifact_id IN ({', '.join('?' for _ in artifact_ids)})",
                    artifact_ids,
                )
            }

    def build_excerpts(
        self,
        hits: list[ArtifactSearchHit],
        scope: ArtifactScope | None = None,
        *,
        query: str = "",
        self_echo_authors: tuple[str, ...] = constants.SELF_ECHO_AUTHORS,
        max_chars: int = constants.RERANK_DOCUMENT_MAX_CHARS,
    ) -> tuple[list[ArtifactSearchHit], dict[str, tuple[str, ...]]]:
        """Expand ranked message/transcript-cue hits into chronological excerpts."""
        if not hits:
            return [], {}
        selected_scope = scope or ArtifactScope()
        scope_conditions, scope_params = _scope_where(selected_scope, "a")
        base_where = " AND ".join(
            [
                "a.deleted_at IS NULL",
                "a.redacted_at IS NULL",
                "a.last_event_id != ''",
                active_ancestor_predicate("a"),
                *scope_conditions,
            ]
        )
        meeting_scoped = selected_scope.entities == ("meeting",)
        select_cols = (
            "a.*, o.order_group, o.order_value"
            + (
                f", {_meeting_ancestor_expression('a', 'artifact_id')} AS meeting_id"
                if meeting_scoped
                else ""
            )
        )

        def _row_text(row: sqlite3.Row, slice_span: tuple[int, int] | None = None) -> str:
            raw_text = str(row["text_content"] or "")
            text = raw_text[slice_span[0] : slice_span[1]] if slice_span is not None else raw_text
            return _clean_multiline_text(text)

        def _format_line(
            row: sqlite3.Row,
            *,
            slice_span: tuple[int, int] | None = None,
        ) -> str:
            text = _row_text(row, slice_span=slice_span)
            if not text:
                return ""
            speaker = str(row["author_name"] or "").strip()
            stamp = _format_utc_stamp(row["occurred_at"])
            prefix_parts = [part for part in (stamp, speaker) if part]
            if not prefix_parts:
                return text
            prefix = " ".join(prefix_parts)
            if "\n" in text:
                return f"{prefix}:\n{text}"
            return f"{prefix}: {text}"

        def _fetch_rows(conn: sqlite3.Connection, ids: list[str]) -> dict[str, sqlite3.Row]:
            found: dict[str, sqlite3.Row] = {}
            for start in range(0, len(ids), 500):
                batch = ids[start : start + 500]
                ph = ", ".join("?" for _ in batch)
                for row in conn.execute(
                    f"SELECT {select_cols} "
                    f"FROM artifacts AS a "
                    f"JOIN artifact_source_order AS o ON o.artifact_id = a.artifact_id "
                    f"WHERE a.artifact_id IN ({ph}) AND {base_where}",
                    [*batch, *scope_params],
                ):
                    found[str(row["artifact_id"])] = row
            return found

        def _echo(row: sqlite3.Row) -> bool:
            return is_self_echo(row["author_name"], row["text_content"], query, self_echo_authors)

        anchor_ids = list(
            dict.fromkeys(
                hit.artifact_id
                for hit in hits
                if hit.entity in {"message", "transcript-cue"} and not hit.matched_identity
            )
        )
        before_n = constants.EXCERPT_WINDOW_BEFORE
        after_n = constants.EXCERPT_WINDOW_AFTER
        anchor_rows: dict[str, sqlite3.Row] = {}
        reply_targets: dict[str, list[str]] = {}
        reply_children: dict[str, list[str]] = {}
        neighbor_windows: dict[str, list[sqlite3.Row]] = {}
        window_rows: dict[str, sqlite3.Row] = {}
        if anchor_ids:
            with self._connection() as connection:
                anchor_rows = _fetch_rows(connection, anchor_ids)
                window_rows = dict(anchor_rows)
                rel_ph = ", ".join("?" for _ in _REPLY_RELATIONS)
                for start in range(0, len(anchor_ids), 500):
                    batch = anchor_ids[start : start + 500]
                    ph = ", ".join("?" for _ in batch)
                    for row in connection.execute(
                        f"SELECT source_artifact_id, target_artifact_id FROM artifact_links "
                        f"WHERE relation IN ({rel_ph}) "
                        f"AND (source_artifact_id IN ({ph}) OR target_artifact_id IN ({ph}))",
                        [*_REPLY_RELATIONS, *batch, *batch],
                    ):
                        reply_targets.setdefault(str(row[0]), []).append(str(row[1]))
                        reply_children.setdefault(str(row[1]), []).append(str(row[0]))
                all_anchors = [
                    (
                        aid,
                        str(anchor["parent_artifact_id"]),
                        str(anchor["entity"]),
                        int(anchor["order_group"]),
                        anchor["order_value"],
                    )
                    for aid, anchor in anchor_rows.items()
                    if anchor["parent_artifact_id"] and not _echo(anchor)
                ]
                batch_size = constants.EXCERPT_ANCHOR_BATCH_SIZE
                for start in range(0, len(all_anchors), batch_size):
                    batch_anchors = all_anchors[start : start + batch_size]
                    before_by_anchor: dict[str, list[sqlite3.Row]] = {
                        aid: [] for aid, *_ in batch_anchors
                    }
                    after_by_anchor: dict[str, list[sqlite3.Row]] = {
                        aid: [] for aid, *_ in batch_anchors
                    }
                    for op, direction, lim, bucket in (
                        ("<", "DESC", before_n, before_by_anchor),
                        (">", "ASC", after_n, after_by_anchor),
                    ):
                        if lim <= 0:
                            continue
                        # Indexed range scan on artifact_source_order_neighbors per anchor
                        # avoids materializing and sorting whole conversations.
                        inner_sql = (
                            f"SELECT ? AS anchor_id, {select_cols} "
                            f"FROM artifact_source_order AS o "
                            f"JOIN artifacts AS a ON a.artifact_id = o.artifact_id "
                            f"WHERE o.parent_artifact_id = ? "
                            f"  AND o.entity = ? "
                            f"  AND o.active = 1 "
                            f"  AND (o.order_group, o.order_value, o.artifact_id) {op} (?, ?, ?) "
                            f"  AND {base_where} "
                            f"ORDER BY o.order_group {direction}, o.order_value {direction}, o.artifact_id {direction} "
                            f"LIMIT ?"
                        )
                        sql = (
                            inner_sql
                            if len(batch_anchors) == 1
                            else " UNION ALL ".join(f"SELECT * FROM ({inner_sql})" for _ in batch_anchors)
                        )
                        params: list[object] = []
                        for aid, parent_id, entity, og, ov in batch_anchors:
                            params.extend((aid, parent_id, entity, og, ov, aid, *scope_params, lim))
                        for row in connection.execute(sql, params):
                            bucket[str(row["anchor_id"])].append(row)
                            window_rows[str(row["artifact_id"])] = row
                    for aid, *_ in batch_anchors:
                        before_rows = before_by_anchor[aid]
                        after_rows = after_by_anchor[aid]
                        neighbor_windows[aid] = [
                            r
                            for step in range(max(len(before_rows), len(after_rows)))
                            for r in (
                                *((after_rows[step],) if step < len(after_rows) else ()),
                                *((before_rows[step],) if step < len(before_rows) else ()),
                            )
                        ]
                linked_ids = [
                    rid
                    for rid in {r for ids in (*reply_targets.values(), *reply_children.values()) for r in ids}
                    if rid not in window_rows
                ]
                if linked_ids:
                    window_rows.update(_fetch_rows(connection, linked_ids))

        # Track covered source ranges per artifact so non-overlapping spans of a
        # long artifact are preserved independently.
        covered_ranges: dict[str, list[tuple[tuple[int, int], ArtifactSearchHit]]] = {}
        emitted_classes: dict[int, set[str]] = {}
        anchor_excerpts: dict[int, list[ArtifactSearchHit]] = {}
        excerpts: list[ArtifactSearchHit] = []
        excerpt_sources: dict[str, list[str]] = {}

        def _record_sources(aid: str, title: str, uri: str, *bodies: str) -> None:
            entry = excerpt_sources.get(aid)
            if entry is None:
                entry = [title, uri]
                excerpt_sources[aid] = entry
            for body in bodies:
                if body and body not in entry[2:]:
                    entry.append(body)

        for hit in hits:
            aid = hit.artifact_id
            if hit.matched_identity:
                excerpts.append(hit)
                continue
            if hit.entity not in {"message", "transcript-cue"}:
                if hit.entity in {"meeting", "transcript", "conversation"} and not hit.text.strip():
                    continue
                excerpts.append(hit)
                continue
            anchor = anchor_rows.get(aid)
            if anchor is None or _echo(anchor):
                continue
            anchor_title = str(anchor["title"] or "")
            anchor_uri = artifact_uri(str(anchor["entity"]), aid)
            raw_anchor_text = str(anchor["text_content"] or "")
            if not anchor["parent_artifact_id"]:
                excerpts.append(hit)
                _record_sources(aid, anchor_title, anchor_uri, raw_anchor_text)
                continue
            if hit.evidence_class == "burst" and any(
                is_self_echo(
                    line.split(":", 1)[0] if ":" in line else "",
                    line.split(":", 1)[1] if ":" in line else line,
                    query,
                    self_echo_authors,
                )
                for line in hit.text.splitlines()
            ):
                hit = hit.model_copy(update={"text": raw_anchor_text})
            hit_range = _hit_span(hit, len(raw_anchor_text))
            existing_hit: ArtifactSearchHit | None = None
            for cov_range, cov_hit in covered_ranges.get(aid, ()):
                if _ranges_overlap(hit_range, cov_range):
                    existing_hit = cov_hit
                    break
            if existing_hit is not None:
                if aid != existing_hit.artifact_id and hit.artifact_uri != existing_hit.artifact_uri:
                    for target in anchor_excerpts.get(id(existing_hit), ()):
                        if hit.artifact_uri not in target.supporting_artifact_uris:
                            target.supporting_artifact_uris.append(hit.artifact_uri)
                classes = emitted_classes.setdefault(id(existing_hit), set())
                if hit.evidence_class not in classes:
                    classes.add(hit.evidence_class)
                    collapsed = hit.model_copy(
                        update={
                            "artifact_id": existing_hit.artifact_id,
                            "artifact_uri": existing_hit.artifact_uri,
                            "anchor_artifact_uri": existing_hit.anchor_artifact_uri,
                            "text": existing_hit.text,
                            "segment_start": existing_hit.segment_start,
                            "segment_end": existing_hit.segment_end,
                            "supporting_artifact_uris": list(existing_hit.supporting_artifact_uris),
                        }
                    )
                    anchor_excerpts.setdefault(id(existing_hit), []).append(collapsed)
                    excerpts.append(collapsed)
                continue

            # When the hit targets an interior sub-span of a long artifact, keep
            # its exact source range instead of replacing it with the artifact head.
            if _hit_is_subspan(hit, raw_anchor_text):
                slice_text = _row_text(anchor, slice_span=hit_range)
                if not slice_text:
                    slice_text = hit.text
                preserved = hit.model_copy(
                    update={
                        "text": slice_text,
                        "segment_start": hit_range[0],
                        "segment_end": hit_range[1],
                    }
                )
                covered_ranges.setdefault(aid, []).append((hit_range, preserved))
                emitted_classes.setdefault(id(preserved), set()).add(hit.evidence_class)
                anchor_excerpts.setdefault(id(preserved), []).append(preserved)
                _record_sources(aid, anchor_title, anchor_uri, raw_anchor_text)
                excerpts.append(preserved)
                continue

            anchor_dt = parse_utc(anchor["occurred_at"])
            anchor_parent = str(anchor["parent_artifact_id"] or "")
            anchor_meeting = anchor["meeting_id"] if meeting_scoped else None
            candidates: list[tuple[sqlite3.Row, bool]] = [
                (anchor, False),
                *(
                    (window_rows[rid], False)
                    for rid in (*reply_targets.get(aid, ()), *reply_children.get(aid, ()))
                    if rid in window_rows
                ),
                *((r, True) for r in neighbor_windows.get(aid, ())),
            ]
            chosen: dict[str, sqlite3.Row] = {}
            header = str(hit.title or anchor["title"] or "").strip()
            used_chars = len(header) + 1 if header else 0
            for row, check_gap in candidates:
                rid = str(row["artifact_id"])
                if rid in chosen or _echo(row):
                    continue
                # Never cross a conversation/transcript boundary.
                if str(row["parent_artifact_id"] or "") != anchor_parent:
                    continue
                if meeting_scoped and row["meeting_id"] != anchor_meeting:
                    continue
                if check_gap and anchor_dt is not None:
                    row_dt = parse_utc(row["occurred_at"])
                    if row_dt is not None and abs(row_dt - anchor_dt) > _EXCERPT_MAX_GAP:
                        continue
                line = _format_line(row)
                if not line:
                    continue
                needed = len(line) + (1 if chosen else 0)
                if chosen and used_chars + needed > max_chars:
                    continue
                chosen[rid] = row
                used_chars += needed

            if len(chosen) <= 1:
                covered_ranges.setdefault(aid, []).append((hit_range, hit))
                emitted_classes.setdefault(id(hit), set()).add(hit.evidence_class)
                anchor_excerpts.setdefault(id(hit), []).append(hit)
                _record_sources(aid, anchor_title, anchor_uri, raw_anchor_text)
                excerpts.append(hit)
                continue

            ordered_chosen = sorted(
                chosen.values(),
                key=lambda r: (int(r["order_group"]), float(r["order_value"]), str(r["artifact_id"])),
            )
            visible_rows: list[sqlite3.Row] = []
            visible_lines: list[str] = []
            offset = len(header) + 1 if header else 0
            for r in ordered_chosen:
                if not (line := _format_line(r)):
                    continue
                sep = 1 if visible_lines else 0
                if visible_lines and offset + sep + len(line) > max_chars:
                    break
                if not visible_lines and offset >= max_chars:
                    break
                visible_rows.append(r)
                visible_lines.append(line)
                offset += sep + len(line)
            joined_lines = "\n".join(visible_lines)
            excerpt_text = (f"{header}\n{joined_lines}" if header else joined_lines)[:max_chars]
            supporting_uris = list(hit.supporting_artifact_uris)
            for r in visible_rows:
                row_uri = artifact_uri(str(r["entity"]), str(r["artifact_id"]))
                if row_uri != hit.artifact_uri and row_uri not in supporting_uris:
                    supporting_uris.append(row_uri)
            expanded = hit.model_copy(
                update={
                    "text": excerpt_text,
                    "segment_start": 0,
                    "segment_end": len(excerpt_text),
                    "supporting_artifact_uris": supporting_uris,
                }
            )
            for r in visible_rows:
                rid = str(r["artifact_id"])
                r_len = len(str(r["text_content"] or ""))
                covered_ranges.setdefault(rid, []).append(((0, max(r_len, 1)), expanded))
            if aid not in {str(r["artifact_id"]) for r in visible_rows}:
                covered_ranges.setdefault(aid, []).append((hit_range, expanded))
            emitted_classes.setdefault(id(expanded), set()).add(hit.evidence_class)
            anchor_excerpts.setdefault(id(expanded), []).append(expanded)
            extra_bodies = [str(r["text_content"] or "") for r in visible_rows]
            if len(visible_rows) >= 2:
                extra_bodies.append("\n".join(extra_bodies))
            _record_sources(aid, anchor_title, anchor_uri, *extra_bodies)
            excerpts.append(expanded)
        return excerpts, {aid: tuple(parts) for aid, parts in excerpt_sources.items()}

    def find_identity(
        self,
        identity: str,
        scope: ArtifactScope | None = None,
        limit: int = 20,
    ) -> list[ArtifactSearchHit]:
        """Return active artifacts that match one exact provider identity."""
        identity = identity.strip().strip('"')
        if not identity:
            return []
        if limit <= 0:
            raise ValueError("The artifact identity limit must be positive.")
        limit = min(limit, 100)
        selected_scope = scope or ArtifactScope()
        scope_conditions, scope_params = _scope_where(selected_scope, "a", meeting_lineage=False)
        conditions = [
            "a.deleted_at IS NULL",
            "a.redacted_at IS NULL",
            "a.last_event_id != ''",
            active_ancestor_predicate("a"),
            *scope_conditions,
        ]
        tail_params = [*scope_params, limit]

        # Provider aliases are normalized outside FTS. Query them before the
        # Fast indexed identity lookup first; fall back to suffix scan only on miss.
        indexed_params = [identity, identity, identity, *tail_params]
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                WITH identity_candidates AS (
                    SELECT artifact_id, 0 AS identity_rank
                    FROM artifacts
                    WHERE artifact_id = ?
                    UNION ALL
                    SELECT artifact_id, 1 AS identity_rank
                    FROM artifacts
                    WHERE external_id = ?
                    UNION ALL
                    SELECT artifact_id, 2 AS identity_rank
                    FROM artifact_aliases
                    WHERE alias_value = ?
                ), ranked_candidates AS (
                    SELECT artifact_id, MIN(identity_rank) AS identity_rank
                    FROM identity_candidates
                    GROUP BY artifact_id
                )
                SELECT a.*, ranked_candidates.identity_rank
                FROM ranked_candidates
                JOIN artifacts AS a
                    ON a.artifact_id = ranked_candidates.artifact_id
                WHERE {' AND '.join(conditions)}
                ORDER BY
                    ranked_candidates.identity_rank,
                    COALESCE(a.occurred_at, '') DESC,
                    a.artifact_id
                LIMIT ?
                """,
                indexed_params,
            ).fetchall()
            if (
                not rows
                and len(identity) >= 3
                and not any(character.isspace() for character in identity)
            ):
                rows = connection.execute(
                    f"""
                    SELECT a.*, 2 AS identity_rank
                    FROM artifacts AS a
                    WHERE substr(a.external_id, -(length(?) + 1)) = ':' || ?
                      AND {' AND '.join(conditions)}
                    ORDER BY
                        COALESCE(a.occurred_at, '') DESC,
                        a.artifact_id
                    LIMIT ?
                    """,
                    [identity, identity, *tail_params],
                ).fetchall()
        return [
            self._search_hit(
                row,
                score=1.0,
                query=identity,
                matched_identity=identity,
            )
            for row in rows
        ]

    @query_stage("artifact_exact")
    def get(
        self,
        reference: str,
        scope: ArtifactScope | None = None,
    ) -> ArtifactSearchHit:
        """Return one exact active artifact for internal identity routing."""
        entity, artifact_value = parse_artifact_uri(reference)
        selected_scope = scope or ArtifactScope()
        scope_conditions, scope_params = _scope_where(selected_scope, "", meeting_lineage=False)
        conditions = [
            "artifact_id = ?",
            "entity = ?",
            "deleted_at IS NULL",
            "redacted_at IS NULL",
            "last_event_id != ''",
            active_ancestor_predicate("artifacts"),
            *scope_conditions,
        ]
        parameters: list[object] = [artifact_value, entity, *scope_params]
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM artifacts WHERE " + " AND ".join(conditions),
                parameters,
            ).fetchone()
        if row is None:
            raise KeyError(
                "The artifact reference does not exist, is inactive, or is out of scope."
            )
        return self._search_hit(row, score=1.0)

    @staticmethod
    def _search_hit(
        row: sqlite3.Row,
        *,
        score: float | None = None,
        query: str | None = None,
        matched_identity: str = "",
    ) -> ArtifactSearchHit:
        if score is None:
            relevance = max(0.0, -float(row["lexical_score"]))
            score = relevance / (1.0 + relevance)
        text, segment_start, segment_end = _bounded_search_span(
            str(row["text_content"]), query
        )
        meeting_id = None
        # Search queries add no ancestor column, so callers receive it only
        # when the result row already contains the derived value.
        if "meeting_artifact_id" in row.keys() and row["meeting_artifact_id"]:
            meeting_id = str(row["meeting_artifact_id"])
        return ArtifactSearchHit(
            artifact_id=str(row["artifact_id"]),
            artifact_uri=artifact_uri(
                str(row["entity"]),
                str(row["artifact_id"]),
            ),
            entity=str(row["entity"]),
            source=str(row["source"]),
            source_instance=str(row["source_instance"]),
            external_id=str(row["external_id"]),
            title=str(row["title"]),
            text=text,
            author_name=str(row["author_name"]),
            occurred_at=row["occurred_at"],
            score=score,
            evidence_class="raw",
            segment_start=segment_start,
            segment_end=segment_end,
            anchor_artifact_uri=artifact_uri(
                str(row["entity"]), str(row["artifact_id"])
            ),
            parent_artifact_uri=(
                artifact_uri(
                    str(row["parent_entity"]), str(row["parent_artifact_id"])
                )
                if (
                    row["parent_artifact_id"] is not None
                    and "parent_entity" in row.keys()
                    and row["parent_entity"] is not None
                )
                else None
            ),
            meeting_artifact_uri=(
                artifact_uri("meeting", meeting_id) if meeting_id else None
            ),
            continuation=(segment_start > 0 or segment_end < len(str(row["text_content"]))),
            matched_identity=matched_identity,
        )

    def read(
        self,
        reference: str,
        cursor: str | None = None,
        direction: ReadDirection = "around",
        limit: int = 20,
        *,
        include_payload: bool = False,
    ) -> ArtifactReadResponse:
        if direction not in {"around", "before", "after"}:
            raise ValueError("The artifact read direction is invalid.")
        if limit <= 0:
            raise ValueError("The artifact read limit must be positive.")
        limit = min(limit, 200)
        entity, artifact_value = parse_artifact_uri(reference)
        with self._connection() as connection:
            focus = connection.execute(
                f"""
                SELECT * FROM artifacts
                WHERE artifact_id = ? AND entity = ?
                  AND deleted_at IS NULL AND redacted_at IS NULL
                  AND last_event_id != ''
                  AND {active_ancestor_predicate("artifacts")}
                """,
                (artifact_value, entity),
            ).fetchone()
            if focus is None:
                raise KeyError("The artifact reference does not exist or is inactive.")
            if include_payload:
                return ArtifactReadResponse(
                    focus=reference,
                    records=[self._read_record(focus, include_payload=True)],
                )

            base_sql, base_parameters, includes_focus = self._context_query(focus)
            rows, previous, following = self._page(
                connection,
                base_sql,
                base_parameters,
                focus,
                cursor,
                direction,
                limit,
                includes_focus,
            )
        return ArtifactReadResponse(
            focus=reference,
            records=[self._read_record(row) for row in rows],
            previous_cursor=previous,
            next_cursor=following,
        )

    @staticmethod
    def _context_query(
        focus: sqlite3.Row,
    ) -> tuple[str, list[object], bool]:
        entity = str(focus["entity"])
        active = "a.deleted_at IS NULL AND a.redacted_at IS NULL AND a.last_event_id != ''"
        if entity == "conversation":
            return (
                CONVERSATION_CONTEXT_SQL,
                [focus["artifact_id"]],
                False,
            )
        if entity == "transcript":
            return (
                f"SELECT a.* FROM artifacts AS a WHERE {active} "
                "AND a.parent_artifact_id = ? AND a.entity = 'transcript-cue'",
                [focus["artifact_id"]],
                False,
            )
        if entity in {"message", "transcript-cue"}:
            return (
                f"SELECT a.* FROM artifacts AS a WHERE {active} "
                "AND a.parent_artifact_id = ? AND a.entity = ?",
                [focus["parent_artifact_id"], entity],
                True,
            )
        if entity == "meeting":
            return (
                MEETING_CONTEXT_SQL,
                [focus["artifact_id"]] * 3,
                False,
            )
        return (
            f"SELECT a.* FROM artifacts AS a WHERE {active} "
            "AND a.artifact_id = ?",
            [focus["artifact_id"]],
            True,
        )

    def _page(
        self,
        connection: sqlite3.Connection,
        base_sql: str,
        base_parameters: list[object],
        focus: sqlite3.Row,
        cursor: str | None,
        direction: ReadDirection,
        limit: int,
        includes_focus: bool,
    ) -> tuple[list[sqlite3.Row], str | None, str | None]:
        if direction == "around" and includes_focus and cursor is None:
            before_limit = limit // 2
            after_limit = limit - before_limit - 1
            key = (str(focus["occurred_at"] or ""), str(focus["artifact_id"]))
            before = self._query_page(
                connection,
                base_sql,
                base_parameters,
                "<",
                key,
                before_limit,
                descending=True,
            )
            after = self._query_page(
                connection,
                base_sql,
                base_parameters,
                ">",
                key,
                after_limit,
            )
            rows = [*reversed(before), focus, *after]
            previous = _cursor_encode(rows[0]) if before_limit and len(before) == before_limit else None
            following = _cursor_encode(rows[-1]) if after_limit and len(after) == after_limit else None
            return rows, previous, following

        if cursor is not None:
            key = _cursor_decode(cursor)
        elif includes_focus:
            key = (str(focus["occurred_at"] or ""), str(focus["artifact_id"]))
        elif direction == "before":
            key = ("\U0010ffff", "\U0010ffff")
        else:
            key = ("", "")
        operator: Literal["<", ">"] = "<" if direction == "before" else ">"
        rows = self._query_page(
            connection,
            base_sql,
            base_parameters,
            operator,
            key,
            limit,
            descending=direction == "before",
        )
        if direction == "before":
            rows.reverse()
        previous = (
            _cursor_encode(rows[0])
            if rows and direction == "before" and len(rows) == limit
            else None
        )
        following = (
            _cursor_encode(rows[-1])
            if rows and direction != "before" and len(rows) == limit
            else None
        )
        return rows, previous, following

    @staticmethod
    def _query_page(
        connection: sqlite3.Connection,
        base_sql: str,
        base_parameters: list[object],
        operator: Literal["<", ">"],
        key: tuple[str, str],
        limit: int,
        *,
        descending: bool = False,
    ) -> list[sqlite3.Row]:
        if limit <= 0:
            return []
        order = "DESC" if descending else "ASC"
        source_order = connection.execute(
            "SELECT order_group, order_value FROM artifact_source_order WHERE artifact_id = ?", (key[1],)
        ).fetchone()
        if source_order is not None:
            position = (source_order[0], source_order[1], key[1])
        elif key[1] in {"", "\U0010ffff"}:
            position = (4, 0, "") if operator == "<" else (-1, 0, "")
        else:
            raise ValueError("The artifact cursor source is not available.")
        return connection.execute(
            f"""
            SELECT a.* FROM ({base_sql}) AS a
            JOIN artifact_source_order AS o ON o.artifact_id = a.artifact_id
            WHERE (o.order_group, o.order_value, a.artifact_id) {operator} (?, ?, ?)
            ORDER BY o.order_group {order}, o.order_value {order}, a.artifact_id {order}
            LIMIT ?
            """,
            [*base_parameters, *position, limit],
        ).fetchall()

    @staticmethod
    def _read_record(
        row: sqlite3.Row,
        *,
        include_payload: bool = False,
    ) -> ArtifactReadRecord:
        payload = json.loads(row["payload_json"]) if include_payload else None
        return ArtifactReadRecord(
            reference=artifact_uri(
                str(row["entity"]),
                str(row["artifact_id"]),
            ),
            entity=str(row["entity"]),
            title=str(row["title"]),
            text=str(row["text_content"]),
            author_name=str(row["author_name"]),
            occurred_at=row["occurred_at"],
            payload=payload,
        )
