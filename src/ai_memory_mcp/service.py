from __future__ import annotations

import importlib.metadata
import hashlib
import json
import os
import platform
import sqlite3
import stat
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .artifacts.identity import ARTIFACT_ID_PATTERN, parse_artifact_uri
from .artifacts.context import active_ancestor_predicate
from .artifacts.models import ArtifactReadResponse, ArtifactScope
from .artifacts.schema import (
    ClosingSQLiteConnection,
    artifact_database_status,
    connect_artifact_db,
    require_current_artifact_schema,
)
from .artifacts.search import ArtifactSearch
from . import constants
from .constants import (
    EXACT_NOTE_MAX_CHARS as EXACT_NOTE_MAX_CHARACTERS,
)
from .audit import append_event, logging_status
from .query_log import current_trace, log_library_query, query_stage, trace_progress
from .rerank import (
    NullReranker,
    Reranker,
    RerankerUnavailable,
    _is_bare_lookup,
    create_reranker,
    rerank_hits,
)
from .config import Settings, hidden_file_ids, is_path_hidden
from .memory_graph import MemoryGraph
from .generation import (
    current_graph_path,
    GRAPH_LAYER,
    LEGACY_GRAPH_LAYER,
    graph_layer,
    generation_health,
    lease_current_generation,
    load_current_generation,
    manifest_component_path,
)
from .index import (
    IDENTIFIER_ALIAS_PRIORITY,
    INELIGIBLE_DIRS,
    NAME_PRIORITIES,
    MemoryIndex,
    current_index_path,
    index_schema_matches,
)
from .freshness import markdown_freshness, publish_markdown_freshness, reconcile_markdown
from .models import (
    ArtifactIndexResult,
    CanonicalMemoryStatus,
    ChangedSections,
    ArtifactDatabaseStatus,
    ArtifactVectorStatus,
    GenerationStatus,
    GraphStatus,
    IndexStatus,
    LoggingStatus,
    MemoryQualityStatus,
    RecallCitation,
    RecallEvidence,
    RecallRelationship,
    RecallResponse,
    RecallExecutionState,
    RuntimeStatus,
    ScopeFilter,
    SearchHit,
    StatusResponse,
    SyncIndexResult,
    SyncResponse,
)
from .retrieval import (
    RAW_ARTIFACT_WARNING,
    RetrievalEngine,
    _has_exact_match,
    _quoted_phrases,
    merge_artifact_evidence,
    raw_query_identifiers,
)
from .recall_gate import (
    CONTRADICTION_REASON,
    GateContext,
    GateDecision,
    Section,
    build_gate_context,
    check_note,
    gate_hits,
    period_bound,
)
from .recall_masking import RecallMasker, Sources, note_masker, payload_sources
from .slices import active_sections
from .text import (
    deduplicate_leading_heading,
    identifier_in,
    query_identifiers,
    tokenize,
)
MASKING_WARNING = (
    "Secret-like values are masked as [REDACTED_...]. "
    "Set include_secrets only when the user asks for the value."
)
ARTIFACT_PROVIDER_ERRORS = (
    FileNotFoundError,
    OSError,
    RuntimeError,
    ValueError,
    sqlite3.DatabaseError,
)

_SLICE_FIELDS = (
    "slice_id",
    "slice_kind",
    "slice_status",
    "slice_sha256",
    "line_start",
    "line_end",
)
_EXACT_QUERY_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("find", "memory"),
    ("get", "memory"),
    ("open", "memory"),
    ("show", "memory"),
    ("get",),
    ("open",),
    ("show",),
    ("recall",),
)


def _exact_note_window(body: str, query: str, max_chars: int) -> tuple[str, bool]:
    """Return a bounded window of ``body`` centered on a late query match."""
    if len(body) <= max_chars:
        return body, False
    body_cf = body.casefold()
    match_pos = -1
    for identifier in query_identifiers(query):
        pos = body_cf.find(identifier.casefold())
        if pos >= 0:
            match_pos = pos
            break
    if match_pos < 0:
        candidate = query.strip()
        if candidate:
            pos = body_cf.find(candidate.casefold())
            if pos >= 0:
                match_pos = pos
    margin = constants.EXACT_NOTE_MATCH_MARGIN_CHARS
    if match_pos < 0 or match_pos + margin <= max_chars:
        return body[:max_chars], True
    start = max(0, match_pos - max_chars // 2)
    end = min(len(body), start + max_chars)
    start = max(0, end - max_chars)
    if start > 0:
        nl = body.find("\n", start, min(end, start + margin))
        if nl != -1 and nl + 1 < match_pos:
            start = nl + 1
    return body[start:end], True


def _handle_artifact_db_error(
    exc: Exception,
    execution_state: _RecallExecution,
    *,
    artifact_filters: bool,
) -> str:
    """Record artifact FTS/DB failure state and return the user warning."""
    if isinstance(exc, sqlite3.DatabaseError):
        error_text = str(exc).casefold()
        is_corrupt = (
            not isinstance(exc, sqlite3.OperationalError)
            or "malformed" in error_text
            or "corrupt" in error_text
        )
        if is_corrupt:
            execution_state.reason_codes.append("artifact_fts_corrupt")
            return (
                "Artifact lexical FTS index is corrupt; run "
                "ai-memory-artifact rebuild-fts. Artifact vector search "
                "remains available."
            )
    execution_state.reason_codes.append("artifact_unavailable")
    return (
        "Artifact database is not available for this filter."
        if artifact_filters
        else "Artifact database is not available."
    )


def _identity_digest(value: Any) -> str:
    """Return the SHA-256 digest of a memory ID, as the audit evidence uses."""
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _has_text(body: str) -> bool:
    """Return True when a note body has a line that is not a heading."""
    return any(
        line.strip() and not line.lstrip().startswith("#") for line in body.splitlines()
    )


def _slice_fields(hit: Any) -> dict[str, Any]:
    """Return the slice identity and line span of one search hit."""
    return {
        name: getattr(hit, name)
        for name in _SLICE_FIELDS
        if getattr(hit, name, None) is not None
    }


def _parse_error_warning(parse_errors: list[dict[str, str]]) -> str | None:
    if not parse_errors:
        return None
    source_ids = {str(item.get("source_id") or "") for item in parse_errors if item.get("source_id")}
    multi_source = len(source_ids) > 1 or any(
        str(item.get("source_id") or "") not in ("", "core") for item in parse_errors
    )
    paths: list[str] = []
    for item in parse_errors:
        rel = str(item.get("path") or "")
        if not rel:
            continue
        src_id = str(item.get("source_id") or "")
        paths.append(f"{src_id}/{rel}" if (multi_source and src_id) else rel)
    if not paths:
        return None
    shown = ", ".join(paths[:3])
    if len(paths) > 3:
        shown = f"{shown} (+{len(paths) - 3} more)"
    noun = "note" if len(paths) == 1 else "notes"
    return f"{len(paths)} {noun} could not be parsed: {shown}"


def _asks_for_exact_text(query: str) -> bool:
    """Return True when a query is only an ID, such as a ticket, or a quoted phrase."""
    # Names such as UTF-8, v2.7, and on-call are words, not IDs. The ranking
    # does not count a phrase of less than four characters as exact.
    phrases = _quoted_phrases(query)
    exact = any(len(phrase) >= 4 for phrase in phrases) if phrases else raw_query_identifiers(query)
    return bool(exact) and _is_bare_lookup(query)


def _period_summary(
    changed: ChangedSections,
    shown: int,
    *,
    exact: bool,
    replaced: dict[str, str],
    chats_searched: bool,
) -> str:
    """Tell what a recall with a period searched, so that an empty result is clear."""
    count = len(changed.sections)
    parts = [f"Note sections that changed in this period: {count}. Returned: {shown}."]
    if exact:
        parts.append("The query is an ID or a quoted phrase, so only its matches are returned.")
    elif shown < count:
        parts.append("To see the others, use a higher limit or a shorter period.")
    # A replacement that changed in the period is itself a result.
    current = set(changed.sections.values())
    outside = [new for new in replaced.values() if new not in current]
    if outside:
        names = ", ".join(list(dict.fromkeys(outside))[:3])
        parts.append(
            f"Notes left out because a note outside this period replaces them: {len(outside)}. "
            f"Current notes: {names}."
        )
    if changed.undated_notes:
        parts.append(f"Notes not searched because they have no valid date: {changed.undated_notes}.")
    if not chats_searched:
        parts.append(
            "Chats were not searched, because a note filter does not apply to them. "
            "To search them, repeat the call without the note filter."
        )
    return " ".join(parts)


def _status_warning_summary(status_warnings: list[dict[str, str]]) -> str | None:
    """Summarize unknown-status warnings into one bounded message."""
    entries: list[str] = []
    for item in status_warnings:
        warn = str(item.get("warning") or "")
        if not warn:
            continue
        src = str(item.get("source_id") or "")
        rel = str(item.get("path") or "")
        loc = f"{src}/{rel}" if src and rel else rel
        entries.append(f"{loc}: {warn}" if loc else warn)
    if not entries:
        return None
    shown = "; ".join(entries[:3])
    if len(entries) > 3:
        shown = f"{shown} (+{len(entries) - 3} more)"
    noun = "entry has" if len(entries) == 1 else "entries have"
    return f"{len(entries)} {noun} an unknown status (indexed as 'needs-review'): {shown}"


def _schema_mismatch_confirmed(path: Path) -> bool:
    """Return whether a schema mismatch was read from the file itself.

    ``index_schema_matches`` returns False for both a mismatch and a read
    error. This probe separates them: it returns False when the file could
    not be read now (a lock, a busy database, or another I/O error).
    """
    try:
        with sqlite3.connect(
            f"file:{path.as_posix()}?mode=ro",
            uri=True,
            factory=ClosingSQLiteConnection,
        ) as connection:
            connection.execute("PRAGMA busy_timeout = 5000")
            connection.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone()
    except sqlite3.OperationalError as exc:
        message = str(exc).casefold()
        # A missing metadata table is a confirmed mismatch. Any other
        # operational error (locked, busy, unable to open, disk I/O) is not.
        return "no such table" in message
    except sqlite3.DatabaseError:
        # The file is readable but is not a valid database.
        return True
    except OSError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class RecallGeneration:
    generation_id: str | None
    engine: RetrievalEngine | None
    artifact_search: ArtifactSearch | None
    artifact_vector_path: Path | None
    artifact_change_counter: int | None
    warnings: tuple[str, ...] = ()
    reason_codes: tuple[str, ...] = ()
    raw_change_counter: int | None = None

    def sources(self, ids: list[str]) -> Sources:
        """Return the complete texts of notes and raw artifacts by their IDs."""
        artifacts = [item for item in ids if ARTIFACT_ID_PATTERN.fullmatch(item)]
        notes = sorted(set(ids) - set(artifacts))
        return {
            **(self.artifact_search.sources(artifacts) if self.artifact_search and artifacts else {}),
            **(self.engine.index.sources(notes) if self.engine and notes else {}),
        }


class MemoryService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self._engine: RetrievalEngine | None = None
        self._pinned_engine: ContextVar[RetrievalEngine | None] = ContextVar(
            "ai_memory_pinned_engine",
            default=None,
        )
        self._artifact_schema_verified: Path | None = None
        self._markdown_schema_checks: dict[Path, bool] = {}
        self._artifact_schema_lock = threading.Lock()

    def _reranker(self) -> Reranker:
        return create_reranker(self.settings)

    @property
    def engine(self) -> RetrievalEngine:
        pinned = self._pinned_engine.get()
        if pinned is not None:
            return pinned
        if self._engine is None:
            self._engine = RetrievalEngine(self.settings)
        return self._engine

    @staticmethod
    def _graph_matches_generation(
        generation: dict[str, Any],
        graph_path: Path,
        graph_health: dict[str, Any],
    ) -> bool:
        expected = graph_layer(generation.get("layers"))
        if not isinstance(expected, dict):
            return False
        digest = hashlib.sha256()
        try:
            with graph_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return bool(
                int(expected.get("bytes", -1)) == graph_path.stat().st_size
                and int(expected.get("corpus_size", -1))
                == int(graph_health.get("nodes", -2))
                and int(expected.get("edges", -1))
                == int(graph_health.get("edges", -2))
                and str(expected.get("sha256", "")) == digest.hexdigest()
            )
        except (OSError, TypeError, ValueError):
            return False

    def _markdown_schema_current(self, markdown_path: Path) -> bool:
        # Published generation files are immutable, so one confirmed check per
        # path is enough. A check that could not read the file is not cached:
        # a transient lock must not mark a valid generation as outdated for
        # the lifetime of the worker.
        cached = self._markdown_schema_checks.get(markdown_path)
        if cached is not None:
            return cached
        result = index_schema_matches(markdown_path)
        if result or _schema_mismatch_confirmed(markdown_path):
            self._markdown_schema_checks[markdown_path] = result
        return result

    def _generation_needs_index_upgrade(
        self,
        generation: dict[str, Any] | None,
    ) -> bool:
        if generation is None:
            return False
        markdown_path = manifest_component_path(
            self.settings,
            generation,
            "markdown_snapshot",
        )
        return markdown_path is not None and not self._markdown_schema_current(
            markdown_path
        )

    def _engine_for_generation(
        self,
        generation: dict[str, Any] | None,
    ) -> RetrievalEngine | None:
        markdown_path = (
            manifest_component_path(
                self.settings,
                generation,
                "markdown_snapshot",
            )
            if generation is not None
            else current_index_path(self.settings)
        )
        if markdown_path is None:
            return None
        if generation is not None and not self._markdown_schema_current(
            markdown_path
        ):
            # A generation from an earlier release uses an older index schema.
            # Current queries need newer columns, so recall must not open it.
            return None
        generation_id = (
            str(generation["generation_id"])
            if generation is not None
            else None
        )
        graph_path = (
            manifest_component_path(
                self.settings,
                generation,
                "graph_snapshot",
            )
            if generation is not None
            else current_graph_path(self.settings)
        )
        if generation is not None and graph_path is None:
            # A missing generation component must not fall back to a graph from
            # another generation. The adapter reports this sentinel as absent.
            graph_path = self.settings.state_dir / ".missing-generation-graph"
        if (
            self._engine is not None
            and self._engine.generation_id == generation_id
            and self._engine.index.path == markdown_path
            and self._engine.graph.graph_path == graph_path
        ):
            # Published generation files are immutable. A warm worker can reuse
            # their validated engine without hashing the graph on every request.
            try:
                self._engine.index.metadata()
                return self._engine
            except (OSError, TypeError, ValueError, sqlite3.DatabaseError):
                self._engine = None
        if graph_path is not None:
            try:
                graph_health = MemoryGraph(
                    graph_path,
                    primary_source_id=self.settings.primary_source_id,
                    source_ids=tuple(
                        source.source_id
                        for source in self.settings.retrieval_sources
                    ),
                ).health()
                if generation is not None and not self._graph_matches_generation(
                    generation,
                    graph_path,
                    graph_health,
                ):
                    graph_path = (
                        self.settings.state_dir / ".missing-generation-graph"
                    )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                graph_path = self.settings.state_dir / ".missing-generation-graph"
        if (
            self._engine is None
            or self._engine.generation_id != generation_id
            or self._engine.index.path != markdown_path
            or self._engine.graph.graph_path != graph_path
        ):
            try:
                self._engine = RetrievalEngine(
                    self.settings,
                    index_path=markdown_path,
                    graph_path=graph_path,
                    generation_id=generation_id,
                )
            except (OSError, TypeError, ValueError, sqlite3.DatabaseError):
                self._engine = None
                return None
        try:
            self._engine.index.metadata()
        except (OSError, TypeError, ValueError, sqlite3.DatabaseError):
            self._engine = None
            return None
        return self._engine

    @contextmanager
    def _pin_recall_generation(
        self,
        *,
        artifact_only: bool = False,
    ) -> Iterator[RecallGeneration]:
        with lease_current_generation(self.settings) as generation:
            # Artifact-only recalls must not load or validate the large Markdown
            # and graph engine. A fresh Windows worker can spend its full deadline
            # on that unrelated initialization before an exact artifact lookup.
            engine = (
                None
                if artifact_only
                else self._engine_for_generation(generation)
            )
            token = self._pinned_engine.set(engine)
            generation_id = (
                str(generation["generation_id"])
                if generation is not None
                else None
            )
            artifact_vector_path = (
                manifest_component_path(
                    self.settings,
                    generation,
                    "artifact_snapshot",
                )
                if generation is not None
                else None
            )
            if generation is None and (artifact_only or engine is None):
                from .artifacts.vector_index import current_artifact_index_path

                artifact_vector_path = current_artifact_index_path(
                    self.settings
                )
            expected_counter = (
                int(generation["artifact_change_counter"])
                if generation is not None
                else None
            )
            component_warnings: list[str] = []
            component_reasons: list[str] = []
            health = generation_health(self.settings)
            failure_at = str(health.get("last_failure", {}).get("at") or "")
            success_at = str(health.get("last_success", {}).get("at") or "")
            if failure_at and failure_at > success_at:
                component_reasons.append("refresh_failed")
                component_warnings.append(
                    "The latest coordinated refresh failed. Recall uses the "
                    "previous verified generation."
                )
            if generation is None and engine is not None and not artifact_only:
                component_reasons.append("generation_unavailable")
                component_warnings.append(
                    "A coordinated retrieval generation is not available."
                )
            elif (
                generation is not None
                and engine is None
                and not artifact_only
                and self._generation_needs_index_upgrade(generation)
            ):
                component_reasons.append("index_upgrade_required")
                component_warnings.append(
                    "The active retrieval generation uses an earlier index "
                    "schema. Run memory_sync to upgrade the index. Markdown "
                    "recall is not available until the upgrade completes."
                )
            elif (
                generation is not None
                and engine is None
                and not artifact_only
            ):
                component_reasons.append("markdown_unavailable")
                component_warnings.append(
                    "The Markdown component is missing from the active generation."
                )
            if generation is not None and artifact_vector_path is None:
                component_reasons.append("semantic_unavailable")
                component_warnings.append(
                    "The artifact semantic component is missing from the active "
                    "generation."
                )
            if engine is not None and not artifact_only:
                freshness = markdown_freshness(self.settings, engine.index.path)
                if freshness is None:
                    component_reasons.append("markdown_freshness_unknown")
                    component_warnings.append(
                        "Markdown freshness has not been reconciled."
                    )
                elif freshness["stale"]:
                    component_reasons.append("markdown_stale")
                    component_warnings.append(
                        "Canonical Markdown is newer than the active retrieval "
                        "generation."
                    )
                parse_warning = _parse_error_warning(engine.index.parse_errors())
                if parse_warning:
                    component_warnings.append(parse_warning)
            if (
                not artifact_only
                and generation is not None
                and manifest_component_path(
                    self.settings,
                    generation,
                    "graph_snapshot",
                )
                is None
            ):
                component_reasons.append("graph_unavailable")
                component_warnings.append(
                    "The graph component is missing from the active generation."
                )
            elif (
                engine is not None
                and engine.graph.graph_path.name == ".missing-generation-graph"
            ):
                component_reasons.append("graph_unavailable")
                component_warnings.append(
                    "The graph component is unavailable. Scoped lexical and "
                    "semantic recall remain available."
                )
            try:
                if generation is None and engine is not None and not artifact_only:
                    yield RecallGeneration(
                        generation_id=None,
                        engine=engine,
                        artifact_search=None,
                        artifact_vector_path=None,
                        artifact_change_counter=None,
                        warnings=tuple(component_warnings),
                        reason_codes=tuple(component_reasons),
                    )
                    return
                def _without_artifacts(unavailable: bool) -> RecallGeneration:
                    warnings = list(component_warnings)
                    reasons = list(component_reasons)
                    if unavailable:
                        reasons.append("artifact_unavailable")
                        warnings.append(
                            "Artifact database could not be opened; chats were not searched."
                        )
                    return RecallGeneration(
                        generation_id=generation_id,
                        engine=engine,
                        artifact_search=None,
                        artifact_vector_path=artifact_vector_path,
                        artifact_change_counter=expected_counter,
                        warnings=tuple(warnings),
                        reason_codes=tuple(reasons),
                    )

                if not self._artifact_schema_available():
                    yield _without_artifacts(
                        self.settings.artifact_db.exists() or generation is not None
                    )
                    return
                try:
                    connection = connect_artifact_db(
                        self.settings.artifact_db, read_only=True
                    )
                except ARTIFACT_PROVIDER_ERRORS:
                    yield _without_artifacts(True)
                    return
                with connection:
                    try:
                        # The first read starts one SQLite snapshot that remains stable
                        # for every raw artifact query in this recall.
                        connection.execute("BEGIN")
                        row = connection.execute(
                            "SELECT value FROM artifact_metadata "
                            "WHERE key = 'change_counter'"
                        ).fetchone()
                    except ARTIFACT_PROVIDER_ERRORS:
                        yield _without_artifacts(True)
                        return
                    current_counter = int(row[0]) if row is not None else -1
                    if expected_counter is not None and current_counter != expected_counter:
                        # Canonical FTS is transactionally current and remains safe
                        # during derived-index lag. Only semantic candidates stay pinned
                        # to the older generation watermark.
                        yield RecallGeneration(
                            generation_id=generation_id,
                            engine=engine,
                            artifact_search=ArtifactSearch(
                                self.settings,
                                connection=connection,
                            ),
                            artifact_vector_path=artifact_vector_path,
                            artifact_change_counter=expected_counter,
                            raw_change_counter=current_counter,
                            warnings=(
                                *component_warnings,
                                "Artifact semantic data is older than canonical raw "
                                "data. Raw artifact search remains available.",
                            ),
                            reason_codes=(*component_reasons, "semantic_lag"),
                        )
                        return
                    yield RecallGeneration(
                        generation_id=generation_id,
                        engine=engine,
                        artifact_search=ArtifactSearch(
                            self.settings,
                            connection=connection,
                        ),
                        artifact_vector_path=artifact_vector_path,
                        artifact_change_counter=current_counter,
                        raw_change_counter=current_counter,
                        warnings=tuple(component_warnings),
                        reason_codes=tuple(component_reasons),
                    )
            finally:
                self._pinned_engine.reset(token)

    @log_library_query
    def recall(
        self,
        query: str,
        *,
        source_id: str | None = None,
        root_scope: str | None = None,
        domain: str | None = None,
        record_type: str | None = None,
        collection: str | None = None,
        scope_kind: str | None = None,
        scope_id: str | None = None,
        repository: str | None = None,
        project: str | None = None,
        ticket: str | None = None,
        status: str = "active",
        path_prefix: str | None = None,
        source_label: str | None = None,
        source_instance: str | None = None,
        author_name: str | None = None,
        conversation: str | None = None,
        artifact_kind: str | None = None,
        date_from: str | date | None = None,
        date_to: str | date | None = None,
        limit: int | None = None,
        include_secrets: bool = False,
    ) -> RecallResponse:
        started = time.perf_counter()
        if root_scope and domain and root_scope.casefold() != domain.casefold():
            raise ValueError("root_scope and domain must identify the same domain.")
        effective_domain = domain or root_scope
        date_from = period_bound(date_from)
        date_to = period_bound(date_to, end=True)
        if date_from and date_to and date_from > date_to:
            raise ValueError("date_from must not be later than date_to.")
        # Retrieval telemetry records filter use, not private filter values.
        scope_payload = {
            "source_id": source_id is not None,
            "root_scope": root_scope is not None,
            "domain": domain is not None,
            "record_type": record_type is not None,
            "collection": collection is not None,
            "scope_kind": scope_kind is not None,
            "scope_id": scope_id is not None,
            "repository": repository is not None,
            "project": project is not None,
            "ticket": ticket is not None,
            "status_nondefault": status != "active",
            "path_prefix": path_prefix is not None,
            "source_label": source_label is not None,
            "source_instance": source_instance is not None,
            "author_name": author_name is not None,
            "conversation": conversation is not None,
            "artifact_kind": artifact_kind is not None,
            "date_from": date_from is not None,
            "date_to": date_to is not None,
            "limit": limit,
        }
        artifact_scope_requested = any(
            value is not None
            for value in (
                source_label,
                source_instance,
                author_name,
                conversation,
                artifact_kind,
            )
        )
        markdown_scope_requested = any(
            value is not None
            for value in (
                source_id,
                effective_domain,
                record_type,
                collection,
                scope_kind,
                scope_id,
                repository,
                project,
                ticket,
                path_prefix,
            )
        ) or status != "active"
        artifact_schema_available = self._artifact_schema_available()
        # All retrieval telemetry uses one privacy boundary. Markdown queries
        # and scope values can contain the same private data as raw artifacts.
        artifact_audit_route = True
        try:
            trace_progress("generation_pin")
            with self._pin_recall_generation(
                artifact_only=(
                    artifact_scope_requested
                    or query.strip().startswith("artifact://")
                ),
            ) as pinned:
                pin_ms = round((time.perf_counter() - started) * 1000, 3)
                trace_progress("retrieval")
                execution_state = RecallExecutionState(reason_codes=[
                    reason for reason in pinned.reason_codes
                    if not markdown_scope_requested or reason not in {"semantic_lag", "semantic_unavailable"}
                ])
                coverage = execution_state.coverage
                metadata: dict[str, str] = {}
                coverage.markdown_available = pinned.engine is not None
                coverage.artifact_lexical_available = pinned.artifact_search is not None
                if pinned.artifact_vector_path is not None:
                    try:
                        from .artifacts.schema import ClosingSQLiteConnection
                        with sqlite3.connect(pinned.artifact_vector_path.as_uri() + "?mode=ro", uri=True,
                                             factory=ClosingSQLiteConnection) as connection:
                            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
                        coverage.artifact_semantic_available = True
                        coverage.artifact_semantic_lag = max(
                            0, (pinned.raw_change_counter or 0) - int(metadata.get("artifact_change_counter", "0"))
                        )
                        coverage.observed_from = metadata.get("observed_from") or None
                        coverage.observed_to = metadata.get("observed_to") or None
                        for name in ("eligible_artifacts", "indexed_artifacts", "excluded_artifacts",
                                     "empty_artifacts", "failed_artifacts", "missing_absolute_time"):
                            setattr(coverage, name, int(metadata.get(name, "0")))
                    except (OSError, sqlite3.Error, TypeError, ValueError):
                        if not markdown_scope_requested:
                            execution_state.reason_codes.append("semantic_unavailable")
                excerpt_sources: dict[str, tuple[str, ...]] = {}
                response, diagnostics = self._recall(
                    query,
                    source_id=source_id,
                    root_scope=effective_domain,
                    record_type=record_type,
                    collection=collection,
                    scope_kind=scope_kind,
                    scope_id=scope_id,
                    repository=repository,
                    project=project,
                    ticket=ticket,
                    status=status,
                    path_prefix=path_prefix,
                    source_label=source_label,
                    source_instance=source_instance,
                    author_name=author_name,
                    conversation=conversation,
                    artifact_kind=artifact_kind,
                    date_from=date_from,
                    date_to=date_to,
                    limit=limit,
                    pinned=pinned,
                    execution_state=execution_state,
                    excerpt_sources=excerpt_sources,
                )

                def _sources_with_excerpts(ids: list[str]) -> Sources:
                    result: dict[str, tuple[str, ...]] = {}
                    missing: list[str] = []
                    for item_id in ids:
                        if item_id in excerpt_sources:
                            result[item_id] = excerpt_sources[item_id]
                        else:
                            missing.append(item_id)
                    if missing:
                        for item_id, texts in pinned.sources(missing).items():
                            result[item_id] = texts
                    return result

                self._postprocess_recall_response(
                    response,
                    include_secrets=include_secrets,
                    sources=_sources_with_excerpts if excerpt_sources else pinned.sources,
                )
                if pinned.engine is not None and "markdown" in execution_state.completed_providers:
                    if pinned.engine.provider_warning:
                        execution_state.reason_codes.append("semantic_unavailable")
                    if diagnostics.get("semantic_search", {}).get("budget_exhausted"):
                        execution_state.reason_codes.append("search_budget_exhausted")
                if execution_state.completed_providers == ["artifact_exact"]:
                    # Canonical identity lookup does not use derived indexes.
                    # Their lag or absence must not make the result partial.
                    execution_state.reason_codes.clear()
                execution_state.reason_codes = list(dict.fromkeys(execution_state.reason_codes))
                execution_state.execution = (
                    "failed" if not execution_state.completed_providers
                    else "partial" if execution_state.reason_codes else "complete"
                )
                response._execution_state = execution_state
                response._diagnostics = {
                    "pin_ms": pin_ms,
                    "generation_id": pinned.generation_id,
                    "artifact_change_counter": pinned.raw_change_counter,
                    "artifact_embedding": {key: metadata.get(key) for key in (
                        "embedding_provider", "embedding_model", "embedding_dimensions", "embedding_fingerprint",
                    )},
                    **diagnostics,
                }
                trace = current_trace()
                if trace is not None:
                    response._diagnostics["log_events_failed"] = trace.failed_events
        except Exception as exc:
            if isinstance(exc, (OSError, sqlite3.DatabaseError)):
                self._engine = None
            append_event(
                self.settings,
                "retrieval",
                "retrieval_failed",
                {
                    **self._audit_query_payload(query, artifact_audit_route),
                    "scope": scope_payload,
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
        audit_query, audit_response = self._audit_recall_payload(
            query,
            response,
            protect_query=artifact_audit_route,
        )
        append_event(
            self.settings,
            "retrieval",
            "retrieval_completed",
            {
                **audit_query,
                "scope": scope_payload,
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "diagnostics": diagnostics,
                "response": audit_response,
            },
        )
        return response

    def _recall(
        self,
        query: str,
        *,
        source_id: str | None = None,
        root_scope: str | None = None,
        record_type: str | None = None,
        collection: str | None = None,
        scope_kind: str | None = None,
        scope_id: str | None = None,
        repository: str | None = None,
        project: str | None = None,
        ticket: str | None = None,
        status: str = "active",
        path_prefix: str | None = None,
        source_label: str | None = None,
        source_instance: str | None = None,
        author_name: str | None = None,
        conversation: str | None = None,
        artifact_kind: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int | None = None,
        pinned: RecallGeneration,
        execution_state: RecallExecutionState,
        excerpt_sources: dict[str, tuple[str, ...]] | None = None,
    ) -> tuple[RecallResponse, dict[str, Any]]:
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty.")
        artifact_latency_ms: dict[str, float] = {}
        artifact_semantic_details: dict[str, Any] = {}
        requested_limit = max(
            1, min(limit or constants.DEFAULT_RESULT_LIMIT, constants.MAX_RESULT_LIMIT)
        )
        # An active reranker reads a deeper first-stage list and cuts it to
        # requested_limit after it reorders the list.
        reranker = self._reranker()
        search_limit = (
            requested_limit
            if isinstance(reranker, NullReranker)
            else max(
                requested_limit,
                min(self.settings.rerank_depth, constants.RERANK_MAX_DEPTH),
            )
        )
        scope = ScopeFilter(
            source_id=source_id,
            root_scope=root_scope,
            record_type=record_type,
            collection=collection,
            scope_kind=scope_kind,
            scope_id=scope_id,
            repository=repository,
            project=project,
            ticket=ticket,
            status=status,
            path_prefix=path_prefix,
        )
        artifact_filters = any(
            value is not None
            for value in (
                source_label,
                source_instance,
                author_name,
                conversation,
                artifact_kind,
            )
        )
        markdown_filters = any(
            value is not None
            for value in (
                source_id,
                root_scope,
                record_type,
                collection,
                scope_kind,
                scope_id,
                repository,
                project,
                ticket,
                path_prefix,
            )
        ) or status != "active"
        artifact_available = pinned.artifact_search is not None
        index_available = pinned.engine is not None
        if not artifact_filters and not query.startswith("artifact://") and not index_available:
            execution_state.reason_codes.append("markdown_unavailable")

        if artifact_filters and markdown_filters:
            raise ValueError(
                "Markdown filters and artifact filters cannot be combined."
            )

        if query.startswith("artifact://"):
            parse_artifact_uri(query)
            if markdown_filters:
                raise ValueError(
                    "Markdown filters cannot be used with an artifact reference."
                )
            if not artifact_available:
                execution_state.reason_codes.append("artifact_unavailable")
                warnings = list(pinned.warnings)
                if not warnings:
                    warnings.append("Artifact database is not available.")
                return (
                    RecallResponse(
                        intent="exact",
                        query=query,
                        warnings=warnings,
                    ),
                    {
                        "route": "artifact-missing",
                        "generation_id": pinned.generation_id,
                    },
                )
            artifact_scope = ArtifactScope(
                source=source_label,
                source_instance=source_instance,
                author_name=author_name,
                parent=conversation,
                entities=(artifact_kind,) if artifact_kind else (),
                date_from=date_from,
                date_to=date_to,
            )
            try:
                provider_started = time.perf_counter()
                exact_hit = pinned.artifact_search.get(query, artifact_scope)
            except KeyError:
                # A valid reference outside this visible snapshot is a completed
                # absence lookup, not a provider failure or a permission disclosure.
                exact_hit = None
            except ARTIFACT_PROVIDER_ERRORS:
                execution_state.reason_codes.append("artifact_unavailable")
                return (
                    RecallResponse(
                        intent="exact",
                        query=query,
                        warnings=["Artifact database is not available."],
                    ),
                    {"route": "artifact-unavailable"},
                )
            artifact_latency_ms["artifact_fts"] = round(
                (time.perf_counter() - provider_started) * 1000,
                3,
            )
            execution_state.completed_providers.append("artifact_exact")
            packet = merge_artifact_evidence(
                query,
                None,
                [exact_hit] if exact_hit is not None else [],
                settings=self.settings,
                now=datetime.now(timezone.utc),
                limit=1,
            )
            response, diagnostics = self._packet_response(
                query,
                packet,
                scope,
                intent="exact",
                markdown_used=False,
            )
            diagnostics["artifact_searched"] = True
            diagnostics["generation_id"] = pinned.generation_id
            diagnostics.setdefault("provider_latency_ms", {}).update(
                artifact_latency_ms
            )
            response.warnings.extend(pinned.warnings)
            return response, diagnostics

        artifact_hits = []
        exact_hits: list[Any] = []
        artifact_warning: str | None = None
        artifact_semantic_warning: str | None = None
        use_artifacts = not markdown_filters or artifact_filters
        use_markdown = index_available and not artifact_filters
        source_roots = {
            source.source_id: source.root for source in self.settings.memory_sources
        }
        eligibility_cache: dict[str, bool] = {}
        hidden_ids = hidden_file_ids(self.settings.hidden_paths) if self.settings.hidden_paths else frozenset()
        dir_cache: dict[Path, bool] = {}
        if self.settings.hidden_paths:
            for root in source_roots.values():
                if is_path_hidden(root, self.settings.hidden_paths):
                    dir_cache[root] = False

        def _is_markdown_path_eligible(indexed_path: str) -> bool:
            cached = eligibility_cache.get(indexed_path)
            if cached is not None:
                return cached
            if hidden_ids or dir_cache:
                eligible = self._check_markdown_path_eligible(
                    indexed_path,
                    source_roots,
                    hidden_ids=hidden_ids,
                    dir_cache=dir_cache,
                )
            else:
                eligible = self._check_markdown_path_eligible(indexed_path, source_roots)
            eligibility_cache[indexed_path] = eligible
            return eligible

        artifact_scope = ArtifactScope(
            source=source_label,
            source_instance=source_instance,
            author_name=author_name,
            parent=conversation,
            entities=(artifact_kind,) if artifact_kind else (),
            date_from=date_from,
            date_to=date_to,
        )
        changed: ChangedSections | None = None
        if use_markdown and (date_from or date_to):
            changed = self.engine.changed_sections(
                scope, date_from, date_to, path_filter=_is_markdown_path_eligible
            )
        attempt_exact = self._should_attempt_exact(query)
        identity_candidate = self._identity_candidate(query) if attempt_exact else query
        named_note: dict[str, Any] = {"found": False}
        if use_markdown and attempt_exact:
            named_note = self.engine.get(
                identity_candidate, scope, path_filter=_is_markdown_path_eligible
            )
        # A query names a note only by its memory ID or its path. An ID or a phrase
        # in the text gives only the sections that hold it. In both cases the
        # replacement of a replaced note is named, as without a period.
        only_exact = False
        named_ids: set[str] = set()
        exact_notes: dict[str, str] = {}
        replaced: dict[str, str] = {}
        if changed is not None:
            if attempt_exact:
                by_id = self.engine.get(
                    identity_candidate,
                    replace(scope, status=""),
                    path_filter=_is_markdown_path_eligible,
                )
                if by_id["found"] and by_id["match_priority"] < min(NAME_PRIORITIES):
                    note = by_id["memory"]
                    exact_notes = {str(note["memory_id"]): str(note["path"])}
                    named_ids = set(exact_notes)
            if not named_ids and _asks_for_exact_text(identity_candidate):
                only_exact = True
                exact_notes = self.engine.exact_notes(
                    query, scope, path_filter=_is_markdown_path_eligible
                )
            only_exact = only_exact or bool(named_ids)
            for old_id, found in self.engine.replacements(
                exact_notes, scope, _is_markdown_path_eligible
            ).items():
                if found.unreviewed is not None:
                    named_ids.add(str(found.unreviewed[0]["memory_id"]))
                if found.current is not None:
                    replaced[old_id] = str(found.current[0]["memory_id"])
                    named_ids.add(replaced[old_id])

        if use_artifacts and artifact_available and attempt_exact:
            try:
                provider_started = time.perf_counter()
                exact_hits = pinned.artifact_search.find_identity(
                    identity_candidate,
                    artifact_scope,
                    limit=requested_limit,
                )
                artifact_latency_ms["artifact_exact"] = round(
                    (time.perf_counter() - provider_started) * 1000,
                    3,
                )
                # The ID of a message can also be the name of a note. Then
                # the notes take part in the search with the exact message.
                only_message = changed is not None and not (named_note["found"] or named_ids)
                if exact_hits and (not index_available or artifact_filters or only_message):
                    execution_state.completed_providers.append("artifact_exact")
                    packet = merge_artifact_evidence(
                        identity_candidate,
                        None,
                        exact_hits,
                        settings=self.settings,
                        now=datetime.now(timezone.utc),
                        limit=requested_limit,
                    )
                    response, diagnostics = self._packet_response(
                        query,
                        packet,
                        scope,
                        intent="exact",
                        markdown_used=False,
                    )
                    diagnostics["route"] = "artifact-exact"
                    diagnostics["artifact_searched"] = True
                    diagnostics["generation_id"] = pinned.generation_id
                    diagnostics.setdefault("provider_latency_ms", {}).update(
                        artifact_latency_ms
                    )
                    response.warnings.extend(pinned.warnings)
                    return response, diagnostics
                if changed is not None and not exact_hits and len(identity_candidate.split()) == 1:
                    any_time = artifact_scope.model_copy(update={"date_from": None, "date_to": None})
                    only_exact = only_exact or bool(
                        pinned.artifact_search.find_identity(identity_candidate, any_time, limit=1)
                    )
            except (sqlite3.DatabaseError, *ARTIFACT_PROVIDER_ERRORS) as exc:
                artifact_warning = _handle_artifact_db_error(
                    exc, execution_state, artifact_filters=artifact_filters
                )

        # Check exact Markdown identity before running full artifact FTS, vector
        # scans, and excerpt queries so exact note lookups avoid wasted work.
        # An exact note is a complete note, but a period selects its sections.
        if named_note["found"] and not exact_hits and changed is None:
            exact_result = self._exact_markdown_recall(
                named_note,
                query=query,
                identity_candidate=identity_candidate,
                scope=scope,
                artifact_scope=artifact_scope,
                pinned=pinned,
                execution_state=execution_state,
                requested_limit=requested_limit,
                use_artifacts=use_artifacts and artifact_available,
                excerpt_sources=excerpt_sources,
                artifact_warning=artifact_warning,
                artifact_latency_ms=artifact_latency_ms,
                path_filter=_is_markdown_path_eligible,
            )
            if exact_result is not None:
                return exact_result

        if use_artifacts and artifact_available and (
            "artifact_unavailable" not in execution_state.reason_codes
        ):
            fts_hits, fts_warning = self._search_artifact_fts(
                pinned=pinned,
                query=query,
                artifact_scope=artifact_scope,
                limit=max(
                    constants.CANDIDATE_MIN,
                    search_limit * constants.CANDIDATE_MULTIPLIER,
                ),
                execution_state=execution_state,
                artifact_latency_ms=artifact_latency_ms,
                artifact_filters=artifact_filters,
            )
            if fts_warning:
                artifact_warning = fts_warning
            if fts_hits is not None:
                artifact_hits = [*exact_hits, *fts_hits]

            if (
                pinned.artifact_vector_path is None
                and "artifact_unavailable" not in execution_state.reason_codes
            ):
                execution_state.reason_codes.append("semantic_unavailable")
                artifact_semantic_warning = (
                    "Artifact semantic index is not available. "
                    "Raw artifact search remains available."
                )
            elif pinned.artifact_vector_path is not None and (
                "artifact_unavailable" not in execution_state.reason_codes
            ):
                from .artifacts.vector_index import search_artifact_vectors

                try:
                    provider_started = time.perf_counter()
                    semantic = search_artifact_vectors(
                        self.settings,
                        query,
                        artifact_scope,
                        limit=max(
                            constants.CANDIDATE_MIN,
                            search_limit * constants.CANDIDATE_MULTIPLIER,
                        ),
                        index_path=pinned.artifact_vector_path,
                        expected_change_counter=pinned.artifact_change_counter,
                        canonical_connection=(
                            pinned.artifact_search.connection
                            if pinned.artifact_search is not None
                            else None
                        ),
                    )
                except ARTIFACT_PROVIDER_ERRORS:
                    execution_state.reason_codes.append("semantic_unavailable")
                    artifact_semantic_warning = (
                        "Artifact semantic index is not available. "
                        "Raw artifact search remains available."
                    )
                else:
                    execution_state.completed_providers.append("artifact_vector")
                    artifact_latency_ms["artifact_vector"] = round(
                        (time.perf_counter() - provider_started) * 1000,
                        3,
                    )
                    artifact_hits.extend(semantic.hits)
                    artifact_semantic_details = {
                        "backend": semantic.backend,
                        "candidates": semantic.candidate_count,
                        "vectors_scored": semantic.vectors_scored,
                        "blocks_read": semantic.blocks_read,
                        "budget_exhausted": semantic.budget_exhausted,
                    }
                    if semantic.stale:
                        execution_state.reason_codes.append("semantic_lag")
                        artifact_semantic_warning = (
                            "Artifact semantic index is stale. Raw artifact search "
                            "remains available."
                        )
                    elif semantic.budget_exhausted:
                        execution_state.reason_codes.append("search_budget_exhausted")
                        artifact_semantic_warning = (
                            "Artifact semantic search reached its work budget. "
                            "Raw artifact search remains available."
                        )
            if artifact_hits and "artifact_unavailable" not in execution_state.reason_codes:
                artifact_hits = self._build_artifact_excerpts(
                    pinned=pinned,
                    hits=artifact_hits,
                    artifact_scope=artifact_scope,
                    query=query,
                    excerpt_sources=excerpt_sources,
                )
        elif use_artifacts and not artifact_available:
            execution_state.reason_codes.append("artifact_unavailable")
            artifact_warning = "Artifact database is not available for this filter."

        extra_pinned_warnings = [
            w
            for w in pinned.warnings
            if not (
                artifact_warning
                and w == "Artifact database could not be opened; chats were not searched."
            )
        ]

        if not use_markdown and not artifact_hits:
            warnings = []
            if not index_available and not artifact_filters:
                warnings.append(
                    "Memory retrieval providers are unavailable. This empty "
                    "result does not mean the memory is absent. Call memory_sync."
                )
            if artifact_warning:
                warnings.append(artifact_warning)
            if artifact_semantic_warning:
                warnings.append(artifact_semantic_warning)
            warnings.extend(extra_pinned_warnings)
            return (
                RecallResponse(
                    intent="search",
                    query=query,
                    warnings=warnings,
                ),
                {
                    "route": "no-provider",
                    "artifact_searched": bool(use_artifacts and artifact_available),
                    "generation_id": pinned.generation_id,
                    "provider_latency_ms": artifact_latency_ms,
                },
            )

        scope.changed = changed

        if use_markdown:
            markdown_packet = self.engine.search(
                query,
                scope=scope,
                limit=search_limit,
                expand_context=False,
                for_reranker=not isinstance(reranker, NullReranker),
                path_filter=_is_markdown_path_eligible,
                apply_final_gate=False,
            )
            execution_state.completed_providers.append("markdown")
        else:
            markdown_packet = None
        packet = merge_artifact_evidence(
            query,
            markdown_packet,
            artifact_hits,
            settings=self.settings,
            now=datetime.now(timezone.utc),
            limit=search_limit,
            for_rerank=not isinstance(reranker, NullReranker),
            for_period=changed is not None,
        )
        if only_exact:
            packet.results, packet.fallback_results = (
                [hit for hit in hits if hit.memory_id in named_ids or _has_exact_match(hit)]
                for hits in (packet.results, packet.fallback_results)
            )
        rerank_diagnostics: dict[str, Any] | None = None
        reranker_warning: str | None = None
        gate_context = (
            self.engine.gate_context(packet.results, scope) if markdown_packet is not None else None
        )
        if not isinstance(reranker, NullReranker):
            rerank_depth = max(search_limit, len(packet.results))
            neighbor_sections = (
                self.engine.rerank_neighbor_sections(
                    packet.results[:rerank_depth],
                    scope,
                    gate_context=gate_context,
                )
                if markdown_packet is not None
                else {}
            )
            try:
                outcome = rerank_hits(
                    query,
                    packet.results,
                    reranker,
                    depth=rerank_depth,
                    limit=requested_limit,
                    neighbor_sections_by_key=neighbor_sections,
                )
            except (RerankerUnavailable, OSError) as exc:
                # A missing model cache or a failed model load must not fail
                # recall. Keep the first-stage order, as for
                # EmbeddingUnavailable.
                execution_state.reason_codes.append("reranker_unavailable")
                reranker_warning = (
                    f"Second-stage reranker {reranker.name!r} is not available: "
                    f"{str(exc).rstrip('.')}. Recall uses the first-stage order."
                )
                packet.results = list(
                    packet.fallback_results if packet.fallback_results else packet.results
                )[:requested_limit]
                rerank_diagnostics = {
                    "reranker": reranker.name,
                    "applied": False,
                    "error": type(exc).__name__,
                    "depth": rerank_depth,
                }
            else:
                packet.results = outcome.hits
                rerank_diagnostics = {
                    "reranker": reranker.name,
                    "applied": outcome.applied,
                    "scored": outcome.scored,
                    "pinned": outcome.pinned,
                    "depth": rerank_depth,
                }
                if outcome.warnings:
                    rerank_diagnostics["warnings"] = list(dict.fromkeys(outcome.warnings))
                artifact_latency_ms["second_stage_rerank"] = outcome.latency_ms
        else:
            packet.results = packet.results[:requested_limit]
        if changed is not None:
            packet.results = self.engine.complete_period(
                packet.results,
                scope,
                requested_limit,
                memory_ids=named_ids if only_exact else None,
                path_filter=_is_markdown_path_eligible,
            )
        response, diagnostics = self._packet_response(
            query,
            packet,
            scope,
            intent="search",
            markdown_used=markdown_packet is not None,
            path_filter=_is_markdown_path_eligible,
            gate_context=gate_context,
        )
        if markdown_packet is not None and changed is None:
            truncation_warning = self._bare_identifier_truncation_warning(
                query,
                packet.results,
                scope,
                path_filter=_is_markdown_path_eligible,
            )
            if truncation_warning:
                response.warnings.append(truncation_warning)
        if rerank_diagnostics is not None:
            diagnostics["second_stage_rerank"] = rerank_diagnostics
        returned_ids = {hit.memory_id for hit in packet.results}
        response.warnings.extend(
            f"Redirected from superseded note {old_id} ({exact_notes[old_id]})."
            for old_id, new_id in replaced.items()
            if new_id in returned_ids
        )
        if reranker_warning:
            response.warnings.append(reranker_warning)
        if artifact_warning:
            response.warnings.append(artifact_warning)
        if artifact_semantic_warning:
            response.warnings.append(artifact_semantic_warning)
        response.warnings.extend(extra_pinned_warnings)
        if changed is not None:
            shown = sum(hit.evidence_class == "distilled" for hit in packet.results)
            response.warnings.append(
                _period_summary(
                    changed,
                    shown,
                    exact=only_exact,
                    # For an ID or a phrase, only the notes that match it are of interest.
                    replaced=replaced if only_exact else changed.replaced,
                    chats_searched=use_artifacts,
                )
            )
        diagnostics["artifact_searched"] = bool(
            use_artifacts and artifact_available
        )
        diagnostics["generation_id"] = pinned.generation_id
        diagnostics.setdefault("provider_latency_ms", {}).update(
            artifact_latency_ms
        )
        if artifact_semantic_details:
            diagnostics["artifact_semantic_search"] = (
                artifact_semantic_details
            )
        return response, diagnostics

    @staticmethod
    def _postprocess_recall_response(
        response: RecallResponse,
        *,
        include_secrets: bool,
        sources: Callable[[list[str]], Sources] = lambda _: {},
    ) -> None:
        for item in response.evidence:
            item.text = deduplicate_leading_heading(item.text)
        if include_secrets:
            return
        if RecallMasker(response, sources=sources).apply():
            response.warnings.append(MASKING_WARNING)

    @query_stage("response_assembly")
    def _packet_response(
        self,
        query: str,
        packet: Any,
        scope: ScopeFilter,
        *,
        intent: str,
        markdown_used: bool,
        path_filter: Callable[[str], bool] | None = None,
        gate_context: GateContext | None = None,
    ) -> tuple[RecallResponse, dict[str, Any]]:
        supporting, source_warnings = self._supporting_artifact_references(packet.results)
        context = gate_context or build_gate_context(
            self.settings, scope=scope, now=datetime.now(timezone.utc)
        )
        pairs, gate_warnings = gate_hits(
            query, packet.results, context, supporting=supporting
        )
        packet.results = [hit for hit, _ in pairs]
        if markdown_used:
            # The check uses only the section that matched, so its neighbors come later.
            self.engine.expand_context(packet.results, context)
        evidence, citations = self._evidence(pairs, supporting)
        distilled_hits = [hit for hit in packet.results if hit.evidence_class == "distilled"]
        relationships: list[RecallRelationship] = []
        warnings = self._graph_warnings() if markdown_used else []
        warnings.extend(source_warnings)
        warnings.extend(gate_warnings)
        if markdown_used and distilled_hits:
            # The highest-ranked record gives enough graph context for normal recall.
            relationships, related_warnings = self._relationships(
                distilled_hits[0], scope, context, path_filter, limit=1
            )
            warnings.extend(related_warnings)
        if markdown_used and self.engine.provider_warning:
            warnings.append(self.engine.provider_warning)
        semantic_details = packet.diagnostics.get("semantic_search", {})
        if markdown_used and semantic_details.get("budget_exhausted"):
            warnings.append(
                "Markdown semantic search reached its work budget. "
                "Lexical search results remain available."
            )
        if evidence and evidence[0].evidence_class in {"raw", "burst"}:
            warnings.append(RAW_ARTIFACT_WARNING)
        return (
            RecallResponse(
                intent=intent,
                query=query,
                evidence=evidence,
                citations=citations,
                relationships=relationships,
                warnings=warnings,
            ),
            {
                "route": "artifact" if not markdown_used else "search",
                "evidence_scores": [max(0.0, hit.score) for hit in packet.results],
                **packet.diagnostics,
            },
        )

    @staticmethod
    def _evidence(
        pairs: list[tuple[SearchHit, GateDecision]], supporting: dict[str, list[str]]
    ) -> tuple[list[RecallEvidence], list[RecallCitation]]:
        """Build the evidence and the citations from the hits that passed the final check."""
        evidence: list[RecallEvidence] = []
        citations: list[RecallCitation] = []
        for hit, decision in pairs:
            distilled = hit.evidence_class == "distilled"
            evidence.append(
                RecallEvidence(
                    memory_id=hit.memory_id,
                    source_id=hit.source_id,
                    heading=hit.heading,
                    text=hit.text,
                    reasons=hit.reasons,
                    evidence_class=hit.evidence_class,
                    artifact_uri=hit.artifact_uri,
                    source_label=hit.source_label,
                    source_instance=hit.source_instance,
                    author_name=hit.author_name,
                    parent_artifact_uri=hit.parent_artifact_uri,
                    updated=decision.date,
                    date_scope=decision.date_scope,
                    occurred_at=hit.occurred_at,
                    segment_id=hit.segment_id,
                    segment_start=hit.segment_start,
                    segment_end=hit.segment_end,
                    meeting_artifact_uri=hit.meeting_artifact_uri,
                    continuation=hit.continuation,
                    **_slice_fields(hit),
                    supporting_artifact_uris=(
                        supporting.get(hit.memory_id, [])
                        if distilled
                        else list(hit.supporting_artifact_uris)
                    ),
                )
            )
            citations.append(
                RecallCitation(
                    memory_id=hit.memory_id, slice_id=hit.slice_id, path=hit.path, title=hit.title
                )
            )
        return evidence, citations

    def _supporting_artifact_references(
        self,
        hits: list[SearchHit] | list[RecallEvidence],
    ) -> tuple[dict[str, list[str]], list[str]]:
        discovered: dict[str, list[str]] = {}
        engine = self._pinned_engine.get()
        if engine is None:
            return discovered, []
        distilled_ids = list(
            dict.fromkeys(
                hit.memory_id
                for hit in hits
                if hit.evidence_class == "distilled"
            )
        )
        if distilled_ids:
            # Provenance belongs to the same immutable document as the claim.
            # Batch all distilled hits into one SQLite query instead of N connections.
            placeholders = ", ".join("?" for _ in distilled_ids)
            with engine.index.connection() as connection:
                rows = connection.execute(
                    f"SELECT memory_id, artifact_references_json FROM documents "
                    f"WHERE memory_id IN ({placeholders})",
                    distilled_ids,
                ).fetchall()
            for row in rows:
                references = json.loads(row[1]) if row[1] else []
                if references:
                    discovered[str(row[0])] = references
        if not discovered:
            return discovered, []
        bad_references: list[str] = []
        parsed_by_ref: dict[str, str] = {}
        cleaned_discovered: dict[str, list[str]] = {}
        for memory_id, references in discovered.items():
            kept_refs: list[str] = []
            for reference in references:
                if reference in parsed_by_ref:
                    kept_refs.append(reference)
                    continue
                try:
                    _, art_id = parse_artifact_uri(str(reference))
                except (TypeError, ValueError):
                    bad_references.append(str(reference))
                    continue
                parsed_by_ref[str(reference)] = art_id
                kept_refs.append(str(reference))
            if kept_refs:
                cleaned_discovered[memory_id] = kept_refs
        warnings: list[str] = []
        if bad_references:
            warnings.append(
                "A distilled memory has a malformed artifact reference; "
                "the bad reference was ignored."
            )
        if not cleaned_discovered or not self._artifact_schema_available():
            return cleaned_discovered, warnings
        all_references = list(
            dict.fromkeys(
                reference
                for references in cleaned_discovered.values()
                for reference in references
            )
        )
        identities = [parsed_by_ref[reference] for reference in all_references]
        placeholders = ", ".join("?" for _ in identities)
        try:
            with connect_artifact_db(self.settings.artifact_db, read_only=True) as connection:
                valid_ids = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT artifact_id FROM artifacts WHERE artifact_id IN ("
                        + placeholders
                        + ") AND deleted_at IS NULL AND redacted_at IS NULL "
                        "AND last_event_id != '' AND "
                        + active_ancestor_predicate("artifacts"),
                        identities,
                    )
                }
                stale_ids = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT artifact_id FROM distillation_state "
                        "WHERE artifact_id IN ("
                        + placeholders
                        + ") AND status = 'pending'",
                        identities,
                    )
                }
        except ARTIFACT_PROVIDER_ERRORS:
            warnings.append(
                "Artifact database could not be opened; supporting artifact references were not verified."
            )
            return cleaned_discovered, warnings
        valid = {
            memory_id: [
                reference
                for reference in references
                if parsed_by_ref[reference] in valid_ids
            ]
            for memory_id, references in cleaned_discovered.items()
        }
        if len(valid_ids) != len(identities):
            warnings.append(
                "A distilled memory has an unavailable source reference. "
                "Use only the available supporting artifact references."
            )
        if stale_ids:
            warnings.append(
                "A distilled memory has newer source evidence. "
                "Review its supporting artifact references before use."
            )
        return valid, warnings

    @log_library_query
    def artifact_read(
        self,
        reference: str,
        *,
        cursor: str | None = None,
        direction: str = "around",
        limit: int = 50,
        include_payload: bool = False,
        include_secrets: bool = False,
    ) -> ArtifactReadResponse:
        parse_artifact_uri(reference)
        if not self.settings.artifact_db.is_file():
            raise FileNotFoundError("Artifact database is not available.")
        response = ArtifactSearch(self.settings).read(
            reference,
            cursor=cursor,
            direction=direction,
            limit=limit,
            include_payload=include_payload,
        )
        if not include_secrets:
            for record in response.records:
                mask = note_masker(
                    record.title,
                    record.text,
                    *payload_sources(record.payload),
                )
                for name in ("title", "text", "author_name", "payload"):
                    setattr(record, name, mask(getattr(record, name)))
        return response

    def _artifact_schema_available(self) -> bool:
        if self._artifact_schema_verified == self.settings.artifact_db:
            return True
        if not self.settings.artifact_db.is_file():
            return False
        with self._artifact_schema_lock:
            if self._artifact_schema_verified == self.settings.artifact_db:
                return True
            try:
                require_current_artifact_schema(self.settings)
            except ARTIFACT_PROVIDER_ERRORS:
                return False
            # Schema migrations are explicit. Cache only a successful check so a
            # database created later in this process can still become available.
            self._artifact_schema_verified = self.settings.artifact_db
        return True

    @staticmethod
    def _audit_recall_payload(
        query: str,
        response: RecallResponse,
        *,
        protect_query: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload: dict[str, Any] = {
            "intent": response.intent,
            "evidence_count": len(response.evidence),
            "citation_count": len(response.citations),
            "warning_count": len(response.warnings),
        }
        sanitized: list[dict[str, Any]] = []
        scores = response._diagnostics.get("evidence_scores", [])
        for index, evidence in enumerate(response.evidence):
            score = float(scores[index]) if index < len(scores) else 0.0
            sanitized.append(
                {
                    "evidence_class": evidence.evidence_class,
                    "score": score,
                    "text_sha256": hashlib.sha256(
                        evidence.text.encode("utf-8")
                    ).hexdigest(),
                    "text_characters": len(evidence.text),
                    "identity_sha256": _identity_digest(
                        evidence.artifact_uri or evidence.memory_id
                    ),
                }
            )
        payload["evidence"] = sanitized
        payload["query_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()
        payload["query_characters"] = len(query)
        return MemoryService._audit_query_payload(query, True), payload

    @staticmethod
    def _audit_query_payload(query: str, protect: bool) -> dict[str, Any]:
        return {
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "query_characters": len(query),
        }

    def sync(self, *, synchronous_compaction: bool = False) -> SyncResponse:
        from .generation import refresh_generation

        try:
            generation = refresh_generation(self.settings)
        except Exception as exc:
            return SyncResponse(
                ok=False,
                errors=[f"Generation: {type(exc).__name__}: {exc}"],
            )
        raw_index_result = generation.pop("_index_result")
        raw_status_warnings = raw_index_result.pop("status_warnings", [])
        index_result = SyncIndexResult.model_validate(raw_index_result)
        artifact_result = ArtifactIndexResult.model_validate(
            generation.pop("_artifact_result")
        )
        self._engine = RetrievalEngine(self.settings)
        reconcile_markdown(self.settings)
        from .artifacts.vector_index import schedule_artifact_compaction
        schedule_artifact_compaction(
            self.settings,
            synchronous=synchronous_compaction,
        )
        retention = generation["retention"]
        sync_warnings = [
            f"Could not parse {item.source_id}/{item.path}: {item.error}"
            for item in index_result.parse_errors
        ]
        status_summary = _status_warning_summary(raw_status_warnings)
        if status_summary:
            sync_warnings.append(status_summary)
        return SyncResponse(
            ok=True,
            generation_id=str(generation["generation_id"]),
            graph_snapshot=str(generation["graph_snapshot"]),
            index=index_result,
            artifact_index=artifact_result,
            retention_removed_files=int(retention["removed_files"]),
            retention_removed_bytes=int(retention["removed_bytes"]),
            warnings=sync_warnings,
        )

    def status(self, *, include_quality: bool = True) -> StatusResponse:
        from .artifacts.vector_index import current_artifact_index_path
        from .generation import generation_health
        from .intake import inspect_vault

        generation = load_current_generation(self.settings)
        if include_quality:
            try:
                quality_data = inspect_vault(self.settings.memory_root)
                memory_quality = MemoryQualityStatus.model_validate(
                    {
                        "available": True,
                        "notes": quality_data["notes"],
                        "current_schema_notes": quality_data["current_schema_notes"],
                        "error_count": quality_data["error_count"],
                        "warning_count": quality_data["warning_count"],
                        "issue_counts": quality_data["issue_counts"],
                    }
                )
            except (OSError, ValueError, TypeError):
                memory_quality = MemoryQualityStatus(available=False)
        else:
            memory_quality = MemoryQualityStatus(available=False)
        health_state = generation_health(self.settings)
        last_success = health_state.get("last_success", {})
        last_failure = health_state.get("last_failure", {})
        generation_id = (
            str(generation["generation_id"])
            if generation is not None
            else None
        )
        last_success_at = (
            str(last_success.get("at")) if last_success.get("at") else None
        )
        last_failure_at = (
            str(last_failure.get("at")) if last_failure.get("at") else None
        )
        layer_health = health_state.get("layers", {})
        retention_health = last_success.get("retention", {})

        def layer_failure_at(*names: str) -> str | None:
            # A layer can keep its pre-rename health entry until next success.
            failures = [
                str(failure["at"])
                for name in names
                if (failure := layer_health.get(name, {}).get("last_failure", {}))
                and failure.get("at")
            ]
            return max(failures) if failures else None

        unresolved_failure = bool(
            last_failure_at
            and (last_success_at is None or last_failure_at > last_success_at)
        )
        index_path = (
            manifest_component_path(
                self.settings,
                generation,
                "markdown_snapshot",
            )
            if generation is not None
            else current_index_path(self.settings)
        )
        index_status = IndexStatus(available=False)
        status_warnings: list[str] = []
        if index_path:
            try:
                index = MemoryIndex(self.settings, path=index_path)
                metadata = index.metadata()
                parse_warning = _parse_error_warning(index.parse_errors())
                if parse_warning:
                    status_warnings.append(parse_warning)
                status_summary = _status_warning_summary(index.status_warnings())
                if status_summary:
                    status_warnings.append(status_summary)
                markdown_stale = (
                    generation is None
                    or self._generation_needs_index_upgrade(generation)
                    or index.canonical_stale()
                )
                freshness = publish_markdown_freshness(self.settings, index_path, markdown_stale)
                index_status = IndexStatus(
                    available=True,
                    stale=markdown_stale,
                    reconciled_at=str(freshness["reconciled_at"]),
                    generation_id=generation_id,
                    path=str(index.path),
                    schema_version=metadata.get("schema_version"),
                    built_at=metadata.get("built_at"),
                    memory_root=metadata.get("memory_root"),
                    memory_sources=json.loads(
                        metadata.get("memory_sources", "[]")
                    ),
                    semantic_dimensions=metadata.get("semantic_dimensions"),
                    embedding_provider=metadata.get("embedding_provider"),
                    embedding_model=metadata.get("embedding_model"),
                    ann_backend=metadata.get("ann_backend"),
                    documents=metadata.get("documents"),
                    chunks=metadata.get("chunks"),
                    byte_count=index.path.stat().st_size,
                    age_seconds=max(
                        0.0,
                        time.time() - index.path.stat().st_mtime,
                    ),
                    last_success_at=last_success_at,
                    last_failure_at=layer_failure_at("markdown"),
                )
            except (OSError, ValueError, TypeError, sqlite3.DatabaseError):
                index_status = IndexStatus(
                    available=False,
                    stale=True,
                    generation_id=generation_id,
                    path=str(index_path),
                    last_success_at=last_success_at,
                    last_failure_at=layer_failure_at("markdown"),
                )
        graph_path = (
            manifest_component_path(
                self.settings,
                generation,
                "graph_snapshot",
            )
            if generation is not None
            else current_graph_path(self.settings)
        )
        if graph_path is None:
            graph_path = self.settings.state_dir / ".missing-generation-graph"
        try:
            graph_health = MemoryGraph(
                graph_path,
                primary_source_id=self.settings.primary_source_id,
                source_ids=tuple(
                    source.source_id
                    for source in self.settings.retrieval_sources
                ),
            ).health()
            graph_error: str | None = None
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            # A corrupt snapshot is a graph failure, not a status failure.
            graph_error = f"{type(exc).__name__}: {exc}"
            graph_health = {
                "available": False,
                "path": str(graph_path),
                "nodes": 0,
                "edges": 0,
                "modified_ns": None,
                "build_mode": None,
                "index_snapshot": None,
            }
        graph_age_seconds = (
            max(0.0, time.time() - graph_path.stat().st_mtime)
            if graph_path.exists()
            else None
        )
        graph_index_snapshot = graph_health.get("index_snapshot")
        graph_content_matches = bool(
            generation is not None
            and self._graph_matches_generation(
                generation,
                graph_path,
                graph_health,
            )
        )
        graph_stale = bool(
            generation is not None
            and not graph_content_matches
            or index_path
            and (
                (
                    graph_index_snapshot
                    and graph_index_snapshot != index_path.name
                )
                or (
                    not graph_index_snapshot
                    and graph_path.exists()
                    and graph_path.stat().st_mtime_ns
                    < index_path.stat().st_mtime_ns
                )
            )
        )
        mcp_version = importlib.metadata.version("mcp")
        artifact_status = self._artifact_status()
        artifact_vector_path = (
            manifest_component_path(
                self.settings,
                generation,
                "artifact_snapshot",
            )
            if generation is not None
            else current_artifact_index_path(self.settings)
        )
        artifact_vector_status = ArtifactVectorStatus(
            available=False,
            stale=True,
            generation_id=generation_id,
            path=str(artifact_vector_path) if artifact_vector_path else None,
            last_success_at=last_success_at,
            last_failure_at=layer_failure_at("artifact-vector"),
        )
        if artifact_vector_path is not None:
            try:
                with sqlite3.connect(
                    artifact_vector_path.resolve().as_uri() + "?mode=ro",
                    uri=True,
                    factory=ClosingSQLiteConnection,
                ) as connection:
                    integrity = str(
                        connection.execute("PRAGMA quick_check").fetchone()[0]
                    )
                    if integrity != "ok":
                        raise sqlite3.DatabaseError(
                            "The artifact vector index failed quick-check."
                        )
                    metadata = {
                        str(key): str(value)
                        for key, value in connection.execute(
                            "SELECT key, value FROM metadata"
                        )
                    }
                vector_counter = int(
                    metadata.get("artifact_change_counter", "-1")
                )
                vector_stale = bool(
                    generation is None
                    or vector_counter != artifact_status.change_counter
                    or vector_counter
                    != int(generation["artifact_change_counter"])
                )
                artifact_vector_status = ArtifactVectorStatus(
                    available=True,
                    stale=vector_stale,
                    generation_id=generation_id,
                    path=str(artifact_vector_path),
                    change_counter=vector_counter,
                    bursts=int(metadata.get("bursts", "0")),
                    embedded_bursts=int(
                        metadata.get("embedded_bursts", "0")
                    ),
                    eligible_artifacts=int(
                        metadata.get("eligible_artifacts", "0")
                    ),
                    indexed_artifacts=int(
                        metadata.get("indexed_artifacts", "0")
                    ),
                    excluded_artifacts=int(
                        metadata.get("excluded_artifacts", "0")
                    ),
                    empty_artifacts=int(metadata.get("empty_artifacts", "0")),
                    failed_artifacts=int(metadata.get("failed_artifacts", "0")),
                    missing_absolute_time=int(
                        metadata.get("missing_absolute_time", "0")
                    ),
                    observed_from=metadata.get("observed_from") or None,
                    observed_to=metadata.get("observed_to") or None,
                    embedding_provider=metadata.get("embedding_provider"),
                    ann_backend=metadata.get("ann_backend"),
                    byte_count=artifact_vector_path.stat().st_size,
                    age_seconds=max(
                        0.0,
                        time.time() - artifact_vector_path.stat().st_mtime,
                    ),
                    last_success_at=last_success_at,
                    last_failure_at=layer_failure_at("artifact-vector"),
                )
            except (OSError, sqlite3.DatabaseError, TypeError, ValueError):
                pass
        generation_consistent = bool(
            generation is not None
            and index_status.available
            and not index_status.stale
            and artifact_status.available
            and artifact_vector_status.available
            and not artifact_vector_status.stale
            and graph_health["available"]
            and not graph_stale
            and not unresolved_failure
        )
        published_at = (
            str(generation.get("published_at"))
            if generation is not None
            else None
        )
        generation_age = None
        if published_at:
            try:
                generation_age = max(
                    0.0,
                    (
                        datetime.now(timezone.utc)
                        - datetime.fromisoformat(
                            published_at.replace("Z", "+00:00")
                        )
                    ).total_seconds(),
                )
            except ValueError:
                generation_consistent = False
        def _dir_readable(path: Path) -> bool:
            return path.is_dir() and os.access(path, os.R_OK | os.X_OK)

        primary_available = _dir_readable(self.settings.memory_root)
        return StatusResponse(
            ok=(
                generation_consistent
                and primary_available
            ),
            canonical_memory_root=CanonicalMemoryStatus(
                source_id=self.settings.primary_source_id,
                path=str(self.settings.memory_root),
                available=primary_available,
                writable=True,
                authority="canonical-markdown",
            ),
            retrieval_sources=[
                CanonicalMemoryStatus(
                    source_id=source.source_id,
                    path=str(source.root),
                    available=_dir_readable(source.root),
                    writable=False,
                    authority="canonical-markdown",
                )
                for source in self.settings.retrieval_sources
            ],
            index=index_status,
            artifact_database=artifact_status,
            artifact_vector=artifact_vector_status,
            graph=GraphStatus(
                available=bool(graph_health["available"]),
                stale=graph_stale,
                path=str(graph_health["path"]),
                nodes=int(graph_health["nodes"]),
                edges=int(graph_health["edges"]),
                modified_ns=graph_health["modified_ns"],
                age_seconds=graph_age_seconds,
                build_mode=graph_health.get("build_mode"),
                index_snapshot=graph_index_snapshot,
                generation_id=generation_id,
                last_success_at=last_success_at,
                last_failure_at=layer_failure_at(GRAPH_LAYER, LEGACY_GRAPH_LAYER),
                error=graph_error,
                provider_role="internal-graph-signal",
            ),
            generation=GenerationStatus(
                available=generation is not None,
                consistent=generation_consistent,
                generation_id=generation_id,
                published_at=published_at,
                manifest_path=(
                    str(generation.get("manifest_path"))
                    if generation is not None
                    else None
                ),
                age_seconds=generation_age,
                last_success_at=last_success_at,
                last_failure_at=last_failure_at,
                last_failure_layer=(
                    str(last_failure.get("layer"))
                    if last_failure.get("layer")
                    else None
                ),
                storage_bytes=int(last_success.get("storage_bytes", 0)),
                storage_growth_bytes=int(
                    last_success.get("storage_growth_bytes", 0)
                ),
                verified_generations=int(
                    retention_health.get("verified_generations", 0)
                ),
                last_good_available=bool(
                    retention_health.get("last_good_available", False)
                ),
            ),
            logging=LoggingStatus.model_validate(
                logging_status(self.settings)
            ),
            runtime=RuntimeStatus(
                python=platform.python_version(),
                mcp=mcp_version,
                mcp_supported=mcp_version.startswith("1."),
            ),
            memory_quality=memory_quality,
            checked_at=datetime.now(timezone.utc).isoformat(),
            warnings=status_warnings,
        )

    def _artifact_status(self) -> ArtifactDatabaseStatus:
        path = self.settings.artifact_db
        if not path.is_file():
            return ArtifactDatabaseStatus(
                available=False,
                path=str(path),
                integrity="missing",
            )
        try:
            health = artifact_database_status(self.settings)
            with connect_artifact_db(path, read_only=True) as connection:
                artifacts = int(
                    connection.execute(
                        "SELECT count(*) FROM artifacts "
                        "WHERE last_event_id != ''"
                    ).fetchone()[0]
                )
                active = int(
                    connection.execute(
                        "SELECT count(*) FROM artifacts "
                        "WHERE deleted_at IS NULL AND redacted_at IS NULL "
                        "AND last_event_id != ''"
                    ).fetchone()[0]
                )
                batches = int(
                    connection.execute(
                        "SELECT count(*) FROM artifact_batches"
                    ).fetchone()[0]
                )
                pending = int(
                    connection.execute(
                        "SELECT count(*) FROM distillation_state AS d "
                        "JOIN artifacts AS a USING(artifact_id) "
                        "WHERE d.status = 'pending' "
                        "AND a.last_event_id != ''"
                    ).fetchone()[0]
                )
                fts_available = (
                    not health.integrity.startswith("fts_corrupt:")
                    and connection.execute(
                        "SELECT 1 FROM sqlite_master "
                        "WHERE type = 'table' AND name = 'artifacts_fts'"
                    ).fetchone()
                    is not None
                )
                last_batch_at = connection.execute(
                    "SELECT MAX(completed_at) FROM artifact_batches "
                    "WHERE status = 'ok'"
                ).fetchone()[0]
        except Exception as exc:
            return ArtifactDatabaseStatus(
                available=False,
                path=str(path),
                integrity=type(exc).__name__,
            )
        return ArtifactDatabaseStatus(
            available=health.integrity == "ok",
            path=str(path),
            schema_version=health.schema_version,
            integrity=health.integrity,
            artifacts=artifacts,
            active_artifacts=active,
            batches=batches,
            fts_available=fts_available,
            pending_distillations=pending,
            change_counter=health.change_counter,
            byte_count=health.byte_count,
            last_success_at=last_batch_at,
        )

    def _search_artifact_fts(
        self,
        *,
        pinned: _PinnedRecallGeneration,
        query: str,
        artifact_scope: ArtifactScope,
        limit: int,
        execution_state: _RecallExecution,
        artifact_latency_ms: dict[str, float],
        artifact_filters: bool,
    ) -> tuple[list[Any] | None, str | None]:
        """Run artifact lexical FTS, recording latency, provider status, and errors."""
        try:
            provider_started = time.perf_counter()
            hits = pinned.artifact_search.search(query, artifact_scope, limit=limit)
        except (sqlite3.DatabaseError, *ARTIFACT_PROVIDER_ERRORS) as exc:
            return None, _handle_artifact_db_error(
                exc, execution_state, artifact_filters=artifact_filters
            )
        execution_state.completed_providers.append("artifact_fts")
        artifact_latency_ms["artifact_fts"] = round(
            (time.perf_counter() - provider_started) * 1000,
            3,
        )
        return hits, None

    def _build_artifact_excerpts(
        self,
        *,
        pinned: _PinnedRecallGeneration,
        hits: list[Any],
        artifact_scope: ArtifactScope,
        query: str,
        excerpt_sources: dict[str, tuple[str, ...]] | None,
    ) -> list[Any]:
        """Format artifact excerpts and accumulate raw source rows for masking."""
        excerpts, built_sources = pinned.artifact_search.build_excerpts(
            hits,
            artifact_scope,
            query=query,
            self_echo_authors=self.settings.self_echo_authors,
        )
        if excerpt_sources is not None:
            excerpt_sources.update(built_sources)
        return excerpts

    def _exact_markdown_recall(
        self,
        exact: dict[str, Any],
        *,
        query: str,
        identity_candidate: str,
        scope: ScopeFilter,
        artifact_scope: ArtifactScope,
        pinned: _PinnedRecallGeneration,
        execution_state: _RecallExecution,
        requested_limit: int,
        use_artifacts: bool,
        excerpt_sources: dict[str, tuple[str, ...]] | None,
        artifact_warning: str | None,
        artifact_latency_ms: dict[str, float],
        path_filter: Callable[[str], bool],
    ) -> tuple[RecallResponse, dict[str, Any]] | None:
        """Return a complete note for its exact identity, with its replacement and its chats."""
        document: dict[str, object] = dict(exact["memory"])
        named_id = str(document["memory_id"])
        reasons = ["exact identity"]
        warnings = self._graph_warnings()
        priority = int(exact.get("match_priority", 0))
        candidate_ids = query_identifiers(identity_candidate)
        redirect = scope.status == "active" and (
            priority >= IDENTIFIER_ALIAS_PRIORITY
            or (
                len(candidate_ids) == 1
                and identity_candidate.strip().casefold() == candidate_ids[0].casefold()
                and priority >= min(NAME_PRIORITIES)
            )
        )
        query_ids = self._exact_query_identifiers(query, document=document)
        found = self.engine.replacement(named_id, scope, path_filter=path_filter)
        if found.warning:
            warnings.append(found.warning)
        before_id = named_id
        if found.current is not None:
            current = found.current[0]
            before_id = str(current["memory_id"])
            if redirect:
                warnings.append(
                    f"Redirected from superseded note {named_id} ({document['path']})."
                )
                document = dict(current)
                reasons = ["redirected from superseded note"]
            else:
                reasons.append(f"superseded by {before_id}")
                warnings.append(f"Note {before_id} ({current['path']}) supersedes this note.")
        shown = [(document, reasons)]
        unreviewed_pair: tuple[str, str, str] | None = None
        if found.unreviewed is not None:
            after = dict(found.unreviewed[0])
            unreviewed_pair = (before_id, str(after["memory_id"]), str(after["path"]))
            if document["memory_id"] == before_id:
                reasons.append(f"replacement {after['memory_id']} needs review")
                shown.append((after, [f"replaces {before_id} (needs review)"]))
        hits: list[SearchHit] = []
        for note, note_reasons in shown[:requested_limit]:
            body = str(note["body"])
            if scope.status in {"active", "needs-review"}:
                body, complete = active_sections(body)
                if not (complete or _has_text(body)):
                    if note is document:
                        return None
                    continue
            text, continuation = _exact_note_window(body, query, EXACT_NOTE_MAX_CHARACTERS)
            hits.append(
                SearchHit(
                    memory_id=str(note["memory_id"]),
                    source_id=str(note["source_id"]),
                    path=str(note["path"]),
                    title=str(note["title"]),
                    heading="",
                    text=text,
                    score=1.0,
                    reasons=note_reasons,
                    continuation=continuation,
                    unreviewed_replacement=unreviewed_pair,
                )
            )
        execution_state.completed_providers.append("markdown")

        # A lookup by name does not show chats. It only checks for a newer message.
        targeted_searched = False
        raw_hits: list[SearchHit] = []
        raw_query = query if query_ids else str(document["title"] or query)
        if use_artifacts and "artifact_unavailable" not in execution_state.reason_codes:
            cap = constants.EXACT_ARTIFACT_SEARCH_MIN
            if query_ids:
                targeted_searched = True
                matches, fts_warning = self._search_artifact_fts(
                    pinned=pinned,
                    query=raw_query,
                    artifact_scope=artifact_scope,
                    limit=max(
                        requested_limit * constants.EXACT_ARTIFACT_SEARCH_MULTIPLIER,
                        constants.EXACT_ARTIFACT_SEARCH_MIN,
                    ),
                    execution_state=execution_state,
                    artifact_latency_ms=artifact_latency_ms,
                    artifact_filters=False,
                )
                artifact_warning = fts_warning or artifact_warning
                cap = max(requested_limit - len(hits), 1)
                matches = [
                    hit
                    for hit in matches or ()
                    if any(
                        identifier_in(identifier, f"{hit.title} {hit.text}")
                        for identifier in query_ids
                    )
                ]
                if matches:
                    matches = self._build_artifact_excerpts(
                        pinned=pinned,
                        hits=matches[: cap * constants.EXACT_ARTIFACT_SEARCH_MULTIPLIER],
                        artifact_scope=artifact_scope,
                        query=raw_query,
                        excerpt_sources=excerpt_sources,
                    )
            else:
                try:
                    matches = pinned.artifact_search.search(raw_query, artifact_scope, limit=cap)
                except (sqlite3.DatabaseError, *ARTIFACT_PROVIDER_ERRORS):
                    matches = []
            if matches:
                raw_hits = merge_artifact_evidence(
                    raw_query,
                    None,
                    matches,
                    settings=self.settings,
                    now=datetime.now(timezone.utc),
                    limit=cap,
                ).results
        supporting, source_warnings = self._supporting_artifact_references(hits)
        context = self.engine.gate_context(hits, scope)
        pairs, gate_warnings = gate_hits(
            raw_query,
            [*hits, *raw_hits],
            context,
            supporting=supporting,
            note_rows=self.engine.index.chunks_for_memories([hit.memory_id for hit in hits]),
        )
        notes = [pair for pair in pairs if pair[0].evidence_class == "distilled"]
        if not notes:
            return None
        room = max(requested_limit - len(notes), 0) if query_ids else 0
        evidence, citations = self._evidence([*notes, *pairs[len(notes) :][:room]], supporting)
        relationships, related_warnings = self._relationships(
            notes[0][0], scope, context, path_filter, limit=6
        )
        warnings.extend([*gate_warnings, *source_warnings, *related_warnings])
        if artifact_warning:
            warnings.append(artifact_warning)
        warnings.extend(pinned.warnings)
        response = RecallResponse(
            intent="exact",
            query=query,
            evidence=evidence,
            citations=citations,
            relationships=relationships,
            warnings=warnings,
        )
        return (
            response,
            {
                "route": "exact",
                "graph": self.engine.graph.health(),
                "generation_id": pinned.generation_id,
                "artifact_searched": targeted_searched,
                "provider_latency_ms": artifact_latency_ms,
            },
        )

    @staticmethod
    def _should_attempt_exact(query: str) -> bool:
        words = query.split()
        if not words:
            return False
        lowered = tuple(word.casefold().strip(":") for word in words)
        if any(lowered[: len(prefix)] == prefix for prefix in _EXACT_QUERY_PREFIXES):
            return True
        # Broad exact pre-scans delay normal questions. IDs and short names do not
        # need question punctuation or more than a small phrase.
        return len(query) <= 160 and len(words) <= 10 and not query.endswith("?")

    @staticmethod
    def _exact_query_identifiers(
        query: str,
        *,
        document: dict[str, object] | None = None,
    ) -> list[str]:
        identifiers = query_identifiers(query)
        if not identifiers and document is not None:
            candidate = MemoryService._identity_candidate(query).strip()
            if candidate:
                doc_ids = [
                    str(value)
                    for value in (document.get("identifiers") or ())
                    if str(value).strip()
                ]
                if any(value.casefold() == candidate.casefold() for value in doc_ids):
                    identifiers = [candidate]
        return identifiers

    @staticmethod
    def _check_markdown_path_eligible(
        indexed_path: str,
        source_roots: dict[str, Path],
        *,
        hidden_ids: frozenset[tuple[int, int]] | None = None,
        dir_cache: dict[Path, bool] | None = None,
    ) -> bool:
        """Verify on-disk eligibility of one indexed Markdown source path."""
        if "/" not in indexed_path:
            return False
        source_id, rel_path = indexed_path.split("/", 1)
        root = source_roots.get(source_id)
        if root is None or not rel_path:
            return False
        parts = [part for part in rel_path.replace("\\", "/").split("/") if part]
        if not parts or parts[-1].startswith(".") or not parts[-1].casefold().endswith(".md"):
            return False
        ids = hidden_ids if hidden_ids is not None else frozenset()
        current = root
        try:
            def _dir_ok(path: Path, follow: bool) -> bool:
                if dir_cache is not None and path in dir_cache:
                    return dir_cache[path]
                st = os.stat(path) if follow else os.lstat(path)
                ok = stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) not in ids
                if dir_cache is not None:
                    dir_cache[path] = ok
                return ok

            if not _dir_ok(current, True):
                return False
            for segment in parts[:-1]:
                if segment.startswith(".") or segment.casefold() in INELIGIBLE_DIRS:
                    return False
                current = current / segment
                if not _dir_ok(current, False):
                    return False
            target = current / parts[-1]
            st = os.lstat(target)
            return stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) not in ids and os.access(target, os.R_OK)
        except OSError:
            return False

    def _bare_identifier_truncation_warning(
        self,
        query: str,
        results: list[SearchHit],
        scope: ScopeFilter,
        *,
        path_filter: Callable[[str], bool] | None = None,
    ) -> str | None:
        identifiers = query_identifiers(query)
        if len(identifiers) != 1:
            return None
        identifier = identifiers[0]
        id_tokens = set(tokenize(identifier))
        extra_tokens = [token for token in tokenize(query) if token not in id_tokens]
        if extra_tokens:
            return None
        total_holders = self.engine.count_identifier_holders(
            identifier, scope, path_filter=path_filter
        )
        shown_notes = len(
            {hit.memory_id for hit in results if hit.evidence_class == "distilled"}
        )
        if total_holders > shown_notes:
            return (
                f"{total_holders} notes match {identifier}; showing {shown_notes}. "
                "Narrow the scope or raise limit to see more."
            )
        return None

    @staticmethod
    def _identity_candidate(query: str) -> str:
        words = query.split()
        if not words:
            return query
        lowered = tuple(word.casefold().strip(":") for word in words)
        for prefix in _EXACT_QUERY_PREFIXES:
            if lowered[: len(prefix)] == prefix and len(words) > len(prefix):
                return " ".join(words[len(prefix) :]).strip(" :-")
        return query

    def _relationships(
        self,
        source: SearchHit,
        scope: ScopeFilter,
        context: GateContext,
        path_filter: Callable[[str], bool] | None,
        *,
        limit: int,
    ) -> tuple[list[RecallRelationship], list[str]]:
        """Return the relationships to notes that recall can show, and their warnings."""
        packet = self.engine.neighbors(
            source.memory_id, constants.GRAPH_DEPTH, scope, path_filter=path_filter
        )
        relationships: list[RecallRelationship] = []
        warnings: dict[str, None] = {}
        for item in self._neighbor_relationships(source, packet):
            if len(relationships) == limit:
                break
            target = self.engine.related_document(item.target_path or item.target_label, scope)
            if target is not None:
                memory_id = str(target["memory_id"])
                context.load([memory_id])
                rows = self.engine.index.chunks_for_memories([memory_id])[memory_id]
                sections = [Section.from_row(row) for row in rows] or [Section(memory_id)]
                decision, _ = check_note(memory_id, sections, context)
                if not decision.show:
                    continue
                for reason in decision.reasons:
                    if reason in {"needs review", CONTRADICTION_REASON}:
                        warnings[f"Related note {memory_id}: {reason}."] = None
            relationships.append(item)
        return relationships, list(warnings)

    @staticmethod
    def _neighbor_relationships(
        source: SearchHit,
        packet: dict[str, Any],
    ) -> list[RecallRelationship]:
        source_memory_id = source.memory_id
        source_path = source.path
        relationships = [
            RecallRelationship(
                source_memory_id=source_memory_id,
                source_path=source_path,
                relation="declared-related",
                target_label=str(target),
            )
            for target in packet.get("declared_related", [])
        ]
        relationships.extend(
            RecallRelationship(
                source_memory_id=source_memory_id,
                source_path=source_path,
                relation=(
                    str(neighbor["relation"])
                    if neighbor.get("relation") is not None
                    else None
                ),
                target_path=(
                    str(neighbor["path"])
                    if neighbor.get("path") is not None
                    else None
                ),
                target_label=(
                    str(neighbor["label"])
                    if neighbor.get("label") is not None
                    else None
                ),
                confidence=(
                    str(neighbor["confidence"])
                    if neighbor.get("confidence") is not None
                    else None
                ),
                distance=int(neighbor["distance"]),
            )
            for neighbor in packet.get("graph_neighbors", [])
        )
        return relationships

    def _graph_warnings(self) -> list[str]:
        return (
            []
            if self.engine.graph.health()["available"]
            else ["Graph relationships are not available."]
        )
