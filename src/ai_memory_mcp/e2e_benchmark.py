"""End-to-end agent lifecycle benchmark for AI Memory MCP.

Drives the real ``MemoryService`` and real FastMCP server tools across
multiple simulated sessions with fresh service and server restarts, covering
saving notes and slices, ranked and exact recall, reading notes and raw
artifacts, replacing and superseding claims, recording feedback, chat and
meeting ingestion, redaction, outside edits, dream maintenance, briefings,
and sync worker recovery.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from . import constants
from .artifacts.identity import artifact_uri as make_artifact_uri
from .artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from .artifacts.schema import migrate_artifact_db
from .artifacts.vector_index import (
    artifact_segment_paths,
    current_artifact_index_path,
)
from .briefing import generate_global_memory_index, read_briefing
from .config import Settings
from .dream import rollback_dream, run_dream
from .embedding import resolve_provider
from .e2e_usage import run_usage_lifecycle_scenario
from .evidence_check import (
    RawArtifactRecord,
    find_response_leaks,
    has_affirmative_value,
    response_citation_map,
    response_execution_ok,
    verify_raw_provenance,
    verify_sqlite_absent,
)
from .feedback import feedback_jsonl_path, record_feedback
from .rerank import RERANKER_CHOICES
from .server import create_server
from .service import MemoryService
from .sync_worker import enqueue_sync, sync_job_status

BENCHMARK_VERSION = "5"

SHIPPING_PROVIDER = "model2vec"
SHIPPING_RERANKER = constants.DEFAULT_RERANKER
MAX_TOOL_OUTPUT_SCHEMA_BYTES = 15_000


@dataclass(slots=True)
class StepRecord:
    """One timed check inside a scenario."""

    name: str
    passed: bool
    latency_ms: float
    detail: str = ""


@dataclass(slots=True)
class ScenarioResult:
    """Result of one end-to-end lifecycle scenario."""

    scenario_id: str
    title: str
    passed: bool
    latency_ms: float
    detail: str
    steps: list[StepRecord] = field(default_factory=list)
    metrics: dict[str, Any] | None = None
    rates_missing_from_step: str | None = None
    recall_events: int = 0


class _AssertionFailure(AssertionError):
    """Internal assertion signal carrying a crisp failure reason."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise _AssertionFailure(message)


def _warning_indicates_reranker_unavailable(warning: str) -> bool:
    lowered = warning.casefold()
    return "reranker" in lowered and (
        "not available" in lowered
        or "unavailable" in lowered
        or "first-stage order" in lowered
    )


def _check_recall_response(
    response: Any,
    settings: Settings,
    *,
    allow_partial: bool = False,
    label: str = "recall",
) -> None:
    """Verify recall execution health and fail on reranker fallback in release mode."""
    ok, reason = response_execution_ok(response, allow_partial=allow_partial)
    _check(ok, f"{label} execution not healthy: {reason}")
    warnings = (
        list(response.get("warnings") or ())
        if isinstance(response, dict)
        else list(getattr(response, "warnings", None) or ())
    )
    if settings.reranker != "none":
        for warning in warnings:
            _check(
                not _warning_indicates_reranker_unavailable(str(warning)),
                f"{label} fell back from configured reranker {settings.reranker!r}: {warning}",
            )
        diagnostics = (
            response.get("_diagnostics")
            if isinstance(response, dict)
            else getattr(response, "_diagnostics", None)
        )
        if isinstance(diagnostics, dict):
            ssr = diagnostics.get("second_stage_rerank")
            if isinstance(ssr, dict) and ssr.get("error"):
                _check(
                    False,
                    f"{label} second_stage_rerank failed: {ssr}",
                )


def _inspect_retrieval_telemetry(settings: Settings) -> dict[str, Any]:
    """Read actual retrieval diagnostics from a scenario's retrieval.jsonl log."""
    log_path = settings.resolved_log_dir / "retrieval.jsonl"
    telemetry: dict[str, Any] = {
        "recall_events": 0,
        "retrieval_failed_events": 0,
        "reranker_scored_queries": 0,
        "reranker_failures": 0,
        "reranker_failure_details": [],
        "semantic_queries_checked": 0,
        "semantic_queries_with_hits": 0,
        "semantic_candidates_total": 0,
        "actual_rerankers": set(),
        "actual_providers": set(),
    }
    if not log_path.is_file():
        return telemetry
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = str(entry.get("event") or "")
        if event == "retrieval_failed":
            telemetry["retrieval_failed_events"] += 1
            continue
        if event != "retrieval_completed":
            continue
        telemetry["recall_events"] += 1
        diagnostics = entry.get("diagnostics") or {}
        if isinstance(diagnostics, dict):
            art_emb = diagnostics.get("artifact_embedding")
            if isinstance(art_emb, dict) and art_emb.get("embedding_provider"):
                telemetry["actual_providers"].add(str(art_emb["embedding_provider"]))
            cand_counts = diagnostics.get("candidate_counts")
            if isinstance(cand_counts, dict) and "semantic" in cand_counts:
                telemetry["semantic_queries_checked"] += 1
                sem_c = int(cand_counts.get("semantic") or 0)
                telemetry["semantic_candidates_total"] += sem_c
                if sem_c > 0:
                    telemetry["semantic_queries_with_hits"] += 1
            ssr = diagnostics.get("second_stage_rerank")
            if isinstance(ssr, dict):
                if ssr.get("reranker"):
                    telemetry["actual_rerankers"].add(str(ssr["reranker"]))
                if ssr.get("error"):
                    telemetry["reranker_failures"] += 1
                    telemetry["reranker_failure_details"].append(
                        f"{ssr.get('reranker')}:{ssr.get('error')}"
                    )
                elif ssr.get("applied") is True and int(ssr.get("scored") or 0) > 0:
                    telemetry["reranker_scored_queries"] += 1
        # Also check query-trace style diagnostics if present.
        exec_state = entry.get("execution_state")
        if isinstance(exec_state, dict):
            if exec_state.get("execution") == "failed":
                telemetry["retrieval_failed_events"] += 1
            if "reranker_unavailable" in (exec_state.get("reason_codes") or ()):
                telemetry["reranker_failures"] += 1
                telemetry["reranker_failure_details"].append("execution_state:reranker_unavailable")
    return telemetry


def _load_canonical_artifact_records(db_path: Path) -> dict[str, RawArtifactRecord]:
    """Load canonical raw artifact records keyed by canonical ``artifact://`` URI."""
    if not db_path.is_file():
        return {}
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        with conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT artifact_id, entity, source, source_instance, external_id,
                       parent_artifact_id, author_name, occurred_at, text_content
                FROM artifacts
                WHERE deleted_at IS NULL AND redacted_at IS NULL
                """
            ).fetchall()
    entity_by_id = {str(row["artifact_id"]): str(row["entity"]) for row in rows}
    records: dict[str, RawArtifactRecord] = {}
    for row in rows:
        art_id = str(row["artifact_id"])
        entity = str(row["entity"])
        uri = make_artifact_uri(entity, art_id)
        parent_id = row["parent_artifact_id"]
        parent_uri: str | None = None
        if parent_id:
            parent_entity = entity_by_id.get(str(parent_id), "conversation")
            parent_uri = make_artifact_uri(parent_entity, str(parent_id))
        records[uri] = RawArtifactRecord(
            artifact_id=art_id,
            artifact_uri=uri,
            entity=entity,
            source=str(row["source"] or ""),
            source_instance=str(row["source_instance"] or ""),
            external_id=str(row["external_id"] or ""),
            text=str(row["text_content"] or ""),
            author_name=str(row["author_name"] or "") or None,
            occurred_at=str(row["occurred_at"] or "") or None,
            parent_artifact_uri=parent_uri,
        )
    return records


def _is_validation_error(exc: BaseException, expected_terms: tuple[str, ...]) -> bool:
    """Return True when ``exc`` is an expected validation/tool error, not a transport/OS failure."""
    if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
        return False
    cls_name = type(exc).__name__
    allowed = isinstance(exc, ValueError) or cls_name in {
        "ToolError",
        "ValidationError",
        "ArtifactIngestError",
    }
    if not allowed:
        return False
    message = str(exc).casefold()
    return any(term in message for term in expected_terms)


def _verify_release_reranker_probe(root: Path, settings_template: Settings) -> dict[str, Any]:
    """Run a small ranked recall probe when no scenario triggered second-stage scoring."""
    probe_settings = _make_settings(
        root / "_release_reranker_probe",
        embedding_provider=settings_template.embedding_provider,
        reranker=settings_template.reranker,
        model_host=settings_template.model_host,
    )
    vault = probe_settings.memory_root / "Probe"
    vault.mkdir(parents=True, exist_ok=True)
    (vault / "Alpha.md").write_text(
        _note_markdown(
            memory_id="mem-probe-alpha",
            title="Alpha Calibration",
            body="Turbine inlet manifold pressure stays at 410 kPa during cruise.\n",
        ),
        encoding="utf-8",
    )
    (vault / "Beta.md").write_text(
        _note_markdown(
            memory_id="mem-probe-beta",
            title="Beta Calibration",
            body="Coolant bypass valve opens at 84 degrees Celsius under load.\n",
        ),
        encoding="utf-8",
    )
    svc = MemoryService(probe_settings)
    sync = svc.sync()
    _check(sync.ok, f"release reranker probe sync failed: {sync.errors}")
    response = svc.recall("What manifold pressure does the turbine hold during cruise?", limit=5)
    _check_recall_response(response, probe_settings, label="release_reranker_probe")
    return _inspect_retrieval_telemetry(probe_settings)


def _decode_tool_result(raw: Any) -> dict[str, Any]:
    """Normalize FastMCP ``call_tool`` output to a plain dictionary."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, tuple) and len(raw) == 2:
        blocks, structured = raw
        if isinstance(structured, dict):
            if set(structured.keys()) == {"result"} and isinstance(
                structured["result"], dict
            ):
                return dict(structured["result"])
            return dict(structured)
        raw = blocks
    if isinstance(raw, list) and raw:
        texts = [
            getattr(block, "text", "")
            for block in raw
            if hasattr(block, "text")
        ]
        joined = "\n".join(text for text in texts if text)
        if joined:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
    if hasattr(raw, "model_dump"):
        return raw.model_dump(mode="json")
    return {"result": raw}


def _call_mcp_tool(
    server: Any,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    async def _run() -> Any:
        return await server.call_tool(name, arguments)

    return _decode_tool_result(asyncio.run(_run()))


def _list_mcp_tools(server: Any) -> list[dict[str, Any]]:
    async def _run() -> list[Any]:
        return await server.list_tools()

    tools = asyncio.run(_run())
    return [tool.model_dump(mode="json") for tool in tools]


def _make_settings(
    workspace: Path,
    *,
    embedding_provider: str,
    reranker: str,
    model_host: str = "off",
) -> Settings:
    vault = workspace / "vault"
    state = workspace / "state"
    raw = workspace / "raw"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        graph_path=state / "graph.json",
        state_dir=state,
        embedding_provider=embedding_provider,
        reranker=reranker,
        model_host=model_host,
        artifact_db=raw / "artifacts.sqlite3",
        artifact_objects_dir=raw / "objects",
        artifact_backup_dir=raw / "backups",
        recall_worker_count=1,
    )
    migrate_artifact_db(settings)
    return settings


def _note_markdown(
    *,
    memory_id: str,
    title: str,
    body: str,
    status: str = "active",
    domain: str = "work",
    projects: list[str] | None = None,
    tickets: list[str] | None = None,
    entities: list[str] | None = None,
    updated: str = "2026-10-12",
) -> str:
    extra_lines: list[str] = []
    if projects:
        extra_lines.append("related_projects:")
        extra_lines.extend(f"  - {item}" for item in projects)
    if tickets:
        extra_lines.append("related_tickets:")
        extra_lines.extend(f"  - {item}" for item in tickets)
    if entities:
        extra_lines.append("related_entities:")
        extra_lines.extend(f"  - {item}" for item in entities)
    extra_block = ("\n".join(extra_lines) + "\n") if extra_lines else ""
    return (
        "---\n"
        "schema_version: 2\n"
        f"memory_id: {memory_id}\n"
        f"title: {title}\n"
        "type: memory\n"
        "record_type: note\n"
        f"domain: {domain}\n"
        f"status: {status}\n"
        "created: 2026-10-10\n"
        f"updated: {updated}\n"
        f"{extra_block}"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: benchmark:e2e-synthetic\n"
        f"    verified: {updated}\n"
        "---\n"
        f"# {title}\n\n"
        f"{body.strip()}\n"
    )


def _artifact_event(
    *,
    entity: str,
    external_id: str,
    operation: str = "upsert",
    occurred_at: str = "2026-10-14T09:00:00Z",
    text: str | None = None,
    title: str | None = None,
    parent: tuple[str, str] | None = None,
    author_name: str | None = None,
    redaction_reason: str | None = None,
    links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": entity,
        "operation": operation,
        "external_id": external_id,
        "source_updated_at": occurred_at,
    }
    if parent is not None:
        record["parent"] = {"entity": parent[0], "external_id": parent[1]}
    if operation == "redact":
        record["payload"] = {
            "reason": redaction_reason or "Synthetic privacy redaction request"
        }
    elif operation == "upsert":
        payload: dict[str, Any] = {
            "title": title,
            "text": text or "",
            "occurred_at": occurred_at,
            "content_format": "plain",
            "links": links or [],
        }
        if author_name:
            payload["author"] = {
                "id": f"author-{author_name.lower().replace(' ', '-')}",
                "name": author_name,
            }
        record["payload"] = payload
    return record


def _encode_artifact_batch(
    *,
    batch_id: str,
    events: list[dict[str, Any]],
    source: str = "chat-bridge",
    source_instance: str = "ops-lab",
    observed_at: str = "2026-10-14T10:00:00Z",
) -> bytes:
    manifest = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": batch_id,
        "source": source,
        "source_instance": source_instance,
        "observed_at": observed_at,
        "event_count": len(events),
    }
    lines = [
        json.dumps(record, sort_keys=True, separators=(",", ":"))
        for record in [manifest, *events]
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _ingest_events(
    settings: Settings,
    *,
    batch_id: str,
    events: list[dict[str, Any]],
    source: str = "chat-bridge",
    source_instance: str = "ops-lab",
    observed_at: str = "2026-10-14T10:00:00Z",
) -> Any:
    raw = _encode_artifact_batch(
        batch_id=batch_id,
        events=events,
        source=source,
        source_instance=source_instance,
        observed_at=observed_at,
    )
    batch = read_artifact_batch(BytesIO(raw))
    return ingest_artifact_batch(settings, batch)


def _evidence_items(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, dict):
        return list(response.get("evidence") or [])
    return [item.model_dump(mode="json") for item in response.evidence]


def _reasons_for_memory(items: list[dict[str, Any]], memory_id: str) -> list[str]:
    reasons: list[str] = []
    for item in items:
        if item.get("memory_id") == memory_id:
            reasons.extend(str(r) for r in (item.get("reasons") or []))
    return reasons


def _has_contradiction_signal(payload: dict[str, Any]) -> bool:
    if payload.get("contradicted") is True:
        return True
    warnings = [str(w).casefold() for w in (payload.get("warnings") or [])]
    if any("contradict" in warning for warning in warnings):
        return True
    for item in payload.get("evidence") or []:
        reasons = [str(r).casefold() for r in (item.get("reasons") or [])]
        if any("contradict" in reason for reason in reasons):
            return True
    for slice_item in payload.get("slices") or []:
        if slice_item.get("contradicted") is True:
            return True
        slice_warnings = [
            str(w).casefold() for w in (slice_item.get("warnings") or [])
        ]
        if any("contradict" in warning for warning in slice_warnings):
            return True
    return False


class _StepRecorder:
    """Collect timed step outcomes inside one scenario."""

    def __init__(self) -> None:
        self.steps: list[StepRecord] = []
        self.metrics: dict[str, Any] | None = None
        self.rates_missing_from_step: str | None = None

    def run(self, name: str, fn: Callable[[], str | None]) -> None:
        started = time.perf_counter()
        try:
            detail = fn() or "ok"
            elapsed = (time.perf_counter() - started) * 1000.0
            self.steps.append(
                StepRecord(name=name, passed=True, latency_ms=round(elapsed, 3), detail=detail)
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.steps.append(
                StepRecord(
                    name=name,
                    passed=False,
                    latency_ms=round(elapsed, 3),
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            raise


# ---------------------------------------------------------------------------
# Scenario 1 (Finding 1): Contradiction visibility under default Settings and
# rejection of sidecar superseded feedback.
# ---------------------------------------------------------------------------
def _scenario_01_contradiction_visibility(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Greenhouse climate controller: contradicted note is flagged everywhere until edited."""
    memory_id = "mem-greenhouse-vent-threshold"
    note_path = "Operations/Greenhouse Vent Threshold.md"

    def session_one_write_and_contradict() -> str:
        srv = create_server(settings)
        upsert = _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": note_path,
                "markdown": _note_markdown(
                    memory_id=memory_id,
                    title="Greenhouse Vent Threshold",
                    body=(
                        "## Roof Vent Opening Setpoint\n\n"
                        "Bay four greenhouse roof vents open automatically when canopy "
                        "temperature rises above 31.5 C for five minutes.\n"
                    ),
                    projects=["greenhouse-climate"],
                    tickets=["GH-209"],
                ),
            },
        )
        _check(upsert.get("created") is True, "expected initial note creation")
        sync = MemoryService(settings).sync()
        _check(sync.ok, f"initial sync failed: {sync.errors}")

        # Mark contradicted via MCP tool (default Settings, no boost flag).
        fb = _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": memory_id,
                "signal": "contradicted",
                "reason": "Field telemetry logged vents opening at 28.0 C after firmware update.",
                "evidence_uri": "src/climate/vent_controller.py:88",
                "session_id": "sess-gh-1",
            },
        )
        _check(
            fb.get("status") == "contradicted"
            or (
                isinstance(fb.get("results"), list)
                and any(r.get("status") == "contradicted" for r in fb["results"])
            ),
            f"contradicted feedback did not take effect: {fb}",
        )

        # Sidecar superseded must be rejected by memory_feedback.
        rejected = False
        rejection_exc: BaseException | None = None
        try:
            _call_mcp_tool(
                srv,
                "memory_feedback",
                {
                    "memory_id": memory_id,
                    "signal": "superseded",
                    "evidence_uri": "src/climate/vent_controller.py:92",
                },
            )
        except Exception as exc:
            rejection_exc = exc
            rejected = _is_validation_error(exc, ("superseded", "signal"))
        _check(
            rejected,
            f"memory_feedback must reject signal='superseded' with a validation error, got {rejection_exc!r}",
        )
        return "contradicted recorded; sidecar superseded rejected"

    steps.run("session1_write_and_contradict", session_one_write_and_contradict)

    def session_two_restart_verify_visible() -> str:
        # Fresh service and fresh MCP server verify persistence across restart.
        svc = MemoryService(settings)
        ranked = svc.recall("greenhouse roof vents canopy temperature setpoint", limit=5)
        _check_recall_response(ranked, settings, label="S01 session2 ranked recall")
        ranked_reasons = _reasons_for_memory(_evidence_items(ranked), memory_id)
        _check(
            any("contradicted" in r.casefold() for r in ranked_reasons),
            f"ranked recall missing contradiction reason: {ranked_reasons}",
        )

        exact = svc.recall("GH-209", limit=5)
        _check_recall_response(exact, settings, label="S01 session2 exact recall")
        exact_payload = exact.model_dump(mode="json")
        exact_reasons = _reasons_for_memory(_evidence_items(exact), memory_id)
        _check(
            any("contradicted" in r.casefold() for r in exact_reasons)
            or _has_contradiction_signal(exact_payload),
            f"exact recall missing contradiction signal: {exact_payload}",
        )

        srv_restarted = create_server(settings)
        read_res = _call_mcp_tool(srv_restarted, "memory_read", {"identity": memory_id})
        _check(
            _has_contradiction_signal(read_res),
            f"memory_read missing contradiction warning/flag: {list(read_res.keys())}",
        )
        return "visible in ranked recall, exact recall, and memory_read after restart"

    steps.run("session2_restart_verify_visible", session_two_restart_verify_visible)

    def session_three_edit_clears_contradiction() -> str:
        srv = create_server(settings)
        before = _call_mcp_tool(srv, "memory_read", {"identity": memory_id})
        updated = _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": note_path,
                "expected_sha256": before["doc_sha256"],
                "markdown": _note_markdown(
                    memory_id=memory_id,
                    title="Greenhouse Vent Threshold",
                    body=(
                        "## Roof Vent Opening Setpoint\n\n"
                        "Bay four greenhouse roof vents open automatically when canopy "
                        "temperature rises above 28.0 C for three minutes after firmware 4.2.\n"
                    ),
                    projects=["greenhouse-climate"],
                    tickets=["GH-209"],
                    updated="2026-10-15",
                ),
            },
        )
        _check(updated.get("changed") is True, "expected note edit to change sha256")
        _check(MemoryService(settings).sync().ok, "sync after edit failed")

        svc = MemoryService(settings)
        ranked = svc.recall("greenhouse roof vents canopy temperature setpoint", limit=5)
        _check_recall_response(ranked, settings, label="S01 session3 ranked recall")
        ranked_items = _evidence_items(ranked)
        _check(
            any(
                item.get("memory_id") == memory_id
                and has_affirmative_value(str(item.get("text") or ""), "28.0 C")
                for item in ranked_items
            ),
            f"post-edit ranked recall missing updated 28.0 C evidence for {memory_id}: {ranked_items}",
        )
        ranked_reasons = _reasons_for_memory(ranked_items, memory_id)
        _check(
            not any("contradicted" in r.casefold() for r in ranked_reasons),
            f"contradiction remained in ranked recall after edit: {ranked_reasons}",
        )
        exact = svc.recall("GH-209", limit=5)
        _check_recall_response(exact, settings, label="S01 session3 exact recall")
        exact_items = _evidence_items(exact)
        _check(
            any(
                item.get("memory_id") == memory_id
                and has_affirmative_value(str(item.get("text") or ""), "28.0 C")
                for item in exact_items
            ),
            f"post-edit exact recall missing updated 28.0 C evidence for {memory_id}: {exact_items}",
        )
        _check(
            not _has_contradiction_signal(exact.model_dump(mode="json")),
            "contradiction remained in exact recall after edit",
        )
        read_after = _call_mcp_tool(
            create_server(settings), "memory_read", {"identity": memory_id}
        )
        read_content = str(read_after.get("content") or "")
        _check(
            bool(read_content.strip()) and has_affirmative_value(read_content, "28.0 C"),
            f"post-edit memory_read missing updated 28.0 C note content: {read_after}",
        )
        _check(
            not _has_contradiction_signal(read_after),
            f"contradiction remained in memory_read after edit: {read_after}",
        )
        return "contradiction cleared in ranked, exact, and memory_read after edit"

    steps.run("session3_edit_clears", session_three_edit_clears_contradiction)
    return "contradiction visible under default Settings and auto-cleared on edit"


# ---------------------------------------------------------------------------
# Scenario 2 (Finding 2): Whole-word phrase_in and quoted-only exact phrase.
# ---------------------------------------------------------------------------
def _scenario_02_whole_word_and_quoted_phrase(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Logistics warehouse routing: substrings never get exact phrase pinning."""

    def write_notes() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Logistics/Export Customs Manifest.md",
                "markdown": _note_markdown(
                    memory_id="mem-logistics-export",
                    title="Export Customs Manifest",
                    body=(
                        "Customs export manifests list corporate limitations for "
                        "cross-border freight dispatch and portage handling fees.\n"
                    ),
                ),
            },
        )
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Logistics/Warehouse Telemetry Port.md",
                "markdown": _note_markdown(
                    memory_id="mem-logistics-port",
                    title="Warehouse Telemetry Port",
                    body=(
                        "The conveyor telemetry daemon listens on TCP port 7412 "
                        "and enforces a strict rate limit of 240 scans per second.\n"
                    ),
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")
        return "indexed two logistics notes"

    steps.run("write_and_sync_notes", write_notes)

    def check_unquoted_and_quoted_queries() -> str:
        svc = MemoryService(settings)
        # Unquoted single word 'port' must not pin 'export'.
        unquoted_port = svc.recall("port", limit=5)
        _check_recall_response(unquoted_port, settings, label="S02 unquoted port recall")
        export_reasons = _reasons_for_memory(
            _evidence_items(unquoted_port), "mem-logistics-export"
        )
        _check(
            not any("exact phrase" in r.casefold() for r in export_reasons),
            f"unquoted 'port' pinned substring note 'export': {export_reasons}",
        )

        # Unquoted multi-word 'rate limit' must not emit exact phrase pinning.
        unquoted_rate = svc.recall("rate limit", limit=5)
        _check_recall_response(unquoted_rate, settings, label="S02 unquoted rate limit recall")
        for item in _evidence_items(unquoted_rate):
            reasons = [str(r).casefold() for r in (item.get("reasons") or [])]
            _check(
                not any("exact phrase" in r for r in reasons),
                f"unquoted query 'rate limit' emitted exact phrase pin on {item.get('memory_id')}: {reasons}",
            )

        # Quoted phrase '"rate limit"' matches whole words only.
        quoted = svc.recall('"rate limit"', limit=5)
        _check_recall_response(quoted, settings, label="S02 quoted rate limit recall")
        quoted_items = _evidence_items(quoted)
        port_reasons = _reasons_for_memory(quoted_items, "mem-logistics-port")
        export_quoted_reasons = _reasons_for_memory(quoted_items, "mem-logistics-export")
        _check(
            any("exact phrase" in r.casefold() for r in port_reasons),
            f"quoted '\"rate limit\"' missed whole-word note: {quoted_items}",
        )
        _check(
            not any("exact phrase" in r.casefold() for r in export_quoted_reasons),
            f"quoted '\"rate limit\"' matched inside 'corporate limitations': {export_quoted_reasons}",
        )
        return "unquoted queries unpinned; quoted phrase matched whole words only"

    steps.run("verify_whole_word_and_quoted", check_unquoted_and_quoted_queries)
    return "whole-word phrase boundary and quoted-only pinning verified"


# ---------------------------------------------------------------------------
# Scenario 3 (Finding 3): Redacted chat text scrubbed from active segments.
# ---------------------------------------------------------------------------
def _scenario_03_chat_redaction_scrubs_segments(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Municipal water telemetry: redaction scrubs plaintext from every active segment."""
    sensitive_phrase = "canary-reservoir-override-88412"

    def ingest_then_sync() -> str:
        events = [
            _artifact_event(
                entity="conversation",
                external_id="conv-water-ops",
                title="Water Telemetry Operations",
                text="Pump station calibration chat",
                occurred_at="2026-10-14T08:00:00Z",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-water-1",
                parent=("conversation", "conv-water-ops"),
                author_name="Nadia Chen",
                text="Station North turbidity sensors calibrated cleanly at 08:05 UTC.",
                occurred_at="2026-10-14T08:05:00Z",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-water-secret",
                parent=("conversation", "conv-water-ops"),
                author_name="Nadia Chen",
                text=f"Temporary test string {sensitive_phrase} posted by mistake during bench check.",
                occurred_at="2026-10-14T08:06:00Z",
            ),
        ]
        receipt = _ingest_events(settings, batch_id="water-batch-1", events=events)
        _check(receipt.accepted == 3, f"expected 3 accepted events, got {receipt}")
        sync1 = MemoryService(settings).sync()
        _check(sync1.ok, f"initial artifact sync failed: {sync1.errors}")

        hit_before = MemoryService(settings).recall(sensitive_phrase, limit=5)
        _check_recall_response(hit_before, settings, label="S03 pre-redaction recall")
        _check(
            any(sensitive_phrase in (ev.text or "") for ev in hit_before.evidence),
            "expected pre-redaction recall to find the chat phrase",
        )
        return "ingested chat and confirmed pre-redaction recall"

    steps.run("ingest_and_verify_before_redaction", ingest_then_sync)

    def redact_sync_and_inspect_active_segments() -> str:
        redact_events = [
            _artifact_event(
                entity="message",
                external_id="msg-water-secret",
                parent=("conversation", "conv-water-ops"),
                operation="redact",
                occurred_at="2026-10-14T08:20:00Z",
                redaction_reason="Accidental test phrase posted in ops channel",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-water-2",
                parent=("conversation", "conv-water-ops"),
                author_name="Omar Haddad",
                text="Follow-up: pressure manifold valve B2 passed afternoon audit.",
                occurred_at="2026-10-14T08:25:00Z",
            ),
        ]
        receipt = _ingest_events(
            settings,
            batch_id="water-batch-2-redact",
            events=redact_events,
            observed_at="2026-10-14T08:30:00Z",
        )
        _check(receipt.redactions >= 1, f"expected redaction receipt, got {receipt}")
        _check(MemoryService(settings).sync().ok, "sync after redaction failed")

        # Second follow-up ingest + sync to verify compaction/reuse never re-introduces it.
        followup = [
            _artifact_event(
                entity="message",
                external_id="msg-water-3",
                parent=("conversation", "conv-water-ops"),
                author_name="Omar Haddad",
                text="Evening shift confirmed normal chlorine dosing at Station North.",
                occurred_at="2026-10-14T18:00:00Z",
            )
        ]
        _ingest_events(
            settings,
            batch_id="water-batch-3-followup",
            events=followup,
            observed_at="2026-10-14T18:05:00Z",
        )
        _check(MemoryService(settings).sync().ok, "subsequent sync failed")

        # Inspect every active segment referenced by the active manifest.
        snapshot = current_artifact_index_path(settings)
        _check(
            snapshot is not None and snapshot.is_file(),
            "active artifact snapshot missing",
        )
        active_segments = artifact_segment_paths(snapshot)
        _check(
            len(active_segments) >= 1,
            "expected at least one active artifact segment",
        )
        needle = sensitive_phrase.encode("utf-8")
        for seg_path in active_segments:
            raw_bytes = seg_path.read_bytes()
            _check(
                needle not in raw_bytes,
                f"redacted text leaked in active segment {seg_path.name}",
            )
        after = MemoryService(settings).recall(sensitive_phrase, limit=5)
        _check_recall_response(after, settings, label="S03 post-redaction recall")
        # Strip only the echoed caller query field while inspecting every other
        # caller-visible field (evidence, citations, warnings, relationships, meta).
        after_payload = (
            after.model_dump(mode="json")
            if hasattr(after, "model_dump")
            else dict(after)
        )
        after_payload.pop("query", None)
        leaks = find_response_leaks(
            after_payload,
            forbidden_markers=[sensitive_phrase],
        )
        _check(
            not leaks,
            f"redacted text leaked in post-redaction recall response: {leaks}",
        )
        return f"verified {len(active_segments)} active segment(s) clean"

    steps.run("redact_and_scan_active_segments", redact_sync_and_inspect_active_segments)
    return "redacted plaintext absent from recall and all active artifact segments"


# ---------------------------------------------------------------------------
# Scenario 4 (Finding 4): Troubleshooting question naming two services with
# 'connect to' / 'related to' runs normal search, not a relationship shortcut.
# ---------------------------------------------------------------------------
def _scenario_04_no_relationship_shortcut_hijack(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Regional rail dispatch: troubleshooting question with 'connect to' finds incident note."""
    incident_id = "mem-rail-cedar-mint-incident"

    def write_incident_and_service_notes() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Rail/Cedar Broker.md",
                "markdown": _note_markdown(
                    memory_id="mem-rail-cedar-broker",
                    title="Cedar Broker",
                    body=(
                        "Cedar Broker dispatches track occupancy frames to downstream "
                        "signaling dashboards and authenticates via [[Mint Auth]].\n"
                    ),
                    entities=["Cedar Broker", "Mint Auth"],
                ),
            },
        )
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Rail/Mint Auth.md",
                "markdown": _note_markdown(
                    memory_id="mem-rail-mint-auth",
                    title="Mint Auth",
                    body=(
                        "Mint Auth signs short-lived mTLS dispatch certificates for "
                        "regional rail brokers including [[Cedar Broker]].\n"
                    ),
                    entities=["Mint Auth", "Cedar Broker"],
                ),
            },
        )
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Rail/Cedar Mint Handshake Outage.md",
                "markdown": _note_markdown(
                    memory_id=incident_id,
                    title="Cedar Broker Mint Auth Connection Failure",
                    body=(
                        "During the October maintenance window, Cedar Broker failed to "
                        "connect to Mint Auth because the rotated intermediate CA bundle "
                        "omitted the elliptic-curve root chain on east-yard gateways.\n"
                    ),
                    entities=["Cedar Broker", "Mint Auth"],
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")
        return "indexed rail service and incident notes"

    steps.run("seed_rail_notes", write_incident_and_service_notes)

    def ask_troubleshooting_questions() -> str:
        svc = MemoryService(settings)
        for query in (
            "Why did Cedar Broker fail to connect to Mint Auth?",
            "What outage is related to Cedar Broker and Mint Auth?",
        ):
            response = svc.recall(query, limit=5)
            _check_recall_response(response, settings, label=f"S04 recall({query!r})")
            _check(
                response.intent == "search",
                f"query {query!r} was hijacked into intent={response.intent!r}",
            )
            returned_ids = [ev.memory_id for ev in response.evidence]
            _check(
                incident_id in returned_ids,
                f"incident note {incident_id} missing for {query!r}; got {returned_ids}",
            )
        return "normal search returned incident note for connect-to and related-to queries"

    steps.run("verify_normal_search_returns_incident", ask_troubleshooting_questions)
    return "troubleshooting queries ran normal search and surfaced the incident note"


# ---------------------------------------------------------------------------
# Scenario 5 (Finding 5): Identifier held by one note AND raw chat returns BOTH.
# ---------------------------------------------------------------------------
def _scenario_05_identifier_returns_note_and_chat(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Audio mastering pipeline: identifier INC-742 returns both note and raw chat."""
    ticket_id = "INC-742"
    note_id = "mem-mastering-inc-742"

    def seed_note_and_chat() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Audio/Mastering Clock Drift INC-742.md",
                "markdown": _note_markdown(
                    memory_id=note_id,
                    title="Mastering Clock Drift INC-742",
                    body=(
                        f"{ticket_id} traced sample-rate jitter on Studio B ADC racks to a "
                        "loose word-clock terminator on rack three.\n"
                    ),
                    tickets=[ticket_id],
                ),
            },
        )
        events = [
            _artifact_event(
                entity="conversation",
                external_id="conv-studio-b",
                title="Studio B Engineering Chat",
                text="Mastering hardware troubleshooting",
                occurred_at="2026-10-14T11:00:00Z",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-inc-742-chat",
                parent=("conversation", "conv-studio-b"),
                author_name="Devon Park",
                text=f"Confirmed {ticket_id}: swapping the 75-ohm BNC terminator cleared the word-clock drift.",
                occurred_at="2026-10-14T11:12:00Z",
            ),
        ]
        _ingest_events(settings, batch_id="audio-inc-742-batch", events=events)
        _check(MemoryService(settings).sync().ok, "sync failed")
        return "seeded INC-742 note and raw chat message"

    steps.run("seed_inc_742_note_and_chat", seed_note_and_chat)

    def recall_and_read_artifact() -> str:
        srv = create_server(settings)
        recalled = _call_mcp_tool(
            srv, "memory_recall", {"query": ticket_id, "limit": 10}
        )
        _check_recall_response(recalled, settings, label="S05 identifier recall")
        evidence = recalled.get("evidence") or []
        note_ids = {item.get("memory_id") for item in evidence if item.get("memory_id")}
        _check(
            note_id in note_ids,
            f"expected note {note_id} in recall for {ticket_id}; got {note_ids}",
        )
        expected_decision = "75-ohm BNC terminator"
        canonical_records = _load_canonical_artifact_records(settings.artifact_db)
        inc_records = {
            uri: rec
            for uri, rec in canonical_records.items()
            if rec.external_id == "msg-inc-742-chat"
        }
        _check(
            len(inc_records) == 1,
            f"expected canonical SQLite record for msg-inc-742-chat, got {list(inc_records.keys())}",
        )
        canonical_uri = next(iter(inc_records))
        citation_paths = response_citation_map(recalled)
        verified_uris: list[str] = []
        for item in evidence:
            if not item.get("artifact_uri"):
                continue
            ok, matched = verify_raw_provenance(
                item,
                inc_records,
                citation_paths=citation_paths,
                expected_text=expected_decision,
            )
            if ok:
                verified_uris.extend(matched)
        _check(
            canonical_uri in verified_uris,
            f"expected provenance-verified raw chat artifact {canonical_uri} for {ticket_id}; "
            f"verified={verified_uris} evidence={evidence}",
        )
        art_read = _call_mcp_tool(
            srv,
            "memory_artifact_read",
            {"artifact_uri": canonical_uri, "direction": "around", "limit": 10},
        )
        _check(
            art_read.get("focus") == canonical_uri,
            f"memory_artifact_read focus mismatch: expected {canonical_uri!r}, got {art_read.get('focus')!r}",
        )
        records = art_read.get("records") or []
        matching_records = [
            rec
            for rec in records
            if rec.get("reference") == canonical_uri
            and has_affirmative_value(str(rec.get("text") or ""), expected_decision)
            and has_affirmative_value(str(rec.get("text") or ""), ticket_id)
        ]
        _check(
            bool(matching_records),
            f"memory_artifact_read did not return canonical decision text for {canonical_uri}: {records}",
        )
        return f"returned note {note_id} plus provenance-verified raw chat {canonical_uri}"

    steps.run("recall_both_and_read_artifact", recall_and_read_artifact)
    return "identifier query returned both canonical note and raw chat message"


# ---------------------------------------------------------------------------
# Scenario 6 (Finding 6): memory_remember edge cases (existing note outside
# Notes/, headings with line breaks, H2/H3 inside claim, supersede preserves
# kind, repeated identical call does not create duplicate #slug-2).
# ---------------------------------------------------------------------------
def _scenario_06_memory_remember_edge_cases(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Regional rail dispatch: memory_remember handles project notes, headings, supersede, idempotency."""
    existing_path = "Projects/Harbor Signal Mesh.md"
    existing_id = "mem-harbor-signal-mesh"

    def test_existing_project_note_and_idempotency() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": existing_path,
                "markdown": _note_markdown(
                    memory_id=existing_id,
                    title="Harbor Signal Mesh",
                    body=(
                        "## Radio Channel Plan\n\n"
                        "Dockside yard beacons operate on licensed channel 14A.\n"
                    ),
                    projects=["harbor-signal-mesh"],
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")

        first = _call_mcp_tool(
            srv,
            "memory_remember",
            {
                "topic": "Harbor Signal Mesh",
                "heading": "Battery Reserve\nRule",
                "kind": "procedure",
                "mode": "append",
                "claim": (
                    "Inspect backup cells quarterly.\n\n"
                    "## Sub-step One\n\n"
                    "Measure voltage under load.\n\n"
                    "### Sub-step Two\n\n"
                    "Log impedance reading."
                ),
            },
        )
        _check(
            first.get("path") == existing_path,
            f"memory_remember duplicated note outside Projects/: got {first.get('path')}",
        )
        _check(
            not (settings.memory_root / "Notes" / "Harbor Signal Mesh.md").exists(),
            "unexpected duplicate note created in Notes/",
        )
        slice_id_1 = str(first.get("slice_id") or "")
        _check(
            "\n" not in slice_id_1 and "\r" not in slice_id_1,
            f"newline in slice_id: {slice_id_1!r}",
        )

        read_slice = _call_mcp_tool(
            srv,
            "memory_read",
            {"identity": existing_id, "slice_id": slice_id_1},
        )
        _check(
            "\n" not in str(read_slice.get("heading") or ""),
            f"heading retained raw newline: {read_slice.get('heading')!r}",
        )

        # Repeated identical call must NOT create a duplicate #slug-2 section.
        repeat = _call_mcp_tool(
            srv,
            "memory_remember",
            {
                "topic": "Harbor Signal Mesh",
                "heading": "Battery Reserve\nRule",
                "kind": "procedure",
                "mode": "append",
                "claim": (
                    "Inspect backup cells quarterly.\n\n"
                    "## Sub-step One\n\n"
                    "Measure voltage under load.\n\n"
                    "### Sub-step Two\n\n"
                    "Log impedance reading."
                ),
            },
        )
        _check(
            repeat.get("changed") is False and repeat.get("slice_id") == slice_id_1,
            f"repeated identical remember created duplicate slice: {repeat}",
        )

        # Supersede without passing kind -> preserves kind='procedure' and
        # avoids orphaned active H2/H3 subsections.
        new_claim = "Inspect lithium backup cells monthly using automated telemetry alerts."
        sup = _call_mcp_tool(
            srv,
            "memory_remember",
            {
                "topic": "Harbor Signal Mesh",
                "heading": "Battery Reserve Rule v2",
                "mode": "supersede",
                "supersedes_slice_id": slice_id_1,
                "claim": new_claim,
            },
        )
        _check(
            sup.get("kind") == "procedure",
            f"supersede lost original kind='procedure': got {sup.get('kind')!r}",
        )
        sup_slice_id = str(sup.get("slice_id") or "")
        _check(
            bool(sup_slice_id) and sup_slice_id != slice_id_1,
            f"supersede did not create a distinct replacement slice_id: {sup}",
        )
        disk_path = settings.memory_root / existing_path
        _check(disk_path.is_file(), f"expected note file on disk at {disk_path}")
        disk_text = disk_path.read_text(encoding="utf-8")
        _check(
            "status=superseded" in disk_text and f"superseded_by={sup_slice_id}" in disk_text,
            f"old slice not marked superseded on disk in {existing_path}",
        )
        _check(
            "Battery Reserve Rule v2" in disk_text
            and has_affirmative_value(disk_text, "lithium backup cells monthly"),
            f"new superseded replacement claim missing on disk in {existing_path}",
        )
        full_note = _call_mcp_tool(srv, "memory_read", {"identity": existing_id})
        slices_by_id = {
            str(s.get("slice_id") or ""): s for s in (full_note.get("slices") or [])
        }
        old_slice = slices_by_id.get(slice_id_1)
        new_slice = slices_by_id.get(sup_slice_id)
        _check(
            old_slice is not None and old_slice.get("status") == "superseded",
            f"old slice {slice_id_1} not marked superseded in memory_read: {old_slice}",
        )
        _check(
            new_slice is not None
            and new_slice.get("status") == "active"
            and new_slice.get("kind") == "procedure",
            f"replacement slice {sup_slice_id} not active procedure in memory_read: {new_slice}",
        )
        new_slice_read = _call_mcp_tool(
            srv,
            "memory_read",
            {"identity": existing_id, "slice_id": sup_slice_id},
        )
        _check(
            has_affirmative_value(str(new_slice_read.get("content") or ""), "lithium backup cells monthly"),
            f"replacement slice content missing new claim: {new_slice_read}",
        )
        active_headings = [
            s["heading"]
            for s in (full_note.get("slices") or [])
            if s.get("status") == "active"
        ]
        _check(
            "Sub-step One" not in active_headings and "Sub-step Two" not in active_headings,
            f"H2/H3 inside claim split into orphaned active slices after supersede: {active_headings}",
        )
        return f"updated {existing_path}, idempotent repeat ok, supersede kept kind='procedure'"

    steps.run("exercise_memory_remember_cases", test_existing_project_note_and_idempotency)
    return "all five memory_remember edge cases passed"


# ---------------------------------------------------------------------------
# Scenario 7 (Finding 7): Invalid YAML on archived note is parse error (never
# indexed active); schema_version: v2 reported without blocking valid edits.
# ---------------------------------------------------------------------------
def _scenario_07_frontmatter_error_isolation(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Outside edits: malformed YAML and schema_version: v2 isolated from valid edits."""

    def create_valid_and_broken_notes_outside_mcp() -> str:
        vault = settings.memory_root
        (vault / "Telemetry").mkdir(parents=True, exist_ok=True)
        valid_note = vault / "Telemetry" / "Pump Flow Rate.md"
        valid_note.write_text(
            _note_markdown(
                memory_id="mem-pump-flow-rate",
                title="Pump Flow Rate",
                body="Station seven delivers 420 liters per minute during daytime load.\n",
            ),
            encoding="utf-8",
        )
        _check(MemoryService(settings).sync().ok, "initial sync failed")

        # Outside edit 1: update valid note.
        valid_note.write_text(
            _note_markdown(
                memory_id="mem-pump-flow-rate",
                title="Pump Flow Rate",
                body="Station seven delivers 515 liters per minute after impeller overhaul.\n",
                updated="2026-10-15",
            ),
            encoding="utf-8",
        )
        # Outside edit 2: archived note with broken YAML frontmatter.
        broken_archived = vault / "Telemetry" / "Deprecated Valve Spec.md"
        broken_archived.write_text(
            "---\n"
            "schema_version: 2\n"
            "memory_id: mem-broken-archived-valve\n"
            "title: Deprecated Valve Spec\n"
            "status: archived\n"
            "broken_yaml: [unterminated\n"
            "---\n"
            "# Deprecated Valve Spec\n\n"
            "Obsolete bronze valve token zzz-archived-broken-991.\n",
            encoding="utf-8",
        )
        # Outside edit 3: note with non-integer schema_version: v2.
        bad_schema = vault / "Telemetry" / "Bad Schema Note.md"
        bad_schema.write_text(
            "---\n"
            "schema_version: v2\n"
            "memory_id: mem-bad-schema-v2\n"
            "title: Bad Schema Note\n"
            "type: memory\n"
            "status: active\n"
            "created: 2026-10-10\n"
            "updated: 2026-10-15\n"
            "---\n"
            "# Bad Schema Note\n\n"
            "Contains string schema version.\n",
            encoding="utf-8",
        )

        sync = MemoryService(settings).sync()
        _check(sync.index is not None, f"sync did not produce index result: {sync}")
        parse_error_paths = {err.path for err in sync.index.parse_errors}
        _check(
            any("Deprecated Valve Spec.md" in p for p in parse_error_paths),
            f"broken YAML archived note missing from parse_errors: {parse_error_paths}",
        )
        _check(
            any("Bad Schema Note.md" in p for p in parse_error_paths),
            f"schema_version: v2 note missing from parse_errors: {parse_error_paths}",
        )
        sync_messages = [
            str(w)
            for w in (getattr(sync, "warnings", None) or [])
        ] + [str(e) for e in (sync.errors or [])]
        _check(
            any("Deprecated Valve Spec.md" in msg for msg in sync_messages)
            and any("Bad Schema Note.md" in msg for msg in sync_messages),
            f"sync warnings/errors must name broken files, got warnings={getattr(sync, 'warnings', None)!r} errors={sync.errors!r}",
        )

        status = MemoryService(settings).status()
        _check(
            status.index.stale is False,
            f"status.index.stale should be False when only broken files fail parse: {status.index}",
        )
        _check(
            status.ok is True,
            f"status.ok should be True when valid edits indexed cleanly: warnings={status.warnings}",
        )
        status_warnings = [str(w) for w in (status.warnings or [])]
        _check(
            any("Deprecated Valve Spec.md" in w for w in status_warnings)
            and any("Bad Schema Note.md" in w for w in status_warnings),
            f"status.warnings must name broken files: {status_warnings}",
        )
        _check(
            not any("stale" in w.casefold() for w in status_warnings),
            f"status.warnings must not emit a stale warning for broken files: {status_warnings}",
        )

        svc = MemoryService(settings)
        broken_hit = svc.recall("zzz-archived-broken-991", limit=5)
        _check_recall_response(broken_hit, settings, label="S07 broken archived note recall")
        _check(
            not any(
                "Deprecated Valve Spec" in (ev.heading or "")
                or "zzz-archived-broken-991" in (ev.text or "")
                or ev.memory_id == "mem-broken-archived-valve"
                for ev in broken_hit.evidence
            ),
            f"broken archived note leaked into active recall: {broken_hit.evidence}",
        )

        valid_hit = svc.recall(
            "Station seven liters per minute impeller overhaul", limit=5
        )
        _check_recall_response(valid_hit, settings, label="S07 valid note recall")
        _check(
            any(
                ev.memory_id == "mem-pump-flow-rate" and "515" in (ev.text or "")
                for ev in valid_hit.evidence
            ),
            f"valid edit blocked by sibling parse errors: {valid_hit.evidence}",
        )
        _check(
            valid_hit._execution_state.execution == "complete",
            f"recall execution should be complete, got {valid_hit._execution_state.execution!r}",
        )
        _check(
            "markdown_stale" not in valid_hit._execution_state.reason_codes,
            f"recall reason_codes should not include markdown_stale: {valid_hit._execution_state.reason_codes}",
        )
        recall_warnings = [str(w) for w in (valid_hit.warnings or [])]
        _check(
            "Canonical Markdown is newer than the active retrieval generation."
            not in recall_warnings,
            f"recall emitted stale Markdown warning for broken files: {recall_warnings}",
        )
        _check(
            any("Deprecated Valve Spec.md" in w for w in recall_warnings)
            and any("Bad Schema Note.md" in w for w in recall_warnings),
            f"recall warnings must name broken files: {recall_warnings}",
        )
        return f"reported {len(parse_error_paths)} parse errors while indexing valid edit"

    steps.run("sync_after_mixed_outside_edits", create_valid_and_broken_notes_outside_mcp)
    return "broken YAML and schema_version: v2 reported without blocking valid edits"


# ---------------------------------------------------------------------------
# Scenario 8 (Finding 8): Dream --demote-placeholders archives placeholders
# out of active recall; rollback_dream leaves vault clean for next dream + sync.
# ---------------------------------------------------------------------------
def _scenario_08_dream_demote_and_rollback(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Dream lifecycle: demote placeholder, rollback cleanly, then dream + sync again."""
    placeholder_rel = "Notes/Empty Meeting Stub.md"
    placeholder_id = "mem-empty-meeting-stub"

    def seed_placeholder() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": placeholder_rel,
                "markdown": _note_markdown(
                    memory_id=placeholder_id,
                    title="Empty Meeting Stub",
                    body=(
                        "No transcript or durable memory was available for "
                        "stub token qqq-placeholder-774.\n"
                    ),
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")
        before = MemoryService(settings).recall("qqq-placeholder-774", limit=5)
        _check_recall_response(before, settings, label="S08 pre-demotion recall")
        _check(
            any(ev.memory_id == placeholder_id for ev in before.evidence),
            "placeholder should be active before dream demotion",
        )
        return "seeded placeholder note and verified active recall"

    steps.run("seed_placeholder_note", seed_placeholder)

    def run_demote_rollback_and_redream() -> str:
        report1 = run_dream(settings, dry_run=False, apply_demotions=True)
        _check(
            placeholder_rel in report1.stage3_demoted_files,
            f"placeholder not demoted: {report1}",
        )
        demoted_path = settings.memory_root / "Archive" / "Demoted" / placeholder_rel
        _check(demoted_path.is_file(), f"expected demoted copy at {demoted_path}")
        demoted_text = demoted_path.read_text(encoding="utf-8")
        _check(
            "status: archived" in demoted_text,
            "demoted placeholder frontmatter must set status: archived",
        )
        after_demote = MemoryService(settings).recall("qqq-placeholder-774", limit=5)
        _check_recall_response(after_demote, settings, label="S08 post-demotion recall")
        _check(
            not any(ev.memory_id == placeholder_id for ev in after_demote.evidence),
            f"demoted placeholder still appeared in active recall: {after_demote.evidence}",
        )

        rb = rollback_dream(settings, report1.run_id)
        _check(rb.get("ok") is True, f"rollback_dream failed: {rb}")
        restored_path = settings.memory_root / placeholder_rel
        _check(
            restored_path.is_file(),
            "rollback did not restore original placeholder note",
        )
        _check(
            not demoted_path.exists(),
            f"rollback left demoted copy behind at {demoted_path}",
        )
        restored_text = restored_path.read_text(encoding="utf-8")
        _check(
            "status: active" in restored_text and "qqq-placeholder-774" in restored_text,
            "rollback did not restore original active placeholder content on disk",
        )
        run_dir = settings.state_dir / "dream-runs" / report1.run_id
        _check(run_dir.is_dir(), "dream run backup directory missing")
        rolled_back_dir = run_dir / "rolled-back"
        _check(
            rolled_back_dir.is_dir(),
            "rolled-back files must be preserved under state_dir/dream-runs/<run_id>/rolled-back",
        )

        report2 = run_dream(settings, dry_run=False, apply_demotions=True)
        _check(
            report2.stage5_applied is True and report2.ok and not report2.errors,
            f"second dream run failed after rollback: {report2}",
        )
        sync_after = MemoryService(settings).sync()
        _check(sync_after.ok, f"sync after second dream failed: {sync_after.errors}")
        return f"demoted, rolled back ({report1.run_id}), and re-dreamed ({report2.run_id})"

    steps.run("demote_rollback_and_reapply", run_demote_rollback_and_redream)
    return "dream demotion archived placeholder and rollback stayed clean for re-run"


# ---------------------------------------------------------------------------
# Scenario 9 (Finding 9): needs-review notes appear in default memory_recall
# with 'needs review' reason.
# ---------------------------------------------------------------------------
def _scenario_09_needs_review_default_recall(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Greenhouse climate: conflicting needs-review note surfaces in default recall."""
    note_id = "mem-irrigation-salinity-conflict"

    def save_and_recall_needs_review() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": "Operations/Irrigation Salinity Conflict.md",
                "markdown": _note_markdown(
                    memory_id=note_id,
                    title="Irrigation Salinity Conflict",
                    status="needs-review",
                    body=(
                        "Two agronomy memos disagree on whether tomato block salinity "
                        "ceiling is 2.4 mS/cm or 2.8 mS/cm during fruiting week.\n"
                    ),
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")

        recalled = _call_mcp_tool(
            create_server(settings),
            "memory_recall",
            {"query": "tomato block salinity ceiling fruiting week", "limit": 5},
        )
        _check_recall_response(recalled, settings, label="S09 needs-review recall")
        items = recalled.get("evidence") or []
        reasons = _reasons_for_memory(items, note_id)
        _check(
            any(item.get("memory_id") == note_id for item in items),
            f"needs-review note hidden from default recall: {items}",
        )
        _check(
            any("needs review" in r.casefold() for r in reasons),
            f"needs-review note missing 'needs review' reason: {reasons}",
        )
        return f"surfaced in default recall with reasons={reasons}"

    steps.run("save_and_recall_needs_review", save_and_recall_needs_review)
    return "needs-review note visible in default recall with 'needs review' reason"


# ---------------------------------------------------------------------------
# Scenario 10 (Finding 10): MCP tool surface hygiene (compact outputSchema,
# no dead params, reason recorded in feedback.jsonl, accurate memory_upsert
# error text, valid code path & URL accepted as evidence_uri).
# ---------------------------------------------------------------------------
def _scenario_10_mcp_tool_surface_hygiene(
    settings: Settings, steps: _StepRecorder
) -> str:
    """MCP contract: compact output schemas, clean params, recorded reason, valid evidence URIs."""

    def check_tool_schemas() -> str:
        srv = create_server(settings)
        tools = _list_mcp_tools(srv)
        by_name = {tool["name"]: tool for tool in tools}
        output_schema_bytes = sum(
            len(json.dumps(tool["outputSchema"], separators=(",", ":")).encode("utf-8"))
            for tool in tools
            if tool.get("outputSchema") is not None
        )
        _check(
            output_schema_bytes < MAX_TOOL_OUTPUT_SCHEMA_BYTES,
            f"tools/list outputSchema too large: {output_schema_bytes} bytes "
            f"(limit {MAX_TOOL_OUTPUT_SCHEMA_BYTES})",
        )

        fb_props = set(
            (by_name["memory_feedback"].get("inputSchema") or {})
            .get("properties", {})
            .keys()
        )
        dead_params = {"actor", "query", "superseded_by"} & fb_props
        _check(
            not dead_params,
            f"dead parameters still exposed on memory_feedback: {sorted(dead_params)}",
        )
        return f"outputSchema total={output_schema_bytes} bytes; dead params absent"

    steps.run("inspect_tools_list", check_tool_schemas)

    def check_feedback_reason_and_evidence_uris() -> str:
        srv = create_server(settings)
        note_id = "mem-cache-eviction-policy"
        note_path = "Services/Cache Eviction Policy.md"
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": note_path,
                "markdown": _note_markdown(
                    memory_id=note_id,
                    title="Cache Eviction Policy",
                    body=(
                        "## TTL Window\n\n"
                        "Edge cache entries expire after 90 seconds under normal load.\n"
                    ),
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")

        reason_text = "Verified against cache config during studio load test."
        code_evidence_uri = "src/mem-cache/config.py:12"
        url_evidence_uri = "https://example.com/mem-cache/pr/7"
        _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": note_id,
                "signal": "validated",
                "reason": reason_text,
                "evidence_uri": code_evidence_uri,
                "session_id": "sess-tool-1",
            },
        )
        _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": note_id,
                "signal": "validated",
                "reason": "Confirmed in pull request review.",
                "evidence_uri": url_evidence_uri,
                "session_id": "sess-tool-2",
            },
        )
        journal = feedback_jsonl_path(settings)
        _check(journal.is_file(), "feedback.jsonl missing")
        records = [
            json.loads(line)
            for line in journal.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        _check(
            any(
                rec.get("reason") == reason_text
                and rec.get("evidence") == code_evidence_uri
                and rec.get("target_id") == note_id
                for rec in records
            ),
            f"code evidence_uri feedback not recorded in feedback.jsonl: {records}",
        )
        _check(
            any(
                rec.get("evidence") == url_evidence_uri
                and rec.get("target_id") == note_id
                and rec.get("outcome") == "validated"
                for rec in records
            ),
            f"URL evidence_uri {url_evidence_uri!r} not persisted in feedback.jsonl: {records}",
        )

        error_msg = ""
        upsert_exc: BaseException | None = None
        try:
            _call_mcp_tool(
                srv,
                "memory_upsert",
                {
                    "path": note_path,
                    "title": "Cache Eviction Policy",
                    "body": "Edge cache entries expire after 120 seconds.",
                    "slice_id": f"{note_id}#ttl-window",
                    "expected_sha256": "0" * 64,
                },
            )
        except Exception as exc:
            upsert_exc = exc
            error_msg = str(exc)
        _check(
            upsert_exc is not None
            and _is_validation_error(upsert_exc, ("expected_sha256", "sha256", "match", "conflict")),
            f"expected memory_upsert stale expected_sha256 validation/conflict error, got {upsert_exc!r}",
        )
        for forbidden in ("current_slice_content", "mode=append"):
            _check(
                forbidden not in error_msg,
                f"memory_upsert error mentions nonexistent parameter {forbidden!r}: {error_msg}",
            )
        return "reason logged, code/URL evidence_uri accepted, upsert error text clean"

    steps.run("verify_feedback_and_upsert_error", check_feedback_reason_and_evidence_uris)
    return "MCP tool schemas, parameters, feedback logging, and error messages verified"


# ---------------------------------------------------------------------------
# Scenario 11 (Finding 11): Feedback mix-ups: editing contradicted note clears
# rollups/briefing/dream; pre-sync validation hashes disk content; rewriting
# validated note + one 'used' does not promote unverified v2 to MEMORY.md;
# dream does not double-prefix slice IDs.
# ---------------------------------------------------------------------------
def _scenario_11_feedback_mixups(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Audio mastering + rail: contradiction clear across briefing/dream, disk hash, no double prefix."""
    slice_note_id = "mem-mastering-lufs-target"
    slice_note_path = "Audio/Mastering LUFS Target.md"
    promo_note_id = "mem-rail-brake-pressure"
    promo_note_path = "Rail/Brake Line Pressure.md"

    def test_slice_contradiction_dream_prefix_and_clear() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": slice_note_path,
                "markdown": _note_markdown(
                    memory_id=slice_note_id,
                    title="Mastering LUFS Target",
                    body=(
                        "## Broadcast Loudness\n\n"
                        "Deliver broadcast masters at -16 LUFS integrated.\n"
                    ),
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")

        slice_id = f"{slice_note_id}#broadcast-loudness"
        _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": slice_note_id,
                "slice_id": slice_id,
                "signal": "contradicted",
                "reason": "Broadcast spec requires -24 LUFS.",
                "evidence_uri": "src/audio/loudness_spec.py:19",
                "session_id": "sess-lufs-1",
            },
        )

        dry_before = run_dream(settings, dry_run=True)
        bad_double = f"{slice_note_id}#{slice_id}"
        _check(
            bad_double not in dry_before.stage1_contradicted_targets,
            f"dream double-prefixed slice ID: {dry_before.stage1_contradicted_targets}",
        )
        _check(
            slice_id in dry_before.stage1_contradicted_targets,
            f"expected {slice_id} in dream contradicted targets: {dry_before.stage1_contradicted_targets}",
        )

        # Edit contradicted note and validate BEFORE sync -> must hash disk content!
        current = _call_mcp_tool(srv, "memory_read", {"identity": slice_note_id})
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": slice_note_path,
                "expected_sha256": current["doc_sha256"],
                "markdown": _note_markdown(
                    memory_id=slice_note_id,
                    title="Mastering LUFS Target",
                    body=(
                        "## Broadcast Loudness\n\n"
                        "Deliver broadcast masters at -24 LUFS integrated per EBU R128.\n"
                    ),
                    updated="2026-10-16",
                ),
            },
        )
        _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": slice_note_id,
                "slice_id": slice_id,
                "signal": "validated",
                "reason": "Measured -24 LUFS on export bus.",
                "evidence_uri": "src/audio/loudness_spec.py:21",
                "session_id": "sess-lufs-2",
            },
        )

        _check(MemoryService(settings).sync().ok, "sync after edit failed")
        dry_after = run_dream(settings, dry_run=True)
        _check(
            slice_id not in dry_after.stage1_contradicted_targets
            and slice_note_id not in dry_after.stage1_contradicted_targets,
            f"edited note still listed as contradicted in dream: {dry_after.stage1_contradicted_targets}",
        )
        briefing_res = read_briefing(settings)
        _check(
            "contradicted" not in str(briefing_res.get("content") or "").casefold()
            or slice_note_id not in str(briefing_res.get("content") or ""),
            f"briefing still flags edited note as contradicted: {briefing_res}",
        )
        return "dream avoided double-prefix; pre-sync edit + validate cleared dream and briefing"

    steps.run(
        "slice_contradiction_dream_and_presync_hash",
        test_slice_contradiction_dream_prefix_and_clear,
    )

    def test_rewrite_blocks_unverified_promotion() -> str:
        srv = create_server(settings)
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": promo_note_path,
                "markdown": _note_markdown(
                    memory_id=promo_note_id,
                    title="Brake Line Pressure",
                    body="Main reservoir holds 90 PSI before departure check.\n",
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync failed")

        base_time = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
        for idx in range(1, 4):
            record_feedback(
                settings,
                target_id=promo_note_id,
                outcome="validated",
                reason=f"Confirmed gauge reading on run {idx}.",
                evidence=f"src/rail/brake_check.py:{10 + idx}",
                session_id=f"sess-brake-v1-{idx}",
                now=base_time + timedelta(days=idx * 2),
            )
        gen_v1 = generate_global_memory_index(settings, write=True)
        _check(
            "Brake Line Pressure" in str(gen_v1.get("content") or ""),
            "expected validated v1 note to appear in MEMORY.md",
        )

        # Rewrite note to unverified v2 text and record only ONE 'used' event.
        cur = _call_mcp_tool(srv, "memory_read", {"identity": promo_note_id})
        unverified_marker = "UNVERIFIED-BRAKE-V2-DRAFT-135PSI"
        _call_mcp_tool(
            srv,
            "memory_upsert",
            {
                "path": promo_note_path,
                "expected_sha256": cur["doc_sha256"],
                "markdown": _note_markdown(
                    memory_id=promo_note_id,
                    title="Brake Line Pressure",
                    body=f"{unverified_marker} experimental pressure setting.\n",
                    updated="2026-10-17",
                ),
            },
        )
        _check(MemoryService(settings).sync().ok, "sync after v2 rewrite failed")
        _call_mcp_tool(
            srv,
            "memory_feedback",
            {
                "memory_id": promo_note_id,
                "signal": "used",
                "session_id": "sess-brake-v2-used",
            },
        )

        gen_v2 = generate_global_memory_index(settings, write=True)
        brief_via_mcp = _call_mcp_tool(create_server(settings), "memory_briefing", {})
        combined_text = (
            str(gen_v2.get("content") or "")
            + "\n"
            + str(brief_via_mcp.get("content") or "")
        )
        _check(
            unverified_marker not in combined_text,
            f"unverified v2 text was promoted into MEMORY.md after one 'used': {combined_text}",
        )
        return "rewritten v2 note blocked from MEMORY.md promotion after single used event"

    steps.run("rewrite_blocks_unverified_promotion", test_rewrite_blocks_unverified_promotion)
    return "feedback hash, dream slice ID, contradiction clear, and promotion guard verified"


# ---------------------------------------------------------------------------
# Scenario 12 (Finding 12): Chat ingest accepts benign URLs, prose, and real
# secrets as received; recall masks secret-like values by default and reveals
# them when include_secrets=True.
# ---------------------------------------------------------------------------
def _scenario_12_chat_ingest_secret_boundaries(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Chat + meeting ingest stores secrets raw; recall masks them by default."""

    def ingest_benign_urls_and_prose() -> str:
        events = [
            _artifact_event(
                entity="conversation",
                external_id="conv-architecture-docs",
                title="Architecture Review Chat",
                text="HTTP status codes and login UX review",
                occurred_at="2026-10-14T13:00:00Z",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-benign-url-1",
                parent=("conversation", "conv-architecture-docs"),
                author_name="Priya Nair",
                text=(
                    "Check https://docs.example.test/status?code=200 and "
                    "https://wiki.example.test/guide?key=architecture before Friday."
                ),
                occurred_at="2026-10-14T13:02:00Z",
            ),
            _artifact_event(
                entity="message",
                external_id="msg-benign-prose-2",
                parent=("conversation", "conv-architecture-docs"),
                author_name="Priya Nair",
                text=(
                    "password: must be at least fourteen characters with a passphrase hint.\n"
                    "token: expired"
                ),
                occurred_at="2026-10-14T13:04:00Z",
            ),
            _artifact_event(
                entity="meeting",
                external_id="meet-arch-1",
                parent=("conversation", "conv-architecture-docs"),
                title="Weekly Architecture Sync",
                text="Reviewed status codes and session rotation terminology.",
                occurred_at="2026-10-14T14:00:00Z",
            ),
        ]
        receipt = _ingest_events(
            settings, batch_id="benign-prose-urls-batch", events=events
        )
        _check(
            receipt.accepted == 4,
            f"benign URLs/prose were rejected: {receipt}",
        )
        _check(MemoryService(settings).sync().ok, "sync after benign chat failed")
        return "ingested benign ?code=200, ?key=architecture, and password:/token: prose"

    steps.run("ingest_benign_urls_and_prose", ingest_benign_urls_and_prose)

    def ingest_and_mask_real_secrets() -> str:
        synthetic_bearer = (
            "eyJ"
            + "hbGciOiJSUzI1NiJ9."
            + "Q7x9LmN2pK4vR8tY6wZ1bC3dF5gH0jM"
            + ".sig9876543210abcdef"
        )
        synthetic_api_key = (
            "sk-"
            + "proj-"
            + "9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b"
        )
        synthetic_password = "vault" + "Pass9988!x"
        synthetic_sig = "AbCdEfGhIjKlMnOpQrStUvWxYz" + "0123456789"
        secret_samples = [
            (
                "bearer-header",
                "Mercury gateway bearer token",
                f"Mercury gateway header Authorization: Bearer {synthetic_bearer}",
                synthetic_bearer,
            ),
            (
                "api-key",
                "Neptune billing api key",
                f"Neptune billing api_key={synthetic_api_key}",
                synthetic_api_key,
            ),
            (
                "password",
                "Saturn staging password",
                f"Saturn staging password={synthetic_password}",
                synthetic_password,
            ),
            (
                "signed-url",
                "Pluto archive signed download link",
                f"Pluto archive link https://storage.example.invalid/blob?sv=2024&sig={synthetic_sig}",
                synthetic_sig,
            ),
        ]
        for label, query, body, needle in secret_samples:
            events = [
                _artifact_event(
                    entity="conversation",
                    external_id=f"conv-secret-{label}",
                    title=f"Secret Intake Probe {label}",
                    text="Probe conversation",
                    occurred_at="2026-10-14T15:00:00Z",
                ),
                _artifact_event(
                    entity="message",
                    external_id=f"msg-secret-{label}",
                    parent=("conversation", f"conv-secret-{label}"),
                    author_name="Priya Nair",
                    text=body,
                    occurred_at="2026-10-14T15:01:00Z",
                ),
            ]
            raw = _encode_artifact_batch(
                batch_id=f"secret-intake-{label}", events=events
            )
            batch = read_artifact_batch(BytesIO(raw))
            receipt = ingest_artifact_batch(settings, batch)
            _check(
                receipt.accepted == len(events),
                f"secret sample {label!r} was not accepted at ingest: {receipt}",
            )
            with closing(sqlite3.connect(settings.artifact_db)) as conn:
                row = conn.execute(
                    "SELECT text_content, payload_json FROM artifacts WHERE external_id = ?",
                    (f"msg-secret-{label}",),
                ).fetchone()
            _check(
                row is not None and row[0] == body and needle in str(row[1]),
                f"secret sample {label!r} was not stored raw in SQLite artifacts",
            )

        _check(MemoryService(settings).sync().ok, "sync after secret ingest failed")
        service = MemoryService(settings)

        for label, query, body, needle in secret_samples:
            masked = service.recall(query, limit=5)
            _check_recall_response(masked, settings, label=f"S12 masked recall {label}")
            _check(
                bool(masked.evidence),
                f"default recall did not find ingested secret sample {label!r}",
            )
            masked_json = masked.model_dump_json()
            _check(
                needle not in masked_json,
                f"default recall leaked unmasked secret for {label!r}",
            )
            _check(
                "[REDACTED_" in masked_json,
                f"default recall did not include [REDACTED_ marker for {label!r}",
            )
            _check(
                any("include_secrets" in warning for warning in masked.warnings),
                f"default recall missing masking warning for {label!r}: {masked.warnings}",
            )

            unmasked = service.recall(query, limit=5, include_secrets=True)
            _check_recall_response(unmasked, settings, label=f"S12 unmasked recall {label}")
            unmasked_blob = "\n".join(item.text for item in unmasked.evidence)
            _check(
                needle in unmasked_blob,
                f"include_secrets=True did not return raw secret for {label!r}",
            )
        return "ingested raw secrets, masked default recall, and revealed with include_secrets=True"

    steps.run("ingest_and_mask_real_secrets", ingest_and_mask_real_secrets)
    return "benign URLs, prose, and secrets stored raw; default recall masks secrets"


# ---------------------------------------------------------------------------
# Scenario 13 (Finding 13): Torn trailing line in sync-jobs.jsonl does not
# block sync_job_status / enqueue_sync, and enqueue_sync leaves no
# sync-job-*.json envelope files behind.
# ---------------------------------------------------------------------------
def _scenario_13_sync_journal_resilience(
    settings: Settings, steps: _StepRecorder
) -> str:
    """Sync worker journal: torn trailing line tolerated; zero sync-job-*.json files left."""

    def test_torn_journal_and_no_envelopes() -> str:
        journal = settings.state_dir / "sync-jobs.jsonl"
        now_iso = datetime.now(timezone.utc).isoformat()
        valid_record = {
            "schema": "ai-memory/sync-job@1",
            "job": {
                "job_id": "1" * 32,
                "state": "completed",
                "stage": "done",
                "queued_at": now_iso,
                "started_at": now_iso,
                "finished_at": now_iso,
                "deadline_at": now_iso,
                "coalesced": False,
                "pending_refresh": False,
                "result": None,
                "error": None,
            },
            "queued_epoch": time.time() - 10.0,
            "deadline_epoch": time.time() + 60.0,
            "pid": 0,
        }
        torn_bytes = (
            json.dumps(valid_record, separators=(",", ":"))
            + '\n{"schema":"ai-memory/sync-job@1","job":{"job_id":"2222'
        ).encode("utf-8")
        journal.write_bytes(torn_bytes)

        status = sync_job_status(settings)
        _check(
            status is not None and status.job_id == "1" * 32,
            f"sync_job_status failed on torn trailing line: {status}",
        )

        enqueued = enqueue_sync(settings)
        _check(
            bool(enqueued.job_id),
            f"enqueue_sync failed after torn journal: {enqueued}",
        )
        deadline = time.monotonic() + 10.0
        final_job = None
        while time.monotonic() < deadline:
            cur = sync_job_status(settings, enqueued.job_id)
            if cur is not None and cur.state in ("completed", "failed"):
                final_job = cur
                break
            time.sleep(0.1)
        _check(
            final_job is not None and final_job.state == "completed",
            f"enqueued sync job did not complete cleanly: {final_job}",
        )
        _check(
            final_job.result is not None and final_job.result.ok is True,
            f"enqueued sync job result was not ok: {final_job}",
        )

        envelope_files = sorted(settings.state_dir.glob("sync-job-*.json"))
        _check(
            len(envelope_files) == 0,
            f"enqueue_sync left envelope files behind: {[p.name for p in envelope_files]}",
        )
        return (
            f"recovered status {status.job_id[:8]} and enqueued "
            f"{enqueued.job_id[:8]} with 0 envelope files"
        )

    steps.run("torn_journal_and_enqueue", test_torn_journal_and_no_envelopes)
    return "torn trailing sync-jobs.jsonl tolerated and zero envelope files created"


def _scenario_14_usage_lifecycle_60(
    settings: Settings,
    steps: _StepRecorder,
    *,
    ttf_timeout_seconds: float | None = None,
) -> str:
    """Three-session agent lifecycle across 60 synthetic facts with updates and latency tracking."""
    kwargs: dict[str, Any] = {}
    if ttf_timeout_seconds is not None:
        kwargs["ttf_timeout_seconds"] = ttf_timeout_seconds
    summary, usage_metrics = run_usage_lifecycle_scenario(settings, steps, **kwargs)
    steps.metrics = usage_metrics
    return summary


SCENARIOS: tuple[tuple[str, str, Callable[[Settings, _StepRecorder], str]], ...] = (
    ("S01_contradiction_visibility", "Contradiction visibility & no sidecar superseded", _scenario_01_contradiction_visibility),
    ("S02_whole_word_quoted_phrase", "Whole-word phrase_in & quoted-only pinning", _scenario_02_whole_word_and_quoted_phrase),
    ("S03_chat_redaction_scrub", "Chat redaction scrubs active artifact segments", _scenario_03_chat_redaction_scrubs_segments),
    ("S04_no_relationship_hijack", "Troubleshooting queries avoid relationship shortcut", _scenario_04_no_relationship_shortcut_hijack),
    ("S05_identifier_note_and_chat", "Single-note identifier also returns matching chat", _scenario_05_identifier_returns_note_and_chat),
    ("S06_memory_remember_edges", "memory_remember project routing, supersede & idempotency", _scenario_06_memory_remember_edge_cases),
    ("S07_frontmatter_isolation", "Broken YAML & schema_version: v2 error isolation", _scenario_07_frontmatter_error_isolation),
    ("S08_dream_demote_rollback", "Dream placeholder demotion & clean rollback", _scenario_08_dream_demote_and_rollback),
    ("S09_needs_review_recall", "needs-review notes visible in default recall", _scenario_09_needs_review_default_recall),
    ("S10_mcp_tool_surface", "MCP tool surface compactness, params & error text", _scenario_10_mcp_tool_surface_hygiene),
    ("S11_feedback_mixups", "Feedback disk hash, dream prefix & promotion guard", _scenario_11_feedback_mixups),
    ("S12_chat_ingest_secrets", "Chat ingest stores secrets raw & recall masks by default", _scenario_12_chat_ingest_secret_boundaries),
    ("S13_sync_journal_resilience", "Sync journal torn-line recovery & zero envelopes", _scenario_13_sync_journal_resilience),
    ("S14_usage_lifecycle_60", "60-fact 3-session agent usage lifecycle & latency", _scenario_14_usage_lifecycle_60),
)


def run_e2e_benchmark(
    *,
    embedding_provider: str = SHIPPING_PROVIDER,
    reranker: str = SHIPPING_RERANKER,
    model_host: str = "off",
    allow_cpu: bool = False,
    ttf_timeout_seconds: float | None = None,
    scenarios: tuple[tuple[str, str, Callable[[Settings, _StepRecorder], str]], ...] | None = None,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Run all end-to-end agent lifecycle scenarios and return a structured report."""
    active_scenarios = SCENARIOS if scenarios is None else scenarios
    started_all = time.perf_counter()
    results: list[ScenarioResult] = []
    total_recall_events = 0
    total_retrieval_failed = 0
    total_reranker_scored = 0
    total_reranker_failures = 0
    reranker_failure_details: list[str] = []
    total_semantic_checked = 0
    total_semantic_with_hits = 0
    total_semantic_candidates = 0
    observed_providers: set[str] = set()
    observed_rerankers: set[str] = set()
    release_mode = reranker != "none"
    execution_proof_errors: list[str] = []
    probe_ran = False
    previous_sources = os.environ.get("AI_MEMORY_RETRIEVAL_SOURCES")
    previous_allow_cpu = os.environ.get("AI_MEMORY_ALLOW_CPU")
    os.environ["AI_MEMORY_RETRIEVAL_SOURCES"] = "{}"
    if allow_cpu:
        os.environ["AI_MEMORY_ALLOW_CPU"] = "1"
    try:
        ctx = (
            tempfile.TemporaryDirectory(prefix="ai-memory-e2e-")
            if workdir is None
            else None
        )
        root = Path(ctx.name) if ctx is not None else workdir
        assert root is not None
        root.mkdir(parents=True, exist_ok=True)
        try:
            for scenario_id, title, fn in active_scenarios:
                scenario_dir = root / scenario_id
                settings = _make_settings(
                    scenario_dir,
                    embedding_provider=embedding_provider,
                    reranker=reranker,
                    model_host=model_host,
                )
                recorder = _StepRecorder()
                started = time.perf_counter()
                try:
                    if (
                        ttf_timeout_seconds is not None
                        and fn is _scenario_14_usage_lifecycle_60
                    ):
                        summary = _scenario_14_usage_lifecycle_60(
                            settings,
                            recorder,
                            ttf_timeout_seconds=ttf_timeout_seconds,
                        )
                    else:
                        summary = fn(settings, recorder)
                    telemetry = _inspect_retrieval_telemetry(settings)
                    total_recall_events += telemetry["recall_events"]
                    total_retrieval_failed += telemetry["retrieval_failed_events"]
                    total_reranker_scored += telemetry["reranker_scored_queries"]
                    total_reranker_failures += telemetry["reranker_failures"]
                    reranker_failure_details.extend(telemetry["reranker_failure_details"])
                    total_semantic_checked += telemetry["semantic_queries_checked"]
                    total_semantic_with_hits += telemetry["semantic_queries_with_hits"]
                    total_semantic_candidates += telemetry["semantic_candidates_total"]
                    observed_providers.update(telemetry["actual_providers"])
                    observed_rerankers.update(telemetry["actual_rerankers"])
                    if release_mode and telemetry["reranker_failures"] > 0:
                        raise _AssertionFailure(
                            f"release mode ({reranker}) recorded {telemetry['reranker_failures']} "
                            f"reranker failure(s): {telemetry['reranker_failure_details']}"
                        )
                    if telemetry["retrieval_failed_events"] > 0:
                        raise _AssertionFailure(
                            f"scenario recorded {telemetry['retrieval_failed_events']} retrieval_failed event(s)"
                        )
                    if not observed_providers:
                        try:
                            st = MemoryService(settings).status(include_quality=False)
                            if st.index.embedding_provider:
                                observed_providers.add(str(st.index.embedding_provider))
                        except Exception:
                            pass
                    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    results.append(
                        ScenarioResult(
                            scenario_id=scenario_id,
                            title=title,
                            passed=True,
                            latency_ms=elapsed_ms,
                            detail=summary,
                            steps=recorder.steps,
                            metrics=recorder.metrics,
                            rates_missing_from_step=recorder.rates_missing_from_step,
                            recall_events=int(telemetry["recall_events"]),
                        )
                    )
                except Exception as exc:
                    telemetry = _inspect_retrieval_telemetry(settings)
                    total_recall_events += telemetry["recall_events"]
                    total_retrieval_failed += telemetry["retrieval_failed_events"]
                    total_reranker_scored += telemetry["reranker_scored_queries"]
                    total_reranker_failures += telemetry["reranker_failures"]
                    reranker_failure_details.extend(telemetry["reranker_failure_details"])
                    total_semantic_checked += telemetry["semantic_queries_checked"]
                    total_semantic_with_hits += telemetry["semantic_queries_with_hits"]
                    total_semantic_candidates += telemetry["semantic_candidates_total"]
                    observed_providers.update(telemetry["actual_providers"])
                    observed_rerankers.update(telemetry["actual_rerankers"])
                    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    results.append(
                        ScenarioResult(
                            scenario_id=scenario_id,
                            title=title,
                            passed=False,
                            latency_ms=elapsed_ms,
                            detail=f"{type(exc).__name__}: {exc}",
                            steps=recorder.steps,
                            metrics=recorder.metrics,
                            rates_missing_from_step=recorder.rates_missing_from_step,
                            recall_events=int(telemetry["recall_events"]),
                        )
                    )
            if release_mode and total_reranker_scored == 0:
                probe_ran = True
                probe_settings = _make_settings(
                    root / "_release_reranker_probe_cfg",
                    embedding_provider=embedding_provider,
                    reranker=reranker,
                    model_host=model_host,
                )
                try:
                    probe_telemetry = _verify_release_reranker_probe(root, probe_settings)
                    total_recall_events += probe_telemetry["recall_events"]
                    total_retrieval_failed += probe_telemetry["retrieval_failed_events"]
                    total_reranker_scored += probe_telemetry["reranker_scored_queries"]
                    total_reranker_failures += probe_telemetry["reranker_failures"]
                    reranker_failure_details.extend(probe_telemetry["reranker_failure_details"])
                    total_semantic_checked += probe_telemetry["semantic_queries_checked"]
                    total_semantic_with_hits += probe_telemetry["semantic_queries_with_hits"]
                    total_semantic_candidates += probe_telemetry["semantic_candidates_total"]
                    observed_providers.update(probe_telemetry["actual_providers"])
                    observed_rerankers.update(probe_telemetry["actual_rerankers"])
                except Exception as exc:
                    total_reranker_failures += 1
                    reranker_failure_details.append(f"probe:{type(exc).__name__}:{exc}")
                    execution_proof_errors.append(
                        f"release reranker verification probe failed: {exc}"
                    )
            if release_mode and total_reranker_failures > 0:
                execution_proof_errors.append(
                    f"release mode ({reranker}) had {total_reranker_failures} reranker failure(s)"
                )
            if release_mode and total_reranker_scored == 0:
                execution_proof_errors.append(
                    f"release mode ({reranker}) scored 0 queries with second-stage reranker"
                )
            if release_mode and (
                total_semantic_checked == 0 or total_semantic_with_hits == 0
            ):
                execution_proof_errors.append(
                    f"release mode ({embedding_provider}) returned 0 semantic candidates "
                    f"across {total_semantic_checked} ranked recall query/queries"
                )
        finally:
            if ctx is not None:
                ctx.cleanup()
    finally:
        if previous_sources is None:
            os.environ.pop("AI_MEMORY_RETRIEVAL_SOURCES", None)
        else:
            os.environ["AI_MEMORY_RETRIEVAL_SOURCES"] = previous_sources
        if allow_cpu:
            if previous_allow_cpu is None:
                os.environ.pop("AI_MEMORY_ALLOW_CPU", None)
            else:
                os.environ["AI_MEMORY_ALLOW_CPU"] = previous_allow_cpu

    total_ms = round((time.perf_counter() - started_all) * 1000.0, 3)
    passed_count = sum(1 for r in results if r.passed)
    failed_ids = [r.scenario_id for r in results if not r.passed]
    usage_metrics = next(
        (r.metrics for r in results if r.scenario_id == "S14_usage_lifecycle_60" and r.metrics),
        None,
    )
    usage_rates_missing_from_step = next(
        (
            r.rates_missing_from_step
            for r in results
            if r.scenario_id == "S14_usage_lifecycle_60"
            and r.rates_missing_from_step is not None
        ),
        None,
    )
    actual_provider = (
        sorted(observed_providers)[0]
        if len(observed_providers) == 1
        else (",".join(sorted(observed_providers)) if observed_providers else embedding_provider)
    )
    actual_reranker = (
        sorted(observed_rerankers)[0]
        if len(observed_rerankers) == 1
        else (
            ",".join(sorted(observed_rerankers))
            if observed_rerankers
            else ("none" if not release_mode else f"{reranker} (unverified)")
        )
    )
    execution_proof: dict[str, Any] = {
        "release_mode": release_mode,
        "actual_provider": actual_provider,
        "actual_reranker": actual_reranker,
        "recall_events": total_recall_events,
        "retrieval_failed_events": total_retrieval_failed,
        "reranker_scored_queries": total_reranker_scored,
        "reranker_failures": total_reranker_failures,
        "reranker_failure_details": reranker_failure_details[:20],
        "semantic_queries_checked": total_semantic_checked,
        "semantic_queries_with_hits": total_semantic_with_hits,
        "semantic_candidates_total": total_semantic_candidates,
        "probe_ran": probe_ran,
        "errors": execution_proof_errors,
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "e2e_benchmark",
        "benchmark_version": f"v{BENCHMARK_VERSION}-s{len(active_scenarios)}",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "embedding_provider": embedding_provider,
            "reranker": reranker,
            "model_host": model_host,
            "allow_cpu": allow_cpu,
            "actual_provider": actual_provider,
            "actual_reranker": actual_reranker,
            "reranker_scored_queries": total_reranker_scored,
            "reranker_failures": total_reranker_failures,
        },
        "execution_proof": execution_proof,
        "summary": {
            "passed": len(failed_ids) == 0 and len(execution_proof_errors) == 0,
            "scenarios_total": len(results),
            "scenarios_passed": passed_count,
            "scenarios_failed": len(failed_ids),
            "failed_scenarios": failed_ids,
            "total_latency_ms": total_ms,
        },
        "scenarios": [asdict(r) for r in results],
    }
    if usage_metrics is not None:
        report["usage_metrics"] = usage_metrics
    elif usage_rates_missing_from_step is not None:
        report["usage_rates_missing_from_step"] = usage_rates_missing_from_step
    return report


def render_summary_table(report: dict[str, Any]) -> str:
    """Format a compact summary table for terminal output."""
    cfg = report["config"]
    summary = report["summary"]
    lines = [
        (
            f"AI Memory E2E Benchmark | provider={cfg['embedding_provider']} "
            f"reranker={cfg['reranker']} model_host={cfg['model_host']}"
        ),
        f"{'SCENARIO':<30} {'STATUS':<6} {'MS':>9}  DETAIL",
        "-" * 96,
    ]
    for item in report["scenarios"]:
        status = "PASS" if item["passed"] else "FAIL"
        detail = str(item["detail"]).replace("\n", " ")
        if len(detail) > 64:
            detail = detail[:61] + "..."
        lines.append(
            f"{item['scenario_id']:<30} {status:<6} {item['latency_ms']:>9.1f}  {detail}"
        )
    lines.append("-" * 96)
    usage = report.get("usage_metrics")
    if isinstance(usage, dict):
        filler_total = int(usage.get("filler_notes_total", 0))
        facts_total = int(usage.get("facts_total", 60))
        facts_updated = int(usage.get("facts_updated", 28))
        lines.append(
            f"Usage Lifecycle Metrics ({facts_total} facts, {facts_updated} updated, "
            f"{filler_total} filler notes): "
            f"current_first={usage.get('current_first_rate', 0.0):.3f} "
            f"current_top5={usage.get('current_top5_rate', 0.0):.3f} "
            f"note_stale_before_current={usage.get('stale_before_current_rate', 0.0):.3f} "
            f"note_stale_unmarked={usage.get('stale_unmarked_rate', 0.0):.3f}"
        )
        lines.append(
            "Chat Updates: "
            f"found_top5={usage.get('chat_update_found_rate', 0.0):.3f} "
            f"first={usage.get('chat_update_first_rate', 0.0):.3f} "
            f"old_note_first_unmarked={usage.get('chat_update_old_note_first_unmarked_rate', 0.0):.3f}"
        )
        ttf = usage.get("time_to_findable_ms")
        if isinstance(ttf, dict):
            lines.append(
                "Time To Findable: "
                f"count={int(ttf.get('count', 0))} "
                f"p50={float(ttf.get('p50', 0.0)):.1f}ms "
                f"p95={float(ttf.get('p95', 0.0)):.1f}ms "
                f"<=5s={float(ttf.get('found_within_5s_rate', 0.0)):.3f} "
                f"<=30s={float(ttf.get('found_within_30s_rate', 0.0)):.3f}"
            )
        by_qtype = usage.get("by_question_type")
        if isinstance(by_qtype, dict):
            lines.append(
                f"{'QTYPE':<14} {'COUNT':>6} {'FIRST':>8} {'TOP5':>8} "
                f"{'STALE_BEF':>10} {'STALE_UNM':>10}"
            )
            for qtype in ("direct", "reworded", "lookalike", "chat_update"):
                stats = by_qtype.get(qtype)
                if isinstance(stats, dict):
                    lines.append(
                        f"{qtype:<14} {int(stats.get('count', 0)):>6} "
                        f"{float(stats.get('current_first_rate', 0.0)):>8.3f} "
                        f"{float(stats.get('current_top5_rate', 0.0)):>8.3f} "
                        f"{float(stats.get('stale_before_current_rate', 0.0)):>10.3f} "
                        f"{float(stats.get('stale_unmarked_rate', 0.0)):>10.3f}"
                    )
        latency = usage.get("latency_ms")
        if isinstance(latency, dict):
            lines.append(f"{'OP':<12} {'COUNT':>6} {'P50_MS':>10} {'P95_MS':>10}")
            for op in ("remember", "recall", "read", "feedback", "sync"):
                stats = latency.get(op)
                if isinstance(stats, dict):
                    lines.append(
                        f"{op:<12} {int(stats.get('count', 0)):>6} "
                        f"{float(stats.get('p50', 0.0)):>10.1f} {float(stats.get('p95', 0.0)):>10.1f}"
                    )
        lines.append("-" * 96)
    elif report.get("usage_rates_missing_from_step"):
        lines.append(
            "Usage Lifecycle Metrics: unavailable "
            f"(rates missing from step: {report['usage_rates_missing_from_step']})"
        )
        lines.append("-" * 96)
    verdict = "PASS" if summary["passed"] else "FAIL"
    lines.append(
        f"RESULT: {verdict} ({summary['scenarios_passed']}/{summary['scenarios_total']} passed, "
        f"total {summary['total_latency_ms']:.1f} ms)"
    )
    return "\n".join(lines)


def _runs_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "runs"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``ai-memory-e2e-benchmark``."""
    parser = argparse.ArgumentParser(
        prog="ai-memory-e2e-benchmark",
        description=(
            "Run the end-to-end agent lifecycle benchmark. "
            "Exit with 0 when all scenarios pass and 1 when any scenario fails."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use offline hashed embeddings with no reranker for fast local checks.",
    )
    parser.add_argument(
        "--embedding-provider",
        default=None,
        help=f"Embedding provider. The default is {SHIPPING_PROVIDER}.",
    )
    parser.add_argument(
        "--reranker",
        choices=RERANKER_CHOICES,
        default=None,
        help=f"Second-stage reranker. The default is {SHIPPING_RERANKER}.",
    )
    parser.add_argument(
        "--model-host",
        choices=("off", "auto"),
        default="off",
        help="Model host mode. The default is off.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU execution when no GPU accelerator is available.",
    )
    parser.add_argument(
        "--ttf-timeout-seconds",
        type=float,
        default=None,
        help="Time-to-findable probe timeout in seconds. The default is 30.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the JSON report file. Defaults to benchmarks/runs/.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete JSON report to standard output.",
    )
    args = parser.parse_args(argv)

    if args.quick:
        if args.embedding_provider not in (None, "hashed") or args.reranker not in (
            None,
            "none",
        ):
            parser.error(
                "--quick uses hashed embeddings with no reranker. Remove conflicting flags."
            )
        embedding_provider = "hashed"
        reranker = "none"
    else:
        embedding_provider = args.embedding_provider or SHIPPING_PROVIDER
        reranker = args.reranker or SHIPPING_RERANKER
        if embedding_provider == "auto":
            embedding_provider = resolve_provider("auto").provider_name

    report = run_e2e_benchmark(
        embedding_provider=embedding_provider,
        reranker=reranker,
        model_host=args.model_host,
        allow_cpu=args.allow_cpu,
        ttf_timeout_seconds=args.ttf_timeout_seconds,
    )

    if args.output is not None:
        output_path = args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        runs = _runs_dir()
        runs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        mode_tag = "quick" if args.quick else "release"
        output_path = runs / f"e2e-benchmark-{stamp}-{mode_tag}.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(output_path)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_summary_table(report))
        print(f"Report: {output_path}")

    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
