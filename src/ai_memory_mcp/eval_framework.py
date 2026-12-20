"""Realistic multi-vault, chat, and call-transcript evaluation framework.

This module builds a deterministic, public-safe synthetic environment that
mirrors real deployment skew (multi-vault legacy noise, 60 KB multi-topic hubs,
code-fence comments, empty meeting placeholders, duplicate chat messages,
timestamp-free call transcripts, and synthetic secret-like values) and evaluates
both retrieval and mutation/re-ingestion workflows through the real stack.

This is a smoke test, not the retrieval quality gate. Its three MRR cases are
too easy to detect ranking regressions: production and the BM25 floor both
score 1.0, even with a retrieval channel removed. Use
``ai_memory_mcp.retrieval_eval`` (``ai-memory-retrieval-eval``) for graded
retrieval metrics and the regression gate.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .artifacts.ingest import ingest_artifact_batch
from .artifacts.identity import artifact_uri as build_artifact_uri
from .artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from .artifacts.schema import artifact_database_status, migrate_artifact_db
from .briefing import read_briefing
from .capture import upsert_memory
from .config import MemorySource, Settings
from .dream import rollback_dream, run_dream
from .evidence_check import (
    RawArtifactRecord,
    find_response_leaks,
    has_affirmative_value,
    line_grounded,
    normalize_text,
    response_citation_map,
    response_execution_ok,
    strip_headings,
    substantive_span,
    unique_segment_key,
    verify_raw_provenance,
)
from .feedback import record_feedback
from .service import MemoryService
from .slices import read_memory_note, remember_slice
from .text import parse_document


SYNTH_API_KEY = "SYNTH_KEY_9876543210abcdef"
SYNTH_PASSWORD = "SynthPass_123456789"


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    case_id: str
    passed: bool
    category: str
    latency_ms: float
    detail: str
    reciprocal_rank: float | None = None


@dataclass(slots=True)
class EvalReport:
    passed: bool
    production_mrr: float
    bm25_baseline_mrr: float
    retrieval_pass_rate: float
    mutation_pass_rate: float
    secret_masking_passed: bool
    fts_integrity_ok: bool
    p95_latency_ms: float
    cases: list[EvalCaseResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def _v2_note(
    memory_id: str,
    title: str,
    body: str,
    *,
    domain: str = "work",
    record_type: str = "note",
    status: str = "active",
    updated: str = "2026-11-15",
    aliases: tuple[str, ...] = (),
    related: tuple[str, ...] = (),
    scope_kind: str | None = None,
    scope_id: str | None = None,
) -> str:
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        f"record_type: {record_type}",
        f"domain: {domain}",
        f"status: {status}",
        "created: 2026-10-01",
        f"updated: {updated}",
        "provenance:",
        "  - source: synthetic",
        f"    reference: eval:{memory_id}",
        f"    verified: {updated}",
    ]
    if scope_kind and scope_id:
        lines.append(f"scope_kind: {scope_kind}")
        lines.append(f"scope_id: {scope_id}")
    if aliases:
        lines.append("aliases:")
        lines.extend(f"  - {alias}" for alias in aliases)
    if related:
        lines.append("related:")
        lines.extend(f'  - "{item}"' for item in related)
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    return "\n".join(lines)


def _build_60kb_hub() -> str:
    sections: list[str] = [
        "Comprehensive engineering architecture hub covering forty independent subsystems."
    ]
    filler = (
        "Standard operational telemetry confirms nominal worker throughput, "
        "bounded queue depth, and deterministic retry checkpoints across nodes. "
    ) * 8
    for idx in range(1, 41):
        if idx == 5:
            sections.append(
                f"## Subsystem {idx} Queue Leasing\n\n"
                f"Ticket TKT-101 documents lease expiry recovery on worker pool alpha.\n\n"
                f"```bash\n# Fake code comment heading alpha\nexport POOL_MODE=strict\n```\n\n"
                f"{filler}"
            )
        elif idx == 20:
            sections.append(
                f"## Subsystem {idx} Cache Failover\n\n"
                f"Ticket TKT-202 records failover port 6492 for standby cache nodes.\n\n"
                f"{filler}"
            )
        elif idx == 35:
            sections.append(
                f"## Subsystem {idx} Canary Rollback\n\n"
                f"Ticket TKT-303 defines the exact canary rollback flag `--abort-canary-v9`.\n\n"
                f"{filler}"
            )
        else:
            sections.append(
                f"## Subsystem {idx} Routine Operations\n\n"
                f"Routine check {idx} monitors standard health metrics.\n\n"
                f"{filler}"
            )
    return _v2_note(
        "eval-hub-60kb",
        "Engineering Master Hub",
        "\n\n".join(sections),
        scope_kind="project",
        scope_id="platform-core",
    )


def _build_chat_and_transcript_batch(
    batch_id: str,
    events: list[dict[str, Any]],
    *,
    observed_at: str = "2026-12-10T18:00:00Z",
) -> ParsedArtifactBatch:
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": batch_id,
            "source": "synthetic-chat",
            "source_instance": "eval-instance",
            "observed_at": observed_at,
            "event_count": len(events),
        }
    )
    parsed_events = [ArtifactEvent.model_validate(item) for item in events]
    digest = hashlib.sha256(
        json.dumps(events, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return ParsedArtifactBatch(
        manifest=manifest,
        events=parsed_events,
        input_sha256=digest,
    )


def build_realistic_eval_world(
    root: Path,
    *,
    embedding_provider: str = "hashed",
) -> Settings:
    """Create a realistic multi-vault + chat + call-transcript synthetic world."""
    core_dir = root / "vault-core"
    legacy_a_dir = root / "vault-legacy-a"
    legacy_b_dir = root / "vault-legacy-b"
    state_dir = root / "state"
    for directory in (core_dir, legacy_a_dir, legacy_b_dir, state_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Core canonical notes
    (core_dir / "Notes").mkdir(exist_ok=True)
    (core_dir / "References" / "Meetings").mkdir(parents=True, exist_ok=True)
    (core_dir / "Notes" / "Engineering Master Hub.md").write_text(
        _build_60kb_hub(), encoding="utf-8"
    )
    (core_dir / "Notes" / "Gateway Deployment Guide.md").write_text(
        _v2_note(
            "eval-gateway-deploy",
            "Gateway Deployment Guide",
            (
                "Canonical deployment runbook for the API gateway service.\n\n"
                "## Build Steps\n\n"
                "Run `deploy-gateway --env staging --verify-health` from the release branch.\n\n"
                "See [[Staging Port Configuration]] for required ports."
            ),
            related=("[[Staging Port Configuration]]",),
            scope_kind="repo",
            scope_id="gateway-service",
        ),
        encoding="utf-8",
    )
    (core_dir / "Notes" / "Staging Port Configuration.md").write_text(
        _v2_note(
            "eval-staging-ports",
            "Staging Port Configuration",
            (
                "Staging services use dedicated non-default ports.\n\n"
                "## Database\n\n"
                "The staging PostgreSQL instance listens on port 5439."
            ),
            related=("[[Gateway Deployment Guide]]",),
            scope_kind="repo",
            scope_id="gateway-service",
        ),
        encoding="utf-8",
    )
    (core_dir / "Notes" / "Local Service Credentials.md").write_text(
        _v2_note(
            "eval-service-creds",
            "Local Service Credentials",
            (
                "Synthetic credential configuration used by local integration tests.\n\n"
                "## Sandbox Tokens\n\n"
                f"api_key={SYNTH_API_KEY}\n"
                f"password={SYNTH_PASSWORD}\n"
            ),
            scope_kind="project",
            scope_id="sandbox-auth",
        ),
        encoding="utf-8",
    )
    guardrail_detail = (
        "Operational verification requires deterministic rollout telemetry, bounded "
        "queue depth, automated health probes, and recorded incident playbooks before "
        "any production promotion window opens across regional clusters. "
    ) * 6
    (core_dir / "Notes" / "Deployment Guardrails Log.md").write_text(
        _v2_note(
            "eval-decision-log",
            "Deployment Guardrails Log",
            (
                "Canonical deployment guardrails covering retry policy, cache eviction, "
                "schema migration, and timeout budgets.\n\n"
                "## Retry Policy\n\n"
                "Deployment guardrails enforce capped exponential retry backoff across all "
                "external payment, webhook, and queue consumers. Workers must jitter retry "
                f"intervals and stop after five attempts.\n\n{guardrail_detail}\n\n"
                "## Cache Eviction\n\n"
                "Deployment guardrails require bounded LRU cache eviction before release "
                "promotion. Every edge cache tier must publish eviction counters and cap "
                f"memory headroom below seventy percent.\n\n{guardrail_detail}\n\n"
                "## Schema Migration\n\n"
                "Deployment guardrails require additive schema migration checks during rolling "
                "upgrades. Destructive column drops must wait one full release cycle after "
                f"application readers stop referencing legacy fields.\n\n{guardrail_detail}\n\n"
                "## Timeout Budget\n\n"
                "Deployment guardrails enforce a 15-second upstream timeout budget on synchronous "
                "API routes. Downstreams must propagate request deadlines through RPC headers "
                f"and abort work immediately when the budget expires.\n\n{guardrail_detail}\n"
            ),
            scope_kind="project",
            scope_id="platform-core",
        ),
        encoding="utf-8",
    )
    (core_dir / "Notes" / "Legacy Token Flow.md").write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: eval-old-auth\n"
        "title: Legacy Token Flow\n"
        "type: memory\n"
        "record_type: decision\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-09-01\n"
        "updated: 2026-09-10\n"
        "superseded_by: eval-new-auth\n"
        "provenance:\n"
        "  - source: synthetic\n"
        "    reference: eval:eval-old-auth\n"
        "    verified: 2026-09-10\n"
        "---\n\n"
        "# Legacy Token Flow\n\n"
        "Old static cookie auth flow for the aurora-portal service.\n",
        encoding="utf-8",
    )
    (core_dir / "Notes" / "Current Token Flow.md").write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: eval-new-auth\n"
        "title: Current Token Flow\n"
        "type: memory\n"
        "record_type: decision\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-11-01\n"
        "updated: 2026-11-20\n"
        "supersedes:\n"
        "  - eval-old-auth\n"
        "provenance:\n"
        "  - source: synthetic\n"
        "    reference: eval:eval-new-auth\n"
        "    verified: 2026-11-20\n"
        "---\n\n"
        "# Current Token Flow\n\n"
        "Short-lived PKCE token auth flow replaces static cookies for aurora-portal.\n",
        encoding="utf-8",
    )
    (core_dir / "Notes" / "Draft Runbook.md").write_text(
        "---\n"
        "memory_id: eval-custom-status\n"
        "title: Draft Runbook\n"
        "type: memory\n"
        "status: draft\n"
        "created: 2026-11-01\n"
        "updated: 2026-11-18\n"
        "---\n\n"
        "# Draft Runbook\n\n"
        "Custom draft status note describing zebra-failover rehearsal steps.\n",
        encoding="utf-8",
    )

    # Empty placeholder meeting notes (simulating auto-distillation slop)
    for idx in range(40):
        (core_dir / "References" / "Meetings" / f"Empty Meeting {idx:02d}.md").write_text(
            _v2_note(
                f"eval-empty-meeting-{idx:02d}",
                f"Empty Meeting {idx:02d}",
                "No transcript or durable memory was available for this meeting.",
                updated="2026-08-10",
            ),
            encoding="utf-8",
        )

    # Duplicate recurring meetings
    for idx in range(10):
        (core_dir / "References" / "Meetings" / f"Weekly Sync {idx:02d}.md").write_text(
            _v2_note(
                f"eval-weekly-sync-{idx:02d}",
                f"Weekly Sync {idx:02d}",
                "Routine status sync covering open deployment and queue items.",
                updated="2026-08-15",
            ),
            encoding="utf-8",
        )

    # 2. Frozen secondary vaults supplying noisy legacy chunks
    noise_paragraph = (
        "Historical archive transcript fragment discussing general schedules, "
        "deployment windows, and legacy Windows E:\\build\\scripts paths. "
    ) * 12
    for idx in range(25):
        (legacy_a_dir / f"Legacy Archive {idx:02d}.md").write_text(
            f"---\nmemory_id: legacy-a-{idx:02d}\ntitle: Legacy Archive {idx:02d}\n"
            f"status: active\nupdated: 2026-06-01\n---\n\n# Legacy Archive {idx:02d}\n\n"
            f"{noise_paragraph}\n",
            encoding="utf-8",
        )
    (legacy_b_dir / "Stale Deployment Draft.md").write_text(
        "---\nmemory_id: legacy-b-stale-deploy\ntitle: Stale Deployment Draft\n"
        "status: living-document\nupdated: 2026-06-15\n---\n\n"
        "# Stale Deployment Draft\n\nOld Windows deployment notes.\n",
        encoding="utf-8",
    )

    settings = Settings(
        memory_root=core_dir,
        state_dir=state_dir,
        graph_path=state_dir / "graph.json",
        retrieval_sources=(
            MemorySource(source_id="legacy-a", root=legacy_a_dir),
            MemorySource(source_id="legacy-b", root=legacy_b_dir),
        ),
        archive_source_ids=("legacy-a",),
        embedding_provider=embedding_provider,
        artifact_db=state_dir / "artifacts.sqlite3",
        artifact_objects_dir=state_dir / "artifact-objects",
        artifact_backup_dir=state_dir / "artifact-backups",
    )
    migrate_artifact_db(settings)

    # 3. Realistic chat & call-transcript artifacts ingested via real pipeline
    events: list[dict[str, Any]] = [
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": "conv-ops-01",
            "source_updated_at": "2026-12-09T12:00:00Z",
            "payload": ArtifactPayload(title="Operations Channel").model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-eu-logs",
            "parent": {"entity": "conversation", "external_id": "conv-ops-01"},
            "source_updated_at": "2026-12-09T11:30:00Z",
            "payload": ArtifactPayload(
                occurred_at="2026-12-09T11:30:00Z",
                author=ArtifactActor(name="Casey Morgan"),
                text="EU production log search endpoint: https://logs-eu.example.invalid/search",
            ).model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-release-plan",
            "parent": {"entity": "conversation", "external_id": "conv-ops-01"},
            "source_updated_at": "2026-12-09T11:45:00Z",
            "payload": ArtifactPayload(
                occurred_at="2026-12-09T11:45:00Z",
                author=ArtifactActor(name="Alex Rivera"),
                text="Release 26.12.01 checklist published at https://wiki.example.invalid/release/26.12.01",
            ).model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "meeting",
            "operation": "upsert",
            "external_id": "mtg-arch-01",
            "source_updated_at": "2026-12-08T16:00:00Z",
            "payload": ArtifactPayload(
                title="Architecture Call",
                occurred_at="2026-12-08T15:00:00Z",
            ).model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "transcript",
            "operation": "upsert",
            "external_id": "trn-arch-01",
            "parent": {"entity": "meeting", "external_id": "mtg-arch-01"},
            "source_updated_at": "2026-12-08T16:00:00Z",
            "payload": ArtifactPayload(
                title="Architecture Call Transcript",
                occurred_at="2026-12-08T15:00:00Z",
            ).model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "transcript-cue",
            "operation": "upsert",
            "external_id": "cue-arch-01",
            "parent": {"entity": "transcript", "external_id": "trn-arch-01"},
            "source_sequence": 1,
            "source_updated_at": "2026-12-08T16:00:00Z",
            "payload": ArtifactPayload(
                author=ArtifactActor(name="Jordan Lee"),
                text="We agreed to cap retry backoff at 45 seconds for the billing queue.",
            ).model_dump(mode="json"),
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-bot-echo-01",
            "parent": {"entity": "conversation", "external_id": "conv-ops-01"},
            "source_updated_at": "2026-12-09T12:05:00Z",
            "payload": ArtifactPayload(
                occurred_at="2026-12-09T12:05:00Z",
                author=ArtifactActor(name="ai-memory-bot"),
                text="[ai-memory-bot] Auto echo of billing queue retry backoff 45 seconds",
            ).model_dump(mode="json"),
        },
    ]
    batch = _build_chat_and_transcript_batch("eval-initial-batch", events)
    ingest_artifact_batch(settings, batch)
    return settings


def _bm25_baseline_mrr(
    service: MemoryService,
    cases: list[tuple[str, str]],
) -> float:
    """Compute raw SQLite FTS5 BM25 MRR directly on chunks_fts as a sanity floor."""
    from .index import current_index_path
    from .text import fts_expressions

    index_path = current_index_path(service.settings)
    if index_path is None:
        return 0.0
    ranks: list[float] = []
    with closing(sqlite3.connect(index_path)) as conn:
        with conn:
            for query, expected_id in cases:
                hit_ids: list[str] = []
                for expr in fts_expressions(query):
                    rows = conn.execute(
                        """
                        SELECT c.memory_id
                        FROM chunks_fts
                        JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                        WHERE chunks_fts MATCH ?
                        ORDER BY bm25(chunks_fts, 0.0, 4.0, 2.0, 1.0, 7.0)
                        LIMIT 20
                        """,
                        (expr,),
                    ).fetchall()
                    for (mem_id,) in rows:
                        if mem_id not in hit_ids:
                            hit_ids.append(mem_id)
                    if hit_ids:
                        break
                if expected_id in hit_ids:
                    ranks.append(1.0 / (hit_ids.index(expected_id) + 1))
                else:
                    ranks.append(0.0)
    return sum(ranks) / len(ranks) if ranks else 0.0


def _load_canonical_notes(settings: Settings) -> dict[str, str]:
    """Read canonical normalized Markdown bodies by ``memory_id`` across configured vaults."""
    notes: dict[str, str] = {}
    for source in settings.memory_sources:
        if not source.root.exists():
            continue
        for path in sorted(source.root.rglob("*.md")):
            try:
                doc = parse_document(path, source.root, source_id=source.source_id)
            except Exception:
                continue
            notes[doc.memory_id] = normalize_text(strip_headings(doc.body))
    return notes


def _load_canonical_artifacts(artifact_db: Path) -> dict[str, RawArtifactRecord]:
    """Load canonical raw artifact records keyed by ``artifact_uri`` from SQLite."""
    records: dict[str, RawArtifactRecord] = {}
    if not artifact_db.is_file():
        return records
    with closing(sqlite3.connect(f"{artifact_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        with conn:
            rows = conn.execute(
                """
                SELECT a.artifact_id, a.entity, a.source, a.source_instance,
                       a.external_id, a.text_content, a.author_name, a.occurred_at,
                       a.parent_artifact_id, p.entity
                FROM artifacts a
                LEFT JOIN artifacts p ON p.artifact_id = a.parent_artifact_id
                WHERE a.deleted_at IS NULL
                """
            ).fetchall()
    for row in rows:
        aid = str(row[0])
        entity = str(row[1])
        uri = build_artifact_uri(entity, aid)
        parent_id = str(row[8]) if row[8] else None
        parent_entity = str(row[9]) if row[9] else None
        parent_uri = (
            build_artifact_uri(parent_entity, parent_id)
            if parent_id and parent_entity
            else None
        )
        records[uri] = RawArtifactRecord(
            artifact_id=aid,
            artifact_uri=uri,
            entity=entity,
            source=str(row[2]),
            source_instance=str(row[3]),
            external_id=str(row[4]),
            text=str(row[5] or ""),
            author_name=str(row[6] or "") or None,
            occurred_at=str(row[7]) if row[7] else None,
            parent_artifact_uri=parent_uri,
        )
    return records


def _md_evidence_grounded(
    item: Any,
    canonical_notes: dict[str, str],
    expected_values: tuple[str, ...] = (),
) -> bool:
    """Verify Markdown evidence body is grounded in canonical note text and holds expected facts."""
    body = strip_headings(str(getattr(item, "text", "") or ""))
    if not body:
        return False
    source_norm = canonical_notes.get(str(getattr(item, "memory_id", "") or ""), "")
    if not source_norm:
        return False
    lines = [normalize_text(line) for line in body.splitlines() if normalize_text(line)]
    if not lines or not any(
        substantive_span(line, source_norm) and line_grounded(line, source_norm)
        for line in lines
    ):
        return False
    return all(has_affirmative_value(body, value) for value in expected_values)


def _raw_recall_ok(
    response: Any,
    canonical_artifacts: dict[str, RawArtifactRecord],
    *,
    expected_text: str,
    required_author: str | None = None,
) -> bool:
    """Verify raw artifact recall execution, provenance, citation URI, and answer text."""
    exec_ok, _ = response_execution_ok(response)
    if not exec_ok:
        return False
    citation_map = response_citation_map(response)
    matched = False
    for item in response.evidence:
        if not getattr(item, "artifact_uri", None) and getattr(item, "evidence_class", "distilled") == "distilled":
            continue
        ok, _uris = verify_raw_provenance(
            item,
            canonical_artifacts,
            citation_paths=citation_map,
            expected_text=expected_text,
        )
        if not ok:
            continue
        if required_author is not None:
            if (getattr(item, "author_name", "") or "").strip().casefold() != required_author.casefold():
                continue
        matched = True
        break
    return matched


def run_realistic_evaluation(settings: Settings) -> EvalReport:
    """Execute the retrieval, secret-masking, and mutation/re-ingest smoke test.

    The MRR values here are a sanity check only. ``retrieval_eval`` owns the
    graded retrieval gate.
    """
    service = MemoryService(settings)
    sync_result = service.sync()
    if not sync_result.ok:
        return EvalReport(
            passed=False,
            production_mrr=0.0,
            bm25_baseline_mrr=0.0,
            retrieval_pass_rate=0.0,
            mutation_pass_rate=0.0,
            secret_masking_passed=False,
            fts_integrity_ok=False,
            p95_latency_ms=0.0,
            failures=[f"Initial sync failed: {sync_result.errors}"],
        )

    cases: list[EvalCaseResult] = []
    failures: list[str] = []
    latencies: list[float] = []
    canonical_notes = _load_canonical_notes(settings)
    canonical_artifacts = _load_canonical_artifacts(settings.artifact_db)

    # --- Retrieval cases ---
    md_mrr_specs: list[tuple[str, str, tuple[str, ...]]] = [
        ("TKT-303 canary rollback flag", "eval-hub-60kb", ("TKT-303", "--abort-canary-v9")),
        ("deploy-gateway staging verify-health", "eval-gateway-deploy", ("deploy-gateway --env staging --verify-health",)),
        ("staging PostgreSQL port 5439", "eval-staging-ports", ("5439",)),
    ]
    md_mrr_cases: list[tuple[str, str]] = [(q, mid) for q, mid, _ in md_mrr_specs]
    prod_rrs: list[float] = []

    for idx, (query, expected_id, expected_values) in enumerate(md_mrr_specs, start=1):
        started = time.perf_counter()
        res = service.recall(query, limit=5)
        elapsed = (time.perf_counter() - started) * 1000
        latencies.append(elapsed)
        exec_ok, exec_detail = response_execution_ok(res)
        ids = [item.memory_id for item in res.evidence]
        cited_ids = {cit.memory_id for cit in res.citations}
        grounded_ranks = [
            rank
            for rank, item in enumerate(res.evidence, start=1)
            if item.memory_id == expected_id
            and _md_evidence_grounded(item, canonical_notes, expected_values)
        ]
        rr = 1.0 / min(grounded_ranks) if (exec_ok and grounded_ranks and expected_id in cited_ids) else 0.0
        prod_rrs.append(rr)
        ok = rr > 0.0
        # For TKT-303 specifically, verify the returned chunk actually contains TKT-303
        # (catches document-wide identifier broadcast returning the wrong chunk!)
        if expected_id == "eval-hub-60kb" and not ok:
            if expected_id in ids:
                failures.append(
                    "chunk-local-id: returned chunk for eval-hub-60kb did not contain TKT-303"
                )
        if not ok:
            failures.append(
                f"retrieval-{idx}: missed grounded evidence for {expected_id} ({query!r}; exec={exec_detail or 'ok'})"
            )
        cases.append(
            EvalCaseResult(
                case_id=f"retrieval-md-{idx}",
                passed=ok,
                category="retrieval",
                latency_ms=elapsed,
                detail=f"ids={ids[:3]}",
                reciprocal_rank=rr,
            )
        )

    # Code-fence immunity check
    from .index import current_index_path

    index_path = current_index_path(settings)
    fake_headings = 0
    if index_path is not None:
        with closing(sqlite3.connect(index_path)) as conn:
            with conn:
                fake_headings = int(
                    conn.execute(
                        "SELECT count(*) FROM chunks WHERE heading LIKE '%Fake code comment heading%'"
                    ).fetchone()[0]
                )
    fence_ok = fake_headings == 0
    if not fence_ok:
        failures.append(f"code-fence: found {fake_headings} fake headings from fenced code blocks")
    cases.append(
        EvalCaseResult(
            case_id="code-fence-immunity",
            passed=fence_ok,
            category="indexing",
            latency_ms=0.0,
            detail=f"fake_headings={fake_headings}",
        )
    )

    # Chat URL & Call transcript retrieval
    started = time.perf_counter()
    chat_res = service.recall("logs-eu.example.invalid search", limit=5)
    elapsed = (time.perf_counter() - started) * 1000
    latencies.append(elapsed)
    chat_ok = _raw_recall_ok(
        chat_res,
        canonical_artifacts,
        expected_text="https://logs-eu.example.invalid/search",
        required_author="Casey Morgan",
    )
    if not chat_ok:
        failures.append("chat-url: failed verified EU log search URL/provenance from chat artifact")
    cases.append(
        EvalCaseResult(
            case_id="retrieval-chat-url",
            passed=chat_ok,
            category="retrieval",
            latency_ms=elapsed,
            detail=f"hits={len(chat_res.evidence)}",
        )
    )

    started = time.perf_counter()
    call_res = service.recall("billing queue retry backoff 45 seconds", limit=5)
    elapsed = (time.perf_counter() - started) * 1000
    latencies.append(elapsed)
    bot_echo_leaked = any(
        "ai-memory-bot" in (item.author_name or "").casefold()
        or "ai-memory-bot" in item.text.casefold()
        or "msg-bot-echo-01" in item.text.casefold()
        for item in call_res.evidence
    )
    jordan_cue_hit = _raw_recall_ok(
        call_res,
        canonical_artifacts,
        expected_text="45 seconds",
        required_author="Jordan Lee",
    )
    call_ok = jordan_cue_hit and not bot_echo_leaked
    if not call_ok:
        failures.append(
            f"call-transcript: jordan_cue_hit={jordan_cue_hit}, bot_echo_leaked={bot_echo_leaked}"
        )
    cases.append(
        EvalCaseResult(
            case_id="retrieval-call-cue",
            passed=call_ok,
            category="retrieval",
            latency_ms=elapsed,
            detail=f"hits={len(call_res.evidence)}, bot_leaked={bot_echo_leaked}",
        )
    )

    # Dotted version normalization (26.12.1 -> 26.12.01)
    started = time.perf_counter()
    ver_res = service.recall("Release 26.12.1 checklist", limit=5)
    elapsed = (time.perf_counter() - started) * 1000
    latencies.append(elapsed)
    ver_ok = _raw_recall_ok(
        ver_res,
        canonical_artifacts,
        expected_text="https://wiki.example.invalid/release/26.12.01",
        required_author="Alex Rivera",
    )
    if not ver_ok:
        failures.append(
            "dotted-version: querying 'Release 26.12.1 checklist' failed to retrieve msg-release-plan (26.12.01)"
        )
    cases.append(
        EvalCaseResult(
            case_id="retrieval-dotted-version",
            passed=ver_ok,
            category="retrieval",
            latency_ms=elapsed,
            detail=f"hits={len(ver_res.evidence)}",
        )
    )

    # Option 1 Secret Masking gate
    started = time.perf_counter()
    masked_res = service.recall("Local Service Credentials Sandbox Tokens", limit=3)
    unmasked_res = service.recall(
        "Local Service Credentials Sandbox Tokens",
        limit=3,
        include_secrets=True,
    )
    elapsed = (time.perf_counter() - started) * 1000
    latencies.append(elapsed)
    masked_leaks = find_response_leaks(
        masked_res,
        forbidden_markers=(SYNTH_API_KEY, SYNTH_PASSWORD),
    )
    masked_blob = "\n".join(item.text for item in masked_res.evidence)
    unmasked_blob = "\n".join(item.text for item in unmasked_res.evidence)
    masked_exec_ok, _ = response_execution_ok(masked_res)
    unmasked_exec_ok, _ = response_execution_ok(unmasked_res)
    secret_masking_ok = (
        masked_exec_ok
        and unmasked_exec_ok
        and not masked_leaks
        and "[REDACTED_SECRET]" in masked_blob
        and SYNTH_API_KEY in unmasked_blob
        and any(
            item.memory_id == "eval-service-creds"
            and _md_evidence_grounded(item, canonical_notes)
            for item in masked_res.evidence
        )
    )
    if not secret_masking_ok:
        failures.append(
            f"secret-masking: default recall leaked synthetic secret ({masked_leaks}) or include_secrets=True failed"
        )
    cases.append(
        EvalCaseResult(
            case_id="secret-masking-option1",
            passed=secret_masking_ok,
            category="security",
            latency_ms=elapsed,
            detail=f"masked_ok={secret_masking_ok}",
        )
    )

    # Archive opt-in filtering (Phase 0.9)
    unscoped_archive = service.recall("Legacy Archive 00", limit=5)
    scoped_archive = service.recall("Legacy Archive 00", source_id="legacy-a", limit=5)
    archive_ok = (
        all(item.source_id != "legacy-a" for item in unscoped_archive.evidence)
        and any(item.memory_id == "legacy-a-00" for item in scoped_archive.evidence)
    )
    if not archive_ok:
        failures.append("archive-opt-in: legacy-a leaked into unscoped recall or failed when explicitly scoped")
    cases.append(
        EvalCaseResult(
            case_id="archive-opt-in",
            passed=archive_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"unscoped={len(unscoped_archive.evidence)}, scoped={len(scoped_archive.evidence)}",
        )
    )

    # Custom status normalization (Phase 1B.3)
    draft_res = service.recall("zebra-failover rehearsal steps", limit=3)
    draft_exec_ok, _ = response_execution_ok(draft_res)
    draft_ok = draft_exec_ok and any(
        item.memory_id == "eval-custom-status"
        and _md_evidence_grounded(item, canonical_notes, ("zebra-failover",))
        for item in draft_res.evidence
    )
    if not draft_ok:
        failures.append("status-normalization: draft status note hidden or ungrounded in active recall")
    cases.append(
        EvalCaseResult(
            case_id="status-normalization",
            passed=draft_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"hits={[item.memory_id for item in draft_res.evidence[:3]]}",
        )
    )

    # Supersedes redirect (Phase 1B.4)
    superseded_res = service.recall("aurora-portal static cookie auth flow", limit=5)
    superseded_ids = [item.memory_id for item in superseded_res.evidence]
    sup_exec_ok, _ = response_execution_ok(superseded_res)
    supersedes_ok = (
        sup_exec_ok
        and "eval-old-auth" not in superseded_ids
        and any(
            item.memory_id == "eval-new-auth"
            and _md_evidence_grounded(item, canonical_notes, ("PKCE",))
            for item in superseded_res.evidence
        )
    )
    if not supersedes_ok:
        failures.append(f"supersedes-redirect: expected eval-new-auth without eval-old-auth, got {superseded_ids}")
    cases.append(
        EvalCaseResult(
            case_id="supersedes-redirect",
            passed=supersedes_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"ids={superseded_ids[:3]}",
        )
    )

    # Multi-slice retrieval (Phase 2.2)
    slice_res = service.recall("deployment guardrails", limit=6)
    slice_exec_ok, _ = response_execution_ok(slice_res)
    decision_slices = [item for item in slice_res.evidence if item.memory_id == "eval-decision-log"]
    distinct_slice_keys = {
        unique_segment_key(
            evidence_class=getattr(item, "evidence_class", "distilled"),
            memory_id=item.memory_id,
            heading=item.heading,
            artifact_uri=getattr(item, "artifact_uri", None),
            slice_id=getattr(item, "slice_id", None),
            line_start=getattr(item, "line_start", None),
            line_end=getattr(item, "line_end", None),
            text=item.text,
        )
        for item in decision_slices
    }
    distinct_bodies = {normalize_text(strip_headings(item.text)) for item in decision_slices}
    all_slices_grounded = all(
        _md_evidence_grounded(item, canonical_notes) for item in decision_slices
    )
    multi_slice_ok = (
        slice_exec_ok
        and 2 <= len(decision_slices) <= 3
        and len(distinct_slice_keys) == len(decision_slices)
        and len(distinct_bodies) == len(decision_slices)
        and all_slices_grounded
    )
    if not multi_slice_ok:
        failures.append(
            f"multi-slice: expected 2..3 distinct grounded slices from eval-decision-log, "
            f"got total={len(decision_slices)}, distinct_keys={len(distinct_slice_keys)}, "
            f"distinct_bodies={len(distinct_bodies)}, grounded={all_slices_grounded}"
        )
    cases.append(
        EvalCaseResult(
            case_id="multi-slice-retrieval",
            passed=multi_slice_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"slices={len(decision_slices)}",
        )
    )

    # Feedback contradiction visibility without score boosting (Phase 2.4)
    record_feedback(
        settings,
        target_id="eval-staging-ports",
        outcome="validated",
        evidence="Verified staging port in integration logs (ci/staging-ports.log)",
        session_id="eval-gate-1",
    )
    record_feedback(
        settings,
        target_id="eval-staging-ports",
        outcome="pin",
        evidence="User pinned staging ports note",
        actor="user",
        session_id="eval-gate-1",
    )
    gated_exact = service.recall("TKT-303 canary flag staging", limit=5)
    gated_exact_top = gated_exact.evidence[0].memory_id if gated_exact.evidence else ""
    weak_query = "additive schema migration checks"
    weak_packet = service.engine.search(weak_query, limit=12)
    weak_md_top5 = [h.memory_id for h in weak_packet.results[:5]]
    staging_weak_hits = [
        h for h in weak_packet.results if h.memory_id == "eval-staging-ports"
    ]
    staging_weak_boosted = any(
        "feedback_delta" in h.signals for h in staging_weak_hits
    )
    feedback_gate_ok = (
        gated_exact_top == "eval-hub-60kb"
        and "eval-staging-ports" not in weak_md_top5
        and not staging_weak_boosted
    )
    if not feedback_gate_ok:
        failures.append(
            "feedback-relevance-gate: "
            f"exact_top={gated_exact_top!r}, weak_top5={weak_md_top5}, "
            f"weak_boosted={staging_weak_boosted}"
        )
    cases.append(
        EvalCaseResult(
            case_id="feedback-relevance-gate",
            passed=feedback_gate_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"exact_top={gated_exact_top}, weak_top5={weak_md_top5}",
        )
    )

    # Slice-level contradiction visibility (short slug lookup -> reason + warning)
    record_feedback(
        settings,
        target_id="eval-gateway-deploy",
        slice_id="build-steps",
        outcome="contradicted",
        evidence="Build steps changed in staging release log (ci/gateway-build.log)",
        session_id="eval-slice-fb-1",
    )
    slice_fb_packet = service.engine.search("deploy-gateway staging verify-health", limit=5)
    slice_fb_hits = [
        h for h in slice_fb_packet.results if h.memory_id == "eval-gateway-deploy"
    ]
    slice_fb_ok = any(
        "contradicted by external evidence" in h.reasons for h in slice_fb_hits
    )
    if not slice_fb_ok:
        failures.append(
            "feedback-slice-level: expected contradiction reason for eval-gateway-deploy#build-steps"
        )
    cases.append(
        EvalCaseResult(
            case_id="feedback-slice-level",
            passed=slice_fb_ok,
            category="retrieval",
            latency_ms=0.0,
            detail=f"contradicted_visible={slice_fb_ok}",
        )
    )

    # Surgical slice edit + memory_read (Phase 2.3)
    slice_write = remember_slice(
        settings,
        topic="Gateway Deployment Guide",
        claim="Verify p99 latency under 120ms for ten minutes after staging deploy.",
        heading="Canary Verification",
        kind="procedure",
        relative_path="Notes/Gateway Deployment Guide.md",
    )
    sync_slice = service.sync()
    read_back = read_memory_note(settings, memory_id="eval-gateway-deploy")
    slice_edit_ok = (
        bool(slice_write.get("slice_id"))
        and sync_slice.ok
        and "120ms" in str(read_back.get("content", ""))
    )
    mutation_results_extra: list[bool] = [slice_edit_ok]
    if not slice_edit_ok:
        failures.append("mutation-slice-edit: remember_slice or read_memory_note failed")
    cases.append(
        EvalCaseResult(
            case_id="mutation-slice-edit",
            passed=slice_edit_ok,
            category="mutation",
            latency_ms=0.0,
            detail=f"slice_id={slice_write.get('slice_id', '')}",
        )
    )

    # Layer 4 Briefing + Offline Dreaming + Rollback (Phase 3)
    record_feedback(
        settings,
        target_id="eval-service-creds",
        slice_id="eval-service-creds#sandbox-tokens",
        outcome="validated",
        evidence="Verified sandbox token format in ci/sandbox-auth.log",
        session_id="eval-dream-creds",
    )
    # MEMORY.md promotion needs validation from two distinct episodes:
    # different sessions at least 24 hours apart.
    record_feedback(
        settings,
        target_id="eval-service-creds",
        slice_id="eval-service-creds#sandbox-tokens",
        outcome="validated",
        evidence="Verified sandbox token format again in ci/sandbox-auth.log",
        session_id="eval-dream-creds-2",
        now=datetime.now(timezone.utc) + timedelta(days=1),
    )
    dream_report = run_dream(settings, dry_run=False)
    briefing_data = read_briefing(settings, "global")
    briefing_content = str(briefing_data.get("content", ""))
    briefing_lines = briefing_content.splitlines()
    briefing_bytes = len(briefing_content.encode("utf-8"))
    memory_md_path = settings.memory_root / "MEMORY.md"
    dream_created_memory_md = memory_md_path.exists()
    dream_memory_md_bytes = memory_md_path.read_bytes() if dream_created_memory_md else b""
    rollback_res = rollback_dream(settings, dream_report.run_id)
    # Independently inspect disk and index after rollback_dream: MEMORY.md did not
    # exist before run_dream, so rollback must remove it from disk and remove any
    # MEMORY.md document entry from the published Markdown index.
    rollback_disk_clean = dream_created_memory_md and not memory_md_path.exists()
    rollback_index_clean = True
    current_idx = current_index_path(settings)
    if current_idx is not None and current_idx.exists():
        with closing(sqlite3.connect(f"{current_idx.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            with conn:
                mem_rows = int(
                    conn.execute(
                        "SELECT count(*) FROM documents WHERE path = 'MEMORY.md' OR path LIKE '%/MEMORY.md'"
                    ).fetchone()[0]
                )
        rollback_index_clean = mem_rows == 0
    briefing_secrets_safe = (
        SYNTH_API_KEY not in briefing_content
        and SYNTH_PASSWORD not in briefing_content
        and "[REDACTED_SECRET]" in briefing_content
    )
    briefing_is_real_memory_md = (
        briefing_data.get("scope") == "global"
        and Path(str(briefing_data.get("path", ""))).name == "MEMORY.md"
        and dream_created_memory_md
        and bool(dream_memory_md_bytes)
        and "No active notes matched scope" not in briefing_content
        and "Local Service Credentials" in briefing_content
        and "Staging Port Configuration" in briefing_content
    )
    dream_ok = (
        not dream_report.errors
        and briefing_is_real_memory_md
        and briefing_secrets_safe
        and 0 < len(briefing_lines) <= 200
        and briefing_bytes <= 20 * 1024
        and bool(rollback_res.get("ok", False))
        and bool(rollback_res.get("synced", False))
        and rollback_disk_clean
        and rollback_index_clean
    )
    mutation_results_extra.append(dream_ok)
    if not dream_ok:
        failures.append(
            f"dream-and-briefing: errors={dream_report.errors}, "
            f"real_memory_md={briefing_is_real_memory_md}, "
            f"secrets_safe={briefing_secrets_safe}, "
            f"lines={len(briefing_lines)}, rollback={rollback_res}, "
            f"disk_clean={rollback_disk_clean}, index_clean={rollback_index_clean}"
        )
    cases.append(
        EvalCaseResult(
            case_id="dream-briefing-rollback",
            passed=dream_ok,
            category="mutation",
            latency_ms=0.0,
            detail=(
                f"lines={len(briefing_lines)}, bytes={briefing_bytes}, "
                f"secrets_safe={briefing_secrets_safe}"
            ),
        )
    )

    # --- Mutation & Provider Re-Ingestion Suite ---
    mutation_results: list[bool] = list(mutation_results_extra)
    # 1) Write new note via memory_upsert -> sync -> recall
    new_note = _v2_note(
        "eval-live-write",
        "Canary Alert Threshold",
        "Pager triggers when error rate exceeds 2.5 percent for five minutes.",
        updated="2026-12-11",
    )
    upsert_res = upsert_memory(
        settings.memory_root,
        relative_path="Notes/Canary Alert Threshold.md",
        markdown=new_note,
    )
    sync_after_write = service.sync()
    canonical_notes = _load_canonical_notes(settings)
    recalled_write = service.recall("Canary Alert Threshold 2.5 percent", limit=3)
    write_exec_ok, _ = response_execution_ok(recalled_write)
    write_ok = (
        upsert_res["created"] is True
        and sync_after_write.ok
        and write_exec_ok
        and any(
            item.memory_id == "eval-live-write"
            and _md_evidence_grounded(item, canonical_notes, ("2.5 percent",))
            for item in recalled_write.evidence
        )
    )
    mutation_results.append(write_ok)
    if not write_ok:
        failures.append("mutation-upsert: newly written note not recalled with grounded body after sync")
    cases.append(
        EvalCaseResult(
            case_id="mutation-upsert-and-recall",
            passed=write_ok,
            category="mutation",
            latency_ms=0.0,
            detail=f"created={upsert_res['created']}",
        )
    )

    # 2) Incremental provider re-ingestion + FTS integrity check
    resync_events = [
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-eu-logs-2",
            "parent": {"entity": "conversation", "external_id": "conv-ops-01"},
            "source_updated_at": "2026-12-11T10:00:00Z",
            "payload": ArtifactPayload(
                occurred_at="2026-12-11T10:00:00Z",
                author=ArtifactActor(name="Casey Morgan"),
                text="US production log search endpoint: https://logs-us.example.invalid/search",
            ).model_dump(mode="json"),
        }
    ]
    ingest_artifact_batch(
        settings,
        _build_chat_and_transcript_batch(
            "eval-resync-batch",
            resync_events,
            observed_at="2026-12-11T10:05:00Z",
        ),
    )
    sync_after_ingest = service.sync()
    db_status = artifact_database_status(settings)
    fts_ok = db_status.integrity == "ok"
    canonical_artifacts = _load_canonical_artifacts(settings.artifact_db)
    us_res = service.recall("logs-us.example.invalid search", limit=3)
    resync_ok = (
        sync_after_ingest.ok
        and fts_ok
        and _raw_recall_ok(
            us_res,
            canonical_artifacts,
            expected_text="https://logs-us.example.invalid/search",
            required_author="Casey Morgan",
        )
    )
    mutation_results.append(resync_ok)
    if not resync_ok:
        failures.append(f"mutation-provider-resync: ok={sync_after_ingest.ok}, fts={db_status.integrity}")
    cases.append(
        EvalCaseResult(
            case_id="mutation-provider-resync",
            passed=resync_ok,
            category="mutation",
            latency_ms=0.0,
            detail=f"fts_integrity={db_status.integrity}",
        )
    )

    # BM25 baseline ablation
    prod_mrr = sum(prod_rrs) / len(prod_rrs) if prod_rrs else 0.0
    bm25_mrr = _bm25_baseline_mrr(service, md_mrr_cases)
    if prod_mrr + 1e-9 < bm25_mrr:
        failures.append(
            f"bm25-floor: production MRR ({prod_mrr:.3f}) fell below BM25 baseline ({bm25_mrr:.3f})"
        )

    retrieval_cases = [c for c in cases if c.category in {"retrieval", "indexing", "security"}]
    retrieval_rate = sum(1 for c in retrieval_cases if c.passed) / max(1, len(retrieval_cases))
    mutation_rate = sum(1 for ok in mutation_results if ok) / max(1, len(mutation_results))
    ordered_lat = sorted(latencies)
    p95 = ordered_lat[min(len(ordered_lat) - 1, int(0.95 * len(ordered_lat)))] if ordered_lat else 0.0

    return EvalReport(
        passed=not failures,
        production_mrr=prod_mrr,
        bm25_baseline_mrr=bm25_mrr,
        retrieval_pass_rate=retrieval_rate,
        mutation_pass_rate=mutation_rate,
        secret_masking_passed=secret_masking_ok,
        fts_integrity_ok=fts_ok,
        p95_latency_ms=round(p95, 2),
        cases=cases,
        failures=failures,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse
    import tempfile
    from dataclasses import asdict

    parser = argparse.ArgumentParser(
        prog="ai-memory-eval",
        description=(
            "Run the synthetic AI Memory smoke test for masking, mutation, and "
            "re-ingest workflows. For the retrieval quality gate, run "
            "ai-memory-retrieval-eval."
        ),
    )
    parser.add_argument(
        "--embedding-provider",
        default="hashed",
        help="Embedding provider for the evaluation world.",
    )
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="ai-memory-eval-") as temp_dir:
        settings = build_realistic_eval_world(
            Path(temp_dir),
            embedding_provider=args.embedding_provider,
        )
        report = run_realistic_evaluation(settings)
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
