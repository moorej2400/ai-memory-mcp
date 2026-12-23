from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from .artifacts.models import ArtifactReadResponse
from .config import Settings
from .models import (
    MemoryUpsertResponse,
    RecallCoverage,
    RecallResponse,
    RecallToolResponse,
    StatusResponse,
    SyncJobResponse,
)
from .sync_worker import enqueue_sync, sync_job_status
from .recall_worker import (
    WorkerDeadlineExceeded,
    WorkerExecutionFailed,
    WorkerQueueFull,
    recall_in_worker_async,
)
from .recall_masking import note_masker
from .service import MemoryService
from .slices import read_memory_note, read_note_by_identity, restore_memory_note
from .query_log import QueryTrace, flush_query_logs
from .freshness import RECONCILIATION_INTERVAL_SECONDS, reconcile_markdown


def _is_loopback_host(host: str) -> bool:
    if host.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _tool_response(response: RecallResponse) -> RecallToolResponse:
    state = response._execution_state
    has_results = bool(
        response.evidence or response.citations or response.relationships
    )
    result_kind: Literal["exact", "ranked", "empty"] = (
        "exact"
        if response.intent == "exact" and has_results
        else "ranked"
        if has_results
        else "empty"
    )
    return RecallToolResponse(
        execution=state.execution,
        result_kind=result_kind,
        intent=response.intent,
        query=response.query,
        evidence=response.evidence,
        citations=response.citations,
        relationships=response.relationships,
        reason_codes=list(state.reason_codes),
        coverage=state.coverage,
        warnings=response.warnings,
    )


async def _execute_recall(settings: Settings, arguments: dict) -> RecallToolResponse:
    query = arguments["query"]
    with QueryTrace(settings, arguments, "mcp") as trace:
        try:
            response = await recall_in_worker_async(settings, arguments)
            trace.diagnostics.update(response._diagnostics)
            trace.execution_state = response._execution_state.model_dump(mode="json")
            return trace.set_result(_tool_response(response))
        except WorkerDeadlineExceeded:
            return trace.set_result(RecallToolResponse(
                execution="failed", result_kind="empty",
                intent="exact" if query.strip().startswith("artifact://") else "search",
                query=query, reason_codes=["deadline_exceeded"], coverage=RecallCoverage(),
                warnings=["Memory recall exceeded its time limit. Retry the request."],
            ))
        except (WorkerQueueFull, WorkerExecutionFailed) as exc:
            trace.diagnostics["worker_error"] = {"error_type": type(exc).__name__, "message": str(exc)}
            queue_full = isinstance(exc, WorkerQueueFull)
            return trace.set_result(RecallToolResponse(
                execution="failed", result_kind="empty",
                intent="exact" if query.strip().startswith("artifact://") else "search",
                query=query, reason_codes=["queue_full" if queue_full else "worker_failed"],
                coverage=RecallCoverage(),
                warnings=["Memory recall capacity is full. Retry the request." if queue_full
                          else "The memory recall worker failed. Retry the request."],
            ))


def create_server(settings: Settings | None = None) -> FastMCP:
    settings = settings or Settings.from_env()
    # Streamable HTTP has no authentication boundary in this release.
    if not _is_loopback_host(settings.host):
        raise ValueError(
            "AI Memory MCP requires a loopback host until authentication is available."
        )
    service = MemoryService(settings)

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        stopped = threading.Event()

        def reconcile() -> None:
            while not stopped.is_set():
                try:
                    reconcile_markdown(settings, min_interval=RECONCILIATION_INTERVAL_SECONDS)
                except (OSError, ValueError, sqlite3.DatabaseError):
                    # The last marker expires if reconciliation cannot finish.
                    pass
                stopped.wait(RECONCILIATION_INTERVAL_SECONDS)

        reconciler = threading.Thread(target=reconcile, daemon=True, name="markdown-reconciliation")
        reconciler.start()
        try:
            yield {}
        finally:
            stopped.set()
            await asyncio.to_thread(reconciler.join, 2.0)
            await asyncio.to_thread(flush_query_logs, 1.0)

    mcp = FastMCP(
        "ai-memory",
        instructions=(
            "Use memory_briefing for bounded startup context. Use memory_recall "
            "for memory search across canonical Markdown and raw artifacts. Use "
            "memory_read to inspect a full note, a slice, or note history. Use "
            "memory_artifact_read for ordered raw context. Use memory_remember to "
            "save a concise claim, memory_upsert for full schema-version-2 "
            "Markdown writes, or memory_restore to undo a note or section from "
            "note history. Use "
            "memory_feedback to validate or correct a memory. Use memory_sync "
            "after canonical Markdown or artifact data changes. Use memory_status "
            "for diagnostics."
        ),
        host=settings.host,
        port=settings.port,
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        lifespan=lifespan,
    )

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=True,
    )
    async def memory_recall(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=2000,
                description="Natural-language question or exact memory identity.",
            ),
        ],
        source_id: Annotated[
            str | None,
            Field(
                pattern=r"^[a-z][a-z0-9-]{0,62}$",
                description="Optional note filter: configured memory source ID.",
            ),
        ] = None,
        root_scope: Annotated[
            str | None,
            Field(min_length=1, max_length=100, description="Optional note filter: legacy name of domain."),
        ] = None,
        domain: Annotated[
            str | None,
            Field(min_length=1, max_length=100, description="Optional note filter: memory domain."),
        ] = None,
        record_type: Annotated[
            str | None,
            Field(min_length=1, max_length=100, description="Optional note filter: record type."),
        ] = None,
        collection: Annotated[
            str | None,
            Field(min_length=1, max_length=200, description="Optional note filter: collection name."),
        ] = None,
        scope_kind: Annotated[
            str | None,
            Field(min_length=1, max_length=100, description="Optional note filter: generic scope kind."),
        ] = None,
        scope_id: Annotated[
            str | None,
            Field(min_length=1, max_length=500, description="Optional note filter: generic scope identity."),
        ] = None,
        repository: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional note filter: matches only notes that declare this repository.",
            ),
        ] = None,
        project: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional note filter: matches only notes that declare this project.",
            ),
        ] = None,
        ticket: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=100,
                description="Optional note filter: matches only notes that declare this ticket.",
            ),
        ] = None,
        status: Annotated[
            Literal["active", "needs-review", "superseded", "archived"],
            Field(description="Note status. A value other than active is a note filter."),
        ] = "active",
        path_prefix: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=500,
                description="Optional note filter: canonical path prefix.",
            ),
        ] = None,
        source_label: Annotated[
            str | None,
            Field(
                pattern=r"^[a-z][a-z0-9-]{0,62}$",
                description="Optional raw artifact filter: connector label.",
            ),
        ] = None,
        source_instance: Annotated[
            str | None,
            Field(
                pattern=r"^[a-z][a-z0-9-]{0,62}$",
                description="Optional raw artifact filter: connector instance.",
            ),
        ] = None,
        author_name: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=500,
                description="Optional raw artifact filter: exact sender name, case-insensitive.",
            ),
        ] = None,
        conversation: Annotated[
            str | None,
            Field(description="Optional raw artifact filter: conversation artifact URI or ID."),
        ] = None,
        artifact_kind: Annotated[
            Literal[
                "conversation",
                "message",
                "meeting",
                "recording",
                "transcript",
                "transcript-cue",
                "attachment",
            ]
            | None,
            Field(description="Optional raw artifact filter: entity kind."),
        ] = None,
        date_from: Annotated[
            str | None,
            Field(
                description=(
                    "Optional period filter for notes and chats: the first local date, "
                    "such as 2026-01-31, or an ISO time with a timezone."
                ),
            ),
        ] = None,
        date_to: Annotated[
            str | None,
            Field(
                description=(
                    "Optional period filter for notes and chats: the last local date, "
                    "which is included, or an ISO time with a timezone."
                ),
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=20,
                description="Maximum evidence records.",
            ),
        ] = 8,
        include_secrets: Annotated[
            bool,
            Field(
                description=(
                    "When false, recall masks secret-like values. "
                    "Set true only when the user asks for the value."
                ),
            ),
        ] = False,
    ) -> RecallToolResponse:
        """Search saved notes and raw records.

        Results are evidence, not verified answers. Check `execution` first.
        Verify each requested fact against the cited text. If the evidence does
        not state it, say so. An exact match identifies a record, not an answer.
        Only an empty result from a complete recall means that nothing was found
        within the filters. `continuation: true` means that the source has more
        text than the evidence shows. Read it before you say that a fact is missing.

        Start without a filter. A note filter searches only notes, and a raw
        artifact filter searches only raw artifacts. Do not combine the two kinds.

        For a question about what changed, set `date_from` and `date_to`. They
        select notes and chats, and you can combine them with either kind of
        filter. A warning tells how many sections changed and what was not searched.
        """
        arguments = {
            "query": query,
            "source_id": source_id,
            "root_scope": root_scope,
            "domain": domain,
            "record_type": record_type,
            "collection": collection,
            "scope_kind": scope_kind,
            "scope_id": scope_id,
            "repository": repository,
            "project": project,
            "ticket": ticket,
            "status": status,
            "path_prefix": path_prefix,
            "source_label": source_label,
            "source_instance": source_instance,
            "author_name": author_name,
            "conversation": conversation,
            "artifact_kind": artifact_kind,
            "date_from": date_from,
            "date_to": date_to,
            "limit": limit,
            "include_secrets": include_secrets,
        }
        return await _execute_recall(settings, arguments)

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=True,
    )
    def memory_upsert(
        path: Annotated[
            str,
            Field(
                min_length=4,
                max_length=500,
                description="Vault-relative path for one canonical Markdown record.",
            ),
        ],
        markdown: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=1_000_000,
                description="Complete schema-version-2 Markdown record.",
            ),
        ] = None,
        expected_sha256: Annotated[
            str | None,
            Field(
                pattern=r"^[a-f0-9]{64}$",
                description="Required current digest when the record already exists.",
            ),
        ] = None,
        title: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional note title for structured slice upsert.",
            ),
        ] = None,
        body: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=100_000,
                description="Optional slice body for structured slice upsert.",
            ),
        ] = None,
        slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional target slice identifier for surgical slice edit.",
            ),
        ] = None,
    ) -> MemoryUpsertResponse:
        """Create or update one validated canonical memory record.

        Put a new note in Notes/, or in Collections/<name>/Records/ for typed records.
        """
        if markdown is not None:
            from .capture import upsert_memory

            result = upsert_memory(
                settings.memory_root,
                relative_path=path,
                markdown=markdown,
                expected_sha256=expected_sha256,
                state_dir=settings.state_dir,
                primary_source_id=settings.primary_source_id,
            )
            if result.get("changed"):
                try:
                    enqueue_sync(settings)
                except Exception:
                    pass
            return MemoryUpsertResponse.model_validate(result)

        if body is None:
            raise ValueError(
                "Provide markdown for a full note write, or provide body "
                "(with optional title and slice_id) for a structured slice write."
            )
        from .capture import safe_memory_path
        from .slices import remember_slice

        target_path = safe_memory_path(
            settings.memory_root,
            path,
            primary_source_id=settings.primary_source_id,
        )
        if target_path.is_file() and expected_sha256 is None:
            raise ValueError(
                "expected_sha256 is required when updating an existing memory record."
            )
        resolved_topic = (title or Path(path).stem).strip()
        result = remember_slice(
            settings,
            claim=body,
            topic=resolved_topic,
            relative_path=path,
            slice_id=slice_id,
            expected_sha256=expected_sha256,
        )
        if result.get("applied") is False:
            raise ValueError(
                f"expected_sha256 does not match the current slice {result['slice_id']}. "
                "Nothing was written. Read the current text first, then decide "
                "whether to write. Current section text: "
                f"{result['current_slice_content']!r}. "
                "Use memory_read to inspect the note, then update with "
                f"expected_sha256={result['current_slice_sha256']} if still needed."
            )
        if result.get("changed"):
            try:
                enqueue_sync(settings)
            except Exception:
                pass
        return MemoryUpsertResponse.model_validate(
            {
                "path": result["path"],
                "memory_id": result["memory_id"],
                "sha256": result["sha256"],
                "created": result["created"],
                "changed": result["changed"],
                "indexed": result.get("indexed", False),
            }
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_read(
        identity: Annotated[
            str,
            Field(
                min_length=1,
                max_length=500,
                description="Memory ID or vault-relative Markdown path.",
            ),
        ],
        slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional slice identifier or heading slug.",
            ),
        ] = None,
        max_chars: Annotated[
            int,
            Field(
                ge=100,
                le=200_000,
                description="Maximum characters to return in content.",
            ),
        ] = 24000,
        history: Annotated[
            bool,
            Field(
                description=(
                    "When true, return the list of saved old versions for this note, "
                    "newest first."
                ),
            ),
        ] = False,
        version: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description=(
                    "Optional history version ID from memory_read(history=true). "
                    "Returns that old note text, or only slice_id when given."
                ),
            ),
        ] = None,
        history_limit: Annotated[
            int,
            Field(
                ge=1,
                le=200,
                description="Maximum history entries to return when history=true.",
            ),
        ] = 50,
    ) -> dict[str, Any]:
        """Read one full canonical memory note, a single slice, or note history as unmasked text."""
        payload = read_note_by_identity(
            settings,
            identity,
            slice_id=slice_id,
            history=history,
            version=version,
            history_limit=history_limit,
        )
        if history:
            return payload
        content = str(payload.get("content") or "")
        truncated = len(content) > max_chars
        if truncated:
            payload["content"] = content[:max_chars]
        payload["truncated"] = truncated
        return payload

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_restore(
        identity: Annotated[
            str,
            Field(
                min_length=1,
                max_length=500,
                description="Memory ID or vault-relative Markdown path.",
            ),
        ],
        version: Annotated[
            str,
            Field(
                min_length=1,
                max_length=200,
                description="History version ID from memory_read(history=true).",
            ),
        ],
        expected_sha256: Annotated[
            str,
            Field(
                pattern=r"^[a-f0-9]{64}$",
                description="Required current doc_sha256 (or slice_sha256 for section restore).",
            ),
        ],
        slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional slice identifier to restore only one section.",
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Restore a complete canonical note or one section from a saved history version.

        Writes through the standard note history step, so an undo can also be undone.
        Queues an automatic sync when the note changes.
        """
        result = restore_memory_note(
            settings,
            identity=identity,
            version=version,
            expected_sha256=expected_sha256,
            slice_id=slice_id,
        )
        sync_job_id: str | None = None
        if result.get("changed"):
            try:
                job = enqueue_sync(settings)
                sync_job_id = job.job_id
            except Exception:
                sync_job_id = None
        note = read_note_by_identity(settings, str(result["path"]))
        return {**note_masker(str(note["content"]))(result), "sync_job_id": sync_job_id}

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_remember(
        claim: Annotated[
            str,
            Field(
                min_length=1,
                max_length=100_000,
                description="Durable claim text to save.",
            ),
        ],
        topic: Annotated[
            str,
            Field(
                min_length=1,
                max_length=200,
                description="Note title and topic for the claim.",
            ),
        ],
        kind: Annotated[
            Literal["fact", "preference", "procedure", "decision", "state", "episode"] | None,
            Field(
                description=(
                    "Optional slice kind. A new section uses 'fact' when you omit "
                    "the kind. A replace keeps the kind of the old section."
                )
            ),
        ] = None,
        mode: Annotated[
            Literal["append", "replace", "supersede"] | None,
            Field(
                description=(
                    "Optional write mode. 'append' adds a new section. 'replace' "
                    "rewrites one section and requires expected_sha256. "
                    "'supersede' adds a new section and marks the old section "
                    "superseded. Without a mode, state, preference, and procedure "
                    "use replace; other kinds use append."
                )
            ),
        ] = None,
        heading: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional section heading inside the topic note.",
            ),
        ] = None,
        evidence: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=500,
                description="Optional external evidence reference.",
            ),
        ] = None,
        domain: Annotated[
            str,
            Field(
                min_length=1,
                max_length=100,
                description="Memory domain for a new topic note.",
            ),
        ] = "work",
        supersedes_slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description=(
                    "Optional prior slice identifier in the same note. This claim "
                    "supersedes it. This value selects mode 'supersede'."
                ),
            ),
        ] = None,
        expected_sha256: Annotated[
            str | None,
            Field(
                pattern=r"^[a-f0-9]{64}$",
                description=(
                    "Current slice_sha256 (or note doc_sha256). Mode 'replace' "
                    "requires it. Get it from memory_read or from a rejected call."
                ),
            ),
        ] = None,
        slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description=(
                    "Optional target slice identifier. Without a mode, this value "
                    "selects mode 'replace'."
                ),
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Save one durable claim to a section of a canonical Markdown note.

        The result field `mode` gives the applied mode. A replace without a
        current expected_sha256 writes nothing and returns `applied: false`
        with `current_slice_content` and `current_slice_sha256`. Read the
        current text first, then decide whether to write. Every update saves
        the old text in the note history.
        """
        from .slices import remember_slice

        result = remember_slice(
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
            mode=mode,
        )
        sync_job_id: str | None = None
        if result.get("changed"):
            try:
                job = enqueue_sync(settings)
                sync_job_id = job.job_id
            except Exception:
                sync_job_id = None
        note = read_note_by_identity(settings, str(result["path"]))
        return {**note_masker(str(note["content"]))(result), "sync_job_id": sync_job_id}

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_feedback(
        memory_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Target memory identifier.",
            ),
        ] = None,
        signal: Annotated[
            Literal[
                "used",
                "validated",
                "confirmed",
                "helpful",
                "contradicted",
                "stale",
            ]
            | None,
            Field(
                description=(
                    "Feedback outcome signal. Only a user can pin a memory, "
                    "with the ai-memory-pin command."
                ),
            ),
        ] = None,
        reason: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=1000,
                description="Short factual reason for the feedback.",
            ),
        ] = None,
        evidence_uri: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=500,
                description=(
                    "External evidence URI, file path, or command output reference. "
                    "Every signal except used and helpful requires it."
                ),
            ),
        ] = None,
        slice_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional slice identifier inside the target memory.",
            ),
        ] = None,
        content_sha256: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=128,
                description=(
                    "Optional digest of the text the agent read (slice_sha256 or "
                    "doc_sha256 from memory_recall or memory_read). When the note "
                    "changed since that read, the mark is stored for the read text."
                ),
            ),
        ] = None,
        session_id: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional session identifier for episode deduplication.",
            ),
        ] = None,
        items: Annotated[
            list[dict[str, Any]] | None,
            Field(
                description="Optional batch of feedback items to record in one call.",
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Record immediate validation or correction feedback for a memory."""
        from .feedback import record_feedback, resolve_digest_for_feedback

        def _record_one(
            *,
            item_memory_id: str | None,
            item_signal: str | None,
            item_reason: str | None,
            item_evidence_uri: str | None,
            item_slice_id: str | None,
            item_content_sha256: str | None,
            item_session_id: str | None,
        ) -> dict[str, Any]:
            if not item_memory_id or not item_signal:
                raise ValueError(
                    "Provide memory_id and signal for each feedback entry."
                )
            norm_signal = str(item_signal).strip().casefold()
            if norm_signal in {"pin", "unpin"}:
                # An agent can claim any actor, so pin is not trusted here.
                raise ValueError(
                    "The memory_feedback tool cannot pin or unpin a memory. "
                    "A user must run the ai-memory-pin command."
                )
            if norm_signal == "superseded":
                raise ValueError(
                    "The memory_feedback tool does not record 'superseded'. "
                    "Supersede a claim in Markdown frontmatter or with memory_remember."
                )
            # These signals need an external evidence_uri. A free-text reason
            # is never evidence.
            if norm_signal in {
                "validated",
                "confirmed",
                "contradicted",
                "stale",
            }:
                evidence_text = item_evidence_uri
            else:
                evidence_text = item_evidence_uri or item_reason
            # An unknown memory ID raises here, before the server records it.
            target = read_note_by_identity(settings, str(item_memory_id))
            contents = [str(target["content"])]
            resolved_hash: str | None = None
            is_current_text = True
            if item_content_sha256:
                resolved_hash, is_current_text, item_slice_id = resolve_digest_for_feedback(
                    settings,
                    target_id=str(target["memory_id"]),
                    slice_id=item_slice_id,
                    digest=str(item_content_sha256),
                )
            elif item_slice_id:
                # An unknown slice raises here. One slice has one stored ID.
                part = read_memory_note(
                    settings,
                    memory_id=str(target["memory_id"]),
                    slice_id=item_slice_id,
                )
                # In a note with sections, the preface ID opens the complete note.
                part = part if "slice_id" in part else part.get("preface")
                if part is None:
                    raise ValueError(
                        f"The note {target['memory_id']!r} has no text above its first section."
                    )
                item_slice_id = str(part["slice_id"])
            rollup = record_feedback(
                settings,
                target_id=str(target["memory_id"]),
                outcome=str(item_signal),
                slice_id=item_slice_id,
                content_hash=resolved_hash,
                evidence=evidence_text,
                reason=item_reason,
                session_id=item_session_id,
                actor="agent",
            )
            out_dict = asdict(rollup)
            out_dict.pop("hash_states", None)
            if item_content_sha256 and not is_current_text:
                out_dict["applied_to_current_text"] = False
                out_dict["recorded_content_hash"] = resolved_hash
                out_dict["note"] = (
                    "The target text changed after the digest you read. "
                    "This feedback was stored for the earlier text you read, "
                    "not the current text."
                )
            return note_masker(*contents)(out_dict)

        if items is not None:
            if not items:
                raise ValueError("items must contain at least one feedback entry.")
            results: list[dict[str, Any]] = []
            for number, entry in enumerate(items, 1):
                try:
                    result = _record_one(
                        item_memory_id=entry.get("memory_id") or entry.get("target_id"),
                        item_signal=entry.get("signal") or entry.get("outcome"),
                        item_reason=entry.get("reason"),
                        item_evidence_uri=entry.get("evidence_uri")
                        if "evidence_uri" in entry
                        else entry.get("evidence"),
                        item_slice_id=entry.get("slice_id"),
                        item_content_sha256=entry.get("content_sha256")
                        or entry.get("slice_sha256")
                        or entry.get("sha256"),
                        item_session_id=entry.get("session_id", session_id),
                    )
                except (ValueError, LookupError, FileNotFoundError) as exc:
                    raise ValueError(
                        f"Item {number} of {len(items)} failed: {exc} "
                        f"The server recorded the {number - 1} items before it and "
                        "no item after it. Send only the remaining items again."
                    ) from exc
                results.append(result)
            return {"count": len(results), "results": results}

        return _record_one(
            item_memory_id=memory_id,
            item_signal=signal,
            item_reason=reason,
            item_evidence_uri=evidence_uri,
            item_slice_id=slice_id,
            item_content_sha256=content_sha256,
            item_session_id=session_id,
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_briefing(
        scope: Annotated[
            str,
            Field(
                min_length=1,
                max_length=200,
                description="Global or scoped briefing name.",
            ),
        ] = "global",
    ) -> dict[str, Any]:
        """Read the bounded startup briefing for global or scoped context."""
        from .briefing import read_briefing

        normalized = scope.strip()
        target_scope = None if normalized.casefold() == "global" else normalized
        return read_briefing(settings, scope=target_scope)

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_artifact_read(
        reference: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Exact artifact URI.",
            ),
        ] = None,
        artifact_uri: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=200,
                description="Optional alias for reference.",
            ),
        ] = None,
        cursor: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=500,
                description="Optional opaque keyset cursor.",
            ),
        ] = None,
        direction: Annotated[
            Literal["before", "after", "around"],
            Field(description="Context direction."),
        ] = "around",
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=200,
                description="Maximum ordered artifact records.",
            ),
        ] = 50,
        include_payload: Annotated[
            bool,
            Field(description="Return the exact focus payload only."),
        ] = False,
        include_secrets: Annotated[
            bool,
            Field(
                description=(
                    "When false, the tool masks secret-like values. "
                    "Set true only when the user asks for the value."
                ),
            ),
        ] = False,
    ) -> ArtifactReadResponse:
        """Read ordered raw context from one stable artifact citation."""
        if reference and artifact_uri and reference != artifact_uri:
            raise ValueError(
                "Provide matching reference and artifact_uri values, or provide only one."
            )
        resolved_reference = reference or artifact_uri
        if not resolved_reference:
            raise ValueError("Provide reference or artifact_uri.")
        arguments = {
            "reference": resolved_reference,
            "cursor": cursor,
            "direction": direction,
            "limit": limit,
            "include_payload": include_payload,
            "include_secrets": include_secrets,
        }
        with QueryTrace(settings, arguments, "mcp", operation="memory_artifact_read") as trace:
            return trace.set_result(service.artifact_read(**arguments))

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    async def memory_sync(
        wait_seconds: Annotated[
            float,
            Field(
                ge=0.0,
                le=30.0,
                description="Optional seconds to wait for sync completion.",
            ),
        ] = 0.0,
    ) -> SyncJobResponse:
        """Update the derived indexes after canonical Markdown or artifact data changes."""
        job = await asyncio.to_thread(enqueue_sync, settings)
        if wait_seconds > 0.0 and job.state in {"queued", "running"}:
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                await asyncio.sleep(0.05)
                latest = await asyncio.to_thread(
                    sync_job_status, settings, job.job_id
                )
                if latest is not None:
                    job = latest
                    if job.state in {"completed", "failed"}:
                        break
        return job

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_status(
        compact: Annotated[
            bool,
            Field(description="Return a compact health summary when true."),
        ] = False,
    ) -> StatusResponse | dict[str, Any]:
        """Report source, index, graph, and runtime status."""
        status = service.status(include_quality=not compact)
        status.sync_job = sync_job_status(settings)
        if compact:
            return {
                "ok": status.ok,
                "warnings": list(status.warnings),
                "generation_id": status.generation.generation_id,
                "generation_consistent": status.generation.consistent,
                "index_available": status.index.available,
                "index_stale": status.index.stale,
                "documents": status.index.documents,
                "chunks": status.index.chunks,
                "artifact_db_available": status.artifact_database.available,
                "artifact_db_integrity": status.artifact_database.integrity,
                "active_artifacts": status.artifact_database.active_artifacts,
                "artifact_vector_available": status.artifact_vector.available,
                "artifact_vector_stale": status.artifact_vector.stale,
                "graph_available": status.graph.available,
                "graph_stale": status.graph.stale,
                "sync_job_state": (
                    status.sync_job.state if status.sync_job is not None else None
                ),
                "checked_at": status.checked_at,
            }
        return status

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def memory_sync_status(
        job_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")],
    ) -> SyncJobResponse | None:
        """Read a sync job result by its identifier."""
        return sync_job_status(settings, job_id)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI Memory MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
    )
    parser.add_argument(
        "--settings-json",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    loaded_settings: Settings | None = None
    if args.settings_json is not None:
        from .recall_worker import _deserialize_settings

        loaded_settings = _deserialize_settings(
            json.loads(args.settings_json.read_text(encoding="utf-8"))
        )
    create_server(loaded_settings).run(transport=args.transport)


if __name__ == "__main__":
    main()
