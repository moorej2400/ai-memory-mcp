from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import anyio
from anyio.streams.text import TextReceiveStream
from mcp import ClientSession, StdioServerParameters, types as mcp_types
from mcp.client.stdio import (
    _create_platform_compatible_process,
    _get_executable_command,
    _terminate_process_tree,
    get_default_environment,
)
from mcp.shared.message import SessionMessage

from .ann import ANN_BACKEND, tie_aware_candidate_recall_at_k
from .artifacts.identity import (
    artifact_id,
    artifact_uri as build_artifact_uri,
    parse_artifact_uri,
)
from .artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from .artifacts.models import ArtifactScope
from .artifacts.models import ArtifactBatchManifest, ArtifactEvent, ParsedArtifactBatch
from .artifacts.store import ArtifactStore
from .artifacts.vector_index import search_artifact_vectors
from . import constants
from .config import Settings
from .evidence_check import (
    RawArtifactRecord,
    contains_whole_value,
    find_response_leaks,
    has_affirmative_value,
    response_citation_map,
    response_execution_ok,
    strip_headings,
    verify_raw_provenance,
)
from .recall_worker import _serialize_settings
from .rerank import _selected_device_and_kwargs
from .service import MemoryService
from .models import RecallToolResponse, ScopeFilter, SyncJobResponse

SOURCE = "synthetic-chat"
SOURCE_INSTANCE = "real-world"
ANN_SMALL_CORPUS_THRESHOLD = 2_000
# Leave comfortable headroom below ARTIFACT_BATCH_MAX_BYTES for manifest framing.
DEFAULT_ARTIFACT_BATCH_TARGET_BYTES = constants.ARTIFACT_BATCH_MAX_BYTES // 4


@dataclass(frozen=True, slots=True)
class WorkloadProfile:
    filler_notes: int
    conversations: int
    messages_per_conversation: int
    meetings: int
    cues_per_meeting: int

    @property
    def artifact_events(self) -> int:
        return (
            self.conversations
            + self.conversations * self.messages_per_conversation
            + self.meetings * 2
            + self.meetings * self.cues_per_meeting
        )


def _benchmark_root() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "real-world"


def load_contract(root: Path | None = None) -> dict[str, Any]:
    contract_root = root or _benchmark_root()
    return json.loads((contract_root / "contract.json").read_text(encoding="utf-8"))


def profile_from_contract(contract: dict[str, Any], name: str) -> WorkloadProfile:
    try:
        value = contract["profiles"][name]
    except KeyError as exc:
        raise ValueError(f"Unknown benchmark profile: {name}") from exc
    profile = WorkloadProfile(**{key: int(item) for key, item in value.items()})
    if min(
        profile.filler_notes,
        profile.conversations,
        profile.messages_per_conversation,
        profile.meetings,
        profile.cues_per_meeting,
    ) <= 0:
        raise ValueError("Each real-world benchmark profile value must be positive.")
    return profile


def _note(
    memory_id: str,
    title: str,
    body: str,
    *,
    primary_kind: str = "decision",
    primary_id: str | None = None,
    status: str = "active",
    related_repos: tuple[str, ...] = (),
    related: tuple[str, ...] = (),
    supersedes: str | None = None,
    superseded_by: str | None = None,
) -> str:
    lines = [
        "---",
        "type: memory",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "root_scope: synthetic",
        "primary_scope:",
        f"  kind: {primary_kind}",
        f"  id: {primary_id or memory_id}",
        f"status: {status}",
        "created: 2026-01-01",
        "updated: 2026-06-01",
    ]
    if related_repos:
        lines.append(f"related_repos: [{', '.join(related_repos)}]")
    if related:
        lines.append("related:")
        lines.extend(f'  - "{item}"' for item in related)
    if supersedes:
        lines.append(f"supersedes: [{supersedes}]")
    if superseded_by:
        lines.append(f"superseded_by: {superseded_by}")
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    return "\n".join(lines)


def _target_notes() -> dict[str, str]:
    return {
        "Incidents/Lantern Cache.md": _note(
            "rw-lantern-incident",
            "Lantern cache incident",
            """
Incident LANTERN-248 reports error `FL-208` when a stale cache lease blocks a worker.
Release the expired lease, rebuild the cache pointer, and retry the job one time.
The recovery runbook contains the validation sequence.
""",
            primary_kind="ticket",
            primary_id="LANTERN-248",
            related_repos=("lantern",),
            related=("[[Runbooks/Lantern Recovery|Lantern recovery runbook]]",),
        ),
        "Runbooks/Lantern Recovery.md": _note(
            "rw-lantern-runbook",
            "Lantern recovery runbook",
            """
The runbook releases an expired lease before it rebuilds the cache pointer.
It then verifies one worker and retries the failed job one time.
""",
            primary_kind="reference",
            related_repos=("lantern",),
            related=("[[Incidents/Lantern Cache|Lantern cache incident]]",),
        ),
        "Reference/Tomato Sauce.md": _note(
            "rw-kitchen-tomato",
            "Tomato sauce ingredient",
            """
Use ripe tomatoes as the vegetable base for a rich pasta sauce.
Slow cooking concentrates their natural sweetness and produces a thick red sauce.
""",
            primary_kind="reference",
            primary_id="reference:tomato-sauce",
        ),
        "Repos/Cedar/Deployment Window.md": _note(
            "rw-cedar-window",
            "Cedar deployment window",
            "Cedar deploys on Tuesday at 09:00 UTC after the readiness review.",
            primary_kind="repository",
            primary_id="cedar",
            related_repos=("cedar",),
        ),
        "Repos/Harbor/Deployment Window.md": _note(
            "rw-harbor-window",
            "Harbor deployment window",
            "Harbor deploys on Thursday at 16:00 UTC after the readiness review.",
            primary_kind="repository",
            primary_id="harbor",
            related_repos=("harbor",),
        ),
        "Policies/Current Retention.md": _note(
            "rw-current-retention",
            "Current archive retention",
            "The current archive retention period is 180 days.",
            primary_kind="decision",
            primary_id="policy:archive-retention",
            supersedes="rw-old-retention",
        ),
        "Policies/Old Retention.md": _note(
            "rw-old-retention",
            "Retired archive retention",
            "The retired archive retention period was 30 days.",
            primary_kind="decision",
            primary_id="policy:archive-retention-v1",
            status="superseded",
            superseded_by="rw-current-retention",
        ),
        "Decisions/Studio Cooling.md": _note(
            "rw-studio-cooling",
            "Studio cooling threshold",
            """
The studio cooling fans start when the room reaches 27 degrees Celsius.
This decision came from a meeting with greetings, travel talk, and schedule discussion.
""",
            primary_kind="decision",
            primary_id="decision:studio-cooling",
        ),
    }


# Planted facts. Each answer is in one sentence that only the fact text holds,
# so a result counts only when the evidence shows the answer, not only the note.
_MACHINES = tuple(
    f"{name} {kind}"
    for kind in ("pump", "press", "kiln", "loom")
    for name in ("Falcon", "Juniper", "Marble", "Saffron", "Tundra", "Velvet")
)
_SITES = (
    "Arden", "Bexley", "Corrin", "Dunmore", "Elstow", "Farrow", "Gresham", "Hadley",
    "Ilford", "Jarrow", "Kelso", "Ludlow", "Marlow", "Norwood", "Oakham", "Penrith",
    "Quorn", "Ripley", "Selby", "Thirsk", "Upton", "Verwood", "Wetherby", "Yarrow",
)
_ROOMS = ("archive", "bakery", "chapel", "darkroom", "foundry", "greenhouse")
_KEY_HOLDERS = ("Avery", "Bram", "Celine", "Dario", "Eleni", "Farah")


def _probe_notes() -> dict[str, str]:
    """Write notes whose answer is late in a long section or in a linked note."""
    notes: dict[str, str] = {}
    for index, machine in enumerate(_MACHINES):
        routine = " ".join(
            f"Step {step} of the routine checks panel {step + index} and writes the result in the log."
            for step in range(1, 31)
        )
        notes[f"Equipment/{machine}.md"] = _note(
            f"rw-machine-{index}",
            machine,
            f"## Overview\n\nThe {machine} is in hall {index + 2}.\n\n## Operation\n\n{routine} "
            f"The {machine} shuts down at {410 + 7 * index} kilopascals.",
            primary_kind="reference",
        )
    for index, site in enumerate(_SITES):
        station = f"Station {chr(65 + index)}{index + 3}"
        notes[f"Sites/{site}.md"] = _note(
            f"rw-site-{index}",
            f"{site} site",
            f"The {site} site gets its water from [[{station}]].",
            primary_kind="reference",
            related=(f"[[{station}]]",),
        )
        notes[f"Stations/{station}.md"] = _note(
            f"rw-station-{index}",
            station,
            f"The operator on duty uses valve code VC-{620 + 11 * index}.",
            primary_kind="reference",
        )
        notes[f"Sites-Closed/{site}.md"] = _note(
            f"rw-closed-site-{index}",
            f"{site} closed annex",
            f"The {site} annex had a different water supply.",
            primary_kind="reference",
        )
    return notes


def probe_cases() -> list[dict[str, Any]]:
    """Return one question for each planted fact, with the answer text."""
    cases: list[dict[str, Any]] = []
    for index, machine in enumerate(_MACHINES):
        cases.append({
            "id": f"late-text-{index}",
            "query": f"At what pressure does the {machine} shut down?",
            "expected_any": [f"rw-machine-{index}"],
            "expected_text": f"{410 + 7 * index} kilopascals",
            "kind": "late-text",
        })
    for index, site in enumerate(_SITES):
        station = f"Station {chr(65 + index)}{index + 3}"
        cases.append({
            "id": f"linked-note-{index}",
            "query": f"What is the valve code of the station that supplies water to the {site} site?",
            "expected_any": [f"rw-station-{index}"],
            "expected_text": f"VC-{620 + 11 * index}",
            "bridge_source_id": f"rw-site-{index}",
            "bridge_target_text": station,
            "kind": "linked-note",
        })
        cases.append({
            "id": f"folder-{index}",
            "query": f"Where does the {site} water supply come from?",
            "scope": {"path_prefix": "Sites"},
            "expected_any": [f"rw-site-{index}"],
            "expected_text": station,
            "forbidden": [f"rw-closed-site-{item}" for item in range(len(_SITES))],
            "kind": "folder",
        })
    for index, room in enumerate(_ROOMS):
        cases.append({
            "id": f"chat-fact-{index}",
            "query": f"Who has the spare key for the {room}?",
            "expected_artifacts": [f"message:probe-message-{index}"],
            "expected_text": _KEY_HOLDERS[index],
            "kind": "chat-fact",
        })
    return cases


def _filler_note(index: int) -> tuple[str, str]:
    area = ("amber", "birch", "coral", "drift")[index % 4]
    memory_id = f"rw-filler-{index:05d}"
    path = f"Reference/Filler/{index:05d}.md"
    body = (
        f"Synthetic reference {index:05d} describes the {area} inventory cycle. "
        f"The cycle checks shelf group {index % 37:02d} and neutral sample {index:05d}."
    )
    if index % 3 == 0:
        # A near miss: the words of a planted question, and not the answer.
        machine = _MACHINES[index // 3 % len(_MACHINES)].split()[1]
        site = _SITES[index // 3 % len(_SITES)]
        body += (
            f"\n\n## Maintenance\n\nThe spare {machine} in bay {index} has a new pressure gauge. "
            "The team decides later when it can shut down for service."
            f"\n\n## Visits\n\nA visitor asked about the water at the {site} site. "
            "The answer is not in this record."
        )
    return path, _note(
        memory_id,
        f"Synthetic inventory reference {index:05d}",
        body,
        primary_kind="reference",
        primary_id=f"reference:filler-{index:05d}",
    )


def write_vault(root: Path, profile: WorkloadProfile) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=False)
    documents = _target_notes() | _probe_notes()
    documents.update(dict(_filler_note(index) for index in range(profile.filler_notes)))
    digest = hashlib.sha256()
    byte_count = 0
    for relative, content in sorted(documents.items()):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = content.encode("utf-8")
        path.write_bytes(encoded)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(encoded)
        byte_count += len(encoded)
    return {
        "documents": len(documents),
        "bytes": byte_count,
        "sha256": digest.hexdigest(),
    }


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _event(
    entity: str,
    external_id: str,
    occurred_at: str,
    text: str = "",
    *,
    parent: tuple[str, str] | None = None,
    sequence: int | None = None,
    reply_to: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "title": f"Synthetic {entity} {external_id}",
        "occurred_at": occurred_at,
        "content_format": "plain",
    }
    if text:
        payload["text"] = text
    if reply_to:
        payload["links"] = [
            {
                "relation": "reply-to",
                "target": {"entity": "message", "external_id": reply_to},
            }
        ]
    value: dict[str, Any] = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": entity,
        "operation": "upsert",
        "external_id": external_id,
        "source_updated_at": occurred_at,
        "payload": payload,
    }
    if parent:
        value["parent"] = {"entity": parent[0], "external_id": parent[1]}
    if sequence is not None:
        value["source_sequence"] = sequence
    return value


def _artifact_records(profile: WorkloadProfile) -> Iterable[dict[str, Any]]:
    yield _batch_manifest(
        f"real-world-{profile.conversations}-{profile.messages_per_conversation}-"
        f"{profile.meetings}-{profile.cues_per_meeting}",
        profile.artifact_events,
    )
    yield from _artifact_events(profile)


def _batch_manifest(batch_id: str, event_count: int) -> dict[str, Any]:
    return {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": batch_id,
        "source": SOURCE,
        "source_instance": SOURCE_INSTANCE,
        "observed_at": "2026-07-01T00:00:00Z",
        "event_count": event_count,
    }


def _artifact_events(profile: WorkloadProfile) -> Iterable[dict[str, Any]]:
    base = datetime(2026, 2, 1, tzinfo=timezone.utc)
    for conversation_index in range(profile.conversations):
        conversation_id = f"conversation-{conversation_index:04d}"
        timestamp = base + timedelta(days=conversation_index)
        yield _event("conversation", conversation_id, _iso(timestamp))
        for message_index in range(profile.messages_per_conversation):
            sequence = message_index + 1
            external_id = f"message-{conversation_index:04d}-{sequence:06d}"
            text = (
                "The group discusses lunch, travel, calendar changes, and a neutral "
                f"status update for sequence {sequence}."
            )
            if conversation_index == 1 and message_index == 7:
                external_id = "target-chat-message"
                text = (
                    "The approved opal checkpoint is CP-731. Keep this exact marker "
                    "with the release evidence."
                )
            if conversation_index == 0 and message_index % 3 == 1 and message_index // 3 < len(_ROOMS):
                probe = message_index // 3
                external_id = f"probe-message-{probe}"
                text = (
                    f"fyi the spare key for the {_ROOMS[probe]} is with "
                    f"{_KEY_HOLDERS[probe]} at desk {301 + 13 * probe}"
                )
            elif message_index % 11 == 5:
                text = f"did anyone lock the {_ROOMS[message_index % len(_ROOMS)]} last night? I lost my key"
            if conversation_index == 2 and message_index == 2:
                text = "Where can I buy apples for the weekend?"
            if conversation_index == 2 and message_index == 3:
                external_id = "target-fruit-link"
                text = "Here is the link to buy the fruit you like: https://fruit.example"
            if conversation_index > 2 and message_index % 97 == 0:
                text = (
                    "Here is a newer purchase link for an unrelated item: "
                    f"https://shop.example/item/{conversation_index}-{message_index}"
                )
            yield _event(
                "message",
                external_id,
                _iso(timestamp + timedelta(seconds=sequence)),
                text,
                parent=("conversation", conversation_id),
                sequence=sequence,
                reply_to=(
                    f"message-{conversation_index:04d}-{sequence - 1:06d}"
                    if conversation_index == 2 and message_index == 3
                    else None
                ),
            )
    meeting_base = datetime(2026, 5, 1, tzinfo=timezone.utc)
    for meeting_index in range(profile.meetings):
        meeting_id = f"meeting-{meeting_index:04d}"
        transcript_id = f"transcript-{meeting_index:04d}"
        timestamp = meeting_base + timedelta(days=meeting_index)
        yield _event("meeting", meeting_id, _iso(timestamp))
        yield _event(
            "transcript",
            transcript_id,
            _iso(timestamp),
            parent=("meeting", meeting_id),
        )
        for cue_index in range(profile.cues_per_meeting):
            sequence = cue_index + 1
            external_id = f"cue-{meeting_index:04d}-{sequence:06d}"
            text = (
                "The attendees discuss greetings, weather, schedules, and a neutral "
                f"follow-up item for sequence {sequence}."
            )
            if meeting_index == 1 and cue_index == 9:
                external_id = "target-meeting-cue"
                text = (
                    "The accepted silver signal is SG-419. Store the signal with the "
                    "meeting evidence."
                )
            yield _event(
                "transcript-cue",
                external_id,
                _iso(timestamp + timedelta(seconds=sequence)),
                text,
                parent=("transcript", transcript_id),
                sequence=sequence,
            )


def write_artifacts(path: Path, profile: WorkloadProfile) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("xb") as stream:
        for record in _artifact_records(profile):
            encoded = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            stream.write(encoded)
            digest.update(encoded)
            byte_count += len(encoded)
    return {
        "events": profile.artifact_events,
        "bytes": byte_count,
        "sha256": digest.hexdigest(),
    }


def _encode_jsonl(record: dict[str, Any]) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def write_artifact_batches(
    directory: Path,
    profile: WorkloadProfile,
    *,
    max_batch_bytes: int = DEFAULT_ARTIFACT_BATCH_TARGET_BYTES,
) -> dict[str, Any]:
    """Write artifact events into one or more valid JSONL batches <= max_batch_bytes."""
    if max_batch_bytes <= 0:
        raise ValueError("max_batch_bytes must be positive.")
    directory.mkdir(parents=True, exist_ok=True)
    base_id = (
        f"real-world-{profile.conversations}-{profile.messages_per_conversation}-"
        f"{profile.meetings}-{profile.cues_per_meeting}"
    )
    manifest_reserve = len(_encode_jsonl(_batch_manifest(f"{base_id}-part-999999", 99_999_999))) + 32
    if max_batch_bytes <= manifest_reserve:
        raise ValueError(
            f"max_batch_bytes ({max_batch_bytes}) is too small to hold a manifest header."
        )
    payload_limit = max_batch_bytes - manifest_reserve

    batch_paths: list[Path] = []
    current_lines: list[bytes] = []
    current_bytes = 0
    total_bytes = 0
    total_events = 0
    digest = hashlib.sha256()

    def _flush() -> None:
        nonlocal current_lines, current_bytes, total_bytes
        if not current_lines:
            return
        part_index = len(batch_paths) + 1
        batch_id = f"{base_id}-part-{part_index:04d}"
        header = _encode_jsonl(_batch_manifest(batch_id, len(current_lines)))
        path = directory / f"artifact-batch-{part_index:04d}.jsonl"
        with path.open("xb") as stream:
            stream.write(header)
            digest.update(header)
            total_bytes += len(header)
            for line in current_lines:
                stream.write(line)
                digest.update(line)
                total_bytes += len(line)
        batch_paths.append(path)
        current_lines = []
        current_bytes = 0

    for event in _artifact_events(profile):
        encoded = _encode_jsonl(event)
        if len(encoded) > payload_limit:
            raise ValueError(
                f"Single artifact event ({len(encoded)} bytes) exceeds batch budget ({payload_limit} bytes)."
            )
        if current_lines and current_bytes + len(encoded) > payload_limit:
            _flush()
        current_lines.append(encoded)
        current_bytes += len(encoded)
        total_events += 1
    _flush()

    return {
        "events": total_events,
        "bytes": total_bytes,
        "batches": len(batch_paths),
        "paths": [str(path) for path in batch_paths],
        "max_batch_bytes": max_batch_bytes,
        "sha256": digest.hexdigest(),
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(index, 0)]


def _directory_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _peak_resident_bytes() -> int | None:
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError, ValueError):
        return None
    return value if sys.platform == "darwin" else value * 1024


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _expected_ids(case: dict[str, Any]) -> set[str]:
    expected = set(case.get("expected_any", []))
    for value in case.get("expected_artifacts", []):
        entity, external_id = str(value).split(":", 1)
        expected.add(artifact_id(SOURCE, SOURCE_INSTANCE, entity, external_id))
    return expected


_CASE_EXTRA_REQUIREMENTS: dict[str, dict[str, Any]] = {
    # Contract asks for the recovery action after FL-208, not only the error code.
    "incident-error-remedy": {
        "required_text_any": (
            "Release the expired lease",
            "rebuild the cache pointer",
            "retry the job one time",
        ),
    },
    # Contract asks how the runbook relates to the cache incident.
    "graph-relationship": {
        "require_pair": ("rw-lantern-incident", "rw-lantern-runbook"),
    },
}


@dataclass(frozen=True, slots=True)
class BenchmarkFixtureTruth:
    """Canonical fixture metadata for scope leak and provenance verification."""

    documents: Mapping[str, dict[str, Any]]
    artifacts: Mapping[str, RawArtifactRecord]
    artifact_by_id: Mapping[str, RawArtifactRecord]
    artifact_meta_by_id: Mapping[str, dict[str, Any]]


def build_fixture_truth(
    vault_root: Path,
    artifact_db: Path,
) -> BenchmarkFixtureTruth:
    """Load canonical Markdown scope metadata and SQLite raw artifact rows."""
    import sqlite3

    from .index import document_scope_aliases
    from .text import parse_document

    documents: dict[str, dict[str, Any]] = {}
    for path in sorted(vault_root.rglob("*.md")):
        rel = path.relative_to(vault_root).as_posix()
        doc = parse_document(path, vault_root)
        aliases = document_scope_aliases(doc)
        documents[doc.memory_id] = {
            "memory_id": doc.memory_id,
            "path": rel,
            "status": str(doc.status or "active").strip().casefold(),
            "root_scope": str(doc.root_scope or "").strip().casefold(),
            "record_type": str(doc.record_type or "").strip().casefold(),
            "collection": str(doc.collection or "").strip().casefold(),
            "scope_kind": str(doc.scope_kind or "").strip().casefold(),
            "scope_id": str(doc.scope_id or "").strip().casefold(),
            "repository": frozenset(aliases["repository"]),
            "project": frozenset(aliases["project"]),
            "ticket": frozenset(aliases["ticket"]),
            "body": doc.body,
        }

    artifacts: dict[str, RawArtifactRecord] = {}
    artifact_by_id: dict[str, RawArtifactRecord] = {}
    artifact_meta_by_id: dict[str, dict[str, Any]] = {}
    if artifact_db.is_file():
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
        parent_map: dict[str, tuple[str | None, str | None]] = {}
        for row in rows:
            parent_map[str(row[0])] = (
                str(row[8]) if row[8] else None,
                str(row[9]) if row[9] else None,
            )
        entity_by_id = {str(row[0]): str(row[1]) for row in rows}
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
            rec = RawArtifactRecord(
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
            artifacts[uri] = rec
            artifact_by_id[aid] = rec
            ancestors: set[str] = {entity}
            cursor = parent_id
            seen: set[str] = {aid}
            while cursor and cursor not in seen:
                seen.add(cursor)
                anc_entity = entity_by_id.get(cursor)
                if anc_entity:
                    ancestors.add(anc_entity)
                cursor = parent_map.get(cursor, (None, None))[0]
            artifact_meta_by_id[aid] = {
                "source": rec.source,
                "source_instance": rec.source_instance,
                "entity": entity,
                "ancestor_entities": frozenset(ancestors),
            }
    return BenchmarkFixtureTruth(
        documents=documents,
        artifacts=artifacts,
        artifact_by_id=artifact_by_id,
        artifact_meta_by_id=artifact_meta_by_id,
    )


def _doc_matches_scope(doc: Mapping[str, Any], scope: Mapping[str, Any]) -> bool:
    if any(scope.get(k) for k in ("source_label", "source_instance", "artifact_kind")):
        return False
    status = str(scope.get("status", "active") or "active").strip().casefold()
    if status != "all" and doc["status"] != status:
        return False
    for key in ("root_scope", "record_type", "collection", "scope_kind", "scope_id"):
        expected = str(scope.get(key) or "").strip().casefold()
        if expected and doc[key] != expected:
            return False
    for key in ("repository", "project", "ticket"):
        expected = str(scope.get(key) or "").strip().casefold()
        if expected and expected not in doc[key]:
            return False
    prefix = str(scope.get("path_prefix") or "").strip().strip("/")
    if prefix:
        doc_path = str(doc["path"]).strip("/")
        if doc_path != prefix and not doc_path.startswith(f"{prefix}/"):
            return False
    return True


def _artifact_matches_scope(meta: Mapping[str, Any], scope: Mapping[str, Any]) -> bool:
    if any(
        scope.get(k)
        for k in (
            "repository",
            "project",
            "ticket",
            "path_prefix",
            "root_scope",
            "record_type",
            "collection",
            "scope_kind",
            "scope_id",
        )
    ):
        return False
    if scope.get("status") and str(scope["status"]).strip().casefold() not in ("active", "all"):
        return False
    if scope.get("source_label") and meta["source"] != scope["source_label"]:
        return False
    if scope.get("source_instance") and meta["source_instance"] != scope["source_instance"]:
        return False
    if scope.get("artifact_kind") and scope["artifact_kind"] not in meta["ancestor_entities"]:
        return False
    return True


def scope_leaks_for_response(
    packet: Any,
    case: Mapping[str, Any],
    truth: BenchmarkFixtureTruth | None = None,
) -> list[str]:
    """Return any memory/artifact IDs in ``packet`` that violate forbidden or scope rules."""
    leaks: list[str] = []
    forbidden = set(case.get("forbidden", []))
    if forbidden:
        leaks.extend(find_response_leaks(packet, restricted_ids=forbidden, check_restricted_paths=False))
    scope = case.get("scope") or {}
    evidence = list(getattr(packet, "evidence", None) or ())
    for item in evidence:
        ids = _item_named_ids(item)
        bad_forbidden = ids & forbidden
        if bad_forbidden:
            leaks.extend(sorted(bad_forbidden))
            continue
        if not scope or truth is None:
            continue
        is_raw = bool(getattr(item, "artifact_uri", None)) or (
            getattr(item, "evidence_class", "distilled") != "distilled"
        )
        mid = str(getattr(item, "memory_id", "") or "")
        if is_raw:
            meta = truth.artifact_meta_by_id.get(mid)
            if meta is None or not _artifact_matches_scope(meta, scope):
                leaks.append(mid or str(getattr(item, "artifact_uri", "unknown-raw")))
        else:
            doc = truth.documents.get(mid)
            if doc is None or not _doc_matches_scope(doc, scope):
                leaks.append(mid or "unknown-doc")
    return sorted(dict.fromkeys(leaks))


def _allows_historical_status(case: Mapping[str, Any] | None) -> bool:
    if not case:
        return False
    scope = case.get("scope") or {}
    return str(scope.get("status", "active")) in {"superseded", "archived"}


def _item_has_answer(
    text: str,
    expected_text: str = "",
    *,
    allow_historical_status: bool = False,
) -> bool:
    body = strip_headings(text)
    if not body:
        return False
    if not expected_text:
        return True
    if has_affirmative_value(body, expected_text):
        return True
    if allow_historical_status:
        # Superseded/retired status queries explicitly ask for the retired value
        # (e.g. "The retired archive retention period was 30 days."). Still reject
        # explicit negative directives such as "do not use" / "never".
        for line in body.splitlines():
            if not contains_whole_value(line, expected_text):
                continue
            if not any(
                neg in line.casefold()
                for neg in ("do not", "don't", "never", "avoid", " not ")
            ):
                return True
    return False


def _item_named_ids(item: Any) -> set[str]:
    ids: set[str] = set()
    if getattr(item, "memory_id", None):
        ids.add(str(item.memory_id))
    uris = [getattr(item, "artifact_uri", None)]
    if getattr(item, "evidence_class", None) != "distilled":
        uris.extend(getattr(item, "supporting_artifact_uris", ()) or ())
    for uri in uris:
        if isinstance(uri, str) and uri.startswith("artifact://"):
            try:
                ids.add(parse_artifact_uri(uri)[1])
            except ValueError:
                pass
    return ids


def _case_requirements_met(
    items: list[Any],
    case: Mapping[str, Any],
    *,
    relationships: Iterable[Any] = (),
    require_bridge: bool = False,
) -> bool:
    """Check case-specific answer and relationship/bridge requirements."""
    case_id = str(case.get("id") or "")
    extra = _CASE_EXTRA_REQUIREMENTS.get(case_id)
    if extra:
        required_any = extra.get("required_text_any")
        if required_any:
            expected = _expected_ids(dict(case))
            expected_items = [item for item in items if _item_named_ids(item) & expected]
            if not any(
                any(has_affirmative_value(item.text, phrase) for phrase in required_any)
                for item in expected_items
            ):
                return False
        pair = extra.get("require_pair")
        if pair:
            first_id, second_id = pair
            returned_ids = {ident for item in items for ident in _item_named_ids(item)}
            has_both_docs = first_id in returned_ids and second_id in returned_ids
            non_negated_bodies = [
                strip_headings(item.text)
                for item in items
                if _item_named_ids(item) & {first_id, second_id}
            ]
            has_substantive_link = any(
                ("runbook" in body.casefold() and "lease" in body.casefold())
                or ("incident" in body.casefold() and "runbook" in body.casefold())
                for body in non_negated_bodies
            )
            has_rel = any(
                (
                    getattr(rel, "source_memory_id", None) in {first_id, second_id}
                    and (
                        getattr(rel, "target_memory_id", None) in {first_id, second_id}
                        or "lantern" in str(getattr(rel, "target_label", "") or "").casefold()
                        or "lantern" in str(getattr(rel, "target_path", "") or "").casefold()
                    )
                )
                for rel in relationships
            )
            if not ((has_both_docs and has_substantive_link) or (has_rel and has_substantive_link)):
                return False
    if require_bridge and case.get("bridge_source_id"):
        bridge_id = str(case["bridge_source_id"])
        bridge_target = str(case.get("bridge_target_text") or "")
        station_ids = _expected_ids(dict(case))
        has_site_evidence = any(
            bridge_id in _item_named_ids(item)
            and (not bridge_target or has_affirmative_value(item.text, bridge_target))
            for item in items
        )
        has_bridge_rel = any(
            getattr(rel, "source_memory_id", None) == bridge_id
            and (
                getattr(rel, "target_memory_id", None) in station_ids
                or (
                    bridge_target
                    and bridge_target.casefold()
                    in str(getattr(rel, "target_label", "") or "").casefold()
                )
            )
            for rel in relationships
        )
        if not (has_site_evidence or has_bridge_rel):
            return False
    return True


def _raw_evidence_verified(
    packet: Any,
    items: list[Any],
    case: Mapping[str, Any],
    truth: BenchmarkFixtureTruth | None,
) -> bool:
    """Verify raw provenance, citations, author, time, and parent against canonical SQLite."""
    if truth is None:
        return True
    citation_map = response_citation_map(packet)
    expected = _expected_ids(dict(case))
    expected_text = str(case.get("expected_text") or "")
    raw_items = [
        item
        for item in items
        if getattr(item, "artifact_uri", None)
        or getattr(item, "evidence_class", "distilled") != "distilled"
    ]
    for item in raw_items:
        item_expected_text = expected_text if (_item_named_ids(item) & expected) else ""
        ok, _matched = verify_raw_provenance(
            item,
            truth.artifacts,
            citation_paths=citation_map,
            expected_text=item_expected_text,
        )
        if not ok:
            return False
    if case.get("expected_artifacts"):
        matched_expected = [item for item in raw_items if _item_named_ids(item) & expected]
        if not matched_expected:
            return False
    return True


def _shows_the_answer(
    evidence: Iterable[Any],
    case: dict[str, Any],
    *,
    relationships: Iterable[Any] = (),
    require_bridge: bool = False,
    packet: Any = None,
    truth: BenchmarkFixtureTruth | None = None,
) -> bool:
    """Return True when an expected result shows the answer and nothing leaks."""
    items = list(evidence)
    if {ident for item in items for ident in _item_named_ids(item)} & set(case.get("forbidden", [])):
        return False
    if packet is not None and truth is not None:
        if scope_leaks_for_response(packet, case, truth):
            return False
        if not _raw_evidence_verified(packet, items, case, truth):
            return False
    expected = _expected_ids(case)
    answer = case.get("expected_text", "")
    allow_historical = _allows_historical_status(case)
    if not any(
        bool(_item_named_ids(item) & expected)
        and _item_has_answer(item.text, answer, allow_historical_status=allow_historical)
        for item in items
    ):
        return False
    return _case_requirements_met(
        items,
        case,
        relationships=relationships,
        require_bridge=require_bridge,
    )


def compare_performance(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    maximum_ratio: float,
) -> dict[str, Any]:
    if (
        not isinstance(maximum_ratio, (int, float))
        or isinstance(maximum_ratio, bool)
        or not math.isfinite(maximum_ratio)
        or maximum_ratio <= 1
    ):
        raise ValueError("The maximum regression ratio must be a finite number greater than 1.")
    baseline_metrics = baseline.get("metrics", baseline)
    names = [
        "generation_seconds",
        "recall_p50_ms",
        "recall_p95_ms",
    ]
    if "mcp_recall_p95_ms" in metrics or "mcp_recall_p95_ms" in baseline_metrics:
        names.append("mcp_recall_p95_ms")
    ratios: dict[str, float] = {}
    failures: list[str] = []
    for name in names:
        if name not in metrics or name not in baseline_metrics:
            continue
        old = float(baseline_metrics[name])
        new = float(metrics[name])
        ratio = new / old if old > 0 else 1.0
        ratios[name] = ratio
        if ratio > maximum_ratio:
            failures.append(name)
    return {"maximum_ratio": maximum_ratio, "ratios": ratios, "failures": failures}


def _write_mcp_settings_file(settings: Settings, target: Path | None = None) -> Path:
    """Write serialized Settings for the benchmark MCP child process."""
    path = target or (settings.state_dir / "benchmark-server-settings.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_serialize_settings(settings), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _mcp_server_parameters(
    settings: Settings, settings_path: Path | None = None
) -> StdioServerParameters:
    """Build stdio launch parameters that pass Settings via --settings-json."""
    config_path = _write_mcp_settings_file(settings, settings_path)
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AI_MEMORY_")
    }
    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "ai_memory_mcp.server",
            "--transport",
            "stdio",
            "--settings-json",
            str(config_path),
        ],
        env=environment,
    )


def _validate_mcp_packet(
    payload: dict[str, Any],
    case: dict[str, Any],
    *,
    truth: BenchmarkFixtureTruth | None = None,
    require_bridge: bool = False,
) -> None:
    packet = RecallToolResponse.model_validate(payload)
    exec_ok, exec_detail = response_execution_ok(packet)
    if not exec_ok:
        raise RuntimeError(f"MCP returned an incomplete result for {case['id']}: {exec_detail}")
    top_items = packet.evidence[:5]
    returned = {ident for item in top_items for ident in _item_named_ids(item)}
    expected = _expected_ids(case)
    if expected and not expected & returned:
        raise RuntimeError(f"MCP missed the expected source for {case['id']}.")
    if returned & set(case.get("forbidden", [])):
        raise RuntimeError(f"MCP returned an excluded source for {case['id']}.")
    if truth is not None:
        leaks = scope_leaks_for_response(packet, case, truth)
        if leaks:
            raise RuntimeError(f"MCP leaked out-of-scope sources for {case['id']}: {leaks}")
    if expected:
        expected_items = [item for item in top_items if _item_named_ids(item) & expected]
        if not any(strip_headings(item.text) for item in expected_items):
            raise RuntimeError(f"MCP returned empty evidence text for {case['id']}.")
        expected_text = case.get("expected_text", "")
        allow_historical = _allows_historical_status(case)
        if expected_text and not any(
            _item_has_answer(
                item.text,
                expected_text,
                allow_historical_status=allow_historical,
            )
            for item in expected_items
        ):
            raise RuntimeError(f"MCP omitted the expected answer text for {case['id']}.")
        if not _case_requirements_met(
            top_items,
            case,
            relationships=packet.relationships,
            require_bridge=require_bridge,
        ):
            raise RuntimeError(f"MCP omitted required case evidence/bridge for {case['id']}.")
    if truth is not None and not _raw_evidence_verified(packet, top_items, case, truth):
        raise RuntimeError(f"MCP returned invalid raw provenance or citation for {case['id']}.")
    if case.get("expected_path") and not any(
        item.path.endswith(case["expected_path"]) for item in packet.citations
    ):
        raise RuntimeError(f"MCP returned an incorrect citation for {case['id']}.")
    citation_map = response_citation_map(packet)
    if case.get("expected_artifacts"):
        raw_top = [
            item
            for item in top_items
            if getattr(item, "artifact_uri", None) and (_item_named_ids(item) & expected)
        ]
        if not raw_top or not any(
            str(item.artifact_uri) in citation_map.get(item.memory_id, set())
            for item in raw_top
        ):
            raise RuntimeError(f"MCP returned an incorrect raw artifact citation for {case['id']}.")
    cited_ids = {item.memory_id for item in packet.citations} | {
        ident
        for item in top_items
        if item.memory_id in {c.memory_id for c in packet.citations}
        for ident in _item_named_ids(item)
    }
    if expected and not (expected & cited_ids):
        raise RuntimeError(f"MCP did not cite the expected source for {case['id']}.")
    if case.get("expected_warning") and not any(
        case["expected_warning"].casefold() in warning.casefold() for warning in packet.warnings
    ):
        raise RuntimeError(f"MCP omitted the required warning for {case['id']}.")


def _process_tree_resident_bytes(tracked_pids: Iterable[int] | None = None) -> int:
    """Return RSS of the current process plus the trees of ``tracked_pids`` only.

    When ``tracked_pids`` is provided, only those specific child PIDs and their
    descendants are summed alongside the current process, ignoring unrelated
    sibling/leftover child processes spawned by earlier tests. When
    ``tracked_pids`` is ``None`` (standalone call), all current children are
    included for backward compatibility.
    """
    import psutil

    root = psutil.Process()
    processes: list[Any] = [root]
    seen: set[int] = set()
    root_pid = getattr(root, "pid", None)
    if isinstance(root_pid, int):
        seen.add(root_pid)
    if tracked_pids is None:
        try:
            for child in root.children(recursive=True):
                child_pid = getattr(child, "pid", None)
                if isinstance(child_pid, int):
                    if child_pid in seen:
                        continue
                    seen.add(child_pid)
                processes.append(child)
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            pass
    else:
        for pid in list(tracked_pids):
            if pid in seen:
                continue
            try:
                proc = psutil.Process(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
                continue
            seen.add(pid)
            processes.append(proc)
            try:
                for desc in proc.children(recursive=True):
                    desc_pid = getattr(desc, "pid", None)
                    if isinstance(desc_pid, int):
                        if desc_pid in seen:
                            continue
                        seen.add(desc_pid)
                    processes.append(desc)
            except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
                continue
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            continue
    return total


@asynccontextmanager
async def _tracked_stdio_client(
    server: StdioServerParameters,
    tracked_pids: set[int],
):
    """Spawn a stdio MCP server and record its PID in ``tracked_pids`` while live."""
    read_stream_writer, read_stream = anyio.create_memory_object_stream(0)
    write_stream, write_stream_reader = anyio.create_memory_object_stream(0)
    command = _get_executable_command(server.command)
    env = (
        {**get_default_environment(), **server.env}
        if server.env is not None
        else get_default_environment()
    )
    try:
        process = await _create_platform_compatible_process(
            command=command,
            args=server.args,
            env=env,
            errlog=sys.stderr,
            cwd=server.cwd,
        )
    except OSError:
        await read_stream.aclose()
        await write_stream.aclose()
        await read_stream_writer.aclose()
        await write_stream_reader.aclose()
        raise
    pid = int(process.pid)
    tracked_pids.add(pid)

    async def stdout_reader() -> None:
        assert process.stdout is not None
        try:
            async with read_stream_writer:
                buffer = ""
                async for chunk in TextReceiveStream(
                    process.stdout,
                    encoding=server.encoding,
                    errors=server.encoding_error_handler,
                ):
                    lines = (buffer + chunk).split("\n")
                    buffer = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        try:
                            message = mcp_types.JSONRPCMessage.model_validate_json(line)
                        except Exception as exc:
                            await read_stream_writer.send(exc)
                            continue
                        await read_stream_writer.send(SessionMessage(message))
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async def stdin_writer() -> None:
        assert process.stdin is not None
        try:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    payload = session_message.message.model_dump_json(
                        by_alias=True, exclude_none=True
                    )
                    await process.stdin.send(
                        (payload + "\n").encode(
                            encoding=server.encoding,
                            errors=server.encoding_error_handler,
                        )
                    )
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async with anyio.create_task_group() as tg, process:
        tg.start_soon(stdout_reader)
        tg.start_soon(stdin_writer)
        try:
            yield read_stream, write_stream
        finally:
            tracked_pids.discard(pid)
            if process.stdin is not None:
                try:
                    await process.stdin.aclose()
                except Exception:
                    pass
            try:
                with anyio.fail_after(5.0):
                    await process.wait()
            except TimeoutError:
                await _terminate_process_tree(process)
            except ProcessLookupError:
                pass
            await read_stream.aclose()
            await write_stream.aclose()
            await read_stream_writer.aclose()
            await write_stream_reader.aclose()


def _reranker_device(reranker: str) -> str:
    return "none" if reranker == "none" else (_selected_device_and_kwargs(None)[0] or "cpu")


def _mcp_latencies(
    settings: Settings,
    cases: list[dict[str, Any]],
    repeats: int = 1,
    *,
    probe_queries: list[dict[str, Any]] | None = None,
    truth: BenchmarkFixtureTruth | None = None,
    probe_minimums: Mapping[str, float] | None = None,
    semantic_available: bool = True,
    semantic_only_probes: Iterable[str] = (),
) -> dict[str, Any]:
    """Measure serialized stdio requests through the supervised worker boundary."""

    async def measure() -> dict[str, Any]:
        parameters = _mcp_server_parameters(settings)
        values: list[float] = []
        concurrent_values: list[float] = []
        validated_count = 0
        mcp_probe_results: dict[str, list[bool]] = defaultdict(list)
        async with _tracked_stdio_client(parameters, tracked_pids) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                async def recall(
                    case: dict[str, Any],
                    *,
                    validate: bool = True,
                    bucket: list[float] | None = None,
                ) -> RecallToolResponse:
                    nonlocal validated_count
                    arguments = {
                        "query": case["query"],
                        "limit": 5,
                        **case.get("scope", {}),
                    }
                    started = time.perf_counter()
                    result = await session.call_tool("memory_recall", arguments)
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    values.append(elapsed_ms)
                    if bucket is not None:
                        bucket.append(elapsed_ms)
                    if result.isError or result.structuredContent is None:
                        raise RuntimeError(
                            "The serialized MCP benchmark request failed."
                        )
                    packet = RecallToolResponse.model_validate(result.structuredContent)
                    if validate:
                        _validate_mcp_packet(
                            result.structuredContent,
                            case,
                            truth=truth,
                            require_bridge=bool(case.get("bridge_source_id")),
                        )
                        validated_count += 1
                    else:
                        exec_ok, exec_detail = response_execution_ok(packet)
                        if not exec_ok:
                            raise RuntimeError(
                                f"MCP returned an incomplete result for {case['id']}: {exec_detail}"
                            )
                    return packet
                for _ in range(repeats):
                    for case in cases:
                        await recall(case)
                for case in probe_queries or ():
                    packet = await recall(case, validate=False)
                    if truth is not None:
                        leaks = scope_leaks_for_response(packet, case, truth)
                        if leaks:
                            raise RuntimeError(
                                f"MCP probe {case['id']} leaked out-of-scope sources: {leaks}"
                            )
                        if not _raw_evidence_verified(packet, packet.evidence[:5], case, truth):
                            raise RuntimeError(
                                f"MCP probe {case['id']} returned invalid raw provenance or citation."
                            )
                    passed_probe = _shows_the_answer(
                        packet.evidence[:5],
                        case,
                        relationships=packet.relationships,
                        require_bridge=bool(case.get("bridge_source_id")),
                        packet=packet,
                        truth=truth,
                    )
                    mcp_probe_results[str(case["kind"])].append(passed_probe)
                    validated_count += 1
                if probe_minimums:
                    sem_only = set(semantic_only_probes)
                    for kind, minimum in probe_minimums.items():
                        if not semantic_available and kind in sem_only:
                            continue
                        kind_values = mcp_probe_results.get(kind)
                        if kind_values and statistics.mean(kind_values) < minimum:
                            raise RuntimeError(
                                f"MCP probe answer rate for {kind} ({statistics.mean(kind_values):.3f}) "
                                f"fell below {minimum:.3f}."
                            )
                # Exercise the real pool with overlapping accepted requests. These
                # calls use the same quality checks as sequential cold/warm calls.
                await asyncio.gather(
                    *(
                        recall(case, bucket=concurrent_values)
                        for case in cases[: settings.recall_worker_count]
                    )
                )
                intake_case = {
                    "id": "active-intake", "query": "durable horizon marker",
                    "expected_artifacts": ["message:active-intake-message"],
                    "expected_text": "HL-733",
                    "scope": {"source_label": SOURCE, "source_instance": SOURCE_INSTANCE, "artifact_kind": "message"},
                }
                events = [ArtifactEvent.model_validate(_event(
                    "message", "active-intake-message", "2026-06-01T00:00:00Z",
                    "The durable horizon marker is HL-733. Keep the release instructions.",
                    parent=("conversation", "conversation-0000"),
                ))]
                batch = ParsedArtifactBatch(
                    manifest=ArtifactBatchManifest.model_validate({
                        "schema": "ai-memory/artifact-batch@1", "record": "batch",
                        "batch_id": "active-intake-probe", "source": SOURCE, "source_instance": SOURCE_INSTANCE,
                        "observed_at": "2026-06-01T01:00:00Z", "event_count": 1,
                    }), events=events, input_sha256="a" * 64,
                )
                # Intake and a real query overlap. Then test the new canonical
                # message while semantic publication still has the old watermark.
                async def during_intake():
                    result = await session.call_tool("memory_recall", {"query": cases[0]["query"], "limit": 5})
                    packet = RecallToolResponse.model_validate(result.structuredContent)
                    if (
                        result.isError
                        or packet.execution == "failed"
                        or not any(
                            (_item_named_ids(e) & _expected_ids(cases[0]))
                            and _item_has_answer(e.text, cases[0].get("expected_text", ""))
                            for e in packet.evidence
                        )
                    ):
                        raise RuntimeError("MCP lost known evidence during artifact intake.")
                intake_started = time.perf_counter()
                await asyncio.gather(asyncio.to_thread(ArtifactStore(settings).apply_batch, batch), during_intake())
                updated_truth = (
                    build_fixture_truth(settings.memory_root, settings.artifact_db)
                    if truth is not None
                    else None
                )
                arguments = {"query": intake_case["query"], "limit": 5, **intake_case["scope"]}
                lagged = await session.call_tool("memory_recall", arguments)
                packet = RecallToolResponse.model_validate(lagged.structuredContent)
                expected_intake = _expected_ids(intake_case)
                lagged_hit = any(
                    (_item_named_ids(e) & expected_intake)
                    and _item_has_answer(e.text, "HL-733")
                    for e in packet.evidence
                )
                lagged_prov_ok = _raw_evidence_verified(
                    packet, packet.evidence[:5], intake_case, updated_truth
                )
                if (
                    lagged.isError
                    or packet.execution != "partial"
                    or packet.coverage.artifact_semantic_lag < 1
                    or not lagged_hit
                    or not lagged_prov_ok
                ):
                    raise RuntimeError("MCP did not expose fresh raw evidence during semantic lag.")
                synced = await session.call_tool("memory_sync", {})
                sync_payload = (
                    synced.structuredContent
                    if synced.structuredContent is not None
                    else (json.loads(synced.content[0].text) if synced.content else None)
                )
                if synced.isError or not sync_payload:
                    raise RuntimeError("MCP failed to schedule the active-intake refresh.")
                job = SyncJobResponse.model_validate(sync_payload if "job_id" in sync_payload else sync_payload["result"])
                # A queued refresh is not publication; read the worker result
                # before checking whether semantic lag has closed.
                deadline = time.monotonic() + 60
                sync_load_started = time.perf_counter()
                while job.state in ("queued", "running") and time.monotonic() < deadline:
                    await session.call_tool("memory_recall", {"query": cases[0]["query"], "limit": 5})
                    await asyncio.sleep(0.1)
                    status = await session.call_tool("memory_sync_status", {"job_id": job.job_id})
                    status_payload = (
                        status.structuredContent
                        if status.structuredContent is not None
                        else (json.loads(status.content[0].text) if status.content else None)
                    )
                    if status.isError or not status_payload:
                        raise RuntimeError("MCP failed to read the active-intake refresh.")
                    job = SyncJobResponse.model_validate(status_payload if "job_id" in status_payload else status_payload["result"])
                if job.state != "completed" or job.result is None or not job.result.ok:
                    raise RuntimeError("MCP failed the active-intake refresh.")
                sync_under_load_ms = (time.perf_counter() - sync_load_started) * 1000
                refreshed = await session.call_tool("memory_recall", arguments)
                _validate_mcp_packet(refreshed.structuredContent, intake_case, truth=updated_truth)
                intake_ms = (time.perf_counter() - intake_started) * 1000
        return {
            "latencies_ms": values,
            "concurrent_latencies_ms": concurrent_values,
            "validated_queries": validated_count,
            "active_intake_checks": 3,
            "active_intake_refresh_ms": intake_ms,
            "sync_under_load_ms": sync_under_load_ms,
            "probe_answer_rate": {
                kind: statistics.mean(vals)
                for kind, vals in sorted(mcp_probe_results.items())
            },
        }

    tracked_pids: set[int] = set()
    stop = threading.Event()
    peak = _process_tree_resident_bytes(tracked_pids)
    sampling_errors: list[Exception] = []
    def sample():
        nonlocal peak
        try:
            while not stop.wait(.02):
                peak = max(peak, _process_tree_resident_bytes(tracked_pids))
        except Exception as exc:
            sampling_errors.append(exc)
    sampler = threading.Thread(target=sample, name="benchmark-memory", daemon=True)
    sampler.start()
    try:
        result = asyncio.run(measure())
    finally:
        stop.set()
        sampler.join()
    if sampling_errors:
        raise RuntimeError("The process-tree memory measurement was incomplete.") from sampling_errors[0]
    result["process_tree_peak_resident_bytes"] = peak
    result["memory_sample_interval_ms"] = 20
    return result


def run_benchmark(
    run_dir: Path,
    *,
    profile_name: str = "standard",
    embedding_provider: str = "auto",
    reranker: str = constants.DEFAULT_RERANKER,
    model_host: str = constants.MODEL_HOST_MODE,
    repeats: int = 3,
    enforce_quality: bool = True,
    baseline_path: Path | None = None,
    maximum_regression_ratio: float = 1.5,
    query_log_content: bool = False,
) -> dict[str, Any]:
    if repeats <= 0:
        raise ValueError("The repeat count must be positive.")
    contract = load_contract()
    profile = profile_from_contract(contract, profile_name)
    run_dir.mkdir(parents=True, exist_ok=False)
    vault_metrics = write_vault(run_dir / "vault", profile)
    batches_dir = run_dir / "artifact-batches"
    artifact_metrics = write_artifact_batches(batches_dir, profile)
    settings = Settings(
        memory_root=run_dir / "vault",
        state_dir=run_dir / "state",
        graph_path=run_dir / "graph.json",
        embedding_provider=embedding_provider,
        artifact_db=run_dir / "artifacts.sqlite3",
        artifact_objects_dir=run_dir / "objects",
        artifact_backup_dir=run_dir / "backups",
        query_log_content=query_log_content,
        reranker=reranker,
        model_host=model_host,
    )

    started = time.perf_counter()
    total_accepted = 0
    for batch_path_str in artifact_metrics["paths"]:
        with Path(batch_path_str).open("rb") as stream:
            batch = read_artifact_batch(
                stream, max_bytes=constants.ARTIFACT_BATCH_MAX_BYTES
            )
        receipt = ingest_artifact_batch(settings, batch)
        total_accepted += receipt.accepted
    intake_seconds = time.perf_counter() - started
    if total_accepted != profile.artifact_events:
        raise RuntimeError("The real-world artifact intake count is incorrect.")

    service = MemoryService(settings)
    started = time.perf_counter()
    sync = service.sync()
    generation_seconds = time.perf_counter() - started
    if not sync.ok or sync.index is None:
        raise RuntimeError("The real-world benchmark generation did not publish.")
    status = service.status()
    embedding_name = status.index.embedding_provider or "unknown"
    semantic_available = embedding_name != "hashed"
    truth = build_fixture_truth(settings.memory_root, settings.artifact_db)
    cases = [
        case
        for case in contract["cases"]
        if semantic_available or not case.get("requires_semantic")
    ]

    # Measure cold start on a fresh MemoryService BEFORE warm recall or vector checks.
    cold_service = MemoryService(settings)
    cold_started = time.perf_counter()
    cold_service.recall(cases[0]["query"], limit=5, **cases[0].get("scope", {}))
    cold_recall_ms = (time.perf_counter() - cold_started) * 1000
    del cold_service

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    reciprocal_ranks: list[float] = []
    provider_latencies: dict[str, list[float]] = defaultdict(list)
    recall_at_5 = scope_leaks = citation_failures = 0
    tag_results: dict[str, list[bool]] = defaultdict(list)
    ann_recall_values: list[float] = []
    ann_incomplete = 0
    ann_empty_reference = 0
    ann_observed_backends: set[str] = set()
    markdown_vector_recall_values: list[float] = []
    markdown_vector_empty_reference = 0
    markdown_vector_backends: set[str] = set()
    exact_settings = replace(
        settings,
        vector_max_vectors=min(
            5_000_000,
            max(
                settings.vector_max_vectors,
                sync.artifact_index.bursts if sync.artifact_index else 0,
            ),
        ),
        vector_max_seconds=120.0,
    )
    for case in cases:
        if not case.get("expected_artifacts"):
            continue
        raw_scope = case.get("scope", {})
        kind = raw_scope.get("artifact_kind")
        scope = ArtifactScope(
            source=raw_scope.get("source_label"),
            source_instance=raw_scope.get("source_instance"),
            entities=(kind,) if kind else (),
        )
        approximate = search_artifact_vectors(
            settings, case["query"], scope, 10
        )
        exact = search_artifact_vectors(
            exact_settings, case["query"], scope, 10, force_exact=True
        )
        if exact.budget_exhausted:
            ann_incomplete += 1
            continue
        if approximate.backend:
            ann_observed_backends.add(str(approximate.backend))
        if not exact.hits or not approximate.hits:
            ann_empty_reference += 1
            ann_recall_values.append(0.0)
            continue
        ann_recall_values.append(
            tie_aware_candidate_recall_at_k(
                [(hit.segment_id or hit.artifact_uri, hit.score) for hit in exact.hits],
                [(hit.segment_id or hit.artifact_uri, hit.score) for hit in approximate.hits],
                10,
            )
        )

    # Also measure Markdown vector candidate recall (approximate vs exact) on planted Markdown cases.
    from .text import cosine_sparse
    from .generation import load_current_generation

    md_engine = service._engine_for_generation(load_current_generation(settings))
    md_store = md_engine.index if md_engine is not None else None
    md_provider = md_engine.provider if md_engine is not None else None
    if md_store is None or md_provider is None:
        raise RuntimeError("Markdown vector index is unavailable for real-world benchmark.")
    for case in cases:
        if not case.get("expected_any") or case.get("no_answer"):
            continue
        raw_scope = case.get("scope", {})
        md_scope = ScopeFilter(
            repository=raw_scope.get("repository"),
            project=raw_scope.get("project"),
            ticket=raw_scope.get("ticket"),
            status=str(raw_scope.get("status", "active")),
            path_prefix=raw_scope.get("path_prefix"),
        )
        qvec = md_provider.embed(case["query"])
        approx_rows, approx_backend = md_store.vector_candidates(md_scope, qvec, 10)
        exact_rows, _exact_backend = md_store._exact_vector_candidates(md_scope, qvec, 10)
        markdown_vector_backends.add(str(approx_backend))
        approx_scored = sorted(
            (
                (str(row["chunk_id"]), cosine_sparse(qvec, vec))
                for row, vec in approx_rows
            ),
            key=lambda item: (-item[1], item[0]),
        )[:10]
        exact_scored = sorted(
            (
                (str(row["chunk_id"]), cosine_sparse(qvec, vec))
                for row, vec in exact_rows
            ),
            key=lambda item: (-item[1], item[0]),
        )[:10]
        if not exact_scored or not approx_scored:
            markdown_vector_empty_reference += 1
            markdown_vector_recall_values.append(0.0)
            continue
        markdown_vector_recall_values.append(
            tie_aware_candidate_recall_at_k(exact_scored, approx_scored, 10)
        )

    from .freshness import reconcile_markdown

    markdown_semantic_candidates_total = 0
    markdown_semantic_queries_with_hits = 0
    markdown_semantic_queries_checked = 0

    for repeat in range(repeats):
        for case in cases:
            reconcile_markdown(settings)
            started = time.perf_counter()
            packet = service.recall(case["query"], limit=5, **case.get("scope", {}))
            elapsed = (time.perf_counter() - started) * 1000
            latencies.append(elapsed)
            exec_ok, _exec_detail = response_execution_ok(packet)
            returned = [item.memory_id for item in packet.evidence]
            expected = _expected_ids(case)
            if case.get("no_answer"):
                # Recall returns evidence, not a verdict. This case checks only leaks.
                passed, rank = exec_ok, None
            else:
                expected_text = case.get("expected_text", "")
                allow_historical = _allows_historical_status(case)
                ranks = [
                    index
                    for index, item in enumerate(packet.evidence, start=1)
                    if (_item_named_ids(item) & expected)
                    and _item_has_answer(
                        item.text,
                        expected_text,
                        allow_historical_status=allow_historical,
                    )
                ]
                rank = min(ranks) if ranks else None
                extra_ok = _case_requirements_met(
                    list(packet.evidence),
                    case,
                    relationships=packet.relationships,
                    require_bridge=bool(case.get("bridge_source_id")),
                )
                passed = exec_ok and rank is not None and rank <= 5 and extra_ok
                recall_at_5 += int(passed)
                reciprocal_ranks.append(1.0 / rank if (rank and extra_ok and exec_ok) else 0.0)
            leaks = scope_leaks_for_response(packet, case, truth)
            leaked = bool(leaks)
            scope_leaks += int(leaked)
            expected_path = case.get("expected_path")
            citation_ok = not expected_path or any(
                citation.path.endswith(expected_path) for citation in packet.citations
            )
            raw_ok = _raw_evidence_verified(packet, list(packet.evidence), case, truth)
            if case.get("expected_artifacts"):
                citation_map = response_citation_map(packet)
                raw_hits = [
                    item
                    for item in packet.evidence
                    if getattr(item, "artifact_uri", None) and (_item_named_ids(item) & expected)
                ]
                citation_ok = citation_ok and raw_ok and bool(raw_hits) and any(
                    str(item.artifact_uri) in citation_map.get(item.memory_id, set())
                    for item in raw_hits
                )
            else:
                citation_ok = citation_ok and raw_ok
            citation_failures += int(not citation_ok)
            warning_ok = not case.get("expected_warning") or any(
                case["expected_warning"].casefold() in warning.casefold()
                for warning in packet.warnings
            )
            final_pass = passed and not leaked and citation_ok and warning_ok
            for tag in case.get("tags", []):
                tag_results[tag].append(final_pass)
            if repeat == 0:
                results.append(
                    {
                        "id": case["id"],
                        "passed": final_pass,
                        "rank": rank,
                        "warning_ok": warning_ok,
                        "returned": returned,
                        "scope_leaks": leaks,
                        "latency_ms": round(elapsed, 3),
                    }
                )
            else:
                results[cases.index(case)]["passed"] &= final_pass
            log_path = settings.resolved_log_dir / "retrieval.jsonl"
            diagnostics = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])[
                "diagnostics"
            ]
            for provider, value in diagnostics.get("provider_latency_ms", {}).items():
                if isinstance(value, (int, float)):
                    provider_latencies[str(provider)].append(float(value))
            cand_counts = diagnostics.get("candidate_counts")
            if isinstance(cand_counts, dict) and "semantic" in cand_counts:
                markdown_semantic_queries_checked += 1
                sem_count = int(cand_counts.get("semantic") or 0)
                markdown_semantic_candidates_total += sem_count
                if sem_count > 0:
                    markdown_semantic_queries_with_hits += 1

    probe_results: dict[str, list[bool]] = defaultdict(list)
    probe_latencies: list[float] = []
    probe_scope_leaks = 0
    probe_citation_failures = 0
    probes = probe_cases()
    for case in probes:
        reconcile_markdown(settings)
        started = time.perf_counter()
        packet = service.recall(case["query"], limit=5, **case.get("scope", {}))
        elapsed = (time.perf_counter() - started) * 1000
        probe_latencies.append(elapsed)
        latencies.append(elapsed)
        leaks = scope_leaks_for_response(packet, case, truth)
        probe_scope_leaks += int(bool(leaks))
        raw_ok = _raw_evidence_verified(packet, list(packet.evidence), case, truth)
        probe_citation_failures += int(not raw_ok)
        exec_ok, _ = response_execution_ok(packet)
        probe_results[case["kind"]].append(
            exec_ok
            and _shows_the_answer(
                packet.evidence,
                case,
                relationships=packet.relationships,
                require_bridge=bool(case.get("bridge_source_id")),
                packet=packet,
                truth=truth,
            )
        )
    scope_leaks += probe_scope_leaks
    citation_failures += probe_citation_failures

    concurrent_cases = cases[: max(2, min(len(cases), settings.recall_worker_count * 2))]
    def _run_concurrent_case(item: dict[str, Any]) -> float:
        t0 = time.perf_counter()
        service.recall(item["query"], limit=5, **item.get("scope", {}))
        return (time.perf_counter() - t0) * 1000
    with ThreadPoolExecutor(max_workers=max(2, settings.recall_worker_count)) as pool:
        concurrent_latencies = list(pool.map(_run_concurrent_case, concurrent_cases))

    quality = contract["quality"]
    mcp_measurement = _mcp_latencies(
        settings,
        cases,
        repeats,
        probe_queries=probes,
        truth=truth,
        probe_minimums=quality["minimum_probe_answer_rate"],
        semantic_available=semantic_available,
        semantic_only_probes=quality.get("semantic_only_probe_kinds", ()),
    )
    mcp_latencies = mcp_measurement["latencies_ms"]
    reranker_device = _reranker_device(settings.reranker)
    burst_count = sync.artifact_index.bursts if sync.artifact_index else 0
    vector_backend_checked = True
    vector_backend_violation = False
    if burst_count > ANN_SMALL_CORPUS_THRESHOLD:
        if (
            status.artifact_vector.ann_backend != ANN_BACKEND
            or "exact-small-corpus" in ann_observed_backends
        ):
            vector_backend_violation = True
    total_eval_queries = len(cases) * repeats + len(probes)

    metrics = {
        "profile": profile_name,
        "embedding_provider": embedding_name,
        "embedding_model": status.index.embedding_model,
        "embedding_dimensions": status.index.semantic_dimensions,
        "ann_backend": status.artifact_vector.ann_backend,
        "ann_observed_backends": sorted(ann_observed_backends),
        "vector_backend_checked": vector_backend_checked,
        "markdown_vector_recall_at_10": (
            statistics.mean(markdown_vector_recall_values)
            if markdown_vector_recall_values
            else 0.0
        ),
        "markdown_vector_evaluations": len(markdown_vector_recall_values),
        "markdown_vector_backends": sorted(markdown_vector_backends),
        "markdown_semantic_queries_checked": markdown_semantic_queries_checked,
        "markdown_semantic_queries_with_hits": markdown_semantic_queries_with_hits,
        "markdown_semantic_candidates_total": markdown_semantic_candidates_total,
        "reranker": settings.reranker,
        "reranker_device": reranker_device,
        "ann_candidate_recall_at_10": (
            statistics.mean(ann_recall_values) if ann_recall_values else 0.0
        ),
        "ann_candidate_evaluations": len(ann_recall_values),
        "ann_candidate_incomplete": ann_incomplete,
        "ann_empty_reference": ann_empty_reference,
        "model_revision": "package-resolved",
        "tokenizer": (
            "baai/bge-base-en-v1.5" if embedding_name == "model2vec" else "hashed"
        ),
        "model_license": "MIT" if embedding_name == "model2vec" else "internal",
        "semantic_cases_executed": semantic_available,
        "cases": len(cases),
        "repeats": repeats,
        "pass_rate": statistics.mean(result["passed"] for result in results),
        "recall_at_5": recall_at_5 / len(reciprocal_ranks),
        "mrr": statistics.mean(reciprocal_ranks),
        "probe_answer_rate": {
            kind: statistics.mean(values) for kind, values in sorted(probe_results.items())
        },
        "mcp_probe_answer_rate": mcp_measurement.get("probe_answer_rate", {}),
        "probe_recall_p50_ms": statistics.median(probe_latencies),
        "scope_leakage_rate": scope_leaks / max(1, total_eval_queries),
        "citation_failure_rate": citation_failures / max(1, total_eval_queries),
        "intake_seconds": intake_seconds,
        "generation_seconds": generation_seconds,
        "refresh_events_per_second": (
            profile.artifact_events / generation_seconds
            if generation_seconds > 0
            else 0.0
        ),
        "recall_p50_ms": statistics.median(latencies),
        "recall_p95_ms": _percentile(latencies, 0.95),
        "recall_p99_ms": _percentile(latencies, 0.99),
        "mcp_recall_p50_ms": statistics.median(mcp_latencies),
        "mcp_recall_p95_ms": _percentile(mcp_latencies, 0.95),
        "mcp_recall_p99_ms": _percentile(mcp_latencies, 0.99),
        "mcp_transport_queries": len(mcp_latencies),
        "mcp_quality_validated_queries": mcp_measurement["validated_queries"],
        "process_tree_peak_resident_bytes": mcp_measurement["process_tree_peak_resident_bytes"],
        "memory_sample_interval_ms": mcp_measurement["memory_sample_interval_ms"],
        "active_intake_checks": mcp_measurement["active_intake_checks"],
        "active_intake_refresh_ms": mcp_measurement["active_intake_refresh_ms"],
        "sync_under_load_ms": mcp_measurement["sync_under_load_ms"],
        "cold_recall_ms": cold_recall_ms,
        "warm_recall_p50_ms": (
            statistics.median(latencies) if latencies else 0.0
        ),
        "warm_recall_p95_ms": (
            _percentile(latencies, 0.95) if latencies else 0.0
        ),
        "concurrent_recall_p50_ms": (
            statistics.median(concurrent_latencies) if concurrent_latencies else 0.0
        ),
        "concurrent_recall_p95_ms": (
            _percentile(concurrent_latencies, 0.95) if concurrent_latencies else 0.0
        ),
        "recall_queries_per_second": 1000.0 / statistics.mean(latencies),
        "per_layer_latency_ms": {
            provider: {
                "p50": statistics.median(values),
                "p95": _percentile(values, 0.95),
            }
            for provider, values in sorted(provider_latencies.items())
        },
        "corpus": {
            "markdown_documents": vault_metrics["documents"],
            "artifact_events": artifact_metrics["events"],
            "artifact_bursts": sync.artifact_index.bursts if sync.artifact_index else 0,
            "graph_nodes": status.graph.nodes,
            "graph_edges": status.graph.edges,
        },
        "storage_bytes": _directory_bytes(run_dir),
        "peak_resident_bytes": max(_peak_resident_bytes() or 0, mcp_measurement["process_tree_peak_resident_bytes"]),
        "resource_limits": {
            "query_log_content": settings.query_log_content,
            "audit_logging_enabled": settings.audit_logging_enabled,
            "vector_block_size": constants.VECTOR_BLOCK_SIZE,
            "vector_max_vectors": settings.vector_max_vectors,
            "vector_max_seconds": settings.vector_max_seconds,
            "ann_candidate_limit": constants.ANN_CANDIDATE_LIMIT,
            "worker_count": settings.recall_worker_count,
            "queue_capacity": settings.recall_queue_capacity,
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": {
                name: _package_version(name)
                for name in ("ai-memory-mcp", "model2vec", "numpy")
            },
        },
        "tag_pass_rate": {
            tag: statistics.mean(values) for tag, values in sorted(tag_results.items())
        },
    }
    quality_failures = []
    if metrics["pass_rate"] < quality["minimum_pass_rate"]:
        quality_failures.append("pass_rate")
    semantic_only_probes = set(quality.get("semantic_only_probe_kinds", ()))
    quality_failures.extend(
        f"probe_answer_rate:{kind}"
        for kind, minimum in quality["minimum_probe_answer_rate"].items()
        if (semantic_available or kind not in semantic_only_probes)
        and metrics["probe_answer_rate"][kind] < minimum
    )
    if metrics["recall_at_5"] < quality["minimum_recall_at_5"]:
        quality_failures.append("recall_at_5")
    if metrics["ann_candidate_evaluations"] <= 0:
        quality_failures.append("ann_no_evaluations")
    if metrics["ann_empty_reference"] > 0:
        quality_failures.append("ann_empty_reference")
    if vector_backend_violation:
        quality_failures.append("ann_unexpected_backend")
    if markdown_vector_empty_reference > 0 or not markdown_vector_recall_values:
        quality_failures.append("markdown_vector_empty_reference")
    elif (
        metrics["markdown_vector_recall_at_10"]
        < quality["minimum_ann_candidate_recall_at_10"]
    ):
        quality_failures.append("markdown_vector_recall_at_10")
    if markdown_semantic_queries_checked > 0 and markdown_semantic_queries_with_hits == 0:
        quality_failures.append("recall_semantic_channel_empty")
    if (
        metrics["ann_candidate_recall_at_10"]
        < quality["minimum_ann_candidate_recall_at_10"]
    ):
        quality_failures.append("ann_candidate_recall_at_10")
    if metrics["ann_candidate_incomplete"]:
        quality_failures.append("ann_exact_budget_exhausted")
    if metrics["scope_leakage_rate"] > quality["maximum_scope_leakage_rate"]:
        quality_failures.append("scope_leakage_rate")
    if metrics["citation_failure_rate"] > quality["maximum_citation_failure_rate"]:
        quality_failures.append("citation_failure_rate")
    performance_failures: list[str] = []
    thresholds = contract.get("performance", {}).get(profile_name, {})
    if (
        "maximum_recall_p95_ms" in thresholds
        and metrics["mcp_recall_p95_ms"] > thresholds["maximum_recall_p95_ms"]
    ):
        performance_failures.append("mcp_recall_p95_ms")
    if (
        "minimum_refresh_events_per_second" in thresholds
        and metrics["refresh_events_per_second"]
        < thresholds["minimum_refresh_events_per_second"]
    ):
        performance_failures.append("refresh_events_per_second")
    peak = metrics["peak_resident_bytes"]
    if (
        peak is not None
        and "maximum_peak_resident_bytes" in thresholds
        and peak > thresholds["maximum_peak_resident_bytes"]
    ):
        performance_failures.append("peak_resident_bytes")
    report: dict[str, Any] = {
        "schema_version": 1,
        "completed": True,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "fixture": {"vault": vault_metrics, "artifacts": artifact_metrics},
        "metrics": metrics,
        "quality_failures": quality_failures,
        "performance_failures": performance_failures,
        "cases": results,
    }
    if baseline_path:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        report["performance_comparison"] = compare_performance(
            metrics, baseline, maximum_regression_ratio
        )
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report"] = str(report_path)
    comparison_failures = report.get("performance_comparison", {}).get(
        "failures", []
    )
    performance_failures.extend(comparison_failures)
    if enforce_quality and (quality_failures or performance_failures):
        failures = quality_failures + performance_failures
        raise RuntimeError(f"The real-world benchmark failed: {', '.join(failures)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the mixed synthetic AI Memory benchmark."
    )
    parser.add_argument(
        "--profile",
        choices=(
            "smoke", "standard", "scale", "regression", "workload", "growth"
        ),
        default="standard",
    )
    parser.add_argument("--embedding-provider", default="auto")
    parser.add_argument(
        "--reranker",
        choices=("none", "gte"),
        default=constants.DEFAULT_RERANKER,
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--maximum-regression-ratio", type=float, default=1.5)
    parser.add_argument("--no-quality-gate", action="store_true")
    parser.add_argument("--log-query-content", action="store_true", help="Write private query and response traces during the benchmark.")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or _benchmark_root().parent / "runs" / f"real-world-{stamp}"
    try:
        report = run_benchmark(
            output,
            profile_name=args.profile,
            embedding_provider=args.embedding_provider,
            reranker=args.reranker,
            repeats=args.repeats,
            enforce_quality=not args.no_quality_gate,
            baseline_path=args.baseline,
            maximum_regression_ratio=args.maximum_regression_ratio,
            query_log_content=args.log_query_content,
        )
    except BaseException as exc:
        output.mkdir(parents=True, exist_ok=True)
        report_path = output / "report.json"
        if report_path.is_file():
            raise
        report = {
            "schema_version": 1,
            "completed": False,
            "run_at": datetime.now(timezone.utc).isoformat(),
            "profile": args.profile,
            "failure_type": type(exc).__name__,
        }
        report_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        raise
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
