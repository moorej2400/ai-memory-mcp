from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import RecallEvidence, SearchHit
from ai_memory_mcp.recall_gate import GateContext, NoteFacts, gate_hits
from ai_memory_mcp.service import MemoryService


def _write_note(
    vault: Path,
    *,
    filename: str,
    memory_id: str,
    title: str,
    heading: str,
    body: str,
    updated: str,
    evidence_uri: str | None = None,
) -> None:
    provenance_ref = f"\n    reference: {evidence_uri}" if evidence_uri else ""
    note = (
        "---\n"
        "schema_version: 2\n"
        f"memory_id: {memory_id}\n"
        f"title: {title}\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        f"created: {updated}\n"
        f"updated: {updated}\n"
        "provenance:\n"
        f"  - source: synthetic{provenance_ref}\n"
        "---\n\n"
        f"# {title}\n\n"
        f"## {heading}\n\n"
        f"{body}\n"
    )
    (vault / filename).write_text(note, encoding="utf-8")


def _message_batch(
    *,
    batch_id: str,
    external_id: str,
    text: str,
    occurred_at: str,
) -> ParsedArtifactBatch:
    event = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": external_id,
            "source_updated_at": occurred_at,
            "payload": ArtifactPayload(
                text=text,
                occurred_at=occurred_at,
                content_format="plain",
            ),
        }
    )
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": batch_id,
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": occurred_at,
            "event_count": 1,
        }
    )
    return ParsedArtifactBatch(
        manifest=manifest,
        events=[event],
        input_sha256=(batch_id.encode("utf-8").hex() * 8)[:64].ljust(64, "0"),
    )


def _build_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    return settings


def _check_hits(
    query: str,
    hits: list[SearchHit],
    supporting: dict[str, list[str]] | None = None,
) -> None:
    """Run the final check. The note dates come from the hits."""
    context = GateContext(
        now=datetime(2026, 12, 31, tzinfo=timezone.utc),
        notes={hit.memory_id: NoteFacts(updated=hit.updated) for hit in hits},
    )
    gate_hits(query, hits, context, supporting=supporting)


def _distilled_hit(
    memory_id: str,
    *,
    text: str,
    updated: str,
    score: float = 0.9,
) -> SearchHit:
    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=f"core/{memory_id}.md",
        title="Harbor Crane Schedule",
        heading="Shift Schedule",
        text=text,
        score=score,
        updated=updated,
        evidence_class="distilled",
    )


def _raw_hit(
    artifact_id: str,
    *,
    text: str,
    occurred_at: str,
    score: float = 0.5,
    evidence_class: str = "raw",
    supporting: list[str] | None = None,
) -> SearchHit:
    uri = f"artifact://message/{artifact_id}"
    return SearchHit(
        memory_id=artifact_id,
        source_id="artifact-chat-source",
        path=uri,
        title="Harbor Chat",
        heading="message",
        text=text,
        score=score,
        evidence_class=evidence_class,  # type: ignore[arg-type]
        artifact_uri=uri,
        occurred_at=occurred_at,
        supporting_artifact_uris=list(supporting or []),
    )


def test_old_note_with_later_correcting_chat_gets_flag_and_keeps_order(
    tmp_path: Path,
) -> None:
    settings = _build_settings(tmp_path)
    _write_note(
        settings.memory_root,
        filename="Harbor Crane.md",
        memory_id="mem-harbor-crane",
        title="Harbor Crane Maintenance",
        heading="Inspection Window",
        body="Harbor crane maintenance inspection window starts at 01:00 UTC.",
        updated="2026-04-01",
    )
    ArtifactStore(settings).apply_batch(
        _message_batch(
            batch_id="batch-later-correction",
            external_id="msg-later-correction",
            text="Correction: harbor crane maintenance inspection window now starts at 03:30 UTC.",
            occurred_at="2026-04-12T10:15:00Z",
        )
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("harbor crane maintenance inspection window", limit=5)
    assert len(response.evidence) >= 2
    note_ev = next(ev for ev in response.evidence if ev.memory_id == "mem-harbor-crane")
    raw_ev = next(ev for ev in response.evidence if ev.evidence_class in {"raw", "burst"})
    assert "newer message" in note_ev.reasons
    assert note_ev.updated == "2026-04-01"
    assert raw_ev.updated is None
    assert "updated" not in raw_ev.model_dump(mode="json")
    assert "updated" in note_ev.model_dump(mode="json")

    # Helper itself never changes hit order or scores.
    note = _distilled_hit(
        "mem-harbor-crane",
        text="Harbor crane maintenance inspection window starts at 01:00 UTC.",
        updated="2026-04-01",
        score=0.91,
    )
    raw = _raw_hit(
        "art_later000000000000000001",
        text="Correction: harbor crane maintenance inspection window now starts at 03:30 UTC.",
        occurred_at="2026-04-12T10:15:00Z",
        score=0.42,
    )
    hits = [note, raw]
    _check_hits("harbor crane maintenance inspection window", hits)
    assert [h.memory_id for h in hits] == ["mem-harbor-crane", "art_later000000000000000001"]
    assert [h.score for h in hits] == [0.91, 0.42]
    assert "newer message" in note.reasons


def test_correct_old_note_with_later_mention_keeps_note_first(tmp_path: Path) -> None:
    settings = _build_settings(tmp_path)
    _write_note(
        settings.memory_root,
        filename="Kiln Schedule.md",
        memory_id="mem-kiln-schedule",
        title="Kiln Cooling Schedule",
        heading="Cooling Duration",
        body="Kiln cooling schedule takes 18 hours before unloading.",
        updated="2026-04-01",
    )
    ArtifactStore(settings).apply_batch(
        _message_batch(
            batch_id="batch-later-mention",
            external_id="msg-later-mention",
            text="Checked the kiln cooling schedule again during morning handover.",
            occurred_at="2026-04-15T08:00:00Z",
        )
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("kiln cooling schedule duration", limit=5)
    assert response.evidence[0].memory_id == "mem-kiln-schedule"
    assert response.evidence[0].updated == "2026-04-01"
    assert "newer message" in response.evidence[0].reasons


def test_message_already_cited_in_supporting_artifact_uris_does_not_flag(
    tmp_path: Path,
) -> None:
    settings = _build_settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(
        _message_batch(
            batch_id="batch-cited",
            external_id="msg-cited",
            text="Turbine lube filter replacement interval is 500 operating hours.",
            occurred_at="2026-04-12T12:00:00Z",
        )
    )
    cited_uri = artifact_uri(
        "message",
        artifact_id("chat-source", "workspace", "message", "msg-cited"),
    )
    _write_note(
        settings.memory_root,
        filename="Turbine Filter.md",
        memory_id="mem-turbine-filter",
        title="Turbine Lube Filter",
        heading="Replacement Interval",
        body=(
            "Turbine lube filter replacement interval is 500 operating hours "
            f"per {cited_uri}."
        ),
        updated="2026-04-01",
        evidence_uri=cited_uri,
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("turbine lube filter replacement interval", limit=5)
    note_ev = next(ev for ev in response.evidence if ev.memory_id == "mem-turbine-filter")
    assert cited_uri in note_ev.supporting_artifact_uris
    assert "newer message" not in note_ev.reasons
    assert note_ev.updated == "2026-04-01"
    assert note_ev.date_scope == "note"

    # Burst hit whose anchor is cited must not flag even when a burst neighbour is uncited.
    note = _distilled_hit(
        "mem-turbine-filter",
        text="Turbine lube filter replacement interval is 500 operating hours.",
        updated="2026-04-01",
    )
    burst = _raw_hit(
        "art_burst000000000000000001",
        text="Turbine lube filter replacement interval is 500 operating hours.",
        occurred_at="2026-04-12T12:00:00Z",
        evidence_class="burst",
        supporting=[
            "artifact://message/art_burst000000000000000001",
            "artifact://message/art_burst000000000000000002",
        ],
    )
    _check_hits(
        "turbine lube filter replacement interval",
        [note, burst],
        supporting={
            "mem-turbine-filter": [
                "artifact://message/art_burst000000000000000001",
            ]
        },
    )
    assert "newer message" not in note.reasons


def test_older_message_does_not_flag_newer_note(tmp_path: Path) -> None:
    settings = _build_settings(tmp_path)
    _write_note(
        settings.memory_root,
        filename="Pump Valve.md",
        memory_id="mem-pump-valve",
        title="Pump Valve Pressure",
        heading="Relief Setting",
        body="Pump valve pressure relief setting is 14 bar after overhaul.",
        updated="2026-05-10",
    )
    ArtifactStore(settings).apply_batch(
        _message_batch(
            batch_id="batch-older",
            external_id="msg-older",
            text="Pump valve pressure relief setting was 12 bar last month.",
            occurred_at="2026-05-02T09:00:00Z",
        )
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("pump valve pressure relief setting", limit=5)
    note_ev = next(ev for ev in response.evidence if ev.memory_id == "mem-pump-valve")
    assert "newer message" not in note_ev.reasons
    assert note_ev.updated == "2026-05-10"
    assert note_ev.date_scope == "note"


def test_same_day_message_flags_date_only_note() -> None:
    note = _distilled_hit(
        "mem-same-day",
        text="North dock bollard pull limit is 60 tonnes.",
        updated="2026-06-20",
    )
    raw = _raw_hit(
        "art_sameday0000000000000001",
        text="Update: north dock bollard pull limit is now 72 tonnes.",
        occurred_at="2026-06-20T14:30:00Z",
    )
    _check_hits("north dock bollard pull limit", [note, raw])
    assert "newer message" in note.reasons


def test_gte_reranker_path_applies_newer_message_flag_and_updated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubGteReranker:
        name = "gte"

        def __init__(self) -> None:
            self.calls: list[tuple[str, list[str]]] = []

        def score(self, query: str, documents: list[str]) -> list[float]:
            self.calls.append((query, list(documents)))
            # Keep the note above the message so both stay in top results
            # with the note first.
            return [0.9 if "01:00 UTC" in doc else 0.7 for doc in documents]

    settings = _build_settings(tmp_path)
    _write_note(
        settings.memory_root,
        filename="Gantry Crane.md",
        memory_id="mem-gantry-crane",
        title="Gantry Crane Shift",
        heading="Night Shift",
        body="Gantry crane night shift handover starts at 01:00 UTC.",
        updated="2026-04-01",
    )
    ArtifactStore(settings).apply_batch(
        _message_batch(
            batch_id="batch-gte-correction",
            external_id="msg-gte-correction",
            text="Update: gantry crane night shift handover now starts at 02:45 UTC.",
            occurred_at="2026-04-18T11:20:00Z",
        )
    )
    service = MemoryService(settings)
    assert service.sync().ok

    fake = StubGteReranker()
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: fake)

    response = service.recall("gantry crane night shift handover", limit=5)
    assert fake.calls, "the stub gte reranker must run"
    assert response.evidence[0].memory_id == "mem-gantry-crane"
    assert response.evidence[0].updated == "2026-04-01"
    assert "newer message" in response.evidence[0].reasons
    raw_ev = next(ev for ev in response.evidence if ev.evidence_class in {"raw", "burst"})
    assert raw_ev.updated is None
    assert RecallEvidence.model_validate(response.evidence[0].model_dump(mode="json")) == response.evidence[0]


def test_exact_note_lookup_shows_updated_on_recall_evidence(tmp_path: Path) -> None:
    settings = _build_settings(tmp_path)
    _write_note(
        settings.memory_root,
        filename="Dock Valve.md",
        memory_id="mem-dock-valve-exact",
        title="Dock Valve Registry",
        heading="Valve Specs",
        body="Dock valve registry lists valve code DOCK-441 for south pier.",
        updated="2026-04-09",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    response = service.recall("mem-dock-valve-exact", limit=5)
    assert response.intent == "exact"
    assert len(response.evidence) == 1
    assert response.evidence[0].memory_id == "mem-dock-valve-exact"
    assert response.evidence[0].updated == "2026-04-09"
    assert response.evidence[0].date_scope is None


def test_low_coverage_newer_message_does_not_flag_note() -> None:
    note = _distilled_hit(
        "mem-low-cov",
        text="Harbor crane maintenance inspection window starts at 01:00 UTC.",
        updated="2026-04-01",
    )
    raw = _raw_hit(
        "art_lowcov000000000000000001",
        text="Harbor weather looks calm today.",
        occurred_at="2026-04-20T09:00:00Z",
    )
    _check_hits("harbor crane maintenance inspection window", [note, raw])
    assert "newer message" not in note.reasons


def test_local_date_only_updated_boundaries_east_and_west_of_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is unavailable on this platform")

    original_tz = os.environ.get("TZ")
    try:
        # UTC+14: 2026-12-20T16:30:00Z is 2026-12-21T06:30:00+14:00 (after local midnight).
        monkeypatch.setenv("TZ", "Pacific/Kiritimati")
        time.tzset()
        east_note = _distilled_hit(
            "mem-tz-east",
            text="Harbor berth fuel valve cutoff is 40 bar.",
            updated="2026-12-21",
        )
        east_msg = _raw_hit(
            "art_tzeast00000000000000001",
            text="Update: harbor berth fuel valve cutoff is now 48 bar.",
            occurred_at="2026-12-20T16:30:00Z",
        )
        _check_hits("harbor berth fuel valve cutoff", [east_note, east_msg])
        assert "newer message" in east_note.reasons

        # UTC-11: 2026-12-20T05:00:00Z is 2026-12-19T18:00:00-11:00 (before local midnight).
        monkeypatch.setenv("TZ", "Pacific/Pago_Pago")
        time.tzset()
        west_note_before = _distilled_hit(
            "mem-tz-west-before",
            text="Harbor berth fuel valve cutoff is 40 bar.",
            updated="2026-12-20",
        )
        west_msg_before = _raw_hit(
            "art_tzwest00000000000000001",
            text="Harbor berth fuel valve cutoff was 36 bar yesterday.",
            occurred_at="2026-12-20T05:00:00Z",
        )
        _check_hits(
            "harbor berth fuel valve cutoff",
            [west_note_before, west_msg_before],
        )
        assert "newer message" not in west_note_before.reasons

        # UTC-11: 2026-12-20T12:00:00Z is 2026-12-20T01:00:00-11:00 (after local midnight).
        west_note_after = _distilled_hit(
            "mem-tz-west-after",
            text="Harbor berth fuel valve cutoff is 40 bar.",
            updated="2026-12-20",
        )
        west_msg_after = _raw_hit(
            "art_tzwest00000000000000002",
            text="Update: harbor berth fuel valve cutoff is now 48 bar.",
            occurred_at="2026-12-20T12:00:00Z",
        )
        _check_hits(
            "harbor berth fuel valve cutoff",
            [west_note_after, west_msg_after],
        )
        assert "newer message" in west_note_after.reasons
    finally:
        if original_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original_tz
        time.tzset()


@pytest.mark.parametrize("tz_name", ["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def test_remember_slice_and_later_chat_flag_across_timezones(
    tmp_path: Path,
    tz_name: str,
) -> None:
    probe_dir = tmp_path / tz_name.replace("/", "_")
    probe_dir.mkdir()
    occurred_at = (datetime.now(timezone.utc) + timedelta(seconds=1)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    script = f"""
import json
from pathlib import Path
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import remember_slice

root = Path({str(probe_dir)!r})
vault = root / "vault"
vault.mkdir()
settings = Settings(
    memory_root=vault,
    state_dir=root / "state",
    graph_path=root / "graph.json",
    embedding_provider="hashed",
    audit_logging_enabled=False,
    log_dir=root / "logs",
    artifact_db=root / "artifacts.sqlite3",
    artifact_objects_dir=root / "objects",
    artifact_backup_dir=root / "backups",
)
migrate_artifact_db(settings)
saved = remember_slice(
    settings,
    claim="Pier seven mooring winch brake test interval is 90 days.",
    topic="Pier Seven Mooring Winch",
)
occurred_at = {occurred_at!r}
batch = ParsedArtifactBatch(
    manifest=ArtifactBatchManifest.model_validate({{
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "batch-tz-probe",
        "source": "chat-source",
        "source_instance": "workspace",
        "observed_at": occurred_at,
        "event_count": 1,
    }}),
    events=[
        ArtifactEvent.model_validate({{
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-tz-probe",
            "source_updated_at": occurred_at,
            "payload": ArtifactPayload(
                text="Correction: pier seven mooring winch brake test interval is now 60 days.",
                occurred_at=occurred_at,
                content_format="plain",
            ),
        }})
    ],
    input_sha256="a" * 64,
)
ArtifactStore(settings).apply_batch(batch)
service = MemoryService(settings)
assert service.sync().ok
response = service.recall("pier seven mooring winch brake test interval", limit=5)
note_ev = next(ev for ev in response.evidence if ev.memory_id == saved["memory_id"])
raw_ev = next(ev for ev in response.evidence if ev.evidence_class in {{"raw", "burst"}})
print(json.dumps({{
    "note_reasons": note_ev.reasons,
    "note_updated": note_ev.updated,
    "raw_updated": raw_ev.updated,
    "raw_has_updated_key": "updated" in raw_ev.model_dump(mode="json"),
}}))
"""
    env = os.environ.copy()
    env["TZ"] = tz_name
    env["AI_MEMORY_RETRIEVAL_SOURCES"] = "{}"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "newer message" in payload["note_reasons"]
    assert payload["note_updated"] is not None
    assert payload["raw_updated"] is None
    assert payload["raw_has_updated_key"] is False
