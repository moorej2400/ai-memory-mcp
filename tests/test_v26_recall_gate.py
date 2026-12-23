"""Tests for v2.6 recall dates, single final gate, resilience, and briefings."""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.models import (
    ArtifactActor,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import (
    generate_global_memory_index,
    generate_scoped_briefing,
    read_briefing,
)
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.feedback import feedback_db_path, record_feedback
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.recall_gate import FEEDBACK_UNREADABLE_WARNING, valid_date
from ai_memory_mcp.retrieval import RetrievalEngine
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService


def _make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        graph_path=state / "graph.json",
        state_dir=state,
        embedding_provider="hashed",
        artifact_db=state / "artifacts.sqlite3",
        artifact_objects_dir=state / "artifact-objects",
        artifact_backup_dir=state / "artifact-backups",
        log_dir=state / "logs",
    )
    migrate_artifact_db(settings)
    return settings


def _write_note(
    vault: Path,
    rel: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    status: str = "active",
    created: str = "2026-01-10",
    updated: str = "2026-02-10",
    review_after: str = "",
    supersedes: list[str] | None = None,
    superseded_by: str = "",
    projects: list[str] | None = None,
    related: list[str] | None = None,
    identifiers: list[str] | None = None,
) -> Path:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f'title: "{title}"',
        "type: memory",
        "record_type: decision",
        "domain: work",
        f"status: {status}",
    ]
    if created:
        lines.append(f"created: {created}")
    if updated:
        lines.append(f"updated: {updated}")
    if review_after:
        lines.append(f"review_after: {review_after}")
    if supersedes:
        lines.append("supersedes:")
        for item in supersedes:
            lines.append(f"  - {item}")
    if superseded_by:
        lines.append(f"superseded_by: {superseded_by}")
    if projects:
        lines.append("projects:")
        for item in projects:
            lines.append(f"  - {item}")
    if related:
        lines.append("related:")
        for item in related:
            lines.append(f'  - "{item}"')
    if identifiers:
        lines.append("identifiers:")
        for item in identifiers:
            lines.append(f'  - "{item}"')
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _add_chat_message(
    settings: Settings,
    *,
    external_id: str,
    text: str,
    occurred_at: str,
    batch_id: str = "batch-1",
) -> str:
    events = (
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="conversation",
            operation="upsert",
            external_id="chan-ops",
            source_updated_at=occurred_at,
            payload=ArtifactPayload(title="Ops Channel"),
        ),
        ArtifactEvent(
            schema="ai-memory/artifact-event@1",
            record="event",
            entity="message",
            operation="upsert",
            external_id=external_id,
            parent={"entity": "conversation", "external_id": "chan-ops"},
            source_updated_at=occurred_at,
            payload=ArtifactPayload(
                occurred_at=occurred_at,
                author=ArtifactActor(name="Alex"),
                text=text,
            ),
        ),
    )
    ArtifactStore(settings).apply_batch(
        ParsedArtifactBatch(
            manifest=ArtifactBatchManifest(
                schema="ai-memory/artifact-batch@1",
                record="batch",
                source="chat",
                source_instance="sample",
                batch_id=batch_id,
                observed_at=occurred_at,
                event_count=len(events),
            ),
            events=events,
            input_sha256=hashlib.sha256(batch_id.encode("utf-8")).hexdigest(),
        )
    )
    return artifact_uri(
        "message", artifact_id("chat", "sample", "message", external_id)
    )


# ---------------------------------------------------------------------------
# 1. DATES
# ---------------------------------------------------------------------------


def test_dates_section_vs_note_fallback_and_omission(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/PumpConfig.md",
        memory_id="mem-pump-config",
        title="Pump Configuration",
        created="2026-01-05",
        updated="2026-06-01",
        body=(
            "## Intake Pressure\n"
            "%% slice: id=mem-pump-config#intake kind=fact status=active updated=2026-03-10 %%\n"
            "Intake pressure calibration stays at 42 kPa for west manifold.\n\n"
            "## Exhaust Flow\n"
            "%% slice: id=mem-pump-config#exhaust kind=fact status=active %%\n"
            "Exhaust flow valve runs at 18 liters per minute on south manifold.\n"
        ),
    )
    _write_note(
        settings.memory_root,
        "Notes/CreatedOnly.md",
        memory_id="mem-created-only",
        title="Created Only Spec",
        created="2025-11-20",
        updated="",
        body="## Cooling Loop\nCooling loop thermostat threshold is 68 celsius.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Undated.md",
        memory_id="mem-undated",
        title="Undated Reference",
        created="",
        updated="",
        body="## Ballast Tank\nBallast tank sensor identifier is BAL-771.\n",
    )
    _add_chat_message(
        settings,
        external_id="msg-pump-chat",
        text="Intake pressure calibration on west manifold moved to 48 kPa.",
        occurred_at="2026-04-05T10:00:00Z",
    )

    service = MemoryService(settings)
    assert service.sync().ok

    # Section with own updated=2026-03-10 uses that date (date_scope is None)
    # and IS flagged as having a newer message from 2026-04-05 even though the
    # note's own updated is 2026-06-01!
    res_intake = service.recall("intake pressure calibration west manifold", limit=5)
    intake_ev = next(
        ev for ev in res_intake.evidence if ev.memory_id == "mem-pump-config"
    )
    assert intake_ev.updated == "2026-03-10"
    assert intake_ev.date_scope is None
    assert "newer message" in intake_ev.reasons

    chat_ev = next(
        ev for ev in res_intake.evidence if ev.evidence_class in {"raw", "burst"}
    )
    assert chat_ev.occurred_at and chat_ev.occurred_at.startswith("2026-04-05")
    assert chat_ev.updated is None

    # Section without its own updated falls back to note updated and marks date_scope="note".
    res_exhaust = service.recall("exhaust flow valve south manifold", limit=5)
    exhaust_ev = next(
        ev for ev in res_exhaust.evidence if ev.memory_id == "mem-pump-config"
    )
    assert exhaust_ev.updated == "2026-06-01"
    assert exhaust_ev.date_scope == "note"

    # Note with no updated falls back to created with date_scope="note".
    res_created = service.recall("cooling loop thermostat threshold", limit=5)
    created_ev = next(
        ev for ev in res_created.evidence if ev.memory_id == "mem-created-only"
    )
    assert created_ev.updated == "2025-11-20"
    assert created_ev.date_scope == "note"

    # Note with no date omits updated and date_scope completely.
    res_undated = service.recall("mem-undated")
    assert res_undated.intent == "exact"
    dumped = res_undated.evidence[0].model_dump(mode="json")
    assert "updated" not in dumped
    assert "date_scope" not in dumped


def test_review_overdue_uses_section_date_not_note_date(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/ReviewSections.md",
        memory_id="mem-review-sections",
        title="Review Sections Note",
        created="2025-01-01",
        updated="2026-09-01",
        review_after="2026-03-01",
        body=(
            "## Fresh Section\n"
            "%% slice: id=mem-review-sections#fresh kind=fact status=active updated=2026-08-15 %%\n"
            "Fresh turbine gasket torque stays at 90 newton meters.\n\n"
            "## Stale Section\n"
            "%% slice: id=mem-review-sections#stale kind=fact status=active updated=2025-12-01 %%\n"
            "Stale alternator belt tension spec is 12 millimeters.\n"
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Section updated 2026-08-15 is AFTER review_after=2026-03-01 -> not overdue.
    fresh = service.recall("fresh turbine gasket torque newton meters", limit=5)
    fresh_ev = next(
        ev for ev in fresh.evidence if ev.memory_id == "mem-review-sections"
    )
    assert fresh_ev.updated == "2026-08-15"
    assert "review overdue" not in fresh_ev.reasons

    # Section updated 2025-12-01 is BEFORE review_after=2026-03-01 -> still overdue
    # even though another section edited the note's updated to 2026-09-01.
    stale = service.recall("stale alternator belt tension spec", limit=5)
    stale_ev = next(
        ev for ev in stale.evidence if ev.memory_id == "mem-review-sections"
    )
    assert stale_ev.updated == "2025-12-01"
    assert "review overdue" in stale_ev.reasons


# ---------------------------------------------------------------------------
# 2. ONE FINAL CHECK — CONFIRMED DEFECTS ACROSS EVERY PATH
# ---------------------------------------------------------------------------


def test_contradicted_section_dropped_from_neighbor_text(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/FuelSystem.md",
        memory_id="mem-fuel-system",
        title="Fuel System Guide",
        body=(
            "## Filter Specs\n"
            "%% slice: id=mem-fuel-system#filter kind=fact status=active %%\n"
            "Primary fuel filter micron rating is 10 microns for harbor vessels.\n\n"
            "## Bad Neighbor\n"
            "%% slice: id=mem-fuel-system#bad-neighbor kind=fact status=active %%\n"
            "SECRET_WRONG_CLAIM: injector nozzle pressure is 9999 bar.\n"
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok
    record_feedback(
        settings,
        target_id="mem-fuel-system",
        slice_id="mem-fuel-system#bad-neighbor",
        outcome="contradicted",
        evidence="test/log:1",
    )

    # Ranked recall returns the good section, and drops the contradicted neighbor.
    res = service.recall("primary fuel filter micron rating harbor vessels", limit=1)
    assert res.evidence
    assert res.evidence[0].slice_id == "mem-fuel-system#filter"
    assert "SECRET_WRONG_CLAIM" not in res.evidence[0].text

    # Direct RetrievalEngine search also drops the contradicted neighbor.
    direct = RetrievalEngine(settings).search(
        "primary fuel filter micron rating harbor vessels", limit=1
    )
    assert direct.results
    assert "SECRET_WRONG_CLAIM" not in direct.results[0].text

    # Reranker neighbor sections also exclude the contradicted neighbor.
    engine = RetrievalEngine(settings)
    raw_pkt = engine.search(
        "primary fuel filter micron rating harbor vessels",
        limit=1,
        expand_context=False,
    )
    neighbors = engine.rerank_neighbor_sections(raw_pkt.results, ScopeFilter())
    for sections in neighbors.values():
        assert all("SECRET_WRONG_CLAIM" not in s for s in sections)


def test_exact_id_and_exact_name_include_review_overdue_and_newer_message(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/HarborCrane.md",
        memory_id="mem-harbor-crane",
        title="Harbor Crane Schedule",
        created="2025-01-01",
        updated="2026-03-01",
        review_after="2026-04-01",
        body="Harbor crane schedule sets inspection at 06:00 UTC.",
    )
    _add_chat_message(
        settings,
        external_id="msg-crane-newer",
        text="Harbor Crane Schedule moved inspection to 07:30 UTC.",
        occurred_at="2026-05-15T09:00:00Z",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Exact ID lookup
    by_id = service.recall("mem-harbor-crane")
    assert by_id.intent == "exact"
    assert "review overdue" in by_id.evidence[0].reasons
    assert "newer message" in by_id.evidence[0].reasons

    # Exact name lookup
    by_name = service.recall("Harbor Crane Schedule")
    assert by_name.intent == "exact"
    assert "review overdue" in by_name.evidence[0].reasons
    assert "newer message" in by_name.evidence[0].reasons


def test_needs_review_filter_excludes_retired_sections_everywhere(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/ReviewNote.md",
        memory_id="mem-review-note",
        title="Boiler Review Note",
        status="needs-review",
        body=(
            "## Active Part\n"
            "%% slice: id=mem-review-note#active-part kind=fact status=needs-review %%\n"
            "Boiler draft gauge target stays at 14 pascals.\n\n"
            "## Retired Superseded\n"
            "%% slice: id=mem-review-note#retired-sup kind=fact status=superseded %%\n"
            "RETIRED_BOILER_SUP draft gauge was 99 pascals.\n\n"
            "## Retired Archived\n"
            "%% slice: id=mem-review-note#retired-arch kind=fact status=archived %%\n"
            "RETIRED_BOILER_ARCH draft gauge was 88 pascals.\n"
        ),
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Ranked search with status=needs-review
    ranked = service.recall("boiler draft gauge pascals", status="needs-review", limit=5)
    assert ranked.evidence
    for ev in ranked.evidence:
        assert ev.slice_status not in {"superseded", "archived"}
        assert "RETIRED_BOILER_SUP" not in ev.text
        assert "RETIRED_BOILER_ARCH" not in ev.text

    # Exact ID lookup with status=needs-review
    exact = service.recall("mem-review-note", status="needs-review")
    assert exact.intent == "exact"
    assert "RETIRED_BOILER_SUP" not in exact.evidence[0].text
    assert "RETIRED_BOILER_ARCH" not in exact.evidence[0].text


def test_ambiguous_superseded_by_title_warns_and_does_not_pick_wrong_note(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/OldProtocol.md",
        memory_id="mem-old-proto",
        title="Old Docking Protocol",
        superseded_by="Docking Guide",
        body="Old docking protocol requires flag code ZULU-11.",
    )
    _write_note(
        settings.memory_root,
        "Notes/North/DockingGuide.md",
        memory_id="mem-dock-north",
        title="Docking Guide",
        body="North berth docking guide procedure.",
    )
    _write_note(
        settings.memory_root,
        "Notes/South/DockingGuide.md",
        memory_id="mem-dock-south",
        title="Docking Guide",
        body="South berth docking guide procedure.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Ranked path warns about ambiguity and does NOT redirect to a random duplicate title.
    ranked = service.recall("old docking protocol flag code ZULU-11", limit=5)
    assert ranked.evidence[0].memory_id == "mem-old-proto"
    assert any("multiple notes" in w.casefold() for w in ranked.warnings)

    # Exact path also warns and does not pick a wrong replacement.
    exact = service.recall("mem-old-proto")
    assert exact.intent == "exact"
    assert exact.evidence[0].memory_id == "mem-old-proto"
    assert any("multiple notes" in w.casefold() for w in exact.warnings)

    # When superseded_by uses the memory_id, redirect succeeds cleanly.
    _write_note(
        settings.memory_root,
        "Notes/OldProtocol.md",
        memory_id="mem-old-proto",
        title="Old Docking Protocol",
        superseded_by="mem-dock-south",
        body="Old docking protocol requires flag code ZULU-11.",
    )
    assert service.sync().ok
    resolved = service.recall("old docking protocol flag code ZULU-11", limit=5)
    assert resolved.evidence[0].memory_id == "mem-dock-south"


def test_needs_review_replacement_returns_both_notes_with_warning(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/OldRate.md",
        memory_id="mem-old-rate",
        title="Old Wharf Rate",
        body="Wharf docking rate is 120 credits per hour.",
    )
    _write_note(
        settings.memory_root,
        "Notes/NewRate.md",
        memory_id="mem-new-rate",
        title="New Wharf Rate",
        status="needs-review",
        supersedes=["mem-old-rate"],
        body="Draft wharf docking rate is 150 credits per hour.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Ranked search returns both old and needs-review replacement with a warning.
    ranked = service.recall("wharf docking rate credits per hour", limit=5)
    ids = [ev.memory_id for ev in ranked.evidence]
    assert "mem-old-rate" in ids
    assert "mem-new-rate" in ids
    assert any("needs-review" in w.casefold() for w in ranked.warnings)

    # Exact lookup returns both old and needs-review replacement with a warning.
    exact = service.recall("mem-old-rate", limit=5)
    assert exact.intent == "exact"
    exact_ids = [ev.memory_id for ev in exact.evidence]
    assert "mem-old-rate" in exact_ids
    assert "mem-new-rate" in exact_ids
    assert any("needs-review" in w.casefold() for w in exact.warnings)


def test_multiple_supersedes_claimants_prefer_active_over_archived(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Original.md",
        memory_id="mem-orig-spec",
        title="Original Sonar Spec",
        updated="2026-01-01",
        body="Original sonar frequency spec is 40 kHz.",
    )
    # Archived claimant has a NEWER updated date than the active claimant!
    _write_note(
        settings.memory_root,
        "Notes/ArchivedReplacement.md",
        memory_id="mem-arch-spec",
        title="Archived Sonar Spec",
        status="archived",
        updated="2026-09-01",
        supersedes=["mem-orig-spec"],
        body="Archived sonar frequency spec is 99 kHz.",
    )
    _write_note(
        settings.memory_root,
        "Notes/ActiveReplacement.md",
        memory_id="mem-active-spec",
        title="Active Sonar Spec",
        status="active",
        updated="2026-05-01",
        supersedes=["mem-orig-spec"],
        body="Active sonar frequency spec is 55 kHz.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    ranked = service.recall("original sonar frequency spec", limit=5)
    assert ranked.evidence[0].memory_id == "mem-active-spec"
    assert "55 kHz" in ranked.evidence[0].text

    exact = service.recall("mem-orig-spec")
    assert exact.intent == "exact"
    assert "superseded by mem-active-spec" in exact.evidence[0].reasons


def test_bridge_and_relationships_pass_through_final_gate(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/SeedRelay.md",
        memory_id="mem-seed-relay",
        title="Seed Relay",
        updated="2026-04-01",
        related=["[[TargetRelay]]", "[[ArchivedRelay]]"],
        body="Seed relay forwards telemetry to [[TargetRelay]] and [[ArchivedRelay]].",
    )
    _write_note(
        settings.memory_root,
        "Notes/TargetRelay.md",
        memory_id="mem-target-relay",
        title="TargetRelay",
        updated="2026-02-01",
        review_after="2026-03-01",
        body="TargetRelay handles beacon failover calibration.",
    )
    _write_note(
        settings.memory_root,
        "Notes/ArchivedRelay.md",
        memory_id="mem-archived-relay",
        title="ArchivedRelay",
        status="archived",
        body="ArchivedRelay is retired.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Relationships from exact lookup must never surface archived targets.
    exact = service.recall("mem-seed-relay")
    assert all(
        "ArchivedRelay" not in (rel.target_path or "")
        for rel in exact.relationships
    )

    # Bridge expansion result receives final-gate date and review overdue reason.
    bridged = service.recall("seed relay telemetry beacon failover calibration", limit=5)
    target_ev = next(
        (ev for ev in bridged.evidence if ev.memory_id == "mem-target-relay"),
        None,
    )
    assert target_ev is not None
    assert target_ev.updated == "2026-02-01"
    assert "review overdue" in target_ev.reasons


# ---------------------------------------------------------------------------
# 3. ONE BAD RECORD NEVER BREAKS A SEARCH
# ---------------------------------------------------------------------------


def test_malformed_artifact_reference_dropped_with_warning(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    good_uri = _add_chat_message(
        settings,
        external_id="msg-good-ref",
        text="Good source message for crane brake.",
        occurred_at="2026-05-01T10:00:00Z",
    )
    bad_uri = "artifact://message/art_zzzzzzzzzzzzzzzzzzzzzzzzzz"
    _write_note(
        settings.memory_root,
        "Notes/CraneBrake.md",
        memory_id="mem-crane-brake",
        title="Crane Brake Spec",
        body=f"Brake pads verified via {good_uri} and broken ref {bad_uri}.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Ranked search succeeds, keeps valid ref, drops malformed ref, emits warning.
    ranked = service.recall("crane brake pads verified", limit=5)
    ev = next(item for item in ranked.evidence if item.memory_id == "mem-crane-brake")
    assert good_uri in ev.supporting_artifact_uris
    assert bad_uri not in ev.supporting_artifact_uris
    assert any("malformed artifact reference" in w.casefold() for w in ranked.warnings)

    # Exact lookup also succeeds with warning.
    exact = service.recall("mem-crane-brake")
    assert exact.intent == "exact"
    assert good_uri in exact.evidence[0].supporting_artifact_uris
    assert bad_uri not in exact.evidence[0].supporting_artifact_uris
    assert any("malformed artifact reference" in w.casefold() for w in exact.warnings)


def test_worker_reopens_index_after_transient_read_error(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Valve.md",
        memory_id="mem-valve-recover",
        title="Valve Recovery Note",
        body="Valve recovery pressure holds at 15 bar.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Prime the cached engine.
    first = service.recall("valve recovery pressure")
    assert first.evidence and first.evidence[0].memory_id == "mem-valve-recover"
    cached_engine = service._engine
    assert cached_engine is not None

    # 1. If the cached engine fails its metadata check, _engine_for_generation
    #    drops it and opens a fresh engine automatically.
    with patch.object(
        cached_engine.index,
        "metadata",
        side_effect=sqlite3.DatabaseError("simulated stale handle"),
    ):
        auto_recovered = service.recall("valve recovery pressure")
    assert auto_recovered.evidence and auto_recovered.evidence[0].memory_id == "mem-valve-recover"
    assert service._engine is not cached_engine

    # 2. If a read error occurs mid-search (after metadata succeeds), recall
    #    drops the broken cached engine so the next request reopens it cleanly.
    active_engine = service._engine
    assert active_engine is not None
    with patch.object(
        active_engine,
        "_lexical",
        side_effect=sqlite3.DatabaseError("simulated disk read error"),
    ):
        with pytest.raises(sqlite3.DatabaseError):
            service.recall("valve recovery pressure")

    assert service._engine is None
    recovered = service.recall("valve recovery pressure")
    assert recovered.evidence and recovered.evidence[0].memory_id == "mem-valve-recover"
    assert service._engine is not None and service._engine is not active_engine


def test_unreadable_feedback_db_adds_warning_on_every_path(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Sensor.md",
        memory_id="mem-sensor-fb",
        title="Sensor Calibration",
        projects=["alpha"],
        body="Sensor calibration drift tolerance is 0.5 percent.",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    fb = feedback_db_path(settings)
    fb.parent.mkdir(parents=True, exist_ok=True)
    fb.write_bytes(b"not a valid sqlite database at all")

    ranked = service.recall("sensor calibration drift tolerance")
    assert FEEDBACK_UNREADABLE_WARNING in ranked.warnings

    exact = service.recall("mem-sensor-fb")
    assert FEEDBACK_UNREADABLE_WARNING in exact.warnings

    briefing = read_briefing(settings, scope="alpha")
    assert FEEDBACK_UNREADABLE_WARNING in briefing.get("warnings", [])


# ---------------------------------------------------------------------------
# 4. BRIEFINGS
# ---------------------------------------------------------------------------


def test_briefing_rebuilds_in_memory_when_source_changes_and_never_enters_index(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    note_path = _write_note(
        settings.memory_root,
        "Notes/AnchorSpec.md",
        memory_id="mem-anchor-spec",
        title="Anchor Spec",
        projects=["harbor"],
        updated="2026-04-10",
        body=(
            "## Main Section\n"
            "%% slice: id=mem-anchor-spec#main kind=fact status=active updated=2026-04-08 %%\n"
            "Original anchor chain weight is 400 kilograms.\n"
        ),
    )
    record_feedback(
        settings,
        target_id="mem-anchor-spec",
        outcome="pin",
        evidence="user pinned",
        actor="user",
        session_id="sess-pin",
    )

    # Write stored global and scoped briefings.
    written_global = generate_global_memory_index(settings, write=True)
    written_scoped = generate_scoped_briefing(settings, "harbor", write=True)
    global_file = settings.memory_root / "MEMORY.md"
    scoped_file = settings.memory_root / "Briefings" / "harbor.md"
    assert global_file.is_file()
    assert scoped_file.is_file()
    assert "400 kilograms" in written_scoped["content"]
    assert "(2026-04-08)" in written_scoped["content"]
    assert "(2026-04-08)" in written_global["content"]

    # Generated briefing files must NEVER enter the search index or return as evidence.
    service = MemoryService(settings)
    assert service.sync().ok
    with service.engine.index.connection() as conn:
        indexed_paths = [
            str(r[0]) for r in conn.execute("SELECT path FROM documents").fetchall()
        ]
    assert not any(
        p.endswith("MEMORY.md") or "/Briefings/" in p for p in indexed_paths
    )
    search_brief = service.recall("Bounded Layer 4 pointer map")
    assert all(
        "MEMORY.md" not in c.path and "Briefings/" not in c.path
        for c in search_brief.citations
    )

    # Modify the source note WITHOUT regenerating briefing files on disk.
    disk_global_before = global_file.read_text(encoding="utf-8")
    disk_scoped_before = scoped_file.read_text(encoding="utf-8")
    _write_note(
        settings.memory_root,
        "Notes/AnchorSpec.md",
        memory_id="mem-anchor-spec",
        title="Anchor Spec",
        projects=["harbor"],
        updated="2026-05-01",
        body=(
            "## Main Section\n"
            "%% slice: id=mem-anchor-spec#main kind=fact status=active updated=2026-04-29 %%\n"
            "Updated anchor chain weight is 550 kilograms.\n"
        ),
    )

    # read_briefing detects source digest mismatch and rebuilds in memory without writing!
    fresh_global = read_briefing(settings, "global")
    fresh_scoped = read_briefing(settings, "harbor")
    assert "550 kilograms" in fresh_global["content"]
    assert "(2026-04-29)" in fresh_global["content"]
    assert "550 kilograms" in fresh_scoped["content"]
    assert "(2026-04-29)" in fresh_scoped["content"]
    # Stored files on disk were NOT overwritten.
    assert global_file.read_text(encoding="utf-8") == disk_global_before
    assert scoped_file.read_text(encoding="utf-8") == disk_scoped_before


def test_briefing_excludes_contradicted_retired_and_hidden_sections(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    ro_root = tmp_path / "readonly-source"
    hidden_dir = ro_root / "PrivateSecret"
    hidden_dir.mkdir(parents=True, exist_ok=True)
    _write_note(
        ro_root,
        "PrivateSecret/Hidden.md",
        memory_id="mem-hidden-brief",
        title="Hidden Harbor Note",
        projects=["harbor"],
        body="HIDDEN_TEXT_NEVER_SHOW in harbor briefing.",
    )
    settings = Settings(
        memory_root=settings.memory_root,
        graph_path=settings.graph_path,
        state_dir=settings.state_dir,
        embedding_provider="hashed",
        artifact_db=settings.artifact_db,
        artifact_objects_dir=settings.artifact_objects_dir,
        artifact_backup_dir=settings.artifact_backup_dir,
        log_dir=settings.log_dir,
        retrieval_sources=(MemorySource("ro", ro_root, writable=False),),
        hidden_paths=(hidden_dir,),
    )
    _write_note(
        settings.memory_root,
        ".hidden-dir/DotHidden.md",
        memory_id="mem-dothidden-brief",
        title="Dot Hidden Harbor Note",
        projects=["harbor"],
        body="DOTHIDDEN_TEXT_NEVER_SHOW in harbor briefing.",
    )
    _write_note(
        settings.memory_root,
        "Notes/ContradictedOnly.md",
        memory_id="mem-contra-slice-only",
        title="Contradicted Section Only",
        projects=["harbor"],
        body=(
            "## Only Bad\n"
            "%% slice: id=mem-contra-slice-only#only-bad kind=fact status=active %%\n"
            "CONTRADICTED_SLICE_TEXT must never appear.\n"
        ),
    )
    _write_note(
        settings.memory_root,
        "Notes/RetiredOnly.md",
        memory_id="mem-retired-slice-only",
        title="Retired Section Only",
        projects=["harbor"],
        body=(
            "## Retired Part\n"
            "%% slice: id=mem-retired-slice-only#retired kind=fact status=archived %%\n"
            "RETIRED_SLICE_TEXT must never appear.\n"
        ),
    )
    record_feedback(
        settings,
        target_id="mem-contra-slice-only",
        slice_id="mem-contra-slice-only#only-bad",
        outcome="contradicted",
        evidence="ci/fail.log:1",
    )

    brief = read_briefing(settings, "harbor")
    assert "HIDDEN_TEXT_NEVER_SHOW" not in brief["content"]
    assert "DOTHIDDEN_TEXT_NEVER_SHOW" not in brief["content"]
    assert "CONTRADICTED_SLICE_TEXT" not in brief["content"]
    assert "RETIRED_SLICE_TEXT" not in brief["content"]


# ---------------------------------------------------------------------------
# 5. DEFECTS THAT A REVIEW OF THE FINAL CHECK FOUND
# ---------------------------------------------------------------------------


def _synced(settings: Settings) -> MemoryService:
    service = MemoryService(settings)
    assert service.sync().ok
    return service


def _ids(response) -> list[str]:
    return [item.memory_id for item in response.evidence]


def _slice(anchor: str, text: str, *, updated: str = "", status: str = "active") -> str:
    date = f" updated={updated}" if updated else ""
    return f"## {anchor}\n%% slice: id=#{anchor.lower()} kind=fact status={status}{date} %%\n{text}\n"


@pytest.mark.parametrize("other_status", ["active", "archived", None])
def test_shared_title_replacement_excludes_the_old_note(
    tmp_path: Path, other_status: str | None
) -> None:
    """The old and the new note share a title. A third note can also have it."""
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old/Ferry.md", memory_id="mem-ferry-old", title="Ferry Timetable",
        superseded_by="Ferry Timetable", body="The ferry timetable starts at 05:10.",
    )
    # With a third active note, only the `supersedes` link makes the target clear.
    _write_note(
        vault, "New/Ferry.md", memory_id="mem-ferry-new", title="Ferry Timetable",
        supersedes=["mem-ferry-old"] if other_status == "active" else None,
        body="The ferry timetable starts at 06:45.",
    )
    if other_status:
        _write_note(
            vault, "Third/Ferry.md", memory_id="mem-ferry-third", title="Ferry Timetable",
            status=other_status, body="The ferry timetable of another line starts at 09:00.",
        )
    service = _synced(settings)

    ranked = service.recall("when does the ferry timetable start?", limit=5)
    assert "mem-ferry-old" not in _ids(ranked)
    assert ranked.evidence[0].memory_id == "mem-ferry-new" or other_status == "active"
    assert "mem-ferry-new" in _ids(ranked)
    exact = service.recall("mem-ferry-old")
    assert "superseded by mem-ferry-new" in exact.evidence[0].reasons
    for response in (ranked, exact):
        assert not any("multiple notes" in warning for warning in response.warnings)


def test_known_id_wins_over_the_title_of_another_note(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old.md", memory_id="mem-quay-old", title="Quay Depth",
        superseded_by="mem-quay-new", body="The quay depth is 7 meters.",
    )
    _write_note(
        vault, "New.md", memory_id="mem-quay-new", title="Quay Survey",
        body="The quay depth is 9 meters.",
    )
    _write_note(
        vault, "Decoy.md", memory_id="mem-quay-decoy", title="mem-quay-new",
        supersedes=["mem-quay-old"], body="This note uses an ID as its title.",
    )
    exact = _synced(settings).recall("mem-quay-old")
    assert "superseded by mem-quay-new" in exact.evidence[0].reasons


def test_shared_title_with_two_active_notes_warns_and_keeps_the_old_note(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Old/Lock.md", memory_id="mem-lock-old", title="Lock Gate",
        superseded_by="Lock Gate", body="The lock gate closes in 90 seconds.",
    )
    for name in ("one", "two"):
        _write_note(
            settings.memory_root, f"{name}/Lock.md", memory_id=f"mem-lock-{name}",
            title="Lock Gate", body=f"The lock gate of basin {name} closes quickly.",
        )
    service = _synced(settings)
    for query in ("lock gate closes in 90 seconds?", "mem-lock-old"):
        response = service.recall(query, limit=5)
        assert "mem-lock-old" in _ids(response)
        assert sum("multiple notes" in warning for warning in response.warnings) == 1


def test_section_dates_and_created_dates_do_not_change_the_order(tmp_path: Path) -> None:
    """The bonus for a fresh note and the place of messages use the date of the note."""
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    text = "The tide gauge offset is 14 millimeters."
    _write_note(
        vault, "A.md", memory_id="mem-gauge-a", title="Tide Gauge", updated="2025-01-01",
        body=_slice("Offset", text, updated="2026-12-01"),
    )
    _write_note(
        vault, "B.md", memory_id="mem-gauge-b", title="Tide Gauge", updated="2025-01-01",
        body=_slice("Offset", text),
    )
    engine = _synced(settings).engine
    engine.now = lambda: datetime(2026, 12, 20, tzinfo=timezone.utc)
    hits = engine.search("tide gauge offset millimeters", limit=2).results
    assert len(hits) == 2
    assert hits[0].signals["freshness"] == hits[1].signals["freshness"]

    # A note without `updated` never gives its place to a newer message.
    _write_note(
        vault, "C.md", memory_id="mem-winch", title="Winch Brake", created="2025-02-02",
        updated="", body=_slice("Load", "The winch brake holds 12 tonnes on the north pier."),
    )
    for number, message in enumerate(
        ("Lunch menu for the north pier team.", "The winch brake on the north pier squeaks.")
    ):
        _add_chat_message(
            settings, external_id=f"msg-winch-{number}", text=message,
            occurred_at="2026-05-05T08:00:00Z", batch_id=f"batch-winch-{number}",
        )
    merged = _synced(settings).recall("winch brake holds tonnes north pier", limit=1)
    assert _ids(merged) == ["mem-winch"]


def test_briefing_drops_a_contradicted_preface(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    path = _write_note(
        settings.memory_root, "Buoy.md", memory_id="mem-buoy", title="Buoy Light",
        projects=["harbor"],
        body="WRONG_PREFACE the buoy light is red.\n\n"
        + _slice("Battery", "The buoy battery lasts 30 days."),
    )
    service = _synced(settings)
    record_feedback(
        settings, target_id="mem-buoy", outcome="pin", evidence="user", actor="user",
        session_id="s1",
    )
    record_feedback(
        settings, target_id="mem-buoy", slice_id="mem-buoy#_overview",
        outcome="contradicted", evidence="ci/buoy.log:3",
    )
    for scope in ("global", "harbor"):
        content = read_briefing(settings, scope)["content"]
        assert "WRONG_PREFACE" not in content
        assert "The buoy battery lasts 30 days." in content
    ranked = service.recall("buoy light red preface", limit=1)
    assert "contradicted by external evidence" in ranked.evidence[0].reasons

    # A corrected preface has another hash, so it is visible again.
    path.write_text(
        path.read_text(encoding="utf-8").replace("WRONG_PREFACE the buoy light is red", "The buoy light is green"),
        encoding="utf-8",
    )
    for scope in ("global", "harbor"):
        assert "The buoy light is green." in read_briefing(settings, scope)["content"]
    ranked = _synced(settings).recall("buoy light green", limit=1)
    assert "The buoy light is green." in ranked.evidence[0].text
    assert "contradicted by external evidence" not in ranked.evidence[0].reasons


def test_briefing_drops_a_contradicted_note_without_sections(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Beacon.md", memory_id="mem-beacon", title="Beacon Code",
        projects=["harbor"], body="WRONG_BEACON the beacon code is 5521.",
    )
    record_feedback(
        settings, target_id="mem-beacon", outcome="pin", evidence="user", actor="user",
        session_id="s1",
    )
    assert "WRONG_BEACON" in read_briefing(settings, "harbor")["content"]
    record_feedback(
        settings, target_id="mem-beacon", slice_id="mem-beacon#_overview",
        outcome="contradicted", evidence="ci/beacon.log:1",
    )
    for scope in ("global", "harbor"):
        assert "WRONG_BEACON" not in read_briefing(settings, scope)["content"]


def test_preface_feedback_does_not_mark_a_section_named_overview(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Mast.md", memory_id="mem-mast", title="Mast Paint",
        body="The mast paint is blue.\n\n## Overview\n\nThe mast paint dries in 6 hours.\n",
    )
    service = _synced(settings)
    record_feedback(
        settings, target_id="mem-mast", slice_id="mem-mast#_overview",
        outcome="contradicted", evidence="ci/mast.log:1",
    )
    marked = {
        item.slice_id: "contradicted by external evidence" in item.reasons
        for item in service.recall("which mast paint dries blue?", limit=5).evidence
    }
    assert marked == {"mem-mast#_overview": True, "mem-mast#overview": False}


def test_updated_never_carries_text_out_of_the_response(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Radio.md", memory_id="mem-radio", title="Radio Channel",
        created="2026-01-10", updated='"password: harborlight99"',
        body=_slice("Channel", "The radio channel is 16.", updated="token=harborlight99"),
    )
    service = _synced(settings)
    for query in ("which radio channel is used?", "mem-radio"):
        response = service.recall(query)
        assert response.evidence[0].updated == "2026-01-10"
        assert "harborlight99" not in response.model_dump_json()


@pytest.mark.parametrize("bad_date", ["yesterday", "2099-01-01"])
def test_invalid_and_future_dates_are_missing(tmp_path: Path, bad_date: str) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Anchor.md", memory_id="mem-anchor", title="Anchor Winch",
        updated="2026-02-02", review_after="2026-03-01", projects=["harbor"],
        body=_slice("Speed", "The anchor winch turns at 9 meters per minute.", updated=bad_date),
    )
    _write_note(
        settings.memory_root, "Chain.md", memory_id="mem-chain", title="Chain Locker",
        created="2026-01-03", updated=bad_date, body="The chain locker holds 200 meters.",
    )
    _add_chat_message(
        settings, external_id="msg-chain", text="The chain locker holds 180 meters now.",
        occurred_at="2026-05-05T08:00:00Z",
    )
    service = _synced(settings)
    for query in ("anchor winch turns meters per minute?", "mem-anchor"):
        item = service.recall(query).evidence[0]
        assert (item.memory_id, item.updated) == ("mem-anchor", "2026-02-02")
        assert "review overdue" in item.reasons
    for query in ("chain locker holds how many meters?", "Chain Locker"):
        item = next(i for i in service.recall(query).evidence if i.memory_id == "mem-chain")
        assert item.updated == "2026-01-03"
        assert "newer message" in item.reasons
    assert "(note: 2026-02-02)" in read_briefing(settings, "harbor")["content"]


def test_date_from_a_time_zone_that_is_ahead_is_valid() -> None:
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    assert valid_date((now + timedelta(hours=25)).isoformat(), now)
    assert not valid_date((now + timedelta(hours=27)).isoformat(), now)


def test_memory_briefing_tool_never_uses_or_writes_a_stored_file(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Davit.md", memory_id="mem-davit", title="Davit Arm",
        projects=["harbor"], body="The davit arm lifts 800 kilograms.",
    )
    tool = create_server(settings)._tool_manager._tools["memory_briefing"].fn
    assert "800 kilograms" in tool(scope="harbor")["content"]
    assert not (settings.memory_root / "Briefings").exists()

    record_feedback(
        settings, target_id="mem-davit", outcome="validated", evidence="ci/davit.log:0"
    )
    generate_scoped_briefing(settings, "harbor", write=True)
    stored = (settings.memory_root / "Briefings" / "harbor.md").read_bytes()
    assert b"800 kilograms" in stored
    # While a reader is open, new feedback stays in the write-ahead log.
    with contextlib.closing(sqlite3.connect(feedback_db_path(settings))) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM feedback_rollups").fetchone()
        record_feedback(
            settings, target_id="mem-davit", outcome="contradicted", evidence="ci/davit.log:1"
        )
        assert "800 kilograms" not in tool(scope="harbor")["content"]
    assert (settings.memory_root / "Briefings" / "harbor.md").read_bytes() == stored
    assert not (settings.memory_root / "MEMORY.md").exists()


def test_hand_written_notes_at_the_briefing_paths_are_normal_notes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Source.md", memory_id="mem-source", title="Source Note", projects=["harbor"],
        body="The slipway rail gauge is 1435 millimeters.",
    )
    (vault / "MEMORY.md").write_text(
        "# My index\n\nThe hand-written index names the slipway crew.\n", encoding="utf-8"
    )
    path = _write_note(
        vault, "Briefings/harbor.md", memory_id="mem-my-harbor", title="Harbor Rules",
        body="The hand-written harbor rules forbid night welding.",
    )
    hand_written = path.read_text(encoding="utf-8")
    service = _synced(settings)

    def rules() -> list[str]:
        found = service.recall("harbor rules forbid night welding?", limit=5)
        return [item.memory_id for item in found.evidence if "welding" in item.text]

    assert rules() == ["mem-my-harbor"]
    assert service.recall("mem-my-harbor").intent == "exact"
    index_hits = service.recall("hand-written index slipway crew", limit=3)
    assert any(citation.path.endswith("MEMORY.md") for citation in index_hits.citations)

    # The server never writes over the hand-written file.
    result = generate_scoped_briefing(settings, "harbor", write=True)
    assert "Briefings/harbor.md" in result["warnings"][0]
    assert path.read_text(encoding="utf-8") == hand_written

    # The file becomes a generated briefing, and then a normal note again.
    path.unlink()
    generate_scoped_briefing(settings, "harbor", write=True)
    changed = service.sync()
    assert changed.ok and changed.index.removed == 1
    assert rules() == []
    assert not service.engine.index.canonical_stale()
    assert service.engine.index.parse_errors() == []
    assert service.engine.index.document("mem-briefing-scope-harbor") is None
    unchanged = service.sync().index
    assert (unchanged.added, unchanged.changed, unchanged.removed) == (0, 0, 0)
    assert unchanged.unchanged == unchanged.documents == 2

    path.write_text(hand_written, encoding="utf-8")
    assert service.sync().index.added == 1
    assert rules() == ["mem-my-harbor"]


def test_chain_stops_at_the_last_active_note(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "A.md", memory_id="mem-chain-a", title="Hoist Limit Alpha", superseded_by="mem-chain-b",
        body="The hoist limit is 3 tonnes for code HST-31.", identifiers=["HST-31"],
    )
    _write_note(
        vault, "B.md", memory_id="mem-chain-b", title="Second", body="It was raised to 4 tonnes.",
    )
    _write_note(
        vault, "C.md", memory_id="mem-chain-c", title="Third", status="needs-review",
        supersedes=["mem-chain-b"], body="A draft raises it to 5 tonnes.",
    )
    service = _synced(settings)

    for query in ("hoist limit alpha tonnes for the code?", "HST-31"):
        response = service.recall(query, limit=5)
        ids = _ids(response)
        assert ids[:2] == ["mem-chain-b", "mem-chain-c"] and "mem-chain-a" not in ids
        assert "redirected from superseded note" in response.evidence[0].reasons
        assert "needs review" in response.evidence[1].reasons
        review = [warning for warning in response.warnings if "has status needs-review" in warning]
        assert len(review) == 1 and "both notes are returned" in review[0]

    # The ID selects the old note. The response names the notes that replace it.
    exact = service.recall("mem-chain-a", limit=5)
    assert _ids(exact) == ["mem-chain-a"]
    assert "superseded by mem-chain-b" in exact.evidence[0].reasons
    review = [warning for warning in exact.warnings if "has status needs-review" in warning]
    assert len(review) == 1 and "does not include mem-chain-b and mem-chain-c" in review[0]


def test_replacement_warning_tells_what_the_result_contains(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old.md", memory_id="mem-fee-old", title="Mooring Fee",
        body="The mooring fee is 120 credits.",
    )
    _write_note(
        vault, "New.md", memory_id="mem-fee-new", title="Fee Draft", status="needs-review",
        supersedes=["mem-fee-old"], body="The mooring fee draft is 150 credits.",
    )
    service = _synced(settings)
    for query in ("what is the mooring fee in credits?", "mem-fee-old"):
        for limit in (1, 5):
            response = service.recall(query, limit=limit)
            shown = set(_ids(response))
            assert len(shown) == min(limit, 2)
            (warning,) = [w for w in response.warnings if "has status needs-review" in w]
            assert ("both notes are returned" in warning) == (len(shown) == 2)
            if limit == 1:
                (missing,) = {"mem-fee-old", "mem-fee-new"} - shown
                assert f"does not include {missing}" in warning
            for item in response.evidence:
                assert f"replacement {item.memory_id} needs review" not in item.reasons


def test_exact_and_ranked_paths_agree_about_section_dates(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    # The note date is old, but its section is fresh.
    _write_note(
        vault, "Fresh.md", memory_id="mem-fresh", title="Crane Rail Gap", updated="2026-02-01",
        review_after="2026-03-01",
        body=_slice("Gap", "The crane rail gap is 6 millimeters.", updated="2026-06-10"),
    )
    # The note date is fresh, but its section is old.
    _write_note(
        vault, "Stale.md", memory_id="mem-stale", title="Bilge Pump Rate", updated="2026-06-10",
        review_after="2026-03-01",
        body=_slice("Rate", "The bilge pump rate is 40 liters.", updated="2026-02-01"),
    )
    for name, text in (
        ("rail", "The crane rail gap is 7 millimeters."),
        ("pump", "The bilge pump rate is 35 liters."),
    ):
        _add_chat_message(
            settings, external_id=f"msg-{name}", text=text,
            occurred_at="2026-05-05T08:00:00Z", batch_id=f"batch-{name}",
        )
    service = _synced(settings)
    marks = {"review overdue", "newer message"}
    for queries, expected in (
        (("what is the crane rail gap?", "mem-fresh", "Crane Rail Gap"), set()),
        (("what is the bilge pump rate?", "mem-stale", "Bilge Pump Rate"), marks),
    ):
        for query in queries:
            response = service.recall(query, limit=5)
            note = next(i for i in response.evidence if i.evidence_class == "distilled")
            assert marks & set(note.reasons) == expected, query


def test_a_neighbor_section_does_not_cause_a_newer_message_mark(tmp_path: Path) -> None:
    """The check uses the section that matched, not the neighbors that recall adds."""

    class Reranker:
        name = "fake"

        def score(self, query: str, documents: list[str]) -> list[float]:
            # The second line of a note document is the heading of its section.
            return [
                0.9 if "6 weeks" in text or text.split("\n")[1] == first else 0.1
                for text in documents
            ]

    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Boom.md", memory_id="mem-boom", title="Boom",
        body=_slice("Reach", "The boom reach is 30 meters.")
        + "\n" + _slice("Grease", "The lithium grease interval for bearings is 8 weeks."),
    )
    _add_chat_message(
        settings, external_id="msg-boom", occurred_at="2026-05-05T08:00:00Z",
        text="The lithium grease interval for bearings is 6 weeks now.",
    )
    service = _synced(settings)
    service._reranker = lambda: Reranker()
    for first, expected in (("Reach", False), ("Grease", True)):
        response = service.recall("lithium grease interval for bearings", limit=2)
        note = next(i for i in response.evidence if i.memory_id == "mem-boom")
        assert note.heading == first and "8 weeks" in note.text
        assert ("newer message" in note.reasons) == expected, first


def test_a_needs_review_neighbor_has_a_mark(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Pontoon.md", memory_id="mem-pontoon", title="Pontoon",
        body=_slice("Load", "The pontoon load limit is 25 tonnes for trucks.")
        + "\n" + _slice("Draft", "The pontoon draft is 80 centimeters.", status="needs-review")
        + "\n" + _slice("Color", "Pontoon paint is grey."),
    )
    service = _synced(settings)
    marked = service.recall("pontoon load limit tonnes trucks", limit=1).evidence[0]
    assert marked.slice_id.endswith("#load") and "needs review" not in marked.reasons
    assert "[needs review]\n## Draft" in marked.text
    # A neighbor without a problem has no mark.
    own = service.recall("pontoon draft centimeters", limit=1).evidence[0]
    assert own.slice_id.endswith("#draft") and "needs review" in own.reasons
    assert "Pontoon paint is grey." in own.text and "[" not in own.text


def test_a_marked_relationship_target_gives_a_warning(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Seed.md", memory_id="mem-seed", title="Signal Lamp", related=["[[Lens]]"],
        body="The signal lamp uses the lens of [[Lens]].",
    )
    _write_note(
        vault, "Lens.md", memory_id="mem-lens", title="Lens",
        body=_slice("Size", "The diameter is 20 centimeters."),
    )
    service = _synced(settings)
    queries = ("mem-seed", "what does the signal lamp use?")
    for query in queries:
        response = service.recall(query, limit=1)
        assert response.relationships
        assert not any("Related note" in warning for warning in response.warnings)
    record_feedback(
        settings, target_id="mem-lens", slice_id="mem-lens#size",
        outcome="contradicted", evidence="ci/lens.log:1",
    )
    for query in queries:
        warnings = service.recall(query, limit=1).warnings
        assert "Related note mem-lens: contradicted by external evidence." in warnings


# ---------------------------------------------------------------------------
# 6. DEFECTS THAT THE SECOND REVIEW FOUND
# ---------------------------------------------------------------------------


def test_index_with_the_old_table_layout_is_reported_and_rebuilt(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    note = _write_note(
        settings.memory_root, "Sluice.md", memory_id="mem-sluice", title="Sluice Gate",
        projects=["harbor"], body=_slice("Height", "The sluice gate height is 3 meters."),
    )
    old = _synced(settings).engine.index.path
    # Schema version 20 had no `created` and no `slice_updated` column.
    with contextlib.closing(sqlite3.connect(old)) as connection, connection:
        connection.execute("ALTER TABLE documents DROP COLUMN created")
        connection.execute("ALTER TABLE chunks DROP COLUMN slice_updated")
        connection.execute("ALTER TABLE slices DROP COLUMN slice_updated")
        connection.execute("UPDATE metadata SET value = '20' WHERE key = 'schema_version'")
    note.write_text(note.read_text(encoding="utf-8").replace("3 meters", "4 meters"), encoding="utf-8")

    service = MemoryService(settings)
    for query in ("sluice gate height?", "mem-sluice"):
        before = service.recall(query)
        assert not before.evidence
        assert "index_upgrade_required" in before._execution_state.reason_codes
        assert any("Run memory_sync to upgrade the index" in text for text in before.warnings)
    # The tools that read the notes themselves work before the upgrade.
    assert "4 meters" in read_briefing(settings, "harbor")["content"]
    tools = create_server(settings)._tool_manager._tools
    assert "4 meters" in str(tools["memory_read"].fn("mem-sluice"))

    assert service.sync().ok
    for query in ("sluice gate height?", "mem-sluice"):
        (item,) = service.recall(query).evidence
        assert "4 meters" in item.text and item.updated == "2026-02-10"


def test_a_relationship_to_a_note_without_shown_text_is_dropped(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Seed.md", memory_id="mem-seed", title="Signal Lamp",
        related=["[[Ghost]]", "[[Lens]]"], body="The signal lamp has [[Ghost]] and [[Lens]].",
    )
    _write_note(
        vault, "Ghost.md", memory_id="mem-ghost", title="Ghost",
        body=_slice("Old", "This section is replaced.", status="superseded"),
    )
    _write_note(vault, "Lens.md", memory_id="mem-lens", title="Lens", body="It is 20 cm wide.")
    service = _synced(settings)
    for query in ("mem-seed", "what does the signal lamp have?"):
        named = str(service.recall(query, limit=1).relationships)
        assert "Lens" in named and "Ghost" not in named


def test_a_related_note_that_is_overdue_gives_no_warning(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Seed.md", memory_id="mem-seed", title="Signal Lamp", related=["[[Lens]]"],
        body="The signal lamp uses the lens of [[Lens]].",
    )
    _write_note(
        vault, "Lens.md", memory_id="mem-lens", title="Lens", review_after="2026-03-01",
        body=_slice("Size", "It is 20 cm wide.")
        + "\n" + _slice("Tint", "The tint is not known.", status="needs-review"),
    )
    service = _synced(settings)
    for query in ("mem-seed", "what does the signal lamp use?"):
        related = [w for w in service.recall(query, limit=1).warnings if "Related note" in w]
        assert related == ["Related note mem-lens: needs review."]


def test_damaged_supersedes_values_in_the_index_do_not_stop_recall(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old.md", memory_id="mem-tow-old", title="Tow Line", body="The tow line is 50 meters.",
    )
    _write_note(
        vault, "New.md", memory_id="mem-tow-new", title="Tow Rope",
        supersedes=["mem-tow-old", "mem-hook"],
        body="The tow rope is 60 meters.",
    )
    _write_note(
        vault, "Bad.md", memory_id="mem-bad", title="Tow Rope", supersedes=["mem-other"],
        body="The bell rings at noon.",
    )
    _write_note(
        vault, "Hook.md", memory_id="mem-hook", title="Hook", superseded_by="Tow Rope",
        body="The hook holds the line.",
    )
    _write_note(
        vault, "Link.md", memory_id="mem-link", title="Link",
        body="The link names [[Bad]].",
    )
    service = _synced(settings)
    with contextlib.closing(sqlite3.connect(service.engine.index.path)) as connection, connection:
        connection.execute("UPDATE documents SET supersedes_json = '[bad' WHERE memory_id = 'mem-bad'")
    response = MemoryService(settings).recall("how long is the tow line in meters?")
    assert _ids(response)[0] == "mem-tow-new"
    # The damaged note is a relationship target and has the same title as the replacement.
    assert _ids(MemoryService(settings).recall("mem-link")) == ["mem-link"]
    response = MemoryService(settings).recall("mem-hook")
    assert "superseded by mem-tow-new" in response.evidence[0].reasons


def test_needs_review_filter_finds_sections_in_active_notes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    review = _slice("Rate", "The capstan rate is 12 turns.", status="needs-review")
    _write_note(
        vault, "Mix.md", memory_id="mem-mix", title="Capstan Mix", identifiers=["CAP-7"],
        body=_slice("Oil", "The capstan oil is grade 40.") + "\n" + review,
    )
    _write_note(
        vault, "Clean.md", memory_id="mem-clean", title="Capstan Clean",
        body=_slice("Rate", "The capstan rate of this type is 14 turns."),
    )
    _write_note(
        vault, "Gone.md", memory_id="mem-gone", title="Capstan Gone", status="archived", body=review,
    )
    service = _synced(settings)
    ranked = service.recall("how many turns is the capstan rate?", status="needs-review", limit=5)
    assert [(item.memory_id, item.heading) for item in ranked.evidence] == [("mem-mix", "Rate")]
    assert "needs review" in ranked.evidence[0].reasons
    for query in ("mem-mix", "Capstan Mix", "CAP-7"):
        exact = service.recall(query, status="needs-review")
        assert exact.intent == "exact" and _ids(exact) == ["mem-mix"]
        assert "needs review" in exact.evidence[0].reasons
    for query in ("mem-clean", "mem-gone"):
        found = _ids(service.recall(query, status="needs-review"))
        assert query not in found


@pytest.mark.parametrize(
    "target",
    [
        "mem-new#second",
        "[[mem-new#second]]",
        "[[mem-new#second|the new note]]",
        "[[Berth#Second|the new note]]",
        "[[Berth#Third Part|the new note]]",
        "[[Berth#fixed-id]]",
    ],
)
def test_superseded_by_link_keeps_its_section(tmp_path: Path, target: str) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old.md", memory_id="mem-old", title="Fender", superseded_by=f'"{target}"',
        body="The fender spacing is 5 meters.",
    )
    _write_note(
        vault, "New.md", memory_id="mem-new", title="Berth",
        body="## First\n\nThe fender spacing plan is here.\n\n## Second\n\nUse 6 meters.\n\n"
        "## Third Part\n%% slice: id=mem-new#fixed-id kind=fact status=active %%\n\nUse 7 meters.\n",
    )
    hit = _synced(settings).recall("what is the fender spacing?", limit=1).evidence[0]
    last = "Third" in target or "fixed" in target
    assert hit.slice_id == ("mem-new#fixed-id" if last else "mem-new#second")


def test_an_explicit_section_id_comes_before_a_heading(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "Old.md", memory_id="mem-old", title="Fender",
        superseded_by='"[[mem-new#limit]]"', body="The fender spacing is 5 meters.",
    )
    _write_note(
        vault, "New.md", memory_id="mem-new", title="Berth",
        body="## Limit\n%% slice: id=mem-new#old-limit kind=fact status=active %%\n\n"
        "The fender spacing plan is here.\n\n"
        "## Spacing\n%% slice: id=mem-new#limit kind=fact status=active %%\n\nUse 6 meters.\n",
    )
    hit = _synced(settings).recall("what is the fender spacing?", limit=1).evidence[0]
    assert hit.slice_id == "mem-new#limit"


@pytest.fixture
def local_zone(monkeypatch: pytest.MonkeyPatch):
    """Return a function that sets the local time zone for one test."""

    def set_zone(name: str) -> None:
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield set_zone
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    ("zone", "now", "overdue"),
    [
        # 22 December, 14:00 local time, and then 23 December, 01:00 local time.
        ("Pacific/Pago_Pago", datetime(2026, 12, 23, 1, tzinfo=timezone.utc), False),
        ("Pacific/Pago_Pago", datetime(2026, 12, 23, 12, tzinfo=timezone.utc), True),
        # 22 December, 23:00 local time, and then 23 December, 01:00 local time.
        ("Pacific/Kiritimati", datetime(2026, 12, 22, 9, tzinfo=timezone.utc), False),
        ("Pacific/Kiritimati", datetime(2026, 12, 22, 11, tzinfo=timezone.utc), True),
    ],
)
def test_a_review_date_is_a_local_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_zone, zone: str, now: datetime, overdue: bool
) -> None:
    local_zone(zone)
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Mole.md", memory_id="mem-mole", title="Mole Lamp",
        review_after="2026-12-23", body="The mole lamp is amber.",
    )
    service = _synced(settings)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    for module in ("service", "retrieval"):
        monkeypatch.setattr(f"ai_memory_mcp.{module}.datetime", Clock)
    for query in ("mem-mole", "which color is the mole lamp?"):
        (item,) = service.recall(query).evidence
        assert ("review overdue" in item.reasons) is overdue


def test_a_date_from_the_most_eastern_zone_is_valid_in_the_most_western_zone(local_zone) -> None:
    local_zone("Pacific/Kiritimati")
    now = datetime(2026, 12, 22, 10, 30, tzinfo=timezone.utc)
    written = now.astimezone().date().isoformat()
    assert written == "2026-12-23"
    local_zone("Pacific/Pago_Pago")
    assert valid_date(written, now) == written
    assert valid_date("2026-12-24", now) == ""


@pytest.mark.parametrize("zone", ["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def test_a_briefing_has_the_local_date(tmp_path: Path, local_zone, zone: str) -> None:
    # At each hour, the local date of at least one of these zones is not the UTC date.
    local_zone(zone)
    settings = _make_settings(tmp_path)
    today = datetime.now().date().isoformat()
    for scope in ("global", "harbor"):
        assert f"updated: {today}\n" in read_briefing(settings, scope)["content"]


def test_feedback_path_that_is_a_folder_gives_the_warning(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root, "Oar.md", memory_id="mem-oar", title="Oar",
        body="The oar is 3 meters.",
    )
    service = _synced(settings)
    assert FEEDBACK_UNREADABLE_WARNING not in service.recall("mem-oar").warnings
    feedback_db_path(settings).mkdir(parents=True)
    for query in ("mem-oar", "how long is the oar?"):
        assert FEEDBACK_UNREADABLE_WARNING in service.recall(query).warnings


def test_exact_warnings_name_their_note(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault, "A.md", memory_id="mem-a", title="Ladder", superseded_by="mem-b",
        body="The ladder has 9 steps.",
    )
    _write_note(
        vault, "B.md", memory_id="mem-b", title="Ladder Draft", status="needs-review",
        body="The ladder has 11 steps.",
    )
    service = _synced(settings)
    record_feedback(
        settings, target_id="mem-b", outcome="contradicted", evidence="ci/ladder.log:1"
    )
    response = service.recall("mem-a", limit=5)
    assert _ids(response) == ["mem-a", "mem-b"]
    assert not any(warning.startswith("This note") for warning in response.warnings)
    assert "Note mem-b is marked needs-review." in response.warnings
    assert "Note mem-b has an active contradiction from external evidence." in response.warnings
