from __future__ import annotations

import io
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_memory_mcp.artifacts.distillation import list_pending_distillations
from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from ai_memory_mcp.artifacts.schema import connect_artifact_db, migrate_artifact_db
from ai_memory_mcp.briefing import (
    MAX_GLOBAL_BYTES,
    MAX_GLOBAL_LINES,
    MAX_SCOPED_BYTES,
    MAX_SCOPED_LINES,
    generate_global_memory_index,
    generate_scoped_briefing,
    read_briefing,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import rollback_dream, run_dream
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.server import create_server


def _make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        graph_path=state / "graph.json",
        state_dir=state,
        embedding_provider="hashed",
        artifact_db=raw / "artifacts.sqlite3",
        artifact_objects_dir=raw / "objects",
        artifact_backup_dir=raw / "backups",
    )
    migrate_artifact_db(settings)
    return settings


def _write_note(
    vault: Path,
    rel_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    domain: str = "work",
    projects: list[str] | None = None,
) -> Path:
    target = vault / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    projects_yaml = ""
    if projects:
        items = "\n".join(f"  - {item}" for item in projects)
        projects_yaml = f"related_projects:\n{items}\n"
    content = (
        "---\n"
        "schema_version: 2\n"
        f"memory_id: {memory_id}\n"
        f"title: {title}\n"
        "type: memory\n"
        "record_type: note\n"
        f"domain: {domain}\n"
        "status: active\n"
        "created: 2026-10-01\n"
        "updated: 2026-10-01\n"
        f"{projects_yaml}"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: task:synthetic-1\n"
        "    verified: 2026-10-01\n"
        "---\n"
        f"# {title}\n\n"
        f"{body}\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def _ingest_synthetic_artifacts(settings: Settings) -> None:
    lines = [
        json.dumps(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "batch-synthetic-phase3-001",
                "source": "chat-app",
                "source_instance": "workspace-alpha",
                "observed_at": "2026-10-10T10:00:00Z",
                "event_count": 3,
            }
        ),
        # Empty meeting (no text, no transcript cues)
        json.dumps(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "meeting",
                "operation": "upsert",
                "external_id": "mtg-empty-001",
                "payload": {
                    "title": "Empty Standup",
                    "occurred_at": "2026-10-10T09:00:00Z",
                    "text": "",
                },
            }
        ),
        # Substantive conversation + message
        json.dumps(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "conversation",
                "operation": "upsert",
                "external_id": "conv-real-001",
                "payload": {
                    "title": "Database Port Decision",
                    "occurred_at": "2026-10-10T09:30:00Z",
                    "text": "",
                },
            }
        ),
        json.dumps(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "msg-real-001",
                "parent": {
                    "entity": "conversation",
                    "external_id": "conv-real-001",
                },
                "payload": {
                    "author": {"name": "Alex Rivera", "id_confidence": "display-name-only"},
                    "occurred_at": "2026-10-10T09:31:00Z",
                    "text": "We decided to run the staging database on port 5433.",
                    "content_format": "plain",
                },
            }
        ),
    ]
    raw_stream = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
    batch = read_artifact_batch(raw_stream)
    ingest_artifact_batch(settings, batch)


def test_briefing_caps_under_heavy_load(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    long_detail = "Detailed operational note content " * 6

    for idx in range(260):
        mid = f"mem-load-{idx:03d}"
        _write_note(
            settings.memory_root,
            f"Notes/Note-{idx:03d}.md",
            memory_id=mid,
            title=f"Synthetic Service Note {idx:03d}",
            body=f"Summary {idx:03d}: {long_detail}",
            projects=["project-alpha"],
        )
        for day, episode in enumerate(("a", "b")):
            record_feedback(
                settings,
                target_id=mid,
                outcome="validated",
                evidence="synthetic verification",
                session_id=f"sess-{idx}-{episode}",
                now=datetime(2026, 3, 1, tzinfo=timezone.utc) + timedelta(days=day),
            )

    global_result = generate_global_memory_index(settings, write=True)
    assert global_result["scope"] == "global"
    assert 0 < global_result["entry_count"] < 260
    assert global_result["lines"] <= MAX_GLOBAL_LINES
    assert global_result["bytes"] <= MAX_GLOBAL_BYTES
    assert (settings.memory_root / "MEMORY.md").is_file()

    scoped_result = generate_scoped_briefing(settings, "project-alpha", write=True)
    assert scoped_result["scope"] == "project-alpha"
    assert 0 < scoped_result["entry_count"] < 260
    assert scoped_result["lines"] <= MAX_SCOPED_LINES
    assert scoped_result["bytes"] <= MAX_SCOPED_BYTES
    assert (settings.memory_root / "Briefings" / "project-alpha.md").is_file()


def test_read_briefing_and_mcp_tool(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alpha-Runbook.md",
        memory_id="mem-alpha-runbook",
        title="Alpha Runbook",
        body="Use port 5433 for the staging database.",
        projects=["alpha"],
    )
    record_feedback(
        settings,
        target_id="mem-alpha-runbook",
        outcome="pin",
        evidence="core operational rule",
        actor="user",
        session_id="sess-pin-1",
    )

    # On-demand read before files exist
    global_dynamic = read_briefing(settings, scope=None)
    assert global_dynamic["scope"] == "global"
    assert "Alpha Runbook" in global_dynamic["content"]
    assert global_dynamic["lines"] <= MAX_GLOBAL_LINES
    assert global_dynamic["bytes"] <= MAX_GLOBAL_BYTES

    scoped_dynamic = read_briefing(settings, scope="alpha")
    assert scoped_dynamic["scope"] == "alpha"
    assert "Alpha Runbook" in scoped_dynamic["content"]
    assert scoped_dynamic["lines"] <= MAX_SCOPED_LINES
    assert scoped_dynamic["bytes"] <= MAX_SCOPED_BYTES

    # Write and read back via MCP tool
    generate_global_memory_index(settings, write=True)
    generate_scoped_briefing(settings, "alpha", write=True)

    server = create_server(settings)
    tool_fn = server._tool_manager._tools["memory_briefing"].fn
    mcp_global = tool_fn(scope="global")
    mcp_scoped = tool_fn(scope="alpha")
    assert mcp_global["scope"] == "global"
    assert "Alpha Runbook" in mcp_global["content"]
    assert mcp_scoped["scope"] == "alpha"
    assert "Alpha Runbook" in mcp_scoped["content"]


def test_run_dream_marks_empty_artifacts_without_creating_empty_notes(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Active-Fact.md",
        memory_id="mem-active-fact",
        title="Active Fact",
        body="Deployments run from the main branch.",
        projects=["beta"],
    )
    record_feedback(
        settings,
        target_id="mem-active-fact",
        outcome="validated",
        evidence="verified",
        session_id="sess-1",
    )
    _ingest_synthetic_artifacts(settings)

    pending_before = list_pending_distillations(settings, limit=50)
    assert len(pending_before) == 2

    md_files_before = {
        p.relative_to(settings.memory_root).as_posix()
        for p in settings.memory_root.rglob("*.md")
    }

    report = run_dream(settings, dry_run=False, scopes=["beta"])
    assert report.ok is True
    assert report.stage2_empty_artifacts_marked == 1
    assert report.stage3_memory_index_lines > 0
    assert len(report.stage4_briefings_written) == 1
    assert report.stage5_synced is True

    # Only MEMORY.md and Briefings/beta.md were added; no empty meeting note was created
    md_files_after = {
        p.relative_to(settings.memory_root).as_posix()
        for p in settings.memory_root.rglob("*.md")
    }
    assert md_files_after - md_files_before == {"MEMORY.md", "Briefings/beta.md"}

    # Substantive conversation remains pending; empty meeting is no-durable-memory
    pending_after = list_pending_distillations(settings, limit=50)
    assert len(pending_after) == 1
    assert pending_after[0].title == "Database Port Decision"

    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        row = conn.execute(
            """
            SELECT d.status, d.outcome_reason
            FROM distillation_state AS d
            JOIN artifacts AS a USING(artifact_id)
            WHERE a.external_id = 'mtg-empty-001'
            """
        ).fetchone()
    assert row is not None
    assert row["status"] == "no-durable-memory"
    assert "no substantive" in str(row["outcome_reason"]).casefold()

    report_path = settings.state_dir / "dream-runs" / report.run_id / "report.json"
    assert report_path.is_file()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["stage2_empty_artifacts_marked"] == 1


def test_rollback_dream_restores_modified_and_demoted_files(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    original_memory_md = (
        "---\nmemory_id: mem-briefing-global\n---\n\n# Memory Index\n\nEarlier index content.\n"
    )
    (settings.memory_root / "MEMORY.md").write_text(
        original_memory_md, encoding="utf-8"
    )
    placeholder_note = _write_note(
        settings.memory_root,
        "Notes/Empty-Meeting.md",
        memory_id="mem-empty-meeting",
        title="Empty Meeting",
        body="No transcript or durable memory was available for this meeting.",
    )
    original_placeholder_text = placeholder_note.read_text(encoding="utf-8")

    report = run_dream(
        settings,
        dry_run=False,
        apply_demotions=True,
        scopes=["gamma"],
    )
    assert report.ok is True
    assert "Notes/Empty-Meeting.md" in report.stage3_demoted_files
    assert not placeholder_note.exists()
    assert (settings.memory_root / "MEMORY.md").read_text(encoding="utf-8") != original_memory_md
    assert (settings.memory_root / "Briefings" / "gamma.md").is_file()

    rb = rollback_dream(settings, report.run_id)
    assert rb["ok"] is True
    assert rb["restored_files"] >= 3
    assert (settings.memory_root / "MEMORY.md").read_text(encoding="utf-8") == original_memory_md
    assert placeholder_note.is_file()
    assert placeholder_note.read_text(encoding="utf-8") == original_placeholder_text
    # Newly created briefing was archived non-destructively, not deleted
    assert not (settings.memory_root / "Briefings" / "gamma.md").exists()
    assert (
        settings.state_dir
        / "dream-runs"
        / report.run_id
        / "rolled-back"
        / "Briefings"
        / "gamma.md"
    ).is_file()


def test_in_place_transcript_watermark_scan_does_not_copy_to_sqlite(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Starter.md",
        memory_id="mem-starter",
        title="Starter",
        body="Starter note body.",
    )
    transcript_dir = tmp_path / "coding-sessions"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    session_file = transcript_dir / "session-001.jsonl"
    session_file.write_text(
        json.dumps({"role": "user", "content": "UNIQUE_TRANSCRIPT_SENTINEL_9911"}) + "\n",
        encoding="utf-8",
    )

    first = run_dream(
        settings,
        dry_run=False,
        transcript_dirs=[transcript_dir],
    )
    assert first.ok is True
    assert first.stage1_transcripts_scanned == 1
    # Must never copy local coding transcripts into artifacts.sqlite3
    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        assert int(conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]) == 0

    # Re-running with unchanged transcript scans 0 sessions due to watermark
    second = run_dream(
        settings,
        dry_run=False,
        transcript_dirs=[transcript_dir],
    )
    assert second.ok is True
    assert second.stage1_transcripts_scanned == 0

    # Updating the transcript advances mtime and is picked up by the next scan
    session_file.write_text(
        json.dumps({"role": "user", "content": "UNIQUE_TRANSCRIPT_SENTINEL_9922"}) + "\n",
        encoding="utf-8",
    )
    stat = session_file.stat()
    os.utime(session_file, ns=(stat.st_atime_ns + 1_000_000, stat.st_mtime_ns + 1_000_000))

    third = run_dream(
        settings,
        dry_run=False,
        transcript_dirs=[transcript_dir],
    )
    assert third.ok is True
    assert third.stage1_transcripts_scanned == 1
    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        assert int(conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]) == 0
