from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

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
    scope_slug,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import rollback_dream, run_dream
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.intake import inspect_vault
from ai_memory_mcp.server import create_server


SYNTH_SECRET_KEY = "SYNTH_SECRET_VALUE_9876543210"
SYNTH_SECRET_PASS = "SynthPassValue_123456789"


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


def _write_v2_note(
    vault: Path,
    rel_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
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
        "domain: work\n"
        "status: active\n"
        "created: 2026-10-01\n"
        "updated: 2026-10-01\n"
        f"{projects_yaml}"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: task:audit-ws4\n"
        "    verified: 2026-10-01\n"
        "---\n\n"
        f"# {title}\n\n"
        f"{body}\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def _ingest_events(settings: Settings, batch_id: str, events: list[dict]) -> None:
    header = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": batch_id,
        "source": "chat-app",
        "source_instance": "workspace-audit",
        "observed_at": "2026-11-01T10:00:00Z",
        "event_count": len(events),
    }
    lines = [json.dumps(header), *(json.dumps(ev) for ev in events)]
    batch = read_artifact_batch(io.BytesIO(("\n".join(lines) + "\n").encode("utf-8")))
    ingest_artifact_batch(settings, batch)


def test_briefing_masks_secrets_and_passes_inspect_vault(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_v2_note(
        settings.memory_root,
        "Notes/Service-Creds.md",
        memory_id="mem-ws4-creds",
        title="Service Credentials",
        body=(
            f"api_key={SYNTH_SECRET_KEY}\n"
            f"password={SYNTH_SECRET_PASS}\n\n"
            "## Sandbox Slice\n\n"
            f"token={SYNTH_SECRET_KEY}\n"
        ),
        projects=["sandbox"],
    )
    record_feedback(
        settings,
        target_id="mem-ws4-creds",
        slice_id="sandbox-slice",
        outcome="pin",
        evidence="user pinned sandbox slice",
        actor="user",
        session_id="sess-pin-slice",
    )

    global_res = generate_global_memory_index(settings, write=True)
    scoped_res = generate_scoped_briefing(settings, "sandbox", write=True)

    for payload in (global_res, scoped_res):
        text = payload["content"]
        assert SYNTH_SECRET_KEY not in text
        assert SYNTH_SECRET_PASS not in text
        assert "[REDACTED_SECRET]" in text

    # Pinned slice with validated_episodes == 0 used its masked slice body
    assert "token=[REDACTED_SECRET]" in global_res["content"]

    vault_report = inspect_vault(settings.memory_root)
    assert vault_report["error_count"] == 0, vault_report["issues"]


def test_briefing_excludes_contradicted_superseded_and_inactive_slices(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_v2_note(
        settings.memory_root,
        "Notes/Contradicted-Note.md",
        memory_id="mem-ws4-contra",
        title="Contradicted Note",
        body="Old claim later contradicted by tests.",
        projects=["delta"],
    )
    _write_v2_note(
        settings.memory_root,
        "Notes/Superseded-Note.md",
        memory_id="mem-ws4-super",
        title="Superseded Note",
        body="Old claim superseded by a newer note.",
        projects=["delta"],
    )
    # A superseded event now needs a successor that exists in the vault.
    _write_v2_note(
        settings.memory_root,
        "Notes/Replacement-Note.md",
        memory_id="mem-ws4-replacement",
        title="Replacement Note",
        body="Newer claim that replaces the superseded note.",
        projects=["delta"],
    )
    _write_v2_note(
        settings.memory_root,
        "Notes/Mixed-Slices.md",
        memory_id="mem-ws4-slices",
        title="Mixed Slices Note",
        body=(
            "Overview line for mixed slices.\n\n"
            "## Retired Slice\n"
            "%% slice: id=mem-ws4-slices#retired-slice kind=fact status=superseded %%\n"
            "Retired slice text should never promote.\n\n"
            "## Bad Slice\n\n"
            "Contradicted slice text should never promote.\n"
        ),
        projects=["delta"],
    )

    # Even with validated_episodes > 0, contradicted/superseded doc rollups are excluded
    record_feedback(
        settings,
        target_id="mem-ws4-contra",
        outcome="validated",
        evidence="ci/old-pass.log",
        session_id="s1",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-contra",
        outcome="contradicted",
        evidence="ci/new-fail.log",
        session_id="s2",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-super",
        outcome="validated",
        evidence="ci/old-pass.log",
        session_id="s1",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-super",
        outcome="superseded",
        superseded_by="mem-ws4-replacement",
        evidence="docs/changelog.md:3",
        session_id="s2",
    )
    # Inactive slice validated, contradicted slice validated+contradicted
    record_feedback(
        settings,
        target_id="mem-ws4-slices",
        slice_id="retired-slice",
        outcome="validated",
        evidence="ci/check.log",
        session_id="s1",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-slices",
        slice_id="bad-slice",
        outcome="validated",
        evidence="ci/check.log",
        session_id="s1",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-slices",
        slice_id="bad-slice",
        outcome="contradicted",
        evidence="ci/fail.log",
        session_id="s2",
    )

    global_res = generate_global_memory_index(settings, write=True)
    assert "Contradicted Note" not in global_res["content"]
    assert "Superseded Note" not in global_res["content"]
    assert "Mixed Slices Note" not in global_res["content"]
    assert global_res["entry_count"] == 0

    scoped_res = generate_scoped_briefing(settings, "delta", write=True)
    assert "Contradicted Note" not in scoped_res["content"]
    assert "Superseded Note" not in scoped_res["content"]
    assert "Mixed Slices Note" in scoped_res["content"]


def test_read_briefing_global_alias_disk_caps_and_scope_collision_guard(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    # Missing parent directory creation on generate_global_memory_index
    fresh_settings = Settings(
        memory_root=tmp_path / "not-created-yet",
        graph_path=settings.graph_path,
        state_dir=settings.state_dir,
        embedding_provider="hashed",
        artifact_db=settings.artifact_db,
        artifact_objects_dir=settings.artifact_objects_dir,
        artifact_backup_dir=settings.artifact_backup_dir,
    )
    created = generate_global_memory_index(fresh_settings, write=True)
    assert Path(created["path"]).is_file()

    # Oversized MEMORY.md and scoped file on disk must be capped on read_briefing
    oversized_global = "\n".join(f"Line {i:03d} " + ("x" * 120) for i in range(400))
    (settings.memory_root / "MEMORY.md").write_text(oversized_global, encoding="utf-8")
    read_global = read_briefing(settings, "global")
    assert read_global["scope"] == "global"
    assert Path(read_global["path"]).name == "MEMORY.md"
    assert read_global["lines"] <= MAX_GLOBAL_LINES
    assert read_global["bytes"] <= MAX_GLOBAL_BYTES

    oversized_scoped = "\n".join(f"Scoped {i:03d} " + ("y" * 120) for i in range(300))
    scoped_path = settings.memory_root / "Briefings" / "ops.md"
    scoped_path.parent.mkdir(parents=True, exist_ok=True)
    scoped_path.write_text(oversized_scoped, encoding="utf-8")
    read_scoped = read_briefing(settings, "ops")
    assert read_scoped["lines"] <= MAX_SCOPED_LINES
    assert read_scoped["bytes"] <= MAX_SCOPED_BYTES

    # Non-ASCII / punctuation scopes never silently collide onto "section"
    slug_a = scope_slug("!!!")
    slug_b = scope_slug("???")
    assert slug_a.startswith("section-")
    assert slug_b.startswith("section-")
    assert slug_a != slug_b
    assert scope_slug("section") == "section"


def test_dream_run_id_validation_rejects_traversal(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    for bad_id in (
        "../outside",
        "dream-20261211T000000Z/../../etc",
        "dream-20261211T000000Z\\escape",
        "not-a-dream-id",
        "",
    ):
        with pytest.raises(ValueError):
            rollback_dream(settings, bad_id)


def test_dream_non_overwriting_demotion_and_substantive_protection(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    # 1. Pre-existing file in Archive/Demoted/Notes/Empty.md must NOT be overwritten
    existing_archived = _write_v2_note(
        settings.memory_root,
        "Archive/Demoted/Notes/Empty.md",
        memory_id="mem-ws4-empty-prior",
        title="Prior Archived Empty Meeting",
        body="PRE_EXISTING_ARCHIVED_CONTENT",
    )
    existing_archived_text = existing_archived.read_text(encoding="utf-8")

    # 2. Short unvalidated placeholder note -> should be demoted without overwriting
    _write_v2_note(
        settings.memory_root,
        "Notes/Empty.md",
        memory_id="mem-ws4-empty",
        title="Empty Meeting",
        body="No transcript or durable memory was available for this meeting.",
    )
    # 3. Substantive (>300 chars) note mentioning "no durable memory" -> MUST NOT be demoted
    substantive_body = (
        "Architecture design note explaining how automated dream hygiene marks empty "
        "pending meetings as no durable memory in SQLite without creating placeholder "
        "Markdown files. " * 4
    )
    assert len(substantive_body) > 300
    substantive_note = _write_v2_note(
        settings.memory_root,
        "Notes/Hygiene-Design.md",
        memory_id="mem-ws4-substantive",
        title="Hygiene Design",
        body=substantive_body,
    )
    # 4. Short validated note mentioning "no durable memory" -> MUST NOT be demoted
    protected_note = _write_v2_note(
        settings.memory_root,
        "Notes/Protected-Short.md",
        memory_id="mem-ws4-protected",
        title="Protected Short",
        body="Rule: mark empty meetings no durable memory.",
    )
    record_feedback(
        settings,
        target_id="mem-ws4-protected",
        outcome="validated",
        evidence="ci/hygiene-test.log",
        session_id="sess-prot",
    )

    report = run_dream(
        settings,
        dry_run=False,
        apply_demotions=True,
        scopes=["alpha", "Alpha"],
    )
    assert report.ok is True, report.errors
    assert report.stage3_demoted_files == ["Notes/Empty.md"]
    assert substantive_note.is_file()
    assert protected_note.is_file()
    # Scopes deduplicated
    assert len(report.stage4_briefings_written) == 1
    # Original Archive/Demoted file preserved, new one suffixed with -{run_id}
    assert existing_archived.read_text(encoding="utf-8") == existing_archived_text
    suffixed = (
        settings.memory_root
        / "Archive"
        / "Demoted"
        / "Notes"
        / f"Empty-{report.run_id}.md"
    )
    assert suffixed.is_file()


def test_dream_records_inspect_vault_errors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    broken = settings.memory_root / "Notes" / "Broken.md"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_text("# Missing Frontmatter\n\nNo YAML header here.\n", encoding="utf-8")

    report = run_dream(settings, dry_run=True)

    assert report.ok is False
    assert any("vault-check:Notes/Broken.md:frontmatter" in err for err in report.errors)


def test_dream_dry_run_artifact_count_and_recording_child_protection(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_v2_note(
        settings.memory_root,
        "Notes/Starter.md",
        memory_id="mem-ws4-starter",
        title="Starter",
        body="Starter note body for dream check.",
    )
    _ingest_events(
        settings,
        "batch-ws4-meetings",
        [
            # Truly empty meeting (should be counted in dry_run and marked on apply)
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "meeting",
                "operation": "upsert",
                "external_id": "mtg-truly-empty",
                "payload": {
                    "title": "Empty Meeting",
                    "occurred_at": "2026-11-01T09:00:00Z",
                    "text": "",
                },
            },
            # Meeting with a recording child (no text yet -> MUST NOT be marked no-durable-memory!)
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "meeting",
                "operation": "upsert",
                "external_id": "mtg-has-recording",
                "payload": {
                    "title": "Recorded Review",
                    "occurred_at": "2026-11-01T09:30:00Z",
                    "text": "",
                },
            },
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "recording",
                "operation": "upsert",
                "external_id": "rec-001",
                "parent": {"entity": "meeting", "external_id": "mtg-has-recording"},
                "payload": {
                    "title": "Video Recording",
                    "occurred_at": "2026-11-01T09:30:00Z",
                    "text": "",
                },
            },
        ],
    )

    dry_report = run_dream(settings, dry_run=True)
    assert dry_report.stage2_empty_artifacts_marked == 1
    # Dry run must not mutate distillation state
    assert len(list_pending_distillations(settings, limit=50)) == 2

    applied = run_dream(settings, dry_run=False)
    assert applied.ok is True
    assert applied.stage2_empty_artifacts_marked == 1
    remaining = list_pending_distillations(settings, limit=50)
    assert len(remaining) == 1
    assert remaining[0].title == "Recorded Review"


def test_dream_mid_run_exception_auto_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    original_memory_md = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-briefing-global\n"
        "title: Memory Index\n"
        "type: memory\n"
        "record_type: summary\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-10-01\n"
        "updated: 2026-10-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: manual:init\n"
        "    verified: 2026-10-01\n"
        "---\n\n"
        "# Memory Index\n\n"
        "Original preserved memory index.\n"
    )
    (settings.memory_root / "MEMORY.md").write_text(original_memory_md, encoding="utf-8")
    _write_v2_note(
        settings.memory_root,
        "Notes/Alpha.md",
        memory_id="mem-ws4-alpha",
        title="Alpha Note",
        body="Alpha details.",
        projects=["alpha"],
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated mid-run failure")

    monkeypatch.setattr("ai_memory_mcp.dream.generate_scoped_briefing", _boom)

    report = run_dream(settings, dry_run=False, scopes=["alpha"])

    assert report.ok is False
    assert any("simulated mid-run failure" in err for err in report.errors)
    # MEMORY.md was modified before the failure and MUST have been auto-rolled back!
    assert (settings.memory_root / "MEMORY.md").read_text(encoding="utf-8") == original_memory_md


def test_dream_stage1_turn_counting_and_harness_memory_hygiene(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_v2_note(
        settings.memory_root,
        "Notes/Base.md",
        memory_id="mem-ws4-base",
        title="Base",
        body="Base note.",
    )
    transcript_dir = tmp_path / "sessions"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    (transcript_dir / "s1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"role": "user", "content": "Check staging ports"}),
                json.dumps({"role": "assistant", "content": "Port 5439 is active"}),
                json.dumps({"role": "system", "content": "ignored system turn"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    harness_dir = tmp_path / "harness-memory"
    harness_dir.mkdir(parents=True, exist_ok=True)
    (harness_dir / "MEMORY.md").write_text("# Harness Memory\n", encoding="utf-8")

    report = run_dream(
        settings,
        dry_run=False,
        transcript_dirs=[transcript_dir],
        harness_memory_paths=[harness_dir],
    )
    assert report.ok is True
    assert report.stage1_transcripts_scanned == 1
    assert report.stage1_substantive_turns == 2
    assert report.stage2_harness_memory_files == 1
    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        assert int(conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]) == 0


def test_mcp_memory_artifact_read_accepts_artifact_uri_end_to_end(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _ingest_events(
        settings,
        "batch-ws4-mcp-read",
        [
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "conversation",
                "operation": "upsert",
                "external_id": "conv-ws4-01",
                "payload": {
                    "title": "Deployment Channel",
                    "occurred_at": "2026-11-01T10:00:00Z",
                    "text": "",
                },
            },
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "msg-ws4-01",
                "parent": {"entity": "conversation", "external_id": "conv-ws4-01"},
                "payload": {
                    "author": {"name": "Sam Taylor"},
                    "occurred_at": "2026-11-01T10:01:00Z",
                    "text": "Canary rollout uses port 8443.",
                    "content_format": "plain",
                },
            },
        ],
    )
    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        row = conn.execute(
            "SELECT entity, artifact_id FROM artifacts WHERE external_id = 'msg-ws4-01'"
        ).fetchone()
    assert row is not None
    uri = f"artifact://{row['entity']}/{row['artifact_id']}"

    server = create_server(settings)
    tool_fn = server._tool_manager._tools["memory_artifact_read"].fn
    response = tool_fn(artifact_uri=uri)

    assert response.focus == uri
    assert any("port 8443" in item.text for item in response.records)
