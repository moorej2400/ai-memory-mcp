"""Regression tests for dream apply safety, briefing restriction, and promotion."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import dream as dream_module
from ai_memory_mcp.artifacts.distillation import list_pending_distillations
from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from ai_memory_mcp.artifacts.schema import connect_artifact_db, migrate_artifact_db
from ai_memory_mcp.briefing import (
    generate_global_memory_index,
    generate_scoped_briefing,
    is_restricted_path,
    read_briefing,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import main as dream_main
from ai_memory_mcp.dream import rollback_dream, run_dream
from ai_memory_mcp.feedback import record_feedback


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
    projects: list[str] | None = None,
) -> Path:
    target = vault / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    projects_yaml = ""
    if projects:
        items = "\n".join(f"  - {item}" for item in projects)
        projects_yaml = f"related_projects:\n{items}\n"
    target.write_text(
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
        "    reference: task:review-fixes\n"
        "    verified: 2026-10-01\n"
        "---\n\n"
        f"# {title}\n\n"
        f"{body}\n",
        encoding="utf-8",
    )
    return target


def _ingest_empty_meeting(settings: Settings) -> None:
    events = [
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "meeting",
            "operation": "upsert",
            "external_id": "mtg-empty-review",
            "payload": {
                "title": "Empty Review Meeting",
                "occurred_at": "2026-11-01T09:00:00Z",
                "text": "",
            },
        }
    ]
    header = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "batch-review-fixes",
        "source": "chat-app",
        "source_instance": "workspace-review",
        "observed_at": "2026-11-01T10:00:00Z",
        "event_count": len(events),
    }
    lines = [json.dumps(header), *(json.dumps(ev) for ev in events)]
    batch = read_artifact_batch(io.BytesIO(("\n".join(lines) + "\n").encode("utf-8")))
    ingest_artifact_batch(settings, batch)


def _distillation_status(settings: Settings) -> str:
    with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
        row = conn.execute(
            """
            SELECT d.status FROM distillation_state AS d
            JOIN artifacts AS a USING(artifact_id)
            WHERE a.external_id = 'mtg-empty-review'
            """
        ).fetchone()
    return str(row["status"])


_ORIGINAL_MEMORY_MD = (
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


def _seed_vault(settings: Settings) -> Path:
    memory_md = settings.memory_root / "MEMORY.md"
    memory_md.write_text(_ORIGINAL_MEMORY_MD, encoding="utf-8")
    _write_note(
        settings.memory_root,
        "Notes/Alpha.md",
        memory_id="mem-review-alpha",
        title="Alpha Note",
        body="Alpha details.",
        projects=["alpha"],
    )
    return memory_md


# --- Finding 1: dream --apply safety -------------------------------------


def test_apply_refuses_invalid_staged_output_before_vault_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    memory_md = _seed_vault(settings)
    _ingest_empty_meeting(settings)
    real = dream_module.generate_global_memory_index

    def _broken(*args, **kwargs):
        result = real(*args, **kwargs)
        result["content"] = "# No frontmatter at all\n"
        return result

    monkeypatch.setattr(dream_module, "generate_global_memory_index", _broken)
    sync_calls: list[int] = []
    monkeypatch.setattr(
        dream_module.MemoryService, "sync", lambda self: sync_calls.append(1)
    )

    report = run_dream(settings, dry_run=False, scopes=["alpha"])

    assert report.ok is False
    assert report.stage5_applied is False
    assert any(err.startswith("staged:MEMORY.md") for err in report.errors)
    # Nothing in the vault changed, nothing synced, and SQLite marks did not run.
    assert memory_md.read_text(encoding="utf-8") == _ORIGINAL_MEMORY_MD
    assert not (settings.memory_root / "Briefings").exists()
    assert sync_calls == []
    assert _distillation_status(settings) == "pending"
    # The staged copy and the diff exist for review.
    staging = Path(str(report.stage5_staging_dir))
    assert (staging / "MEMORY.md").read_text(encoding="utf-8").startswith("# No frontmatter")
    assert "b/MEMORY.md" in Path(str(report.stage5_diff_path)).read_text(encoding="utf-8")


def test_apply_aborts_when_target_changes_after_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    memory_md = _seed_vault(settings)
    _ingest_empty_meeting(settings)
    user_edit = _ORIGINAL_MEMORY_MD + "\nUser edit made while dream ran.\n"
    real_inspect = dream_module.inspect_vault

    def _inspect_and_user_edits(root: Path):
        memory_md.write_text(user_edit, encoding="utf-8")
        return real_inspect(root)

    monkeypatch.setattr(dream_module, "inspect_vault", _inspect_and_user_edits)

    report = run_dream(settings, dry_run=False, scopes=["alpha"])

    assert report.ok is False
    assert report.stage5_applied is False
    assert any("MEMORY.md" in item for item in report.stage5_conflicts)
    assert memory_md.read_text(encoding="utf-8") == user_edit
    # No other target was written either.
    assert not (settings.memory_root / "Briefings" / "alpha.md").exists()
    assert _distillation_status(settings) == "pending"


def test_apply_conflict_mid_apply_rolls_back_without_clobbering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    memory_md = _seed_vault(settings)
    briefing = settings.memory_root / "Briefings" / "alpha.md"
    _ingest_empty_meeting(settings)
    real_write = dream_module._atomic_write_bytes
    user_briefing = "user-authored briefing text\n"

    def _write_then_user_edits(target: Path, data: bytes, run_id: str) -> None:
        real_write(target, data, run_id)
        if target.name == "MEMORY.md":
            briefing.parent.mkdir(parents=True, exist_ok=True)
            briefing.write_text(user_briefing, encoding="utf-8")

    monkeypatch.setattr(dream_module, "_atomic_write_bytes", _write_then_user_edits)

    report = run_dream(settings, dry_run=False, scopes=["alpha"])

    assert report.ok is False
    assert report.stage5_applied is False
    assert any("Briefings/alpha.md" in item for item in report.stage5_conflicts)
    # The applied MEMORY.md write was rolled back; the user file was not touched.
    assert memory_md.read_text(encoding="utf-8") == _ORIGINAL_MEMORY_MD
    assert briefing.read_text(encoding="utf-8") == user_briefing
    assert _distillation_status(settings) == "pending"


def test_rollback_never_overwrites_later_user_edits(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    memory_md = _seed_vault(settings)
    placeholder = _write_note(
        settings.memory_root,
        "Notes/Empty-Meeting.md",
        memory_id="mem-review-empty",
        title="Empty Meeting",
        body="No transcript or durable memory was available for this meeting.",
    )
    placeholder_text = placeholder.read_text(encoding="utf-8")

    report = run_dream(
        settings, dry_run=False, apply_demotions=True, scopes=["alpha", "beta"]
    )
    assert report.ok is True, report.errors
    assert report.stage5_applied is True
    manifest = json.loads(
        (settings.state_dir / "dream-runs" / report.run_id / "rollback-manifest.json")
        .read_text(encoding="utf-8")
    )
    assert all("dream_sha256" in item for item in manifest if "original" in item)

    # The user edits MEMORY.md and one generated briefing after the run.
    user_memory = memory_md.read_text(encoding="utf-8") + "\nUser addition.\n"
    memory_md.write_text(user_memory, encoding="utf-8")
    beta = settings.memory_root / "Briefings" / "beta.md"
    user_beta = beta.read_text(encoding="utf-8") + "\nUser note on beta.\n"
    beta.write_text(user_beta, encoding="utf-8")

    rb = rollback_dream(settings, report.run_id)

    assert rb["ok"] is False
    assert any(c.startswith("MEMORY.md") for c in rb["conflicts"])
    assert any(c.startswith("Briefings/beta.md") for c in rb["conflicts"])
    assert memory_md.read_text(encoding="utf-8") == user_memory
    assert beta.read_text(encoding="utf-8") == user_beta
    # Unedited outputs were still undone, and nothing was deleted.
    assert not (settings.memory_root / "Briefings" / "alpha.md").exists()
    assert (
        settings.state_dir
        / "dream-runs"
        / report.run_id
        / "rolled-back"
        / "Briefings"
        / "alpha.md"
    ).is_file()
    assert placeholder.read_text(encoding="utf-8") == placeholder_text

    # A second rollback is idempotent: restored entries are skipped.
    again = rollback_dream(settings, report.run_id)
    assert again["restored_files"] == 0
    assert memory_md.read_text(encoding="utf-8") == user_memory


def test_rollback_does_not_overwrite_recreated_demoted_path(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _seed_vault(settings)
    placeholder = _write_note(
        settings.memory_root,
        "Notes/Empty-Meeting.md",
        memory_id="mem-review-empty",
        title="Empty Meeting",
        body="No transcript or durable memory was available for this meeting.",
    )
    report = run_dream(settings, dry_run=False, apply_demotions=True)
    assert report.stage3_demoted_files == ["Notes/Empty-Meeting.md"]
    assert not placeholder.exists()

    placeholder.write_text("new user content\n", encoding="utf-8")
    rb = rollback_dream(settings, report.run_id)

    assert any(c.startswith("Notes/Empty-Meeting.md") for c in rb["conflicts"])
    assert placeholder.read_text(encoding="utf-8") == "new user content\n"
    assert (settings.memory_root / "Archive" / "Demoted" / "Notes" / "Empty-Meeting.md").is_file()


def test_stage2_marks_commit_after_apply_and_rollback_undoes_them(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _seed_vault(settings)
    _ingest_empty_meeting(settings)

    dry = run_dream(settings, dry_run=True)
    assert dry.stage2_empty_artifacts_marked == 1
    assert _distillation_status(settings) == "pending"

    report = run_dream(settings, dry_run=False)
    assert report.ok is True, report.errors
    assert report.stage2_empty_artifacts_marked == 1
    assert _distillation_status(settings) == "no-durable-memory"

    rb = rollback_dream(settings, report.run_id)
    assert rb["ok"] is True, rb
    assert _distillation_status(settings) == "pending"
    assert len(list_pending_distillations(settings, limit=10)) == 1


def test_max_usd_option_is_removed(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    with pytest.raises(TypeError):
        run_dream(settings, dry_run=True, max_usd=1.0)  # type: ignore[call-arg]
    with pytest.raises(SystemExit):
        dream_main(["run", "--max-usd", "1.0"])


# --- Finding 2: Restricted paths never feed briefings ----------------------


def test_is_restricted_path_matches_any_segment() -> None:
    assert is_restricted_path("Projects/Restricted/x.md")
    assert is_restricted_path("references/restricted/y.md")
    assert is_restricted_path("RESTRICTED/z.md")
    assert not is_restricted_path("Projects/Unrestricted/x.md")
    assert not is_restricted_path("Notes/restricted-notes.md")


def test_restricted_notes_never_appear_in_briefings_or_dream(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    secret_paths = {
        "Projects/Restricted/x.md": "mem-review-restricted-x",
        "references/restricted/y.md": "mem-review-restricted-y",
    }
    for rel, mid in secret_paths.items():
        _write_note(
            settings.memory_root,
            rel,
            memory_id=mid,
            title=f"Hidden {mid}",
            body="RESTRICTED_SENTINEL_VALUE",
            projects=["alpha"],
        )
        record_feedback(
            settings, target_id=mid, outcome="pin", evidence="pinned", actor="user"
        )
    _write_note(
        settings.memory_root,
        "Projects/Restricted/placeholder.md",
        memory_id="mem-review-restricted-ph",
        title="Restricted Placeholder",
        body="No transcript or durable memory was available for this meeting.",
    )
    _write_note(
        settings.memory_root,
        "Notes/Visible.md",
        memory_id="mem-review-visible",
        title="Visible Note",
        body="Visible alpha detail.",
        projects=["alpha"],
    )

    global_res = generate_global_memory_index(settings, write=False)
    scoped_res = generate_scoped_briefing(settings, "alpha", write=False)
    dynamic = read_briefing(settings, "alpha")
    for content in (global_res["content"], scoped_res["content"], dynamic["content"]):
        assert "RESTRICTED_SENTINEL_VALUE" not in content
        assert "Hidden" not in content
        assert "estricted/" not in content
    assert "Visible Note" in scoped_res["content"]

    report = run_dream(settings, dry_run=False, apply_demotions=True, scopes=["alpha"])
    assert report.ok is True, report.errors
    assert report.stage0_placeholder_candidates == []
    assert (settings.memory_root / "Projects/Restricted/placeholder.md").is_file()
    written = (settings.memory_root / "Briefings" / "alpha.md").read_text(encoding="utf-8")
    assert "Hidden" not in written
    assert "Visible Note" in written


# --- Finding 3: promotion needs repeated validation ------------------------


def _promotion_note(settings: Settings, mid: str) -> None:
    _write_note(
        settings.memory_root,
        f"Notes/{mid}.md",
        memory_id=mid,
        title=f"Title {mid}",
        body="Promotion candidate detail.",
    )


def test_single_validation_does_not_promote(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _promotion_note(settings, "mem-promo-once")
    _promotion_note(settings, "mem-promo-same-session")
    _promotion_note(settings, "mem-promo-same-day")
    record_feedback(
        settings, target_id="mem-promo-once", outcome="validated",
        evidence="ci/one.log", session_id="sess-a",
    )
    base = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
    for offset in (0, 30):
        record_feedback(
            settings, target_id="mem-promo-same-session", outcome="validated",
            evidence="ci/two.log", session_id="sess-b",
            now=base + timedelta(days=offset),
        )
        record_feedback(
            settings, target_id="mem-promo-same-day", outcome="validated",
            evidence="ci/three.log", now=base + timedelta(minutes=offset),
        )

    result = generate_global_memory_index(settings, write=False)
    assert result["entry_count"] == 0
    assert "Title mem-promo" not in result["content"]


def test_two_distinct_episode_validations_promote(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _promotion_note(settings, "mem-promo-sessions")
    _promotion_note(settings, "mem-promo-days")
    base = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
    # Distinct sessions count as two episodes only at least 24 hours apart.
    for offset, session in enumerate(("sess-1", "sess-2")):
        record_feedback(
            settings, target_id="mem-promo-sessions", outcome="validated",
            evidence="ci/sessions.log", session_id=session,
            now=base + timedelta(days=offset),
        )
    for offset in (0, 1):
        record_feedback(
            settings, target_id="mem-promo-days", outcome="validated",
            evidence="ci/days.log", now=base + timedelta(days=offset),
        )

    result = generate_global_memory_index(settings, write=False)
    assert result["entry_count"] == 2
    assert "[validated:2] [[Title mem-promo-sessions]]" in result["content"]
    assert "[validated:2] [[Title mem-promo-days]]" in result["content"]
