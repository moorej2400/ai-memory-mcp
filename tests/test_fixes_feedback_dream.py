"""Tests for feedback, briefing, dream, and CLI fixes (Items 1, 8, 10, 11)."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import feedback as feedback_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import (
    generate_global_memory_index,
    generate_scoped_briefing,
)
from ai_memory_mcp.cli import pin_main
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import rollback_dream, run_dream
from ai_memory_mcp.feedback import (
    EVIDENCE_REQUIRED_OUTCOMES,
    VALID_OUTCOMES,
    FeedbackRollup,
    contradiction_reason,
    feedback_db_path,
    feedback_jsonl_path,
    is_contradiction_active,
    load_feedback_rollups,
    note_body_hash,
    record_feedback,
    resolve_feedback_rollup,
)
from ai_memory_mcp.index import build_index
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import parse_markdown_slices, remember_slice
from ai_memory_mcp.text import parse_document


def _make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=state,
        graph_path=state / "graph.json",
        embedding_provider="hashed",
        reranker="none",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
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
    status: str = "active",
    projects: list[str] | None = None,
) -> Path:
    target = vault / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "domain: work",
        f"status: {status}",
        "created: 2026-01-01",
        "updated: 2026-01-02",
    ]
    if projects:
        lines.append("related_projects:")
        lines.extend(f"  - {p}" for p in projects)
    lines.extend(
        [
            "provenance:",
            "  - source: manual",
            "    reference: task:fix-test",
            "    verified: 2026-01-02",
            "---",
            "",
            f"# {title}",
            "",
            body.strip(),
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Item 1 & Item 10 (feedback.py): remove superseded outcome, ranking boosts,
# export helpers, store reason, fix _SELF_CITATION_RE
# ---------------------------------------------------------------------------


def test_feedback_drops_superseded_and_ranking_boost_code(tmp_path: Path) -> None:
    assert "superseded" not in VALID_OUTCOMES
    assert "superseded" not in EVIDENCE_REQUIRED_OUTCOMES
    assert not hasattr(feedback_module, "compute_feedback_adjustment")
    assert not hasattr(feedback_module, "FEEDBACK_SUPERSEDED_PENALTY")
    assert not hasattr(feedback_module, "FEEDBACK_CONTRADICTED_PENALTY")
    assert not hasattr(feedback_module, "FEEDBACK_MAX_POSITIVE_BOOST")
    assert not hasattr(feedback_module, "RELEVANCE_GATE_MIN")

    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alpha.md",
        memory_id="mem-alpha",
        title="Alpha",
        body="## Fact\nAlpha port is 5432.",
    )
    with pytest.raises(ValueError, match="Unsupported outcome"):
        record_feedback(
            settings,
            target_id="mem-alpha",
            outcome="superseded",
            evidence="docs/changelog.md:1",
        )
    with pytest.raises(TypeError):
        record_feedback(  # type: ignore[call-arg]
            settings,
            target_id="mem-alpha",
            outcome="validated",
            evidence="docs/changelog.md:1",
            superseded_by="mem-beta",
        )


def test_feedback_contradiction_helpers_and_resolve_rollup() -> None:
    rollup = FeedbackRollup(
        target_id="mem-alpha",
        slice_id="mem-alpha#port",
        status="contradicted",
        validated_episodes=0,
        used_episodes=0,
        contradicted_count=1,
        pinned=False,
        superseded_by=None,
        last_content_hash="body-sha256:aaa",
        last_contradicted_hash="body-sha256:aaa",
        last_updated="2026-05-01T00:00:00+00:00",
    )
    assert is_contradiction_active(None, "body-sha256:aaa") is False
    assert is_contradiction_active(rollup, "body-sha256:aaa") is True
    assert is_contradiction_active(rollup, None) is True
    assert is_contradiction_active(rollup, "body-sha256:bbb") is False
    assert contradiction_reason(rollup, "body-sha256:aaa") == "contradicted by external evidence"
    assert contradiction_reason(rollup, "body-sha256:bbb") is None

    # Legacy non-body-sha256 hash compared against body-sha256 stays active (cannot prove edit)
    legacy = FeedbackRollup(
        target_id="mem-legacy",
        slice_id="",
        status="contradicted",
        validated_episodes=0,
        used_episodes=0,
        contradicted_count=1,
        pinned=False,
        superseded_by=None,
        last_content_hash="raw-digest-123",
        last_contradicted_hash="raw-digest-123",
        last_updated="2026-05-01T00:00:00+00:00",
    )
    assert is_contradiction_active(legacy, "body-sha256:new") is True
    assert is_contradiction_active(legacy, "raw-digest-456") is False

    # resolve_feedback_rollup supports exact, bare, #slug, mem#slug, and doc fallback
    doc_rollup = FeedbackRollup(
        target_id="mem-alpha",
        slice_id="",
        status="confirmed",
        validated_episodes=1,
        used_episodes=0,
        contradicted_count=0,
        pinned=False,
        superseded_by=None,
        last_content_hash=None,
        last_contradicted_hash=None,
        last_updated="2026-05-01T00:00:00+00:00",
    )
    rollups = {
        ("mem-alpha", ""): doc_rollup,
        ("mem-alpha", "mem-alpha#port"): rollup,
    }
    assert resolve_feedback_rollup(rollups, "mem-alpha", "mem-alpha#port") == rollup
    assert resolve_feedback_rollup(rollups, "mem-alpha", "port") == rollup
    assert resolve_feedback_rollup(rollups, "mem-alpha", "#port") == rollup
    assert resolve_feedback_rollup(rollups, "mem-alpha", "missing") == doc_rollup
    assert resolve_feedback_rollup(rollups, "mem-alpha", None) == doc_rollup
    assert resolve_feedback_rollup(rollups, "mem-missing", "port") is None


def test_feedback_stores_reason_and_migrates_existing_db(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Config.md",
        memory_id="mem-cfg",
        title="Config",
        body="## Timeout\nTimeout is 30s.",
    )
    # Create an older feedback DB without the `reason` column to verify migration.
    db_path = feedback_db_path(settings)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE feedback_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                utc_day TEXT NOT NULL,
                session_id TEXT,
                target_id TEXT NOT NULL,
                slice_id TEXT NOT NULL DEFAULT '',
                content_hash TEXT,
                outcome TEXT NOT NULL,
                evidence TEXT,
                superseded_by TEXT,
                actor TEXT NOT NULL DEFAULT 'agent',
                episode_key TEXT NOT NULL
            );
            CREATE TABLE feedback_rollups (
                target_id TEXT NOT NULL,
                slice_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                validated_episodes INTEGER NOT NULL DEFAULT 0,
                used_episodes INTEGER NOT NULL DEFAULT 0,
                contradicted_count INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                superseded_by TEXT,
                last_content_hash TEXT,
                last_contradicted_hash TEXT,
                last_updated TEXT NOT NULL,
                PRIMARY KEY (target_id, slice_id)
            );
            """
        )
        conn.commit()

    record_feedback(
        settings,
        target_id="mem-cfg",
        slice_id="timeout",
        outcome="contradicted",
        evidence="src/http.py:88",
        reason="Timeout is actually 5s in production",
        session_id="s1",
    )
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT reason, slice_id, evidence FROM feedback_events ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
    assert row["reason"] == "Timeout is actually 5s in production"
    assert row["slice_id"] == "mem-cfg#timeout"
    assert row["evidence"] == "src/http.py:88"

    entry = json.loads(
        feedback_jsonl_path(settings).read_text(encoding="utf-8").strip().splitlines()[-1]
    )
    assert entry["reason"] == "Timeout is actually 5s in production"
    assert entry["slice_id"] == "mem-cfg#timeout"


def test_self_citation_allows_code_paths_and_urls_but_rejects_memory_refs(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Cache.md",
        memory_id="mem-cache-doc",
        title="Cache",
        body="## TTL\nTTL is 60s.",
    )
    for valid_ev in (
        "src/mem-cache/config.py:12",
        "pkg/mem-store/client.py",
        "https://example.com/mem-test/issues/4",
        "https://github.com/org/mem-store/issues/42",
        "tests/test_mem-01.py:7",
    ):
        rollup = record_feedback(
            settings,
            target_id="mem-cache-doc",
            outcome="validated",
            evidence=valid_ev,
            session_id=f"s-{valid_ev}",
        )
        assert rollup.status == "confirmed"

    for bad_ev in (
        "memory://mem-cache-doc",
        "per MEMORY://mem-99",
        "See [[Other Note]] for confirmation",
        "confirmed by mem-cache-doc yesterday",
        "mem-1234",
    ):
        with pytest.raises(ValueError, match="self-citation"):
            record_feedback(
                settings,
                target_id="mem-cache-doc",
                outcome="validated",
                evidence=bad_ev,
                session_id="s-bad",
            )


# ---------------------------------------------------------------------------
# Item 11: Feedback mix-ups across feedback.py, briefing.py, dream.py, cli.py
# ---------------------------------------------------------------------------


def test_lookup_content_hash_reads_disk_before_stale_sqlite_index(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Fresh.md",
        memory_id="mem-fresh",
        title="Fresh",
        body="## Port\nPort is 5432.",
    )
    build_index(settings, force=True)

    # Contradict v1
    r_contra = record_feedback(
        settings,
        target_id="mem-fresh",
        outcome="contradicted",
        evidence="infra/db.env:1",
        session_id="s1",
    )
    assert r_contra.status == "contradicted"

    # Fix note on disk WITHOUT running sync yet
    _write_note(
        settings.memory_root,
        "Notes/Fresh.md",
        memory_id="mem-fresh",
        title="Fresh",
        body="## Port\nPort is 5433 (fixed before sync).",
    )
    expected_new_hash = note_body_hash(
        "# Fresh\n\n## Port\nPort is 5433 (fixed before sync)."
    )

    r_val = record_feedback(
        settings,
        target_id="mem-fresh",
        outcome="validated",
        evidence="infra/db.env:1",
        session_id="s2",
    )
    assert r_val.last_content_hash == expected_new_hash
    assert r_val.status == "confirmed"


def test_rewrite_resets_validated_episodes_and_blocks_unverified_promotion(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Mutable.md",
        memory_id="mem-mut",
        title="Mutable",
        body="## Fact\nClaim version 1.",
    )
    build_index(settings, force=True)
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)
    record_feedback(
        settings,
        target_id="mem-mut",
        outcome="validated",
        evidence="ci/1.log",
        session_id="s1",
        now=t0,
    )
    record_feedback(
        settings,
        target_id="mem-mut",
        outcome="validated",
        evidence="ci/2.log",
        session_id="s2",
        now=t0 + timedelta(days=2),
    )
    assert "Mutable" in generate_global_memory_index(settings, write=False)["content"]

    # Contradict v1 then rewrite note to completely unverified v2
    record_feedback(
        settings,
        target_id="mem-mut",
        outcome="contradicted",
        evidence="ci/3.log",
        session_id="s3",
        now=t0 + timedelta(days=3),
    )
    _write_note(
        settings.memory_root,
        "Notes/Mutable.md",
        memory_id="mem-mut",
        title="Mutable",
        body="## Fact\nCompletely different unverified claim version 2.",
    )
    build_index(settings, force=True)

    # Even without any new feedback event, briefing must NOT promote unverified v2
    assert "Mutable" not in generate_global_memory_index(settings, write=False)["content"]

    # A single 'used' event on v2 must NOT resurrect status='confirmed' or v1 validations
    r_used = record_feedback(
        settings,
        target_id="mem-mut",
        outcome="used",
        evidence="read it",
        session_id="s4",
        now=t0 + timedelta(days=4),
    )
    assert r_used.status == "unconfirmed"
    assert r_used.validated_episodes == 0
    assert "Mutable" not in generate_global_memory_index(settings, write=False)["content"]


def test_editing_contradicted_note_heals_briefing_and_dream_without_double_prefix(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alpha Service.md",
        memory_id="mem-alpha",
        title="Alpha Service",
        body="## Port\nRuns on port 8000.\n\n## Timeout\nTimeout is 30s.",
        projects=["alpha"],
    )
    build_index(settings, force=True)
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)
    record_feedback(
        settings,
        target_id="mem-alpha",
        outcome="pin",
        actor="user",
        now=t0,
    )
    record_feedback(
        settings,
        target_id="mem-alpha",
        outcome="contradicted",
        evidence="ci/1.log",
        session_id="s1",
        now=t0 + timedelta(days=1),
    )
    record_feedback(
        settings,
        target_id="mem-alpha",
        slice_id="mem-alpha#timeout",
        outcome="contradicted",
        evidence="ci/2.log",
        session_id="s2",
        now=t0 + timedelta(days=2),
    )

    # Before edit: excluded from global & scoped briefings, and dream lists clean (non-double-prefixed) IDs
    assert generate_global_memory_index(settings, write=False)["entry_count"] == 0
    assert generate_scoped_briefing(settings, "alpha", write=False)["entry_count"] == 0
    dream_before = run_dream(settings, dry_run=True)
    assert dream_before.stage1_contradicted_targets == [
        "mem-alpha",
        "mem-alpha#timeout",
    ]

    # Fix BOTH sections in the note -> contradictions auto-clear immediately
    _write_note(
        settings.memory_root,
        "Notes/Alpha Service.md",
        memory_id="mem-alpha",
        title="Alpha Service",
        body="## Port\nRuns on port 9000.\n\n## Timeout\nTimeout is 5s.",
        projects=["alpha"],
    )
    build_index(settings, force=True)

    assert generate_global_memory_index(settings, write=False)["entry_count"] == 1
    assert generate_scoped_briefing(settings, "alpha", write=False)["entry_count"] == 1
    dream_after = run_dream(settings, dry_run=True)
    assert dream_after.stage1_contradicted_targets == []


def test_cli_pin_canonicalizes_slice_id_to_match_mcp_feedback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alias.md",
        memory_id="mem-alias",
        title="Alias",
        body="## Port\nPort is 8080.",
    )
    build_index(settings, force=True)

    record_feedback(
        settings,
        target_id="mem-alias",
        slice_id="mem-alias#port",
        outcome="validated",
        evidence="src/a.py:1",
        session_id="s1",
    )
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        sys,
        "argv",
        ["ai-memory-pin", "mem-alias", "--slice-id", "port", "--reason", "core setting"],
    )
    pin_main()

    rollups = load_feedback_rollups(settings)
    assert list(rollups.keys()) == [("mem-alias", "mem-alias#port")]
    rollup = rollups[("mem-alias", "mem-alias#port")]
    assert rollup.pinned is True
    assert rollup.validated_episodes == 1

    briefing = generate_global_memory_index(settings, write=False)
    assert briefing["entry_count"] == 1
    assert "Alias" in briefing["content"]


# ---------------------------------------------------------------------------
# Item 8: Dream rollback (hidden archive) & demotion status=archived
# ---------------------------------------------------------------------------


def test_dream_rollback_moves_created_files_to_hidden_run_dir_and_allows_second_dream(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    remember_slice(settings, topic="Core Fact", claim="Production region is us-east-1.")
    service = MemoryService(settings)
    service.sync()

    first = run_dream(settings, dry_run=False, scopes=["Core"])
    assert first.ok is True, first.errors
    assert (settings.memory_root / "MEMORY.md").is_file()
    assert (settings.memory_root / "Briefings" / "core.md").is_file()

    rb = rollback_dream(settings, first.run_id)
    assert rb["ok"] is True, rb
    assert not (settings.memory_root / "MEMORY.md").exists()
    assert not (settings.memory_root / "Briefings" / "core.md").exists()
    # Must NOT exist under indexed Archive/RolledBack/
    assert not (settings.memory_root / "Archive" / "RolledBack").exists()
    # Must be preserved under hidden dream-runs/<run_id>/rolled-back/
    rb_dir = settings.state_dir / "dream-runs" / first.run_id / "rolled-back"
    assert (rb_dir / "MEMORY.md").is_file()
    assert (rb_dir / "Briefings" / "core.md").is_file()

    # Second dream run and sync must succeed with zero memory_id collisions
    second = run_dream(settings, dry_run=False, scopes=["Core"])
    assert second.ok is True, second.errors
    assert service.sync().ok is True


def test_dream_demotion_marks_archived_excludes_from_recall_and_rolls_back_cleanly(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    remember_slice(settings, topic="Keep Note", claim="Important durable fact.")
    empty_res = remember_slice(
        settings,
        topic="Empty Meeting",
        claim="No transcript or durable memory was available for this meeting.",
    )
    orig_path = settings.memory_root / empty_res["path"]
    original_bytes = orig_path.read_bytes()

    service = MemoryService(settings)
    assert service.sync().ok is True

    dr = run_dream(settings, dry_run=False, apply_demotions=True, scopes=["Keep"])
    assert dr.ok is True, dr.errors
    assert empty_res["path"] in dr.stage3_demoted_files
    assert not orig_path.exists()

    demoted_path = settings.memory_root / "Archive" / "Demoted" / empty_res["path"]
    assert demoted_path.is_file()
    parsed = parse_document(demoted_path, settings.memory_root, source_id="core")
    assert parsed.status == "archived"

    # Active recall must NOT return the demoted archived note
    recalled = service.recall("No transcript or durable memory")
    assert all(e.memory_id != empty_res["memory_id"] for e in recalled.evidence)

    # Rollback restores exact original bytes and archives demoted copy without deleting any file
    rb = rollback_dream(settings, dr.run_id)
    assert rb["ok"] is True, rb
    assert orig_path.is_file()
    assert orig_path.read_bytes() == original_bytes
    assert not demoted_path.exists()
    archived_demoted = (
        settings.state_dir
        / "dream-runs"
        / dr.run_id
        / "rolled-back"
        / "Archive"
        / "Demoted"
        / empty_res["path"]
    )
    assert archived_demoted.is_file()

    # Second dream + sync succeed cleanly
    dr2 = run_dream(settings, dry_run=False, apply_demotions=True, scopes=["Keep"])
    assert dr2.ok is True, dr2.errors
    assert service.sync().ok is True


def test_mark_markdown_archived_ignores_indented_nested_status_key() -> None:
    import yaml
    from ai_memory_mcp.dream import _mark_markdown_archived
    from ai_memory_mcp.text import split_frontmatter

    raw = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-nested\n"
        "title: Nested Status\n"
        "provenance:\n"
        "  - source: agent\n"
        "    status: verified\n"
        "status: active\n"
        "---\n\n"
        "# Nested Status\n\nBody text.\n"
    ).encode("utf-8")
    updated = _mark_markdown_archived(raw).decode("utf-8")
    header, _ = split_frontmatter(updated)
    assert header is not None
    parsed = yaml.safe_load(header)
    assert parsed["status"] == "archived"
    assert parsed["provenance"][0]["status"] == "verified"


# ---------------------------------------------------------------------------
# R2: record_feedback uses SQLite index-first single-file disk lookup
# ---------------------------------------------------------------------------


def test_record_feedback_skips_vault_scan_for_indexed_and_post_sync_edited_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp import index as index_module

    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Target.md",
        memory_id="mem-target",
        title="Target",
        body="## Port\nPort is 5432.",
    )
    for idx in range(5):
        _write_note(
            settings.memory_root,
            f"Notes/Other{idx}.md",
            memory_id=f"mem-other-{idx}",
            title=f"Other {idx}",
            body=f"## Fact\nUnrelated fact {idx}.",
        )
    build_index(settings, force=True)

    scan_calls = 0
    real_eligible = index_module._eligible_markdown

    def spy_eligible(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return real_eligible(*args, **kwargs)

    monkeypatch.setattr(index_module, "_eligible_markdown", spy_eligible)

    # 1. Indexed note with slice feedback: must NOT scan the vault.
    r1 = record_feedback(
        settings,
        target_id="mem-target",
        slice_id="port",
        outcome="contradicted",
        evidence="infra/db.env:1",
        session_id="s1",
    )
    assert scan_calls == 0
    assert r1.slice_id == "mem-target#port"
    assert r1.status == "contradicted"

    # 2. Edit note on disk AFTER sync (without rebuilding index): still must NOT
    #    scan the vault AND must hash the NEW edited bytes on disk.
    _write_note(
        settings.memory_root,
        "Notes/Target.md",
        memory_id="mem-target",
        title="Target",
        body="## Port\nPort is 5433 (edited on disk).",
    )
    expected_doc_hash = note_body_hash(
        "# Target\n\n## Port\nPort is 5433 (edited on disk)."
    )
    parsed_edited = parse_document(
        settings.memory_root / "Notes/Target.md",
        settings.memory_root,
        source_id="core",
    )
    expected_slice_hash = parse_markdown_slices(
        parsed_edited.memory_id,
        parsed_edited.title,
        parsed_edited.body,
        default_status=parsed_edited.status,
    )[0].slice_sha256

    r2 = record_feedback(
        settings,
        target_id="mem-target",
        slice_id="port",
        outcome="validated",
        evidence="infra/db.env:1",
        session_id="s2",
    )
    assert scan_calls == 0
    assert r2.last_content_hash == expected_slice_hash
    assert r2.status == "confirmed"

    r3 = record_feedback(
        settings,
        target_id="mem-target",
        outcome="validated",
        evidence="infra/db.env:1",
        session_id="s3",
    )
    assert scan_calls == 0
    assert r3.last_content_hash == expected_doc_hash
    assert r3.status == "confirmed"

    # 3. Brand-new unsynced note (not in the index yet): falls back to disk scan
    #    and resolves + hashes the note accurately (resolving at most once per call).
    _write_note(
        settings.memory_root,
        "Notes/BrandNew.md",
        memory_id="mem-brand-new",
        title="Brand New",
        body="## Rule\nUse TLS 1.3.",
    )
    expected_new_doc_hash = note_body_hash("# Brand New\n\n## Rule\nUse TLS 1.3.")
    r_new = record_feedback(
        settings,
        target_id="mem-brand-new",
        slice_id="rule",
        outcome="validated",
        evidence="infra/tls.conf:4",
        session_id="s4",
    )
    assert scan_calls == 1
    assert r_new.slice_id == "mem-brand-new#rule"
    assert r_new.status == "confirmed"
    assert r_new.last_content_hash is not None

    r_new_doc = record_feedback(
        settings,
        target_id="mem-brand-new",
        outcome="validated",
        evidence="infra/tls.conf:4",
        session_id="s5",
    )
    assert scan_calls == 2
    assert r_new_doc.last_content_hash == expected_new_doc_hash
    assert r_new_doc.status == "confirmed"

    # 4. If an indexed file's memory_id is moved to another file after sync,
    #    index-first detects the mismatch and falls back to disk scan once.
    _write_note(
        settings.memory_root,
        "Notes/Target.md",
        memory_id="mem-replaced",
        title="Replaced",
        body="## Port\nReplaced note.",
    )
    _write_note(
        settings.memory_root,
        "Notes/TargetMoved.md",
        memory_id="mem-target",
        title="Target Moved",
        body="## Port\nPort is 6432 (moved file).",
    )
    expected_moved_hash = note_body_hash(
        "# Target Moved\n\n## Port\nPort is 6432 (moved file)."
    )
    r_moved = record_feedback(
        settings,
        target_id="mem-target",
        outcome="validated",
        evidence="infra/db.env:2",
        session_id="s6",
    )
    assert scan_calls == 3
    assert r_moved.last_content_hash == expected_moved_hash
    assert r_moved.status == "confirmed"

    # 5. Case-insensitive path lookup uses SQLite index fast path (0 extra disk scans).
    r_nocase = record_feedback(
        settings,
        target_id="notes/target.md",
        outcome="validated",
        evidence="infra/db.env:3",
        session_id="s7",
    )
    assert scan_calls == 3
    assert r_nocase.target_id == "notes/target.md"
