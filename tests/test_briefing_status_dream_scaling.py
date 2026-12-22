"""Regression tests for index-backed briefing, status, and dream scaling."""

from __future__ import annotations

import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import index as index_mod
from ai_memory_mcp import text as text_mod
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import (
    generate_global_memory_index,
    generate_scoped_briefing,
)
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.dream import run_dream
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.intake import inspect_markdown, inspect_vault, validate_new_markdown
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import load_yaml_frontmatter


def _write_note(
    root: Path,
    relative: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    status: str = "active",
    projects: tuple[str, ...] = ("project-alpha",),
    extra: tuple[str, ...] = (),
) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    project_lines = ["projects:", *(f"  - {p}" for p in projects)] if projects else []
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "domain: work",
        f"status: {status}",
        "created: 2026-10-01",
        "updated: 2026-10-02",
        *project_lines,
        "provenance:",
        "  - source: manual",
        f"    reference: ref-{memory_id}",
        "    verified: 2026-10-02",
        *extra,
        "---",
        "",
        f"# {title}",
        "",
        body,
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _make_settings(
    tmp_path: Path,
    *,
    retrieval_sources: tuple[MemorySource, ...] = (),
    hidden_paths: tuple[Path, ...] = (),
) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=state,
        graph_path=state / "graph.json",
        log_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
        artifact_db=tmp_path / "data" / "raw" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "data" / "raw" / "objects",
        artifact_backup_dir=tmp_path / "data" / "backups",
        retrieval_sources=retrieval_sources,
        hidden_paths=hidden_paths,
        embedding_provider="hashed",
        audit_logging_enabled=False,
    )
    migrate_artifact_db(settings)
    return settings


def _unindexed_settings(settings: Settings, tmp_path: Path, name: str) -> Settings:
    """Clone settings with an empty state dir (copying feedback db only) to force full disk parse."""
    alt_state = tmp_path / name
    if alt_state.exists():
        shutil.rmtree(alt_state)
    alt_state.mkdir(parents=True)
    feedback_db = settings.state_dir / "feedback.sqlite3"
    if feedback_db.is_file():
        shutil.copy2(feedback_db, alt_state / "feedback.sqlite3")
    return replace(settings, state_dir=alt_state, graph_path=alt_state / "graph.json")


def _normalize_dream_report(report: Any) -> dict[str, Any]:
    data = asdict(report)
    data.pop("run_id", None)
    data.pop("stage5_diff_path", None)
    data.pop("stage5_staging_dir", None)
    data.pop("stage5_backup_dir", None)
    return data


def test_indexed_briefing_and_dream_skip_parsing_fresh_notes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    for i in range(15):
        _write_note(
            settings.memory_root,
            f"Notes/note-{i:02d}.md",
            memory_id=f"mem-note-{i:02d}",
            title=f"Note {i:02d}",
            body=f"Operational detail for note {i:02d}.",
            projects=("project-alpha",) if i % 3 == 0 else ("project-beta",),
        )
    _write_note(
        settings.memory_root,
        "Notes/placeholder.md",
        memory_id="mem-placeholder",
        title="Empty Meeting",
        body="No durable memory was available for this meeting.",
        projects=(),
    )
    record_feedback(
        settings,
        target_id="mem-note-00",
        outcome="pin",
        evidence="user pinned",
        actor="user",
    )
    record_feedback(
        settings,
        target_id="mem-note-03",
        outcome="contradicted",
        evidence="code changed",
        actor="agent",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Include a placeholder note with 500 trailing newlines to ensure length(body) never misses it.
    _write_note(
        settings.memory_root,
        "Notes/placeholder-long.md",
        memory_id="mem-placeholder-long",
        title="Empty Meeting Long",
        body="No durable memory was available for this meeting." + ("\n" * 500),
        projects=(),
    )
    assert service.sync().ok

    # Capture full-parse reference outputs (empty state dir, feedback db copied).
    ref_settings = _unindexed_settings(settings, tmp_path, "state_ref_synced")
    ref_global = generate_global_memory_index(ref_settings, write=False)
    ref_scoped = generate_scoped_briefing(ref_settings, "project-alpha", write=False)
    ref_dream = run_dream(ref_settings, dry_run=True, scopes=["project-alpha"])
    ref_status = MemoryService(ref_settings).status(include_quality=True)

    def _forbid_disk_parse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("primary_notes should use fresh index rows without re-parsing")

    monkeypatch.setattr(index_mod, "parse_document", _forbid_disk_parse)

    global_res = generate_global_memory_index(settings, write=False)
    assert global_res == ref_global
    assert global_res["entry_count"] == 1

    scoped_res = generate_scoped_briefing(settings, "project-alpha", write=False)
    assert scoped_res == ref_scoped
    assert scoped_res["entry_count"] == 4  # 5 alpha notes minus 1 contradicted

    dr = run_dream(settings, dry_run=True, scopes=["project-alpha"])
    assert _normalize_dream_report(dr) == _normalize_dream_report(ref_dream)
    assert dr.stage0_placeholder_candidates == [
        "Notes/placeholder-long.md",
        "Notes/placeholder.md",
    ]
    assert dr.stage1_contradicted_targets == ["mem-note-03"]

    cur_status = service.status(include_quality=True)
    assert cur_status.memory_quality == ref_status.memory_quality


def test_byte_identical_after_edit_add_delete_before_sync(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    n0 = _write_note(
        settings.memory_root,
        "Notes/a.md",
        memory_id="mem-a",
        title="Alpha A",
        body="Initial body A linking to [[Alpha B]].",
        projects=("project-alpha",),
    )
    n1 = _write_note(
        settings.memory_root,
        "Notes/b.md",
        memory_id="mem-b",
        title="Alpha B",
        body="Initial body B.",
        projects=("project-alpha",),
    )
    _write_note(
        settings.memory_root,
        "Notes/c.md",
        memory_id="mem-c",
        title="Gamma C",
        body="Initial body C.",
        projects=("project-gamma",),
    )
    record_feedback(settings, target_id="mem-a", outcome="pin", evidence="pin", actor="user")
    record_feedback(settings, target_id="mem-b", outcome="pin", evidence="pin", actor="user")
    record_feedback(settings, target_id="mem-c", outcome="contradicted", evidence="stale", actor="agent")

    service = MemoryService(settings)
    assert service.sync().ok
    # Warm the inspect_vault cache before mutating disk.
    assert inspect_vault(settings.memory_root)["notes"] == 3

    # Mutate vault directly BEFORE running sync: edit n0, delete n1, add n2.
    _write_note(
        settings.memory_root,
        "Notes/a.md",
        memory_id="mem-a",
        title="Alpha A Updated",
        body="Updated body A before sync.",
        projects=("project-alpha",),
    )
    n1.unlink()
    _write_note(
        settings.memory_root,
        "Notes/d.md",
        memory_id="mem-d",
        title="Alpha D New",
        body="No durable memory was available for this meeting.",
        projects=("project-alpha",),
    )
    # Also edit mem-c to clear its contradiction before sync.
    _write_note(
        settings.memory_root,
        "Notes/c.md",
        memory_id="mem-c",
        title="Gamma C",
        body="Rewritten body C clears contradiction.",
        projects=("project-gamma",),
    )

    ref_settings = _unindexed_settings(settings, tmp_path, "state_ref_unindexed")

    assert generate_global_memory_index(settings, write=False) == generate_global_memory_index(
        ref_settings, write=False
    )
    assert generate_scoped_briefing(settings, "project-alpha", write=False) == (
        generate_scoped_briefing(ref_settings, "project-alpha", write=False)
    )
    # Status quality report must equal a SafeLoader full parse.
    cur_inspect = inspect_vault(settings.memory_root)
    orig_loader = text_mod._YAML_C_LOADER
    text_mod._YAML_C_LOADER = None
    try:
        safe_inspect = inspect_vault(settings.memory_root)
    finally:
        text_mod._YAML_C_LOADER = orig_loader
    assert cur_inspect == safe_inspect

    dr_indexed = run_dream(settings, dry_run=True, scopes=["project-alpha"])
    dr_unindexed = run_dream(ref_settings, dry_run=True, scopes=["project-alpha"])
    assert _normalize_dream_report(dr_indexed) == _normalize_dream_report(dr_unindexed)
    assert dr_indexed.stage1_contradicted_targets == []
    assert dr_indexed.stage0_placeholder_candidates == ["Notes/d.md"]
    assert Path(dr_indexed.stage5_diff_path).read_text(encoding="utf-8") == Path(
        dr_unindexed.stage5_diff_path
    ).read_text(encoding="utf-8")


def test_shared_yaml_loader_matches_safeloader_on_tabs_backslashes_and_damaged_yaml(
    tmp_path: Path,
) -> None:
    import yaml

    # Tab after colon must be rejected by both intake validation and document parsing (S1).
    tab_md = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-tab\n"
        "title:\tRelease plan\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "collection: c\n"
        "status: active\n"
        "created: 2026-10-01\n"
        "updated: 2026-10-02\n"
        "primary_scope: {kind: reference, id: x}\n"
        "scope_kind: reference\n"
        "scope_id: x\n"
        "aliases: []\n"
        "identifiers: []\n"
        "related: []\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: r\n"
        "    verified: 2026-10-02\n"
        "---\n\n# Release plan\n\nBody.\n"
    )
    issues = [(i.rule, i.severity) for i in inspect_markdown(tab_md, path="t.md").issues]
    assert ("frontmatter", "error") in issues
    with pytest.raises(ValueError, match="YAML frontmatter is invalid"):
        validate_new_markdown(tab_md, path="Notes/t.md")

    # Backslash escape and damaged YAML error messages must match yaml.safe_load exactly.
    for header in (
        'a: "\\q"',
        "title:\tTabbed",
        "memory_id: [unterminated\ntitle: : x",
    ):
        with pytest.raises(yaml.YAMLError) as safe_exc:
            yaml.safe_load(header)
        with pytest.raises(yaml.YAMLError) as shared_exc:
            load_yaml_frontmatter(header)
        assert str(shared_exc.value) == str(safe_exc.value)


def test_byte_identical_with_hidden_paths_configured(tmp_path: Path) -> None:
    personal = tmp_path / "personal"
    hidden_dir = personal / "Journal"
    hidden_file = personal / "taxes.md"
    _write_note(
        personal,
        "Journal/Diary.md",
        memory_id="mem-diary",
        title="Diary",
        body="HIDDEN_DIR_CANARY",
        projects=("project-alpha",),
    )
    _write_note(
        personal,
        "taxes.md",
        memory_id="mem-taxes",
        title="Taxes",
        body="HIDDEN_FILE_CANARY",
        projects=("project-alpha",),
    )
    _write_note(
        personal,
        "Public.md",
        memory_id="mem-public-personal",
        title="Public Personal",
        body="Visible personal note.",
        projects=("project-alpha",),
    )

    settings = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="personal", root=personal),),
        hidden_paths=(hidden_dir, hidden_file),
    )
    _write_note(
        settings.memory_root,
        "Notes/Work.md",
        memory_id="mem-work",
        title="Work Note",
        body="Visible primary vault note.",
        projects=("project-alpha",),
    )
    record_feedback(settings, target_id="mem-work", outcome="pin", evidence="pin", actor="user")
    service = MemoryService(settings)
    assert service.sync().ok

    ref_settings = _unindexed_settings(settings, tmp_path, "state_ref_hidden")

    global_indexed = generate_global_memory_index(settings, write=False)
    global_unindexed = generate_global_memory_index(ref_settings, write=False)
    assert global_indexed == global_unindexed
    assert "HIDDEN_DIR_CANARY" not in global_indexed["content"]
    assert "HIDDEN_FILE_CANARY" not in global_indexed["content"]

    scoped_indexed = generate_scoped_briefing(settings, "project-alpha", write=False)
    scoped_unindexed = generate_scoped_briefing(ref_settings, "project-alpha", write=False)
    assert scoped_indexed == scoped_unindexed
    assert "HIDDEN_DIR_CANARY" not in scoped_indexed["content"]
    assert "HIDDEN_FILE_CANARY" not in scoped_indexed["content"]

    dr_indexed = run_dream(settings, dry_run=True, scopes=["project-alpha"])
    dr_unindexed = run_dream(ref_settings, dry_run=True, scopes=["project-alpha"])
    assert _normalize_dream_report(dr_indexed) == _normalize_dream_report(dr_unindexed)


def test_primary_notes_falls_back_to_disk_on_damaged_json_column(tmp_path: Path) -> None:
    """Item 4: a damaged JSON column in one index row must not crash briefing or dream."""
    import sqlite3
    from ai_memory_mcp.index import current_index_path

    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/a.md",
        memory_id="mem-a",
        title="Alpha",
        body="Alpha body.",
        projects=("project-alpha",),
    )
    assert MemoryService(settings).sync().ok
    index_path = current_index_path(settings)
    assert index_path is not None
    for bad in ("garbage", "5", "null", '{"x":1}'):
        with sqlite3.connect(index_path) as conn:
            conn.execute("UPDATE documents SET projects_json = ?", (bad,))
            conn.commit()
        res = generate_scoped_briefing(settings, "project-alpha", write=False)
        assert res["entry_count"] == 1
