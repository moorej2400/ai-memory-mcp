from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

import ai_memory_mcp.index as index_module
from ai_memory_mcp import freshness
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.index import SCHEMA_VERSION, MemoryIndex, _eligible_markdown, build_index, current_index_path
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import remember_slice
from ai_memory_mcp.text import parse_document, semantic_vector


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.md")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def test_parser_preserves_scope_and_identifiers(
    benchmark_settings: Settings,
) -> None:
    path = (
        benchmark_settings.memory_root
        / "Repos"
        / "alpha"
        / "Tickets"
        / "ALPHA-142"
        / "Retry Decision.md"
    )
    document = parse_document(path, benchmark_settings.memory_root)
    assert document.memory_id == "mem-alpha-retry"
    assert document.scope_id == "ALPHA-142"
    assert "NX-401" in document.identifiers
    assert document.repos == ["alpha"]


def test_index_refresh_is_incremental_and_read_only(
    benchmark_settings: Settings,
) -> None:
    before = _tree_digest(benchmark_settings.memory_root)
    result = build_index(benchmark_settings)
    after = _tree_digest(benchmark_settings.memory_root)
    assert result["added"] == 0
    assert result["changed"] == 0
    assert result["unchanged"] == 13
    assert result["parse_errors"] == []
    assert before == after


def test_changed_note_rebuilds_only_one_document(
    project_root: Path,
) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    source = project_root / "benchmarks" / "fixtures" / "vault"
    run_root = project_root / "benchmarks" / "runs" / f"delta-{stamp}"
    vault = run_root / "vault"
    shutil.copytree(source, vault)
    settings = Settings(
        memory_root=vault,
        state_dir=run_root / "state",
        graph_path=project_root / "benchmarks" / "fixtures" / "graph.json",
    )
    first = build_index(settings, force=True)
    target = vault / "Projects" / "Orion.md"
    target.write_text(
        target.read_text(encoding="utf-8") + "\nA canary marker is optional.\n",
        encoding="utf-8",
    )
    second = build_index(settings)
    assert first["documents"] == 13
    assert second["changed"] == 1
    assert second["unchanged"] == 12
    assert second["added"] == 0


def test_moved_note_keeps_identity_without_a_parse_error(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = vault / "People/Example.md"
    source.parent.mkdir(parents=True)
    source.write_text(
        "---\nmemory_id: mem-example\ntitle: Example\ntype: memory\n"
        "status: active\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
        "---\n# Example\n\nA durable topic.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=vault / ".ai-memory/indexes",
        graph_path=vault / ".ai-memory/provider-state/graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    destination = vault / "Collections/People/Records/Example.md"
    destination.parent.mkdir(parents=True)
    source.replace(destination)

    result = build_index(settings)

    assert result["parse_errors"] == []
    assert result["changed"] == 1
    assert result["added"] == 0
    assert result["removed"] == 0
    assert MemoryIndex(settings).document("mem-example")["path"].endswith(
        "Collections/People/Records/Example.md"
    )


def test_index_excludes_internal_data_markdown(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    internal = vault / ".ai-memory" / "migration"
    internal.mkdir(parents=True)
    (internal / "legacy.md").write_text(
        "# This is not a memory record.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=vault / ".ai-memory" / "indexes",
        graph_path=vault / ".ai-memory" / "provider-state" / "graph.json",
        embedding_provider="hashed",
    )

    result = build_index(settings, force=True)

    assert result["documents"] == 0
    assert result["parse_errors"] == []


def test_markdown_discovery_prunes_excluded_directories(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    allowed = vault / "Projects" / "Allowed.md"
    restricted_named = vault / "Restricted" / "Visible.md"
    excluded = [
        vault / ".hidden" / "Hidden.md",
        vault / ".trash" / "Trash.md",
        vault / "Projects" / ".Hidden.md",
    ]
    allowed.parent.mkdir(parents=True)
    allowed.write_text("# Allowed\n", encoding="utf-8")
    restricted_named.parent.mkdir(parents=True)
    restricted_named.write_text("# Visible\n", encoding="utf-8")
    for path in excluded:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Excluded\n", encoding="utf-8")

    assert _eligible_markdown(vault) == [allowed, restricted_named]

    hidden_dir = vault / "Private"
    hidden_file = vault / "Projects" / "Draft.md"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "Secret.md").write_text("# Secret\n", encoding="utf-8")
    hidden_file.write_text("# Draft\n", encoding="utf-8")
    assert _eligible_markdown(vault, hidden_paths=(hidden_dir, hidden_file)) == [
        allowed,
        restricted_named,
    ]


def test_semantic_vector_is_deterministic() -> None:
    first = semantic_vector("hidden background process", 1024)
    second = semantic_vector("hidden background process", 1024)
    assert first == second
    assert abs(sum(value * value for value in first.values()) - 1.0) < 1e-9


def test_index_snapshot_integrity(benchmark_settings: Settings) -> None:
    index = MemoryIndex(benchmark_settings)
    metadata = index.metadata()
    assert metadata["documents"] == "13"
    assert int(metadata["chunks"]) >= 13


def test_generic_collection_and_scope_filters(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    records = vault / "Collections/Links/Records"
    records.mkdir(parents=True)
    template = """---
schema_version: 2
memory_id: {memory_id}
title: {title}
type: memory
record_type: link
collection: Links
domain: personal
scope_kind: topic
scope_id: research
status: active
created: 2026-09-18
updated: 2026-09-18
provenance:
  - manual:test
---
# {title}

An independently maintained link record.
"""
    (records / "First.md").write_text(
        template.format(memory_id="mem_first", title="First"), encoding="utf-8"
    )
    notes = vault / "Notes"
    notes.mkdir()
    (notes / "Other.md").write_text(
        template.format(memory_id="mem_other", title="Other")
        .replace("collection: Links", "collection: Notes")
        .replace("record_type: link", "record_type: note"),
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=vault / ".ai-memory/indexes",
        graph_path=vault / ".ai-memory/provider-state/graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    index = MemoryIndex(settings)

    identities = index.known_identities(
        {"mem_first", "mem_other"},
        ScopeFilter(
            root_scope="personal",
            collection="Links",
            record_type="link",
            scope_kind="topic",
            scope_id="research",
        ),
    )
    assert identities == {"mem_first"}


def _note_md(memory_id: str, title: str, body: str) -> str:
    return (
        f"---\nschema_version: 2\nmemory_id: {memory_id}\ntitle: {title}\n"
        "type: memory\nrecord_type: note\ndomain: general\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\nprovenance:\n  - source: test\n"
        f"---\n# {title}\n\n{body}\n"
    )


def _write_note(root: Path, rel: str, memory_id: str, title: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_note_md(memory_id, title, body), encoding="utf-8")
    return path


def _synced_service(
    settings: Settings, *notes: tuple[Path, str, str, str, str]
) -> tuple[MemoryService, Path, list[Path]]:
    migrate_artifact_db(settings)
    paths = [_write_note(*note) for note in notes]
    service = MemoryService(settings)
    synced = service.sync()
    assert synced.ok is True and synced.index is not None and synced.index.documents == len(notes)
    snapshot = current_index_path(settings)
    assert snapshot is not None
    return service, snapshot, paths


def _assert_stale(service: MemoryService, settings: Settings, snapshot: Path) -> object:
    assert MemoryIndex(settings, path=snapshot).canonical_stale() is True
    assert (freshness.reconcile_markdown(settings) or {}).get("stale") is True
    status = service.status()
    assert status.index.stale is True
    return status


def _assert_failed_scan(
    service: MemoryService, settings: Settings, snapshot: Path, *, terms: tuple[str, ...], retained_id: str
) -> object:
    failed = service.sync()
    assert failed.ok is False and any(all(t in m for t in terms) for m in failed.errors)
    assert current_index_path(settings) == snapshot
    assert MemoryIndex(settings, path=snapshot).document(retained_id) is not None
    assert (freshness.markdown_freshness(settings, snapshot) or {}).get("stale") is True
    status = _assert_stale(service, settings, snapshot)
    assert status.ok is False
    return status


def _rewrite_keeping_mtime(note: Path, old: str, new: str) -> os.stat_result:
    before = note.stat()
    note.write_text(note.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    os.utime(note, ns=(before.st_atime_ns, before.st_mtime_ns))
    return before


def test_unreadable_folder_fails_sync_keeps_index_and_marks_stale(artifact_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    root = artifact_settings.memory_root
    service, snapshot, _ = _synced_service(
        artifact_settings,
        (root, "Gate/pass.md", "mem-gate-pass", "Gate Pass", "Gate pass stays active until May."),
        (root, "Notes/other.md", "mem-other", "Other Note", "General reference text."),
    )
    real_scandir = os.scandir
    monkeypatch.setattr(os, "scandir", lambda p=".": (_ for _ in ()).throw(PermissionError("unavailable")) if str(p) == str(root / "Gate") else real_scandir(p))
    status = _assert_failed_scan(service, artifact_settings, snapshot, terms=("Gate", "core"), retained_id="mem-gate-pass")
    assert status.index.documents == 2 and status.memory_quality.available is False
    recall = service.recall("Gate pass valid until May", path_prefix="Gate")
    assert recall._execution_state.execution == "partial"
    assert {"refresh_failed", "markdown_stale"} <= set(recall._execution_state.reason_codes)
    assert [item.memory_id for item in recall.evidence] == ["mem-gate-pass"]


def test_missing_retrieval_source_fails_sync_and_keeps_last_good_index(artifact_settings: Settings, tmp_path: Path) -> None:
    external_root = tmp_path / "external"
    external_root.mkdir()
    settings = replace(artifact_settings, retrieval_sources=(MemorySource("archive", external_root),))
    service, snapshot, _ = _synced_service(
        settings,
        (settings.memory_root, "Notes/core.md", "mem-core-note", "Core Note", "Core note text."),
        (external_root, "Records/ext.md", "mem-ext-note", "External Note", "External source text."),
    )
    external_root.rename(tmp_path / "external-offline")
    _assert_failed_scan(service, settings, snapshot, terms=("archive",), retained_id="mem-ext-note")


def test_deleted_subfolder_and_note_vanishing_mid_scan_are_normal_removals(artifact_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = artifact_settings.memory_root
    service, _, (_, gone, vanishing) = _synced_service(
        artifact_settings,
        (root, "Keep/stay.md", "mem-stay", "Stay", "This note stays in the vault."),
        (root, "OldFolder/gone.md", "mem-gone", "Gone", "Removed by the user."),
        (root, "Race/vanish.md", "mem-vanish", "Vanish", "Disappears during scan."),
    )
    (root / "OldFolder").rename(tmp_path / "archived-old-folder")
    real_parse = index_module.parse_document

    def vanish_before_read(path: Path, *args: object, **kwargs: object):
        if path == vanishing:
            vanishing.rename(tmp_path / "vanished-note.md")
            raise FileNotFoundError(str(path))
        return real_parse(path, *args, **kwargs)

    vanishing.write_text(vanishing.read_text(encoding="utf-8") + "\nedit\n", encoding="utf-8")
    monkeypatch.setattr(index_module, "parse_document", vanish_before_read)
    result = service.sync()
    assert result.ok is True and result.index is not None
    assert (result.index.documents, result.index.removed) == (1, 2)
    idx = MemoryIndex(artifact_settings)
    assert idx.document("mem-stay") is not None and not gone.exists()
    assert idx.document("mem-gone") is None and idx.document("mem-vanish") is None


@pytest.mark.parametrize(("old_text", "new_text", "same_size"), [("RED", "TURQUOISE", False), ("TURQUOISE", "AQUAMARIN", True)], ids=["different-size", "same-size-ctime"])
def test_modified_file_with_preserved_mtime_is_detected(artifact_settings: Settings, old_text: str, new_text: str, same_size: bool) -> None:
    service, snapshot, (note,) = _synced_service(artifact_settings, (artifact_settings.memory_root, "Notes/color.md", "mem-color", "Color", f"Primary color: {old_text}."))
    before = _rewrite_keeping_mtime(note, old_text, new_text)
    assert note.stat().st_mtime_ns == before.st_mtime_ns and (note.stat().st_size == before.st_size) is same_size
    _assert_stale(service, artifact_settings, snapshot)

    synced = service.sync()
    assert synced.ok is True and synced.index is not None and synced.index.changed == 1
    assert new_text in str(MemoryIndex(artifact_settings).document("mem-color")["body"])
    assert MemoryIndex(artifact_settings).canonical_stale() is False


def test_unchanged_vault_takes_fast_path_without_reading_note_content(artifact_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _synced_service(artifact_settings, (artifact_settings.memory_root, "Notes/stable.md", "mem-stable", "Stable", "Unchanged note text."))
    monkeypatch.setattr(index_module, "parse_document", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("re-read")))
    result = build_index(artifact_settings)
    assert (result["added"], result["changed"], result["unchanged"], result["removed"]) == (0, 0, 1, 0)


def test_schema_17_index_rebuilds_cleanly_on_sync(artifact_settings: Settings) -> None:
    service, old_snapshot, (note,) = _synced_service(artifact_settings, (artifact_settings.memory_root, "Notes/legacy.md", "mem-legacy", "Legacy", "Primary color: RED."))
    with sqlite3.connect(old_snapshot) as conn:
        conn.execute("UPDATE metadata SET value = '17' WHERE key = 'schema_version'")
        conn.execute("ALTER TABLE documents DROP COLUMN file_size")
        conn.execute("ALTER TABLE documents DROP COLUMN ctime_ns")

    assert current_index_path(artifact_settings) is None
    assert current_index_path(artifact_settings, any_schema=True) == old_snapshot
    _assert_stale(service, artifact_settings, old_snapshot)
    assert "index_upgrade_required" in service.recall("Legacy")._execution_state.reason_codes

    _rewrite_keeping_mtime(note, "RED", "VERMILION")

    upgraded = service.sync()
    assert upgraded.ok is True and upgraded.index is not None and upgraded.index.added == 1
    new_snapshot = current_index_path(artifact_settings)
    assert new_snapshot is not None
    assert MemoryIndex(artifact_settings, path=new_snapshot).metadata()["schema_version"] == str(SCHEMA_VERSION)
    assert "VERMILION" in str(MemoryIndex(artifact_settings).document("mem-legacy")["body"])
    assert MemoryIndex(artifact_settings).canonical_stale() is False


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX non-root chmod required")
def test_note_writes_and_server_startup_succeed_with_unreadable_folder(artifact_settings: Settings) -> None:
    migrate_artifact_db(artifact_settings)
    blocked = artifact_settings.memory_root / "Blocked"
    _write_note(artifact_settings.memory_root, "Blocked/hidden.md", "mem-blocked", "Blocked", "Blocked folder note.")
    os.chmod(blocked, 0o000)
    try:
        assert create_server(artifact_settings) is not None
        assert upsert_memory(artifact_settings.memory_root, relative_path="Notes/written.md", markdown=_note_md("mem-written", "Written", "Saved while another folder is unreadable."), state_dir=artifact_settings.state_dir)["created"] is True
        assert remember_slice(artifact_settings, claim="Remembered while another folder is unreadable.", topic="Unreadable Safe Topic")["created"] is True
        failed = MemoryService(artifact_settings).sync()
        assert failed.ok is False and any("Blocked" in msg for msg in failed.errors)
    finally:
        os.chmod(blocked, 0o755)
