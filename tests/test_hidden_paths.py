"""Tests for AI_MEMORY_HIDDEN_PATHS replacing hardcoded Restricted hiding."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp.briefing import generate_global_memory_index, generate_scoped_briefing
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import MemorySource, Settings, is_path_hidden
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.index import MemoryIndex, build_index
from ai_memory_mcp.recall_worker import _deserialize_settings, _serialize_settings
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import read_memory_note


def _write_note(
    root: Path,
    relative: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    extra: list[str] | None = None,
) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "kind: fact",
        "domain: work",
        "status: active",
        "created: 2026-10-01",
        "updated: 2026-10-02",
        *(extra or ()),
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
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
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


def test_config_parses_and_validates_hidden_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = tmp_path / "vault"
    personal = tmp_path / "personal"
    journal = personal / "Journal"
    taxes = personal / "taxes.md"
    vault.mkdir()
    journal.mkdir(parents=True)
    taxes.write_text("# Taxes\n", encoding="utf-8")

    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(vault))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", json.dumps({"personal": str(personal)}))
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(journal), str(taxes)]))

    settings = Settings.from_env()
    assert settings.hidden_paths == (journal, taxes)
    assert capsys.readouterr().err == ""

    # Non-existent path inside a read-only source warns on stderr but does not stop startup.
    offline = personal / "OfflineFolder"
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(offline)]))
    settings_offline = Settings.from_env()
    assert settings_offline.hidden_paths == (offline,)
    err = capsys.readouterr().err
    assert "warning:" in err
    assert "#1" in err
    assert str(offline) not in err
    assert "OfflineFolder" not in err

    # Existing path containing wildcard characters is allowed and hidden.
    bracket_dir = personal / "[draft]"
    bracket_dir.mkdir()
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(bracket_dir)]))
    settings_bracket = Settings.from_env()
    assert settings_bracket.hidden_paths == (bracket_dir,)
    assert is_path_hidden(bracket_dir / "note.md", settings_bracket.hidden_paths)


def test_config_rejects_invalid_hidden_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = tmp_path / "vault"
    personal = tmp_path / "personal"
    outside = tmp_path / "outside"
    vault.mkdir()
    personal.mkdir()
    outside.mkdir()

    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(vault))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", json.dumps({"personal": str(personal)}))

    # Path inside writable vault is rejected.
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(vault / "Journal")]))
    with pytest.raises(ValueError, match="writable vault"):
        Settings.from_env()

    # Path inside writable vault is still rejected when a read-only source encloses the vault.
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", json.dumps({"home": str(tmp_path)}))
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(vault / "Journal")]))
    with pytest.raises(ValueError, match="writable vault"):
        Settings.from_env()
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", json.dumps({"personal": str(personal)}))

    # Path outside every read-only source is rejected.
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(outside / "Secret")]))
    with pytest.raises(ValueError, match="AI_MEMORY_RETRIEVAL_SOURCES"):
        Settings.from_env()

    # Wildcard pattern is rejected.
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps([str(personal / "*.md")]))
    with pytest.raises(ValueError, match="wildcard"):
        Settings.from_env()

    # Relative path is rejected.
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps(["Journal/secret.md"]))
    with pytest.raises(ValueError, match="absolute path"):
        Settings.from_env()

    # Non-JSON-array is rejected.
    monkeypatch.setenv("AI_MEMORY_HIDDEN_PATHS", json.dumps({"personal": str(personal / "x")}))
    with pytest.raises(ValueError, match="JSON array"):
        Settings.from_env()


def test_hidden_paths_round_trip_through_worker_serialization(tmp_path: Path) -> None:
    personal = tmp_path / "personal"
    hidden_dir = personal / "Journal"
    hidden_dir.mkdir(parents=True)
    settings = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="personal", root=personal),),
        hidden_paths=(hidden_dir,),
    )
    encoded = _serialize_settings(settings)
    decoded = _deserialize_settings(encoded)
    assert decoded.hidden_paths == (hidden_dir,)
    assert decoded == settings


def test_restricted_named_folder_is_visible_without_hidden_paths(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Restricted/NormalPolicy.md",
        memory_id="mem-restricted-named",
        title="Normal Policy",
        body="Access port 4412 is open for Normal Policy.",
        extra=["projects:", "  - harbor"],
    )
    _write_note(
        settings.memory_root,
        "Notes/Anchor.md",
        memory_id="mem-anchor",
        title="Anchor",
        body="Links to [[Normal Policy]].",
        extra=["related:", "  - mem-restricted-named"],
    )
    record_feedback(
        settings, target_id="mem-restricted-named", outcome="pin", evidence="pinned", actor="user"
    )

    service = MemoryService(settings)
    sync = service.sync()
    assert sync.ok
    assert sync.index.documents == 2

    # Recall finds it.
    recalled = service.recall("Normal Policy port 4412")
    assert any(item.memory_id == "mem-restricted-named" for item in recalled.evidence)

    # memory_read reads it by path and memory_id.
    by_path = read_memory_note(settings, path="Restricted/NormalPolicy.md")
    by_id = read_memory_note(settings, memory_id="mem-restricted-named")
    assert "4412" in by_path["content"]
    assert "4412" in by_id["content"]

    # Graph includes it as a neighbor of Anchor.
    neighbors = service.engine.neighbors("mem-anchor")
    assert neighbors["found"] is True
    assert "mem-restricted-named" in neighbors["declared_related"]

    # Briefings include it.
    global_brief = generate_global_memory_index(settings, write=False)
    scoped_brief = generate_scoped_briefing(settings, "harbor", write=False)
    assert "Normal Policy" in global_brief["content"]
    assert "Normal Policy" in scoped_brief["content"]


def test_hidden_folder_file_symlink_and_immediate_enforcement_before_sync(
    tmp_path: Path,
) -> None:
    personal = tmp_path / "personal"
    hidden_dir = personal / "Journal"
    hidden_file = personal / "taxes.md"
    visible_file = personal / "Recipes.md"

    _write_note(
        personal,
        "Journal/Diary.md",
        memory_id="mem-diary",
        title="Private Diary",
        body="DIARY_CANARY_8821 secret journal text.",
    )
    _write_note(
        personal,
        "taxes.md",
        memory_id="mem-taxes",
        title="Annual Taxes",
        body="TAXES_CANARY_4410 private return.",
    )
    _write_note(
        personal,
        "Recipes.md",
        memory_id="mem-recipes",
        title="Sourdough Recipes",
        body="Hydration ratio is 74 percent.",
    )
    # Broken markdown inside hidden folder must never generate parse error warnings.
    broken_hidden = hidden_dir / "Broken.md"
    broken_hidden.write_text("---\nmemory_id: [broken\n---\n# Broken\n", encoding="utf-8")

    # Symlink inside personal pointing into hidden folder.
    symlink_in_source = personal / "DiaryLink.md"
    symlink_in_source.symlink_to(hidden_dir / "Diary.md")
    assert is_path_hidden(symlink_in_source, (hidden_dir,))

    # 1. Start without hidden_paths and sync so notes are in the index.
    open_settings = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="personal", root=personal),),
    )
    open_service = MemoryService(open_settings)
    assert open_service.sync().ok
    assert open_service.recall("mem-diary").evidence

    # 2. Restart with hidden_paths WITHOUT running sync yet.
    hidden_settings = replace(open_settings, hidden_paths=(hidden_dir, hidden_file))
    hidden_service = MemoryService(hidden_settings)

    # Recall immediately omits newly hidden notes before next sync.
    for query in ("mem-diary", "DIARY_CANARY_8821", "mem-taxes", "TAXES_CANARY_4410"):
        resp = hidden_service.recall(query)
        dumped = resp.model_dump_json(exclude={"query"})
        assert "DIARY_CANARY_8821" not in dumped
        assert "TAXES_CANARY_4410" not in dumped
        assert "mem-diary" not in dumped
        assert "mem-taxes" not in dumped

    # Visible note in the same read-only source still recalls cleanly.
    vis = hidden_service.recall("Sourdough Recipes hydration")
    assert any(item.memory_id == "mem-recipes" for item in vis.evidence)

    # memory_read refuses hidden files and symlinks (raises FileNotFoundError like missing).
    for kwargs in (
        {"path": "personal/Journal/Diary.md"},
        {"path": "personal/taxes.md"},
        {"path": "personal/DiaryLink.md"},
        {"memory_id": "mem-diary"},
        {"memory_id": "mem-taxes"},
    ):
        with pytest.raises(FileNotFoundError):
            read_memory_note(hidden_settings, **kwargs)

    # Status does not leak broken hidden file parse errors and marks index stale.
    status = hidden_service.status(include_quality=False)
    assert status.index.stale is True
    assert all("Broken.md" not in w and "Journal" not in w for w in status.warnings)

    # 3. After sync, hidden notes and broken hidden file are completely absent from index.
    sync = hidden_service.sync()
    assert sync.ok
    assert sync.index.documents == 1
    assert sync.index.parse_errors == []
    assert all("Journal" not in w and "Broken.md" not in w for w in sync.warnings)

    # FTS5 optimize + VACUUM removes residual tokens from the published snapshot file.
    from ai_memory_mcp.generation import load_current_generation

    gen = load_current_generation(hidden_settings)
    assert gen is not None
    snapshot_bytes = (hidden_settings.state_dir / gen["markdown_snapshot"]).read_bytes().lower()
    assert b"diary_canary_8821" not in snapshot_bytes
    assert b"taxes_canary_4410" not in snapshot_bytes

    idx = MemoryIndex(hidden_settings)
    assert idx.canonical_stale() is False
    assert idx.parse_errors() == []

    # 4. Removing a hidden path triggers staleness and makes the note indexable again.
    reopened = replace(open_settings, hidden_paths=(hidden_dir,))
    assert MemoryIndex(reopened).canonical_stale() is True
    reopened_service = MemoryService(reopened)
    resync = reopened_service.sync()
    assert resync.ok
    assert resync.index.documents == 2
    assert any(item.memory_id == "mem-taxes" for item in reopened_service.recall("TAXES_CANARY_4410").evidence)


def test_scan_hides_entries_when_direntry_stat_returns_zero_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows DirEntry.stat() returns st_dev=st_ino=0; scanner falls back to os.stat."""
    import contextlib
    import os as _os
    from ai_memory_mcp import index as index_mod

    vault = tmp_path / "vault"
    personal = tmp_path / "personal"
    hidden_dir = personal / "Private"
    _write_note(vault, "Public.md", memory_id="mem-pub", title="Public", body="Visible vault note.")
    _write_note(personal, "Open.md", memory_id="mem-open", title="Open", body="Visible source note.")
    _write_note(hidden_dir, "Secret.md", memory_id="mem-sec", title="Secret", body="WIN_ZERO_CANARY text.")
    settings = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="personal", root=personal),),
        hidden_paths=(hidden_dir,),
    )

    class _ZeroEntry:
        def __init__(self, entry: _os.DirEntry[str]) -> None:
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def is_symlink(self) -> bool:
            return self._entry.is_symlink()

        def is_dir(self, *, follow_symlinks: bool = True) -> bool:
            return self._entry.is_dir(follow_symlinks=follow_symlinks)

        def is_file(self, *, follow_symlinks: bool = True) -> bool:
            return self._entry.is_file(follow_symlinks=follow_symlinks)

        def stat(self, *, follow_symlinks: bool = True) -> _os.stat_result:
            st = self._entry.stat(follow_symlinks=follow_symlinks)
            vals = list(st)
            vals[1] = vals[2] = vals[3] = 0
            return _os.stat_result(
                vals,
                {
                    "st_mtime_ns": st.st_mtime_ns,
                    "st_ctime_ns": st.st_ctime_ns,
                    "st_atime_ns": st.st_atime_ns,
                },
            )

    real_scandir = _os.scandir

    @contextlib.contextmanager
    def _fake_scandir(path: str | _os.PathLike[str]):
        with real_scandir(path) as it:
            yield (_ZeroEntry(e) for e in it)

    monkeypatch.setattr(index_mod.os, "scandir", _fake_scandir)
    service = MemoryService(settings)
    sync = service.sync()
    assert sync.ok
    assert sync.index.documents == 2
    assert all(
        item.memory_id != "mem-sec"
        for item in service.recall("WIN_ZERO_CANARY Secret").evidence
    )


def test_source_root_below_hidden_folder_is_hidden_in_index_and_recall(
    tmp_path: Path,
) -> None:
    """A read-only source rooted beneath a hidden folder is hidden immediately and after sync."""
    vault = tmp_path / "vault"
    personal = tmp_path / "personal"
    hidden_dir = personal / "Private"
    sub_root = hidden_dir / "Sub"
    _write_note(vault, "Public.md", memory_id="mem-pub", title="Public", body="Visible vault note.")
    _write_note(personal, "Open.md", memory_id="mem-open", title="Open", body="Visible source note.")
    _write_note(sub_root, "Nested.md", memory_id="mem-sub", title="Nested", body="NESTED_CANARY_9911 secret.")

    # Sync once with only `sub` indexed (no hidden paths), then hide its ancestor
    # `personal/Private` and verify recall immediately hides `sub/Nested.md` before sync
    # and sync rebuilds without it.
    sub_only = _make_settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="sub", root=sub_root),),
    )
    assert MemoryService(sub_only).sync().ok

    hidden_settings = replace(
        sub_only,
        retrieval_sources=(
            MemorySource(source_id="personal", root=personal),
            MemorySource(source_id="sub", root=sub_root),
        ),
        hidden_paths=(hidden_dir,),
    )
    pre_recall = MemoryService(hidden_settings).recall("NESTED_CANARY_9911")
    assert all(item.memory_id != "mem-sub" for item in pre_recall.evidence)
    with pytest.raises(FileNotFoundError):
        read_memory_note(hidden_settings, path="sub/Nested.md")

    resync = MemoryService(hidden_settings).sync()
    assert resync.ok
    assert resync.index.documents == 2
    post_recall = MemoryService(hidden_settings).recall("NESTED_CANARY_9911")
    assert all(item.memory_id != "mem-sub" for item in post_recall.evidence)


def test_hidden_file_ids_raises_without_path_on_unreadable_stat_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-missing OSError (for example EACCES/ETIMEDOUT) stops scan/recall without leaking the path."""
    import errno
    from ai_memory_mcp.config import hidden_file_ids

    secret_dir = tmp_path / "personal" / "SecretFolderName"
    secret_dir.mkdir(parents=True)

    def _boom(self: Path, *args, **kwargs):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "stat", _boom)
    with pytest.raises(OSError) as caught:
        hidden_file_ids((secret_dir,))
    message = str(caught.value)
    assert "#1" in message
    assert "SecretFolderName" not in message
