"""Regression tests for generation retention, segment integrity, burst
fan-out after a conversation rename, and the Windows lease probe."""

from __future__ import annotations

import ctypes
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

import ai_memory_mcp.artifacts.vector_index as vector_index_module
import ai_memory_mcp.generation as generation_module
import ai_memory_mcp.platform_paths as platform_paths
import ai_memory_mcp.sync_worker as sync_worker
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactReference,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import build_artifact_vector_index
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import load_current_generation
from ai_memory_mcp.service import MemoryService

DAY = 86_400.0


# --------------------------------------------------------------------------
# Shared fixtures


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Record.md").write_text(
        "---\nmemory_id: mem-storage-record\ntitle: Storage record\n"
        "status: active\n---\n\n# Storage record\n\nThe retention record.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "legacy-graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "raw" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "raw" / "objects",
        artifact_backup_dir=tmp_path / "backups",
        log_dir=tmp_path / "logs",
        **overrides,  # type: ignore[arg-type]
    )
    migrate_artifact_db(settings)
    return settings


def _publish(settings: Settings, count: int) -> list[str]:
    service = MemoryService(settings)
    published = []
    note = settings.memory_root / "Record.md"
    for index in range(count):
        note.write_text(
            note.read_text(encoding="utf-8") + f"\nGeneration {index}.\n",
            encoding="utf-8",
        )
        result = service.sync()
        assert result.ok is True, result.errors
        published.append(str(result.generation_id))
    return published


def _all_files(root: Path) -> set[str]:
    # Reader leases are transient: a recall that ends releases its lease at
    # any time, so they are not part of the state that prune must keep.
    return {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not path.name.startswith(".generation-lease-")
    }


# --------------------------------------------------------------------------
# Automatic retention permanently deletes obsolete derived index files while
# keeping valid tiered generations and deferring on transient read errors.


def test_automatic_retention_deletes_unreferenced_legacy_retired_files(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        (archive / f"artifact-segment-20260401T12000{index}000000Z-1001.sqlite").write_bytes(b"x" * 4096)
    (archive / "retirement-ledger.jsonl").write_text('{"name":"old"}\n', encoding="utf-8")

    result = generation_module._retire_old_generations(
        settings, legacy_keep=set()
    )

    assert result["removed_files"] == 6
    assert result["removed_bytes"] == 6 * 4096
    assert result["retired_files"] == 0
    assert not archive.exists()


def test_sync_permanently_deletes_superseded_derived_files(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    published = _publish(settings, 4)
    archive = settings.state_dir / "retired-generations"
    assert not archive.exists()
    assert (settings.state_dir / f"generation-{published[0]}.json").is_file()
    assert not (settings.state_dir / f"generation-{published[1]}.json").exists()
    assert (settings.state_dir / f"generation-{published[2]}.json").is_file()
    assert (settings.state_dir / f"generation-{published[3]}.json").is_file()


def test_retention_deletes_unreferenced_derived_files_and_preserves_unknown(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    retired_stale = archive / "index-20260401T120000000000Z-1001.sqlite"
    retired_stale.write_bytes(b"first retired copy")
    (archive / "custom-note.txt").write_text("keep me", encoding="utf-8")
    stale = settings.state_dir / "index-20260401T120000000000Z-1002.sqlite"
    stale.write_bytes(b"second retired copy")

    result = generation_module._retire_old_generations(
        settings, legacy_keep=set()
    )

    assert result["removed_files"] == 2
    assert result["unknown_files"] == 1
    assert not stale.exists()
    assert not retired_stale.exists()
    assert (archive / "custom-note.txt").read_text(encoding="utf-8") == "keep me"


def test_transient_validation_error_does_not_retire_the_last_good_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    published = _publish(settings, 2)
    last_good = settings.state_dir / f"generation-{published[0]}.json"
    last_good_manifest = json.loads(last_good.read_text(encoding="utf-8"))
    original = generation_module._sqlite_metrics

    def flaky(path: Path, count_sql: str) -> dict:
        if path.name == last_good_manifest["markdown_snapshot"]:
            raise sqlite3.OperationalError("database is locked")
        return original(path, count_sql)

    monkeypatch.setattr(generation_module, "_sqlite_metrics", flaky)
    result = generation_module._retire_old_generations(
        settings, legacy_keep=set()
    )

    assert result["deferred"] is True
    assert result["removed_files"] == 0
    assert last_good.is_file()
    for key in ("markdown_snapshot", "artifact_snapshot", "graph_snapshot"):
        assert (settings.state_dir / last_good_manifest[key]).is_file()


def test_permission_error_during_validation_raises_instead_of_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    generation = load_current_generation(settings)
    assert generation is not None

    def denied(path: Path, count_sql: str) -> dict:
        raise PermissionError("synthetic sharing violation")

    monkeypatch.setattr(generation_module, "_sqlite_metrics", denied)
    with pytest.raises(generation_module.GenerationValidationError):
        generation_module._valid_generation_components(settings, generation)


def test_prune_dry_run_lists_candidates_and_changes_nothing(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 2)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    stale = archive / "graph-20260401T120000000000Z-1001.json"
    stale.write_text("{}", encoding="utf-8")
    before = _all_files(settings.state_dir)

    report = prune_generations(settings)
    assert report["mode"] == "dry-run"
    assert report["candidate_count"] == 1
    assert report["candidates"][0]["path"] == str(stale)
    assert report["total_bytes"] == stale.stat().st_size
    assert _all_files(settings.state_dir) == before


def test_prune_apply_deletes_candidates_permanently(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 2)
    current = load_current_generation(settings)
    assert current is not None
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    stale = archive / "graph-20260401T120000000000Z-1001.json"
    stale.write_text("{}", encoding="utf-8")

    report = prune_generations(settings, apply=True)

    assert report["mode"] == "apply"
    assert report["candidate_count"] == 1
    assert report["failed"] == 0
    assert report["candidates"][0]["action"] == "deleted"
    assert not stale.exists()
    assert not archive.exists()
    # The active generation still serves recall.
    assert load_current_generation(settings)["generation_id"] == current["generation_id"]
    assert MemoryService(settings).recall("retention record").citations


def test_prune_aborts_when_generation_validation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import PruneAborted, prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 3)
    before = _all_files(settings.state_dir)

    def locked(path: Path, count_sql: str) -> dict:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(generation_module, "_sqlite_metrics", locked)
    with pytest.raises(PruneAborted):
        prune_generations(settings, apply=True, now=time.time() + 30 * DAY)
    assert _all_files(settings.state_dir) == before


def test_prune_keeps_a_retired_rollback_generation_when_none_is_live(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    published = _publish(settings, 2)
    # Simulate an earlier release that retired the last good generation.
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(exist_ok=True)
    previous = settings.state_dir / f"generation-{published[0]}.json"
    manifest = json.loads(previous.read_text(encoding="utf-8"))
    current = load_current_generation(settings)
    for name in {previous.name, manifest["markdown_snapshot"], manifest["graph_snapshot"]}:
        if name not in {current["markdown_snapshot"], current["graph_snapshot"]}:
            os.rename(settings.state_dir / name, archive / name)

    report = prune_generations(settings, now=time.time() + 30 * DAY)

    protected = {Path(item["path"]).name for item in report["kept_protected"]}
    assert previous.name in protected
    assert previous.name not in {Path(item["path"]).name for item in report["candidates"]}


def test_prune_never_touches_vault_index_folder_outside_state_dir(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 1)
    other = settings.memory_root / ".ai-memory" / "indexes"
    other.mkdir(parents=True)
    user_file = other / "my-notes.txt"
    user_file.write_text("keep", encoding="utf-8")

    report = prune_generations(settings, apply=True)
    assert report["candidate_count"] == 0
    assert user_file.read_text(encoding="utf-8") == "keep"


def test_prune_cli_prints_candidates_and_total(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ai_memory_mcp import cli

    settings = _settings(tmp_path)
    _publish(settings, 2)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "graph-20260401T120000000000Z-1001.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: settings))

    cli.prune_generations_main([])
    output = capsys.readouterr().out
    assert output.startswith("Dry run. No file was changed.")
    assert "candidate\t" in output
    assert "Total: " in output

    def abort(*_args: object, **_kwargs: object) -> None:
        from ai_memory_mcp.generation_prune import PruneAborted

        raise PruneAborted("synthetic check failure")

    monkeypatch.setattr("ai_memory_mcp.generation_prune.prune_generations", abort)
    with pytest.raises(SystemExit) as stopped:
        cli.prune_generations_main([])
    assert stopped.value.code == 2


def test_retention_count_default_and_no_retention_days_constant() -> None:
    from ai_memory_mcp import constants

    assert constants.GENERATION_RETENTION_COUNT == 2
    assert not hasattr(constants, "GENERATION_RETENTION_DAYS")


# --------------------------------------------------------------------------
# Finding 2: large segment binding must not be size-only.


def _event(
    entity: str,
    external_id: str,
    text: str,
    occurred_at: str,
    *,
    title: str | None = None,
    parent: tuple[str, str] | None = None,
    source_updated_at: str | None = None,
) -> ArtifactEvent:
    return ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": "upsert",
            "external_id": external_id,
            "parent": (
                ArtifactReference(entity=parent[0], external_id=parent[1])
                if parent
                else None
            ),
            "source_updated_at": source_updated_at or occurred_at,
            "payload": ArtifactPayload(
                title=title,
                text=text,
                occurred_at=occurred_at,
                content_format="plain",
                author=(
                    {"id": "actor-a", "name": "Actor A"}
                    if entity == "message"
                    else None
                ),
            ),
        }
    )


def _batch(batch_id: str, events: list[ArtifactEvent]) -> ParsedArtifactBatch:
    return ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-01-02T12:00:00Z",
                "event_count": len(events),
            }
        ),
        events=events,
        input_sha256=(batch_id * 64)[:64],
    )


def _conversation(title: str, *, updated: str = "2026-01-02T10:00:00Z") -> ArtifactEvent:
    return _event(
        "conversation",
        "conversation-rename",
        "Conversation body",
        "2026-01-02T10:00:00Z",
        title=title,
        source_updated_at=updated,
    )


def _populate_conversation(settings: Settings, count: int = 4) -> None:
    events = [_conversation("Original planning thread")]
    for index in range(count):
        events.append(
            _event(
                "message",
                f"rename-message-{index}",
                f"Message {index} explains the orchard irrigation schedule in detail. " * 4,
                f"2026-01-02T10:{index + 1:02d}:00Z",
                parent=("conversation", "conversation-rename"),
            )
        )
    ArtifactStore(settings).apply_batch(_batch("rename-initial", events))


def _swap_same_size(segment: Path) -> None:
    status = segment.stat()
    with sqlite3.connect(segment) as connection:
        connection.execute(
            "UPDATE bursts SET text_content = upper(text_content)"
        )
        connection.commit()
    assert segment.stat().st_size == status.st_size
    os.utime(segment, ns=(status.st_atime_ns, status.st_mtime_ns))


def _clear_segment_cache() -> None:
    vector_index_module._checked_segment.cache_clear()


def test_same_size_swapped_large_segment_fails_on_cold_start(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate_conversation(artifact_settings)
    built = build_artifact_vector_index(artifact_settings)
    ArtifactStore(artifact_settings).apply_batch(
        _batch("rename-delta", [_event(
            "message", "rename-message-extra", "An extra message about the orchard. " * 4,
            "2026-01-02T11:00:00Z", parent=("conversation", "conversation-rename"),
        )])
    )
    built = build_artifact_vector_index(artifact_settings)
    snapshot = Path(built.snapshot)
    segment = vector_index_module.artifact_segment_paths(snapshot)[0]
    # Treat every segment as large, as a multi-GiB production segment is.
    monkeypatch.setattr(vector_index_module, "FAST_SEGMENT_CHECK_BYTES", 0)
    _clear_segment_cache()
    with vector_index_module._connect(snapshot, read_only=True):
        pass

    _swap_same_size(segment)
    _clear_segment_cache()
    with pytest.raises(ValueError, match="integrity"):
        with vector_index_module._connect(snapshot, read_only=True):
            pass


def test_new_manifest_records_mtime_and_sample_and_skips_full_hash(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate_conversation(artifact_settings)
    built = build_artifact_vector_index(artifact_settings)
    snapshot = Path(built.snapshot)
    with sqlite3.connect(snapshot) as connection:
        row = connection.execute(
            "SELECT path, bytes, mtime_ns, sample_sha256 FROM vector_segments"
        ).fetchone()
    segment = snapshot.parent / row[0]
    assert row[1] == segment.stat().st_size
    assert row[2] == segment.stat().st_mtime_ns
    assert len(row[3]) == 64

    monkeypatch.setattr(vector_index_module, "FAST_SEGMENT_CHECK_BYTES", 0)
    full_hashes: list[Path] = []
    original = vector_index_module._segment_full_sha256
    monkeypatch.setattr(
        vector_index_module,
        "_segment_full_sha256",
        lambda path: full_hashes.append(path) or original(path),
    )
    _clear_segment_cache()
    with vector_index_module._connect(snapshot, read_only=True):
        pass
    assert full_hashes == []

    # A new modification time with the same content needs one full hash.
    os.utime(segment, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
    _clear_segment_cache()
    with vector_index_module._connect(snapshot, read_only=True):
        pass
    assert full_hashes == [segment.resolve()]


def test_old_manifest_without_new_fields_verifies_fully_once(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _populate_conversation(artifact_settings)
    built = build_artifact_vector_index(artifact_settings)
    snapshot = Path(built.snapshot)
    # Rewrite the manifest table in the earlier four-column layout.
    with sqlite3.connect(snapshot) as connection:
        connection.executescript(
            "CREATE TABLE old_segments(ordinal INTEGER PRIMARY KEY, path TEXT NOT NULL, "
            "bytes INTEGER NOT NULL, sha256 TEXT NOT NULL);"
            "INSERT INTO old_segments SELECT ordinal, path, bytes, sha256 FROM vector_segments;"
            "DROP TABLE vector_segments;"
            "ALTER TABLE old_segments RENAME TO vector_segments;"
        )
    monkeypatch.setattr(vector_index_module, "FAST_SEGMENT_CHECK_BYTES", 0)
    full_hashes: list[Path] = []
    original = vector_index_module._segment_full_sha256
    monkeypatch.setattr(
        vector_index_module,
        "_segment_full_sha256",
        lambda path: full_hashes.append(path) or original(path),
    )
    _clear_segment_cache()
    with vector_index_module._connect(snapshot, read_only=True):
        pass
    assert len(full_hashes) == 1
    recorded = json.loads(
        (snapshot.parent / "segment-bindings.json").read_text(encoding="utf-8")
    )
    assert full_hashes[0].name in recorded["segments"]

    _clear_segment_cache()
    with vector_index_module._connect(snapshot, read_only=True):
        pass
    assert len(full_hashes) == 1

    # A same-size swap with the recorded mtime still fails.
    _swap_same_size(full_hashes[0])
    _clear_segment_cache()
    with pytest.raises(ValueError, match="integrity"):
        with vector_index_module._connect(snapshot, read_only=True):
            pass


# --------------------------------------------------------------------------
# Finding 3: a conversation rename must refresh child burst titles.


def _snapshot_titles(snapshot: Path) -> set[str]:
    with vector_index_module._connect(snapshot, read_only=True) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT parent_title FROM bursts WHERE parent_artifact_id IN "
                "(SELECT parent_artifact_id FROM representation_coverage)"
            )
        }


def test_conversation_rename_rerenders_child_bursts(artifact_settings: Settings) -> None:
    _populate_conversation(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)
    assert _snapshot_titles(Path(first.snapshot)) == {"Original planning thread"}

    ArtifactStore(artifact_settings).apply_batch(
        _batch("rename-title", [_conversation("Renamed planning thread", updated="2026-01-03T10:00:00Z")])
    )
    renamed = build_artifact_vector_index(artifact_settings)

    assert _snapshot_titles(Path(renamed.snapshot)) == {"Renamed planning thread"}
    assert renamed.bursts == first.bursts
    # The burst text has no title, so the stored vectors stay valid.
    assert renamed.embedded_updates == 0
    with vector_index_module._connect(Path(renamed.snapshot), read_only=True) as connection:
        rows = connection.execute(
            "SELECT count(*), sum(vector_blob IS NOT NULL) FROM bursts"
        ).fetchone()
    assert rows[0] == first.bursts
    assert rows[1] == first.embedded_bursts


def test_source_updated_at_only_change_does_not_reembed_children(
    artifact_settings: Settings,
) -> None:
    _populate_conversation(artifact_settings)
    first = build_artifact_vector_index(artifact_settings)

    ArtifactStore(artifact_settings).apply_batch(
        _batch("touch-only", [_conversation("Original planning thread", updated="2026-01-04T10:00:00Z")])
    )
    touched = build_artifact_vector_index(artifact_settings)

    assert touched.embedded_updates == 0
    assert _snapshot_titles(Path(touched.snapshot)) == {"Original planning thread"}
    assert touched.bursts == first.bursts


# --------------------------------------------------------------------------
# Finding 4: the lease probe must not call os.kill on Windows.


class _FakeKernel32:
    def __init__(self, *, handle: int, exit_code: int, ok: bool = True) -> None:
        self.handle = handle
        self.exit_code = exit_code
        self.ok = ok
        self.closed: list[int] = []
        self.opened: list[tuple[int, bool, int]] = []

    def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:  # noqa: N802
        self.opened.append((access, inherit, pid))
        return self.handle

    def GetExitCodeProcess(self, handle: int, reference: object) -> int:  # noqa: N802
        target = reference._obj  # type: ignore[attr-defined]
        assert isinstance(target, ctypes.c_ulong)
        target.value = self.exit_code
        return int(self.ok)

    def CloseHandle(self, handle: int) -> int:  # noqa: N802
        self.closed.append(handle)
        return 1


@pytest.mark.parametrize(
    ("handle", "exit_code", "ok", "expected"),
    [
        (7, 259, True, True),
        (7, 0, True, False),
        (7, 259, False, False),
        (0, 259, True, False),
    ],
)
def test_windows_generation_lease_probe_uses_the_win32_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    handle: int,
    exit_code: int,
    ok: bool,
    expected: bool,
) -> None:
    kernel32 = _FakeKernel32(handle=handle, exit_code=exit_code, ok=ok)
    monkeypatch.setattr(platform_paths, "WINDOWS", True)
    monkeypatch.setattr(platform_paths, "_kernel32", lambda: kernel32)

    def forbidden(*_args: object) -> None:
        raise AssertionError("os.kill terminates a process on Windows")

    monkeypatch.setattr(os, "kill", forbidden)

    assert generation_module._pid_is_running(4321) is expected
    assert sync_worker._alive(4321) is expected
    assert kernel32.opened[0] == (0x1000, False, 4321)
    if handle:
        assert kernel32.closed == [handle, handle]


def test_windows_lease_of_a_dead_process_does_not_pin_a_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    settings.state_dir.mkdir(parents=True)
    lease = settings.state_dir / ".generation-lease-old-1.json"
    lease.write_text(
        json.dumps({"generation_id": "old", "pid": 4321,
                    "created_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )
    kernel32 = _FakeKernel32(handle=0, exit_code=0)
    monkeypatch.setattr(platform_paths, "WINDOWS", True)
    monkeypatch.setattr(platform_paths, "_kernel32", lambda: kernel32)
    monkeypatch.setattr(os, "kill", lambda *_args: pytest.fail("os.kill called"))

    # The Win32 probe reports the process as exited, so the lease is stale.
    assert generation_module._active_generation_leases(settings) == set()
    assert kernel32.opened
