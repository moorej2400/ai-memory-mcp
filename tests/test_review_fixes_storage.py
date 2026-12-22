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


@pytest.fixture()
def fake_trash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    trash = tmp_path / "fake-trash"
    monkeypatch.setattr(platform_paths, "trash_directory", lambda: trash)
    monkeypatch.setattr(platform_paths, "MACOS", False)
    monkeypatch.setattr(platform_paths, "WINDOWS", False)
    # Never let a test reach the real home directory.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "share"))
    return trash


def _all_files(root: Path) -> set[str]:
    # Reader leases are transient: a recall that ends releases its lease at
    # any time, so they are not part of the state that prune must keep.
    return {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not path.name.startswith(".generation-lease-")
    }


# --------------------------------------------------------------------------
# Finding 1: retention must never delete, and transient errors must not retire
# the last-good generation.


def test_automatic_retention_never_unlinks_retired_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        (archive / f"artifact-segment-old-{index}.sqlite").write_bytes(b"x" * 4096)
    # The former byte cap was smaller than one real segment.
    monkeypatch.setattr(
        generation_module, "MAX_RETIRED_GENERATION_BYTES", 1024, raising=False
    )
    unlinked: list[Path] = []
    original_unlink = Path.unlink

    def spy_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if archive in self.parents:
            unlinked.append(self)
        original_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", spy_unlink)
    result = generation_module._retire_old_generations(
        settings, legacy_keep=set(), legacy_candidates=set()
    )

    assert unlinked == []
    assert all((archive / f"artifact-segment-old-{i}.sqlite").is_file() for i in range(6))
    assert result["retired_files"] >= 6


def test_sync_moves_superseded_files_and_records_the_retirement_time(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    published = _publish(settings, 3)
    archive = settings.state_dir / "retired-generations"
    assert (archive / f"generation-{published[0]}.json").is_file()
    ledger = [
        json.loads(line)
        for line in (archive / "retirement-ledger.jsonl").read_text().splitlines()
    ]
    assert f"generation-{published[0]}.json" in {entry["name"] for entry in ledger}
    assert all(abs(entry["retired_at"] - time.time()) < 600 for entry in ledger)


def test_retirement_never_overwrites_an_earlier_retired_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "index-legacy.sqlite").write_bytes(b"first retired copy")
    stale = settings.state_dir / "index-legacy.sqlite"
    stale.write_bytes(b"second retired copy")

    generation_module._retire_old_generations(
        settings, legacy_keep=set(), legacy_candidates={stale}
    )

    contents = {path.read_bytes() for path in archive.glob("index-legacy*.sqlite")}
    assert contents == {b"first retired copy", b"second retired copy"}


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
        settings, legacy_keep=set(), legacy_candidates=set()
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
    fake_trash: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 3)
    before = _all_files(settings.state_dir)

    recent = prune_generations(settings)
    assert recent["mode"] == "dry-run"
    assert recent["candidates"] == []
    assert recent["kept_recent"]

    later = prune_generations(settings, now=time.time() + 8 * DAY)
    assert later["candidate_count"] == len(recent["kept_recent"])
    assert later["total_bytes"] == sum(item["bytes"] for item in later["candidates"])
    assert all(item["age_days"] >= 7 for item in later["candidates"])
    assert _all_files(settings.state_dir) == before
    assert not fake_trash.exists()


def test_prune_apply_moves_candidates_to_the_xdg_trash(
    tmp_path: Path,
    fake_trash: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 3)
    current = load_current_generation(settings)
    assert current is not None

    report = prune_generations(settings, apply=True, now=time.time() + 8 * DAY)

    assert report["mode"] == "trash"
    assert report["candidate_count"] > 0
    assert report["failed"] == 0
    for item in report["candidates"]:
        assert item["action"] == "moved-to-trash"
        destination = Path(item["destination"])
        assert destination.parent == fake_trash / "files"
        assert destination.exists()
        info = (fake_trash / "info" / f"{destination.name}.trashinfo").read_text()
        assert info.startswith("[Trash Info]\nPath=")
        assert "DeletionDate=" in info
    # The active generation still serves recall.
    assert load_current_generation(settings)["generation_id"] == current["generation_id"]
    assert MemoryService(settings).recall("retention record").citations


def test_prune_apply_uses_a_unique_name_in_the_macos_trash(
    tmp_path: Path,
    fake_trash: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    monkeypatch.setattr(platform_paths, "MACOS", True)
    settings = _settings(tmp_path)
    _publish(settings, 1)
    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "graph-old.json").write_text("{}", encoding="utf-8")
    fake_trash.mkdir(parents=True)
    (fake_trash / "graph-old.json").write_text("unrelated", encoding="utf-8")

    report = prune_generations(settings, apply=True, now=time.time() + 400 * DAY)

    moved = [Path(item["destination"]) for item in report["candidates"]]
    assert len(moved) == 1
    assert moved[0].parent == fake_trash
    assert moved[0].name != "graph-old.json"
    assert (fake_trash / "graph-old.json").read_text(encoding="utf-8") == "unrelated"


def test_prune_aborts_when_generation_validation_fails(
    tmp_path: Path,
    fake_trash: Path,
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
    assert not fake_trash.exists()


def test_prune_keeps_a_retired_rollback_generation_when_none_is_live(
    tmp_path: Path,
    fake_trash: Path,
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


def test_prune_reports_and_reclaims_the_legacy_vault_index_folder(
    tmp_path: Path,
    fake_trash: Path,
) -> None:
    from ai_memory_mcp.generation_prune import prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 1)
    legacy = settings.memory_root / ".ai-memory" / "indexes"
    legacy.mkdir(parents=True)
    old_file = legacy / "index-legacy.sqlite"
    old_file.write_bytes(b"y" * 2048)
    old = time.time() - 30 * DAY
    os.utime(old_file, (old, old))
    os.utime(legacy, (old, old))

    dry = prune_generations(settings)
    legacy_items = [item for item in dry["candidates"] if item["kind"] == "legacy-index-folder"]
    assert len(legacy_items) == 1
    assert legacy_items[0]["bytes"] == 2048
    assert legacy.is_dir()

    applied = prune_generations(settings, apply=True)
    assert not legacy.exists()
    destination = next(
        Path(item["destination"])
        for item in applied["candidates"]
        if item["kind"] == "legacy-index-folder"
    )
    assert (destination / "index-legacy.sqlite").read_bytes() == b"y" * 2048


def test_prune_ignores_the_vault_index_folder_when_it_is_the_state_dir(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.generation_prune import legacy_index_dir

    vault = tmp_path / "vault"
    state = vault / ".ai-memory" / "indexes"
    state.mkdir(parents=True)
    settings = Settings(memory_root=vault, state_dir=state, graph_path=tmp_path / "g.json")
    assert legacy_index_dir(settings) is None


def test_legacy_index_dir_finds_vault_indexes_when_data_dir_is_external(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import legacy_index_dir

    vault = tmp_path / "vault"
    ext = tmp_path / "ext-data"
    (vault / ".ai-memory" / "indexes").mkdir(parents=True)
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(vault))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(ext))
    settings = Settings.from_env()
    assert legacy_index_dir(settings) == vault / ".ai-memory" / "indexes"


def test_prune_on_windows_requires_the_permanent_flag(
    tmp_path: Path,
    fake_trash: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import PruneAborted, prune_generations

    settings = _settings(tmp_path)
    _publish(settings, 3)
    monkeypatch.setattr(platform_paths, "trash_directory", lambda: None)
    before = _all_files(settings.state_dir)

    with pytest.raises(PruneAborted, match="--permanent"):
        prune_generations(settings, apply=True, now=time.time() + 30 * DAY)
    assert _all_files(settings.state_dir) == before

    report = prune_generations(
        settings, apply=True, permanent=True, now=time.time() + 30 * DAY
    )
    assert report["mode"] == "permanent"
    assert report["candidate_count"] > 0
    assert all(not Path(item["path"]).exists() for item in report["candidates"])
    assert MemoryService(settings).recall("retention record").citations


def test_prune_cli_prints_candidates_and_total(
    tmp_path: Path,
    fake_trash: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ai_memory_mcp import cli

    settings = _settings(tmp_path)
    _publish(settings, 3)
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: settings))

    cli.prune_generations_main(["--min-age-days", "0"])
    output = capsys.readouterr().out
    assert output.startswith("Dry run. No file was changed.")
    assert "candidate\t" in output
    assert "Total: " in output
    assert not fake_trash.exists()

    def abort(*_args: object, **_kwargs: object) -> None:
        from ai_memory_mcp.generation_prune import PruneAborted

        raise PruneAborted("synthetic check failure")

    monkeypatch.setattr("ai_memory_mcp.generation_prune.prune_generations", abort)
    with pytest.raises(SystemExit) as stopped:
        cli.prune_generations_main([])
    assert stopped.value.code == 2


def test_retention_days_default_comes_from_constants() -> None:
    from ai_memory_mcp import constants

    assert constants.GENERATION_RETENTION_DAYS == 7.0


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
