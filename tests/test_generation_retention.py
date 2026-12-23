"""Comprehensive tests for automatic tiered retention of derived index copies."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import generation as generation_module
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import connect_artifact_db, migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import artifact_segment_names
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import (
    RetentionCandidate,
    SECONDS_PER_DAY,
    _retire_old_generations,
    lease_current_generation,
    load_current_generation,
    select_retained_generations,
)
from ai_memory_mcp.generation_prune import prune_generations
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path, *, retention_count: int = 2) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    (vault / "Record.md").write_text(
        "---\nmemory_id: mem-retention-test\ntitle: Retention Test\nstatus: active\n---\n\n"
        "## Notes\n\nTiered retention verification note.\n",
        encoding="utf-8",
    )
    state = tmp_path / "state"
    settings = Settings(
        memory_root=vault,
        state_dir=state,
        graph_path=state / "graph.json",
        artifact_db=tmp_path / "artifacts" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifacts" / "objects",
        artifact_backup_dir=tmp_path / "artifacts" / "backups",
        log_dir=tmp_path / "logs",
        embedding_provider="hashed",
        generation_retention_count=retention_count,
    )
    migrate_artifact_db(settings)
    return settings


def _raw_batch(batch_id: str, text: str) -> ParsedArtifactBatch:
    return ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-04-01T12:00:00Z",
                "event_count": 1,
            }
        ),
        events=[
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "upsert",
                    "external_id": batch_id,
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(text=text).model_dump(mode="json"),
                }
            )
        ],
        input_sha256=(batch_id * 64)[:64],
    )


def _simulate_retention(publish_times: list[float], *, latest_count: int = 2) -> tuple[list[RetentionCandidate], int]:
    kept: list[RetentionCandidate] = []
    max_kept = 0
    for index, ts in enumerate(publish_times):
        kept.append(
            RetentionCandidate(
                generation_id=f"gen-{index:06d}",
                published_at=ts,
            )
        )
        kept = select_retained_generations(kept, ts, latest_count=latest_count)
        max_kept = max(max_kept, len(kept))
    return kept, max_kept


def _file_contains(path: Path, text: str) -> bool:
    try:
        return path.is_file() and text.encode() in path.read_bytes()
    except FileNotFoundError:  # A background step removed a lease or a temporary file.
        return False


# --------------------------------------------------------------------------
# Simulated-clock tests for the tiered window retention rule.


def test_simulated_clock_ten_minute_syncs_for_90_days() -> None:
    step = 600.0
    publish_times = [index * step for index in range(90 * 24 * 6 + 1)]
    kept: list[RetentionCandidate] = []
    max_kept = 0
    day_empty_start: float | None = None
    week_empty_start: float | None = None
    longest_day_empty = 0.0
    longest_week_empty = 0.0
    for index, ts in enumerate(publish_times):
        kept.append(RetentionCandidate(f"gen-{index:06d}", ts))
        kept = select_retained_generations(kept, ts, latest_count=2)
        max_kept = max(max_kept, len(kept))
        assert len(kept) <= 6
        ages = [(ts - item.published_at) / SECONDS_PER_DAY for item in kept]
        if ts >= 3 * SECONDS_PER_DAY:
            if any(1.0 <= age < 7.0 for age in ages):
                day_empty_start = None
            else:
                day_empty_start = ts if day_empty_start is None else day_empty_start
                longest_day_empty = max(longest_day_empty, (ts - day_empty_start) / SECONDS_PER_DAY)
        if ts >= 10 * SECONDS_PER_DAY:
            if any(7.0 <= age < 30.0 for age in ages):
                week_empty_start = None
            else:
                week_empty_start = ts if week_empty_start is None else week_empty_start
                longest_week_empty = max(longest_week_empty, (ts - week_empty_start) / SECONDS_PER_DAY)
        if ts >= 40 * SECONDS_PER_DAY:
            assert any(age >= 30.0 for age in ages)

    assert max_kept <= 6
    assert longest_day_empty <= 0.91
    assert longest_week_empty <= 4.61
    now = publish_times[-1]
    ages_days = [round((now - item.published_at) / SECONDS_PER_DAY, 3) for item in kept]
    assert ages_days[0] == 0.0
    assert ages_days[1] == round(600.0 / SECONDS_PER_DAY, 3)


def test_simulated_clock_daily_syncs_for_90_days() -> None:
    publish_times = [day * SECONDS_PER_DAY for day in range(91)]
    kept, max_kept = _simulate_retention(publish_times)
    now = publish_times[-1]
    ages_days = [round((now - item.published_at) / SECONDS_PER_DAY, 3) for item in kept]

    assert max_kept <= 6
    assert len(kept) <= 6
    assert ages_days[0] == 0.0
    assert ages_days[1] == 1.0
    assert any(1.0 <= age < 7.0 for age in ages_days)
    assert any(7.0 <= age < 30.0 for age in ages_days)
    assert any(age >= 30.0 for age in ages_days)


def test_simulated_clock_three_week_gap_preserves_history_and_recovers_windows() -> None:
    # Daily syncs for 45 days, then a 21-day gap, then one sync right after
    # the gap, then 24 more daily syncs.
    before_gap = [day * SECONDS_PER_DAY for day in range(45)]
    right_after_gap = before_gap + [(45 + 21) * SECONDS_PER_DAY]
    kept_gap, max_gap = _simulate_retention(right_after_gap)
    now_gap = right_after_gap[-1]
    ages_gap = [round((now_gap - item.published_at) / SECONDS_PER_DAY, 3) for item in kept_gap]

    assert max_gap <= 6
    assert ages_gap[0] == 0.0
    # History before the 3-week gap survives in [7, 30) and [30, inf).
    assert any(21.0 <= age < 30.0 for age in ages_gap)
    assert any(age >= 30.0 for age in ages_gap)

    full = before_gap + [(45 + 21 + day) * SECONDS_PER_DAY for day in range(25)]
    kept_end, max_end = _simulate_retention(full)
    now_end = full[-1]
    ages_end = [round((now_end - item.published_at) / SECONDS_PER_DAY, 3) for item in kept_end]

    assert max_end <= 6
    assert ages_end[0] == 0.0
    assert ages_end[1] == 1.0
    assert any(1.0 < age < 7.0 for age in ages_end)
    assert any(7.0 <= age < 30.0 for age in ages_end)
    assert any(age >= 30.0 for age in ages_end)


def test_select_retained_generations_future_clock_does_not_displace_real_latest() -> None:
    now = 100 * SECONDS_PER_DAY
    candidates = [
        RetentionCandidate("future-1", now + 365 * SECONDS_PER_DAY),
        RetentionCandidate("future-2", now + 366 * SECONDS_PER_DAY),
        RetentionCandidate("current", now),
        RetentionCandidate("prev-real", now - 3600.0),
        RetentionCandidate("two-days", now - 2 * SECONDS_PER_DAY),
        RetentionCandidate("ten-days", now - 10 * SECONDS_PER_DAY),
        RetentionCandidate("forty-days", now - 40 * SECONDS_PER_DAY),
    ]
    selected = select_retained_generations(candidates, now, latest_count=2)
    ids = {item.generation_id for item in selected}
    assert {"current", "prev-real", "two-days", "ten-days", "forty-days"} <= ids
    assert "future-1" not in ids
    assert "future-2" not in ids


# --------------------------------------------------------------------------
# End-to-end filesystem & redaction / safety tests.


def test_first_run_cleans_up_300_legacy_retired_files_permanently(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = MemoryService(settings)
    assert service.sync().ok is True

    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    for index in range(300):
        (archive / f"artifact-segment-20260401T120000{index:06d}Z-1001.sqlite").write_bytes(b"s" * 512)
    (archive / "retirement-ledger.jsonl").write_text('{"name":"old"}\n', encoding="utf-8")

    note = settings.memory_root / "Record.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nCleanup pass.\n", encoding="utf-8")
    result = service.sync()

    assert result.ok is True
    assert result.retention_removed_files == 300
    assert result.retention_removed_bytes == 300 * 512
    assert not archive.exists()
    assert service.recall("Tiered retention").citations


def test_redaction_excludes_pre_redaction_generations_at_any_age(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    secret = "SECRETXYZ_REDACTION_MARKER_991"
    conv_batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "conv-batch",
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-04-01T12:00:00Z",
                "event_count": 3,
            }
        ),
        events=[
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "conversation",
                    "operation": "upsert",
                    "external_id": "conv-1",
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(title="Chat").model_dump(mode="json"),
                }
            ),
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "upsert",
                    "external_id": "safe-msg",
                    "parent": {"entity": "conversation", "external_id": "conv-1"},
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(text="Harmless note about cranes.").model_dump(mode="json"),
                }
            ),
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "upsert",
                    "external_id": "secret-msg",
                    "parent": {"entity": "conversation", "external_id": "conv-1"},
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(text=f"Private {secret} password.").model_dump(mode="json"),
                }
            ),
        ],
        input_sha256=("c" * 64),
    )
    store.apply_batch(conv_batch)
    service = MemoryService(settings)

    # Publish 3 generations before redaction and backdate them into day/week/month windows.
    pre_ids: list[str] = []
    base = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    backdate_days = [40, 14, 3]
    for index, days in enumerate(backdate_days):
        note = settings.memory_root / "Record.md"
        note.write_text(note.read_text(encoding="utf-8") + f"\nPre {index}.\n", encoding="utf-8")
        res = service.sync()
        assert res.ok is True
        gid = str(res.generation_id)
        pre_ids.append(gid)
        manifest_path = settings.state_dir / f"generation-{gid}.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["published_at"] = (base - timedelta(days=days)).isoformat()
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    # Verify the secret text was indexed in state_dir before redaction.
    assert any(
        secret.encode() in p.read_bytes()
        for p in settings.state_dir.rglob("*")
        if p.is_file()
    )

    # Apply a real redaction event via ArtifactStore.
    redact_batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "secret-msg-redact",
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-04-02T12:00:00Z",
                "event_count": 1,
            }
        ),
        events=[
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "redact",
                    "external_id": "secret-msg",
                    "parent": {"entity": "conversation", "external_id": "conv-1"},
                    "source_updated_at": "2026-04-02T12:00:00Z",
                    "payload": {"reason": "privacy request"},
                }
            )
        ],
        input_sha256=("r" * 64),
    )
    store.apply_batch(redact_batch)

    # Sync after redaction: every pre-redaction generation (3d, 14d, 40d) must be deleted.
    post = service.sync()
    assert post.ok is True
    for gid in pre_ids:
        assert not (settings.state_dir / f"generation-{gid}.json").exists()
    assert (settings.state_dir / f"generation-{post.generation_id}.json").is_file()
    # Secret bytes must be absent from every file remaining in state_dir.
    leaks = [
        str(p.relative_to(settings.state_dir))
        for p in settings.state_dir.rglob("*")
        if _file_contains(p, secret)
    ]
    assert leaks == []


def test_stale_compaction_segment_is_deleted_after_redaction(tmp_path: Path) -> None:
    from ai_memory_mcp.artifacts import vector_index as vector_index_module

    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    secret = "SECRETXYZ_COMPACT_LEAK_772"
    conv_batch = ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "c-comp",
                "source": "chat-source",
                "source_instance": "workspace",
                "observed_at": "2026-04-01T12:00:00Z",
                "event_count": 3,
            }
        ),
        events=[
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "conversation",
                    "operation": "upsert",
                    "external_id": "c1",
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(title="Chat").model_dump(mode="json"),
                }
            ),
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "upsert",
                    "external_id": "m1",
                    "parent": {"entity": "conversation", "external_id": "c1"},
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(text="Harmless apple text.").model_dump(mode="json"),
                }
            ),
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "upsert",
                    "external_id": "m2",
                    "parent": {"entity": "conversation", "external_id": "c1"},
                    "source_updated_at": "2026-04-01T12:00:00Z",
                    "payload": ArtifactPayload(text=f"Secret {secret} text.").model_dump(mode="json"),
                }
            ),
        ],
        input_sha256=("a" * 64),
    )
    store.apply_batch(conv_batch)
    service = MemoryService(settings)
    assert service.sync().ok is True

    redact = ParsedArtifactBatch(
        manifest=conv_batch.manifest.model_copy(update={"batch_id": "r-comp", "event_count": 1}),
        events=[
            ArtifactEvent.model_validate(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "message",
                    "operation": "redact",
                    "external_id": "m2",
                    "parent": {"entity": "conversation", "external_id": "c1"},
                    "source_updated_at": "2026-04-02T12:00:00Z",
                    "payload": {"reason": "privacy"},
                }
            )
        ],
        input_sha256=("b" * 64),
    )
    with lease_current_generation(settings) as leased:
        assert leased is not None
        store.apply_batch(redact)
        assert service.sync().ok is True
        vector_index_module._compact_segments(settings, settings.state_dir / leased["artifact_snapshot"])

    # Once the lease ends, the next sync must delete both the old segment and the stale compacted segment.
    note = settings.memory_root / "Record.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nPost compact.\n", encoding="utf-8")
    assert service.sync().ok is True
    leaks = [
        str(p.relative_to(settings.state_dir))
        for p in settings.state_dir.rglob("*")
        if _file_contains(p, secret)
    ]
    assert leaks == []


def test_unreadable_artifact_db_raises_validation_error_for_redaction_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    assert MemoryService(settings).sync().ok is True

    def broken_connect(*_args: object, **_kwargs: object) -> object:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(generation_module, "connect_artifact_db", broken_connect)
    with pytest.raises(generation_module.GenerationValidationError):
        generation_module._latest_redaction_revision(settings)


def test_shared_artifact_segments_survive_when_obsolete_generation_is_deleted(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    store = ArtifactStore(settings)
    store.apply_batch(_raw_batch("seg-msg-1", "First artifact burst for shared segment test."))
    service = MemoryService(settings)

    published: list[str] = []
    for index in range(4):
        note = settings.memory_root / "Record.md"
        note.write_text(note.read_text(encoding="utf-8") + f"\nSeg update {index}.\n", encoding="utf-8")
        res = service.sync()
        assert res.ok is True
        published.append(str(res.generation_id))

    # published[1] was deleted, while published[0], [2], [3] remain and share segments.
    assert not (settings.state_dir / f"generation-{published[1]}.json").exists()
    for gid in (published[0], published[2], published[3]):
        manifest = json.loads(
            (settings.state_dir / f"generation-{gid}.json").read_text(encoding="utf-8")
        )
        artifact_snap = settings.state_dir / manifest["artifact_snapshot"]
        assert artifact_snap.is_file()
        for seg_name in artifact_segment_names(artifact_snap):
            assert (settings.state_dir / seg_name).is_file()


def test_unreadable_segment_list_deletes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    ArtifactStore(settings).apply_batch(_raw_batch("seg-err", "Segment list check."))
    service = MemoryService(settings)
    assert service.sync().ok is True
    stale = settings.state_dir / "artifact-segment-orphan.sqlite"
    stale.write_bytes(b"orphan segment")

    def broken_segments(_path: Path) -> list[str]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(
        "ai_memory_mcp.artifacts.vector_index.artifact_segment_names",
        broken_segments,
    )
    result = _retire_old_generations(settings, legacy_keep=set())

    assert result["deferred"] is True
    assert result["removed_files"] == 0
    assert stale.is_file()


def test_symlinks_and_unknown_files_are_never_deleted_and_are_counted(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = MemoryService(settings)
    assert service.sync().ok is True

    outside = tmp_path / "outside-precious.sqlite"
    outside.write_bytes(b"must never be deleted")
    # Even a symlink matching a derived filename pattern must not be followed or deleted.
    symlink_derived = settings.state_dir / "index-20260401T120000000000Z-1001.sqlite"
    symlink_derived.symlink_to(outside)
    unknown_state = settings.state_dir / "notes-export.txt"
    unknown_state.write_text("user file", encoding="utf-8")
    # User-named files that resemble derived prefixes must never be deleted.
    user_backup = settings.state_dir / "index-before-upgrade.sqlite"
    user_backup.write_text("user copy", encoding="utf-8")
    user_export = settings.state_dir / "graph-my-export.json"
    user_export.write_text("{}", encoding="utf-8")

    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    symlink_retired = archive / "graph-20260401T120000000000Z-1002.json"
    symlink_retired.symlink_to(outside)
    unknown_retired = archive / "extra.dat"
    unknown_retired.write_bytes(b"extra")
    real_stale = archive / "graph-20260401T120000000000Z-1003.json"
    real_stale.write_text("{}", encoding="utf-8")

    result = _retire_old_generations(settings, legacy_keep=set())

    assert result["removed_files"] == 1
    assert not real_stale.exists()
    assert result["unknown_files"] == 6
    assert outside.read_bytes() == b"must never be deleted"
    assert symlink_derived.is_symlink()
    assert symlink_retired.is_symlink()
    assert unknown_state.is_file()
    assert user_backup.is_file()
    assert user_export.is_file()
    assert unknown_retired.is_file()
    # Canonical files outside state_dir are untouched.
    assert (settings.memory_root / "Record.md").is_file()
    assert settings.artifact_db.is_file()


def test_retention_runs_deletion_outside_retention_lock_and_tolerates_unlink_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    service = MemoryService(settings)
    assert service.sync().ok is True

    stale_ok = settings.state_dir / "graph-20260401T120000000001Z-1001.json"
    stale_ok.write_text("{}", encoding="utf-8")
    stale_fail = settings.state_dir / "graph-20260401T120000000002Z-1002.json"
    stale_fail.write_text("{}", encoding="utf-8")

    lock_held = False
    observed_lock_during_unlink: list[bool] = []
    original_file_lock = generation_module.file_lock
    original_unlink = Path.unlink

    from contextlib import contextmanager

    @contextmanager
    def tracked_lock(path: Path, timeout: float):
        nonlocal lock_held
        is_retention_lock = path.name == "generation-retention.lock"
        with original_file_lock(path, timeout) as wait_ms:
            if is_retention_lock:
                lock_held = True
            try:
                yield wait_ms
            finally:
                if is_retention_lock:
                    lock_held = False

    def tracked_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self in (stale_ok, stale_fail):
            observed_lock_during_unlink.append(lock_held)
        if self == stale_fail:
            raise PermissionError("synthetic file lock")
        original_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(generation_module, "file_lock", tracked_lock)
    monkeypatch.setattr(Path, "unlink", tracked_unlink)

    note = settings.memory_root / "Record.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nNon-blocking check.\n", encoding="utf-8")
    res = service.sync()

    assert res.ok is True
    assert not stale_ok.exists()
    assert stale_fail.is_file()
    assert observed_lock_during_unlink == [False, False]


def test_crash_mid_deletion_leaves_kept_generations_valid_and_next_sync_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(_settings(tmp_path), generation_retention_count=4)
    service = MemoryService(settings)
    gids: list[str] = []
    for index in range(4):
        note = settings.memory_root / "Record.md"
        note.write_text(note.read_text(encoding="utf-8") + f"\nCrash {index}.\n", encoding="utf-8")
        res = service.sync()
        assert res.ok is True
        gids.append(str(res.generation_id))

    # Drop retention_count to 2 so gids[1] is obsolete. Simulate crash after deleting
    # only the obsolete manifest (manifests are deleted first).
    reduced = replace(settings, generation_retention_count=2)
    obsolete_manifest = settings.state_dir / f"generation-{gids[1]}.json"
    obsolete_payload = json.loads(obsolete_manifest.read_text(encoding="utf-8"))
    obsolete_graph = settings.state_dir / obsolete_payload["graph_snapshot"]
    original_unlink = Path.unlink
    deleted_one = False

    def crash_after_first(self: Path, *args: object, **kwargs: object) -> None:
        nonlocal deleted_one
        if self == obsolete_manifest:
            original_unlink(self, *args, **kwargs)  # type: ignore[arg-type]
            deleted_one = True
            return
        if deleted_one and self.parent == settings.state_dir:
            raise OSError("simulated mid-deletion crash")
        original_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", crash_after_first)
    partial = _retire_old_generations(reduced, legacy_keep=set())
    assert not obsolete_manifest.exists()
    assert obsolete_graph.is_file()
    assert partial["removal_errors"] >= 1

    # All kept generations remain intact and recall works.
    monkeypatch.undo()
    assert MemoryService(reduced).recall("Tiered retention").citations
    # Next retention pass cleans up the leftover unreferenced snapshots.
    cleanup = _retire_old_generations(reduced, legacy_keep=set())
    assert not obsolete_graph.exists()
    assert cleanup["removed_files"] >= 1
    assert cleanup["removal_errors"] == 0


def test_prune_dry_run_and_apply_cover_retired_and_ignore_vault_folder(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = MemoryService(settings)
    assert service.sync().ok is True

    archive = settings.state_dir / "retired-generations"
    archive.mkdir(parents=True, exist_ok=True)
    stale = archive / "graph-20260401T120000000000Z-1001.json"
    stale.write_text("{}", encoding="utf-8")

    legacy = settings.memory_root / ".ai-memory" / "indexes"
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "index-old.sqlite").write_bytes(b"z" * 1024)

    dry = prune_generations(settings)
    assert dry["mode"] == "dry-run"
    assert dry["candidate_count"] == 1
    assert stale.is_file()
    assert legacy.is_dir()

    applied = prune_generations(settings, apply=True)
    assert applied["mode"] == "apply"
    assert applied["candidate_count"] == 1
    assert applied["failed"] == 0
    assert not stale.exists()
    assert not archive.exists()
    assert legacy.is_dir()
