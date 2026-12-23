from __future__ import annotations

import io
import json
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp import sync_worker
from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.vector_index import (
    artifact_segment_paths,
    current_artifact_index_path,
    schedule_artifact_compaction,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import refresh_generation
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import remember_slice


def _make_settings(root: Path) -> Settings:
    vault = root / "vault"
    state = root / "state"
    data = root / "data"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=state,
        graph_path=state / "graph.json",
        artifact_db=data / "artifacts.sqlite3",
        artifact_objects_dir=data / "objects",
        artifact_backup_dir=data / "backups",
        log_dir=data / "logs",
        embedding_provider="hashed",
        reranker="none",
    )
    migrate_artifact_db(settings)
    return settings


def _ingest_events(
    settings: Settings,
    batch_id: str,
    observed_at: str,
    events: list[dict[str, object]],
) -> None:
    lines = [
        json.dumps(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": "chat",
                "source_instance": "team-a",
                "observed_at": observed_at,
                "event_count": len(events),
            }
        )
    ]
    for event in events:
        lines.append(
            json.dumps(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    **event,
                }
            )
        )
    batch = read_artifact_batch(io.BytesIO(("\n".join(lines) + "\n").encode("utf-8")))
    ingest_artifact_batch(settings, batch)


def _single_message_stream(text: str) -> io.BytesIO:
    lines = [
        json.dumps(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "batch-text-01",
                "source": "chat",
                "source_instance": "team-1",
                "observed_at": "2026-05-01T10:00:00Z",
                "event_count": 1,
            }
        ),
        json.dumps(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "operation": "upsert",
                "entity": "message",
                "external_id": "msg-1",
                "payload": {"text": text},
            }
        ),
    ]
    return io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))


# ---------------------------------------------------------------------------
# Item 3: Redacted artifact text must not remain in active segments
# ---------------------------------------------------------------------------


def test_redacted_artifact_text_scrubbed_from_active_segments(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    remember_slice(settings, claim="Service alpha runs on port 8080.", topic="Alpha Service")
    phrase = "RedactedUniquePhraseRaspberry991"

    _ingest_events(
        settings,
        "b1",
        "2026-12-01T10:00:00Z",
        [
            {
                "entity": "conversation",
                "external_id": "conv-1",
                "operation": "upsert",
                "source_updated_at": "2026-12-01T10:00:00Z",
                "payload": {"title": "Infra Sync"},
            },
            {
                "entity": "message",
                "external_id": "msg-1",
                "operation": "upsert",
                "source_updated_at": "2026-12-01T10:01:00Z",
                "parent": {"entity": "conversation", "external_id": "conv-1"},
                "payload": {
                    "author": {"id": "u1", "name": "Alice"},
                    "occurred_at": "2026-12-01T10:01:00Z",
                    "text": "Normal message about staging deploys.",
                },
            },
            {
                "entity": "message",
                "external_id": "msg-2",
                "operation": "upsert",
                "source_updated_at": "2026-12-01T10:02:00Z",
                "parent": {"entity": "conversation", "external_id": "conv-1"},
                "payload": {
                    "author": {"id": "u2", "name": "Bob"},
                    "occurred_at": "2026-12-01T10:02:00Z",
                    "text": f"{phrase} runs on Mondays.",
                },
            },
        ],
    )
    refresh_generation(settings)

    # Redact msg-2 and sync.
    _ingest_events(
        settings,
        "b2",
        "2026-12-01T11:00:00Z",
        [
            {
                "entity": "message",
                "external_id": "msg-2",
                "operation": "redact",
                "source_updated_at": "2026-12-01T11:00:00Z",
                "payload": {"reason": "privacy request"},
            }
        ],
    )
    refresh_generation(settings)

    def _assert_no_redacted_phrase_in_active_segments() -> None:
        current = current_artifact_index_path(settings)
        assert current is not None
        segments = artifact_segment_paths(current)
        assert segments
        for seg in segments:
            with sqlite3.connect(seg) as conn:
                count = conn.execute(
                    "SELECT count(*) FROM bursts WHERE text_content LIKE ?",
                    (f"%{phrase}%",),
                ).fetchone()[0]
                assert count == 0, f"Redacted phrase leaked in active segment {seg.name}"

    _assert_no_redacted_phrase_in_active_segments()
    # Immediately after the post-redaction sync, no active artifact-segment file
    # in state_dir may still contain the redacted phrase.
    for seg in settings.state_dir.glob("artifact-segment-*.sqlite"):
        with sqlite3.connect(seg) as conn:
            count = conn.execute(
                "SELECT count(*) FROM bursts WHERE text_content LIKE ?",
                (f"%{phrase}%",),
            ).fetchone()[0]
            assert count == 0, f"Redacted phrase leaked immediately in state_dir segment {seg.name}"

    # Follow-up syncs must also never reintroduce or retain pre-redaction segments.
    for idx in range(3, 8):
        _ingest_events(
            settings,
            f"b{idx}",
            f"2026-12-0{idx}T10:00:00Z",
            [
                {
                    "entity": "message",
                    "external_id": f"msg-{idx}",
                    "operation": "upsert",
                    "source_updated_at": f"2026-12-0{idx}T10:00:00Z",
                    "parent": {"entity": "conversation", "external_id": "conv-1"},
                    "payload": {
                        "author": {"id": "u1", "name": "Alice"},
                        "occurred_at": f"2026-12-0{idx}T10:00:00Z",
                        "text": f"Follow-up message number {idx} about deployment.",
                    },
                }
            ],
        )
        refresh_generation(settings)
        schedule_artifact_compaction(settings, synchronous=True)
        _assert_no_redacted_phrase_in_active_segments()

    service = MemoryService(settings)
    recall = service.recall(phrase)
    assert all(phrase not in ev.text for ev in recall.evidence)
    # Also verify no active artifact-segment-*.sqlite in state_dir still holds the phrase
    # after generation retention rotates older segments.
    for seg in settings.state_dir.glob("artifact-segment-*.sqlite"):
        with sqlite3.connect(seg) as conn:
            count = conn.execute(
                "SELECT count(*) FROM bursts WHERE text_content LIKE ?",
                (f"%{phrase}%",),
            ).fetchone()[0]
            assert count == 0, f"Redacted phrase leaked in state_dir segment {seg.name}"


def test_redaction_invalidates_cached_compaction_segment(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    phrase = "CompactedSecretPhraseKiwi772"

    _ingest_events(
        settings,
        "b1",
        "2026-12-01T10:00:00Z",
        [
            {
                "entity": "conversation",
                "external_id": "conv-1",
                "operation": "upsert",
                "source_updated_at": "2026-12-01T10:00:00Z",
                "payload": {"title": "Compaction Room"},
            },
            {
                "entity": "message",
                "external_id": "msg-secret",
                "operation": "upsert",
                "source_updated_at": "2026-12-01T10:01:00Z",
                "parent": {"entity": "conversation", "external_id": "conv-1"},
                "payload": {
                    "author": {"id": "u1", "name": "Alice"},
                    "occurred_at": "2026-12-01T10:01:00Z",
                    "text": f"{phrase} is scheduled for rotation.",
                },
            },
        ],
    )
    refresh_generation(settings)
    schedule_artifact_compaction(settings, synchronous=True)

    # Trigger enough deltas to produce artifact-compaction.json containing the phrase.
    for idx in range(2, 6):
        _ingest_events(
            settings,
            f"b{idx}",
            f"2026-12-0{idx}T10:00:00Z",
            [
                {
                    "entity": "message",
                    "external_id": f"msg-{idx}",
                    "operation": "upsert",
                    "source_updated_at": f"2026-12-0{idx}T10:00:00Z",
                    "parent": {"entity": "conversation", "external_id": "conv-1"},
                    "payload": {
                        "author": {"id": "u1", "name": "Alice"},
                        "occurred_at": f"2026-12-0{idx}T10:00:00Z",
                        "text": f"Regular message {idx}.",
                    },
                }
            ],
        )
        refresh_generation(settings)
        schedule_artifact_compaction(settings, synchronous=True)

    assert (settings.state_dir / "artifact-compaction.json").is_file()

    # Redact the message and sync.
    _ingest_events(
        settings,
        "b-redact",
        "2026-12-09T10:00:00Z",
        [
            {
                "entity": "message",
                "external_id": "msg-secret",
                "operation": "redact",
                "source_updated_at": "2026-12-09T10:00:00Z",
                "payload": {"reason": "privacy request"},
            }
        ],
    )
    refresh_generation(settings)
    schedule_artifact_compaction(settings, synchronous=True)

    current = current_artifact_index_path(settings)
    assert current is not None
    for seg in artifact_segment_paths(current):
        with sqlite3.connect(seg) as conn:
            count = conn.execute(
                "SELECT count(*) FROM bursts WHERE text_content LIKE ?",
                (f"%{phrase}%",),
            ).fetchone()[0]
            assert count == 0

    # Compaction cache must not still pin the pre-redaction compacted segment.
    cached = json.loads((settings.state_dir / "artifact-compaction.json").read_text(encoding="utf-8"))
    assert cached.get("compacted_segment") in (None, "")


# ---------------------------------------------------------------------------
# Item 12: Benign URLs and prose must not be false-positive rejected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "See the docs at https://example.com/docs?code=200 for status codes",
        "Check https://example.com/search?key=architecture",
        "Status filter https://example.com/issues?code=E_TIMEOUT&page=2",
        "Summary:\ntoken: we ran out of tokens in the rate limiter",
        "Notes:\ncookie: SameSite=Lax is default in Chrome",
        "Discussion:\nsecret: Santa gift exchange next Friday",
        "FAQ:\npassword: must be at least 12 characters",
        "We discussed password rotation policy today.",
        "See https://example.com/catalog?sr=books&sp=2&sv=latest",
        "cookie: SameSite=None; Secure is required for cross-site cookies",
        "https://example.com/docs?key=v2",
        "https://example.com/docs?code=utf8",
        "Notes:\ntoken: expired after 15m in staging",
        "FAQ:\npassword: must support UTF8 characters",
        "Notes:\nsecret: rotated in v2 release",
    ],
)
def test_benign_urls_and_prose_are_accepted(text: str) -> None:
    parsed = read_artifact_batch(_single_message_stream(text))
    assert len(parsed.events) == 1
    assert parsed.events[0].payload.text == text


@pytest.mark.parametrize(
    "text",
    [
        "Leaked link https://storage.example.invalid/blob?sv=2024-05-04&sp=r&se=2026-12-31T00:00:00Z&sig=AbCdEfGhIjKlMnOpQrStUvWxYz0123456789%3D",
        "Function URL https://func.example.invalid/api/run?code=AbCdEfGhIjKlMnOpQrStUvWxYz0123456789==",
        "API URL https://api.example.invalid/v1/data?key=" + "AIza" + "SyD-0123456789abcdefGHIJKLMNOPQRST",
        "password=hunter2!9x",
        "api_key: " + "sk-" + "live-0123456789abcdef",
        "Authorization: Bearer " + "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def",
        "Cookie: session_id=abc123def456ghi789",
        "secret: s3cr3t_val_998877",
        "Cookie: session_id=abc123def456ghi789; theme=dark; lang=en",
        "Cookie: sid=1234; theme=dark; lang=en",
        "secret: " + "sk-" + "live-0123456789abcdef do not share this key",
        "password: hunter two",
        "password: secret123 is the db password for staging",
        "password: use hunter2 for staging login",
        'Config: {"api_key": "correcthorse"} is used by the staging service',
        'Paste: {"password": "correct horse battery staple"}',
        'password: "correct horse battery staple"',
        "api_key: 1234567890123456 is the pin",
        "token: " + "sk_test_" + "abcdefghijk is active now",
        "https://func.example.com/run?code=AbCdEfGhIjKlMnOpQrSt",
        "https://api.example.com/v1?key=0123456789012345",
        "https://api.example.com/v1?code=" + "sk_live_" + "abcdefghij",
    ],
)
def test_real_secret_shapes_are_accepted_as_received(text: str) -> None:
    parsed = read_artifact_batch(_single_message_stream(text))
    assert len(parsed.events) == 1
    assert parsed.events[0].payload.text == text


# ---------------------------------------------------------------------------
# Item 13: Torn sync-jobs.jsonl tail recovery & no sync-job-*.json leftovers
# ---------------------------------------------------------------------------


def test_torn_trailing_journal_line_is_ignored_when_valid_history_exists(
    benchmark_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = replace(benchmark_settings, state_dir=tmp_path / "jobs")
    _, journal = sync_worker._paths(settings)
    journal.parent.mkdir(parents=True, exist_ok=True)

    valid_job = {
        "schema": "ai-memory/sync-job@1",
        "job": {
            "job_id": "a" * 32,
            "state": "completed",
            "stage": "finished",
            "queued_at": "2026-12-01T10:00:00+00:00",
            "finished_at": "2026-12-01T10:00:05+00:00",
            "deadline_at": "2026-12-01T10:05:00+00:00",
            "coalesced": False,
            "pending_refresh": False,
        },
        "queued_epoch": 1700000000.0,
        "deadline_epoch": 1700000300.0,
        "pid": 12345,
    }
    # Valid completed record followed by a torn/unterminated trailing line.
    journal.write_bytes(
        (json.dumps(valid_job, separators=(",", ":")) + "\n").encode("utf-8")
        + b'{"schema":"ai-memory/sync-job@1","job":{"job_id":"bbb'
    )

    status = sync_worker.sync_job_status(settings)
    assert status is not None
    assert status.job_id == "a" * 32
    assert status.state == "completed"

    # Lookup by specific job_id also ignores the torn trailing line.
    by_id = sync_worker.sync_job_status(settings, job_id="a" * 32)
    assert by_id is not None and by_id.job_id == "a" * 32
    assert sync_worker.sync_job_status(settings, job_id="f" * 32) is None

    class Child:
        pid = os.getpid()
        stdin = None

    monkeypatch.setattr(sync_worker.subprocess, "Popen", lambda *args, **kwargs: Child())
    new_job = sync_worker.enqueue_sync(settings)
    assert new_job.state == "queued"
    assert new_job.job_id != "a" * 32


def test_torn_single_line_journal_recovers_to_none_and_allows_enqueue(
    benchmark_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = replace(benchmark_settings, state_dir=tmp_path / "jobs")
    _, journal = sync_worker._paths(settings)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_bytes(b'{"schema":"ai-memory/sync-job@1","job":{"job_id":"abc"')

    assert sync_worker.sync_job_status(settings) is None

    class Child:
        pid = os.getpid()
        stdin = None

    monkeypatch.setattr(sync_worker.subprocess, "Popen", lambda *args, **kwargs: Child())
    job = sync_worker.enqueue_sync(settings)
    assert job.state == "queued"


def test_enqueue_sync_creates_no_per_job_envelope_files_on_disk(
    benchmark_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(
        benchmark_settings,
        state_dir=tmp_path / "indexes",
        artifact_db=tmp_path / "raw" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "raw" / "objects",
        artifact_backup_dir=tmp_path / "backups",
        log_dir=tmp_path / "logs",
    )
    migrate_artifact_db(settings)

    for _ in range(2):
        job = sync_worker.enqueue_sync(settings)
        assert job.state == "queued"
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            current = sync_worker.sync_job_status(settings, job.job_id)
            if current is not None and current.state in ("completed", "failed"):
                break
            time.sleep(0.02)
        else:
            pytest.fail("Sync worker did not finish in time")
        assert current.state == "completed", current.error
        assert current.result is not None and current.result.ok

    leftover_envelopes = list(settings.state_dir.glob("sync-job-*.json"))
    assert leftover_envelopes == []


def test_prose_and_real_password_after_colon_stored_raw_and_masked_on_recall(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    real_secret = "sec" + "ret123"
    _ingest_events(
        settings,
        "b-real-pw",
        "2026-12-05T10:00:00Z",
        [
            {
                "entity": "conversation",
                "external_id": "conv-pw",
                "operation": "upsert",
                "source_updated_at": "2026-12-05T10:00:00Z",
                "payload": {"title": "Ops"},
            },
            {
                "entity": "message",
                "external_id": "msg-pw-1",
                "operation": "upsert",
                "source_updated_at": "2026-12-05T10:01:00Z",
                "parent": {"entity": "conversation", "external_id": "conv-pw"},
                "payload": {
                    "author": {"id": "u1", "name": "Alice"},
                    "occurred_at": "2026-12-05T10:01:00Z",
                    "text": f"Orion staging password: {real_secret} is the db password for staging",
                },
            },
        ],
    )
    _ingest_events(
        settings,
        "b-short-prose",
        "2026-12-05T11:00:00Z",
        [
            {
                "entity": "conversation",
                "external_id": "conv-pw2",
                "operation": "upsert",
                "source_updated_at": "2026-12-05T11:00:00Z",
                "payload": {"title": "Ops2"},
            },
            {
                "entity": "message",
                "external_id": "msg-pw-2",
                "operation": "upsert",
                "source_updated_at": "2026-12-05T11:01:00Z",
                "parent": {"entity": "conversation", "external_id": "conv-pw2"},
                "payload": {
                    "author": {"id": "u1", "name": "Alice"},
                    "occurred_at": "2026-12-05T11:01:00Z",
                    "text": "password: rotated weekly on Mondays",
                },
            },
        ],
    )
    with sqlite3.connect(settings.artifact_db) as conn:
        row_secret = conn.execute(
            "SELECT text_content FROM artifacts WHERE external_id = 'msg-pw-1'"
        ).fetchone()
        row = conn.execute(
            "SELECT text_content FROM artifacts WHERE external_id = 'msg-pw-2'"
        ).fetchone()
    assert row_secret is not None and real_secret in row_secret[0]
    assert row is not None and row[0] == "password: rotated weekly on Mondays"

    service = MemoryService(settings)
    assert service.sync().ok
    masked = service.recall("Orion staging db password", limit=5)
    assert masked.evidence
    assert real_secret not in masked.model_dump_json()
    assert "[REDACTED_" in masked.model_dump_json()
    unmasked = service.recall("Orion staging db password", limit=5, include_secrets=True)
    assert real_secret in "\n".join(item.text for item in unmasked.evidence)


def test_sync_journal_ignores_non_utf8_torn_tail_with_newline(tmp_path: Path) -> None:
    journal = tmp_path / "sync-jobs.jsonl"
    valid = {
        "schema": "ai-memory/sync-job@1",
        "job": {
            "job_id": "job-utf8-ok",
            "state": "completed",
            "stage": "done",
            "queued_at": "2026-12-05T10:00:00Z",
            "started_at": "2026-12-05T10:00:01Z",
            "finished_at": "2026-12-05T10:00:02Z",
            "deadline_at": "2026-12-05T10:15:00Z",
            "result": None,
            "error": None,
        },
    }
    journal.write_bytes(
        (json.dumps(valid, separators=(",", ":")) + "\n").encode("utf-8")
        + b'{"schema": "\xff\xfe\n'
    )
    record = sync_worker._read(journal)
    assert record is not None
    assert record["job"]["job_id"] == "job-utf8-ok"
