from __future__ import annotations

import json
import sqlite3
from hashlib import sha256
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.cli import main


def _configure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(tmp_path / "data"))


def _batch_file(tmp_path: Path) -> Path:
    records = [
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "cli-batch-1",
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T12:00:00Z",
            "event_count": 2,
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": "conversation-1",
            "source_updated_at": "2026-01-02T10:00:00Z",
            "payload": {
                "title": "Example conversation",
                "occurred_at": "2026-01-02T10:00:00Z",
                "text": "Rotation discussion",
                "content_format": "plain",
            },
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "message-1",
            "parent": {
                "entity": "conversation",
                "external_id": "conversation-1",
            },
            "source_updated_at": "2026-01-02T10:05:00Z",
            "payload": {
                "occurred_at": "2026-01-02T10:05:00Z",
                "text": "Use the documented rotation procedure.",
                "content_format": "plain",
            },
        },
    ]
    path = tmp_path / "batch.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def _one_json(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    value = json.loads(lines[0])
    assert isinstance(value, dict)
    return value


def test_ingest_status_search_and_read_write_json_objects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    batch_path = _batch_file(tmp_path)

    assert main(["ingest", "--input", str(batch_path)]) == 0
    receipt = _one_json(capsys)
    assert receipt["accepted"] == 2
    assert receipt["committed"] is True
    assert receipt["input_sha256"] == sha256(batch_path.read_bytes()).hexdigest()

    assert main(["ingest", "--input", str(batch_path)]) == 0
    replay = _one_json(capsys)
    assert replay == receipt

    assert main(["status"]) == 0
    status = _one_json(capsys)
    assert status["available"] is True
    assert status["schema_version"] == 7
    assert status["artifacts"] == 2
    assert status["active_artifacts"] == 2
    assert status["batches"] == 1

    assert main(
        [
            "search",
            "--query",
            "documented procedure",
            "--source",
            "chat-source",
            "--entity",
            "message",
        ]
    ) == 0
    search = _one_json(capsys)
    assert len(search["results"]) == 1
    reference = search["results"][0]["artifact_uri"]

    assert main(["read", "--reference", reference, "--limit", "20"]) == 0
    read = _one_json(capsys)
    assert read["focus"] == reference
    assert read["records"][0]["text"].startswith("Use the documented")


def test_status_reports_a_missing_database_without_creating_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    database = tmp_path / "artifacts.sqlite3"

    assert main(["status"]) == 0

    status = _one_json(capsys)
    assert status["available"] is False
    assert status["integrity"] == "missing"
    assert status["schema_version"] == 0
    assert database.exists() is False


def test_init_creates_current_artifact_database_and_is_repeatable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)

    assert main(["init"]) == 0
    first = _one_json(capsys)
    assert first["to_version"] == 7
    assert first["applied"] == [1, 2, 3, 4, 5, 6, 7]
    data_root = tmp_path / "data"
    for relative in ("migration", "provider-state"):
        assert (data_root / relative).is_dir()
    assert (data_root / "backups").is_dir()
    assert (data_root / "indexes").is_dir()
    assert (data_root / "raw" / "objects").is_dir()

    assert main(["init"]) == 0
    second = _one_json(capsys)
    assert second["to_version"] == 7
    assert second["applied"] == []


def test_status_reports_an_old_schema_without_changing_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    database = tmp_path / "data" / "raw" / "artifacts.sqlite3"
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE artifact_schema_migrations("
            "version INTEGER PRIMARY KEY, applied_at TEXT, "
            "application_version TEXT)"
        )
        connection.execute(
            "INSERT INTO artifact_schema_migrations VALUES (1, ?, ?)",
            ("2026-01-01T00:00:00Z", "0.1.0"),
        )
    before = database.read_bytes()
    before_digest = sha256(before).hexdigest()

    assert main(["status"]) == 0

    status = _one_json(capsys)
    assert status["available"] is False
    assert status["schema_version"] == 1
    assert "not current" in str(status["error"])
    after = database.read_bytes()
    assert after == before
    assert sha256(after).hexdigest() == before_digest
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        assert connection.execute(
            "SELECT MAX(version) FROM artifact_schema_migrations"
        ).fetchone()[0] == 1


def test_validation_error_uses_stderr_and_exit_code_two(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("not JSON\n", encoding="utf-8")
    assert main(["ingest", "--input", str(invalid)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid JSON" in captured.err


def test_intake_failure_uses_stderr_and_exit_code_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    batch_path = _batch_file(tmp_path)
    assert main(["ingest", "--input", str(batch_path)]) == 0
    capsys.readouterr()

    # A hierarchy cycle fails intake with exit code 1 and writes to stderr.
    cycle_records = [
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "cli-cycle-batch",
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T12:05:00Z",
            "event_count": 1,
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": "conversation-1",
            "parent": {
                "entity": "message",
                "external_id": "message-1",
            },
            "source_updated_at": "2026-01-02T12:05:00Z",
            "payload": {
                "title": "Cycle attempt",
                "content_format": "plain",
            },
        },
    ]
    cycle_path = tmp_path / "cycle.jsonl"
    cycle_path.write_text(
        "".join(json.dumps(record) + "\n" for record in cycle_records),
        encoding="utf-8",
    )
    assert main(["ingest", "--input", str(cycle_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cycle" in captured.err


def test_pending_and_no_durable_memory_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    batch_path = _batch_file(tmp_path)
    assert main(["ingest", "--input", str(batch_path)]) == 0
    capsys.readouterr()

    assert main(["pending", "--entity", "conversation", "--limit", "10"]) == 0
    pending = _one_json(capsys)
    candidate = pending["candidates"][0]
    assert candidate["entity"] == "conversation"

    assert main(
        [
            "mark-no-durable-memory",
            "--reference",
            candidate["artifact_uri"],
            "--event-id",
            candidate["latest_event_id"],
            "--source-digest",
            candidate["source_digest"],
            "--reason",
            "Only scheduling messages were present.",
        ]
    ) == 0
    result = _one_json(capsys)
    assert result["status"] == "no-durable-memory"

    assert main(["pending", "--limit", "10"]) == 0
    assert _one_json(capsys)["candidates"] == []


def test_backup_check_and_restore_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    assert main(["ingest", "--input", str(_batch_file(tmp_path))]) == 0
    capsys.readouterr()

    assert main(["check"]) == 0
    checked = _one_json(capsys)
    assert checked["ok"] is True
    assert checked["artifacts"] == 2

    assert main(["backup"]) == 0
    backup = _one_json(capsys)
    backup_path = backup["path"]
    destination = tmp_path / "restored" / "artifacts.sqlite3"
    assert main(
        [
            "restore",
            "--backup",
            backup_path,
            "--destination",
            str(destination),
        ]
    ) == 0
    restored = _one_json(capsys)
    assert restored["destination"] == str(destination)
    assert destination.is_file()


def test_cli_search_read_and_pending_mask_secrets_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    secret_pw = "Tr0ub4dor" + "99xk"
    secret_key = "sk-" + "proj-" + "1234567890abcdef1234567890abcdef"
    records = [
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "cli-secrets-batch",
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T12:00:00Z",
            "event_count": 2,
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": f"conv-token={secret_pw}",
            "source_updated_at": "2026-01-02T10:00:00Z",
            "payload": {
                "title": f"Rotate password: {secret_pw}",
                "occurred_at": "2026-01-02T10:00:00Z",
                "text": "Credentials discussion",
                "content_format": "plain",
            },
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-secret-1",
            "parent": {
                "entity": "conversation",
                "external_id": f"conv-token={secret_pw}",
            },
            "source_updated_at": "2026-01-02T10:05:00Z",
            "payload": {
                "occurred_at": "2026-01-02T10:05:00Z",
                "text": f"Gateway api_key={secret_key} password={secret_pw}",
                "content_format": "plain",
                "source_payload": {"password": secret_pw, "api_key": secret_key},
            },
        },
    ]
    batch_path = tmp_path / "secrets.jsonl"
    batch_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    assert main(["ingest", "--input", str(batch_path)]) == 0
    capsys.readouterr()

    # search masks by default and reveals with --include-secrets.
    assert main(["search", "--query", "Gateway"]) == 0
    masked_search = _one_json(capsys)
    masked_search_json = json.dumps(masked_search)
    assert secret_pw not in masked_search_json
    assert secret_key not in masked_search_json
    assert "[REDACTED_" in masked_search_json
    reference = masked_search["results"][0]["artifact_uri"]

    assert main(["search", "--query", "Gateway", "--include-secrets"]) == 0
    unmasked_search = _one_json(capsys)
    assert secret_pw in json.dumps(unmasked_search)
    assert secret_key in json.dumps(unmasked_search)

    # read masks by default (with and without --include-payload).
    assert main(["read", "--reference", reference]) == 0
    masked_read = _one_json(capsys)
    assert secret_pw not in json.dumps(masked_read)
    assert secret_key not in json.dumps(masked_read)
    assert "[REDACTED_" in json.dumps(masked_read)

    assert main(["read", "--reference", reference, "--include-payload"]) == 0
    masked_read_payload = _one_json(capsys)
    assert secret_pw not in json.dumps(masked_read_payload)
    assert secret_key not in json.dumps(masked_read_payload)
    assert "[REDACTED_" in json.dumps(masked_read_payload)

    assert main(
        ["read", "--reference", reference, "--include-payload", "--include-secrets"]
    ) == 0
    unmasked_read = _one_json(capsys)
    assert secret_pw in json.dumps(unmasked_read)
    assert secret_key in json.dumps(unmasked_read)

    # pending masks by default and reveals with --include-secrets.
    assert main(["pending", "--entity", "conversation"]) == 0
    masked_pending = _one_json(capsys)
    assert masked_pending["candidates"]
    assert secret_pw not in json.dumps(masked_pending)
    assert "[REDACTED_" in json.dumps(masked_pending)

    assert main(
        ["pending", "--entity", "conversation", "--include-secrets"]
    ) == 0
    unmasked_pending = _one_json(capsys)
    assert secret_pw in json.dumps(unmasked_pending)


def test_cli_search_masks_secret_when_window_cut_drops_label(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    secret_pw = "Tr0ub4dor" + "99xk"
    # Place the password label just before the 5,000-character search window
    # around "heron" so the returned excerpt starts inside or after the label.
    body = (
        "y " * 1200
        + "password: "
        + secret_pw
        + " "
        + "x " * 1200
        + "heron "
        + "z " * 3500
    )
    records = [
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "cli-cut-batch",
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T12:00:00Z",
            "event_count": 1,
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-cut-1",
            "source_updated_at": "2026-01-02T10:05:00Z",
            "payload": {
                "occurred_at": "2026-01-02T10:05:00Z",
                "text": body,
                "content_format": "plain",
            },
        },
    ]
    batch_path = tmp_path / "cut.jsonl"
    batch_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    assert main(["ingest", "--input", str(batch_path)]) == 0
    capsys.readouterr()

    assert main(["search", "--query", "heron", "--include-secrets"]) == 0
    raw_search = _one_json(capsys)
    raw_window = raw_search["results"][0]["text"]
    assert len(raw_window) < len(body)
    start = body.find(raw_window[:200])
    # Re-ingest with the label shifted right onto the window start boundary.
    prefix_len = len("y " * 1200 + "password: " + secret_pw + " " + "x " * 1200)
    pre = "y " * ((start - 30) // 2) + "q" * 26 + " "
    filler_len = (prefix_len - len(pre + "password: " + secret_pw + " ")) // 2
    shifted = pre + "password: " + secret_pw + " " + "x " * filler_len + "heron " + "z " * 3500
    records[0]["batch_id"] = "cli-cut-batch-2"
    records[1]["external_id"] = "msg-cut-2"
    records[1]["payload"]["text"] = shifted
    batch_path2 = tmp_path / "cut2.jsonl"
    batch_path2.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    assert main(["ingest", "--input", str(batch_path2)]) == 0
    capsys.readouterr()

    assert main(["search", "--query", "heron", "--include-secrets"]) == 0
    raw_all = _one_json(capsys)
    assert any(
        item["external_id"] == "msg-cut-2"
        and secret_pw in item["text"]
        and "password:" not in item["text"]
        for item in raw_all["results"]
    )

    assert main(["search", "--query", "heron"]) == 0
    masked_all = _one_json(capsys)
    assert secret_pw not in json.dumps(masked_all)
    assert "[REDACTED_" in json.dumps(masked_all)


def test_cli_read_payload_masks_non_ascii_and_quoted_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(monkeypatch, tmp_path)
    umlaut_pw = "Schl\u00fcssel" + "79xQ"
    quoted_pw = 'Wal"rus' + "7TanZq91"
    backslash_pw = "Wal\\rus" + "7TanZq91"
    records = [
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "cli-payload-unicode-batch",
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": "2026-01-02T12:00:00Z",
            "event_count": 1,
        },
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "msg-unicode-payload",
            "source_updated_at": "2026-01-02T10:05:00Z",
            "payload": {
                "occurred_at": "2026-01-02T10:05:00Z",
                "text": "Payload audit record",
                "content_format": "plain",
                "source_payload": {
                    "password": umlaut_pw,
                    "quoted": {"password": quoted_pw},
                    "backslash": {"password": backslash_pw},
                },
            },
        },
    ]
    batch_path = tmp_path / "unicode-payload.jsonl"
    batch_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    assert main(["ingest", "--input", str(batch_path)]) == 0
    capsys.readouterr()

    assert main(["search", "--query", "Payload audit"]) == 0
    reference = _one_json(capsys)["results"][0]["artifact_uri"]

    assert main(["read", "--reference", reference, "--include-payload"]) == 0
    masked = _one_json(capsys)
    masked_sp = masked["records"][0]["payload"]["source_payload"]
    assert umlaut_pw not in masked_sp["password"]
    assert quoted_pw not in masked_sp["quoted"]["password"]
    assert backslash_pw not in masked_sp["backslash"]["password"]
    assert "[REDACTED_" in masked_sp["password"]
    assert "[REDACTED_" in masked_sp["quoted"]["password"]
    assert "[REDACTED_" in masked_sp["backslash"]["password"]

    assert main(
        ["read", "--reference", reference, "--include-payload", "--include-secrets"]
    ) == 0
    unmasked = _one_json(capsys)
    unmasked_sp = unmasked["records"][0]["payload"]["source_payload"]
    assert unmasked_sp["password"] == umlaut_pw
    assert unmasked_sp["quoted"]["password"] == quoted_pw
    assert unmasked_sp["backslash"]["password"] == backslash_pw
