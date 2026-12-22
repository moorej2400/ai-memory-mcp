from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

import ai_memory_mcp.artifacts.migrate_legacy as migration_module
import ai_memory_mcp.artifacts.schema as schema_module
from ai_memory_mcp.artifacts.cli import main
from ai_memory_mcp.artifacts.migrate_legacy import (
    plan_legacy_migration,
    run_legacy_migration,
)
from ai_memory_mcp.artifacts.models import ArtifactAlias, ArtifactPayload
from ai_memory_mcp.artifacts.schema import connect_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings


@dataclass(frozen=True)
class LegacyFixture:
    database: Path
    chat_notes: Path
    meeting_notes: Path

    @property
    def arguments(self) -> dict[str, object]:
        return {
            "source": "chat-source",
            "source_instance": "workspace",
            "sync_db": self.database,
            "chat_notes": self.chat_notes,
            "meeting_notes": self.meeting_notes,
        }


@pytest.fixture
def legacy_fixture(project_root: Path, tmp_path: Path) -> LegacyFixture:
    fixture_root = project_root / "tests" / "fixtures" / "artifacts"
    database = tmp_path / "legacy-sync.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            (fixture_root / "legacy-sync.sql").read_text(encoding="utf-8")
        )
    return LegacyFixture(
        database=database,
        chat_notes=fixture_root / "legacy-chat.md",
        meeting_notes=fixture_root / "legacy-meeting.md",
    )


def test_dry_run_reports_counts_without_writing(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
) -> None:
    before_db = hashlib.sha256(legacy_fixture.database.read_bytes()).hexdigest()
    before_chat = legacy_fixture.chat_notes.read_bytes()
    before_meeting = legacy_fixture.meeting_notes.read_bytes()
    plan = plan_legacy_migration(
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        chat_notes=legacy_fixture.chat_notes,
        meeting_notes=legacy_fixture.meeting_notes,
        immutable=True,
    )
    assert plan.conversations == 1
    assert plan.messages == 3
    assert plan.attachments == 1
    assert plan.meetings == 1
    assert plan.chat_notes == 1
    assert plan.meeting_notes == 1
    assert plan.transcript_cues == 3
    assert plan.unresolved_identities == 0
    assert plan.duplicate_natural_keys == 0
    assert not artifact_settings.artifact_db.exists()
    assert hashlib.sha256(legacy_fixture.database.read_bytes()).hexdigest() == before_db
    assert legacy_fixture.chat_notes.read_bytes() == before_chat
    assert legacy_fixture.meeting_notes.read_bytes() == before_meeting


def test_legacy_import_preserves_raw_and_summary_roles(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
) -> None:
    attachment = legacy_fixture.database.parent / "validation.txt"
    attachment.write_text("synthetic validation evidence\n", encoding="utf-8")
    with sqlite3.connect(legacy_fixture.database) as connection:
        connection.execute(
            "UPDATE attachments SET local_path = ?",
            (attachment.name,),
        )
    source_fingerprints = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            legacy_fixture.database,
            legacy_fixture.chat_notes,
            legacy_fixture.meeting_notes,
        )
    }
    receipt = run_legacy_migration(
        artifact_settings,
        **legacy_fixture.arguments,
    )
    assert receipt.messages == 3
    assert receipt.meetings == 1
    assert receipt.transcript_cues == 3
    assert receipt.source_files_changed == 0
    assert receipt.accepted_events == 10
    assert receipt.verified is True

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        entities = dict(
            connection.execute("SELECT entity, count(*) FROM artifacts GROUP BY entity")
        )
        conversation = connection.execute(
            "SELECT payload_json FROM artifacts WHERE entity = 'conversation'"
        ).fetchone()[0]
        migration_records = connection.execute(
            "SELECT count(*) FROM artifact_metadata WHERE key LIKE 'legacy_migration:%'"
        ).fetchone()[0]
        object_count = connection.execute(
            "SELECT count(*) FROM artifact_objects"
        ).fetchone()[0]
        meeting_identity = connection.execute(
            "SELECT external_id FROM artifacts WHERE entity = 'meeting'"
        ).fetchone()[0]
        meeting_aliases = connection.execute(
            "SELECT alias_kind, alias_value FROM artifact_aliases "
            "WHERE artifact_id = (SELECT artifact_id FROM artifacts WHERE entity = 'meeting')"
        ).fetchall()
    assert entities == {
        "attachment": 1,
        "conversation": 1,
        "meeting": 1,
        "message": 3,
        "transcript": 1,
        "transcript-cue": 3,
    }
    assert "legacy_summary_candidate" in conversation
    assert "## Transcript" not in conversation
    assert migration_records == 1
    assert object_count == 1
    assert meeting_identity == (
        "conversation:conversation-1:2026-01-02T09%3A00%3A00.000Z"
    )
    assert [(row[0], row[1]) for row in meeting_aliases] == [
        ("conversation-id", "conversation-1")
    ]
    for path, digest in source_fingerprints.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_repeated_legacy_import_is_a_no_op(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
) -> None:
    first = run_legacy_migration(artifact_settings, **legacy_fixture.arguments)
    second = run_legacy_migration(artifact_settings, **legacy_fixture.arguments)
    assert first.accepted_events > 0
    assert second.accepted_events == 0
    assert second.unchanged_events == 10


def test_meeting_note_uses_exact_ical_uid_before_display_title(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    tmp_path: Path,
) -> None:
    note = tmp_path / "provider-note.md"
    note.write_text(
        "---\n"
        "type: meeting\n"
        "title: A title that does not match\n"
        "ical_uid: provider-uid-1\n"
        "meeting_start: '2026-01-02T09:00:00Z'\n"
        "---\n\n"
        "# A title that does not match\n\n"
        "## Transcript\n\n"
        "09:05 Actor A: Provider identity is stable.\n",
        encoding="utf-8",
    )
    with sqlite3.connect(legacy_fixture.database) as connection:
        connection.execute(
            "UPDATE meetings SET raw_json = ?",
            ('{"subject":"Provider subject","iCalUid":"provider-uid-1"}',),
        )

    plan = plan_legacy_migration(
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        meeting_notes=note,
    )

    assert plan.unresolved_identities == 0
    assert plan.synthetic_note_identities == 0


def test_unmatched_meeting_note_gets_explicit_synthetic_identity(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    tmp_path: Path,
) -> None:
    note = tmp_path / "unmatched-note.md"
    note.write_text(
        "---\n"
        "type: meeting\n"
        "title: Meeting not present in sync\n"
        "meeting_start: '2026-01-03T09:00:00Z'\n"
        "---\n\n"
        "# Meeting not present in sync\n\n"
        "## Summary\n\n"
        "Keep this summary as a review candidate.\n\n"
        "## Transcript\n\n"
        "09:05 Actor A: Preserve this transcript.\n",
        encoding="utf-8",
    )

    plan = plan_legacy_migration(
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        meeting_notes=note,
    )
    assert plan.unresolved_identities == 0
    assert plan.synthetic_note_identities == 1

    receipt = run_legacy_migration(
        artifact_settings,
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        meeting_notes=note,
    )
    assert receipt.synthetic_note_identities == 1
    assert receipt.verified is True
    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as connection:
        entities = dict(
            connection.execute(
                "SELECT entity, count(*) FROM artifacts GROUP BY entity"
            )
        )
        assert entities["meeting"] == 2
        assert entities["transcript"] == 1


def test_duplicate_meeting_notes_are_all_preserved(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    tmp_path: Path,
) -> None:
    first = tmp_path / "first-note.md"
    second = tmp_path / "second-note.md"
    first.write_text(
        legacy_fixture.meeting_notes.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    second.write_text(
        legacy_fixture.meeting_notes.read_text(encoding="utf-8").replace(
            "The meeting selected the green setting and assigned a validation step.",
            "The meeting also recorded a second review note.",
        ),
        encoding="utf-8",
    )

    plan = plan_legacy_migration(
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        meeting_notes=tmp_path,
    )
    assert plan.unresolved_identities == 0
    assert plan.synthetic_note_identities == 0
    assert plan.duplicate_note_mappings == 1
    assert plan.duplicate_natural_keys == 0

    run_legacy_migration(
        artifact_settings,
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        meeting_notes=tmp_path,
    )
    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as connection:
        assert connection.execute(
            "SELECT count(*) FROM artifacts WHERE entity = 'transcript'"
        ).fetchone()[0] == 2


def test_legacy_retry_records_evidence_after_post_intake_failure(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verify_import = migration_module._verify_import
    attempts = 0

    def fail_first_verification(*args: object, **kwargs: object):
        nonlocal attempts
        attempts += 1
        verification = verify_import(*args, **kwargs)
        if attempts == 1:
            raise RuntimeError("Synthetic post-intake failure.")
        return verification

    monkeypatch.setattr(migration_module, "_verify_import", fail_first_verification)
    with pytest.raises(RuntimeError, match="post-intake"):
        run_legacy_migration(artifact_settings, **legacy_fixture.arguments)

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        assert connection.execute(
            "SELECT count(*) FROM artifact_batches"
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT count(*) FROM artifact_metadata "
            "WHERE key LIKE 'legacy_migration:%'"
        ).fetchone()[0] == 0

    receipt = run_legacy_migration(artifact_settings, **legacy_fixture.arguments)
    assert receipt.verified is True
    assert receipt.accepted_events == 0
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        assert connection.execute(
            "SELECT count(*) FROM artifact_metadata "
            "WHERE key LIKE 'legacy_migration:%'"
        ).fetchone()[0] == 1


def test_legacy_import_verifies_stored_alias_rows(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_events = migration_module._events
    apply_batch = ArtifactStore.apply_batch

    def events_with_alias(*args: object, **kwargs: object):
        events = build_events(*args, **kwargs)
        assert isinstance(events[0].payload, ArtifactPayload)
        events[0].payload.aliases = [
            ArtifactAlias(kind="conversation-id", value="legacy-conversation")
        ]
        return events

    def apply_then_corrupt_aliases(self: ArtifactStore, batch: object):
        receipt = apply_batch(self, batch)
        with connect_artifact_db(self.settings.artifact_db) as connection:
            connection.execute("DELETE FROM artifact_aliases")
            connection.commit()
        return receipt

    monkeypatch.setattr(migration_module, "_events", events_with_alias)
    monkeypatch.setattr(ArtifactStore, "apply_batch", apply_then_corrupt_aliases)

    with pytest.raises(RuntimeError, match="alias"):
        run_legacy_migration(artifact_settings, **legacy_fixture.arguments)


def test_missing_tables_are_rejected(
    artifact_settings: Settings,
    tmp_path: Path,
) -> None:
    database = tmp_path / "invalid.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT)")
    with pytest.raises(ValueError, match="table"):
        plan_legacy_migration(
            source="chat-source",
            source_instance="workspace",
            sync_db=database,
        )


def test_legacy_migration_rejects_a_network_filesystem_source(
    legacy_fixture: LegacyFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = legacy_fixture.database.resolve()
    monkeypatch.setattr(
        schema_module,
        "_network_filesystem_type",
        lambda path: "nfs" if path == selected else None,
    )

    with pytest.raises(ValueError, match="network filesystem"):
        plan_legacy_migration(
            source="chat-source",
            source_instance="workspace",
            sync_db=legacy_fixture.database,
        )


def test_supplied_missing_note_path_is_rejected(
    legacy_fixture: LegacyFixture,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing-chat-note.md"

    with pytest.raises(FileNotFoundError, match="note path"):
        plan_legacy_migration(
            source="chat-source",
            source_instance="workspace",
            sync_db=legacy_fixture.database,
            chat_notes=missing,
            meeting_notes=legacy_fixture.meeting_notes,
        )


def test_composite_legacy_message_and_attachment_identities_do_not_collide(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
) -> None:
    with sqlite3.connect(legacy_fixture.database) as connection:
        connection.execute(
            """
            INSERT INTO conversations VALUES (
              'conversation-2', 'chat', 'Second Conversation', NULL, NULL,
              'chat', 'standard', 0, 0, 0, 0, 1, 0,
              '2026-01-02T11:00:00Z', '2026-01-02T11:00:00Z', 1,
              '{}', '2026-01-02T11:00:00Z', '2026-01-02T11:00:00Z',
              '2026-01-02T11:00:00Z'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO messages VALUES (
              'conversation-2', 'message-3', NULL, 'Actor C',
              '2026-01-02T11:00:00Z', 'Second conversation message.',
              'message', 'text', '1', '{"authorId":"actor-c"}',
              '2026-01-02T11:00:00Z', '2026-01-02T11:00:00Z'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO attachments VALUES (
              'conversation-2', 'message-3', 0, 'attachment-1', 'file',
              'second.txt', 'https://example.invalid/second.txt', NULL,
              'text/plain', '{}', 'remote',
              '2026-01-02T11:00:00Z', '2026-01-02T11:00:00Z'
            )
            """
        )

    receipt = run_legacy_migration(
        artifact_settings,
        **legacy_fixture.arguments,
    )

    assert receipt.messages == 4
    assert receipt.attachments == 2
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        message_rows = connection.execute(
            "SELECT artifact_id, parent_artifact_id FROM artifacts "
            "WHERE entity = 'message' ORDER BY artifact_id"
        ).fetchall()
        attachment_rows = connection.execute(
            "SELECT artifact_id, parent_artifact_id FROM artifacts "
            "WHERE entity = 'attachment' ORDER BY artifact_id"
        ).fetchall()
    assert len({row["artifact_id"] for row in message_rows}) == 4
    assert len({row["artifact_id"] for row in attachment_rows}) == 2
    assert len({row["parent_artifact_id"] for row in attachment_rows}) == 2


def test_duplicate_output_identity_fails_before_the_intake_database_is_created(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_events = migration_module._events

    def duplicate_first_event(*args: object, **kwargs: object):
        events = build_events(*args, **kwargs)
        return [*events, events[0]]

    monkeypatch.setattr(migration_module, "_events", duplicate_first_event)

    with pytest.raises(ValueError, match="duplicate artifact identities"):
        run_legacy_migration(
            artifact_settings,
            **legacy_fixture.arguments,
        )

    assert not artifact_settings.artifact_db.exists()


def test_wal_rows_are_included_in_the_stable_logical_snapshot(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
) -> None:
    writer = sqlite3.connect(legacy_fixture.database)
    try:
        assert writer.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute(
            "UPDATE messages SET content_markdown = ? WHERE message_id = ?",
            ("WAL-only correction.", "message-1"),
        )
        writer.commit()
        wal_path = Path(f"{legacy_fixture.database}-wal")
        assert wal_path.is_file()
        source_hashes = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (legacy_fixture.database, wal_path)
        }

        plan = plan_legacy_migration(
            **legacy_fixture.arguments,
            immutable=True,
        )
        receipt = run_legacy_migration(
            artifact_settings,
            **legacy_fixture.arguments,
            immutable=True,
        )

        assert plan.database_sha256 == receipt.database_sha256
        assert plan.database_sha256 != source_hashes[legacy_fixture.database]
        with connect_artifact_db(
            artifact_settings.artifact_db,
            read_only=True,
        ) as connection:
            payloads = [
                json.loads(row[0])
                for row in connection.execute(
                    "SELECT payload_json FROM artifacts WHERE entity = 'message'"
                )
            ]
        assert any(payload["text"] == "WAL-only correction." for payload in payloads)
        for path, digest in source_hashes.items():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    finally:
        writer.close()


def test_migration_preserves_secret_text_and_uses_source_allowlists(
    artifact_settings: Settings,
    legacy_fixture: LegacyFixture,
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.service import MemoryService

    chat_note = tmp_path / "legacy-chat.md"
    meeting_note = tmp_path / "legacy-meeting.md"
    bearer_token = "private-" + "token-marker-9988"
    secret_marker = "private-" + "secret-marker-7766"
    chat_note.write_text(
        legacy_fixture.chat_notes.read_text(encoding="utf-8")
        + "\nDownload https://files.example.invalid/item?sig=secret-value.\n"
        + "Download //files.example.invalid/item?tempauth=protocol-marker.\n"
        + "Open //files.example.invalid/item?view=1&amp;"
        + "refresh_token=html-protocol-marker.\n",
        encoding="utf-8",
    )
    meeting_note.write_text(
        legacy_fixture.meeting_notes.read_text(encoding="utf-8").replace(
            "We need one setting for new deployments.",
            ("Read https://user:secret-value@127.0.0.1/item?token=secret-value."),
        ),
        encoding="utf-8",
    )
    with sqlite3.connect(legacy_fixture.database) as connection:
        connection.execute(
            "UPDATE conversations SET raw_json = ?",
            ('{"accessToken":"secret-value","unknown":"private-value"}',),
        )
        connection.execute(
            "UPDATE messages SET content_markdown = ?, raw_json = ? "
            "WHERE message_id = 'message-1'",
            (
                (
                    f"Migration sentinel Authorization: Bearer {bearer_token}\n"
                    "Cookie: sessionid=private-cookie-marker\n"
                    "cookies=private-cookies-marker\n"
                    "credential: private-credential-marker\n"
                    f"secret: {secret_marker}\n"
                    "shared_access_signature: private-signature-marker\n"
                    "See https://files.example.invalid/item?"
                    "X-Amz-Signature=secret-value.\n"
                    "Open https://redirect.example.invalid/item?next="
                    "%2F%2Ffiles.example.invalid%2Fitem%3F"
                    "api_key%3Dpercent-protocol-marker."
                    "\nOpen files.example.invalid/item?secret=schemeless-marker."
                    "\nOpen localhost:8080/item?token=relative-marker."
                ),
                (
                    '{"authorId":"actor-a","accessToken":"secret-value",'
                    '"reactions":["like"],"unknown":"private-value"}'
                ),
            ),
        )
        connection.execute(
            "UPDATE attachments SET remote_url = ?, raw_json = ?",
            (
                (
                    "https://redirect.example.invalid/open?next="
                    "https%3A%2F%2Ffiles.example.invalid%2Fitem%3Fsig%3Dsecret-value"
                ),
                '{"temporaryDownloadUrl":"https://files.example.invalid/private"}',
            ),
        )
        connection.execute(
            "UPDATE meetings SET join_url = ?",
            ("https://user:secret-value@127.0.0.1/meeting?sig=secret-value",),
        )

    run_legacy_migration(
        artifact_settings,
        source="chat-source",
        source_instance="workspace",
        sync_db=legacy_fixture.database,
        chat_notes=chat_note,
        meeting_notes=meeting_note,
    )

    allowed = {
        "conversation": {"kind", "thread_type", "chat_sub_type"},
        "message": {"kind", "message_type", "parent_id"},
        "attachment": {"kind", "remote_url", "status"},
        "meeting": {"end_time", "join_url", "meeting_type"},
    }
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        payload_rows = connection.execute(
            "SELECT entity, payload_json FROM artifacts ORDER BY entity"
        ).fetchall()
    serialized = "\n".join(str(row["payload_json"]) for row in payload_rows)
    # Secret text and URLs in migrated content are stored as received.
    assert "secret-value" in serialized
    assert bearer_token in serialized
    assert secret_marker in serialized
    assert "private-cookie-marker" in serialized
    assert "private-credential-marker" in serialized
    assert "private-signature-marker" in serialized
    # Unknown raw_json fields stay excluded by source column allowlists.
    assert "private-value" not in serialized
    assert "accessToken" not in serialized
    assert "temporaryDownloadUrl" not in serialized
    for row in payload_rows:
        if row["entity"] not in allowed:
            continue
        payload = json.loads(row["payload_json"])
        assert set(payload["source_payload"]["legacy"]) <= allowed[row["entity"]]

    service = MemoryService(artifact_settings)
    assert service.sync().ok
    masked = service.recall("Migration sentinel Authorization Bearer", limit=5)
    assert masked.evidence
    assert bearer_token not in masked.model_dump_json()
    assert secret_marker not in masked.model_dump_json()
    assert "[REDACTED_" in masked.model_dump_json()
    unmasked = service.recall(
        "Migration sentinel Authorization Bearer",
        limit=5,
        include_secrets=True,
    )
    unmasked_blob = "\n".join(item.text for item in unmasked.evidence)
    assert bearer_token in unmasked_blob
    assert secret_marker in unmasked_blob


def test_migration_cli_dry_run_writes_one_json_object(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    legacy_fixture: LegacyFixture,
) -> None:
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(tmp_path / "data"))
    assert (
        main(
            [
                "migrate-legacy",
                "--source",
                "chat-source",
                "--source-instance",
                "workspace",
                "--sync-db",
                str(legacy_fixture.database),
                "--chat-notes",
                str(legacy_fixture.chat_notes),
                "--meeting-notes",
                str(legacy_fixture.meeting_notes),
                "--immutable",
                "--dry-run",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert result["messages"] == 3
    assert result["transcript_cues"] == 3
    assert not (tmp_path / "artifacts.sqlite3").exists()
