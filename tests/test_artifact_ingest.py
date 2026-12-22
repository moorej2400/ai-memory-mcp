from __future__ import annotations

import io
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_memory_mcp.artifacts.ingest import read_artifact_batch
from ai_memory_mcp.artifacts.identity import artifact_id
from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactAlias,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactObjectInput,
    ArtifactReference,
    CoverageClaim,
    ParsedArtifactBatch,
    RedactionPayload,
)
from ai_memory_mcp.artifacts.schema import connect_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings

OBSERVED = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def artifact_store(artifact_settings: Settings) -> ArtifactStore:
    return ArtifactStore(artifact_settings)


def _event(
    *,
    entity: str,
    external_id: str,
    text: str | None = None,
    title: str | None = None,
    parent_entity: str | None = None,
    parent_external_id: str | None = None,
    operation: str = "upsert",
    source_updated_at: str | None = None,
    source_sequence: int | None = None,
    source_version: str | None = None,
    classification: str | None = None,
    source_payload: dict[str, object] | None = None,
    links: list[dict[str, object]] | None = None,
) -> ArtifactEvent:
    parent = None
    if parent_entity and parent_external_id:
        parent = ArtifactReference(
            entity=parent_entity,
            external_id=parent_external_id,
        )
    if operation == "delete":
        payload = None
    elif operation == "redact":
        payload = RedactionPayload(reason="Source privacy request")
    else:
        payload = ArtifactPayload(
            title=title,
            text=text,
            content_format="plain",
            classification=classification,
            source_payload=source_payload or {},
            links=links or [],
        )
    return ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": operation,
            "external_id": external_id,
            "parent": parent,
            "source_version": source_version,
            "source_sequence": source_sequence,
            "source_updated_at": source_updated_at,
            "payload": payload,
        }
    )


def _batch(
    events: list[ArtifactEvent],
    *,
    batch_id: str = "batch-1",
    coverage: list[CoverageClaim] | None = None,
    input_sha256: str | None = None,
    observed_at: datetime = OBSERVED,
) -> ParsedArtifactBatch:
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": batch_id,
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": observed_at,
            "event_count": len(events),
            "coverage": coverage or [],
        }
    )
    return ParsedArtifactBatch(
        manifest=manifest,
        events=events,
        input_sha256=input_sha256 or f"{batch_id:0<64}"[:64],
    )


def message_batch(
    *,
    batch_id: str = "batch-1",
    text: str = "Use the blue setting.",
    source_updated_at: str = "2026-01-02T10:00:00Z",
    source_sequence: int | None = None,
) -> ParsedArtifactBatch:
    return _batch(
        [
            _event(
                entity="conversation",
                external_id="conversation-1",
                text="Example conversation",
                source_updated_at="2026-01-02T09:00:00Z",
            ),
            _event(
                entity="message",
                external_id="message-17",
                text=text,
                parent_entity="conversation",
                parent_external_id="conversation-1",
                source_updated_at=source_updated_at,
                source_sequence=source_sequence,
            ),
        ],
        batch_id=batch_id,
    )


def test_replayed_events_are_idempotent(artifact_store: ArtifactStore) -> None:
    first = artifact_store.apply_batch(message_batch())
    second = artifact_store.apply_batch(message_batch(batch_id="batch-2"))
    assert first.accepted == 2
    assert second.accepted == 0
    assert second.unchanged == 2
    assert artifact_store.count("message") == 1


def test_change_journal_uses_the_committed_batch_revision(
    artifact_store: ArtifactStore,
) -> None:
    first = artifact_store.apply_batch(message_batch(source_sequence=1))
    replay = artifact_store.apply_batch(
        message_batch(batch_id="batch-replay", source_sequence=1)
    )
    second = artifact_store.apply_batch(
        message_batch(
            batch_id="batch-change",
            text="Use the green setting.",
            source_sequence=2,
        )
    )
    assert first.artifacts_changed == 2
    assert replay.artifacts_changed == 0
    assert second.artifacts_changed == 1

    with connect_artifact_db(
        artifact_store.settings.artifact_db, read_only=True
    ) as connection:
        counter = int(
            connection.execute(
                "SELECT value FROM artifact_metadata WHERE key = 'change_counter'"
            ).fetchone()[0]
        )
        rows = connection.execute(
            "SELECT revision, artifact_id, latest_event_id, operation, "
            "affected_parent_id FROM artifact_change_journal "
            "ORDER BY revision, ordinal"
        ).fetchall()

    assert counter == 2
    assert {int(row["revision"]) for row in rows} == {1, 2}
    assert all(row["operation"] == "upsert" for row in rows)
    assert len({(row["revision"], row["artifact_id"]) for row in rows}) == len(rows)


def test_large_batches_use_bounded_redaction_lookups(
    artifact_store: ArtifactStore,
) -> None:
    events = [
        _event(entity="conversation", external_id=f"conversation-{index}")
        for index in range(1005)
    ]

    first = artifact_store.apply_batch(_batch(events, batch_id="large-batch-1"))
    second = artifact_store.apply_batch(_batch(events, batch_id="large-batch-2"))

    assert first.accepted == len(events)
    assert second.unchanged == len(events)


def test_replayed_batch_id_returns_stored_receipt(
    artifact_store: ArtifactStore,
) -> None:
    batch = message_batch()
    first = artifact_store.apply_batch(batch)
    second = artifact_store.apply_batch(batch)
    assert second == first
    assert first.committed is True
    assert first.input_sha256 == batch.input_sha256
    assert second.committed_at == first.committed_at


def test_replayed_object_batch_returns_receipt_before_reading_source_again(
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    source = tmp_path / "handoff.txt"
    source.write_text("neutral attachment body", encoding="utf-8")
    event = _event(
        entity="attachment",
        external_id="attachment-replay",
        text="Attachment",
        source_updated_at="2026-01-02T10:00:00Z",
    )
    assert isinstance(event.payload, ArtifactPayload)
    event.payload.object = ArtifactObjectInput(local_source_path=source)
    batch = _batch([event], batch_id="batch-object-replay")
    first = artifact_store.apply_batch(batch)
    source.rename(tmp_path / "handoff-moved.txt")

    assert artifact_store.apply_batch(batch) == first


def test_reused_batch_id_with_different_input_uses_derived_batch_id(
    artifact_store: ArtifactStore,
) -> None:
    first = artifact_store.apply_batch(message_batch(source_sequence=1))
    changed = message_batch(text="Different", source_sequence=2)
    changed.input_sha256 = "f" * 64
    second = artifact_store.apply_batch(changed)
    assert second.batch_id == f"{first.batch_id}:{'f' * 12}"
    assert second.accepted == 1
    assert artifact_store.apply_batch(changed) == second
    assert artifact_store.apply_batch(message_batch(source_sequence=1)) == first


def test_reparenting_under_a_descendant_is_rejected_transactionally(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="cycle-root",
                    text="Root",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
                _event(
                    entity="message",
                    external_id="cycle-child",
                    text="Child",
                    parent_entity="conversation",
                    parent_external_id="cycle-root",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="cycle-initial",
        )
    )

    with pytest.raises(ValueError, match="cycle"):
        artifact_store.apply_batch(
            _batch(
                [
                    _event(
                        entity="conversation",
                        external_id="cycle-root",
                        text="Root correction",
                        parent_entity="message",
                        parent_external_id="cycle-child",
                        source_updated_at="2026-01-02T11:00:00Z",
                    )
                ],
                batch_id="cycle-correction",
            )
        )

    root = artifact_store.get_by_external_id(
        "chat-source",
        "workspace",
        "conversation",
        "cycle-root",
    )
    assert root.parent_artifact_id is None
    assert root.text_content == "Root"
    assert artifact_store.event_count(root.artifact_id) == 1


def test_newer_edit_creates_revision_and_updates_current(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch())
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    text="Use the green setting.",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert receipt.accepted == 1
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    )
    assert current.text_content == "Use the green setting."
    assert artifact_store.event_count(current.artifact_id) == 2


def test_parent_only_message_correction_reopens_old_and_new_conversations(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="parent-correction-a",
                    text="Conversation A",
                ),
                _event(
                    entity="conversation",
                    external_id="parent-correction-b",
                    text="Conversation B",
                ),
                _event(
                    entity="message",
                    external_id="parent-correction-message",
                    text="Move this evidence.",
                    parent_entity="conversation",
                    parent_external_id="parent-correction-a",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="parent-correction-initial",
        )
    )
    conversation_a = artifact_id(
        "chat-source",
        "workspace",
        "conversation",
        "parent-correction-a",
    )
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        initial_digest = connection.execute(
            "SELECT latest_source_digest FROM distillation_state "
            "WHERE artifact_id = ?",
            (conversation_a,),
        ).fetchone()[0]
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id = ?",
            (conversation_a,),
        )

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="parent-correction-message",
                    text="Move this evidence.",
                    parent_entity="conversation",
                    parent_external_id="parent-correction-b",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="parent-correction-moved",
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        states = {
            row["external_id"]: (row["status"], row["latest_source_digest"])
            for row in connection.execute(
                "SELECT a.external_id, d.status, d.latest_source_digest "
                "FROM distillation_state AS d "
                "JOIN artifacts AS a USING(artifact_id) "
                "WHERE a.external_id IN (?, ?)",
                ("parent-correction-a", "parent-correction-b"),
            )
        }
    assert states["parent-correction-a"][0] == "pending"
    assert states["parent-correction-a"][1] != initial_digest
    assert states["parent-correction-b"][0] == "pending"


def test_older_edit_is_recorded_but_does_not_replace_current(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        message_batch(text="New text", source_updated_at="2026-01-02T11:00:00Z")
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    text="Old text",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T10:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert receipt.stale == 1
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    )
    assert current.text_content == "New text"
    assert artifact_store.event_count(current.artifact_id) == 2


def test_source_sequence_has_priority_over_source_time(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch(source_sequence=20))
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    text="Sequence is older",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_sequence=19,
                    source_updated_at="2026-01-03T10:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert receipt.stale == 1


def test_equal_source_sequence_uses_updated_at_as_tiebreaker(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-refresh",
                    text="Before refresh",
                    source_sequence=7,
                    source_updated_at="2026-01-02T09:00:00Z",
                )
            ],
            batch_id="conversation-refresh-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-refresh",
                    text="After refresh",
                    source_sequence=7,
                    source_updated_at="2026-01-02T10:00:00Z",
                )
            ],
            batch_id="conversation-refresh-later",
        )
    )

    assert receipt.accepted == 1
    assert receipt.conflicts == 0
    assert artifact_store.get_by_external_id(
        "chat-source", "workspace", "conversation", "conversation-refresh"
    ).text_content == "After refresh"


def test_same_payload_ordering_metadata_enrichment_is_not_a_conflict(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="metadata-enrichment-conversation",
                    text="Stable conversation snapshot",
                )
            ],
            batch_id="metadata-enrichment-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="metadata-enrichment-conversation",
                    text="Stable conversation snapshot",
                    source_version="provider-revision-1",
                )
            ],
            batch_id="metadata-enrichment-replay",
        )
    )

    assert receipt.accepted == 1
    assert receipt.conflicts == 0


def test_unordered_recording_title_enrichment_is_not_a_conflict(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="recording",
                    external_id="recording-title-enrichment",
                    source_payload={"source_url": "https://example.test/recording"},
                )
            ],
            batch_id="recording-title-enrichment-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="recording",
                    external_id="recording-title-enrichment",
                    title="Teams Meeting",
                    source_payload={"source_url": "https://example.test/recording"},
                )
            ],
            batch_id="recording-title-enrichment-replay",
        )
    )

    assert receipt.accepted == 1
    assert receipt.conflicts == 0


def test_unordered_recording_metadata_superset_is_not_a_conflict(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="meeting",
                    external_id="meeting-1",
                    title="Teams Meeting",
                ),
                _event(
                    entity="recording",
                    external_id="recording-metadata-superset",
                    title="Teams Meeting",
                    source_payload={"source_url": "https://example.test/recording"},
                ),
            ],
            batch_id="recording-metadata-superset-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="recording",
                    external_id="recording-metadata-superset",
                    title="Teams Meeting",
                    parent_entity="meeting",
                    parent_external_id="meeting-1",
                    source_payload={
                        "source_url": "https://example.test/recording",
                        "conversation_id": "conversation-1",
                    },
                )
            ],
            batch_id="recording-metadata-superset-replay",
        )
    )

    assert receipt.accepted == 1
    assert receipt.conflicts == 0


def test_ordered_provider_snapshot_replaces_unordered_legacy_payload(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="ordered-migration-conversation",
                    text="Legacy snapshot",
                )
            ],
            batch_id="ordered-migration-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="ordered-migration-conversation",
                    text="Provider-enriched snapshot",
                    source_version="provider-revision-1",
                )
            ],
            batch_id="ordered-migration-replay",
        )
    )

    assert receipt.accepted == 1
    assert receipt.conflicts == 0


def test_event_identity_ignores_lower_priority_ordering_fields(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="event-precedence-conversation",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="event-precedence-message",
                    text="Stable payload",
                    parent_entity="conversation",
                    parent_external_id="event-precedence-conversation",
                    source_sequence=7,
                    source_updated_at="2026-01-02T10:00:00Z",
                    source_version="version-a",
                ),
            ],
            batch_id="event-precedence-initial",
        )
    )
    current = artifact_store.get_by_external_id(
        "chat-source",
        "workspace",
        "message",
        "event-precedence-message",
    )

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="event-precedence-message",
                    text="Stable payload",
                    parent_entity="conversation",
                    parent_external_id="event-precedence-conversation",
                    source_sequence=7,
                    source_updated_at="2026-01-03T10:00:00Z",
                    source_version="version-b",
                )
            ],
            batch_id="event-precedence-replay",
        )
    )

    assert receipt.unchanged == 1
    assert receipt.accepted == 0
    assert artifact_store.event_count(current.artifact_id) == 1


def test_provider_attachment_sequence_orders_enrichment_and_correction(
    artifact_store: ArtifactStore,
) -> None:
    initial_time = int(
        datetime.fromisoformat("2026-01-02T10:06:00+00:00").timestamp() * 1000
    )
    corrected_time = int(
        datetime.fromisoformat("2026-01-02T10:07:00+00:00").timestamp() * 1000
    )
    root_events = [
        _event(
            entity="conversation",
            external_id="conversation-attachment-sequence",
            text="Conversation",
        ),
        _event(
            entity="message",
            external_id="message-attachment-sequence",
            text="Message",
            parent_entity="conversation",
            parent_external_id="conversation-attachment-sequence",
        ),
    ]
    remote = _event(
        entity="attachment",
        external_id="attachment-sequence",
        text="Remote metadata",
        parent_entity="message",
        parent_external_id="message-attachment-sequence",
        source_sequence=initial_time * 2,
        source_updated_at="2026-01-02T10:06:00Z",
    )
    downloaded = _event(
        entity="attachment",
        external_id="attachment-sequence",
        text="Downloaded object",
        parent_entity="message",
        parent_external_id="message-attachment-sequence",
        source_sequence=initial_time * 2 + 1,
        source_updated_at="2026-01-02T10:06:00Z",
    )
    corrected = _event(
        entity="attachment",
        external_id="attachment-sequence",
        text="Corrected downloaded object",
        parent_entity="message",
        parent_external_id="message-attachment-sequence",
        source_sequence=corrected_time * 2 + 1,
        source_updated_at="2026-01-02T10:07:00Z",
    )

    assert artifact_store.apply_batch(
        _batch([*root_events, remote], batch_id="batch-attachment-remote")
    ).accepted == 3
    assert artifact_store.apply_batch(
        _batch([downloaded], batch_id="batch-attachment-downloaded")
    ).accepted == 1
    assert artifact_store.apply_batch(
        _batch([corrected], batch_id="batch-attachment-corrected")
    ).accepted == 1
    replay = artifact_store.apply_batch(
        _batch([corrected], batch_id="batch-attachment-corrected-replay")
    )

    assert replay.unchanged == 1
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "attachment", "attachment-sequence"
    )
    assert current.text_content == "Corrected downloaded object"
    assert artifact_store.event_count(current.artifact_id) == 3


def test_artifact_times_are_stored_in_canonical_utc(
    artifact_store: ArtifactStore,
) -> None:
    event = _event(
        entity="message",
        external_id="message-offset",
        text="Offset message",
        source_updated_at="2026-01-02T05:00:00-05:00",
    )
    assert isinstance(event.payload, ArtifactPayload)
    event.payload.occurred_at = datetime.fromisoformat("2026-01-02T05:00:00-05:00")
    artifact_store.apply_batch(_batch([event], batch_id="batch-offset"))
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-offset"
    )
    assert current.occurred_at == "2026-01-02T10:00:00+00:00"
    assert current.source_updated_at == "2026-01-02T10:00:00+00:00"


def test_equal_ordering_value_with_different_content_is_a_conflict(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch(text="First"))
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    text="Second",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T10:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert receipt.conflicts == 1
    assert artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    ).text_content == "First"


def test_delete_tombstones_and_upsert_can_restore(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch())
    deleted = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    operation="delete",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert deleted.tombstones == 1
    assert artifact_store.count("message") == 0

    restored = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    text="Restored",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T12:00:00Z",
                )
            ],
            batch_id="batch-3",
        )
    )
    assert restored.accepted == 1
    assert artifact_store.count("message") == 1


def test_parent_delete_tombstones_active_attachment_descendants(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-cascade",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-cascade",
                    text="Message",
                    parent_entity="conversation",
                    parent_external_id="conversation-cascade",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
                _event(
                    entity="attachment",
                    external_id="attachment-cascade",
                    text="Attachment searchable marker",
                    parent_entity="message",
                    parent_external_id="message-cascade",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="batch-cascade-initial",
        )
    )

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-cascade",
                    parent_entity="conversation",
                    parent_external_id="conversation-cascade",
                    operation="delete",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-cascade-delete",
        )
    )

    assert receipt.tombstones == 2
    assert artifact_store.count("message") == 0
    assert artifact_store.count("attachment") == 0
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        searchable = connection.execute(
            "SELECT count(*) FROM artifacts_fts "
            "WHERE artifacts_fts MATCH 'searchable'"
        ).fetchone()[0]
    assert searchable == 0


def test_complete_attachment_coverage_removes_an_omitted_attachment(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-attachment-coverage",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-attachment-coverage",
                    text="Message",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-coverage",
                ),
                _event(
                    entity="attachment",
                    external_id="attachment-removed",
                    text="Removed attachment",
                    parent_entity="message",
                    parent_external_id="message-attachment-coverage",
                ),
            ],
            batch_id="batch-attachment-initial",
        )
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="message",
            external_id="message-attachment-coverage",
        ),
        entity="attachment",
        complete=True,
    )

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-attachment-coverage",
                    text="Message without attachment",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-coverage",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-attachment-removed",
            coverage=[claim],
        )
    )

    assert receipt.tombstones == 1
    assert artifact_store.count("attachment") == 0


def test_redaction_clears_current_and_prior_revision_payloads(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch(text="Sensitive text"))
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    operation="redact",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    assert receipt.redactions == 1
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    )
    assert current.text_content == ""
    assert current.redacted_at is not None
    assert artifact_store.revision_payloads(current.artifact_id)[:-1] == [None]


@pytest.mark.parametrize("redaction_sequence", [None, 4, 5])
def test_explicit_redaction_overrides_missing_older_or_equal_source_ordering(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
    redaction_sequence: int | None,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="redaction-order-conversation",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="redaction-order-message",
                    text="privacyordermarker",
                    parent_entity="conversation",
                    parent_external_id="redaction-order-conversation",
                    source_sequence=5,
                ),
            ],
            batch_id="redaction-order-initial",
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="redaction-order-message",
                    parent_entity="conversation",
                    parent_external_id="redaction-order-conversation",
                    operation="redact",
                    source_sequence=redaction_sequence,
                )
            ],
            batch_id=f"redaction-order-{redaction_sequence}",
        )
    )

    current = artifact_store.get_by_external_id(
        "chat-source",
        "workspace",
        "message",
        "redaction-order-message",
    )
    assert receipt.redactions == 1
    assert receipt.conflicts == 0
    assert current.redacted_at is not None
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
            assert connection.execute(
                "SELECT count(*) FROM artifacts_fts WHERE artifacts_fts MATCH ?",
                ("privacyordermarker",),
            ).fetchone()[0] == 0


def test_redaction_suppresses_all_later_upsert_payloads(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    marker = "rawcontentmustnotreturn"
    artifact_store.apply_batch(message_batch(text="Initial sensitive text"))
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-17",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    operation="redact",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-redact",
        )
    )
    for suffix, source_time in (
        ("stale", "2026-01-02T10:30:00Z"),
        ("equal", "2026-01-02T11:00:00Z"),
        ("newer", "2026-01-02T12:00:00Z"),
    ):
        receipt = artifact_store.apply_batch(
            _batch(
                [
                    _event(
                        entity="message",
                        external_id="message-17",
                        text=f"{marker}-{suffix}",
                        parent_entity="conversation",
                        parent_external_id="conversation-1",
                        source_updated_at=source_time,
                    )
                ],
                batch_id=f"batch-{suffix}",
            )
        )
        assert receipt.redactions == 1

    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    )
    assert current.redacted_at is not None
    assert current.text_content == ""
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        later_payloads = connection.execute(
            "SELECT payload_json FROM artifact_events "
            "WHERE artifact_id = ? AND operation = 'upsert'",
            (current.artifact_id,),
        ).fetchall()
        searchable = connection.execute(
            "SELECT count(*) FROM artifacts_fts WHERE artifacts_fts MATCH ?",
            (marker,),
        ).fetchone()[0]
    assert all(row[0] is None for row in later_payloads)
    assert searchable == 0


def test_parent_only_correction_updates_the_current_parent(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-1",
                    text="First conversation",
                ),
                _event(
                    entity="conversation",
                    external_id="conversation-2",
                    text="Second conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-parent-fix",
                    text="Stable text",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ]
        )
    )
    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-parent-fix",
                    text="Stable text",
                    parent_entity="conversation",
                    parent_external_id="conversation-2",
                    source_updated_at="2026-01-02T10:00:00Z",
                )
            ],
            batch_id="batch-parent-fix",
        )
    )
    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-parent-fix"
    )
    assert receipt.accepted == 1
    assert current.parent_artifact_id == artifact_id(
        "chat-source", "workspace", "conversation", "conversation-2"
    )
    assert artifact_store.event_count(current.artifact_id) == 2


def test_child_before_parent_and_placeholders_fill_cleanly(
    artifact_settings: Settings,
    artifact_store: ArtifactStore,
) -> None:
    from ai_memory_mcp.artifacts.context import active_context_rows
    from ai_memory_mcp.artifacts.distillation import list_pending_distillations
    from ai_memory_mcp.artifacts.schema import connect_artifact_db
    from ai_memory_mcp.artifacts.search import ArtifactSearch
    from ai_memory_mcp.service import MemoryService

    child = _event(
        entity="message",
        external_id="message-1",
        text="Child message before parent arrives",
        parent_entity="conversation",
        parent_external_id="conversation-1",
        source_sequence=1,
    )
    parent = _event(
        entity="conversation",
        external_id="conversation-1",
        title="Real conversation title",
        text="Parent body",
        source_sequence=1,
    )
    # Child before parent in the same batch succeeds.
    receipt = artifact_store.apply_batch(_batch([child, parent], batch_id="child-first"))
    assert receipt.accepted == 2
    assert artifact_store.count() == 2

    # Missing parent, missing link target, and missing coverage parent create
    # hidden placeholders that never show in counts, search, recall, pending,
    # or context, and never hide a real child.
    orphan = _event(
        entity="message",
        external_id="orphan-message",
        text="Orphan signal phrase zephyr",
        parent_entity="conversation",
        parent_external_id="missing-conv",
        links=[
            {
                "relation": "reply-to",
                "target": {"entity": "message", "external_id": "missing-reply"},
            }
        ],
        source_sequence=1,
    )
    orphan_batch = _batch(
        [orphan],
        batch_id="orphan-batch",
        coverage=[
            {
                "parent": {"entity": "conversation", "external_id": "missing-cov"},
                "entity": "message",
                "complete": True,
            }
        ],
    )
    orphan_receipt = artifact_store.apply_batch(orphan_batch)
    assert orphan_receipt.accepted == 1
    # Only the 3 real artifacts are counted; the 3 placeholders stay hidden.
    assert artifact_store.count() == 3
    assert artifact_store.count("conversation") == 1
    assert artifact_store.count("message") == 2

    search = ArtifactSearch(artifact_settings)
    hits = search.search("zephyr", limit=10)
    assert [hit.external_id for hit in hits] == ["orphan-message"]
    assert hits[0].parent_artifact_uri is None
    assert search.search("missing-conv", limit=10) == []
    assert search.search("missing-reply", limit=10) == []
    assert search.search("missing-cov", limit=10) == []

    pending_ids = {
        candidate.artifact_id
        for candidate in list_pending_distillations(artifact_settings, limit=20)
    }
    missing_conv_id = artifact_id(
        "chat-source", "workspace", "conversation", "missing-conv"
    )
    assert missing_conv_id not in pending_ids

    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as conn:
        ctx = active_context_rows(conn, missing_conv_id, "conversation")
        assert [row["external_id"] for row in ctx] == ["orphan-message"]

    service = MemoryService(artifact_settings)
    assert service.sync().ok
    recalled = service.recall("zephyr", limit=5)
    assert recalled.evidence
    assert recalled.evidence[0].parent_artifact_uri is None
    assert "zephyr" in recalled.model_dump_json()
    assert "missing-conv" not in recalled.model_dump_json()

    # Filling the placeholders in a later batch accepts them cleanly.
    fill_receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="missing-conv",
                    title="Later conversation",
                    text="Filled later",
                ),
                _event(
                    entity="message",
                    external_id="missing-reply",
                    text="Original message filled later",
                    parent_entity="conversation",
                    parent_external_id="missing-conv",
                ),
            ],
            batch_id="fill-placeholders",
        )
    )
    assert fill_receipt.accepted == 2
    assert artifact_store.count() == 5
    pending_after = {
        candidate.artifact_id
        for candidate in list_pending_distillations(artifact_settings, limit=20)
    }
    assert missing_conv_id in pending_after
    hits_after = search.search("zephyr", limit=10)
    assert hits_after[0].parent_artifact_uri == f"artifact://conversation/{missing_conv_id}"


@pytest.mark.parametrize("operation", ["delete", "redact"])
def test_delete_and_redact_of_placeholder_parent_holds_and_hides_children(
    artifact_settings: Settings,
    artifact_store: ArtifactStore,
    operation: str,
) -> None:
    from ai_memory_mcp.artifacts.search import ArtifactSearch

    conv_ext = f"ph-{operation}-conv"
    msg_ext = f"ph-{operation}-msg"
    child = _event(
        entity="message",
        external_id=msg_ext,
        text=f"Placeholder {operation} child signal",
        parent_entity="conversation",
        parent_external_id=conv_ext,
        source_updated_at="2026-01-02T10:05:00Z",
    )
    assert artifact_store.apply_batch(_batch([child], batch_id=f"ph-{operation}-1")).accepted == 1
    search = ArtifactSearch(artifact_settings)
    hits = search.search(f"Placeholder {operation} child", limit=5)
    assert [hit.external_id for hit in hits] == [msg_ext]
    assert hits[0].parent_artifact_uri is None

    remove_event = _event(
        entity="conversation",
        external_id=conv_ext,
        operation=operation,  # type: ignore[arg-type]
        source_updated_at="2026-01-02T10:09:00Z",
    )
    remove_receipt = artifact_store.apply_batch(
        _batch([remove_event], batch_id=f"ph-{operation}-2")
    )
    if operation == "delete":
        assert remove_receipt.tombstones >= 1
    else:
        assert remove_receipt.redactions == 1

    # Children under the deleted or redacted placeholder parent are now hidden.
    assert search.search(f"Placeholder {operation} child", limit=5) == []

    # An older upsert for the placeholder parent stays stale (delete) or redacted (redact).
    older_parent = _event(
        entity="conversation",
        external_id=conv_ext,
        title="Older parent arrives late",
        text="Should not resurrect",
        source_updated_at="2026-01-02T10:01:00Z",
    )
    older_receipt = artifact_store.apply_batch(
        _batch([older_parent], batch_id=f"ph-{operation}-3")
    )
    assert older_receipt.accepted == 0
    if operation == "delete":
        assert older_receipt.stale == 1
    else:
        assert older_receipt.redactions == 1
    assert search.search(f"Placeholder {operation} child", limit=5) == []


def test_complete_coverage_tombstones_an_omitted_child(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch())
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-1",
        ),
        entity="message",
        complete=True,
    )
    receipt = artifact_store.apply_batch(
        _batch([], batch_id="batch-2", coverage=[claim])
    )
    assert receipt.tombstones == 1
    assert artifact_store.count("message") == 0


def test_conflicting_parent_snapshot_cannot_drive_coverage_tombstones(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-legacy-replay",
                    text="Current conversation",
                    source_updated_at="2026-01-02T11:00:00Z",
                ),
                _event(
                    entity="message",
                    external_id="message-legacy-replay",
                    text="Current message",
                    parent_entity="conversation",
                    parent_external_id="conversation-legacy-replay",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="batch-current-parent",
        )
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-legacy-replay",
        ),
        entity="message",
        complete=True,
    )

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-legacy-replay",
                    text=None,
                )
            ],
            batch_id="batch-conflicting-parent",
            coverage=[claim],
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        coverage_count = connection.execute(
            "SELECT count(*) FROM artifact_coverage WHERE batch_id = ?",
            ("batch-conflicting-parent",),
        ).fetchone()[0]
    assert receipt.conflicts == 1
    assert receipt.tombstones == 0
    assert artifact_store.count("message") == 1
    assert coverage_count == 0


def test_duplicate_complete_coverage_is_applied_once(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(message_batch())
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-1",
        ),
        entity="message",
        complete=True,
    )

    receipt = artifact_store.apply_batch(
        _batch([], batch_id="batch-duplicate-coverage", coverage=[claim, claim])
    )

    assert receipt.tombstones == 1
    with connect_artifact_db(artifact_settings.artifact_db, read_only=True) as connection:
        coverage_rows = connection.execute(
            "SELECT count(*) FROM artifact_coverage WHERE batch_id = ?",
            ("batch-duplicate-coverage",),
        ).fetchone()[0]
    assert coverage_rows == 1


def test_authoritative_replay_restores_a_coverage_tombstone(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    original = message_batch(batch_id="batch-replay-original")
    artifact_store.apply_batch(original)
    message = original.events[1]
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-1",
        ),
        entity="message",
        complete=True,
    )
    artifact_store.apply_batch(
        _batch(
            [],
            batch_id="batch-replay-coverage",
            coverage=[claim],
            observed_at=datetime(2026, 1, 2, 13, 0, tzinfo=timezone.utc),
        )
    )
    message_id = artifact_id(
        "chat-source", "workspace", "message", "message-17"
    )
    assert artifact_store.count("message") == 0
    assert artifact_store.event_count(message_id) == 2

    restored = artifact_store.apply_batch(
        _batch(
            [message],
            batch_id="batch-replay-restored",
            observed_at=datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc),
        )
    )

    current = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "message-17"
    )
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        dispositions = connection.execute(
            "SELECT disposition FROM artifact_batch_events WHERE batch_id = ?",
            ("batch-replay-restored",),
        ).fetchall()
    assert restored.accepted == 1
    assert current.deleted_at is None
    assert current.text_content == "Use the blue setting."
    assert artifact_store.event_count(message_id) == 2
    assert [row[0] for row in dispositions] == ["accepted"]


def test_delayed_complete_coverage_does_not_tombstone_a_newer_child(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    newer_observation = datetime(2026, 1, 2, 13, 0, tzinfo=timezone.utc)
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-newer",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-newer",
                    text="Newer message",
                    parent_entity="conversation",
                    parent_external_id="conversation-newer",
                ),
            ],
            batch_id="batch-newer",
            observed_at=newer_observation,
        )
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-newer",
        ),
        entity="message",
        complete=True,
    )

    receipt = artifact_store.apply_batch(
        _batch([], batch_id="batch-delayed-coverage", coverage=[claim])
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        coverage_count = connection.execute(
            "SELECT count(*) FROM artifact_coverage WHERE batch_id = ?",
            ("batch-delayed-coverage",),
        ).fetchone()[0]
    assert receipt.tombstones == 0
    assert artifact_store.count("message") == 1
    assert coverage_count == 1


def test_delayed_upsert_does_not_restore_a_newer_coverage_tombstone(
    artifact_store: ArtifactStore,
) -> None:
    initial_observation = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    coverage_observation = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-covered",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-covered-late",
                    text="Initial message",
                    parent_entity="conversation",
                    parent_external_id="conversation-covered",
                    source_updated_at="2026-01-01T10:00:00Z",
                ),
            ],
            batch_id="batch-covered-initial",
            observed_at=initial_observation,
        )
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-covered",
        ),
        entity="message",
        complete=True,
    )
    artifact_store.apply_batch(
        _batch(
            [],
            batch_id="batch-covered-delete",
            coverage=[claim],
            observed_at=coverage_observation,
        )
    )

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-covered-late",
                    text="Delayed edit",
                    parent_entity="conversation",
                    parent_external_id="conversation-covered",
                    source_updated_at="2026-01-01T10:30:00Z",
                )
            ],
            batch_id="batch-covered-delayed-edit",
            observed_at=datetime(2026, 1, 1, 13, 0, tzinfo=timezone.utc),
        )
    )

    assert receipt.stale == 1
    assert artifact_store.count("message") == 0


def test_recurring_meetings_can_share_conversation_and_calendar_aliases(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    first = _event(
        entity="meeting",
        external_id="conversation:series-chat:2026-01-02T09:00:00Z",
        text="First occurrence",
        parent_entity="conversation",
        parent_external_id="series-chat",
    )
    second = _event(
        entity="meeting",
        external_id="conversation:series-chat:2026-01-09T09:00:00Z",
        text="Second occurrence",
        parent_entity="conversation",
        parent_external_id="series-chat",
    )
    for meeting in (first, second):
        assert isinstance(meeting.payload, ArtifactPayload)
        meeting.payload.aliases = [
            ArtifactAlias(kind="conversation-id", value="series-chat"),
            ArtifactAlias(kind="calendar-id", value="series-calendar"),
        ]

    receipt = artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="series-chat",
                    text="Recurring meeting chat",
                ),
                first,
                second,
            ],
            batch_id="batch-recurring-meetings",
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        shared_alias_counts = dict(
            connection.execute(
                "SELECT alias_kind, count(*) FROM artifact_aliases "
                "WHERE alias_value IN ('series-chat', 'series-calendar') "
                "GROUP BY alias_kind"
            )
        )
    assert receipt.accepted == 3
    assert shared_alias_counts == {"calendar-id": 2, "conversation-id": 2}


def test_coverage_tombstone_adds_revision_evidence_and_clears_relations(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
    tmp_path: Path,
) -> None:
    source = tmp_path / "message-object.txt"
    source.write_text("neutral attachment body", encoding="utf-8")
    conversation = _event(
        entity="conversation",
        external_id="conversation-1",
        text="Conversation",
    )
    attachment = _event(
        entity="attachment",
        external_id="attachment-1",
        text="Attachment",
        parent_entity="conversation",
        parent_external_id="conversation-1",
    )
    message = _event(
        entity="message",
        external_id="message-covered",
        text="Covered message",
        parent_entity="conversation",
        parent_external_id="conversation-1",
        links=[
            {
                "relation": "contains",
                "target": {
                    "entity": "attachment",
                    "external_id": "attachment-1",
                },
            }
        ],
    )
    assert isinstance(message.payload, ArtifactPayload)
    message.payload.aliases = [ArtifactAlias(kind="message", value="alias-1")]
    message.payload.object = ArtifactObjectInput(local_source_path=source)
    artifact_store.apply_batch(_batch([conversation, attachment, message]))
    message_id = artifact_id(
        "chat-source", "workspace", "message", "message-covered"
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-1",
        ),
        entity="message",
        complete=True,
    )
    artifact_store.apply_batch(
        _batch([], batch_id="batch-coverage-delete", coverage=[claim])
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        current = connection.execute(
            "SELECT last_event_id, deleted_at FROM artifacts WHERE artifact_id = ?",
            (message_id,),
        ).fetchone()
        events = connection.execute(
            "SELECT event_id, operation, payload_json FROM artifact_events "
            "WHERE artifact_id = ? ORDER BY rowid",
            (message_id,),
        ).fetchall()
        relation_counts = {
            "aliases": connection.execute(
                "SELECT count(*) FROM artifact_aliases WHERE artifact_id = ?",
                (message_id,),
            ).fetchone()[0],
            "links": connection.execute(
                "SELECT count(*) FROM artifact_links WHERE source_artifact_id = ?",
                (message_id,),
            ).fetchone()[0],
            "objects": connection.execute(
                "SELECT count(*) FROM artifact_object_links WHERE artifact_id = ?",
                (message_id,),
            ).fetchone()[0],
        }
    assert current["deleted_at"] is not None
    assert [row["operation"] for row in events] == ["upsert", "delete"]
    assert events[-1]["payload_json"] is None
    assert current["last_event_id"] == events[-1]["event_id"]
    assert relation_counts == {"aliases": 0, "links": 0, "objects": 0}


def test_incomplete_coverage_does_not_tombstone(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch())
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-1",
        ),
        entity="message",
        complete=False,
    )
    artifact_store.apply_batch(_batch([], batch_id="batch-2", coverage=[claim]))
    assert artifact_store.count("message") == 1


def test_non_system_message_marks_conversation_for_distillation(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(message_batch())
    state = artifact_store.distillation_status(
        "chat-source", "workspace", "conversation", "conversation-1"
    )
    assert state == "pending"


def test_system_message_does_not_mark_conversation_for_distillation(
    artifact_store: ArtifactStore,
) -> None:
    events = [
        _event(
            entity="conversation",
            external_id="conversation-1",
            text="Conversation",
        ),
        _event(
            entity="message",
            external_id="message-1",
            text="Person joined",
            parent_entity="conversation",
            parent_external_id="conversation-1",
            classification="system",
        ),
    ]
    artifact_store.apply_batch(_batch(events))
    assert (
        artifact_store.distillation_status(
            "chat-source", "workspace", "conversation", "conversation-1"
        )
        is None
    )


def test_normal_message_reclassified_as_system_reopens_distillation(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-reclassified-system",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-reclassified-system",
                    text="A decision was recorded.",
                    parent_entity="conversation",
                    parent_external_id="conversation-reclassified-system",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="batch-reclassified-system-initial",
        )
    )
    conversation_id = artifact_id(
        "chat-source",
        "workspace",
        "conversation",
        "conversation-reclassified-system",
    )
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id = ?",
            (conversation_id,),
        )

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-reclassified-system",
                    text="Person joined",
                    parent_entity="conversation",
                    parent_external_id="conversation-reclassified-system",
                    classification="system",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-reclassified-system-correction",
        )
    )

    assert artifact_store.distillation_status(
        "chat-source",
        "workspace",
        "conversation",
        "conversation-reclassified-system",
    ) == "pending"


@pytest.mark.parametrize("operation", ["delete", "redact"])
def test_system_message_removal_does_not_trigger_distillation(
    artifact_store: ArtifactStore,
    operation: str,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-system",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-system",
                    text="Person joined",
                    parent_entity="conversation",
                    parent_external_id="conversation-system",
                    classification="system",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="batch-system",
        )
    )
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-system",
                    parent_entity="conversation",
                    parent_external_id="conversation-system",
                    operation=operation,
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id=f"batch-system-{operation}",
        )
    )
    assert artifact_store.distillation_status(
        "chat-source", "workspace", "conversation", "conversation-system"
    ) is None


def test_system_message_coverage_tombstone_does_not_trigger_distillation(
    artifact_store: ArtifactStore,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-system",
                    text="Conversation",
                ),
                _event(
                    entity="message",
                    external_id="message-system",
                    text="Person joined",
                    parent_entity="conversation",
                    parent_external_id="conversation-system",
                    classification="system",
                ),
            ],
            batch_id="batch-system",
        )
    )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="conversation",
            external_id="conversation-system",
        ),
        entity="message",
        complete=True,
    )
    artifact_store.apply_batch(
        _batch([], batch_id="batch-system-coverage", coverage=[claim])
    )
    assert artifact_store.distillation_status(
        "chat-source", "workspace", "conversation", "conversation-system"
    ) is None


def test_related_chat_message_reopens_meeting_and_changes_its_digest(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-1",
                    text="Meeting chat",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-1",
                    text="Review meeting",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    links=[
                        {
                            "relation": "related-chat",
                            "target": {
                                "entity": "conversation",
                                "external_id": "conversation-1",
                            },
                        }
                    ],
                ),
                _event(
                    entity="message",
                    external_id="message-1",
                    text="Use the first release check.",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ]
        )
    )
    meeting_id = artifact_id(
        "chat-source",
        "workspace",
        "meeting",
        "meeting-1",
    )
    empty_digest = hashlib.sha256().hexdigest()
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        initial = connection.execute(
            "SELECT latest_source_digest FROM distillation_state "
            "WHERE artifact_id = ?",
            (meeting_id,),
        ).fetchone()
        assert initial is not None
        assert initial[0] != empty_digest
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id = ?",
            (meeting_id,),
        )

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="message",
                    external_id="message-2",
                    text="Use the second release check.",
                    parent_entity="conversation",
                    parent_external_id="conversation-1",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-2",
        )
    )
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        changed = connection.execute(
            "SELECT status, latest_source_digest FROM distillation_state "
            "WHERE artifact_id = ?",
            (meeting_id,),
        ).fetchone()
    assert changed is not None
    assert changed["status"] == "pending"
    assert changed["latest_source_digest"] != initial[0]


def test_attachment_upsert_reopens_conversation_and_related_meeting(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    related = [
        {
            "relation": "related-chat",
            "target": {
                "entity": "conversation",
                "external_id": "conversation-attachment-root",
            },
        }
    ]
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-attachment-root",
                    text="Attachment chat",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-attachment-root",
                    text="Attachment meeting",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-root",
                    links=related,
                ),
                _event(
                    entity="message",
                    external_id="message-attachment-root",
                    text="Read the evidence.",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-root",
                ),
            ],
            batch_id="batch-attachment-roots",
        )
    )
    root_ids = [
        artifact_id(
            "chat-source",
            "workspace",
            entity,
            external_id,
        )
        for entity, external_id in (
            ("conversation", "conversation-attachment-root"),
            ("meeting", "meeting-attachment-root"),
        )
    ]
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        before = {
            row["artifact_id"]: row["latest_source_digest"]
            for row in connection.execute(
                "SELECT artifact_id, latest_source_digest FROM distillation_state "
                "WHERE artifact_id IN (?, ?)",
                root_ids,
            )
        }
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id IN (?, ?)",
            root_ids,
        )

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="attachment",
                    external_id="attachment-new-evidence",
                    text="New attachment evidence",
                    parent_entity="message",
                    parent_external_id="message-attachment-root",
                )
            ],
            batch_id="batch-attachment-upsert",
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        after = connection.execute(
            "SELECT artifact_id, status, latest_source_digest "
            "FROM distillation_state WHERE artifact_id IN (?, ?)",
            root_ids,
        ).fetchall()
    assert {row["status"] for row in after} == {"pending"}
    assert all(
        row["latest_source_digest"] != before[row["artifact_id"]]
        for row in after
    )


def test_attachment_coverage_removal_reopens_distillation_roots(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    related = [
        {
            "relation": "related-chat",
            "target": {
                "entity": "conversation",
                "external_id": "conversation-attachment-remove",
            },
        }
    ]
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-attachment-remove",
                    text="Attachment removal chat",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-attachment-remove",
                    text="Attachment removal meeting",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-remove",
                    links=related,
                ),
                _event(
                    entity="message",
                    external_id="message-attachment-remove",
                    text="Read the attached evidence.",
                    parent_entity="conversation",
                    parent_external_id="conversation-attachment-remove",
                ),
                _event(
                    entity="attachment",
                    external_id="attachment-old-evidence",
                    text="Old attachment evidence",
                    parent_entity="message",
                    parent_external_id="message-attachment-remove",
                ),
            ],
            batch_id="batch-attachment-remove-initial",
        )
    )
    root_ids = [
        artifact_id("chat-source", "workspace", entity, external_id)
        for entity, external_id in (
            ("conversation", "conversation-attachment-remove"),
            ("meeting", "meeting-attachment-remove"),
        )
    ]
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        before = {
            row["artifact_id"]: row["latest_source_digest"]
            for row in connection.execute(
                "SELECT artifact_id, latest_source_digest FROM distillation_state "
                "WHERE artifact_id IN (?, ?)",
                root_ids,
            )
        }
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id IN (?, ?)",
            root_ids,
        )
    claim = CoverageClaim(
        parent=ArtifactReference(
            entity="message",
            external_id="message-attachment-remove",
        ),
        entity="attachment",
        complete=True,
    )

    artifact_store.apply_batch(
        _batch(
            [],
            batch_id="batch-attachment-remove-coverage",
            coverage=[claim],
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        after = connection.execute(
            "SELECT artifact_id, status, latest_source_digest "
            "FROM distillation_state WHERE artifact_id IN (?, ?)",
            root_ids,
        ).fetchall()
    assert {row["status"] for row in after} == {"pending"}
    assert all(
        row["latest_source_digest"] != before[row["artifact_id"]]
        for row in after
    )


def test_meeting_owned_attachment_reopens_meeting_distillation(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-direct-attachment",
                    text="Conversation",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-direct-attachment",
                    text="Meeting",
                    parent_entity="conversation",
                    parent_external_id="conversation-direct-attachment",
                ),
                _event(
                    entity="message",
                    external_id="conversation-direct-message",
                    text="Conversation evidence",
                    parent_entity="conversation",
                    parent_external_id="conversation-direct-attachment",
                ),
            ],
            batch_id="batch-meeting-attachment-root",
        )
    )
    meeting_id = artifact_id(
        "chat-source",
        "workspace",
        "meeting",
        "meeting-direct-attachment",
    )
    conversation_id = artifact_id(
        "chat-source",
        "workspace",
        "conversation",
        "conversation-direct-attachment",
    )
    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        initial = connection.execute(
            "SELECT latest_source_digest FROM distillation_state "
            "WHERE artifact_id = ?",
            (meeting_id,),
        ).fetchone()[0]
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id IN (?, ?)",
            (meeting_id, conversation_id),
        )

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="attachment",
                    external_id="meeting-direct-evidence",
                    text="Meeting attachment evidence",
                    parent_entity="meeting",
                    parent_external_id="meeting-direct-attachment",
                )
            ],
            batch_id="batch-meeting-attachment-added",
        )
    )

    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        changed = connection.execute(
            "SELECT status, latest_source_digest FROM distillation_state "
            "WHERE artifact_id = ?",
            (meeting_id,),
        ).fetchone()
        conversation_status = connection.execute(
            "SELECT status FROM distillation_state WHERE artifact_id = ?",
            (conversation_id,),
        ).fetchone()[0]
    assert changed["status"] == "pending"
    assert changed["latest_source_digest"] != initial
    assert conversation_status == "distilled"

    with connect_artifact_db(artifact_settings.artifact_db) as connection:
        connection.execute(
            "UPDATE distillation_state SET status = 'distilled' "
            "WHERE artifact_id = ?",
            (meeting_id,),
        )
    artifact_store.apply_batch(
        _batch(
            [],
            batch_id="batch-meeting-attachment-coverage",
            coverage=[
                CoverageClaim(
                    parent=ArtifactReference(
                        entity="meeting",
                        external_id="meeting-direct-attachment",
                    ),
                    entity="attachment",
                    complete=True,
                )
            ],
        )
    )
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        statuses = {
            row["artifact_id"]: row["status"]
            for row in connection.execute(
                "SELECT artifact_id, status FROM distillation_state "
                "WHERE artifact_id IN (?, ?)",
                (meeting_id, conversation_id),
            )
        }
    assert statuses[meeting_id] == "pending"
    assert statuses[conversation_id] == "distilled"


def test_meeting_digest_excludes_sibling_meeting_descendants(
    artifact_store: ArtifactStore,
    artifact_settings: Settings,
) -> None:
    related = [
        {
            "relation": "related-chat",
            "target": {
                "entity": "conversation",
                "external_id": "conversation-shared",
            },
        }
    ]
    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="conversation",
                    external_id="conversation-shared",
                    text="Shared chat",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-one",
                    text="Meeting one",
                    parent_entity="conversation",
                    parent_external_id="conversation-shared",
                    links=related,
                ),
                _event(
                    entity="transcript",
                    external_id="transcript-one",
                    text="Transcript one",
                    parent_entity="meeting",
                    parent_external_id="meeting-one",
                ),
                _event(
                    entity="transcript-cue",
                    external_id="cue-one",
                    text="Cue one",
                    parent_entity="transcript",
                    parent_external_id="transcript-one",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
                _event(
                    entity="meeting",
                    external_id="meeting-two",
                    text="Meeting two",
                    parent_entity="conversation",
                    parent_external_id="conversation-shared",
                    links=related,
                ),
                _event(
                    entity="transcript",
                    external_id="transcript-two",
                    text="Transcript two",
                    parent_entity="meeting",
                    parent_external_id="meeting-two",
                ),
                _event(
                    entity="transcript-cue",
                    external_id="cue-two",
                    text="Cue two",
                    parent_entity="transcript",
                    parent_external_id="transcript-two",
                    source_updated_at="2026-01-02T10:00:00Z",
                ),
            ],
            batch_id="batch-shared-meetings",
        )
    )
    meeting_one = artifact_id(
        "chat-source", "workspace", "meeting", "meeting-one"
    )
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        before = ArtifactStore._source_digest(connection, meeting_one)

    artifact_store.apply_batch(
        _batch(
            [
                _event(
                    entity="transcript-cue",
                    external_id="cue-two",
                    text="Changed cue two",
                    parent_entity="transcript",
                    parent_external_id="transcript-two",
                    source_updated_at="2026-01-02T11:00:00Z",
                )
            ],
            batch_id="batch-change-sibling",
        )
    )
    with connect_artifact_db(
        artifact_settings.artifact_db,
        read_only=True,
    ) as connection:
        after = ArtifactStore._source_digest(connection, meeting_one)
    assert after == before


def _jsonl(*records: dict[str, object]) -> str:
    return "".join(json.dumps(record) + "\n" for record in records)


def _manifest(event_count: int = 1) -> dict[str, object]:
    return {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "batch-1",
        "source": "chat-source",
        "source_instance": "workspace",
        "observed_at": "2026-01-02T12:00:00Z",
        "event_count": event_count,
    }


def _message_record(source_payload: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": "message",
        "operation": "upsert",
        "external_id": "message-1",
        "payload": {
            "text": "Neutral text",
            "content_format": "plain",
            "source_payload": source_payload or {},
        },
    }


def test_jsonl_parser_hashes_the_exact_input() -> None:
    raw = _jsonl(_manifest(), _message_record())
    parsed = read_artifact_batch(io.BytesIO(raw.encode()))
    from hashlib import sha256

    assert parsed.input_sha256 == sha256(raw.encode()).hexdigest()
    assert len(parsed.events) == 1


def test_jsonl_parser_distinguishes_crlf_from_lf_input() -> None:
    from hashlib import sha256

    lf = _jsonl(_manifest(), _message_record()).encode()
    crlf = lf.replace(b"\n", b"\r\n")

    lf_batch = read_artifact_batch(io.BytesIO(lf))
    crlf_batch = read_artifact_batch(io.BytesIO(crlf))

    assert lf_batch.input_sha256 == sha256(lf).hexdigest()
    assert crlf_batch.input_sha256 == sha256(crlf).hexdigest()
    assert lf_batch.input_sha256 != crlf_batch.input_sha256


@pytest.mark.parametrize(
    "raw,match",
    [
        ("not json\n", "JSON"),
        (_jsonl(_message_record()), "manifest"),
        (_jsonl(_manifest(2), _message_record()), "event count"),
        (_jsonl(_manifest(), _manifest()), "manifest"),
    ],
)
def test_jsonl_parser_rejects_invalid_streams(raw: str, match: str) -> None:
    with pytest.raises((ValueError, ValidationError), match=match):
        read_artifact_batch(io.BytesIO(raw.encode()))


def test_jsonl_parser_rejects_oversized_input() -> None:
    raw = _jsonl(_manifest(), _message_record())

    class BoundedStream(io.BytesIO):
        requested_sizes: list[int]

        def __init__(self, value: bytes) -> None:
            super().__init__(value)
            self.requested_sizes = []

        def read(self, size: int = -1) -> bytes:
            self.requested_sizes.append(size)
            return super().read(size)

    stream = BoundedStream(raw.encode())
    with pytest.raises(ValueError, match="size"):
        read_artifact_batch(stream, max_bytes=10)
    assert stream.requested_sizes == [11]
    assert stream.tell() == 11


@pytest.mark.parametrize(
    "text,payload,secret_value",
    [
        (
            "Helios deploy token access_token=tok" + "9988776655",
            {"nested": {"access_token": "tok" + "9988776655"}},
            "tok" + "9988776655",
        ),
        (
            "Helios temporaryDownloadUrl=https://example.invalid/file",
            {"temporaryDownloadUrl": "https://example.invalid/file"},
            "https://example.invalid/file",
        ),
        (
            "Helios signed link https://example.invalid/file?sig=" + "AbCdEf0123456789",
            {"url": "https://example.invalid/file?sig=" + "AbCdEf0123456789"},
            "AbCdEf0123456789",
        ),
    ],
)
def test_jsonl_parser_accepts_secret_material_and_recall_masks_by_default(
    artifact_settings: Settings,
    text: str,
    payload: dict[str, object],
    secret_value: str,
) -> None:
    from ai_memory_mcp.service import MemoryService

    record = _message_record(payload)
    record["payload"]["text"] = text  # type: ignore[index]
    raw = _jsonl(_manifest(), record)
    parsed = read_artifact_batch(io.BytesIO(raw.encode()))
    assert parsed.events[0].payload.source_payload == payload

    receipt = ArtifactStore(artifact_settings).apply_batch(parsed)
    assert receipt.accepted == 1
    stored = ArtifactStore(artifact_settings).get_by_external_id(
        "chat-source", "workspace", "message", "message-1"
    )
    assert stored.text_content == text
    assert secret_value in stored.payload_json

    service = MemoryService(artifact_settings)
    assert service.sync().ok
    masked = service.recall("Helios", limit=5)
    assert masked.evidence
    assert secret_value not in masked.model_dump_json()
    assert "[REDACTED_" in masked.model_dump_json()
    unmasked = service.recall("Helios", limit=5, include_secrets=True)
    assert secret_value in "\n".join(item.text for item in unmasked.evidence)


def test_jsonl_parser_resilience_and_field_errors(
    artifact_store: ArtifactStore,
) -> None:
    # Raw U+2028, U+2029, U+0085, UTF-8 BOM, lone surrogates, and long strings.
    long_title = "T" * 2500
    long_author = "A" * 600
    long_alias = "https://example.invalid/" + "x" * 4500
    event = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": "message",
        "operation": "upsert",
        "external_id": "resilient-msg",
        "payload": {
            "title": long_title,
            "text": "line\u2028sep\u2029nel\u0085cut ",
            "content_format": "plain",
            "author": {"name": long_author},
            "aliases": [{"kind": "url", "value": long_alias}],
            "source_payload": {"x": float("nan")},
        },
    }
    manifest = _manifest(1)
    raw = b"\xef\xbb\xbf" + (
        json.dumps(manifest, ensure_ascii=False)
        + "\r\n"
        + json.dumps(event, ensure_ascii=False).replace("cut ", "cut \\ud83d end")
        + "\r\n"
    ).encode("utf-8")
    parsed = read_artifact_batch(io.BytesIO(raw))
    receipt = artifact_store.apply_batch(parsed)
    assert receipt.accepted == 1
    stored = artifact_store.get_by_external_id(
        "chat-source", "workspace", "message", "resilient-msg"
    )
    assert stored.title == long_title
    assert stored.author_name == long_author
    assert "\ufffd" in stored.text_content
    assert "\u2028" in stored.text_content
    assert "\u2029" in stored.text_content
    assert "\u0085" in stored.text_content

    # Validation errors name the failing field path without leaking values.
    secret_bad = "Super" + "SecretBadValue99"
    bad_manifest = {**_manifest(1), "source": secret_bad}
    with pytest.raises(ValueError) as manifest_exc:
        read_artifact_batch(io.BytesIO(_jsonl(bad_manifest, _message_record()).encode()))
    assert "source" in str(manifest_exc.value)
    assert secret_bad not in str(manifest_exc.value)

    bad_event = {
        **_message_record(),
        "source_sequence": 2**63,
    }
    with pytest.raises(ValueError) as seq_exc:
        read_artifact_batch(io.BytesIO(_jsonl(_manifest(1), bad_event).encode()))
    assert "line 2" in str(seq_exc.value)
    assert "source_sequence" in str(seq_exc.value)

    bad_alias_event = _message_record()
    bad_alias_event["payload"]["aliases"] = [{"kind": "BadKind", "value": secret_bad}]  # type: ignore[index]
    with pytest.raises(ValueError) as alias_exc:
        read_artifact_batch(io.BytesIO(_jsonl(_manifest(1), bad_alias_event).encode()))
    assert "payload.aliases.0.kind" in str(alias_exc.value)
    assert secret_bad not in str(alias_exc.value)
