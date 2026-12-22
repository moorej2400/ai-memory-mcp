from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
)


def test_upsert_requires_a_payload() -> None:
    with pytest.raises(ValidationError, match="payload"):
        ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "message-17",
            }
        )


def test_delete_forbids_a_payload() -> None:
    with pytest.raises(ValidationError, match="payload"):
        ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "delete",
                "external_id": "message-17",
                "payload": {"title": "unexpected"},
            }
        )


def test_manifest_rejects_an_invalid_batch_id() -> None:
    with pytest.raises(ValidationError, match="batch_id"):
        ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": "bad batch path/../",
                "source": "teams",
                "source_instance": "work",
                "observed_at": "2026-08-13T10:00:00Z",
                "event_count": 0,
            }
        )


def test_event_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="unknown"):
        ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "message-17",
                "payload": {"text": "Useful text."},
                "unknown": "value",
            }
        )


def test_long_title_author_and_alias_are_accepted() -> None:
    event = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "message-long",
            "payload": {
                "title": "T" * 3000,
                "text": "Body",
                "author": {"name": "A" * 1000},
                "aliases": [{"kind": "url", "value": "https://example.invalid/" + "x" * 5000}],
            },
        }
    )
    assert len(event.payload.title or "") == 3000  # type: ignore[union-attr]


def test_source_sequence_rejects_above_signed_int64() -> None:
    with pytest.raises(ValidationError, match="source_sequence"):
        ArtifactEvent.model_validate(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": "message-huge-seq",
                "source_sequence": 2**63,
                "payload": {"text": "Body"},
            }
        )
