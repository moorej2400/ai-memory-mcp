"""Recall masks a secret value on every route, and include_secrets shows it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MASKING_WARNING, MemoryService
from ai_memory_mcp.text import mask_secrets_in_text


def test_masking_covers_the_key_words() -> None:
    masked, changed = mask_secrets_in_text(
        "passphrase: correct-horse-staple\nprivate_key=abcdef123456\n"
        "credentials: user:sample-value\napiKey = zyxwvu987"
    )
    assert changed
    assert "correct-horse-staple" not in masked
    assert "abcdef123456" not in masked
    assert "sample-value" not in masked
    assert "zyxwvu987" not in masked


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
def _write_note(root: Path, name: str, title: str, body: str) -> None:
    path = root / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            "---", f"memory_id: mem-{name}", f"title: {title}",
            "status: active", "---", "", f"# {title}", "", body, "",
        ]),
        encoding="utf-8",
    )


@pytest.fixture
def secret_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write_note(
        vault, "staging-db-password", "Staging database password",
        "The staging database password is password=SampleValue9876 for the test user.",
    )
    _write_note(
        vault, "rotation", "Credential rotation",
        "Rotate each service credential every ninety days.",
    )
    _write_note(
        vault, "cache", "Cache policy",
        "The cache keeps entries for ten minutes.",
    )
    _write_note(vault, "Relay/hosts", "Relay hosts", "The relay runs on the north host.")
    _write_note(
        vault, "Relay/access", "Relay access",
        "The operator passphrase: SampleValue9876 opens the console.",
    )
    _write_note(
        vault, "api-key", "APIKey", "credentials:\n  password: SampleValue9876",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
        rerank_depth=10,
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    return settings


QUERY = "What is the staging database password?"


@pytest.mark.parametrize(
    ("query", "route", "memory_id"),
    ((QUERY, "search", "mem-staging-db-password"), ("show APIKey", "exact", "mem-api-key")),
)
def test_a_value_is_masked_without_include_secrets(
    secret_settings: Settings, query: str, route: str, memory_id: str
) -> None:
    service = MemoryService(secret_settings)
    unmasked = service.recall(query, include_secrets=True)
    masked = service.recall(query)
    for response in (unmasked, masked):
        assert response._diagnostics["route"] == route
        assert response.evidence[0].memory_id == memory_id
    assert "SampleValue9876" in unmasked.evidence[0].text
    assert MASKING_WARNING not in unmasked.warnings
    # The evidence stays, with the value masked.
    assert "SampleValue9876" not in masked.model_dump_json()
    assert "[REDACTED_SECRET]" in masked.evidence[0].text
    assert masked.warnings[-1] == MASKING_WARNING


def test_a_raw_message_is_masked_without_include_secrets(secret_settings: Settings) -> None:
    from ai_memory_mcp.artifacts.models import (
        ArtifactBatchManifest, ArtifactEvent, ParsedArtifactBatch,
    )
    from ai_memory_mcp.artifacts.store import ArtifactStore

    event = ArtifactEvent.model_validate({
        "schema": "ai-memory/artifact-event@1", "record": "event", "entity": "message",
        "operation": "upsert", "external_id": "msg-1",
        "source_updated_at": "2026-01-02T10:00:00Z",
        "payload": {
            "text": "The turnstile password: SampleValue9876 for the lobby",
            "occurred_at": "2026-01-02T10:00:00Z", "content_format": "plain",
        },
    })
    ArtifactStore(secret_settings).apply_batch(ParsedArtifactBatch(
        manifest=ArtifactBatchManifest.model_validate({
            "schema": "ai-memory/artifact-batch@1", "record": "batch",
            "batch_id": "raw-secret", "source": "chat-source",
            "source_instance": "workspace", "observed_at": "2026-01-02T12:00:00Z",
            "event_count": 1,
        }),
        events=[event], input_sha256="a" * 64,
    ))
    service = MemoryService(secret_settings)
    query = "What is the turnstile password?"
    unmasked = service.recall(query, source_label="chat-source", include_secrets=True)
    masked = service.recall(query, source_label="chat-source")
    assert "SampleValue9876" in unmasked.evidence[0].text
    assert masked.evidence[0].evidence_class == "raw"
    assert "SampleValue9876" not in masked.evidence[0].text


def test_the_worker_process_applies_include_secrets(secret_settings: Settings) -> None:
    from ai_memory_mcp.recall_worker import recall_in_worker

    masked = recall_in_worker(secret_settings, {"query": QUERY})
    assert "SampleValue9876" not in masked.model_dump_json()
    response = recall_in_worker(secret_settings, {"query": QUERY, "include_secrets": True})
    assert "SampleValue9876" in response.evidence[0].text


def test_the_tool_response_holds_evidence_and_no_answer_label(
    secret_settings: Settings,
) -> None:
    from ai_memory_mcp.server import create_server

    manager = create_server(secret_settings)._tool_manager
    payload = asyncio.run(manager.call_tool("memory_recall", {"query": QUERY})).model_dump(mode="json")
    assert payload["response_version"] == "3"
    assert not {"status", "decision"} & set(payload)
    assert "SampleValue9876" not in json.dumps(payload)


def test_the_tool_description_tells_the_caller_to_verify(secret_settings: Settings) -> None:
    from ai_memory_mcp.server import create_server

    tools = {tool.name: tool for tool in create_server(secret_settings)._tool_manager.list_tools()}
    assert " ".join(tools["memory_recall"].description.split()).startswith(
        "Search saved notes and raw records. Results are evidence, not verified answers. "
        "Check `execution` first. Verify each requested fact against the cited text. If the "
        "evidence does not state it, say so. An exact match identifies a record, not an "
        "answer. Only an empty result from a complete recall means that nothing was found "
        "within the filters."
    )
    assert "unmasked text" in tools["memory_read"].description


def test_a_secret_request_without_a_masked_value_does_not_suggest_the_flag(
    secret_settings: Settings,
) -> None:
    response = MemoryService(secret_settings).recall(
        "What is the cache password?", path_prefix="cache"
    )
    assert [item.memory_id for item in response.evidence] == ["mem-cache"]
    assert [item for item in response.warnings if "graph" not in item.casefold()] == []
