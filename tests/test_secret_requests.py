"""A query that asks for a secret value follows include_secrets. No model is loaded."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ai_memory_mcp import rerank as rerank_module
from ai_memory_mcp import retrieval as retrieval_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MASKING_WARNING, NO_ANSWER_WARNING, MemoryService
from ai_memory_mcp.text import (
    is_secret_request, mask_secrets_in_text, redaction_hides_answer,
)

HIGH = rerank_module.sigmoid(retrieval_module.RERANK_ANSWER_THRESHOLDS["gte"] + 3.0)


@pytest.mark.parametrize(
    "query",
    (
        "What is the production database password?",
        "show password please",
        "show APIKey",
        "What is the private key value?",
        "give me the deploy token",
        "what is the API key for the staging gateway",
        "what are the service passwords",
        "what's the wifi password",
        "what is Sam's password?",
        "show DEPLOY_TOKEN",
        "tell me the passphrase for the backup archive",
        "What is the staging database password?",
        "show my credentials",
        "show APIKEY",
        "show apikey",
        "SHOW API KEY",
        "show deploy_token",
    ),
)
def test_secret_requests_are_detected(query: str) -> None:
    assert is_secret_request(query)


@pytest.mark.parametrize(
    "query",
    (
        "How do I reset my VPN token?",
        "How do I rotate the API key?",
        "How many tokens are in the prompt?",
        "What is a token?",
        "who owns the API key rotation?",
        "when does the token expire?",
        "what is an API key",
        "What is the current credential rotation interval?",
        "how often do service credentials get replaced",
        "where is the api key stored",
        "token bucket size of the gateway",
        "what does the password policy require",
        "artifact://message/x-token",
        "deployment-credential",
        "What is the first token of the prompt?",
        "show the first token of this sentence",
        "show me the tokens from the prompt",
        "What is the secret of success?",
        "Staging database password",
        "credentials",
        "what is the purpose of the API key?",
        "tell me about the token",
        "show how the token works",
        "what is the password for?",
        "what is the difference between username and password",
        "what is the token limit",
        "give me a token",
        "show the password policy",
        "what are tokens",
        "",
        "what is token",
        "what tokens are in the prompt",
        "show deployment-credential",
        "show token usage",
        "what is the secret to good docs",
    ),
)
def test_other_queries_are_not_secret_requests(query: str) -> None:
    assert not is_secret_request(query)


@pytest.mark.parametrize("query", (
    "give me the private key of the build host", "can you give me the client secret", "password value",
    "What is the value of the API key?", "what is the username and password for staging",
    "I need the access token", "print the api_key", "Please reveal the secret key.", "deploy token value",
    "show password and token", "show password in plain text", "Staging database password",
    "which token does the relay use", "Wie lautet das Token?",
))
def test_redacted_evidence_hides_the_answer_of_other_requests(query: str) -> None:
    assert not is_secret_request(query)
    assert redaction_hides_answer(query, "password: [REDACTED_SECRET]")


@pytest.mark.parametrize("query", ("show the relay host", "deployment-credential", "artifact://x/token"))
def test_a_query_without_a_key_word_is_not_affected(query: str) -> None:
    assert not redaction_hides_answer(query, "password: [REDACTED_SECRET]")


@pytest.mark.parametrize(
    ("query", "text", "hidden"),
    (
        ("How do I reset my VPN token?",
         "Open the portal and reset the VPN token.\nvpn_token: [REDACTED_SECRET]", False),
        ("when does the token expire?",
         "token: [REDACTED_SECRET]\nThe token expires after one hour.", False),
        ("who set the relay password?", "relay password: [REDACTED_SECRET]", True),
        ("How do I rotate the API key?", "Rotate the API key: [REDACTED_SECRET]", True),
    ),
)
def test_a_question_about_a_key_needs_a_redacted_answer(
    query: str, text: str, hidden: bool
) -> None:
    assert redaction_hides_answer(query, text) is hidden


def test_masking_uses_the_same_key_words() -> None:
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


def _assert_masked_request(response) -> None:
    assert response.status == "no_answer"
    answerability = response._diagnostics["answerability"]
    assert answerability["decision"] == "secret_request_masked"
    assert answerability["answer_basis"] is None
    assert answerability["secret_request"] is True
    assert response.warnings[-2:] == [MASKING_WARNING, NO_ANSWER_WARNING]
    # The evidence stays, with the value masked.
    assert response.evidence[0].memory_id == "mem-staging-db-password"
    assert "SampleValue9876" not in response.evidence[0].text
    assert "[REDACTED_SECRET]" in response.evidence[0].text


def test_secret_request_is_no_answer_without_include_secrets(
    secret_settings: Settings,
) -> None:
    service = MemoryService(secret_settings)
    unmasked = service.recall(QUERY, include_secrets=True)
    # With include_secrets the normal answer gate applies and the value
    # comes through.
    assert unmasked.status == "answered"
    assert "SampleValue9876" in unmasked.evidence[0].text
    assert MASKING_WARNING not in unmasked.warnings
    assert unmasked._diagnostics["answerability"]["decision"] != "secret_request_masked"
    masked = service.recall(QUERY)
    _assert_masked_request(masked)
    answerability = masked._diagnostics["answerability"]
    assert answerability["unmasked_status"] == "answered"
    assert answerability["unmasked_decision"] == unmasked._diagnostics["answerability"]["decision"]


def test_other_queries_keep_the_normal_answer_status(secret_settings: Settings) -> None:
    service = MemoryService(secret_settings)
    query = "how often do service credentials get rotated"
    default = service.recall(query)
    unmasked = service.recall(query, include_secrets=True)
    assert default.status == unmasked.status
    assert default._diagnostics["answerability"].get("decision") != "secret_request_masked"


class _KeywordReranker:
    name = "gte"

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [HIGH if "staging" in document.casefold() else 0.01 for document in documents]


def test_secret_request_rule_applies_after_the_reranker(
    secret_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: _KeywordReranker())
    service = MemoryService(secret_settings)
    unmasked = service.recall(QUERY, include_secrets=True)
    assert unmasked.status == "answered"
    assert unmasked._diagnostics["answerability"]["answer_basis"] == "rerank"
    masked = service.recall(QUERY)
    _assert_masked_request(masked)
    assert masked._diagnostics["answerability"]["unmasked_decision"] == "score"


def test_secret_request_rule_applies_to_the_scoped_union(
    secret_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two notes of a narrow scope answer together. The secret rule applies
    # after the union. Each note alone stays a little below the threshold.
    near = rerank_module.sigmoid(
        retrieval_module.RERANK_ANSWER_THRESHOLDS["qwen"] - 0.3
    )

    class NearMiss:
        name = "qwen"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [near for _ in documents]

    monkeypatch.setattr(MemoryService, "_reranker", lambda self: NearMiss())
    service = MemoryService(secret_settings)
    query = "What is the relay north host operator passphrase?"
    unmasked = service.recall(query, path_prefix="Relay", include_secrets=True)
    answerability = unmasked._diagnostics["answerability"]
    assert answerability["decision"] == "scoped_union", answerability
    assert unmasked.status == "answered"
    assert answerability["rerank"]["union"]["counted"] == 2
    masked = service.recall(query, path_prefix="Relay")
    assert masked.status == "no_answer"
    answerability = masked._diagnostics["answerability"]
    assert answerability["decision"] == "secret_request_masked"
    assert answerability["unmasked_decision"] == "scoped_union"
    assert all("SampleValue9876" not in item.text for item in masked.evidence)


def test_secret_request_rule_applies_to_the_exact_route(secret_settings: Settings) -> None:
    service = MemoryService(secret_settings)
    unmasked = service.recall("show APIKey", include_secrets=True)
    masked = service.recall("show APIKey")
    assert unmasked._diagnostics["route"] == "exact"
    assert unmasked.status == "answered"
    assert "SampleValue9876" in unmasked.evidence[0].text
    assert masked._diagnostics["route"] == "exact"
    assert masked.status == "no_answer"
    assert masked._diagnostics["answerability"]["decision"] == "secret_request_masked"
    assert masked._diagnostics["answerability"]["unmasked_status"] == unmasked.status
    assert "SampleValue9876" not in masked.evidence[0].text


def test_secret_request_rule_applies_to_raw_chat(
    secret_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    class Turnstile:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [HIGH if "turnstile" in text else 0.01 for text in documents]

    monkeypatch.setattr(MemoryService, "_reranker", lambda self: Turnstile())
    service = MemoryService(secret_settings)
    query = "What is the turnstile password?"
    unmasked = service.recall(query, source_label="chat-source", include_secrets=True)
    assert unmasked.status == "answered"
    assert unmasked._diagnostics["answerability"]["answer_basis"] == "raw_artifact"
    assert "SampleValue9876" in unmasked.evidence[0].text
    masked = service.recall(query, source_label="chat-source")
    assert masked.status == "no_answer"
    assert masked._diagnostics["answerability"]["decision"] == "secret_request_masked"
    assert masked.evidence[0].evidence_class == "raw"
    assert "SampleValue9876" not in masked.evidence[0].text


def test_secret_request_rule_applies_when_the_reranker_fails(
    secret_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Failing:
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            raise rerank_module.RerankerUnavailable("no model in tests")

    monkeypatch.setattr(MemoryService, "_reranker", lambda self: Failing())
    masked = MemoryService(secret_settings).recall(QUERY)
    assert masked._diagnostics["second_stage_rerank"]["applied"] is False
    _assert_masked_request(masked)


def test_the_worker_process_applies_include_secrets(secret_settings: Settings) -> None:
    from ai_memory_mcp.recall_worker import recall_in_worker

    _assert_masked_request(recall_in_worker(secret_settings, {"query": QUERY}))
    response = recall_in_worker(
        secret_settings, {"query": QUERY, "include_secrets": True}
    )
    assert response.status == "answered"
    assert "SampleValue9876" in response.evidence[0].text


@pytest.mark.parametrize("query", (QUERY, "show APIKey"))
def test_the_default_tool_response_shows_the_status(
    secret_settings: Settings, query: str
) -> None:
    from ai_memory_mcp.server import create_server

    manager = create_server(secret_settings)._tool_manager
    masked = asyncio.run(manager.call_tool("memory_recall", {"query": query}))
    payload = masked.model_dump(mode="json")
    assert payload["response_version"] == "2"
    assert payload["status"] == "no_answer"
    assert payload["decision"] == "secret_request_masked"
    assert "include_secrets_hint" not in payload
    assert "SampleValue9876" not in json.dumps(payload)
    unmasked = asyncio.run(
        manager.call_tool("memory_recall", {"query": query, "include_secrets": True})
    ).model_dump(mode="json")
    assert unmasked["status"] == "answered"
    assert unmasked["decision"] not in (None, "secret_request_masked")


def test_tool_description_tells_the_caller_about_the_status(
    secret_settings: Settings,
) -> None:
    from ai_memory_mcp.server import create_server

    server = create_server(secret_settings)
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    description = json.dumps(
        tools["memory_recall"].parameters["properties"]["include_secrets"]
    )
    assert "no_answer" in description
    assert "secret_request_masked" in description
    recall = " ".join(tools["memory_recall"].description.split())
    assert (
        "Read the evidence first. `answered` means the first result probably answers the "
        "query. `no_answer` with evidence means the server could not confirm it; the answer "
        "can still be there. Only an empty result from a complete recall means that nothing "
        "was found within the filters."
    ) in recall
    assert "unmasked text" in tools["memory_read"].description


def test_a_secret_request_without_a_masked_value_does_not_suggest_the_flag(
    secret_settings: Settings,
) -> None:
    response = MemoryService(secret_settings).recall(
        "What is the cache password?", path_prefix="cache"
    )
    assert [item.memory_id for item in response.evidence] == ["mem-cache"]
    assert response.status == "no_answer"
    # No warning names the flag or the hashed provider.
    assert [item for item in response.warnings if "graph" not in item] == [NO_ANSWER_WARNING]
