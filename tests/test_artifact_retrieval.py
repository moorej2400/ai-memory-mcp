from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.models import (
    ArtifactAlias,
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ArtifactSearchHit,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import Settings
from ai_memory_mcp.embedding import EmbeddingUnavailable
from ai_memory_mcp.retrieval import merge_artifact_evidence
from ai_memory_mcp.service import MemoryService


def _raw_batch(
    *,
    batch_id: str = "recall-batch-1",
    external_id: str = "message-1",
    text: str = "Use the documented rotation procedure.",
    occurred_at: str = "2026-01-02T10:00:00Z",
    entity: str = "message",
    aliases: list[ArtifactAlias] | None = None,
) -> ParsedArtifactBatch:
    event = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": "upsert",
            "external_id": external_id,
            "source_updated_at": occurred_at,
            "payload": ArtifactPayload(
                text=text,
                occurred_at=occurred_at,
                content_format="plain",
                aliases=aliases or [],
            ),
        }
    )
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": batch_id,
            "source": "chat-source",
            "source_instance": "workspace",
            "observed_at": occurred_at,
            "event_count": 1,
        }
    )
    return ParsedArtifactBatch(
        manifest=manifest,
        events=[event],
        input_sha256=(batch_id * 64)[:64],
    )


def test_a_raw_paraphrase_has_the_raw_warning(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(
            text="Change the credential with the documented rotation procedure."
        )
    )
    response = MemoryService(artifact_settings).recall(
        "How do we change the credential?",
        source_label="chat-source",
    )
    assert response.evidence
    assert response.evidence[0].evidence_class == "raw"
    assert any("Raw artifact" in warning for warning in response.warnings)


def test_an_exact_raw_phrase_leads(artifact_settings: Settings) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    response = MemoryService(artifact_settings).recall(
        '"Use the documented rotation procedure."',
        source_label="chat-source",
    )
    assert response.evidence[0].evidence_class == "raw"
    assert response.citations[0].path.startswith("artifact://")
    assert any("Raw artifact" in warning for warning in response.warnings)


def test_artifact_producers_receive_independent_fusion_ranks(
    artifact_settings: Settings,
) -> None:
    hits = [
        ArtifactSearchHit(
            artifact_id="raw-1",
            artifact_uri="artifact://message/raw-1",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            external_id="raw-1",
            evidence_class="raw",
            score=1.0,
        ),
        ArtifactSearchHit(
            artifact_id="raw-2",
            artifact_uri="artifact://message/raw-2",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            external_id="raw-2",
            evidence_class="raw",
            score=0.9,
        ),
        ArtifactSearchHit(
            artifact_id="burst-1",
            artifact_uri="artifact://message/burst-1",
            entity="message",
            source="chat-source",
            source_instance="workspace",
            evidence_class="burst",
            text="Synthetic burst passage with sufficient length for vector fusion ranking.",
            score=1.0,
        ),
    ]

    packet = merge_artifact_evidence(
        "paraphrase query",
        None,
        hits,
        settings=artifact_settings,
        now=datetime.now(timezone.utc),
        limit=10,
    )
    by_uri = {hit.artifact_uri: hit for hit in packet.results}

    assert by_uri["artifact://message/raw-1"].ranks["artifact-fts"] == 1
    assert by_uri["artifact://message/raw-2"].ranks["artifact-fts"] == 2
    assert by_uri["artifact://message/burst-1"].ranks["artifact-vector"] == 1
    assert packet.plan["retrievers"] == ["artifact-fts", "artifact-vector"]


def test_artifact_producer_agreement_adds_both_fusion_votes(
    artifact_settings: Settings,
) -> None:
    common = {
        "artifact_id": "shared-1",
        "artifact_uri": "artifact://message/shared-1",
        "entity": "message",
        "source": "chat-source",
        "source_instance": "workspace",
        "text": "Synthetic artifact passage with sufficient length for producer agreement.",
        "score": 1.0,
    }
    raw = ArtifactSearchHit(
        **common,
        external_id="shared-1",
        evidence_class="raw",
    )
    burst = ArtifactSearchHit(**common, evidence_class="burst")

    packet = merge_artifact_evidence(
        "paraphrase query",
        None,
        [raw, burst],
        settings=artifact_settings,
        now=datetime.now(timezone.utc),
        limit=10,
    )

    hit = packet.results[0]
    assert hit.ranks == {"artifact-fts": 1, "artifact-vector": 1}
    from ai_memory_mcp import constants
    assert hit.score > (1.0 / (constants.RRF_K + 1))
    assert hit.score < (2.0 / (constants.RRF_K + 1))  # Correlated producers are not two full votes.


def test_empty_exact_candidate_does_not_answer_from_a_burst(
    artifact_settings: Settings,
) -> None:
    burst = ArtifactSearchHit(
        artifact_id="burst-1",
        artifact_uri="artifact://message/burst-1",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        evidence_class="burst",
        text="Unrelated content from another conversation.",
        score=1.0,
    )

    packet = merge_artifact_evidence(
        '""',
        None,
        [burst],
        settings=artifact_settings,
        now=datetime.now(timezone.utc),
        limit=10,
    )

    assert packet.results[0].reasons == []


def test_an_exact_raw_phrase_after_five_thousand_characters_is_shown(
    artifact_settings: Settings,
) -> None:
    phrase = "late exact evidence marker"
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(text=("Unrelated filler text. " * 300) + phrase)
    )

    response = MemoryService(artifact_settings).recall(
        f'"{phrase}"',
        source_label="chat-source",
    )

    assert phrase in response.evidence[0].text
    assert len(response.evidence[0].text) <= 5000


def test_artifact_recall_works_without_a_markdown_index(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    assert not artifact_settings.pointer_path.exists()
    response = MemoryService(artifact_settings).recall(
        '"Use the documented rotation procedure."',
        source_label="chat-source",
    )
    assert response.evidence[0].evidence_class == "raw"
    assert not artifact_settings.pointer_path.exists()


def test_exact_artifact_uri_routes_to_the_focus(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    reference = artifact_uri(
        "message",
        artifact_id("chat-source", "workspace", "message", "message-1"),
    )
    response = MemoryService(artifact_settings).recall(reference)
    assert response.intent == "exact"
    assert response.citations[0].path == reference


def test_exact_artifact_uri_enforces_artifact_scope(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    reference = artifact_uri(
        "message",
        artifact_id("chat-source", "workspace", "message", "message-1"),
    )
    response = MemoryService(artifact_settings).recall(reference, source_label="different-source")
    assert response.evidence == []
    assert response._execution_state.execution == "complete"


def test_recall_rejects_mixed_markdown_and_artifact_filters(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    with pytest.raises(ValueError, match="Markdown|artifact"):
        MemoryService(artifact_settings).recall(
            "rotation",
            repository="example/repository",
            source_label="chat-source",
        )


def test_recent_raw_near_tie_ranks_above_old_raw(
    artifact_settings: Settings,
) -> None:
    store = ArtifactStore(artifact_settings)
    store.apply_batch(
        _raw_batch(
            batch_id="old-batch",
            external_id="old-message",
            occurred_at="2020-01-02T10:00:00Z",
        )
    )
    store.apply_batch(
        _raw_batch(
            batch_id="recent-batch",
            external_id="recent-message",
            occurred_at="2026-08-01T10:00:00Z",
        )
    )
    response = MemoryService(artifact_settings).recall(
        "documented rotation",
        source_label="chat-source",
    )
    recent = artifact_id(
        "chat-source", "workspace", "message", "recent-message"
    )
    assert response.evidence[0].memory_id == recent


def test_old_exact_external_identifier_can_answer(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(
            external_id="old-message",
            occurred_at="2020-01-02T10:00:00Z",
        )
    )
    response = MemoryService(artifact_settings).recall(
        "old-message",
        source_label="chat-source",
    )
    assert response.evidence[0].reasons == ["exact identifier"]


def test_exact_alias_identifier_short_circuits_hybrid_search(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(
            external_id="meeting:call:call-4",
            text="",
            entity="meeting",
            aliases=[ArtifactAlias(kind="call", value="call-4")],
        )
    )

    def fail_vector_search(*args: object, **kwargs: object) -> object:
        raise AssertionError("Exact artifact aliases must bypass vector search.")

    monkeypatch.setattr(
        "ai_memory_mcp.artifacts.vector_index.search_artifact_vectors",
        fail_vector_search,
    )

    response = MemoryService(artifact_settings).recall(
        "call-4",
        source_label="chat-source",
        source_instance="workspace",
        artifact_kind="meeting",
    )

    assert response.intent == "exact"
    assert response.evidence[0].artifact_uri is not None
    assert response.evidence[0].artifact_uri.startswith("artifact://meeting/")
    assert response.evidence[0].reasons == ["exact identifier"]


def test_namespaced_external_identifier_answers_by_provider_id(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(
        _raw_batch(
            external_id="recording:drive-item-4",
            text="",
            entity="recording",
        )
    )

    response = MemoryService(artifact_settings).recall(
        "drive-item-4",
        source_label="chat-source",
        source_instance="workspace",
        artifact_kind="recording",
    )

    assert response.intent == "exact"
    assert response.evidence[0].artifact_uri is not None
    assert response.evidence[0].artifact_uri.startswith("artifact://recording/")
    assert response.evidence[0].reasons == ["exact identifier"]


def test_markdown_recall_works_when_artifact_database_is_missing(
    benchmark_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(
        benchmark_settings,
        artifact_db=tmp_path / "missing" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "missing" / "objects",
        artifact_backup_dir=tmp_path / "missing" / "backups",
    )
    response = MemoryService(settings).recall("ALPHA-142", limit=1)
    assert response.evidence[0].evidence_class == "distilled"
    assert not settings.artifact_db.exists()


def test_markdown_recall_works_when_artifact_database_path_is_rejected(
    benchmark_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_db = tmp_path / "rejected" / "artifacts.sqlite3"
    artifact_db.parent.mkdir(parents=True)
    artifact_db.write_bytes(b"configured")
    settings = replace(
        benchmark_settings,
        artifact_db=artifact_db,
        artifact_objects_dir=tmp_path / "rejected" / "objects",
        artifact_backup_dir=tmp_path / "rejected" / "backups",
    )

    def reject_path(_: Settings) -> None:
        raise ValueError("Artifact database must use a local filesystem.")

    monkeypatch.setattr(
        "ai_memory_mcp.service.require_current_artifact_schema",
        reject_path,
    )
    service = MemoryService(settings)

    markdown = service.recall("ALPHA-142", limit=1)
    artifact = service.recall("ALPHA-142", source_label="chat-source", limit=1)

    assert markdown.evidence[0].evidence_class == "distilled"
    assert artifact.evidence == []
    assert artifact.warnings == [
        "Artifact database is not available for this filter."
    ]


def test_raw_recall_survives_artifact_semantic_provider_failure(
    artifact_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())

    def fail_semantic(*_: object, **__: object) -> None:
        raise EmbeddingUnavailable("synthetic provider is unavailable")

    monkeypatch.setattr(
        "ai_memory_mcp.artifacts.vector_index.search_artifact_vectors",
        fail_semantic,
    )

    response = MemoryService(artifact_settings).recall(
        '"documented rotation"',
        source_label="chat-source",
        limit=1,
    )

    assert response.evidence[0].evidence_class == "raw"
    assert "Artifact semantic index is not available" in response.warnings[-1]


def test_markdown_recall_survives_raw_artifact_search_failure(
    benchmark_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(
        benchmark_settings,
        state_dir=tmp_path / "state",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    ArtifactStore(settings).apply_batch(_raw_batch())
    service = MemoryService(settings)
    assert service.sync().ok is True

    def fail_raw_search(*_: object, **__: object) -> None:
        raise sqlite3.DatabaseError("synthetic FTS failure")

    monkeypatch.setattr(
        "ai_memory_mcp.service.ArtifactSearch.search",
        fail_raw_search,
    )
    markdown = service.recall("ALPHA-142", limit=1)
    artifact = service.recall("ALPHA-142", source_label="chat-source", limit=1)

    assert markdown.evidence[0].evidence_class == "distilled"
    assert any("corrupt" in warning.lower() for warning in markdown.warnings)
    assert "artifact_fts_corrupt" in markdown._execution_state.reason_codes
    assert any("corrupt" in warning.lower() for warning in artifact.warnings)
    assert "artifact_fts_corrupt" in artifact._execution_state.reason_codes
    assert "artifact_vector" in artifact._execution_state.completed_providers


def test_distilled_note_outranks_stale_raw_paraphrase(
    benchmark_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(
        benchmark_settings,
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    ArtifactStore(settings).apply_batch(
        _raw_batch(
            text="Transient authentication retry policy guidance.",
            occurred_at="2020-01-02T10:00:00Z",
        )
    )
    response = MemoryService(settings).recall(
        "transient authentication retry policy",
        limit=5,
    )
    assert response.evidence[0].evidence_class == "distilled"


def test_raw_audit_log_contains_digests_instead_of_text(
    artifact_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(artifact_settings, log_dir=tmp_path / "logs")
    sensitive_marker = "private-marker-for-audit-test"
    ArtifactStore(settings).apply_batch(_raw_batch(text=sensitive_marker))
    MemoryService(settings).recall(
        f'"{sensitive_marker}"',
        source_label="chat-source",
    )
    record = json.loads(
        (settings.resolved_log_dir / "retrieval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[-1]
    )
    serialized = json.dumps(record)
    assert sensitive_marker not in serialized
    raw = record["response"]["evidence"][0]
    assert set(raw) == {
        "evidence_class",
        "identity_sha256",
        "score",
        "text_sha256",
        "text_characters",
    }


def test_artifact_no_hit_audit_hashes_the_query(
    artifact_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = replace(artifact_settings, log_dir=tmp_path / "logs")
    ArtifactStore(settings).apply_batch(_raw_batch())
    sensitive_marker = "absent-private-artifact-query"
    response = MemoryService(settings).recall(
        sensitive_marker,
        source_label="chat-source",
    )
    record = json.loads(
        (settings.resolved_log_dir / "retrieval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[-1]
    )
    assert sensitive_marker not in json.dumps(record)
    assert record["query_sha256"]
    assert record["query_characters"] == len(sensitive_marker)


def test_artifact_failure_audit_hashes_the_query(
    artifact_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(artifact_settings, log_dir=tmp_path / "logs")
    ArtifactStore(settings).apply_batch(_raw_batch())
    sensitive_marker = "failed-private-artifact-query"

    def fail_search(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(f"Synthetic artifact search failure: {sensitive_marker}")

    monkeypatch.setattr(
        "ai_memory_mcp.service.ArtifactSearch.search",
        fail_search,
    )
    response = MemoryService(settings).recall(
        sensitive_marker,
        source_label="chat-source",
    )
    assert response.warnings == [
        "Artifact database is not available for this filter."
    ]
    record = json.loads(
        (settings.resolved_log_dir / "retrieval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[-1]
    )
    assert record["event"] == "retrieval_completed"
    assert sensitive_marker not in json.dumps(record)
    assert record["query_sha256"]
    assert record["query_characters"] == len(sensitive_marker)


def test_status_and_ordered_read_include_artifact_state(
    artifact_settings: Settings,
) -> None:
    ArtifactStore(artifact_settings).apply_batch(_raw_batch())
    service = MemoryService(artifact_settings)
    status = service.status()
    assert status.artifact_database.available is True
    assert status.artifact_database.schema_version == 7
    assert status.artifact_database.artifacts == 1

    reference = artifact_uri(
        "message",
        artifact_id("chat-source", "workspace", "message", "message-1"),
    )
    read = service.artifact_read(reference, include_payload=True)
    assert read.focus == reference
    assert read.records[0].text == "Use the documented rotation procedure."


def test_artifact_read_include_payload_masks_dict_secrets_by_default(
    artifact_settings: Settings,
) -> None:
    secret_pw = "Tr0ub4" + "dor99xk"
    basic_val = "Basic " + "dXNlcjpwYXNzd29yZA"
    batch = _raw_batch(
        batch_id="batch-payload-secret",
        external_id="message-payload-secret",
        text="Deployment metadata",
    )
    batch.events[0].payload.source_payload = {
        "password": secret_pw,
        "headers": {"Authorization": basic_val},
        "plain_word": "winter",
    }
    ArtifactStore(artifact_settings).apply_batch(batch)
    service = MemoryService(artifact_settings)
    reference = artifact_uri(
        "message",
        artifact_id("chat-source", "workspace", "message", "message-payload-secret"),
    )

    masked = service.artifact_read(reference, include_payload=True)
    payload_json = masked.model_dump_json()
    assert secret_pw not in payload_json
    assert "dXNlcjpwYXNzd29yZA" not in payload_json
    assert "[REDACTED_SECRET]" in payload_json
    assert "winter" in payload_json

    revealed = service.artifact_read(
        reference, include_payload=True, include_secrets=True
    )
    revealed_json = revealed.model_dump_json()
    assert secret_pw in revealed_json
    assert "dXNlcjpwYXNzd29yZA" in revealed_json


def test_historical_instructions_survive_vector_distractors(artifact_settings):
    """A strong lexical match must not lose to a page of weak vector matches."""
    from ai_memory_mcp.models import EvidencePacket, SearchHit

    target = ArtifactSearchHit(
        artifact_id="instructions", artifact_uri="artifact://message/instructions",
        entity="message", source="chat-source", source_instance="workspace",
        author_name="Morgan, Casey", text="Dashboard local setup: use the emulator and bootstrap your identity.",
        score=0.98,
    )
    distractors = [ArtifactSearchHit(
        artifact_id=f"noise-{i}", artifact_uri=f"artifact://message/noise-{i}",
        entity="message", source="chat-source", source_instance="workspace",
        text="A local service is running.", evidence_class="burst", score=0.9,
    ) for i in range(64)]
    summaries = EvidencePacket(query="", plan={}, diagnostics={}, results=[
        SearchHit(memory_id="generic", source_id="core", path="generic.md", title="Local setup",
                  heading="", text="Generic setup for another application", score=0.9)
    ])
    result = merge_artifact_evidence(
        "Casey dashboard local setup", summaries, [target, *distractors],
        settings=artifact_settings, now=datetime.now(timezone.utc), limit=8,
    )
    # Markdown reported no answer and the generic note covers only half of
    # the query, so the message that covers all of it leads.
    assert result.results[0].memory_id == "instructions"
    assert "generic" in [hit.memory_id for hit in result.results]
    raw_results = [hit for hit in result.results if hit.evidence_class != "distilled"]
    assert raw_results[0].memory_id == "instructions"
    assert raw_results[0].author_name == "Morgan, Casey"


def test_author_scope_reaches_recall_and_exact_lookup(artifact_settings):
    from ai_memory_mcp.artifacts.models import ArtifactActor
    store = ArtifactStore(artifact_settings)
    for i, name in enumerate(["Morgan, Casey", "Lee, Taylor"]):
        batch = _raw_batch(batch_id=f"author-{i}", external_id=f"author-message-{i}", text="Dashboard emulator setup instructions.")
        batch.events[0].payload.author = ArtifactActor(name=name)
        store.apply_batch(batch)
    service = MemoryService(artifact_settings)
    assert service.sync().ok
    result = service.recall("dashboard emulator", author_name="morgan, casey", artifact_kind="message")
    assert result.evidence
    assert all(x.author_name == "Morgan, Casey" for x in result.evidence)
    exact = service.recall(result.evidence[0].artifact_uri, author_name="Lee, Taylor")
    assert not exact.evidence
    # The status shows the provider. A recall does not repeat it as a warning.
    assert not any("hashed" in w for w in result.warnings)
    status = service.status(include_quality=False)
    assert status.artifact_vector.embedding_provider == "hashed"


def test_conversation_filter_applies_before_lexical_limit(artifact_settings):
    from ai_memory_mcp.artifacts.models import ArtifactReference
    store = ArtifactStore(artifact_settings)
    for i in range(2):
        store.apply_batch(_raw_batch(batch_id=f"parent-{i}", external_id=f"chat-{i}", entity="conversation"))
        batch = _raw_batch(batch_id=f"child-{i}", external_id=f"child-{i}", text="Dashboard emulator setup instructions.")
        batch.events[0].parent = ArtifactReference(entity="conversation", external_id=f"chat-{i}")
        store.apply_batch(batch)
    service = MemoryService(artifact_settings)
    assert service.sync().ok
    parent = artifact_uri("conversation", artifact_id("chat-source", "workspace", "conversation", "chat-0"))
    result = service.recall("dashboard emulator", conversation=parent)
    assert result.evidence
    assert all(x.parent_artifact_uri == parent for x in result.evidence)


def test_worker_preserves_sender_filter(artifact_settings):
    from ai_memory_mcp.artifacts.models import ArtifactActor
    from ai_memory_mcp.recall_worker import recall_in_worker, _close_pools
    batch = _raw_batch(text="Dashboard local emulator setup.")
    batch.events[0].payload.author = ArtifactActor(name="Morgan, Casey")
    ArtifactStore(artifact_settings).apply_batch(batch)
    assert MemoryService(artifact_settings).sync().ok
    try:
        response = recall_in_worker(artifact_settings, {
            "query": "dashboard local", "author_name": "Morgan, Casey", "artifact_kind": "message"
        })
        assert response.evidence[0].author_name == "Morgan, Casey"
    finally:
        _close_pools()


def test_artifact_read_payload_masks_non_ascii_quote_and_backslash_secrets(artifact_settings):
    umlaut_secret = "Schl\u00fcssel" + "7TanZq91"
    quote_secret = 'Wal"rus' + "7TanZq91"
    backslash_secret = r"Wal\rus" + "7TanZq91"
    cases = [
        ("umlaut-dict", {"password": umlaut_secret, "nested": {"copy": umlaut_secret}}, umlaut_secret),
        ("quote-dict", {"password": quote_secret, "nested": {"copy": quote_secret}}, quote_secret),
        ("quote-string", {"note": f"password: {quote_secret}"}, quote_secret),
        ("backslash-dict", {"password": backslash_secret, "nested": {"copy": backslash_secret}}, backslash_secret),
        ("backslash-string", {"note": f"password: {backslash_secret}"}, backslash_secret),
    ]
    store = ArtifactStore(artifact_settings)
    service = MemoryService(artifact_settings)
    for idx, (slug, source_payload, secret) in enumerate(cases):
        batch = _raw_batch(
            batch_id=f"payload-mask-{idx}",
            external_id=f"payload-msg-{slug}",
            text="Plain body text without credentials.",
        )
        batch.events[0].payload.source_payload = source_payload
        store.apply_batch(batch)
        uri = artifact_uri(
            "message",
            artifact_id("chat-source", "workspace", "message", f"payload-msg-{slug}"),
        )
        masked = service.artifact_read(uri, include_payload=True)
        masked_payload = masked.records[0].payload["source_payload"]
        assert secret not in str(masked_payload), f"{slug} leaked default read payload"
        assert "[REDACTED_SECRET]" in str(masked_payload), f"{slug} missing redaction marker"
        revealed = service.artifact_read(uri, include_payload=True, include_secrets=True)
        assert revealed.records[0].payload["source_payload"] == source_payload
        if "nested" in source_payload:
            assert masked_payload["nested"]["copy"] == "[REDACTED_SECRET]"
