"""A default recall response holds no form of a value that masking removes."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import load_feedback_rollups
from ai_memory_mcp.query_log import flush_query_logs
from ai_memory_mcp.recall_masking import removed_values
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MASKING_WARNING, MemoryService

FORMS = ("samplevalue9876", "sample-value-42x")
MASKED = "mem-door#password-[REDACTED_SECRET]-spare"


def _write(root: Path, relative: str, title: str, body: str, memory_id: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = f"memory_id: {memory_id}\n" if memory_id else ""
    path.write_text(
        f"---\n{identity}title: {json.dumps(title)}\nstatus: active\n---\n\n{body}\n",
        encoding="utf-8",
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    _write(
        vault, "door.md", "Door notes",
        "# Door notes\n\n## password: samplevalue9876\n"
        "%% slice: id=mem-door#password-samplevalue9876 kind=fact status=active %%\n\n"
        "Use the north door.\n\n## password: samplevalue9876 spare\n\nUse the south door.",
        "mem-door",
    )
    _write(
        vault, "gate/token-sample_value_42x.md", "Gate token: sample-value-42x",
        "# Gate\n\nThe gate turnstile opens at nine. See [[Door notes]].",
    )
    _write(
        vault, "lift.md", "Lift samplevalue9876",
        "# Lift\n\nThe lift console password: samplevalue9876 opens the panel.",
        "mem-lift-samplevalue9876",
    )
    _write(vault, "cache.md", "Cache policy", "# Cache\n\nEntries stay ten minutes.", "mem-cache")
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", audit_logging_enabled=True, query_log_content=True,
        log_dir=tmp_path / "logs", artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects", artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    return settings


def _call(settings: Settings, name: str, arguments: dict) -> dict:
    manager = create_server(settings)._tool_manager
    result = asyncio.run(manager.call_tool(name, arguments))
    return result.model_dump(mode="json") if hasattr(result, "model_dump") else result


def _assert_clean(value: object) -> None:
    text = json.dumps(value, default=str).casefold()
    assert not [form for form in (*FORMS, "sample_value_42x") if form in text], text


@pytest.mark.parametrize(
    "query",
    ("show password", "north door", "Door notes", "gate turnstile opens", "lift console panel",
     "mem-door", "Cache policy"),
)
def test_no_response_field_diagnostic_or_log_holds_a_removed_value(
    settings: Settings, query: str
) -> None:
    _assert_clean(_call(settings, "memory_recall", {"query": query}))
    _assert_clean(MemoryService(settings).recall(query)._diagnostics)
    assert flush_query_logs(5.0)
    for path in settings.resolved_log_dir.rglob("*.jsonl"):
        _assert_clean(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("tool", "arguments"),
    (
        ("memory_read", {"identity": "mem-door", "slice_id": MASKED}),
        ("memory_read", {"identity": "mem-lift-[REDACTED_SECRET]"}),
        ("memory_read", {"identity": "gate/token-[REDACTED_SECRET].md"}),
        ("memory_feedback", {"memory_id": "mem-door", "slice_id": MASKED, "signal": "used"}),
        ("memory_feedback", {"memory_id": "mem-lift-[REDACTED_SECRET]", "signal": "used"}),
        ("memory_remember", {"topic": "Door notes", "claim": "New.", "slice_id": MASKED}),
        ("memory_remember", {"topic": "Door notes", "claim": "New.", "supersedes_slice_id": MASKED}),
    ),
)
def test_a_masked_reference_is_rejected(settings: Settings, tool: str, arguments: dict) -> None:
    # A label can match a section that replaced the recalled one.
    before = (settings.memory_root / "door.md").read_bytes()
    with pytest.raises(Exception, match="include_secrets=True to get the full ID"):
        _call(settings, tool, arguments)
    assert (settings.memory_root / "door.md").read_bytes() == before
    assert load_feedback_rollups(settings) == {}


def test_include_secrets_keeps_every_field(settings: Settings) -> None:
    response = MemoryService(settings).recall("north door", include_secrets=True)
    assert response.evidence[0].slice_id == "mem-door#password-samplevalue9876"


def test_ids_without_a_secret_do_not_change(settings: Settings) -> None:
    item = MemoryService(settings).recall("cache entries stay minutes").evidence[0]
    assert (item.memory_id, item.slice_id) == ("mem-cache", "mem-cache#_overview")


def test_a_redacted_key_is_not_a_removed_value_in_other_fields() -> None:
    from ai_memory_mcp.recall_masking import mask_text

    text = "secret:\n  password: SampleValue9876"
    assert mask_text("mem-password-policy", removed_values(text)) == "mem-password-policy"


def test_a_failed_recall_has_no_secret_guidance(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_memory_mcp.server import _tool_response

    monkeypatch.setattr(MemoryService, "_engine_for_generation", lambda self, generation: None)
    monkeypatch.setattr(MemoryService, "_artifact_schema_available", lambda self: False)
    response = MemoryService(settings).recall("show password")
    payload = _tool_response(response)
    assert payload.execution == "failed"
    assert MASKING_WARNING not in payload.warnings


KEY_BLOCK = "-----BEGIN " + "PRIVATE KEY-----\n{0}\n-----END " + "PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("body", "query", "forms"),
    (
        # The excerpt ends before the closing quote.
        ("## North bridge\n" + "x" * 1457 + '\npassword: "samplevalue9876"',
         "north bridge", ("samplevalue", "samplev")),
        ("## North bridge\n" + "x" * 1457 + '\npassword: "winter garden gate path"',
         "north bridge", ("winter",)),
        # A section that recall does not return holds the header of the key.
        ("## Old\n%% slice: id=mem-case#old kind=fact status=superseded %%\n"
         + KEY_BLOCK.format("\n## Current\n\nNorth door abcDEF12345678\n"),
         "mem-case", ("abcDEF12345678", "END PRIVATE KEY")),
        # The value is a key word, so only the fields of its own note lose it.
        ("## password: access-token\n\nOpen the bridge.", "open the bridge",
         ("access-token", "access token")),
    ),
)
def test_an_excerpt_is_masked_as_the_complete_note(
    settings: Settings, body: str, query: str, forms: tuple[str, ...]
) -> None:
    _write(settings.memory_root, "case.md", "Case", f"# Case\n\n{body}", "mem-case")
    service = MemoryService(settings)
    assert service.sync().ok
    response = service.recall(query)
    assert "mem-case" in [item.memory_id for item in response.evidence]
    text = response.model_dump_json() + json.dumps(response._diagnostics, default=str)
    assert not [form for form in forms if form in text]


def test_a_raw_message_excerpt_is_masked_as_the_complete_message(settings: Settings) -> None:
    from ai_memory_mcp.artifacts.models import ParsedArtifactBatch
    from ai_memory_mcp.artifacts.store import ArtifactStore

    text = "north bridge " + "x" * 4965 + ' password: "samplevalue9876 spare"'
    assert "samplev" in text[:5000]
    stamp = "2026-01-02T10:00:00Z"
    ArtifactStore(settings).apply_batch(ParsedArtifactBatch.model_validate({
        "manifest": {
            "schema": "ai-memory/artifact-batch@1", "record": "batch", "batch_id": "b1",
            "source": "chat-source", "source_instance": "workspace", "observed_at": stamp,
            "event_count": 1,
        },
        "events": [{
            "schema": "ai-memory/artifact-event@1", "record": "event", "entity": "message",
            "operation": "upsert", "external_id": "m1", "source_updated_at": stamp,
            "payload": {"text": text},
        }],
        "input_sha256": "b1" * 32,
    }))
    service = MemoryService(settings)
    assert service.sync().ok
    response = service.recall("north bridge", artifact_kind="message")
    assert response.evidence
    assert "samplev" not in response.model_dump_json()


@pytest.mark.quiet
def test_the_removal_of_many_values_is_linear() -> None:
    from ai_memory_mcp.recall_masking import mask_text

    lines = [f"password: samplevalue{index:05d}" for index in range(3000)]
    text = "\n".join(lines) + "\nplain words " * 3000
    start = time.perf_counter()
    masked = mask_text(text.replace("password: ", "see "), removed_values(text))
    assert "samplevalue" not in masked
    # The earlier expression of all values needed more than one second.
    assert time.perf_counter() - start < 1.0


def test_a_feedback_or_remember_result_holds_no_removed_value(settings: Settings) -> None:
    _write(settings.memory_root, "old.md", "Old lift", "# Old lift\n\nText.", "mem-old")
    arguments = {"topic": "Vault door", "claim": "Use it.", "heading": "password: samplevalue9876"}
    _assert_clean(_call(settings, "memory_remember", arguments))
    rejected = _call(settings, "memory_remember", {**arguments, "mode": "replace"})
    assert rejected["applied"] is False and rejected["current_slice_sha256"]
    _assert_clean(rejected)
    _assert_clean(_call(
        settings, "memory_feedback",
        {"memory_id": "mem-old", "signal": "contradicted", "evidence_uri": "test:1",
         "reason": "Checked against samplevalue9876"},
    ))
    _assert_clean(_call(settings, "memory_feedback", {"memory_id": "mem-old", "signal": "used"}))


def test_a_path_from_a_title_holds_no_removed_value(settings: Settings) -> None:
    arguments = {
        "topic": 'Router password: "lunar river garden cedar"', "claim": "Use the spare router.",
    }
    result = _call(settings, "memory_remember", arguments)
    assert (settings.memory_root / "Notes").is_dir() and result["created"] is True
    briefing = _call(settings, "memory_briefing", {"scope": "router"})["content"]
    assert "spare router" in briefing
    assert "lunar" not in json.dumps(result) + briefing


def test_a_briefing_holds_no_value_from_a_slice_comment_or_a_cut_line(settings: Settings) -> None:
    root = settings.memory_root
    _write(root, "hatch.md", "Hatch", "# Hatch\n\n" + "x" * 115
           + ' password: "winter garden gate"', "mem-hatch")
    for scope in ("door", "hatch", "lift"):
        content = _call(settings, "memory_briefing", {"scope": scope})["content"]
        _assert_clean(content)
        assert "[[" in content and "winter" not in content
    # A file that an earlier release wrote.
    (root / "MEMORY.md").write_text("# Index\n\n- password: samplevalue9876\n", encoding="utf-8")
    _assert_clean(_call(settings, "memory_briefing", {}))


def test_a_briefing_path_holds_no_value_from_the_title(settings: Settings) -> None:
    from ai_memory_mcp.briefing import generate_global_memory_index
    from ai_memory_mcp.feedback import record_feedback
    from ai_memory_mcp.index import current_index_path

    import sqlite3

    with sqlite3.connect(current_index_path(settings)) as connection:
        (memory_id,) = connection.execute(
            "SELECT memory_id FROM documents WHERE path LIKE '%gate/%'"
        ).fetchone()
    record_feedback(settings, target_id=memory_id, outcome="pin", actor="user")
    result = generate_global_memory_index(settings, write=False)
    assert result["entry_count"] == 1
    _assert_clean(result["content"])


def test_excerpt_masker_handles_trailing_spaces_and_crlf_duplicate_lines() -> None:
    from ai_memory_mcp.masking import excerpt_masker, secret_spans

    # First occurrence has a plain line; second occurrence is a secret block line with CRLF/trailing spaces.
    source = "  amber\r\npassphrase: |\r\n  amber   \r\n  stone  \r\n"
    spans = secret_spans(source)
    assert spans
    mask = excerpt_masker(source, spans=spans)
    # _clean_multiline_text strips trailing spaces and normalizes CRLF -> LF.
    cleaned_excerpt = "passphrase: |\n  amber\n  stone"
    masked = mask(cleaned_excerpt)
    assert "amber" not in masked
    assert "stone" not in masked
    assert "[REDACTED_SECRET]" in masked


def test_recall_masker_runs_excerpt_masker_on_every_body_and_avoids_model_dump_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch
    from ai_memory_mcp import masking
    from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallResponse
    from ai_memory_mcp.recall_masking import RecallMasker

    # Two separate raw bodies for one artifact id: first body has a truncated quoted secret
    # (sub-span cut before closing quote), second body has a multiline passphrase.
    # Neither is joined with "\n".
    body_a = 'intro password: "firstbodysecretvalue"'
    body_b = "passphrase: |\n  secondlinealpha\n  secondlinebeta"
    excerpt_text = (
        'intro password: "firstbodysec\n'
        '2026-01-01T00:00:02Z Caleb:\n'
        'passphrase: |\n'
        '  secondlinealpha\n'
        '  secondlinebeta'
    )

    response = RecallResponse(
        intent="search",
        query="intro",
        evidence=[
            RecallEvidence(
                memory_id="art-1",
                source_id="chat",
                heading="Thread",
                text=excerpt_text,
                evidence_class="raw",
            )
        ],
        citations=[
            RecallCitation(
                memory_id="art-1",
                path="artifact://message/art-1",
                title="Thread",
            )
        ],
    )

    def _forbid_dump(*args, **kwargs):
        raise AssertionError("RecallMasker.apply must not call model_dump_json")

    monkeypatch.setattr(RecallResponse, "model_dump_json", _forbid_dump)

    span_calls: list[str] = []
    real_secret_spans = masking.secret_spans

    def _counting_spans(text: str):
        span_calls.append(text)
        return real_secret_spans(text)

    with patch.object(masking, "secret_spans", side_effect=_counting_spans):
        changed = RecallMasker(
            response,
            sources=lambda ids: {"art-1": ("Thread", "artifact://message/art-1", body_a, body_b)},
        ).apply()

    assert changed is True
    assert "firstbodysec" not in response.evidence[0].text
    assert "secondlinealpha" not in response.evidence[0].text
    assert "secondlinebeta" not in response.evidence[0].text
    assert "[REDACTED_SECRET]" in response.evidence[0].text
    # Each unique source body was scanned at most once (cached across _learn and excerpt_masker).
    assert span_calls.count(body_a) == 1
    assert span_calls.count(body_b) == 1
    assert span_calls.count("Thread") == 1


def test_recall_masker_returns_false_when_clean_and_true_when_already_redacted() -> None:
    from ai_memory_mcp.models import RecallEvidence, RecallResponse
    from ai_memory_mcp.recall_masking import RecallMasker

    clean = RecallResponse(
        intent="search",
        query="hello",
        evidence=[
            RecallEvidence(
                memory_id="m1",
                source_id="notes",
                heading="Hello",
                text="Just a plain note.",
            )
        ],
    )
    assert RecallMasker(clean).apply() is False

    pre_redacted = RecallResponse(
        intent="search",
        query="hello",
        evidence=[
            RecallEvidence(
                memory_id="m1",
                source_id="notes",
                heading="Hello",
                text="Already masked [REDACTED_SECRET].",
            )
        ],
    )
    assert RecallMasker(pre_redacted).apply() is True


@pytest.mark.parametrize(
    ("secret_value",),
    (
        ("Schl\u00fcssel7" + "Zq91",),
        ('Wal"rus7Tan' + "Zq91",),
        ("Wal\\rus7Tan" + "Zq91",),
        ('ab"cd99',),
        ("ab\\cd99",),
    ),
)
def test_payload_sources_masks_non_ascii_quote_and_backslash_values(
    secret_value: str,
) -> None:
    from ai_memory_mcp.recall_masking import note_masker, payload_sources

    for payload in (
        {"password": secret_value},
        {"note": f"password: {secret_value}"},
        {"auth": {"password": secret_value, "copy": secret_value}},
    ):
        mask = note_masker(*payload_sources(payload))
        masked = mask(payload)
        rendered = json.dumps(masked, ensure_ascii=False)
        assert secret_value not in rendered
        assert "[REDACTED_SECRET]" in rendered


@pytest.mark.parametrize(
    ("first", "second", "keep"),
    (
        ("Signature: parse_note(path)", "call parse_note(path) in heron", "parse_note(path)"),
        ("cookies: third-party", "heron blocks third-party trackers", "third-party"),
        (
            "repo https://nora.nair" + "@" + "bitbucket.example/heron/x.git",
            "heron review by nora.nair today",
            "nora.nair",
        ),
        ("signature: 2026-12-01", "heron release is 2026-12-01", "2026-12-01"),
    ),
)
def test_ordinary_values_after_strict_keys_and_url_users_stay_visible_in_recall_response(
    first: str, second: str, keep: str
) -> None:
    from ai_memory_mcp.models import RecallEvidence, RecallResponse
    from ai_memory_mcp.recall_masking import RecallMasker

    response = RecallResponse(
        intent="search",
        query="heron",
        evidence=[
            RecallEvidence(
                memory_id="art-1",
                source_id="chat",
                heading="Thread",
                text=f"{first}\n{second}",
                evidence_class="raw",
            )
        ],
    )
    changed = RecallMasker(
        response,
        sources=lambda ids: {"art-1": ("Thread", "artifact://message/art-1", first, second)},
    ).apply()
    assert changed is False
    assert keep in response.evidence[0].text
    assert "[REDACTED_" not in response.evidence[0].text
