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
    for version in ("1", "2"):
        _assert_clean(_call(settings, "memory_recall", {"query": query, "response_version": version}))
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
    from ai_memory_mcp.server import _modern_response

    monkeypatch.setattr(MemoryService, "_engine_for_generation", lambda self, generation: None)
    monkeypatch.setattr(MemoryService, "_artifact_schema_available", lambda self: False)
    response = MemoryService(settings).recall("show password")
    payload = _modern_response(response, settings)
    assert payload.execution == "failed"
    assert (payload.status, payload.decision) == (None, None)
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
        {"memory_id": "mem-old", "signal": "superseded", "evidence_uri": "test:1",
         "superseded_by": "mem-lift-samplevalue9876"},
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
