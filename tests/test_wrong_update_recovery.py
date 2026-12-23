"""Story tests: right fact, wrong update, correction in another session.

Each session uses only the public MCP tool functions (memory_remember,
memory_upsert, memory_read, memory_recall, memory_sync) and acts strictly
on what those tools return.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir()
    state.mkdir()
    cfg = Settings(
        memory_root=vault,
        state_dir=state,
        graph_path=state / "graph.json",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
        log_dir=tmp_path / "logs",
        embedding_provider="hashed",
        reranker="none",
        audit_logging_enabled=False,
    )
    migrate_artifact_db(cfg)
    return cfg


def _call(settings: Settings, name: str, **arguments: Any) -> Any:
    manager = create_server(settings)._tool_manager
    return asyncio.run(manager.call_tool(name, arguments))


def _sync(settings: Settings) -> None:
    assert MemoryService(settings).sync().ok


def _recall_evidence_texts(settings: Settings, query: str) -> list[str]:
    resp = _call(settings, "memory_recall", query=query)
    return [item.text for item in resp.evidence]


def test_wrong_update_by_supersede_can_be_recovered_in_session_3(
    settings: Settings,
) -> None:
    # Session 1 saves the right fact.
    s1 = _call(
        settings,
        "memory_remember",
        topic="Cache TTL",
        heading="Default TTL",
        claim="The cache default TTL is 300 seconds.",
        kind="fact",
    )
    assert s1["applied"] is True
    _sync(settings)

    # Session 2 supersedes it with a wrong fact.
    s2 = _call(
        settings,
        "memory_remember",
        topic="Cache TTL",
        heading="Default TTL",
        claim="The cache default TTL is 9999 seconds.",
        supersedes_slice_id=s1["slice_id"],
    )
    assert s2["applied"] is True
    assert s2["mode"] == "supersede"
    _sync(settings)

    # Session 3 only knows what the tools return: recall shows the wrong value,
    # memory_read shows the full note including the superseded original section.
    rec = _call(settings, "memory_recall", query="cache default TTL")
    assert rec.evidence
    memory_id = rec.evidence[0].memory_id
    wrong_slice_id = rec.evidence[0].slice_id
    assert wrong_slice_id == s2["slice_id"]

    note = _call(settings, "memory_read", identity=memory_id)
    # The original text is still inside the note as a superseded section.
    superseded_slices = [s for s in note["slices"] if s["status"] == "superseded"]
    assert superseded_slices
    original_slice = _call(
        settings,
        "memory_read",
        identity=memory_id,
        slice_id=superseded_slices[0]["slice_id"],
    )
    assert "300 seconds" in original_slice["content"]

    # Session 3 corrects the note by superseding the wrong slice with the original fact.
    s3 = _call(
        settings,
        "memory_remember",
        topic="Cache TTL",
        heading="Default TTL",
        claim=original_slice["content"],
        supersedes_slice_id=wrong_slice_id,
    )
    assert s3["applied"] is True
    _sync(settings)

    # Recall now returns the right fact as current and never the wrong one.
    snippets = _recall_evidence_texts(settings, "cache default TTL")
    assert any("300 seconds" in text for text in snippets)
    assert not any("9999 seconds" in text for text in snippets)

    # Only one active section exists for Default TTL.
    final_note = _call(settings, "memory_read", identity=memory_id)
    active = [s for s in final_note["slices"] if s["status"] == "active"]
    assert len(active) == 1
    assert active[0]["slice_id"] == s3["slice_id"]


def test_wrong_update_by_append_can_be_recovered_in_session_3(
    settings: Settings,
) -> None:
    # Session 1 saves the right fact.
    s1 = _call(
        settings,
        "memory_remember",
        topic="Retry Limit",
        heading="Policy",
        claim="The worker retries 3 times before dead-lettering.",
        kind="fact",
    )
    assert s1["applied"] is True
    _sync(settings)

    # Session 2 appends a wrong conflicting claim in the same note.
    s2 = _call(
        settings,
        "memory_remember",
        topic="Retry Limit",
        heading="Policy Update",
        claim="The worker retries 50 times before dead-lettering.",
        kind="fact",
        mode="append",
    )
    assert s2["applied"] is True
    assert s2["mode"] == "append"
    _sync(settings)

    # Session 3 inspects the note via memory_read, sees both sections, and
    # supersedes the wrong appended section with the right fact (or retires it).
    rec = _call(settings, "memory_recall", query="worker retries dead-lettering")
    assert rec.evidence
    memory_id = rec.evidence[0].memory_id
    note = _call(settings, "memory_read", identity=memory_id)
    assert "3 times" in note["content"]
    assert "50 times" in note["content"]

    wrong_entry = next(
        s
        for s in note["slices"]
        if "50 times"
        in _call(settings, "memory_read", identity=memory_id, slice_id=s["slice_id"])[
            "content"
        ]
    )
    right_entry = next(
        s
        for s in note["slices"]
        if "3 times"
        in _call(settings, "memory_read", identity=memory_id, slice_id=s["slice_id"])[
            "content"
        ]
    )
    right_text = _call(
        settings, "memory_read", identity=memory_id, slice_id=right_entry["slice_id"]
    )["content"]

    # Supersede the wrong section with the verified right text, and replace/supersede
    # so only one current answer remains.
    s3 = _call(
        settings,
        "memory_remember",
        topic="Retry Limit",
        heading="Policy",
        claim=right_text,
        supersedes_slice_id=wrong_entry["slice_id"],
    )
    assert s3["applied"] is True
    _sync(settings)

    snippets = _recall_evidence_texts(settings, "worker retries dead-lettering")
    assert any("3 times" in text for text in snippets)
    assert not any("50 times" in text for text in snippets)
    assert all("3 times" in text for text in snippets)

    # Exactly one active section with this fact remains (no duplicate copy).
    final_note = _call(settings, "memory_read", identity=memory_id)
    active = [s for s in final_note["slices"] if s["status"] == "active"]
    assert len(active) == 1
    assert active[0]["slice_id"] == right_entry["slice_id"]
    assert s3["slice_id"] == right_entry["slice_id"]


def test_wrong_update_by_replace_section_recovers_via_history_and_restore(
    settings: Settings,
) -> None:
    # Session 1 saves the right fact.
    s1 = _call(
        settings,
        "memory_remember",
        topic="Queue Port",
        heading="Broker Port",
        claim="The message broker listens on port 5672.",
        kind="state",
    )
    assert s1["applied"] is True
    _sync(settings)

    # Session 2 replaces the section in place with a wrong fact.
    current = _call(
        settings, "memory_read", identity=s1["memory_id"], slice_id=s1["slice_id"]
    )
    s2 = _call(
        settings,
        "memory_remember",
        topic="Queue Port",
        heading="Broker Port",
        claim="The message broker listens on port 9999.",
        kind="state",
        slice_id=s1["slice_id"],
        expected_sha256=current["slice_sha256"],
    )
    assert s2["applied"] is True
    assert s2["mode"] == "replace"
    _sync(settings)

    # Session 3 has only the public tools: recall -> memory_read -> history ->
    # memory_restore -> memory_sync.
    rec = _call(settings, "memory_recall", query="message broker port")
    assert rec.evidence
    memory_id = rec.evidence[0].memory_id
    note = _call(settings, "memory_read", identity=memory_id)
    assert note["history_count"] >= 1
    hist = _call(settings, "memory_read", identity=memory_id, history=True)
    assert hist["versions"]
    old_ver_id = hist["versions"][0]["version"]
    old_slice = _call(
        settings,
        "memory_read",
        identity=memory_id,
        version=old_ver_id,
        slice_id=s1["slice_id"],
    )
    assert "5672" in old_slice["content"]

    restored = _call(
        settings,
        "memory_restore",
        identity=memory_id,
        version=old_ver_id,
        slice_id=s1["slice_id"],
        expected_sha256=note["doc_sha256"],
    )
    assert restored["applied"] is True
    assert restored["changed"] is True
    _sync(settings)

    snippets = _recall_evidence_texts(settings, "message broker port")
    assert any("5672" in text for text in snippets)
    assert not any("9999" in text for text in snippets)


def test_wrong_update_by_full_rewrite_recovers_via_history_and_restore(
    settings: Settings,
) -> None:
    # Session 1 saves the right fact via full Markdown write.
    note_path = "Notes/Batch Window.md"
    original_md = "\n".join(
        [
            "---",
            "schema_version: 2",
            "memory_id: mem-batch-window",
            "title: Batch Window",
            "type: memory",
            "record_type: note",
            "domain: work",
            "status: active",
            "created: 2026-01-01",
            "updated: 2026-01-01",
            "provenance:",
            "  - source: agent",
            "    reference: session-1",
            "    verified: 2026-01-01",
            "---",
            "",
            "# Batch Window",
            "",
            "## Schedule",
            "",
            "The nightly batch runs at 02:00 UTC.",
            "",
        ]
    )
    s1 = _call(settings, "memory_upsert", path=note_path, markdown=original_md)
    assert s1.created is True
    _sync(settings)

    # Session 2 overwrites the whole note with a wrong fact.
    wrong_md = original_md.replace("02:00 UTC", "15:00 UTC")
    s2 = _call(
        settings,
        "memory_upsert",
        path=note_path,
        markdown=wrong_md,
        expected_sha256=s1.sha256,
    )
    assert s2.changed is True
    _sync(settings)

    # Session 3 discovers the overwritten note through history and restores it.
    rec = _call(settings, "memory_recall", query="nightly batch schedule")
    assert rec.evidence
    memory_id = rec.evidence[0].memory_id
    note = _call(settings, "memory_read", identity=memory_id)
    assert note["history_count"] >= 1
    hist = _call(settings, "memory_read", identity=memory_id, history=True)
    old_ver_id = hist["versions"][0]["version"]
    old_note = _call(settings, "memory_read", identity=memory_id, version=old_ver_id)
    assert "02:00 UTC" in old_note["content"]

    restored = _call(
        settings,
        "memory_restore",
        identity=memory_id,
        version=old_ver_id,
        expected_sha256=note["doc_sha256"],
    )
    assert restored["applied"] is True
    assert restored["changed"] is True
    _sync(settings)

    snippets = _recall_evidence_texts(settings, "nightly batch schedule")
    assert any("02:00 UTC" in text for text in snippets)
    assert not any("15:00 UTC" in text for text in snippets)
