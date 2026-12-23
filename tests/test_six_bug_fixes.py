"""Regression tests for the six note-writing and search bug fixes."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import read_briefing
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
import time

from ai_memory_mcp.index import SCHEMA_VERSION
from ai_memory_mcp.slices import (
    _verify_other_sections_preserved,
    parse_markdown_slices,
    read_memory_note,
    remember_slice,
    slugify_heading,
)
from ai_memory_mcp.text import _normalize_status, parse_document


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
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


# ---------------------------------------------------------------------------
# Bug 1: Editing an existing note in old format (schema v1 / missing v2 fields)
# ---------------------------------------------------------------------------


def test_bug1_remember_edits_schema_v1_note_preserving_format_and_other_bytes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Legacy" / "OldNote.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    original = (
        "---\n"
        "schema_version: 1\n"
        "memory_id: mem-old-note\n"
        "title: Old Note\n"
        "type: memory\n"
        "status: active\n"
        "created: 2025-05-01\n"
        "updated: 2025-05-01\n"
        "custom_tag: keep-me-exact\n"
        "---\n\n"
        "# Old Note\n\n"
        "Unrelated preface paragraph   with trailing spaces.\n\n"
        "## Existing Section\n\n"
        "Original content untouched.\n"
    )
    note_path.write_text(original, encoding="utf-8")

    result = remember_slice(
        settings,
        topic="Old Note",
        heading="Added Fact",
        claim="New claim appended to legacy note.",
        kind="fact",
        mode="append",
    )
    assert result["applied"] is True
    assert result["changed"] is True

    after = note_path.read_text(encoding="utf-8")
    assert "schema_version: 1" in after
    assert "domain:" not in after
    assert "record_type:" not in after
    assert "provenance:" not in after
    assert "custom_tag: keep-me-exact" in after
    assert "Unrelated preface paragraph   with trailing spaces." in after
    assert "Original content untouched." in after
    assert "New claim appended to legacy note." in after
    # All bytes outside the updated: line and the appended section stay identical.
    from datetime import date

    today = date.today().isoformat()
    expected_prefix = original.replace("updated: 2025-05-01", f"updated: {today}")
    assert after.startswith(expected_prefix)
    assert after[len(expected_prefix):] == (
        "\n## Added Fact\n"
        f"%% slice: id=mem-old-note#added-fact kind=fact status=active updated={today} %%\n"
        "\nNew claim appended to legacy note.\n"
    )


def test_bug1_remember_edits_note_missing_schema_version_and_v2_fields(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "Minimal.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    original = (
        "---\n"
        "memory_id: mem-minimal\n"
        "title: Minimal\n"
        "status: active\n"
        "---\n\n"
        "# Minimal\n\n"
        "## Port\n\n"
        "Port is 3000.\n"
    )
    note_path.write_text(original, encoding="utf-8")
    current = read_memory_note(settings, memory_id="mem-minimal", slice_id="mem-minimal#port")

    result = remember_slice(
        settings,
        topic="Minimal",
        heading="Port",
        claim="Port is 4000.",
        slice_id=current["slice_id"],
        expected_sha256=current["slice_sha256"],
        mode="replace",
    )
    assert result["applied"] is True
    after = note_path.read_text(encoding="utf-8")
    assert "schema_version:" not in after
    assert "domain:" not in after
    assert "provenance:" not in after
    assert "Port is 4000." in after
    # Exact byte preservation outside the edited section.
    from datetime import date

    today = date.today().isoformat()
    assert after == original.replace(
        "## Port\n\nPort is 3000.",
        f"## Port\n%% slice: id=mem-minimal#port kind=fact status=active updated={today} %%\n\nPort is 4000.",
    )


def test_bug1_new_note_still_requires_schema_v2_and_broken_yaml_rejected(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # New note missing v2 fields via upsert_memory must still be rejected.
    v1_md = (
        "---\n"
        "schema_version: 1\n"
        "memory_id: mem-new-v1\n"
        "title: New V1\n"
        "type: memory\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "---\n\n"
        "# New V1\n\n"
        "Text.\n"
    )
    with pytest.raises(ValueError, match="schema-version|required-field"):
        upsert_memory(settings.memory_root, relative_path="Notes/New V1.md", markdown=v1_md)

    # Editing an existing note with broken YAML must still be refused.
    existing = settings.memory_root / "Notes" / "Existing.md"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text(v1_md, encoding="utf-8")
    sha = read_memory_note(settings, path="Notes/Existing.md")["doc_sha256"]
    broken_yaml = "---\nmemory_id: [unterminated\n---\n# Broken\n"
    with pytest.raises(ValueError, match="frontmatter"):
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/Existing.md",
            markdown=broken_yaml,
            expected_sha256=sha,
        )

    # Editing an existing plain Markdown note without frontmatter keeps it frontmatter-free.
    plain = settings.memory_root / "Notes" / "Plain.md"
    plain.write_text("# Plain\n\n## Fact\n\nOriginal plain line.\n", encoding="utf-8")
    res = remember_slice(
        settings,
        topic="Plain",
        heading="Second",
        claim="Appended plain line.",
        relative_path="Notes/Plain.md",
        mode="append",
    )
    assert res["applied"] is True
    after_plain = plain.read_text(encoding="utf-8")
    assert not after_plain.startswith("---")
    assert "Original plain line." in after_plain
    assert "Appended plain line." in after_plain


# ---------------------------------------------------------------------------
# Bug 2: Two agents cannot leave two current answers; supersede/replace retired
# ---------------------------------------------------------------------------


def test_bug2_superseding_already_superseded_slice_raises_conflict_with_current_answer(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="Host", heading="Primary", claim="Host is alpha.", kind="fact")
    s2 = remember_slice(
        settings,
        topic="Host",
        heading="Primary",
        claim="Host is beta.",
        supersedes_slice_id=s1["slice_id"],
    )
    # Second agent tries to supersede s1 with a different value.
    with pytest.raises(ValueError) as exc_info:
        remember_slice(
            settings,
            topic="Host",
            heading="Primary",
            claim="Host is gamma.",
            supersedes_slice_id=s1["slice_id"],
        )
    msg = str(exc_info.value)
    assert s2["slice_id"] in msg
    assert "Host is beta." in msg

    # Only one active section remains.
    note = read_memory_note(settings, memory_id=s1["memory_id"])
    active = [s for s in note["slices"] if s["status"] == "active"]
    assert [s["slice_id"] for s in active] == [s2["slice_id"]]


def test_bug2_supersede_follows_chain_and_protects_against_loops(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="Chain", heading="Value", claim="Value is one.", kind="fact")
    s2 = remember_slice(
        settings, topic="Chain", heading="Value", claim="Value is two.", supersedes_slice_id=s1["slice_id"]
    )
    s3 = remember_slice(
        settings, topic="Chain", heading="Value", claim="Value is three.", supersedes_slice_id=s2["slice_id"]
    )
    with pytest.raises(ValueError) as exc_info:
        remember_slice(
            settings, topic="Chain", heading="Value", claim="Value is four.", supersedes_slice_id=s1["slice_id"]
        )
    msg = str(exc_info.value)
    assert s3["slice_id"] in msg
    assert "Value is three." in msg

    # Loop in superseded_by must not hang or crash with RecursionError.
    note_path = settings.memory_root / "Notes" / "Loop.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-loop\n"
        "title: Loop\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: test\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Loop\n\n"
        "## A\n"
        "%% slice: id=mem-loop#a kind=fact status=superseded superseded_by=mem-loop#b %%\n"
        "Text A.\n\n"
        "## B\n"
        "%% slice: id=mem-loop#b kind=fact status=superseded superseded_by=mem-loop#a %%\n"
        "Text B.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="superseded"):
        remember_slice(
            settings,
            topic="Loop",
            heading="A",
            claim="New value.",
            supersedes_slice_id="mem-loop#a",
        )


def test_bug2_retry_after_lost_reply_is_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="Retry", heading="Port", claim="Port 8000.", kind="fact")
    s2 = remember_slice(
        settings,
        topic="Retry",
        heading="Port",
        claim="Port 9000.",
        supersedes_slice_id=s1["slice_id"],
    )
    # Caller retries the exact same supersede after losing the reply.
    retry = remember_slice(
        settings,
        topic="Retry",
        heading="Port",
        claim="Port 9000.",
        supersedes_slice_id=s1["slice_id"],
    )
    assert retry["applied"] is True
    assert retry["changed"] is False
    assert retry["slice_id"] == s2["slice_id"]
    assert retry["superseded_slice_id"] == s1["slice_id"]


def test_bug2_replace_must_not_reactivate_retired_or_superseded_slice(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="Retire", heading="Rule", claim="Old rule.", kind="state")
    s2 = remember_slice(
        settings,
        topic="Retire",
        heading="Rule",
        claim="Current rule.",
        supersedes_slice_id=s1["slice_id"],
    )
    retired = read_memory_note(settings, memory_id=s1["memory_id"], slice_id=s1["slice_id"])
    assert retired["status"] == "superseded"
    with pytest.raises(ValueError) as exc_info:
        remember_slice(
            settings,
            topic="Retire",
            heading="Rule",
            claim="Sneaky overwrite.",
            slice_id=s1["slice_id"],
            expected_sha256=retired["slice_sha256"],
            mode="replace",
        )
    msg = str(exc_info.value)
    assert s2["slice_id"] in msg
    assert "Current rule." in msg

    # Retired slice stays superseded.
    after = read_memory_note(settings, memory_id=s1["memory_id"], slice_id=s1["slice_id"])
    assert after["status"] == "superseded"

    # Archived slice also refuses replace.
    arch_path = settings.memory_root / "Notes" / "ArchivedSec.md"
    arch_path.parent.mkdir(parents=True, exist_ok=True)
    arch_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-arch-sec\n"
        "title: ArchivedSec\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: test\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# ArchivedSec\n\n"
        "## Old\n"
        "%% slice: id=mem-arch-sec#old kind=state status=archived %%\n"
        "Retired text.\n",
        encoding="utf-8",
    )
    arch_slice = read_memory_note(settings, memory_id="mem-arch-sec", slice_id="mem-arch-sec#old")
    with pytest.raises(ValueError, match="archived"):
        remember_slice(
            settings,
            topic="ArchivedSec",
            heading="Old",
            claim="Reactivate attempt.",
            slice_id="mem-arch-sec#old",
            expected_sha256=arch_slice["slice_sha256"],
            mode="replace",
        )
    assert read_memory_note(
        settings, memory_id="mem-arch-sec", slice_id="mem-arch-sec#old"
    )["status"] == "archived"


# ---------------------------------------------------------------------------
# Bug 3: Distinct topics (C++ vs C#, non-Latin titles) must not share one note
# ---------------------------------------------------------------------------


def test_bug3_cpp_and_csharp_get_separate_notes_and_ids(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    cpp = remember_slice(settings, topic="C++", claim="C++ uses RAII.", kind="fact")
    csharp = remember_slice(settings, topic="C#", claim="C# uses garbage collection.", kind="fact")
    assert cpp["memory_id"] != csharp["memory_id"]
    assert cpp["path"] != csharp["path"]

    # Saving again under the same title finds the same existing note.
    cpp2 = remember_slice(settings, topic="C++", heading="Templates", claim="C++ has templates.", kind="fact")
    assert cpp2["memory_id"] == cpp["memory_id"]
    assert cpp2["path"] == cpp["path"]


def test_bug3_non_latin_titles_get_separate_notes_and_ids(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    jp1 = remember_slice(settings, topic="日本語ノート", claim="First Japanese fact.", kind="fact")
    jp2 = remember_slice(settings, topic="中国語ノート", claim="Second CJK fact.", kind="fact")
    assert jp1["memory_id"] != jp2["memory_id"]
    assert jp1["path"] != jp2["path"]

    # Saving again under the same non-Latin title reuses the same note.
    jp1_again = remember_slice(
        settings, topic="日本語ノート", heading="追加", claim="Another fact.", kind="fact"
    )
    assert jp1_again["memory_id"] == jp1["memory_id"]
    assert jp1_again["path"] == jp1["path"]


def test_bug3_reuses_preexisting_note_made_before_fix_without_changing_its_id(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # Pre-existing note created before this fix had memory_id: mem-c and title: C++
    old_cpp = settings.memory_root / "Notes" / "C++.md"
    old_cpp.parent.mkdir(parents=True, exist_ok=True)
    old_cpp.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-c\n"
        "title: C++\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: agent\n"
        "    reference: pre-fix\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# C++\n\n"
        "## Basics\n\n"
        "C++ is compiled.\n",
        encoding="utf-8",
    )
    # Saving again under "C++" must find the existing note and keep mem-c.
    cpp_add = remember_slice(
        settings, topic="C++", heading="STL", claim="STL provides containers.", kind="fact"
    )
    assert cpp_add["memory_id"] == "mem-c"
    assert cpp_add["path"] == "Notes/C++.md"

    # Saving under "C#" must NOT reuse the C++ note!
    csharp = remember_slice(settings, topic="C#", claim="C# runs on CLR.", kind="fact")
    assert csharp["memory_id"] != "mem-c"
    assert csharp["path"] != "Notes/C++.md"


# ---------------------------------------------------------------------------
# Bug 4: Unclosed code blocks & post-edit section integrity check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_claim",
    [
        "Example:\n```python\nprint('hi')\n",
        "Example:\n~~~bash\necho hi\n",
        "Example:\n````markdown\n```\ninner\n",
        "Example:\n   ```json\n{}\n",
        "- item\n  ```python\n  x = 1\n",
        "1. item\n   ~~~yaml\n   a: 1\n",
    ],
)
def test_bug4_refuses_unclosed_code_fences(tmp_path: Path, bad_claim: str) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="CodeTest", heading="First", claim="First section.", kind="fact")
    remember_slice(settings, topic="CodeTest", heading="Second", claim="Second section.", kind="fact")
    with pytest.raises(ValueError, match="(?i)fence|code block|unclosed"):
        remember_slice(
            settings,
            topic="CodeTest",
            heading="Bad",
            claim=bad_claim,
            mode="append",
        )
    # Existing sections untouched.
    note = read_memory_note(settings, memory_id="mem-codetest")
    assert len(note["slices"]) == 2


def test_bug4_allows_properly_closed_code_fences(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    good_claim = (
        "Here is a fenced block:\n"
        "````markdown\n"
        "```python\n"
        "x = 1\n"
        "```\n"
        "````\n"
        "- list item\n"
        "  ~~~sh\n"
        "  echo ok\n"
        "  ~~~\n"
    )
    res = remember_slice(settings, topic="GoodCode", heading="Sample", claim=good_claim, kind="fact")
    assert res["applied"] is True


def test_bug4_post_edit_check_refuses_write_if_other_sections_damaged(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "Damaged.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    # A note already on disk with two sections where section 1 has an unclosed fence
    # inside a body that gets edited, or where editing section 1 would swallow section 2.
    remember_slice(settings, topic="Integrity", heading="One", claim="Fact one.", kind="state")
    remember_slice(settings, topic="Integrity", heading="Two", claim="Fact two.", kind="fact", mode="append")
    one = read_memory_note(settings, memory_id="mem-integrity", slice_id="mem-integrity#one")
    with pytest.raises(ValueError, match="(?i)fence|code block|unclosed"):
        remember_slice(
            settings,
            topic="Integrity",
            heading="One",
            claim="Updated:\n```python\nopen forever",
            slice_id=one["slice_id"],
            expected_sha256=one["slice_sha256"],
            mode="replace",
        )
    after = read_memory_note(settings, memory_id="mem-integrity")
    assert len(after["slices"]) == 2
    assert "Fact two." in after["content"]


# ---------------------------------------------------------------------------
# Bug 5: Unopenable chat/artifact database degrades gracefully, never complete
# ---------------------------------------------------------------------------


def test_bug5_unopenable_artifact_db_returns_notes_as_partial_never_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    remember_slice(
        settings,
        topic="Backup Policy",
        heading="Schedule",
        claim="Snapshots run every night at 03:00 UTC.",
        kind="fact",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Simulate OperationalError when opening the artifact DB (e.g. locked / permissions / corrupt path)
    import ai_memory_mcp.service as service_mod

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(service_mod, "connect_artifact_db", _boom)

    # Search of notes must NOT fail with OperationalError; must return notes with partial state.
    resp = service.recall("Snapshots run every night")
    assert resp.evidence
    assert any("03:00 UTC" in item.text for item in resp.evidence)
    state = resp._execution_state
    assert state.execution == "partial"
    assert state.execution != "complete"
    assert "artifact_unavailable" in state.reason_codes

    # Also verify memory_read, memory_status, and memory_briefing do not raise OperationalError.
    note = read_memory_note(settings, memory_id="mem-backup-policy")
    assert "03:00 UTC" in note["content"]
    status = service.status()
    assert status.artifact_database.available is False
    briefing = read_briefing(settings)
    assert "content" in briefing


def test_bug5_unopenable_artifact_db_during_fresh_service_init_returns_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When artifact DB exists on disk but fails to open before schema cache is warm."""
    settings = _settings(tmp_path)
    remember_slice(
        settings,
        topic="DNS Config",
        heading="Upstream",
        claim="Upstream resolver is 192.0.2.53.",
        kind="fact",
    )
    assert MemoryService(settings).sync().ok

    # Replace the artifact DB file with a directory or unreadable file / force OperationalError
    # in connect_artifact_db for a brand-new MemoryService instance.
    # Use an actual filesystem block (chmod 0o000) so the real subprocess recall
    # worker also encounters OperationalError when opening the chat database.
    settings.artifact_db.chmod(0o000)
    try:
        fresh_service = MemoryService(settings)
        resp = fresh_service.recall("Upstream resolver 192.0.2.53")
        assert resp.evidence
        assert any("192.0.2.53" in item.text for item in resp.evidence)
        state = resp._execution_state
        assert state.execution == "partial"
        assert state.execution != "complete"
        assert "artifact_unavailable" in state.reason_codes

        # Tool-level recall (via subprocess worker) also reports partial and reason code.
        tool_resp = _call(settings, "memory_recall", query="Upstream resolver 192.0.2.53")
        assert tool_resp.evidence
        assert tool_resp.execution == "partial"
        assert "artifact_unavailable" in tool_resp.reason_codes

        # memory_read, memory_status, and memory_briefing also stay working.
        read_res = _call(settings, "memory_read", identity="mem-dns-config")
        assert "192.0.2.53" in read_res["content"]
        status_res = _call(settings, "memory_status", compact=True)
        assert status_res["artifact_db_available"] is False
        briefing_res = _call(settings, "memory_briefing", scope="global")
        assert "content" in briefing_res
    finally:
        settings.artifact_db.chmod(0o600)


# ---------------------------------------------------------------------------
# Bug 6: Unknown / misspelled status refused on write, needs-review + warning on sync/status
# ---------------------------------------------------------------------------


def test_bug6_upsert_refuses_unknown_status_and_accepts_case_and_hyphen_underscore(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    bad_md = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-bad-status\n"
        "title: Bad Status\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: supersedd\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: agent\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Bad Status\n\n"
        "Body.\n"
    )
    with pytest.raises(ValueError) as exc_info:
        upsert_memory(settings.memory_root, relative_path="Notes/BadStatus.md", markdown=bad_md)
    msg = str(exc_info.value)
    assert "active" in msg
    assert "needs-review" in msg
    assert "superseded" in msg
    assert "archived" in msg

    # Bad status inside a slice metadata comment on upsert must also be refused.
    bad_slice_md = bad_md.replace("status: supersedd", "status: active") + (
        "\n## Section\n%% slice: id=mem-bad-status#section kind=fact status=supersedd %%\nText.\n"
    )
    with pytest.raises(ValueError) as exc_info2:
        upsert_memory(
            settings.memory_root, relative_path="Notes/BadSliceStatus.md", markdown=bad_slice_md
        )
    msg2 = str(exc_info2.value)
    assert "active" in msg2 and "superseded" in msg2

    # Case differences and "-" vs "_" must be accepted.
    ok_md = bad_md.replace("status: supersedd", "status: NEEDS_REVIEW")
    res = upsert_memory(settings.memory_root, relative_path="Notes/CaseStatus.md", markdown=ok_md)
    assert res["created"] is True


def test_bug6_external_unknown_status_indexed_as_needs_review_and_warned(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "Typo.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-typo\n"
        "title: Typo Note\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: supersedd\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: external-edit\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Typo Note\n\n"
        "## Good Section\n\n"
        "Text.\n\n"
        "## Typo Section\n"
        "%% slice: id=mem-typo#typo-section kind=fact status=archved %%\n"
        "Section text.\n",
        encoding="utf-8",
    )

    # Direct parse_document & parse_markdown_slices classify unknown status as needs-review.
    assert _normalize_status("supersedd") == "needs-review"
    assert _normalize_status("NEEDS_REVIEW") == "needs-review"
    assert _normalize_status("In_Progress") == "active"
    doc = parse_document(note_path, settings.memory_root)
    assert doc.status == "needs-review"
    slices = parse_markdown_slices(doc.memory_id, doc.title, doc.body, default_status=doc.status)
    typo_slice = next(s for s in slices if s.slice_id == "mem-typo#typo-section")
    assert typo_slice.status == "needs-review"

    # Sync succeeds and reports warnings for the unknown statuses.
    service = MemoryService(settings)
    sync_res = service.sync()
    assert sync_res.ok is True
    assert any("supersedd" in w or "unknown status" in w.casefold() for w in sync_res.warnings)
    assert any("archved" in w or "unknown status" in w.casefold() for w in sync_res.warnings)

    # memory_status reports the warning too (both full and compact).
    status_full = service.status()
    assert any("supersedd" in w or "unknown status" in w.casefold() for w in status_full.warnings)
    status_compact = _call(settings, "memory_status", compact=True)
    assert any(
        "supersedd" in w or "unknown status" in w.casefold() for w in status_compact["warnings"]
    )


# ---------------------------------------------------------------------------
# Review Round 2 regressions (Items 1-13)
# ---------------------------------------------------------------------------


def test_review1_fence_regex_is_linear_on_long_indented_lines() -> None:
    for line in (
        " " * 10_000 + "text",
        "\t" * 10_000 + "text",
        "- " * 5_000 + "text",
        "   - 1. " * 1_250 + "text",
    ):
        started = time.perf_counter()
        slices = parse_markdown_slices("mem-perf", "Perf", f"## One\n\n{line}\n\n## Two\n\nOk.\n")
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5, f"Slow fence parse: {elapsed:.3f}s"
        assert [s.slice_id for s in slices] == ["mem-perf#one", "mem-perf#two"]


def test_review2_four_space_indented_code_block_does_not_open_fence(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    # Outside a list item, 4+ leading spaces is indented code, not a fence opener.
    body = (
        "## First\n\n"
        "Example literal backticks in indented code:\n\n"
        "    ```python\n"
        "    x = 1\n\n"
        "## Second\n\n"
        "Second section must remain visible.\n"
    )
    slices = parse_markdown_slices("mem-indent", "Indent", body)
    assert [s.slice_id for s in slices] == ["mem-indent#first", "mem-indent#second"]
    assert "Second section must remain visible." in slices[1].body

    # A claim with such 4-space indented code must be accepted by remember_slice.
    claim = "Literal example:\n\n    ```python\n    print(1)\n"
    res = remember_slice(settings, topic="IndentClaim", heading="Ex", claim=claim, kind="fact")
    assert res["applied"] is True


def test_review3_preexisting_problems_elsewhere_in_note_do_not_block_unrelated_edit(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "Messy.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-messy\n"
        "title: Messy\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: done\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: external\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Messy\n\n"
        "## Broken Other Section\n"
        "%% slice: id=mem-messy#broken kind=fact status=bogus_status %%\n"
        "Already broken:\n"
        "```python\n"
        "never_closed()\n",
        encoding="utf-8",
    )
    # Appending a clean section to this note must succeed without forcing repair
    # of the unrelated pre-existing unknown statuses or unclosed fence.
    # (Note: an unclosed fence at EOF in the existing note still parses as one
    # section unless closed; test both unknown-status note + unknown-status slice
    # and unclosed fence in another section when editing an earlier section.)
    note_path2 = settings.memory_root / "Notes" / "Messy2.md"
    note_path2.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-messy2\n"
        "title: Messy2\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: done\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: external\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Messy2\n\n"
        "## Clean Section\n\n"
        "Initial text.\n\n"
        "## Broken Later Section\n"
        "%% slice: id=mem-messy2#broken kind=fact status=bogus_status %%\n"
        "Unclosed fence here:\n"
        "```python\n"
        "x = 1\n",
        encoding="utf-8",
    )
    clean = read_memory_note(settings, memory_id="mem-messy2", slice_id="mem-messy2#clean-section")
    res = remember_slice(
        settings,
        topic="Messy2",
        heading="Clean Section",
        claim="Updated clean text.",
        slice_id=clean["slice_id"],
        expected_sha256=clean["slice_sha256"],
        mode="replace",
    )
    assert res["applied"] is True
    after = note_path2.read_text(encoding="utf-8")
    assert "status: done" in after
    assert "status=bogus_status" in after
    assert "Updated clean text." in after

    # Direct memory_upsert introducing a NEW bad status must still be refused.
    sha = read_memory_note(settings, memory_id="mem-messy2")["doc_sha256"]
    with pytest.raises(ValueError, match="Unknown status"):
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/Messy2.md",
            markdown=after.replace("status: done", "status: freshly_broken"),
            expected_sha256=sha,
        )


def test_review4_upsert_protects_v2_and_v1_notes_against_damage(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    v2_md = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-v2-guard\n"
        "title: V2 Guard\n"
        "type: memory\n"
        "record_type: project\n"
        "collection: Projects\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: agent\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# V2 Guard\n\n"
        "Body.\n"
    )
    created = upsert_memory(
        settings.memory_root,
        relative_path="Collections/Projects/Records/V2 Guard.md",
        markdown=v2_md,
    )
    sha = created["sha256"]

    # Refused updates to an existing v2 note:
    bad_v2_variants = [
        v2_md.replace("memory_id: mem-v2-guard\n", ""),  # memory_id removed
        v2_md.replace("memory_id: mem-v2-guard", "memory_id: mem-other"),  # memory_id changed
        v2_md.replace("title: V2 Guard\n", ""),  # title removed
        v2_md.replace("provenance:\n  - source: agent\n    reference: synthetic\n    verified: 2026-01-01\n", ""),  # provenance removed
        "# V2 Guard\n\nNo frontmatter.\n",  # frontmatter removed
        "",  # empty file
        v2_md.replace("schema_version: 2", "schema_version: 1"),  # downgrade v2 -> v1
        v2_md.replace("collection: Projects", "collection: People"),  # wrong collection
    ]
    for bad in bad_v2_variants:
        with pytest.raises(ValueError):
            upsert_memory(
                settings.memory_root,
                relative_path="Collections/Projects/Records/V2 Guard.md",
                markdown=bad,
                expected_sha256=sha,
            )

    # Existing v1 note: refuse empty file, changed/removed memory_id, or removing a required field it already had.
    v1_path = settings.memory_root / "Notes" / "V1Guard.md"
    v1_path.parent.mkdir(parents=True, exist_ok=True)
    v1_md = (
        "---\n"
        "schema_version: 1\n"
        "memory_id: mem-v1-guard\n"
        "title: V1 Guard\n"
        "type: memory\n"
        "status: active\n"
        "created: 2025-01-01\n"
        "updated: 2025-01-01\n"
        "---\n\n"
        "# V1 Guard\n\n"
        "Old body.\n"
    )
    v1_path.write_text(v1_md, encoding="utf-8")
    v1_sha = read_memory_note(settings, path="Notes/V1Guard.md")["doc_sha256"]
    for bad_v1 in (
        "",
        "   \n",
        v1_md.replace("memory_id: mem-v1-guard\n", ""),
        v1_md.replace("memory_id: mem-v1-guard", "memory_id: mem-renamed"),
        v1_md.replace("title: V1 Guard\n", ""),
        v1_md.replace("created: 2025-01-01\n", ""),
    ):
        with pytest.raises(ValueError):
            upsert_memory(
                settings.memory_root,
                relative_path="Notes/V1Guard.md",
                markdown=bad_v1,
                expected_sha256=v1_sha,
            )


def test_review5_finds_old_notes_without_title_field_plain_files_and_aliases(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # 1. Note with frontmatter but no title field (title comes from H1).
    h1_note = settings.memory_root / "Notes" / "legacy_h1.md"
    h1_note.parent.mkdir(parents=True, exist_ok=True)
    h1_note.write_text(
        "---\nmemory_id: mem-billing-guide\nstatus: active\n---\n\n# Billing Guide\n\n## Intro\n\nOld.\n",
        encoding="utf-8",
    )
    res1 = remember_slice(
        settings, topic="Billing Guide", heading="Update", claim="New billing fact.", mode="append"
    )
    assert res1["path"] == "Notes/legacy_h1.md"
    assert res1["memory_id"] == "mem-billing-guide"

    # 2. Note without frontmatter at all (title from filename stem).
    plain_note = settings.memory_root / "Notes" / "PlainTopic.md"
    plain_note.write_text("Some plain content.\n\n## Details\n\nFirst detail.\n", encoding="utf-8")
    res2 = remember_slice(
        settings, topic="PlainTopic", heading="More", claim="Second detail.", mode="append"
    )
    assert res2["path"] == "Notes/PlainTopic.md"

    # 3. Note identified by alias.
    aliased = settings.memory_root / "Notes" / "Kubernetes.md"
    aliased.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-kubernetes\n"
        "title: Kubernetes\n"
        "aliases:\n"
        "  - K8s Cluster\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: agent\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Kubernetes\n\n"
        "## Nodes\n\n"
        "Three worker nodes.\n",
        encoding="utf-8",
    )
    res3 = remember_slice(
        settings, topic="K8s Cluster", heading="Ingress", claim="Uses nginx ingress.", mode="append"
    )
    assert res3["path"] == "Notes/Kubernetes.md"
    assert res3["memory_id"] == "mem-kubernetes"


def test_review6_topic_separation_for_slug_and_filename_collisions(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    # 1. "foo bar" vs "foo-bar" must both succeed as distinct notes.
    r1 = remember_slice(settings, topic="foo bar", claim="Space topic.", kind="fact")
    r2 = remember_slice(settings, topic="foo-bar", claim="Hyphen topic.", kind="fact")
    assert r1["memory_id"] != r2["memory_id"]
    assert r1["path"] != r2["path"]
    # Repeated saves find the same note.
    assert remember_slice(settings, topic="foo bar", heading="Two", claim="More space.", mode="append")["path"] == r1["path"]
    assert remember_slice(settings, topic="foo-bar", heading="Two", claim="More hyphen.", mode="append")["path"] == r2["path"]

    # 2. "A/B", "A:B", "A?B" must each get their own file and ID.
    ab1 = remember_slice(settings, topic="A/B", claim="Slash.", kind="fact")
    ab2 = remember_slice(settings, topic="A:B", claim="Colon.", kind="fact")
    ab3 = remember_slice(settings, topic="A?B", claim="Question.", kind="fact")
    assert len({ab1["path"], ab2["path"], ab3["path"]}) == 3
    assert len({ab1["memory_id"], ab2["memory_id"], ab3["memory_id"]}) == 3
    assert remember_slice(settings, topic="A:B", heading="Extra", claim="More colon.", mode="append")["path"] == ab2["path"]

    # 3. Existing Notes/Deploy.md with a different title must not be overwritten or appended to by topic "Deploy".
    existing = settings.memory_root / "Notes" / "Deploy.md"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-release-checklist\n"
        "title: Release Checklist\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Release Checklist\n\n"
        "## Steps\n\n"
        "Run smoke tests.\n",
        encoding="utf-8",
    )
    dep = remember_slice(settings, topic="Deploy", claim="Deploy on Tuesdays.", kind="fact")
    assert dep["path"] != "Notes/Deploy.md"
    assert "Deploy on Tuesdays." not in existing.read_text(encoding="utf-8")
    dep2 = remember_slice(settings, topic="Deploy", heading="Window", claim="14:00 UTC.", mode="append")
    assert dep2["path"] == dep["path"]


def test_review7_schema_version_bumped_and_rebuilds_existing_index(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 20
    settings = _settings(tmp_path)
    note = settings.memory_root / "Notes" / "StatusCheck.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-sc\n"
        "title: StatusCheck\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: typo_status\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# StatusCheck\n\n"
        "Body.\n",
        encoding="utf-8",
    )
    service = MemoryService(settings)
    assert service.sync().ok
    # Downgrade index schema_version to 19 and fake old status='active' to confirm upgrade rebuilds.
    from ai_memory_mcp.index import current_index_path

    idx_path = current_index_path(settings)
    assert idx_path is not None
    with sqlite3.connect(idx_path) as conn:
        conn.execute("UPDATE metadata SET value = '19' WHERE key = 'schema_version'")
        conn.execute("UPDATE documents SET status = 'active' WHERE memory_id = 'mem-sc'")
        conn.commit()
    assert service.sync().ok
    new_idx = current_index_path(settings)
    assert new_idx is not None
    with sqlite3.connect(new_idx) as conn:
        row = conn.execute("SELECT status FROM documents WHERE memory_id = 'mem-sc'").fetchone()
        assert row == ("needs-review",)


def test_review8_and_9_supersede_dedup_and_heading_retry_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    # Item 8: superseding section B with claim equal to active section A marks B superseded by A.
    a = remember_slice(settings, topic="Dedup", heading="Right", claim="Port is 8080.", kind="fact")
    b = remember_slice(settings, topic="Dedup", heading="Wrong", claim="Port is 9999.", kind="fact", mode="append")
    fix = remember_slice(
        settings,
        topic="Dedup",
        heading="Right",
        claim="Port is 8080.",
        supersedes_slice_id=b["slice_id"],
    )
    assert fix["applied"] is True
    assert fix["slice_id"] == a["slice_id"]
    note = read_memory_note(settings, memory_id=a["memory_id"])
    active = [s for s in note["slices"] if s["status"] == "active"]
    assert [s["slice_id"] for s in active] == [a["slice_id"]]
    assert f"superseded_by={a['slice_id']}" in note["content"]

    # Item 9: mode=supersede by heading is idempotent on exact retry (does not create #port-3).
    p1 = remember_slice(settings, topic="HeadRetry", heading="Port", claim="Port 8000.", kind="fact")
    p2 = remember_slice(
        settings, topic="HeadRetry", heading="Port", claim="Port 9000.", mode="supersede"
    )
    assert p2["slice_id"] != p1["slice_id"]
    p3 = remember_slice(
        settings, topic="HeadRetry", heading="Port", claim="Port 9000.", mode="supersede"
    )
    assert p3["applied"] is True
    assert p3["changed"] is False
    assert p3["slice_id"] == p2["slice_id"]
    hr_note = read_memory_note(settings, memory_id=p1["memory_id"])
    assert len(hr_note["slices"]) == 2


def test_review10_retired_note_conflict_names_note_and_replacement(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    retired_note = settings.memory_root / "Notes" / "OldPolicy.md"
    retired_note.parent.mkdir(parents=True, exist_ok=True)
    retired_note.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-old-policy\n"
        "title: Old Policy\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: superseded\n"
        "superseded_by: mem-new-policy\n"
        "created: 2025-01-01\n"
        "updated: 2025-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2025-01-01\n"
        "---\n\n"
        "# Old Policy\n\n"
        "## Rule\n\n"
        "Legacy rule.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_info:
        remember_slice(
            settings,
            topic="Old Policy",
            heading="Rule",
            claim="New rule.",
            supersedes_slice_id="mem-old-policy#rule",
        )
    msg = str(exc_info.value).casefold()
    assert "note" in msg
    assert "retired" in msg or "superseded" in msg
    assert "mem-new-policy" in str(exc_info.value)


def test_review11_status_warnings_are_bounded_for_many_notes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    notes_dir = settings.memory_root / "Many"
    notes_dir.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        (notes_dir / f"n{i:03d}.md").write_text(
            "---\n"
            "schema_version: 2\n"
            f"memory_id: mem-many-{i:03d}\n"
            f"title: Many {i:03d}\n"
            "type: memory\n"
            "record_type: note\n"
            "domain: work\n"
            "status: typostatus\n"
            "created: 2026-01-01\n"
            "updated: 2026-01-01\n"
            "provenance:\n"
            "  - source: manual\n"
            "    reference: synthetic\n"
            "    verified: 2026-01-01\n"
            "---\n\n"
            f"# Many {i:03d}\n\n"
            "Body.\n",
            encoding="utf-8",
        )
    service = MemoryService(settings)
    sync_res = service.sync()
    assert sync_res.ok is True
    status_warns = [w for w in sync_res.warnings if "status" in w.casefold()]
    assert len(status_warns) == 1
    assert "40" in status_warns[0]
    assert "+37 more" in status_warns[0]

    st = service.status(include_quality=False)
    st_warns = [w for w in st.warnings if "status" in w.casefold()]
    assert len(st_warns) == 1
    assert "40" in st_warns[0]
    assert "+37 more" in st_warns[0]


def test_review12_exact_id_search_is_partial_when_artifact_db_deleted_after_sync(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    remember_slice(
        settings,
        topic="Exact Target",
        heading="Info",
        claim="Exact target note content.",
        kind="fact",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Delete the artifact database after a sync whose generation recorded artifact data.
    settings.artifact_db.unlink()
    fresh = MemoryService(settings)
    resp = fresh.recall("mem-exact-target")
    assert resp.evidence
    assert resp._execution_state.execution == "partial"
    assert "artifact_unavailable" in resp._execution_state.reason_codes


def test_review13_verify_other_sections_preserved_catches_section_loss() -> None:
    before = parse_markdown_slices(
        "mem-x",
        "X",
        "## One\n\nAlpha.\n\n## Two\n\nBeta.\n",
    )
    # Simulate an edit to One that accidentally swallowed Two.
    after_missing = parse_markdown_slices(
        "mem-x",
        "X",
        "## One\n\nAlpha updated.\n",
    )
    with pytest.raises(ValueError, match="integrity"):
        _verify_other_sections_preserved(
            before, after_missing, edited_ids={"mem-x#one"}, added_id=None
        )
    # Simulate an edit to One that mutated Two's body.
    after_changed = parse_markdown_slices(
        "mem-x",
        "X",
        "## One\n\nAlpha updated.\n\n## Two\n\nBeta corrupted.\n",
    )
    with pytest.raises(ValueError, match="integrity"):
        _verify_other_sections_preserved(
            before, after_changed, edited_ids={"mem-x#one"}, added_id=None
        )


# ---------------------------------------------------------------------------
# Round 3 regression tests (all through public functions)
# ---------------------------------------------------------------------------


def test_round3_1_supersede_does_not_reuse_active_section_with_different_heading(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    staging = remember_slice(
        settings, topic="Ports", heading="Staging port", claim="8080", kind="fact"
    )
    prod = remember_slice(
        settings, topic="Ports", heading="Production port", claim="9000", kind="fact", mode="append"
    )
    # Superseding Production port with "8080" must NOT mark Production superseded by Staging.
    updated = remember_slice(
        settings,
        topic="Ports",
        claim="8080",
        supersedes_slice_id=prod["slice_id"],
    )
    assert updated["slice_id"] != staging["slice_id"]
    note = read_memory_note(settings, memory_id=staging["memory_id"])
    active = [s for s in note["slices"] if s["status"] == "active"]
    assert len(active) == 2
    assert {s["heading"] for s in active} == {"Staging port", "Production port"}
    assert f"superseded_by={staging['slice_id']}" not in note["content"]
    # Exact retry stays idempotent.
    retry = remember_slice(
        settings,
        topic="Ports",
        claim="8080",
        supersedes_slice_id=prod["slice_id"],
    )
    assert retry["applied"] is True
    assert retry["changed"] is False
    assert retry["slice_id"] == updated["slice_id"]


def test_round3_2_unclosed_fence_in_list_item_ends_at_dedented_line(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "ListFence.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-list-fence\n"
        "title: List Fence\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# List Fence\n\n"
        "## First\n\n"
        "- Item with unclosed fence:\n"
        "  ```python\n"
        "  x = 1\n\n"
        "## Second\n\n"
        "Second section must remain visible.\n",
        encoding="utf-8",
    )
    note = read_memory_note(settings, memory_id="mem-list-fence")
    assert [s["heading"] for s in note["slices"]] == ["First", "Second"]
    # Editing Second through remember_slice also works cleanly.
    res = remember_slice(
        settings,
        topic="List Fence",
        heading="Third",
        claim="Third section.",
        mode="append",
    )
    assert res["applied"] is True
    after = read_memory_note(settings, memory_id="mem-list-fence")
    assert [s["heading"] for s in after["slices"]] == ["First", "Second", "Third"]


def test_round3_3_old_note_with_legacy_fields_and_v2_mismatch_editable_and_upgrade_enforced(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # 1. Old note with non-ISO date, datetime, scalar aliases/related.
    legacy = settings.memory_root / "Notes" / "LegacyFields.md"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        "---\n"
        "memory_id: mem-legacy-fields\n"
        "title: Legacy Fields\n"
        "created: May 2020\n"
        "updated: 2020-05-01T10:00:00Z\n"
        "aliases: foo\n"
        'related: "[[Other]]"\n'
        "---\n\n"
        "# Legacy Fields\n\n"
        "## Original\n\n"
        "Old text.\n",
        encoding="utf-8",
    )
    res = remember_slice(
        settings,
        topic="Legacy Fields",
        heading="New",
        claim="Appended fact.",
        mode="append",
    )
    assert res["applied"] is True

    # 2. Existing v2 note with pre-existing title/H1 mismatch remains editable.
    v2_mismatch = settings.memory_root / "Notes" / "V2Mismatch.md"
    v2_mismatch.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-v2-mismatch\n"
        "title: V2 Mismatch\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Different Heading\n\n"
        "## Fact\n\n"
        "Body.\n",
        encoding="utf-8",
    )
    res_v2 = remember_slice(
        settings,
        topic="V2 Mismatch",
        heading="More",
        claim="Another fact.",
        mode="append",
    )
    assert res_v2["applied"] is True

    # 3. Adding only `schema_version: 2` to an old note without other v2 fields is refused.
    legacy_raw = legacy.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/LegacyFields.md",
            markdown=legacy_raw.replace("---\n", "---\nschema_version: 2\n", 1),
        )


def test_round3_4_title_beats_alias_and_alias_ignores_retired_notes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    notes_dir = settings.memory_root / "Notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    # Note A has alias "Gateway", Note B has title "Gateway".
    (notes_dir / "Proxy.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-proxy\ntitle: Proxy\n"
        "aliases:\n  - Gateway\ntype: memory\nrecord_type: note\ndomain: work\n"
        "status: active\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Proxy\n\n## Info\n\nProxy info.\n",
        encoding="utf-8",
    )
    (notes_dir / "Gateway.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-gateway\ntitle: Gateway\n"
        "type: memory\nrecord_type: note\ndomain: work\n"
        "status: active\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Gateway\n\n## Info\n\nGateway info.\n",
        encoding="utf-8",
    )
    res = remember_slice(settings, topic="Gateway", heading="Port", claim="Port 443.", mode="append")
    assert res["path"] == "Notes/Gateway.md"
    assert res["memory_id"] == "mem-gateway"

    # Alias on a retired note must NOT be matched; only the single active note with the alias matches.
    (notes_dir / "OldNet.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-old-net\ntitle: Old Net\n"
        "aliases:\n  - Mesh\ntype: memory\nrecord_type: note\ndomain: work\n"
        "status: superseded\ncreated: 2025-01-01\nupdated: 2025-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2025-01-01\n"
        "---\n\n# Old Net\n\n## Info\n\nOld.\n",
        encoding="utf-8",
    )
    (notes_dir / "NewNet.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-new-net\ntitle: New Net\n"
        "aliases:\n  - Mesh\ntype: memory\nrecord_type: note\ndomain: work\n"
        "status: active\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# New Net\n\n## Info\n\nNew.\n",
        encoding="utf-8",
    )
    res_alias = remember_slice(settings, topic="Mesh", heading="Mode", claim="mTLS.", mode="append")
    assert res_alias["path"] == "Notes/NewNet.md"
    assert res_alias["memory_id"] == "mem-new-net"

    # Also verify with an index built.
    assert MemoryService(settings).sync().ok
    res_idx = remember_slice(settings, topic="Gateway", heading="TLS", claim="TLS 1.3.", mode="append")
    assert res_idx["path"] == "Notes/Gateway.md"
    res_alias_idx = remember_slice(settings, topic="Mesh", heading="Port", claim="8443.", mode="append")
    assert res_alias_idx["path"] == "Notes/NewNet.md"


def test_round3_5_save_rename_title_save_again_finds_hashed_note(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = remember_slice(settings, topic="C++", heading="Standard", claim="Use C++20.", kind="fact")
    note_path = settings.memory_root / first["path"]
    renamed = note_path.read_text(encoding="utf-8").replace("title: C++", "title: Cpp").replace("# C++", "# Cpp")
    note_path.write_text(renamed, encoding="utf-8")

    second = remember_slice(
        settings, topic="C++", heading="Compiler", claim="Use clang 18.", mode="append"
    )
    assert second["path"] == first["path"]
    assert second["memory_id"] == first["memory_id"]


def test_round3_6_last_section_unclosed_fence_refused_with_clear_error_or_safe_insert(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    broken = settings.memory_root / "Notes" / "TailFence.md"
    broken.parent.mkdir(parents=True, exist_ok=True)
    original = (
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-tail-fence\n"
        "title: Tail Fence\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# Tail Fence\n\n"
        "## Good\n\n"
        "Good fact.\n\n"
        "## Broken Tail\n\n"
        "```python\n"
        "unclosed = True\n"
    )
    broken.write_text(original, encoding="utf-8")
    # Append must not fail with opaque "Could not place slice" RuntimeError.
    with pytest.raises(ValueError) as exc_info:
        remember_slice(
            settings, topic="Tail Fence", heading="Extra", claim="New fact.", mode="append"
        )
    msg = str(exc_info.value)
    assert "Broken Tail" in msg or "mem-tail-fence#broken-tail" in msg
    assert "```" in msg
    assert broken.read_text(encoding="utf-8") == original

    # Supersede of Good also refuses cleanly with ValueError naming section and fence.
    with pytest.raises(ValueError) as exc_info2:
        remember_slice(
            settings,
            topic="Tail Fence",
            heading="Good",
            claim="Updated good fact.",
            supersedes_slice_id="mem-tail-fence#good",
        )
    msg2 = str(exc_info2.value)
    assert "Broken Tail" in msg2 or "mem-tail-fence#broken-tail" in msg2
    assert "```" in msg2
    assert broken.read_text(encoding="utf-8") == original


def test_round3_7_integrity_check_exercised_through_remember_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_memory_mcp.slices as slices_mod

    settings = _settings(tmp_path)
    first = remember_slice(settings, topic="Guard", heading="One", claim="Alpha.", kind="fact")
    remember_slice(settings, topic="Guard", heading="Two", claim="Beta.", kind="fact", mode="append")
    note_path = settings.memory_root / first["path"]
    before_text = note_path.read_text(encoding="utf-8")
    read_one = read_memory_note(settings, memory_id=first["memory_id"], slice_id=first["slice_id"])

    # Bypass _sanitize_claim so an unclosed fence reaches compose() and swallows ## Two.
    # Only _verify_other_sections_preserved catches that ## Two disappeared!
    monkeypatch.setattr(slices_mod, "_sanitize_claim", lambda claim: claim.strip())
    with pytest.raises(ValueError, match="integrity"):
        remember_slice(
            settings,
            topic="Guard",
            slice_id=first["slice_id"],
            claim="```python\nswallow()",
            mode="replace",
            expected_sha256=read_one["slice_sha256"],
        )
    assert note_path.read_text(encoding="utf-8") == before_text


# ---------------------------------------------------------------------------
# Round 4 regression tests (all through public functions)
# ---------------------------------------------------------------------------


def test_round4_1_list_fence_with_col0_code_and_linear_time_for_20k_open_list_fences(
    tmp_path: Path,
) -> None:
    import time

    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "ListCol0.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\n"
        "schema_version: 2\n"
        "memory_id: mem-list-col0\n"
        "title: List Col0\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-01-01\n"
        "updated: 2026-01-01\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: synthetic\n"
        "    verified: 2026-01-01\n"
        "---\n\n"
        "# List Col0\n\n"
        "## First\n\n"
        "- Run:\n"
        "  ```sh\n"
        "cd /x\n"
        "  ```\n\n"
        "## Second\n\n"
        "Still visible.\n",
        encoding="utf-8",
    )
    note = read_memory_note(settings, memory_id="mem-list-col0")
    assert [s["heading"] for s in note["slices"]] == ["First", "Second"]

    # Linear time on 20,000 list items with open fences.
    huge_path = settings.memory_root / "Notes" / "HugeList.md"
    huge_body = "".join("- item\n  ```sh\n" for _ in range(20_000)) + "\n## Tail\n\nDone.\n"
    huge_path.write_text(
        "---\nschema_version: 2\nmemory_id: mem-huge-list\ntitle: Huge List\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Huge List\n\n## Start\n\n" + huge_body,
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    huge_note = read_memory_note(settings, memory_id="mem-huge-list")
    elapsed = time.perf_counter() - t0
    assert [s["heading"] for s in huge_note["slices"]] == ["Start", "Tail"]
    assert elapsed < 3.0, f"Parsing 20,000 open list fences took too long: {elapsed:.2f}s"


def test_round4_2_append_allows_indented_code_and_open_list_fence_in_last_section(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # (a) Last section starts with a 4-space indented closed code block containing ```.
    indented = settings.memory_root / "Notes" / "IndentedTail.md"
    indented.parent.mkdir(parents=True, exist_ok=True)
    indented.write_text(
        "---\nschema_version: 2\nmemory_id: mem-indented-tail\ntitle: Indented Tail\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Indented Tail\n\n## Example\n\n"
        "    ```sh\n"
        "    echo hi\n"
        "    ```\n",
        encoding="utf-8",
    )
    res_a = remember_slice(
        settings, topic="Indented Tail", heading="Next", claim="After indented.", mode="append"
    )
    assert res_a["applied"] is True
    note_a = read_memory_note(settings, memory_id="mem-indented-tail")
    assert [s["heading"] for s in note_a["slices"]] == ["Example", "Next"]

    # (b) Last section ends with an open list fence that a new top-level ## heading closes.
    list_tail = settings.memory_root / "Notes" / "ListTail.md"
    list_tail.write_text(
        "---\nschema_version: 2\nmemory_id: mem-list-tail\ntitle: List Tail\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# List Tail\n\n## Steps\n\n"
        "- Step one:\n"
        "  ```sh\n"
        "  echo hi\n",
        encoding="utf-8",
    )
    res_b = remember_slice(
        settings, topic="List Tail", heading="Summary", claim="Works.", mode="append"
    )
    assert res_b["applied"] is True
    note_b = read_memory_note(settings, memory_id="mem-list-tail")
    assert [s["heading"] for s in note_b["slices"]] == ["Steps", "Summary"]


def test_round4_3_duplicate_title_prefers_active_then_own_topic_id_after_sync(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    notes = settings.memory_root / "Notes"
    notes.mkdir(parents=True, exist_ok=True)

    # Case 1: Two notes share title "Meeting"; one is retired, one is active.
    (notes / "MeetingOld.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-meeting-old\ntitle: Meeting\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: superseded\n"
        "created: 2025-01-01\nupdated: 2025-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2025-01-01\n"
        "---\n\n# Meeting\n\n## Notes\n\nOld.\n",
        encoding="utf-8",
    )
    (notes / "MeetingActive.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-meeting-active\ntitle: Meeting\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Meeting\n\n## Notes\n\nCurrent.\n",
        encoding="utf-8",
    )
    # Case 2: Two active notes share title "Standup"; one has topic's own ID mem-standup.
    (notes / "StandupCopy.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-standup-other\ntitle: Standup\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Standup\n\n## Notes\n\nOther.\n",
        encoding="utf-8",
    )
    (notes / "StandupMain.md").write_text(
        "---\nschema_version: 2\nmemory_id: mem-standup\ntitle: Standup\n"
        "type: memory\nrecord_type: note\ndomain: work\nstatus: active\n"
        "created: 2026-01-01\nupdated: 2026-01-01\n"
        "provenance:\n  - source: manual\n    reference: synthetic\n    verified: 2026-01-01\n"
        "---\n\n# Standup\n\n## Notes\n\nMain.\n",
        encoding="utf-8",
    )
    assert MemoryService(settings).sync().ok

    res_active = remember_slice(
        settings, topic="Meeting", heading="Action", claim="Send summary.", mode="append"
    )
    assert res_active["path"] == "Notes/MeetingActive.md"
    assert res_active["memory_id"] == "mem-meeting-active"

    res_own_id = remember_slice(
        settings, topic="Standup", heading="Action", claim="Check CI.", mode="append"
    )
    assert res_own_id["path"] == "Notes/StandupMain.md"
    assert res_own_id["memory_id"] == "mem-standup"


def test_round4_4_repair_broken_yaml_and_add_tags_frontmatter_to_plain_note(
    tmp_path: Path,
) -> None:
    import hashlib

    settings = _settings(tmp_path)
    notes = settings.memory_root / "Notes"
    notes.mkdir(parents=True, exist_ok=True)

    # 1. Broken YAML repaired to minimal valid v1/legacy frontmatter.
    broken = notes / "BrokenYaml.md"
    broken.write_text("---\ntitle: [unterminated\n---\n\n# Broken Yaml\n\nBody.\n", encoding="utf-8")
    broken_sha = hashlib.sha256(broken.read_bytes()).hexdigest()
    res1 = upsert_memory(
        settings.memory_root,
        relative_path="Notes/BrokenYaml.md",
        markdown="---\ntitle: Broken Yaml\ntags:\n  - fixed\n---\n\n# Broken Yaml\n\nBody.\n",
        expected_sha256=broken_sha,
    )
    assert res1["changed"] is True

    # 2. Plain note without frontmatter given `tags` frontmatter.
    plain = notes / "PlainNote.md"
    plain.write_text("# Plain Note\n\nJust text.\n", encoding="utf-8")
    plain_sha = hashlib.sha256(plain.read_bytes()).hexdigest()
    res2 = upsert_memory(
        settings.memory_root,
        relative_path="Notes/PlainNote.md",
        markdown="---\ntags:\n  - notes\n---\n\n# Plain Note\n\nJust text.\n",
        expected_sha256=plain_sha,
    )
    assert res2["changed"] is True

    # 3. Adding schema_version: 2 without required v2 fields is still refused.
    plain2 = notes / "PlainV2.md"
    plain2.write_text("# Plain V2\n\nJust text.\n", encoding="utf-8")
    plain2_sha = hashlib.sha256(plain2.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="required-field"):
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/PlainV2.md",
            markdown="---\nschema_version: 2\ntags:\n  - notes\n---\n\n# Plain V2\n\nJust text.\n",
            expected_sha256=plain2_sha,
        )
