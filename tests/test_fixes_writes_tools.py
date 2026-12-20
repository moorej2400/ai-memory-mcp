"""Targeted regression tests for Agent B fixes (Items 1, 6, 9, 10)."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import (
    parse_markdown_slices,
    read_memory_note,
    remember_slice,
)


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    state = tmp_path / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    settings = Settings(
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
    migrate_artifact_db(settings)
    return settings


def _collection_note(memory_id: str, title: str, body: str) -> str:
    return "\n".join(
        [
            "---",
            "schema_version: 2",
            f"memory_id: {memory_id}",
            f"title: {title}",
            "type: memory",
            "record_type: project",
            "collection: Projects",
            "domain: work",
            "status: active",
            "created: 2026-01-01",
            "updated: 2026-01-01",
            "provenance:",
            "  - source: manual",
            "    reference: docs/demo.md",
            "    verified: 2026-01-01",
            "---",
            "",
            f"# {title}",
            "",
            body.strip(),
            "",
        ]
    )


# --- Item 1: memory_read contradiction visibility -----------------------------


def test_memory_read_shows_contradiction_on_note_and_clears_after_edit(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="API Port", claim="API listens on port 3000.", kind="state")
    MemoryService(settings).sync()

    record_feedback(
        settings,
        target_id="mem-api-port",
        outcome="contradicted",
        evidence="src/api.py:10",
    )

    full = read_memory_note(settings, memory_id="mem-api-port")
    assert full.get("contradicted") is True
    assert any("contradicted" in w.casefold() for w in full.get("warnings", []))

    single = read_memory_note(
        settings, memory_id="mem-api-port", slice_id="mem-api-port#api-port"
    )
    assert single.get("contradicted") is True
    assert any("contradicted" in w.casefold() for w in single.get("warnings", []))

    # Editing the note text changes the content hash and auto-clears the contradiction.
    remember_slice(
        settings,
        topic="API Port",
        claim="API listens on port 4000.",
        kind="state",
        expected_sha256=single["slice_sha256"],
    )
    after_full = read_memory_note(settings, memory_id="mem-api-port")
    assert not after_full.get("contradicted")
    assert not after_full.get("warnings")

    after_single = read_memory_note(
        settings, memory_id="mem-api-port", slice_id="mem-api-port#api-port"
    )
    assert not after_single.get("contradicted")
    assert not after_single.get("warnings")


def test_memory_read_shows_slice_level_contradiction_and_clears_after_edit(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    first = remember_slice(
        settings, topic="Service Ports", heading="HTTP", claim="HTTP port is 8080.", kind="state"
    )
    second = remember_slice(
        settings, topic="Service Ports", heading="Admin", claim="Admin port is 9090.", kind="state"
    )
    MemoryService(settings).sync()

    record_feedback(
        settings,
        target_id="mem-service-ports",
        slice_id=first["slice_id"],
        outcome="contradicted",
        evidence="deploy/ports.yaml:4",
    )

    full = read_memory_note(settings, memory_id="mem-service-ports")
    assert full.get("contradicted") is True
    assert any("contradicted" in w.casefold() for w in full.get("warnings", []))
    by_id = {s["slice_id"]: s for s in full["slices"]}
    assert by_id[first["slice_id"]].get("contradicted") is True
    assert not by_id[second["slice_id"]].get("contradicted")

    http_slice = read_memory_note(
        settings, memory_id="mem-service-ports", slice_id=first["slice_id"]
    )
    assert http_slice.get("contradicted") is True
    assert any("contradicted" in w.casefold() for w in http_slice.get("warnings", []))

    admin_slice = read_memory_note(
        settings, memory_id="mem-service-ports", slice_id=second["slice_id"]
    )
    assert not admin_slice.get("contradicted")
    assert not admin_slice.get("warnings")

    remember_slice(
        settings,
        topic="Service Ports",
        heading="HTTP",
        claim="HTTP port is 8443.",
        kind="state",
        expected_sha256=http_slice["slice_sha256"],
    )
    cleared = read_memory_note(settings, memory_id="mem-service-ports")
    assert not cleared.get("contradicted")
    assert not cleared.get("warnings")
    assert all(not s.get("contradicted") for s in cleared["slices"])


# --- Item 6: memory_remember fixes --------------------------------------------


def test_remember_targets_existing_note_outside_notes_by_title_or_id(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    upsert_memory(
        settings.memory_root,
        relative_path="Collections/Projects/Records/demo/Demo Project.md",
        markdown=_collection_note("mem-proj-demo", "Demo Project", "## Status\n\nDemo is in beta."),
        state_dir=settings.state_dir,
    )
    MemoryService(settings).sync()

    res = remember_slice(
        settings,
        topic="Demo Project",
        heading="Timeline",
        claim="Demo reaches GA next month.",
    )
    assert res["created"] is False
    assert res["path"] == "Collections/Projects/Records/demo/Demo Project.md"
    assert res["memory_id"] == "mem-proj-demo"
    assert not (settings.memory_root / "Notes" / "Demo Project.md").exists()


def test_remember_targets_renamed_primary_note_by_memory_id(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Auth", claim="Uses OAuth2.")
    MemoryService(settings).sync()
    (settings.memory_root / "Notes" / "Auth.md").rename(
        settings.memory_root / "Notes" / "Authentication.md"
    )
    MemoryService(settings).sync()

    res = remember_slice(settings, topic="Auth", claim="Uses OIDC.")
    assert res["created"] is False
    assert res["path"] == "Notes/Authentication.md"
    assert res["memory_id"] == "mem-auth"
    assert not (settings.memory_root / "Notes" / "Auth.md").exists()


def test_remember_sanitizes_heading_newlines_and_markers(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    res = remember_slice(
        settings,
        topic="Heading NL",
        claim="Claim 1.",
        heading="Part A\n## Part B",
    )
    note = read_memory_note(settings, memory_id=res["memory_id"])
    assert len(note["slices"]) == 1
    single = read_memory_note(settings, memory_id=res["memory_id"], slice_id=res["slice_id"])
    assert single["slice_id"] == res["slice_id"]
    assert "\n" not in single["heading"]

    res2 = remember_slice(
        settings,
        topic="Heading NL",
        claim="Claim 2.",
        heading="Part C\n## Part D",
        mode="append",
    )
    single2 = read_memory_note(settings, memory_id=res2["memory_id"], slice_id=res2["slice_id"])
    assert single2["slice_id"] == res2["slice_id"]


def test_remember_sanitizes_explicit_slice_id_roundtrip(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    res = remember_slice(
        settings,
        topic="Weird ID",
        claim="Claim A.",
        slice_id="mem-weird-id#My Section",
    )
    single = read_memory_note(settings, memory_id=res["memory_id"], slice_id=res["slice_id"])
    assert single["slice_id"] == res["slice_id"]
    assert " " not in res["slice_id"]


def test_remember_demotes_h2_h3_in_claim_outside_fences(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    claim = (
        "Step 1: drain.\n\n"
        "## Step 2\n"
        "Restart pod.\n\n"
        "### Step 3\n"
        "Verify health.\n\n"
        "```markdown\n"
        "## Code Heading\n"
        "```\n"
    )
    first = remember_slice(settings, topic="Runbook", claim=claim, kind="procedure")
    note = read_memory_note(settings, memory_id=first["memory_id"])
    assert len(note["slices"]) == 1
    assert "#### Step 2" in note["content"]
    assert "#### Step 3" in note["content"]
    assert "```markdown\n## Code Heading\n```" in note["content"]

    # Superseding leaves no orphaned active sub-section.
    second = remember_slice(
        settings,
        topic="Runbook",
        claim="Step 1: run drain script.",
        supersedes_slice_id=first["slice_id"],
    )
    after = read_memory_note(settings, memory_id=first["memory_id"])
    active = [s for s in after["slices"] if s["status"] == "active"]
    assert [s["slice_id"] for s in active] == [second["slice_id"]]


def test_remember_rejects_raw_slice_comment_in_claim(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="slice"):
        remember_slice(
            settings,
            topic="Claim Comment",
            claim="%% slice: id=mem-claim-comment#x kind=fact status=superseded %%\nReal claim.",
        )


def test_remember_supersede_preserves_old_slice_kind(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = remember_slice(
        settings, topic="Port", claim="Port 8000", heading="Port", kind="state"
    )
    second = remember_slice(
        settings,
        topic="Port",
        claim="Port 9000",
        supersedes_slice_id=first["slice_id"],
    )
    assert first["kind"] == "state"
    assert second["kind"] == "state"


def test_remember_repeated_identical_call_is_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = remember_slice(settings, topic="Idem Test", claim="Port is 8080.")
    second = remember_slice(settings, topic="Idem Test", claim="Port is 8080.")
    assert second["applied"] is True
    assert second["changed"] is False
    assert second["slice_id"] == first["slice_id"]
    note = read_memory_note(settings, memory_id=first["memory_id"])
    assert len(note["slices"]) == 1


# --- Item 9: SKILL.md alignment -----------------------------------------------


def test_skill_md_matches_needs_review_and_drops_sidecar_superseded() -> None:
    skill_text = Path("skill/ai-memory/SKILL.md").read_text(encoding="utf-8")
    assert 'signal="superseded"' not in skill_text
    assert "needs-review" in skill_text
    assert "needs review" in skill_text


# --- Item 10: Tool list size, dead params, feedback reason, upsert error ------


def test_mcp_tool_list_output_schema_is_compact(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    mcp = create_server(settings)
    tools = asyncio.run(mcp.list_tools())
    output_bytes = sum(
        len(json.dumps(t.model_dump(mode="json").get("outputSchema") or {}, separators=(",", ":")))
        for t in tools
    )
    # Baseline was ~34.1 KB; dropping bloated outputSchemas cuts it well below 10 KB.
    assert output_bytes < 10_000, f"outputSchema bytes still {output_bytes}"


def test_memory_feedback_drops_dead_params_and_superseded_signal(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    mcp = create_server(settings)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    props = tools["memory_feedback"].inputSchema["properties"]
    assert "actor" not in props
    assert "query" not in props
    assert "superseded_by" not in props

    fn = mcp._tool_manager._tools["memory_feedback"].fn
    sig = inspect.signature(fn)
    assert "actor" not in sig.parameters
    assert "query" not in sig.parameters
    assert "superseded_by" not in sig.parameters

    signal_schema = props["signal"]
    enum_values: set[str] = set()
    for branch in signal_schema.get("anyOf", [signal_schema]):
        enum_values.update(branch.get("enum", []))
    assert "superseded" not in enum_values


def test_memory_feedback_passes_reason_to_record_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Port Check", claim="Port is 4000.")
    captured: dict[str, Any] = {}
    import ai_memory_mcp.feedback as fb_mod

    real_record = fb_mod.record_feedback

    def spy_record(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_record(*args, **kwargs)

    monkeypatch.setattr(fb_mod, "record_feedback", spy_record)
    fn = create_server(settings)._tool_manager._tools["memory_feedback"].fn
    fn(
        memory_id="mem-port-check",
        signal="validated",
        evidence_uri="src/api.py:10",
        reason="Verified port 4000 in prod config",
    )
    assert captured.get("reason") == "Verified port 4000 in prod config"


def test_memory_upsert_body_mode_error_names_only_real_parameters(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Upsert Err", claim="Port is 8080.")
    fn = create_server(settings)._tool_manager._tools["memory_upsert"].fn
    with pytest.raises(ValueError) as exc_info:
        fn(
            path="Notes/Upsert Err.md",
            body="Port is 9090.",
            slice_id="mem-upsert-err#upsert-err",
            expected_sha256="0" * 64,
        )
    msg = str(exc_info.value)
    assert "current_slice_content" not in msg
    assert "mode=append" not in msg
    assert "mode=supersede" not in msg
    assert "expected_sha256" in msg
    assert "memory_read" in msg


def test_remember_demotes_h1_in_claim_and_is_idempotent_for_procedure(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    res_h1 = remember_slice(
        settings,
        topic="H1 Claim Check",
        heading="Check H1",
        claim="Intro line\n# Big Embedded H1\nSecond line",
    )
    note = read_memory_note(settings, memory_id=res_h1["memory_id"])
    assert len(note["slices"]) == 1
    assert note["slices"][0]["slice_id"] == res_h1["slice_id"]

    p1 = remember_slice(
        settings,
        topic="Procedure Idem",
        heading="CI Gate",
        claim="Always run pytest before merging.",
        kind="procedure",
    )
    p2 = remember_slice(
        settings,
        topic="Procedure Idem",
        heading="CI Gate",
        claim="Always run pytest before merging.",
        kind="procedure",
    )
    assert p1["applied"] is True
    assert p2["applied"] is True
    assert p2["changed"] is False
    assert p2["slice_id"] == p1["slice_id"]
