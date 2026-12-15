from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.feedback import (
    compute_feedback_adjustment,
    load_feedback_rollups,
    record_feedback,
)
from ai_memory_mcp.graph_builder import build_memory_graph
from ai_memory_mcp.index import SCHEMA_VERSION, build_index, current_index_path
from ai_memory_mcp.models import ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine
from ai_memory_mcp.server import create_server
from ai_memory_mcp.slices import (
    SliceNotFoundError,
    parse_markdown_slices,
    read_memory_note,
    remember_slice,
)


def _settings(
    tmp_path: Path,
    *,
    retrieval_sources: tuple[MemorySource, ...] = (),
    feedback_ranking_enabled: bool = False,
) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        retrieval_sources=retrieval_sources,
        feedback_ranking_enabled=feedback_ranking_enabled,
    )


def _write_note(
    vault: Path,
    relative_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    status: str = "active",
    related: list[str] | None = None,
    bom: bool = False,
) -> Path:
    path = vault / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "domain: work",
        f"status: {status}",
        "created: 2026-01-01",
        "updated: 2026-01-02",
        "provenance:",
        "  - source: manual",
        "    reference: test-fixture",
        "    verified: 2026-01-02",
    ]
    if related:
        lines.append("related:")
        lines.extend(f"  - {item}" for item in related)
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    content = "\n".join(lines)
    encoding = "utf-8-sig" if bom else "utf-8"
    path.write_text(content, encoding=encoding)
    return path


def test_schema_v13_short_slices_stay_separate_strip_comments_and_filter_superseded(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Alpha Service.md",
        memory_id="mem-alpha-svc",
        title="Alpha Service",
        body=(
            "## Section A\n"
            "%% slice: id=shared-custom-id kind=decision status=active source=docs/a.md %%\n"
            "Cobalt canary threshold is ninety nine percent.\n\n"
            "## Section B\n"
            "%% slice: id=mem-alpha-svc#section-b kind=procedure status=superseded superseded_by=mem-alpha-svc#section-c %%\n"
            "Deprecated amber canary threshold is fifty percent.\n\n"
            "## Section C\n"
            "%% slice: id=mem-alpha-svc#section-c kind=procedure status=active %%\n"
            "Modern emerald canary threshold requires zero error spikes.\n"
        ),
    )
    # Second note reusing the exact same explicit custom slice_id must NOT overwrite note 1.
    _write_note(
        settings.memory_root,
        "Notes/Beta Service.md",
        memory_id="mem-beta-svc",
        title="Beta Service",
        body=(
            "## Section A\n"
            "%% slice: id=shared-custom-id kind=fact status=active %%\n"
            "Beta service runs on port 8081.\n"
        ),
        related=["[[Alpha Service]]"],
    )

    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)
    index_path = current_index_path(settings)
    assert index_path is not None

    with sqlite3.connect(index_path) as conn:
        conn.row_factory = sqlite3.Row
        version = conn.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()["value"]
        assert int(version) == SCHEMA_VERSION == 17

        # Composite PK (memory_id, slice_id) retains BOTH notes with id=shared-custom-id
        shared_rows = conn.execute(
            "SELECT memory_id, slice_id FROM slices WHERE slice_id = 'shared-custom-id' ORDER BY memory_id"
        ).fetchall()
        assert [(r["memory_id"], r["slice_id"]) for r in shared_rows] == [
            ("mem-alpha-svc", "shared-custom-id"),
            ("mem-beta-svc", "shared-custom-id"),
        ]

        # Short sections must NOT be coalesced into "Section A … Section C"
        alpha_chunks = conn.execute(
            "SELECT heading, text, slice_id, slice_kind, slice_status, slice_sha256, line_start, line_end "
            "FROM chunks WHERE memory_id = 'mem-alpha-svc' ORDER BY ordinal"
        ).fetchall()
        assert len(alpha_chunks) == 3
        assert [r["heading"] for r in alpha_chunks] == ["Section A", "Section B", "Section C"]
        assert all("…" not in r["heading"] for r in alpha_chunks)
        assert [r["slice_id"] for r in alpha_chunks] == [
            "shared-custom-id",
            "mem-alpha-svc#section-b",
            "mem-alpha-svc#section-c",
        ]
        assert alpha_chunks[0]["slice_kind"] == "decision"
        assert alpha_chunks[1]["slice_status"] == "superseded"
        assert all(len(r["slice_sha256"]) == 64 for r in alpha_chunks)
        assert all(r["line_start"] >= 1 and r["line_end"] >= r["line_start"] for r in alpha_chunks)

        # %% slice: ... %% comments MUST be stripped from chunks AND chunks_fts
        for r in alpha_chunks:
            assert "%% slice:" not in r["text"]
            assert "shared-custom-id" not in r["text"]
        fts_leak = conn.execute(
            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH '\"shared-custom-id\"'"
        ).fetchone()[0]
        assert fts_leak == 0

    engine = RetrievalEngine(settings)
    active_scope = ScopeFilter(status="active")

    # Superseded slice MUST be excluded from lexical, semantic, and graph recall when status='active'
    lex = engine._lexical("Deprecated amber canary threshold fifty percent", active_scope, 10)
    assert all(h.slice_id != "mem-alpha-svc#section-b" for h in lex)

    sem = engine._semantic("Deprecated amber canary threshold fifty percent", active_scope, 10)
    assert all(h.slice_id != "mem-alpha-svc#section-b" for h in sem)

    seed = SearchHit(
        memory_id="mem-beta-svc",
        source_id="core",
        path="core/Notes/Beta Service.md",
        title="Beta Service",
        heading="Section A",
        text="Beta service",
        score=0.9,
        ranks={"lexical": 1},
    )
    grp = engine._graph("Deprecated amber canary threshold fifty percent", active_scope, [seed], 10)
    assert all(h.slice_id != "mem-alpha-svc#section-b" for h in grp)

    # Full active search also excludes superseded slice (and does not leak it via _expand_context)
    packet = engine.search("canary threshold cobalt emerald amber", limit=10)
    for hit in packet.results:
        assert hit.slice_id != "mem-alpha-svc#section-b"
        assert "Deprecated amber canary threshold" not in hit.text
        assert "%% slice:" not in hit.text


def test_expand_context_does_not_duplicate_adjacent_hits(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Adjacent Slices.md",
        memory_id="mem-adjacent",
        title="Adjacent Slices",
        body=(
            "## Shard One\n"
            "Unique marker QUARTZ_ONE for cobalt pipeline verification.\n\n"
            "## Shard Two\n"
            "Unique marker QUARTZ_TWO for cobalt pipeline verification.\n\n"
            "## Shard Three\n"
            "Unique marker QUARTZ_THREE for cobalt pipeline verification.\n"
        ),
    )
    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)
    engine = RetrievalEngine(settings)

    packet = engine.search("cobalt pipeline verification shard", limit=5)
    adj_hits = [h for h in packet.results if h.memory_id == "mem-adjacent"]
    assert len(adj_hits) == 3

    combined_texts = [h.text for h in adj_hits]
    assert sum("QUARTZ_ONE" in t for t in combined_texts) == 1
    assert sum("QUARTZ_TWO" in t for t in combined_texts) == 1
    assert sum("QUARTZ_THREE" in t for t in combined_texts) == 1


def test_slice_level_feedback_custom_ids_duplicate_headings_and_isolated_edit_autoclear(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, feedback_ranking_enabled=True)
    _write_note(
        settings.memory_root,
        "Notes/Multi Slice.md",
        memory_id="mem-multi",
        title="Multi Slice",
        body=(
            "## Notes\n"
            "First notes slice with cobalt gateway retry timeout rule.\n\n"
            "## Notes\n"
            "Second notes slice with cobalt gateway retry timeout rule.\n\n"
            "## Custom Section\n"
            "%% slice: id=custom-alpha-slice kind=fact status=active %%\n"
            "Custom slice with cobalt gateway retry timeout rule.\n"
        ),
    )
    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)

    # Record contradiction on #notes-2 ONLY, and validation on custom-alpha-slice ONLY
    r_contra = record_feedback(
        settings,
        target_id="mem-multi",
        slice_id="mem-multi#notes-2",
        outcome="contradicted",
        evidence="src/gateway/retry.py:12",
    )
    assert r_contra.status == "contradicted"
    assert r_contra.last_contradicted_hash is not None

    r_val = record_feedback(
        settings,
        target_id="mem-multi",
        slice_id="custom-alpha-slice",
        outcome="validated",
        evidence="src/gateway/retry.py:45",
    )
    assert r_val.status == "confirmed"

    engine = RetrievalEngine(settings)
    packet = engine.search("cobalt gateway retry timeout rule", limit=5)
    by_slice = {h.slice_id: h for h in packet.results if h.memory_id == "mem-multi"}
    assert set(by_slice) == {"mem-multi#notes", "mem-multi#notes-2", "custom-alpha-slice"}

    # #notes (first duplicate heading) must NOT inherit #notes-2's contradiction
    assert by_slice["mem-multi#notes"].signals.get("feedback_delta", 0.0) == 0.0
    assert by_slice["mem-multi#notes-2"].signals.get("feedback_delta", 0.0) < 0.0
    assert by_slice["custom-alpha-slice"].signals.get("feedback_delta", 0.0) > 0.0

    # Edit slice #notes (a DIFFERENT slice) and re-index -> #notes-2 MUST stay contradicted!
    _write_note(
        settings.memory_root,
        "Notes/Multi Slice.md",
        memory_id="mem-multi",
        title="Multi Slice",
        body=(
            "## Notes\n"
            "First notes slice edited cleanly with cobalt gateway retry timeout rule.\n\n"
            "## Notes\n"
            "Second notes slice with cobalt gateway retry timeout rule.\n\n"
            "## Custom Section\n"
            "%% slice: id=custom-alpha-slice kind=fact status=active %%\n"
            "Custom slice with cobalt gateway retry timeout rule.\n"
        ),
    )
    build_index(settings, force=True)
    packet_after_other_edit = RetrievalEngine(settings).search(
        "cobalt gateway retry timeout rule", limit=5
    )
    by_slice_2 = {
        h.slice_id: h for h in packet_after_other_edit.results if h.memory_id == "mem-multi"
    }
    assert by_slice_2["mem-multi#notes-2"].signals.get("feedback_delta", 0.0) < 0.0

    # Now edit #notes-2 itself -> its contradiction auto-clears!
    _write_note(
        settings.memory_root,
        "Notes/Multi Slice.md",
        memory_id="mem-multi",
        title="Multi Slice",
        body=(
            "## Notes\n"
            "First notes slice edited cleanly with cobalt gateway retry timeout rule.\n\n"
            "## Notes\n"
            "Second notes slice FIXED with cobalt gateway retry timeout rule.\n\n"
            "## Custom Section\n"
            "%% slice: id=custom-alpha-slice kind=fact status=active %%\n"
            "Custom slice with cobalt gateway retry timeout rule.\n"
        ),
    )
    build_index(settings, force=True)
    packet_after_target_edit = RetrievalEngine(settings).search(
        "cobalt gateway retry timeout rule", limit=5
    )
    by_slice_3 = {
        h.slice_id: h
        for h in packet_after_target_edit.results
        if h.memory_id == "mem-multi"
    }
    assert by_slice_3["mem-multi#notes-2"].signals.get("feedback_delta", 0.0) >= 0.0


def test_feedback_superseded_redirects_to_active_successor(tmp_path: Path) -> None:
    settings = _settings(tmp_path, feedback_ranking_enabled=True)
    _write_note(
        settings.memory_root,
        "Notes/Old Guidance.md",
        memory_id="mem-old-guide",
        title="Old Guidance",
        body="Summary of legacy guidance.\n\n## Policy\nLegacy velvet token expiry is 12 hours.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/New Guidance.md",
        memory_id="mem-new-guide",
        title="New Guidance",
        body="Summary of modern guidance.\n\n## Policy\nModern session lifecycle uses rotating short-lived credentials.\n",
    )
    build_index(settings, force=True)
    build_memory_graph(settings, settings.state_dir)

    # Mark superseded via memory_feedback ONLY (no frontmatter edit or sync needed!)
    rollup = record_feedback(
        settings,
        target_id="mem-old-guide",
        outcome="superseded",
        superseded_by="mem-new-guide",
        evidence="docs/changelog.md:3",
    )
    assert rollup.status == "superseded"

    packet = RetrievalEngine(settings).search("Legacy velvet token expiry 12 hours", limit=5)
    assert packet.results
    assert packet.results[0].memory_id == "mem-new-guide"
    assert "redirected from superseded note" in packet.results[0].reasons
    assert all(h.memory_id != "mem-old-guide" for h in packet.results)


def test_read_memory_note_security_bom_leading_hash_and_slice_not_found(
    tmp_path: Path,
) -> None:
    extra_root = tmp_path / "extra-source"
    extra_root.mkdir()
    settings = _settings(
        tmp_path,
        retrieval_sources=(MemorySource(source_id="docs-src", root=extra_root),),
    )
    # Create restricted/hidden/outside files that must NEVER be readable.
    (settings.memory_root / "Restricted").mkdir(parents=True)
    (settings.memory_root / "Restricted" / "Secret.md").write_text("SECRET", encoding="utf-8")
    (settings.memory_root / ".env").write_text("TOKEN=secret", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\nSecret\n", encoding="utf-8")
    (extra_root / "Restricted").mkdir(parents=True)
    (extra_root / "Restricted" / "Hidden.md").write_text("NOPE", encoding="utf-8")

    # Symlink escape inside vault
    symlink_path = settings.memory_root / "Notes" / "Escape.md"
    symlink_path.parent.mkdir(parents=True, exist_ok=True)
    symlink_path.symlink_to(outside)

    for bad_path in (
        "Restricted/Secret.md",
        ".env",
        "../outside.md",
        "Notes/Escape.md",
        "Notes/.md",
        "docs-src/Restricted/Hidden.md",
        "docs-src/../outside.md",
    ):
        with pytest.raises(ValueError):
            read_memory_note(settings, path=bad_path)

    # Write UTF-8 BOM note and index it
    bom_note = _write_note(
        settings.memory_root,
        "Notes/Bom Note.md",
        memory_id="mem-bom-note",
        title="Bom Note",
        body="## Cache Rule\nUse 60 second TTL.\n",
        bom=True,
    )
    build_index(settings, force=True)

    full = read_memory_note(settings, path="Notes/Bom Note.md")
    expected_sha = hashlib.sha256(
        bom_note.read_text(encoding="utf-8-sig").encode("utf-8")
    ).hexdigest()
    assert full["doc_sha256"] == expected_sha
    assert not full["content"].startswith("\ufeff")

    # Leading '#' on slice_id must match
    sliced = read_memory_note(settings, memory_id="mem-bom-note", slice_id="#cache-rule")
    assert sliced["slice_id"] == "mem-bom-note#cache-rule"
    assert "60 second TTL" in sliced["content"]

    # Missing slice raises SliceNotFoundError and memory_read MCP tool preserves it
    with pytest.raises(SliceNotFoundError, match="Slice 'missing-slice' not found"):
        read_memory_note(settings, memory_id="mem-bom-note", slice_id="missing-slice")

    server = create_server(settings)
    read_tool = server._tool_manager._tools["memory_read"].fn
    with pytest.raises(SliceNotFoundError, match="Slice 'missing-slice' not found"):
        read_tool(identity="mem-bom-note", slice_id="missing-slice")
    with pytest.raises(SliceNotFoundError, match="Slice 'missing-slice' not found"):
        read_tool(identity="Notes/Bom Note.md", slice_id="missing-slice")
    with pytest.raises(ValueError):
        read_tool(identity=".env")
    with pytest.raises(ValueError):
        read_tool(identity="Restricted/Secret.md")


def test_remember_slice_fences_duplicates_bom_yaml_kind_and_boundary(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)

    # 1. Vault boundary rejections
    for bad_rel in ("../escape.md", "Restricted/secret.md", "Notes/.md", ".hidden/a.md"):
        with pytest.raises(ValueError):
            remember_slice(
                settings,
                topic="Valid Topic",
                claim="Some claim.",
                relative_path=bad_rel,
            )

    # 2. Punctuation-only topic falls back to safe slug (never Notes/.md)
    punct = remember_slice(settings, topic="???", claim="Fallback topic test.")
    assert punct["created"] is True
    assert punct["path"] == "Notes/section.md"

    # 3. YAML special chars (`: `, quotes, `#`, newlines) and claim starting with `## `
    yaml_res = remember_slice(
        settings,
        topic='Auth: "OAuth2" #Flow',
        claim="## Token Exchange\nUse PKCE for public clients.",
        evidence='docs/auth: "spec" #1',
        kind="decision",
    )
    assert yaml_res["created"] is True
    loaded = read_memory_note(settings, path=yaml_res["path"])
    assert loaded["title"] == 'Auth: "OAuth2" #Flow'

    # 4. Fence-aware, duplicate-heading (#notes-2), blank-line comment, BOM, kind preservation
    _write_note(
        settings.memory_root,
        "Notes/Complex Note.md",
        memory_id="mem-complex",
        title="Complex Note",
        body=(
            "Summary of complex note with fenced examples and duplicate headings.\n\n"
            "## Code Example\n"
            "```markdown\n"
            "## Notes\n"
            "Fake heading inside code fence must never be touched.\n"
            "```\n\n"
            "## Notes\n"
            "\n"
            "%% slice: id=mem-complex#notes kind=decision status=active verified=3 source=docs/spec.md %%\n"
            "First real notes section.\n\n"
            "## Notes\n"
            "%% slice: id=mem-complex#notes-2 kind=procedure status=active source=docs/runbook.md %%\n"
            "Second real notes section.\n"
        ),
        bom=True,
    )

    # Edit #notes-2 without passing `kind` -> preserves kind=procedure and source=docs/runbook.md,
    # leaves fenced ## Notes AND first ## Notes untouched!
    # A replace without the current slice digest is rejected and writes nothing.
    rejected = remember_slice(
        settings,
        topic="Complex Note",
        relative_path="Notes/Complex Note.md",
        slice_id="#notes-2",
        claim="Updated second real notes section.",
    )
    assert rejected["applied"] is False
    assert rejected["current_slice_content"] == "Second real notes section."
    edit_res = remember_slice(
        settings,
        topic="Complex Note",
        relative_path="Notes/Complex Note.md",
        slice_id="#notes-2",
        claim="Updated second real notes section.",
        expected_sha256=rejected["current_slice_sha256"],
    )
    assert edit_res["changed"] is True
    assert edit_res["mode"] == "replace"
    assert edit_res["slice_id"] == "mem-complex#notes-2"
    assert edit_res["kind"] == "procedure"

    after = read_memory_note(settings, path="Notes/Complex Note.md")
    assert "Fake heading inside code fence must never be touched." in after["content"]
    assert "First real notes section." in after["content"]
    assert "Updated second real notes section." in after["content"]
    assert "Second real notes section." not in after["content"]
    s2 = read_memory_note(settings, path="Notes/Complex Note.md", slice_id="#notes-2")
    assert s2["kind"] == "procedure"
    assert "source=docs/runbook.md" in after["content"]

    # Supersede first #notes (which had blank line before comment & kind=decision) ->
    # preserves kind=decision on the superseded slice and does not duplicate its comment!
    sup_res = remember_slice(
        settings,
        topic="Complex Note",
        relative_path="Notes/Complex Note.md",
        heading="Final Decision",
        claim="Replacement policy applies globally.",
        kind="fact",
        supersedes_slice_id="mem-complex#notes",
    )
    assert sup_res["changed"] is True
    raw_after_sup = (settings.memory_root / "Notes/Complex Note.md").read_text(encoding="utf-8")
    parsed_slices = parse_markdown_slices(
        "mem-complex", "Complex Note", raw_after_sup.split("---", 2)[2]
    )
    sup_slice = next(s for s in parsed_slices if s.slice_id == "mem-complex#notes")
    assert sup_slice.status == "superseded"
    assert sup_slice.kind == "decision"
    assert sup_slice.superseded_by == "mem-complex#final-decision"
    assert sup_slice.verified_count == 3
    assert raw_after_sup.count("id=mem-complex#notes ") == 1

    # 5. Overview-only note: one claim never replaces the whole note body.
    _write_note(
        settings.memory_root,
        "Notes/Overview Only.md",
        memory_id="mem-overview-only",
        title="Overview Only",
        body="Original overview body.",
    )
    ov_res = remember_slice(
        settings,
        topic="Overview Only",
        relative_path="Notes/Overview Only.md",
        slice_id="#overview",
        claim="Replaced overview body cleanly.",
    )
    assert ov_res["changed"] is True
    assert ov_res["mode"] == "append"
    ov_after = read_memory_note(settings, path="Notes/Overview Only.md")
    assert "Replaced overview body cleanly." in ov_after["content"]
    assert "Original overview body." in ov_after["content"]


def test_memory_upsert_cas_and_memory_remember_slice_id_mcp(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    server = create_server(settings)
    upsert_tool = server._tool_manager._tools["memory_upsert"].fn
    remember_tool = server._tool_manager._tools["memory_remember"].fn

    # Create via structured mode
    created = upsert_tool(
        path="Notes/Service Limits.md",
        title="Service Limits",
        body="Max payload size is 5 MB.",
    )
    assert created.created is True

    # Updating existing note in structured mode WITHOUT expected_sha256 MUST fail
    with pytest.raises(ValueError, match="expected_sha256 is required"):
        upsert_tool(
            path="Notes/Service Limits.md",
            title="Service Limits",
            body="Max payload size is 10 MB.",
        )

    # Updating WITH expected_sha256 succeeds
    updated = upsert_tool(
        path="Notes/Service Limits.md",
        title="Service Limits",
        body="Max payload size is 10 MB.",
        expected_sha256=created.sha256,
    )
    assert updated.changed is True

    # memory_remember exposes slice_id parameter
    rem = remember_tool(
        topic="Service Limits",
        claim="Rate limit is 100 RPS.",
        slice_id="mem-service-limits#rate-limit",
        kind="fact",
    )
    assert rem["slice_id"] == "mem-service-limits#rate-limit"


def test_memory_feedback_mcp_evidence_gate_self_citation_rolling_24h_batch_and_sticky_clear(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Auth Service.md",
        memory_id="mem-auth-svc",
        title="Auth Service",
        body="## Token TTL\nAccess tokens expire in 15 minutes.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Billing Service.md",
        memory_id="mem-billing-svc",
        title="Billing Service",
        body="## Retries\nRetry webhook delivery three times.\n",
    )
    build_index(settings, force=True)

    server = create_server(settings)
    fb_tool = server._tool_manager._tools["memory_feedback"].fn

    # 1. Bare prose reason="looks good" without evidence_uri MUST fail on validated/contradicted/stale
    for sig in ("validated", "confirmed", "contradicted", "stale"):
        with pytest.raises(ValueError, match="external evidence"):
            fb_tool(
                memory_id="mem-auth-svc",
                signal=sig,
                reason="looks good",
            )

    # 2. The MCP tool cannot pin or unpin, even with actor='user'. Only the
    # ai-memory-pin CLI (a user path) can pin.
    for pin_signal in ("pin", "unpin"):
        with pytest.raises(ValueError, match="ai-memory-pin"):
            fb_tool(
                memory_id="mem-auth-svc",
                signal=pin_signal,
                reason="core runbook",
                actor="user",
            )
    with pytest.raises(ValueError, match="actor='user'"):
        record_feedback(settings, target_id="mem-auth-svc", outcome="pin")
    pinned = record_feedback(
        settings, target_id="mem-auth-svc", outcome="pin", actor="user"
    )
    assert pinned.pinned is True
    unpinned = record_feedback(
        settings, target_id="mem-auth-svc", outcome="unpin", actor="user"
    )
    assert unpinned.pinned is False

    # 3. Circular self-citation checks: reject anywhere in string, accept core/auth/service.py:42
    for bad_ev in (
        "per memory://mem-1",
        "See [[Other Note]] for confirmation",
        "confirmed by mem-auth-svc yesterday",
        "MEMORY://mem-99",
    ):
        with pytest.raises(ValueError, match="self-citation"):
            fb_tool(
                memory_id="mem-auth-svc",
                signal="validated",
                reason="checked",
                evidence_uri=bad_ev,
            )

    accepted = fb_tool(
        memory_id="mem-auth-svc",
        signal="validated",
        reason="verified in code",
        evidence_uri="core/auth/service.py:42",
        session_id="sess-a",
    )
    assert accepted["status"] == "confirmed"
    assert accepted["validated_episodes"] == 1

    # 4. Rolling 24-hour dedup across UTC midnight AND across different sessions 1s apart
    t1 = datetime(2026, 4, 10, 23, 59, 59, tzinfo=timezone.utc)
    t2 = datetime(2026, 4, 11, 0, 0, 0, tzinfo=timezone.utc)  # 1s later, different UTC day & session
    t3 = datetime(2026, 4, 12, 12, 0, 0, tzinfo=timezone.utc)  # >24h later, SAME session as t1
    t4 = datetime(2026, 4, 12, 12, 0, 1, tzinfo=timezone.utc)  # >24h later, NEW session

    b1 = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:10",
        session_id="sess-midnight-1",
        now=t1,
    )
    b2 = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:10",
        session_id="sess-midnight-2",
        now=t2,
    )
    b3 = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:10",
        session_id="sess-midnight-1",
        now=t3,
    )
    b4 = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:10",
        session_id="sess-midnight-3",
        now=t4,
    )
    assert b1.validated_episodes == 1
    assert b2.validated_episodes == 1  # collapsed across UTC midnight (1s apart)
    assert b3.validated_episodes == 1  # collapsed by same session_id
    assert b4.validated_episodes == 2  # distinct session AND >= 24h after b1

    # 5. Batching via items=[...]
    batch_res = fb_tool(
        items=[
            {
                "memory_id": "mem-auth-svc",
                "signal": "used",
                "reason": "applied during incident",
            },
            {
                "memory_id": "mem-billing-svc",
                "signal": "stale",
                "reason": "outdated retry count",
                "evidence_uri": "core/billing/webhooks.py:88",
            },
        ]
    )
    assert batch_res["count"] == 2
    assert batch_res["results"][0]["used_episodes"] == 1
    assert batch_res["results"][1]["status"] == "contradicted"

    # 6. Sticky contradicted clears back to confirmed on post-edit validated
    # First: validating the SAME unedited content hash must NOT clear contradicted
    still_contra = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:88",
        session_id="sess-after-1",
        now=t4 + timedelta(days=2),
    )
    assert still_contra.status == "contradicted"

    # Now edit the note and re-index -> content hash changes -> post-edit validated clears status to confirmed!
    _write_note(
        settings.memory_root,
        "Notes/Billing Service.md",
        memory_id="mem-billing-svc",
        title="Billing Service",
        body="## Retries\nRetry webhook delivery five times with exponential backoff.\n",
    )
    build_index(settings, force=True)
    recovered = record_feedback(
        settings,
        target_id="mem-billing-svc",
        outcome="validated",
        evidence="core/billing/webhooks.py:92",
        session_id="sess-after-2",
        now=t4 + timedelta(days=4),
    )
    assert recovered.status == "confirmed"
    delta, reasons = compute_feedback_adjustment(
        recovered,
        relevance_score=0.80,
        current_content_hash=recovered.last_content_hash,
        enabled=True,
    )
    assert delta > 0.0
    assert "contradicted by external evidence" not in reasons
    assert load_feedback_rollups(settings)[("mem-billing-svc", "")].status == "confirmed"
