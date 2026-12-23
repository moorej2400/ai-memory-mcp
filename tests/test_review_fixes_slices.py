"""Regression tests for the slice write contract, slice parsing, and capture."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import build_index, current_index_path
from ai_memory_mcp.server import create_server
from ai_memory_mcp.slices import (
    PREFACE_SLICE_ANCHOR,
    parse_markdown_slices,
    read_memory_note,
    remember_slice,
)
from ai_memory_mcp.text import parse_document


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
    )


def _frontmatter(memory_id: str, title: str) -> str:
    return "\n".join(
        [
            "---",
            "schema_version: 2",
            f"memory_id: {memory_id}",
            f"title: {title}",
            "type: memory",
            "record_type: note",
            "domain: work",
            "status: active",
            "created: 2026-01-01",
            "updated: 2026-01-02",
            "provenance:",
            "  - source: manual",
            "    reference: test-fixture",
            "    verified: 2026-01-02",
            "---",
        ]
    )


def _write(vault: Path, rel: str, memory_id: str, title: str, body: str) -> Path:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"{_frontmatter(memory_id, title)}\n\n# {title}\n\n{body.strip()}\n",
        encoding="utf-8",
    )
    return path


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Finding 1: memory_remember write contract -------------------------------


def test_second_claim_on_same_topic_appends_and_keeps_first(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = remember_slice(settings, topic="Cache Policy", claim="Alpha cache TTL is 300 seconds.")
    assert first["created"] is True
    second = remember_slice(settings, topic="Cache Policy", claim="Beta cache TTL is 60 seconds.")
    assert second["mode"] == "append"
    assert second["applied"] is True
    raw = (settings.memory_root / "Notes/Cache Policy.md").read_text(encoding="utf-8")
    assert "Alpha cache TTL is 300 seconds." in raw
    assert "Beta cache TTL is 60 seconds." in raw
    assert second["slice_id"] != first["slice_id"]


def test_default_mode_depends_on_kind(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Editor", claim="Use four spaces.", kind="preference")
    for kind in ("fact", "decision", "episode", None):
        result = remember_slice(settings, topic="Editor", claim=f"Claim for {kind}.", kind=kind)
        assert result["mode"] == "append", kind
    for kind in ("state", "preference", "procedure"):
        result = remember_slice(settings, topic="Editor", claim=f"Claim for {kind}.", kind=kind)
        # The topic section exists, so the replace default needs a digest.
        assert result["mode"] == "replace", kind
        assert result["applied"] is False, kind


def test_replace_requires_current_slice_sha_and_returns_current_text(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Deploy", claim="Deploy window is Monday.", kind="state")
    path = settings.memory_root / "Notes/Deploy.md"
    before = path.read_text(encoding="utf-8")

    missing = remember_slice(settings, topic="Deploy", claim="Deploy window is Tuesday.", kind="state")
    assert missing["applied"] is False
    assert missing["changed"] is False
    assert missing["mode"] == "replace"
    assert "Deploy window is Monday." in missing["current_slice_content"]
    assert len(missing["current_slice_sha256"]) == 64
    assert path.read_text(encoding="utf-8") == before

    stale = remember_slice(
        settings,
        topic="Deploy",
        claim="Deploy window is Tuesday.",
        kind="state",
        expected_sha256="0" * 64,
    )
    assert stale["applied"] is False
    assert path.read_text(encoding="utf-8") == before

    done = remember_slice(
        settings,
        topic="Deploy",
        claim="Deploy window is Tuesday.",
        kind="state",
        expected_sha256=missing["current_slice_sha256"],
    )
    assert done["applied"] is True
    assert done["mode"] == "replace"
    after = path.read_text(encoding="utf-8")
    assert "Deploy window is Tuesday." in after
    assert "Deploy window is Monday." not in after


def test_replace_archives_old_text_in_non_indexed_history(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Queue", claim="Queue depth limit is 100.", kind="state")
    probe = remember_slice(settings, topic="Queue", claim="x", mode="replace")
    first = remember_slice(
        settings,
        topic="Queue",
        claim="Queue depth limit is 200.",
        mode="replace",
        expected_sha256=probe["current_slice_sha256"],
    )
    assert first["applied"] is True
    assert first["history_path"].startswith(".history/mem-queue--")
    first_snap = settings.memory_root / first["history_path"]
    assert first_snap.is_file()
    assert "Queue depth limit is 100." in first_snap.read_text(encoding="utf-8")
    history_dir = first_snap.parent
    log_before = (history_dir / "history.jsonl").read_text(encoding="utf-8")
    assert first["slice_id"] in log_before

    probe2 = read_memory_note(settings, path="Notes/Queue.md", slice_id=first["slice_id"])
    second = remember_slice(
        settings,
        topic="Queue",
        claim="Queue depth limit is 300.",
        mode="replace",
        expected_sha256=probe2["slice_sha256"],
    )
    log_after = (history_dir / "history.jsonl").read_text(encoding="utf-8")
    assert log_after.startswith(log_before)  # append-only log
    second_snap = settings.memory_root / second["history_path"]
    assert "Queue depth limit is 200." in second_snap.read_text(encoding="utf-8")

    # The indexer never reads the history directory.
    build_index(settings, force=True)
    index_path = current_index_path(settings)
    assert index_path is not None
    with sqlite3.connect(index_path) as conn:
        paths = [row[0] for row in conn.execute("SELECT path FROM documents")]
        texts = " ".join(row[0] for row in conn.execute("SELECT text FROM chunks"))
    assert not any(".history" in p for p in paths)
    assert "Queue depth limit is 100." not in texts
    assert "Queue depth limit is 300." in texts


def test_heading_less_note_is_never_replaced_whole(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    for index, mode in enumerate((None, "replace")):
        rel = f"Notes/Plain {index}.md"
        path = _write(settings.memory_root, rel, f"mem-plain-{index}", f"Plain {index}", "Original plain body line.")
        result = remember_slice(
            settings,
            topic=f"Plain {index}",
            relative_path=rel,
            slice_id="#overview" if mode else None,
            claim="Added claim.",
            mode=mode,
            kind="state",
        )
        assert result["applied"] is True
        assert result["mode"] == "append"
        raw = path.read_text(encoding="utf-8")
        assert "Original plain body line." in raw
        assert "Added claim." in raw


def test_supersede_appends_and_marks_old_slice(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    created = remember_slice(settings, topic="Region", claim="Primary region is west.", kind="decision")
    result = remember_slice(
        settings,
        topic="Region",
        claim="Primary region is east.",
        kind="decision",
        mode="supersede",
    )
    assert result["applied"] is True
    assert result["mode"] == "supersede"
    assert result["superseded_slice_id"] == created["slice_id"]
    raw = (settings.memory_root / "Notes/Region.md").read_text(encoding="utf-8")
    assert "Primary region is west." in raw
    assert "Primary region is east." in raw
    doc = parse_document(settings.memory_root / "Notes/Region.md", settings.memory_root)
    slices = {s.slice_id: s for s in parse_markdown_slices(doc.memory_id, doc.title, doc.body)}
    old = slices[created["slice_id"]]
    assert old.status == "superseded"
    assert old.superseded_by == result["slice_id"]
    assert slices[result["slice_id"]].status == "active"


def test_supersede_without_target_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Region", claim="Primary region is west.")
    with pytest.raises(ValueError, match="supersede"):
        remember_slice(
            settings,
            topic="Region",
            claim="Primary region is east.",
            mode="supersede",
            slice_id="mem-region#missing",
        )


def test_mcp_memory_remember_exposes_mode_and_rejection(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    server = create_server(settings)
    tool = server._tool_manager._tools["memory_remember"]
    assert "mode" in tool.parameters["properties"]
    remember = tool.fn
    remember(topic="Owner", claim="Team one owns the gateway.", kind="state")
    rejected = remember(topic="Owner", claim="Team two owns the gateway.", kind="state")
    assert rejected["applied"] is False
    assert rejected["sync_job_id"] is None
    ok = remember(
        topic="Owner",
        claim="Team two owns the gateway.",
        kind="state",
        expected_sha256=rejected["current_slice_sha256"],
    )
    assert ok["applied"] is True and ok["mode"] == "replace"


# --- Finding 2: slice parsing ----------------------------------------------


def test_duplicate_heading_ids_are_unique() -> None:
    body = "## Notes\none\n\n## Notes\ntwo\n\n## Notes 2\nthree\n"
    ids = [s.slice_id for s in parse_markdown_slices("mem-x", "X", body)]
    assert len(ids) == len(set(ids)) == 3
    assert ids[:2] == ["mem-x#notes", "mem-x#notes-2"]


def test_explicit_comment_ids_are_reserved_before_implicit_ids() -> None:
    body = "## Notes\none\n\n## Other\n%% slice: id=mem-x#notes kind=fact status=active %%\ntwo\n"
    ids = [s.slice_id for s in parse_markdown_slices("mem-x", "X", body)]
    assert len(set(ids)) == 2
    assert "mem-x#notes" in ids


def test_preface_id_does_not_collide_with_overview_heading() -> None:
    preface = parse_markdown_slices("mem-x", "X", "Plain text only.")
    assert preface[0].slice_id == f"mem-x#{PREFACE_SLICE_ANCHOR}"
    section = parse_markdown_slices("mem-x", "X", "## Overview\ntext\n")
    assert section[0].slice_id == "mem-x#overview"
    assert preface[0].slice_id != section[0].slice_id


def test_line_spans_are_real_file_lines(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = _write(
        settings.memory_root,
        "Notes/Spans.md",
        "mem-spans",
        "Spans",
        "Summary.\n\n## First\nline a\n\n## Second\nline b\n",
    )
    file_lines = path.read_text(encoding="utf-8").splitlines()
    note = read_memory_note(settings, path="Notes/Spans.md")
    for entry in note["slices"]:
        heading_line = file_lines[entry["line_start"] - 1]
        assert heading_line.startswith("## ")
        assert entry["line_end"] <= len(file_lines)
    second = next(s for s in note["slices"] if s["slice_id"] == "mem-spans#second")
    assert file_lines[second["line_start"] - 1] == "## Second"
    assert file_lines[second["line_end"] - 1] == "line b"

    # The derived index stores the same real file lines.
    build_index(settings, force=True)
    index_path = current_index_path(settings)
    with sqlite3.connect(index_path) as conn:
        row = conn.execute(
            "SELECT line_start, line_end FROM slices WHERE slice_id = ?",
            ("mem-spans#second",),
        ).fetchone()
        chunk = conn.execute(
            "SELECT line_start FROM chunks WHERE slice_id = ?",
            ("mem-spans#second",),
        ).fetchone()
    assert tuple(row) == (second["line_start"], second["line_end"])
    assert chunk[0] == second["line_start"]


def test_h4_is_not_a_boundary_and_later_h1_is_not_swallowed() -> None:
    body = (
        "# Title\n\nSummary.\n\n## Setup\nstep one\n\n#### Detail\ndeep text\n\n"
        "# Appendix\nappendix text\n"
    )
    slices = parse_markdown_slices("mem-x", "Title", body)
    by_id = {s.slice_id: s for s in slices}
    assert set(by_id) == {"mem-x#setup", "mem-x#appendix"}
    assert "deep text" in by_id["mem-x#setup"].body
    assert "appendix text" not in by_id["mem-x#setup"].body
    assert "appendix text" in by_id["mem-x#appendix"].body


def test_replace_on_slice_with_h4_keeps_following_h1(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = _write(
        settings.memory_root,
        "Notes/Mixed.md",
        "mem-mixed",
        "Mixed",
        "Mixed summary.\n\n## Setup\nold step\n\n#### Detail\nold detail\n\n# Appendix\nappendix stays\n",
    )
    current = read_memory_note(settings, path="Notes/Mixed.md", slice_id="setup")
    result = remember_slice(
        settings,
        topic="Mixed",
        relative_path="Notes/Mixed.md",
        slice_id="setup",
        claim="new step",
        expected_sha256=current["slice_sha256"],
    )
    assert result["applied"] is True
    raw = path.read_text(encoding="utf-8")
    assert "old step" not in raw and "old detail" not in raw
    assert "# Appendix\nappendix stays" in raw


# --- Finding 3: capture duplicate memory_id check ---------------------------


def _record(memory_id: str, title: str, body: str = "Body text.") -> str:
    return f"{_frontmatter(memory_id, title)}\n\n# {title}\n\n{body}\n"


def test_rapid_writes_before_sync_reject_duplicate_memory_id(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (settings.memory_root / "Notes").mkdir()
    _write(settings.memory_root, "Notes/Seed.md", "mem-seed", "Seed", "Seed body.")
    build_index(settings, force=True)
    upsert_memory(
        settings.memory_root,
        relative_path="Notes/First.md",
        markdown=_record("mem-dup", "First"),
        state_dir=settings.state_dir,
    )
    with pytest.raises(ValueError, match="already exists"):
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/Second.md",
            markdown=_record("mem-dup", "Second"),
            state_dir=settings.state_dir,
        )


def test_case_variant_path_is_the_same_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    probe = settings.memory_root / "CaseProbe.md"
    probe.write_text("x", encoding="utf-8")
    case_insensitive = (settings.memory_root / "caseprobe.md").exists()
    probe.unlink()
    if not case_insensitive:
        pytest.skip("The test filesystem is case-sensitive.")
    _write(settings.memory_root, "Notes/Case Note.md", "mem-case", "Case Note", "Body.")
    build_index(settings, force=True)
    raw = (settings.memory_root / "Notes/Case Note.md").read_text(encoding="utf-8")
    result = upsert_memory(
        settings.memory_root,
        relative_path="notes/case note.md",
        markdown=raw.replace("Body.", "Body two."),
        expected_sha256=_sha(raw),
        state_dir=settings.state_dir,
    )
    assert result["changed"] is True


# --- Finding 4: memory_read before sync -------------------------------------


def test_memory_read_by_id_finds_unsynced_note(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(settings.memory_root, "Notes/Seed.md", "mem-seed", "Seed", "Seed body.")
    build_index(settings, force=True)
    created = remember_slice(settings, topic="Fresh Note", claim="Fresh claim text.")
    note = read_memory_note(settings, memory_id=created["memory_id"])
    assert "Fresh claim text." in note["content"]
    # A note written by hand (not through capture) is found by the vault scan.
    _write(settings.memory_root, "Notes/Hand.md", "mem-hand", "Hand", "Hand body.")
    assert "Hand body." in read_memory_note(settings, memory_id="mem-hand")["content"]


def test_memory_read_fallback_skips_hidden_paths_and_dot_folders(tmp_path: Path) -> None:
    from dataclasses import replace
    from ai_memory_mcp.config import MemorySource

    extra_root = tmp_path / "extra"
    hidden_dir = extra_root / "Private"
    settings = replace(
        _settings(tmp_path),
        retrieval_sources=(MemorySource(source_id="extra", root=extra_root),),
        hidden_paths=(hidden_dir,),
    )
    _write(extra_root, "Private/Secret.md", "mem-secret", "Secret", "Secret body.")
    _write(settings.memory_root, ".hidden/Hidden.md", "mem-hidden", "Hidden", "Hidden body.")
    for memory_id in ("mem-secret", "mem-hidden"):
        with pytest.raises(FileNotFoundError):
            read_memory_note(settings, memory_id=memory_id)
