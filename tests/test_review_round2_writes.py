"""Regression tests for the second review round: capture, slices, feedback, briefing."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import slices as slices_module
from ai_memory_mcp.briefing import generate_global_memory_index
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import (
    count_distinct_episodes,
    feedback_db_path,
    init_feedback_db,
    load_feedback_rollups,
    record_feedback,
)
from ai_memory_mcp.index import build_index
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


def _note(memory_id: str, title: str, body: str) -> str:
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
            "",
            f"# {title}",
            "",
            body.strip(),
            "",
        ]
    )


def _write(vault: Path, rel: str, memory_id: str, title: str, body: str) -> Path:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_note(memory_id, title, body), encoding="utf-8")
    return path


# --- Finding 6: capture fallback never reads or reveals Restricted paths ------


def test_capture_fallback_skips_restricted_notes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(
        settings.memory_root,
        "Notes/Restricted/secret.md",
        "mem-secret-id",
        "Secret",
        "Hidden text.",
    )
    result = upsert_memory(
        settings.memory_root,
        relative_path="Notes/Public.md",
        markdown=_note("mem-secret-id", "Public", "Public text."),
        state_dir=settings.state_dir,
        primary_source_id=settings.primary_source_id,
    )
    assert result["created"] is True


def test_capture_collision_message_never_names_a_restricted_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_memory_mcp import capture

    settings = _settings(tmp_path)
    monkeypatch.setattr(
        capture,
        "_existing_identity_paths",
        lambda *args, **kwargs: ["Notes/Restricted/secret.md"],
    )
    with pytest.raises(ValueError) as caught:
        upsert_memory(
            settings.memory_root,
            relative_path="Notes/Public.md",
            markdown=_note("mem-secret-id", "Public", "Public text."),
            state_dir=settings.state_dir,
        )
    assert "estricted" not in str(caught.value)
    assert "secret" not in str(caught.value).replace("mem-secret-id", "")


# --- Finding 7: superseded feedback needs external evidence -------------------


def _two_notes(settings: Settings) -> None:
    _write(settings.memory_root, "Notes/Deploy.md", "mem-deploy", "Deploy", "Old steps.")
    _write(
        settings.memory_root,
        "Notes/New Guide.md",
        "mem-new-guide",
        "New Guide",
        "New steps.",
    )


def test_superseded_feedback_requires_evidence(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _two_notes(settings)
    with pytest.raises(ValueError, match="evidence"):
        record_feedback(
            settings,
            target_id="mem-deploy",
            outcome="superseded",
            superseded_by="mem-new-guide",
            evidence=None,
        )
    # The successor reference itself is not evidence.
    for circular in ("mem-new-guide", "Notes/New Guide.md", "[[New Guide]]"):
        with pytest.raises(ValueError):
            record_feedback(
                settings,
                target_id="mem-deploy",
                outcome="superseded",
                superseded_by="Notes/New Guide.md",
                evidence=circular,
            )
    assert ("mem-deploy", "") not in load_feedback_rollups(settings)
    rollup = record_feedback(
        settings,
        target_id="mem-deploy",
        outcome="superseded",
        superseded_by="mem-new-guide",
        evidence="deploy/README.md:12 lists the new steps",
    )
    assert rollup.status == "superseded"


def test_mcp_superseded_feedback_requires_evidence_uri(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _two_notes(settings)
    fb_tool = create_server(settings)._tool_manager._tools["memory_feedback"].fn
    with pytest.raises(ValueError, match="evidence"):
        fb_tool(
            memory_id="mem-deploy",
            signal="superseded",
            reason="a newer guide exists",
            superseded_by="mem-new-guide",
        )
    # evidence_uri is not reused as the successor.
    with pytest.raises(ValueError, match="superseded_by"):
        fb_tool(
            memory_id="mem-deploy",
            signal="superseded",
            evidence_uri="mem-new-guide",
        )
    assert ("mem-deploy", "") not in load_feedback_rollups(settings)
    result = fb_tool(
        memory_id="mem-deploy",
        signal="superseded",
        superseded_by="mem-new-guide",
        evidence_uri="deploy/README.md:12",
    )
    assert result["status"] == "superseded"


# --- Finding 10: heading match ignores superseded slices ----------------------


def test_heading_match_selects_active_slice_after_supersede(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Runbook", heading="Target", kind="state", claim="staging")
    first = read_memory_note(settings, memory_id="mem-runbook", slice_id="target")
    remember_slice(
        settings,
        topic="Runbook",
        kind="state",
        claim="prod-east",
        mode="supersede",
        supersedes_slice_id=first["slice_id"],
    )
    probe = remember_slice(settings, topic="Runbook", heading="Target", kind="state", claim="prod-west")
    assert probe["applied"] is False
    assert probe["slice_id"] == "mem-runbook#target-2"
    assert probe["current_slice_content"].strip() == "prod-east"

    done = remember_slice(
        settings,
        topic="Runbook",
        heading="Target",
        kind="state",
        claim="prod-west",
        expected_sha256=probe["current_slice_sha256"],
    )
    assert done["applied"] is True
    note = read_memory_note(settings, memory_id="mem-runbook")
    by_id = {s["slice_id"]: s for s in note["slices"]}
    assert by_id["mem-runbook#target"]["status"] == "superseded"
    assert by_id["mem-runbook#target-2"]["status"] == "active"
    assert "staging" in note["content"]
    assert "prod-west" in note["content"]


# --- Finding 11: replace reads, checks, and archives under capture.lock -------


def test_failed_replace_leaves_no_history_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Cache", heading="TTL", kind="state", claim="300 seconds")
    probe = remember_slice(settings, topic="Cache", heading="TTL", kind="state", claim="60 seconds")

    import ai_memory_mcp.capture as capture

    def boom(*args, **kwargs):
        raise ValueError("The existing memory record changed before this update.")

    monkeypatch.setattr(capture, "upsert_memory_locked", boom, raising=False)
    monkeypatch.setattr(slices_module, "upsert_memory", boom, raising=False)
    with pytest.raises(ValueError):
        remember_slice(
            settings,
            topic="Cache",
            heading="TTL",
            kind="state",
            claim="60 seconds",
            expected_sha256=probe["current_slice_sha256"],
        )
    history = settings.memory_root / ".history" / "mem-cache.md"
    assert not history.exists()


def test_replace_holds_capture_lock_while_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Cache", heading="TTL", kind="state", claim="300 seconds")
    lock_path = settings.memory_root.resolve() / ".ai-memory" / "capture.lock"
    seen: list[bool] = []
    original = slices_module._split_frontmatter_with_offset

    def probe(raw: str):
        import fcntl

        handle = lock_path.open("a+b")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append(False)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            seen.append(True)
        finally:
            handle.close()
        return original(raw)

    if not hasattr(__import__("os"), "fork"):
        pytest.skip("POSIX flock probe")
    monkeypatch.setattr(slices_module, "_split_frontmatter_with_offset", probe)
    remember_slice(settings, topic="Cache", heading="Extra", claim="More text.")
    assert seen and all(seen)


def test_concurrent_appends_on_one_note_serialize(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Log", claim="Entry zero.")
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            remember_slice(settings, topic="Log", heading=f"Item {index}", claim=f"Entry {index}.")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    content = read_memory_note(settings, memory_id="mem-log")["content"]
    for index in range(1, 7):
        assert f"Entry {index}." in content


# --- Finding 12: a claim with its own subheading does not crash append -------


def test_append_claim_with_subheading(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    remember_slice(settings, topic="Guide", claim="First claim.")
    result = remember_slice(
        settings,
        topic="Guide",
        heading="Overview",
        claim="Overview\n\n### Subdetail\nMore text",
    )
    assert result["applied"] is True
    assert result["slice_id"] == "mem-guide#overview"
    content = read_memory_note(settings, memory_id="mem-guide")["content"]
    assert "### Subdetail" in content


# --- Finding 13 and shared helper: episodes need distinct sessions and 24 h ---


def test_count_distinct_episodes_rule() -> None:
    base = datetime(2026, 3, 1, tzinfo=timezone.utc)
    assert count_distinct_episodes([("s1", base), ("s2", base + timedelta(seconds=1))]) == 1
    assert count_distinct_episodes([("s1", base), ("s1", base + timedelta(days=2))]) == 1
    assert count_distinct_episodes([("s1", base), ("s2", base + timedelta(days=1))]) == 2
    assert count_distinct_episodes([("", base), ("", base + timedelta(days=1))]) == 2


def test_validated_promotion_uses_rollup_episode_rule(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(settings.memory_root, "Notes/Deploy.md", "mem-deploy", "Deploy", "Deploy steps.")
    now = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
    for offset, session in ((0, "s1"), (1, "s2")):
        rollup = record_feedback(
            settings,
            target_id="mem-deploy",
            outcome="validated",
            evidence="ci run 42 passed",
            session_id=session,
            now=now + timedelta(seconds=offset),
        )
    assert rollup.validated_episodes == 1
    assert generate_global_memory_index(settings, write=False)["entry_count"] == 0

    record_feedback(
        settings,
        target_id="mem-deploy",
        outcome="validated",
        evidence="ci run 43 passed",
        session_id="s3",
        now=now + timedelta(days=1, seconds=5),
    )
    result = generate_global_memory_index(settings, write=False)
    assert result["entry_count"] == 1
    assert "[validated:2] [[Deploy]]" in result["content"]


# --- Nit 20: contradiction hashes ---------------------------------------------


def test_slice_contradiction_before_sync_gets_disk_hash(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = _write(
        settings.memory_root,
        "Notes/Cache.md",
        "mem-cache",
        "Cache",
        "Intro.\n\n## TTL\n\nTTL is 300 seconds.",
    )
    rollup = record_feedback(
        settings,
        target_id="mem-cache",
        slice_id="mem-cache#ttl",
        outcome="contradicted",
        evidence="src/cache.py:10",
    )
    doc = parse_document(path, settings.memory_root, "core")
    expected = next(
        s.slice_sha256
        for s in parse_markdown_slices(doc.memory_id, doc.title, doc.body)
        if s.slice_id == "mem-cache#ttl"
    )
    assert rollup.last_contradicted_hash == expected


def test_legacy_contradiction_survives_first_used_event(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(settings.memory_root, "Notes/Cache.md", "mem-cache", "Cache", "TTL is 300.")
    init_feedback_db(settings)
    with sqlite3.connect(feedback_db_path(settings)) as conn:
        conn.execute(
            """
            INSERT INTO feedback_events (
                timestamp, utc_day, session_id, target_id, slice_id, content_hash,
                outcome, evidence, superseded_by, actor, episode_key
            ) VALUES (?, ?, ?, ?, '', ?, 'contradicted', 'src/x.py:1', NULL, 'agent', ?)
            """,
            (
                "2026-01-01T00:00:00+00:00",
                "2026-01-01",
                "old",
                "mem-cache",
                "a" * 64,
                "2026-01-01:old",
            ),
        )
    rollup = record_feedback(settings, target_id="mem-cache", outcome="used", session_id="new")
    assert rollup.status == "contradicted"
    # A later real edit still clears the contradiction.
    _write(settings.memory_root, "Notes/Cache.md", "mem-cache", "Cache", "TTL is 600.")
    rollup = record_feedback(
        settings,
        target_id="mem-cache",
        outcome="used",
        session_id="later",
        now=datetime.now(timezone.utc) + timedelta(days=2),
    )
    assert rollup.status != "contradicted"


# --- Nit 21: slice id lookups and parsing --------------------------------------


def test_briefing_finds_rollup_keyed_by_hash_slug(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(
        settings.memory_root,
        "Notes/Cache.md",
        "mem-cache",
        "Cache",
        "Intro.\n\n## TTL\n\nTTL is 300 seconds.",
    )
    now = datetime(2026, 3, 1, tzinfo=timezone.utc)
    for day in range(2):
        record_feedback(
            settings,
            target_id="mem-cache",
            slice_id="#ttl",
            outcome="validated",
            evidence="ci run passed",
            session_id=f"s{day}",
            now=now + timedelta(days=day * 2),
        )
    result = generate_global_memory_index(settings, write=False)
    assert result["entry_count"] == 1
    assert "TTL is 300 seconds" in result["content"]


def test_duplicate_manual_slice_ids_are_not_shared() -> None:
    body = "\n".join(
        [
            "## One",
            "%% slice: id=mem-x#dup kind=fact status=active %%",
            "",
            "First.",
            "",
            "## Two",
            "%% slice: id=mem-x#dup kind=fact status=active %%",
            "",
            "Second.",
        ]
    )
    parsed = parse_markdown_slices("mem-x", "X", body)
    ids = [s.slice_id for s in parsed]
    assert len(ids) == len(set(ids))
    assert ids[0] == "mem-x#dup"


def test_preface_line_start_matches_between_reader_and_indexer(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = settings.memory_root / "Notes" / "Plain.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        _note("mem-plain", "Plain", "Plain text.").replace("# Plain\n\n", ""),
        encoding="utf-8",
    )
    doc = parse_document(path, settings.memory_root, "core")
    indexed = parse_markdown_slices(
        doc.memory_id, doc.title, doc.body, line_offset=doc.body_line_offset
    )
    read = read_memory_note(settings, memory_id="mem-plain", slice_id=PREFACE_SLICE_ANCHOR)
    assert indexed[0].line_start == read["line_start"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[read["line_start"] - 1] == "Plain text."


# --- Nit 22: replace on the preface appends instead of a misleading error ---


def test_replace_on_preface_appends_with_a_clear_note(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    for index, selector in enumerate(
        (f"#{PREFACE_SLICE_ANCHOR}", f"mem-plain-{1}#{PREFACE_SLICE_ANCHOR}")
    ):
        rel = f"Notes/Plain {index}.md"
        path = settings.memory_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            _note(f"mem-plain-{index}", f"Plain {index}", "Plain text."), encoding="utf-8"
        )
        result = remember_slice(
            settings,
            topic=f"Plain {index}",
            relative_path=rel,
            claim="New text.",
            slice_id=selector,
            mode="replace",
        )
        assert result["applied"] is True
        assert result["mode"] == "append"
        assert not result["slice_id"].endswith(f"#{PREFACE_SLICE_ANCHOR}")
        assert any("preface" in note for note in result["notes"])
        raw = path.read_text(encoding="utf-8")
        assert "Plain text." in raw
        assert "New text." in raw
