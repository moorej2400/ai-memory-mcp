"""Regression tests for the reviewed defects of the note write step.

Each test uses the MCP tools or the public functions, and synthetic text only.
"""

from __future__ import annotations

import asyncio
import errno
import functools
import json
import os
import random
import re
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import dream, feedback, note_store, slices
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import generate_global_memory_index, generate_scoped_briefing
from ai_memory_mcp.capture import capture_lock
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import run_dream
from ai_memory_mcp.feedback import (
    feedback_db_path,
    init_feedback_db,
    load_feedback_rollups,
    note_body_hash,
    record_feedback,
)
from ai_memory_mcp.migration import (
    apply_migration,
    plan_migration,
    record_migration_create,
    record_migration_edit,
    record_migration_move,
    rollback_migration,
    snapshot_migration_file,
    start_manual_migration,
)
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import parse_document

EVIDENCE = {"evidence_uri": "ci/run-1.log"}


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    # These tests need no index, so a write starts no sync process.
    monkeypatch.setattr("ai_memory_mcp.server.enqueue_sync", None)
    (tmp_path / "vault" / "Notes").mkdir(parents=True)
    created = Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
        log_dir=tmp_path / "logs",
        embedding_provider="hashed",
        reranker="none",
        audit_logging_enabled=False,
    )
    migrate_artifact_db(created)
    return created


_server = functools.lru_cache(maxsize=1)(create_server)


def _call(settings: Settings, name: str, **arguments: Any) -> Any:
    result = asyncio.run(_server(settings)._tool_manager.call_tool(name, arguments))
    return result if isinstance(result, dict) else result.model_dump()


def _markdown(body: str, memory_id: str = "mem-a") -> str:
    return (
        f"---\nschema_version: 2\nmemory_id: {memory_id}\ntitle: A\ntype: memory\n"
        "record_type: note\ndomain: work\nstatus: active\ncreated: 2026-01-01\n"
        "updated: 2026-01-01\nprovenance:\n  - source: test\n    reference: synthetic:1\n"
        f"    verified: 2026-01-01\n---\n\n# A\n\n{body}\n"
    )


def _note(settings: Settings, body: str, name: str = "A", **options: Any) -> Path:
    path = settings.memory_root / "Notes" / f"{name}.md"
    path.write_bytes(_markdown(body, **options).encode("utf-8"))
    return path


def _read(settings: Settings, identity: str = "mem-a", **options: Any) -> dict[str, Any]:
    return _call(settings, "memory_read", identity=identity, **options)


def _replace(settings: Settings, claim: str, section: str = "sec") -> dict[str, Any]:
    current = _read(settings, slice_id=section)
    return _call(
        settings,
        "memory_remember",
        topic="A",
        claim=claim,
        slice_id=current["slice_id"],
        mode="replace",
        expected_sha256=current["slice_sha256"],
    )


def _versions(settings: Settings, identity: str = "mem-a") -> list[dict[str, Any]]:
    return _read(settings, identity, history=True)["versions"]


def test_section_restore_never_overwrites_a_section_with_the_same_heading(
    settings: Settings,
) -> None:
    first = "## Config\n%% slice: id=mem-a#config kind=fact status=active %%\n\nfirst"
    second = "## Config\n%% slice: id=mem-a#config-2 kind=fact status=active %%\n\nSECOND"
    path = _note(settings, f"{first}\n\n{second}")
    current = _read(settings)
    _call(
        settings,
        "memory_upsert",
        path="Notes/A.md",
        markdown=_markdown(second),
        expected_sha256=current["doc_sha256"],
    )
    result = _call(
        settings,
        "memory_restore",
        identity="mem-a",
        version=_versions(settings)[0]["version"],
        slice_id="mem-a#config",
        expected_sha256=_read(settings)["doc_sha256"],
    )
    text = path.read_text(encoding="utf-8")
    assert result["slice_id"] == "mem-a#config"
    assert text.index("SECOND") < text.index("first")
    assert [s["slice_id"] for s in _read(settings)["slices"]] == ["mem-a#config-2", "mem-a#config"]


def test_an_editor_save_between_the_history_and_the_publish_stays(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _note(settings, "## Sec\n\nv1")
    human = _markdown("## Sec\n\nv1\n\n## Editor\n\nTYPED BY A PERSON")
    real = note_store._save_history_snapshot

    def editor_saves(*args: Any, **kwargs: Any) -> Path:
        snapshot = real(*args, **kwargs)
        path.write_text(human, encoding="utf-8")
        return snapshot

    monkeypatch.setattr(note_store, "_save_history_snapshot", editor_saves)
    with pytest.raises(Exception, match="changed during this update"):
        _replace(settings, "v2")
    assert path.read_text(encoding="utf-8") == human
    assert not list(path.parent.glob(".*pending"))


def test_an_editor_save_during_a_replace_retry_stays(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _note(settings, "## Sec\n\nv1")
    human = _markdown("## Sec\n\nTYPED BY A PERSON")
    real = os.replace

    def locked_once(source: Any, target: Any) -> None:
        if Path(target) == path.resolve() and "PERSON" not in path.read_text(encoding="utf-8"):
            path.write_text(human, encoding="utf-8")
            raise PermissionError("synthetic lock of the editor")
        real(source, target)

    monkeypatch.setattr("ai_memory_mcp.capture.os.replace", locked_once)
    with pytest.raises(Exception, match="synthetic lock"):
        _replace(settings, "v2")
    assert path.read_text(encoding="utf-8") == human


def test_a_torn_log_line_hides_no_version(settings: Settings) -> None:
    _note(settings, "## Sec\n\nv1")
    _replace(settings, "v2")
    log = next((settings.memory_root / ".history").glob("*/history.jsonl"))
    with log.open("a", encoding="utf-8") as stream:
        stream.write('{"action": "repl')
    _replace(settings, "v3")
    _replace(settings, "v4")
    assert [item["summary"] for item in _versions(settings)] == ["v4", "v3", "v2"]
    # The files are the authority. The versions stay readable without a log.
    log.write_bytes(b"")
    versions = _versions(settings)
    assert len(versions) == 3 and versions[0]["action"] == "unknown"
    assert "v3" in _read(settings, version=versions[0]["version"])["content"]


@pytest.mark.parametrize("separator", ["\f", "\v", "\x1c", "\x85", "\u2028"])
def test_a_line_separator_in_text_never_shows_retired_text(
    settings: Settings, separator: str
) -> None:
    path = _note(
        settings,
        f"intro{separator}two{separator}three\n\n## Old\n"
        "%% slice: id=mem-a#old kind=fact status=superseded %%\n\nRETIRED\n\n"
        "## New\n%% slice: id=mem-a#new kind=fact status=active %%\n\nCURRENT\nLAST",
    )
    document = parse_document(path, settings.memory_root, source_id="core")
    parsed = slices.parse_markdown_slices("mem-a", "A", document.body)
    text, _ = slices.active_sections(document.body)
    assert "RETIRED" not in text and "CURRENT\nLAST" in text
    assert "three" in slices.own_preface(document.body, parsed)


def test_feedback_accepts_the_current_and_an_old_doc_sha256(settings: Settings) -> None:
    _note(settings, "## Sec\n\nv1")
    old = _read(settings)["doc_sha256"]
    mark = {"signal": "contradicted", "memory_id": "mem-a", **EVIDENCE}
    reply = _call(settings, "memory_feedback", content_sha256=old, **mark)
    assert "applied_to_current_text" not in reply
    assert _read(settings)["contradicted"] is True
    _replace(settings, "v2")
    reply = _call(settings, "memory_feedback", content_sha256=old, slice_id="sec", **mark)
    assert reply["applied_to_current_text"] is False
    assert "contradicted" not in _read(settings)
    with pytest.raises(Exception, match="Unknown digest"):
        _call(settings, "memory_feedback", content_sha256="0" * 64, **mark)


def test_a_mark_returns_with_the_same_text_on_another_day(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _note(settings, "## Sec\n\nplain")
    undated = _read(settings, slice_id="sec")["slice_sha256"]
    monkeypatch.setattr(slices, "_today_iso", lambda: "2026-02-01")
    _replace(settings, "text A")
    digest = _read(settings, slice_id="sec")["slice_sha256"]
    _call(settings, "memory_feedback", memory_id="mem-a", slice_id="sec",
          signal="contradicted", **EVIDENCE)
    monkeypatch.setattr(slices, "_today_iso", lambda: "2026-02-02")
    _replace(settings, "text B")
    assert "contradicted" not in _read(settings, slice_id="sec")
    monkeypatch.setattr(slices, "_today_iso", lambda: "2026-02-03")
    _replace(settings, "text A")
    current = _read(settings, slice_id="sec")
    assert (current["slice_sha256"], current["contradicted"]) == (digest, True)
    # A restore of a section without a comment gets a date and keeps its hash.
    _call(settings, "memory_restore", identity="mem-a", slice_id="sec",
          version=_versions(settings)[-1]["version"], expected_sha256=digest)
    restored = _read(settings, slice_id="sec")
    assert (restored["slice_sha256"], restored["updated"]) == (undated, "2026-02-03")


@pytest.mark.parametrize("has_file_digest", [False, True])
def test_a_cleared_mark_of_an_earlier_release_does_not_come_back(
    settings: Settings, has_file_digest: bool
) -> None:
    path = _note(settings, "Port 1.")
    old_hash = _read(settings)["doc_sha256"] if has_file_digest else None
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    record_feedback(settings, target_id="mem-a", outcome="contradicted", evidence="ci/1", now=start)
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        connection.execute("UPDATE feedback_events SET content_hash = ?", (old_hash,))
        connection.execute("UPDATE feedback_rollups SET hash_states = NULL")
    assert _read(settings)["contradicted"] is True
    record_feedback(
        settings, target_id="mem-a", outcome="validated", evidence="ci/2",
        now=start + timedelta(days=1),
    )
    assert "contradicted" not in _read(settings)
    path.write_text(_markdown("Port 2."), encoding="utf-8")
    assert "contradicted" not in _read(settings)


def test_a_raw_digest_mark_applies_to_a_note_with_crlf(settings: Settings) -> None:
    path = _note(settings, "Port 1.")
    lf_digest = note_store.note_digest(path.read_bytes())
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    record_feedback(settings, target_id="mem-a", outcome="contradicted", evidence="ci/1")
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        connection.execute("UPDATE feedback_events SET content_hash = ?", (lf_digest,))
        connection.execute("UPDATE feedback_rollups SET hash_states = NULL")
    assert _read(settings)["contradicted"] is True


def test_the_history_follows_a_changed_memory_id(settings: Settings) -> None:
    path = settings.memory_root / "Notes" / "A.md"
    path.write_text("# A\n\n## Sec\n\nvery old text\n", encoding="utf-8")
    _call(
        settings,
        "memory_upsert",
        path="Notes/A.md",
        markdown=_markdown("## Sec\n\nnew"),
        expected_sha256=_read(settings, "Notes/A.md")["doc_sha256"],
    )
    _replace(settings, "newest")
    versions = _versions(settings)
    assert len(versions) == 2 == _read(settings)["history_count"]
    assert "very old text" in _read(settings, version=versions[1]["version"])["content"]
    with pytest.raises(Exception, match="would change memory_id"):
        _call(settings, "memory_restore", identity="mem-a", version=versions[1]["version"],
              expected_sha256=_read(settings)["doc_sha256"])


def test_a_demotion_across_two_volumes_leaves_one_note(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _note(settings, "No transcript or durable memory was available for this meeting.")
    original = path.read_bytes()
    real = os.replace

    def two_volumes(source: Any, target: Any) -> None:
        if Path(source) == path.resolve() or Path(source) == path:
            raise OSError(errno.EXDEV, "Cross-device link")
        real(source, target)

    monkeypatch.setattr("ai_memory_mcp.capture.os.replace", two_volumes)
    report = run_dream(settings, dry_run=False, apply_demotions=True)
    assert report.ok, report.errors
    assert not path.exists()
    assert (settings.memory_root / "Archive" / "Demoted" / "Notes" / "A.md").is_file()
    run_dir = settings.state_dir / "dream-runs" / report.run_id
    assert (run_dir / "rolled-back/demoted-source/Notes/A.md").read_bytes() == original


def test_an_old_history_file_shows_only_the_entries_of_its_owner(settings: Settings) -> None:
    _note(settings, "## Sec\n\nmine", memory_id="a-b")
    history = settings.memory_root / ".history"
    history.mkdir()
    entry = (
        "## 2025-01-0{day}T00:00:00Z replace {owner}#sec\n\n- timestamp: 2025-01-0{day}T00:00:00Z\n"
        "- note: Notes/X.md\n- slice_id: {owner}#sec\n\n~~~~markdown\n## Sec\n\n{text}\n~~~~\n\n\n"
    )
    (history / "a-b.md").write_text(
        entry.format(day=1, owner="a b", text="OTHER NOTE") + entry.format(day=2, owner="a-b", text="MY OLD"),
        encoding="utf-8",
    )
    versions = _versions(settings, "a-b")
    assert [item["version"] for item in versions] == ["legacy-2"]
    assert "MY OLD" in _read(settings, "a-b", version="legacy-2")["content"]
    _call(settings, "memory_restore", identity="a-b", version="legacy-2", slice_id="sec",
          expected_sha256=_read(settings, "a-b")["doc_sha256"])
    assert "MY OLD" in _read(settings, "a-b")["content"]


def test_a_write_after_a_failed_publish_adds_a_record_and_reuses_the_file(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _note(settings, "## Sec\n\nv1")
    real = note_store.atomic_write_bytes

    def full_disk(target: Path, data: bytes, *before: Any) -> None:
        if target == path.resolve():
            raise OSError(errno.ENOSPC, "No space left on device")
        real(target, data, *before)

    monkeypatch.setattr(note_store, "atomic_write_bytes", full_disk)
    with pytest.raises(Exception, match="No space"):
        _replace(settings, "lost")
    monkeypatch.setattr(note_store, "atomic_write_bytes", real)
    _replace(settings, "v2")
    (version,) = _versions(settings)
    assert version["summary"] == "v2"  # Not "updated: <date>".
    assert version["after_sha256"] == _read(settings)["doc_sha256"]


def test_migration_rollback_waits_for_the_lock_and_keeps_the_history(settings: Settings) -> None:
    root = settings.memory_root
    path = _note(settings, "before")
    view = root / "View.base"
    view.write_text("before", encoding="utf-8")
    original = path.read_bytes()
    start_manual_migration(root, migration_id="m1")
    for name, target, text in (("Notes/A.md", path, _markdown("after")), ("View.base", view, "after")):
        snapshot_migration_file(root, migration_id="m1", path=name)
        target.write_text(text, encoding="utf-8")
        record_migration_edit(root, migration_id="m1", path=name)
    rollback = threading.Thread(target=rollback_migration, args=(root,), kwargs={"migration_id": "m1"})
    with capture_lock(root):
        rollback.start()
        time.sleep(0.3)
        assert "after" in path.read_text(encoding="utf-8")
    rollback.join(30)
    assert path.read_bytes() == original
    assert view.read_text(encoding="utf-8") == "before"
    (version,) = _versions(settings)
    assert "after" in _read(settings, version=version["version"])["content"]


def test_a_stale_upsert_returns_the_current_digest(settings: Settings) -> None:
    path = _note(settings, "current")
    before = path.read_bytes()
    current = _read(settings)["doc_sha256"]
    for expected in ("0" * 64, None):
        with pytest.raises(Exception, match="memory_read") as failure:
            _call(settings, "memory_upsert", path="Notes/A.md", markdown=_markdown("new"),
                  expected_sha256=expected)
        assert current in str(failure.value)
    assert path.read_bytes() == before


def test_marks_and_digests_load_without_old_events_or_old_texts(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _note(settings, "## Sec\n\nv0")
    for number in range(1, 6):
        _replace(settings, f"v{number}")
    record_feedback(settings, target_id="mem-a", outcome="contradicted", evidence="ci/1")
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        connection.execute("UPDATE feedback_events SET outcome = 'used'")
    (rollup,) = load_feedback_rollups(settings).values()
    assert [state for state, _ in rollup.hash_states.values()] == ["contradicted"]
    reads: list[str] = []
    monkeypatch.setattr(note_store, "version_bytes", lambda item: reads.append(item) or b"")
    with pytest.raises(Exception, match="Unknown digest"):
        _call(settings, "memory_feedback", memory_id="mem-a", slice_id="sec",
              signal="contradicted", content_sha256="0" * 64, **EVIDENCE)
    assert reads == []


def test_a_mark_from_a_process_of_an_earlier_release_is_not_missed(settings: Settings) -> None:
    _note(settings, "Port 1.")
    record_feedback(settings, target_id="mem-a", outcome="used", session_id="s1")
    init_feedback_db(settings)
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        # An earlier release changes the event and the row, and not `hash_states`.
        connection.execute("UPDATE feedback_events SET outcome = 'contradicted'")
        connection.execute("UPDATE feedback_rollups SET last_updated = '2026-12-01T00:00:00+00:00'")
    assert _read(settings)["contradicted"] is True


def test_generated_files_have_no_history(settings: Settings) -> None:
    _note(settings, "Port 1.")
    for text in ("Port 2.", "Port 3."):
        _note(settings, text)
        assert run_dream(settings, dry_run=False, scopes=["work"]).ok
    assert (settings.memory_root / "MEMORY.md").is_file()
    assert not (settings.memory_root / ".history").exists()


def test_the_log_of_one_write_is_valid_json(settings: Settings) -> None:
    _note(settings, "## Sec\n\nv1")
    _replace(settings, "v2")
    log = next((settings.memory_root / ".history").glob("*/history.jsonl"))
    (record,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert record["action"] == "replace" and record["section_id"] == "mem-a#sec"


@pytest.mark.parametrize("tz_name", ["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def test_a_section_date_is_the_local_date(monkeypatch, tz_name: str) -> None:
    # At each hour, the local date of at least one of these zones is not the UTC date.
    monkeypatch.setenv("TZ", tz_name)
    time.tzset()
    try:
        assert slices._today_iso() == date.today().isoformat()
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.parametrize("name", ["Pump a = b.md", "Pump env=prod.md"])
def test_a_note_without_an_id_in_a_path_with_spaces_accepts_each_write(
    settings: Settings, name: str
) -> None:
    path = settings.memory_root / "Old Notes" / name
    path.parent.mkdir()
    path.write_text("# Pump\n\nIt is blue.\n", encoding="utf-8")
    options = {"topic": "Pump", "relative_path": f"Old Notes/{name}"}
    added = slices.remember_slice(settings, claim="4 bar.", heading="Pressure", mode="append", **options)
    changed = slices.remember_slice(
        settings,
        claim="5 bar.",
        slice_id=added["slice_id"],
        expected_sha256=added["slice_sha256"],
        mode="supersede",
        **options,
    )
    memory_id = f"path:core/old notes/{name.lower()}"
    assert added["slice_id"].startswith(memory_id + "#")
    text = path.read_text(encoding="utf-8")
    assert "It is blue." in text and "4 bar." in text and "5 bar." in text
    retired, active = [
        part for part in slices.parse_markdown_slices(memory_id, "Pump", text)
        if "bar." in part.body
    ]
    assert (retired.slice_id, retired.status) == (added["slice_id"], "superseded")
    assert retired.superseded_by == active.slice_id == changed["slice_id"]


def test_a_mark_returns_with_the_first_claim_of_a_new_note(settings: Settings) -> None:
    new = {"topic": "Port", "heading": "Sec", "kind": "state"}
    first = slices.remember_slice(settings, claim="Port 1.", **new)
    identity, digest = first["memory_id"], first["slice_sha256"]
    mark = {"memory_id": identity, "signal": "contradicted", **EVIDENCE}
    _call(settings, "memory_feedback", slice_id="sec", **mark)
    for claim in ("Port 2.", "Port 1."):
        digest = slices.remember_slice(settings, claim=claim, expected_sha256=digest, **new)[
            "slice_sha256"
        ]
    assert digest == first["slice_sha256"]
    assert _read(settings, identity, slice_id="sec")["contradicted"] is True


def test_a_date_does_not_change_the_hash_of_a_note() -> None:
    text = "# A\n\n## Sec\n{}\n\nPort 1.\n"
    comment = "%% slice: id=mem-a#sec kind=fact status=active{} %%"
    plain = note_body_hash(text.format(comment.format("")))
    assert plain == note_body_hash(text.format(comment.format(" updated=2026-01-01")))
    assert note_body_hash(text.format("")) == note_body_hash(
        text.format("%% slice: updated=2026-01-02 %%")
    )
    # The same line in a code block, or in a sentence, is text.
    fenced = "```\n%% slice: id=x updated={} %%\n```\n"
    assert note_body_hash(fenced.format("2026-01-01")) != note_body_hash(
        fenced.format("2026-01-02")
    )
    assert note_body_hash("It is updated=1 now.") != note_body_hash("It is updated=2 now.")


@pytest.mark.parametrize("seed", range(10))
def test_the_state_of_a_text_is_its_last_mark(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Compare writes, marks, restores, and edits by hand on random dates with a simple model."""
    rng = random.Random(seed)
    comment = "%% slice: id=mem-a#s{0} kind=state status=active %%"
    path = _note(
        settings, "\n\n".join(f"## S{n}\n{comment.format(n)}\n\nPort 1." for n in range(2))
    )
    marks: dict[Any, str] = {}  # The claims of a note, or (section, claim) -> the last mark.
    texts: dict[str, tuple[str, ...]] = {}  # doc_sha256 -> the claims of that text.

    for step in range(30):
        today = f"2026-01-{rng.randint(1, 28):02}"
        monkeypatch.setattr(slices, "_today_iso", lambda today=today: today)
        current = _read(settings)["doc_sha256"]
        number, claim = rng.randrange(2), f"Port {rng.randint(1, 3)}."
        section, whole = f"mem-a#s{number}", rng.random() < 0.5
        action = rng.choice(["write", "edit", "mark", "mark", "mark old", "restore", "use"])
        if action == "write":
            _replace(settings, claim, section)
        elif action == "edit":
            lines = path.read_text(encoding="utf-8").splitlines()
            claim_lines = [i for i, line in enumerate(lines) if line.startswith("Port ")]
            lines[claim_lines[number]] = claim
            text = re.sub("updated=[0-9-]+", f"updated={today}", "\n".join(lines), count=1)
            path.write_text(text + "\n", encoding="utf-8")
        elif action == "restore" and (versions := _versions(settings)):
            _call(
                settings, "memory_restore", identity="mem-a", expected_sha256=current,
                version=rng.choice(versions)["version"], slice_id=None if whole else section,
            )
        elif action == "use":
            record_feedback(settings, target_id="mem-a", slice_id=section, outcome="used")
        elif action.startswith("mark") and texts:
            digest = rng.choice(sorted(texts)) if action == "mark old" else current
            outcome = rng.choice(["validated", "contradicted"])
            try:
                _call(
                    settings, "memory_feedback", memory_id="mem-a", signal=outcome,
                    evidence_uri=f"ci/{step}", content_sha256=digest,
                    slice_id=None if whole else section,
                )
            except Exception as error:
                # No tool saved a text that one edit by hand made and the next one replaced.
                assert "Unknown digest" in str(error) and digest != current
            else:
                claims = texts[digest]
                marks[claims if whole else (number, claims[number])] = outcome

        note = _read(settings)
        claims = tuple(re.findall("^Port .*$", note["content"], re.MULTILINE))
        texts[note["doc_sha256"]] = claims
        expected = [marks.get((n, claims[n])) == "contradicted" for n in range(2)]
        assert [s.get("contradicted", False) for s in note["slices"]] == expected, step
        expected_note = any(expected) or marks.get(claims) == "contradicted"
        assert note.get("contradicted", False) == expected_note, step


def test_a_failed_publish_links_no_history_and_adds_no_record(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = settings.memory_root / "Notes" / "Old.md"
    path.write_text("# Old\n\nPRIVATE TO THE OLD NOTE\n", encoding="utf-8")
    with monkeypatch.context() as patch:
        real = note_store._replace_file

        def full_disk(source: Path, target: Path) -> None:
            if target == path.resolve():
                raise OSError(errno.ENOSPC, "No space left on device")
            real(source, target)

        patch.setattr(note_store, "_replace_file", full_disk)
        with pytest.raises(Exception, match="No space"):
            _call(
                settings, "memory_upsert", path="Notes/Old.md", markdown=_markdown("never"),
                expected_sha256=_read(settings, "Notes/Old.md")["doc_sha256"],
            )
    assert [v["summary"] for v in _versions(settings, "Notes/Old.md")] == [""]
    _note(settings, "A different note.")
    assert _versions(settings) == []


def test_a_stop_between_the_publish_and_the_log_hides_no_version(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _note(settings, "## Sec\n\nv1")

    def stop(*args: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(note_store, "_append_log", stop)
        with pytest.raises(KeyboardInterrupt):
            slices.remember_slice(
                settings, topic="A", claim="v2", slice_id="sec", mode="replace",
                expected_sha256=_read(settings)["doc_sha256"],
            )
    assert "v2" in path.read_text(encoding="utf-8")
    (version,) = _versions(settings)
    assert "v1" in _read(settings, version=version["version"])["content"]


def test_feedback_for_a_deleted_section_applies_to_its_old_text(settings: Settings) -> None:
    keep = "## Config\n%% slice: id=mem-a#config-2 kind=fact status=active %%\n\nkeep"
    gone = "## Config\n%% slice: id=mem-a#config kind=fact status=active %%\n\ngone"
    _note(settings, f"{gone}\n\n{keep}")
    old = _read(settings, slice_id="mem-a#config")
    _call(settings, "memory_upsert", path="Notes/A.md", markdown=_markdown(keep),
          expected_sha256=old["doc_sha256"])
    mark = {"memory_id": "mem-a", "slice_id": "mem-a#config", "signal": "contradicted", **EVIDENCE}
    reply = _call(settings, "memory_feedback", content_sha256=old["slice_sha256"], **mark)
    assert (reply["slice_id"], reply["applied_to_current_text"]) == ("mem-a#config", False)
    assert "contradicted" not in _read(settings)
    _call(settings, "memory_restore", identity="mem-a", version=_versions(settings)[0]["version"],
          slice_id="mem-a#config", expected_sha256=_read(settings)["doc_sha256"])
    states = {s["slice_id"]: s.get("contradicted", False) for s in _read(settings)["slices"]}
    assert states == {"mem-a#config-2": False, "mem-a#config": True}


@pytest.mark.parametrize("planned", [False, True])
def test_a_migration_move_waits_for_the_lock(settings: Settings, planned: bool) -> None:
    root = settings.memory_root
    (root / "People").mkdir()
    source = root / ("People/A.md" if planned else "Notes/A.md")
    source.write_text(_markdown("text"), encoding="utf-8")
    if planned:
        run_dir = root / ".ai-memory" / "migration" / "m1"
        plan = plan_migration(root, migration_id="m1")
        operation = next(item for item in plan["operations"] if item["source"] == "People/A.md")
        operation.update(approved=True, destination="Notes/B.md")
        (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        move = threading.Thread(target=apply_migration, args=(root,), kwargs={"migration_id": "m1"})
    else:
        start_manual_migration(root, migration_id="m1")
        move = threading.Thread(
            target=record_migration_move,
            args=(root,),
            kwargs={"migration_id": "m1", "source": "Notes/A.md", "destination": "Notes/B.md"},
        )
    with capture_lock(root):
        move.start()
        time.sleep(0.3)
        assert source.is_file()
    move.join(20)  # A second attempt to take the lock would stop here.
    assert not move.is_alive() and not source.exists()
    assert "text" in (root / "Notes/B.md").read_text(encoding="utf-8")
    rollback_migration(root, migration_id="m1")
    assert source.is_file() and not (root / "Notes/B.md").exists()


def test_a_rollback_of_created_files_works_across_two_volumes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = settings.memory_root
    start_manual_migration(root, migration_id="m1")
    created = {"Notes/A.md": _markdown("created"), "View.base": "created"}
    for name, text in created.items():
        snapshot_migration_file(root, migration_id="m1", path=name)
        (root / name).write_text(text, encoding="utf-8")
        record_migration_create(root, migration_id="m1", path=name)
    real_replace = os.replace

    def two_volumes(source: Any, target: Any) -> None:
        if "rollback-created" in str(target) and ".pending" not in str(source):
            raise OSError(errno.EXDEV, "Cross-device link")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", two_volumes)
    monkeypatch.setattr(Path, "replace", lambda self, target: two_volumes(self, target))
    manifest = rollback_migration(root, migration_id="m1")
    run_dir = root / ".ai-memory" / "migration" / "m1"
    archives = {item["path"]: run_dir / item["rollback_archive"] for item in manifest["operations"]}
    assert {name: archives[name].read_text(encoding="utf-8") for name in created} == created
    assert not any((root / name).exists() for name in created)


def test_an_old_history_entry_without_a_section_stays_with_its_owner(settings: Settings) -> None:
    _note(settings, "mine", memory_id="a b")
    history = settings.memory_root / ".history"
    history.mkdir()
    (history / "a-b.md").write_text(
        "## 2025-01-01T00:00:00Z replace a-b\n\n- note: Notes/X.md\n\n"
        "~~~~markdown\nOTHER NOTE\n~~~~\n",
        encoding="utf-8",
    )
    assert _versions(settings, "a b") == []


def test_text_that_a_person_adds_to_a_section_comment_changes_no_value() -> None:
    body = "## Sec\n%% slice: id=mem-h#s kind=fact status=active updated=2026-01-01 -- my note %%\n\nText.\n"
    [part] = [item for item in slices.parse_markdown_slices("mem-h", "H", body) if item.heading == "Sec"]
    assert (part.slice_id, part.status, part.updated) == ("mem-h#s", "active", "2026-01-01")


def test_a_mark_with_a_digest_finds_the_section_by_its_heading(settings: Settings) -> None:
    _note(settings, "## Sec\n\nPort 1.")
    section = _read(settings, slice_id="mem-a#sec")
    record_feedback(
        settings,
        target_id="mem-a",
        slice_id="Sec",
        outcome="contradicted",
        evidence="ci/1",
        content_hash=section["slice_sha256"],
    )
    assert _read(settings, slice_id="mem-a#sec")["contradicted"] is True


HAND_WRITTEN = {
    "a note": _markdown("## Sec\n\nMy own index.", memory_id="mem-mine").encode(),
    "plain text": b"# My index\n\nMy own index.\n",
    "not UTF-8": b"# My index\n\n\xff\xfe my own index.\n",
    "empty": b"",
}


@pytest.mark.parametrize("data", HAND_WRITTEN.values(), ids=HAND_WRITTEN)
def test_no_generated_file_replaces_a_hand_written_file(settings: Settings, data: bytes) -> None:
    root = settings.memory_root
    _note(settings, "Port 1.", name="B", memory_id="mem-b")
    files = [root / "MEMORY.md", root / "Briefings" / "team.md"]
    files[1].parent.mkdir()
    # Each file has its own memory ID.
    for number, file in enumerate(files):
        file.write_bytes(data.replace(b"mem-mine", b"mem-mine-%d" % number))
    before = [file.read_bytes() for file in files]

    report = run_dream(settings, dry_run=False, scopes=["team", "other"])
    assert report.stage5_applied and report.ok, report.errors
    assert report.stage4_briefings_written == [str(root / "Briefings" / "other.md")]
    assert (root / "Briefings" / "other.md").is_file()
    results = [
        generate_global_memory_index(settings, write=True),
        generate_scoped_briefing(settings, "team", write=True),
    ]
    warnings = [*report.warnings, *(result["warnings"][0] for result in results)]
    assert [warning.split()[0] for warning in warnings] == ["MEMORY.md", "Briefings/team.md"] * 2
    assert [file.read_bytes() for file in files] == before


def test_dream_finds_a_hand_written_file_with_another_letter_case(settings: Settings) -> None:
    file = settings.memory_root / "Briefings" / "Team.md"
    file.parent.mkdir()
    file.write_bytes(HAND_WRITTEN["plain text"])
    if not file.with_name("team.md").exists():
        pytest.skip("This disk uses the case of a file name.")
    report = run_dream(settings, dry_run=False, scopes=["team"])
    assert report.stage5_applied and report.warnings
    assert file.read_bytes() == HAND_WRITTEN["plain text"]


@pytest.mark.parametrize("data", HAND_WRITTEN.values(), ids=HAND_WRITTEN)
def test_dream_keeps_a_file_that_a_person_writes_during_the_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, data: bytes
) -> None:
    generate_global_memory_index(settings, write=True)
    target = settings.memory_root / "MEMORY.md"
    target.write_text(target.read_text(encoding="utf-8") + "old\n", encoding="utf-8")
    real_inspect = dream.inspect_vault

    def edit_then_inspect(root: Path) -> dict[str, Any]:
        result = real_inspect(root)
        target.write_bytes(data)
        return result

    monkeypatch.setattr(dream, "inspect_vault", edit_then_inspect)
    report = run_dream(settings, dry_run=False)
    assert report.stage5_conflicts and target.read_bytes() == data


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_marks_on_the_preface_of_a_note_with_sections(settings: Settings, newline: str) -> None:
    preface_id = "mem-a#_overview"

    def write(preface: str) -> Path:
        path = settings.memory_root / "Notes" / "A.md"
        markdown = _markdown(f"{preface}\n\n## Overview\n\nPort 2.").replace("\n", newline)
        arguments = {"expected_sha256": _read(settings)["doc_sha256"]} if path.exists() else {}
        _call(settings, "memory_upsert", path="Notes/A.md", markdown=markdown, **arguments)
        return path

    def marked() -> list[bool]:
        note = _read(settings)
        shown = [note["preface"], _read(settings, slice_id=preface_id), note, *note["slices"]]
        return [part.get("contradicted", False) for part in shown]

    write("The pump port is 1.")
    service = MemoryService(settings)
    assert service.sync().ok
    (item,) = [
        item for item in service.recall("which pump port is 1?").evidence
        if item.slice_id == preface_id
    ]
    first = item.slice_sha256
    assert _read(settings)["preface"]["slice_sha256"] == first
    mark = functools.partial(
        _call, settings, "memory_feedback", memory_id="mem-a", slice_id=preface_id, **EVIDENCE
    )
    mark(signal="contradicted", content_sha256=first)
    assert marked() == [True, True, True, False]

    write("The pump port is 3.")
    assert marked() == [False] * 4
    mark(signal="validated")
    old = mark(signal="contradicted", content_sha256=first)
    assert old["applied_to_current_text"] is False and old["slice_id"] == preface_id
    assert marked() == [False] * 4

    write("The pump port is 1.")
    assert marked() == [True, True, True, False]
    assert run_dream(settings).stage1_contradicted_targets == [preface_id]
    mark(signal="validated")
    assert marked() == [False] * 4


def test_a_mark_on_a_missing_preface_is_refused(settings: Settings) -> None:
    _note(settings, "## Overview\n\nPort 2.")
    for arguments in ({}, {"content_sha256": _read(settings)["doc_sha256"]}):
        with pytest.raises(Exception, match="no text above|Unknown digest"):
            _call(settings, "memory_feedback", memory_id="mem-a", slice_id="mem-a#_overview",
                  signal="contradicted", **arguments, **EVIDENCE)
    assert load_feedback_rollups(settings) == {}


@pytest.mark.parametrize(
    "damage",
    ["{bad json", "[]", "7", "null", b"\xff", '{"at": 1}', "{at}", '{"at": "{at}", "states": 7}',
     '{"at": "{at}", "states": {"x": ["contradicted"]}}'],
)
def test_damaged_feedback_states_are_computed_again(settings: Settings, damage: Any) -> None:
    _note(settings, "## Sec\n\nPort 1.")
    record_feedback(settings, target_id="mem-a", slice_id="sec", outcome="contradicted",
                    evidence="ci/1")
    (before,) = load_feedback_rollups(settings).values()
    if isinstance(damage, str):
        damage = damage.replace("{at}", before.last_updated)
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        connection.execute("UPDATE feedback_rollups SET hash_states = ?", (damage,))
    service = MemoryService(settings)
    assert service.sync().ok
    assert "contradiction" in str(service.recall("mem-a").warnings)
    assert "Port 1." not in _call(settings, "memory_briefing", scope="work")["content"]
    assert _read(settings, slice_id="sec")["contradicted"] is True
    (after,) = load_feedback_rollups(settings).values()
    assert after == before


@pytest.mark.parametrize("heading", ["Overview", "Other"])
def test_no_write_uses_the_preface_id_for_a_section(settings: Settings, heading: str) -> None:
    path = _note(settings, f"The pump port is 1.\n\n## {heading}\n\nPort 2.")
    before = path.read_bytes()
    with pytest.raises(Exception, match="needs an existing section"):
        _call(settings, "memory_remember", topic="A", claim="Port 3.", mode="supersede",
              supersedes_slice_id="mem-a#_overview")
    assert path.read_bytes() == before
    result = _call(settings, "memory_remember", topic="A", claim="Port 3.", mode="replace",
                   slice_id="mem-a#_overview")
    assert "preface is never replaced" in result["notes"][0]
    note = _read(settings)
    assert note["preface"]["slice_id"] == "mem-a#_overview"
    assert [part["slice_id"] for part in note["slices"]][1] == result["slice_id"] != "mem-a#_overview"
    assert "Port 2." in note["content"] and "The pump port is 1." in note["content"]


def test_dream_never_replaces_a_symbolic_link(settings: Settings) -> None:
    generate_global_memory_index(settings, write=True)
    link = settings.memory_root / "MEMORY.md"
    generated = settings.memory_root.parent / "elsewhere.md"
    link.rename(generated)
    link.symlink_to(generated)
    before = generated.read_bytes()
    _note(settings, "Port 1.", name="B", memory_id="mem-b")
    report = run_dream(settings, dry_run=False)
    assert report.warnings and link.is_symlink() and generated.read_bytes() == before


def test_dream_keeps_a_link_without_a_target_that_appears_during_the_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = settings.memory_root / "MEMORY.md"
    real_inspect = dream.inspect_vault

    def link_then_inspect(root: Path) -> dict[str, Any]:
        result = real_inspect(root)
        link.symlink_to(root / "absent.md")
        return result

    monkeypatch.setattr(dream, "inspect_vault", link_then_inspect)
    report = run_dream(settings, dry_run=False)
    assert not report.ok and link.is_symlink()


def test_a_newer_mark_survives_the_repair_of_old_feedback_rows(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process repairs the row and adds a mark between the first read and the lock."""
    _note(settings, "## Sec\n\nPort 1.")
    record_feedback(settings, target_id="mem-a", slice_id="sec", outcome="contradicted",
                    evidence="ci/1")
    with sqlite3.connect(feedback_db_path(settings)) as connection:
        connection.execute("UPDATE feedback_rollups SET hash_states = NULL")
    real_stale = feedback._stale_rollups
    first = [True]

    def stale_then_mark(connection: sqlite3.Connection) -> list[tuple[str, str, str]]:
        rows = real_stale(connection)
        if first:
            first.clear()
            record_feedback(settings, target_id="mem-a", slice_id="sec", outcome="validated",
                            evidence="ci/2")
        return rows

    monkeypatch.setattr(feedback, "_stale_rollups", stale_then_mark)
    init_feedback_db(settings)
    assert first == []
    assert not _read(settings, slice_id="sec").get("contradicted")
    (rollup,) = load_feedback_rollups(settings).values()
    assert rollup.validated_episodes == 1
