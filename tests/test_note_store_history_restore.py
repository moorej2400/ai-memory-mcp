"""Tests for unified note write path, per-note history, undo, section dates,
text-tied feedback marks, and conflict safety."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import dream as dream_module
from ai_memory_mcp import note_store
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.dream import rollback_dream, run_dream
from ai_memory_mcp.feedback import (
    is_contradiction_active,
    load_feedback_rollups,
    note_body_hash,
    record_feedback,
)
from ai_memory_mcp.index import build_index, current_index_path
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import (
    parse_markdown_slices,
    read_memory_note,
    remember_slice,
    restore_memory_note,
)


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


def _sample_note(memory_id: str, title: str, body: str, *, nl: str = "\n") -> str:
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "record_type: note",
        "domain: work",
        "status: active",
        "created: 2026-01-01",
        "updated: 2026-01-01",
        "provenance:",
        "  - source: test",
        "    reference: synthetic:1",
        "    verified: 2026-01-01",
        "---",
        "",
        f"# {title}",
        "",
        body,
    ]
    return nl.join(lines) + nl


# ---------------------------------------------------------------------------
# Point 1: Exact byte preservation (CRLF, BOM, FF, U+2028, U+0085, no final NL)
# ---------------------------------------------------------------------------


def test_section_edit_preserves_crlf_bom_special_chars_and_missing_final_newline(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "ExactBytes.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    special = "Keep\x0cform-feed and\u2028line-sep and\u0085nel intact."
    raw_text = (
        "---\r\n"
        "schema_version: 2\r\n"
        "memory_id: mem-exact-bytes\r\n"
        "title: Exact Bytes\r\n"
        "type: memory\r\n"
        "record_type: note\r\n"
        "domain: work\r\n"
        "status: active\r\n"
        "created: 2026-01-01\r\n"
        "updated: 2026-01-01\r\n"
        "provenance:\r\n"
        "  - source: test\r\n"
        "    reference: synthetic:bytes\r\n"
        "    verified: 2026-01-01\r\n"
        "---\r\n\r\n"
        "# Exact Bytes\r\n\r\n"
        "## Untouched\r\n\r\n"
        f"{special}\r\n\r\n"
        "## Editable\r\n\r\n"
        "Old value"
    )
    original_bytes = b"\xef\xbb\xbf" + raw_text.encode("utf-8")
    note_path.write_bytes(original_bytes)

    read_edit = read_memory_note(
        settings, memory_id="mem-exact-bytes", slice_id="mem-exact-bytes#editable"
    )
    res = remember_slice(
        settings,
        topic="Exact Bytes",
        heading="Editable",
        claim="New value",
        slice_id=read_edit["slice_id"],
        expected_sha256=read_edit["slice_sha256"],
        mode="replace",
    )
    assert res["applied"] is True
    assert res["slice_id"] == "mem-exact-bytes#editable"
    assert len(res["slice_sha256"]) == 64

    after_bytes = note_path.read_bytes()
    assert after_bytes.startswith(b"\xef\xbb\xbf")
    after_text = after_bytes[3:].decode("utf-8")
    # No bare LF anywhere; every line ending stays CRLF; no trailing newline added.
    assert "\r\n" in after_text
    assert "\n" not in after_text.replace("\r\n", "")
    assert not after_text.endswith(("\r\n", "\n", "\r"))
    # Exact special characters inside the untouched section remain byte-for-byte.
    assert special in after_text
    today = date.today().isoformat()
    untouched_prefix = raw_text.split("## Editable")[0].replace(
        "updated: 2026-01-01", f"updated: {today}"
    )
    assert after_text.startswith(untouched_prefix)

    # Also verify append on CRLF note keeps CRLF everywhere.
    app = remember_slice(
        settings,
        topic="Exact Bytes",
        heading="Added",
        claim="Appended claim.",
        kind="fact",
        mode="append",
    )
    assert app["applied"] is True
    after_append = note_path.read_bytes()
    assert after_append.startswith(b"\xef\xbb\xbf")
    app_text = after_append[3:].decode("utf-8")
    assert "\n" not in app_text.replace("\r\n", "")
    assert special in app_text
    assert not app_text.endswith(("\r\n", "\n", "\r"))

    # History snapshot preserved the exact original bytes including BOM and CRLF.
    hist_dir = note_store.note_history_dir(settings.memory_root, "mem-exact-bytes")
    snaps = sorted(p for p in hist_dir.glob("*.md"))
    assert snaps[0].read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# Point 1: Real crash points + history failure refusal + concurrent writers
# ---------------------------------------------------------------------------


def test_write_refused_when_history_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    created = remember_slice(settings, topic="DiskFull", claim="Original claim.", kind="state")
    note_path = settings.memory_root / created["path"]
    before_bytes = note_path.read_bytes()

    def fail_history(*args: Any, **kwargs: Any) -> Any:
        raise OSError("simulated disk full during history fsync")

    monkeypatch.setattr(note_store, "_save_history_snapshot", fail_history)
    with pytest.raises(OSError, match="simulated disk full"):
        remember_slice(
            settings,
            topic="DiskFull",
            claim="Replacement claim.",
            kind="state",
            slice_id=created["slice_id"],
            expected_sha256=created["slice_sha256"],
            mode="replace",
        )
    assert note_path.read_bytes() == before_bytes


def test_crash_after_history_before_publish_keeps_old_note_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    created = remember_slice(settings, topic="CrashPoint", claim="Version one.", kind="state")
    note_path = settings.memory_root / created["path"]
    before_bytes = note_path.read_bytes()

    real_atomic = note_store.atomic_write_bytes

    def crash_on_note_publish(target: Path, data: bytes, *before: Any) -> None:
        if target.resolve() == note_path.resolve():
            raise RuntimeError("simulated power loss before os.replace")
        real_atomic(target, data, *before)

    monkeypatch.setattr(note_store, "atomic_write_bytes", crash_on_note_publish)
    with pytest.raises(RuntimeError, match="simulated power loss"):
        remember_slice(
            settings,
            topic="CrashPoint",
            claim="Version two.",
            kind="state",
            slice_id=created["slice_id"],
            expected_sha256=created["slice_sha256"],
            mode="replace",
        )
    # Old note is completely untouched; history already saved the old bytes safely.
    assert note_path.read_bytes() == before_bytes
    hist_dir = note_store.note_history_dir(settings.memory_root, created["memory_id"])
    snaps = list(hist_dir.glob("*.md"))
    assert len(snaps) == 1
    assert snaps[0].read_bytes() == before_bytes

    # Next real write does NOT duplicate the same old bytes in history twice in a row.
    monkeypatch.setattr(note_store, "atomic_write_bytes", real_atomic)
    res = remember_slice(
        settings,
        topic="CrashPoint",
        claim="Version two.",
        kind="state",
        slice_id=created["slice_id"],
        expected_sha256=created["slice_sha256"],
        mode="replace",
    )
    assert res["applied"] is True
    snaps_after = list(hist_dir.glob("*.md"))
    assert len(snaps_after) == 1


def test_two_concurrent_writers_one_wins_and_one_conflicts_cleanly(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    created = remember_slice(settings, topic="RaceNote", heading="Port", claim="Port 1000.", kind="state")
    sha = created["slice_sha256"]
    sid = created["slice_id"]

    def writer(val: str) -> dict[str, Any]:
        return remember_slice(
            settings,
            topic="RaceNote",
            heading="Port",
            claim=f"Port {val}.",
            kind="state",
            slice_id=sid,
            expected_sha256=sha,
            mode="replace",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(writer, "2000")
        f2 = pool.submit(writer, "3000")
        r1, r2 = f1.result(), f2.result()

    applied = [r for r in (r1, r2) if r["applied"] is True]
    rejected = [r for r in (r1, r2) if r["applied"] is False]
    assert len(applied) == 1
    assert len(rejected) == 1
    # Rejected writer receives the winner's current section text and cautious advice.
    assert rejected[0]["current_slice_content"] in {"Port 2000.", "Port 3000."}
    assert "Read current_slice_content first, then decide" in rejected[0]["reason"]


def test_manual_editor_change_is_saved_to_history_on_next_tool_write(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    created = remember_slice(settings, topic="ManualEdit", heading="Host", claim="host-a", kind="state")
    note_path = settings.memory_root / created["path"]
    manual_text = note_path.read_text(encoding="utf-8").replace("host-a", "host-manual")
    note_path.write_text(manual_text, encoding="utf-8")
    manual_bytes = note_path.read_bytes()

    cur = read_memory_note(settings, memory_id=created["memory_id"], slice_id=created["slice_id"])
    remember_slice(
        settings,
        topic="ManualEdit",
        heading="Host",
        claim="host-b",
        kind="state",
        slice_id=created["slice_id"],
        expected_sha256=cur["slice_sha256"],
        mode="replace",
    )
    hist = read_memory_note(settings, memory_id=created["memory_id"], history=True)
    assert hist["history_count"] == 1
    saved = read_memory_note(
        settings, memory_id=created["memory_id"], version=hist["versions"][0]["version"]
    )
    assert saved["content"].encode("utf-8") == manual_bytes


# ---------------------------------------------------------------------------
# Point 1 (dream): refuses apply on vault errors, rollback survives mid-demotion crash
# ---------------------------------------------------------------------------


def test_dream_refuses_apply_when_own_check_found_errors(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    broken = settings.memory_root / "Notes" / "Broken.md"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_text("# Broken note with no frontmatter\n", encoding="utf-8")
    good = settings.memory_root / "Notes" / "Good.md"
    good.write_text(_sample_note("mem-good", "Good", "## Info\nValid note."), encoding="utf-8")

    report = run_dream(settings, dry_run=False, scopes=["work"])
    assert report.ok is False
    assert report.stage5_applied is False
    assert any("Apply refused" in err for err in report.errors)
    assert not (settings.memory_root / "MEMORY.md").exists()


def test_dream_rollback_works_after_crash_between_demotion_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    placeholder = settings.memory_root / "Notes" / "EmptyNote.md"
    placeholder.parent.mkdir(parents=True, exist_ok=True)
    orig_content = _sample_note(
        "mem-empty-crash",
        "Empty Note",
        "No transcript or durable memory was available for this meeting.",
    )
    placeholder.write_text(orig_content, encoding="utf-8")
    orig_bytes = placeholder.read_bytes()

    # Simulate crash right after demoted copy is written, before original is archived.
    real_archive = dream_module.archive_note
    calls = {"archive": 0}

    def crash_on_second_step(*args: Any, action: str, **kwargs: Any) -> None:
        if action == "dream-archive":
            calls["archive"] += 1
            raise RuntimeError("simulated crash between demotion write and remove")
        real_archive(*args, action=action, **kwargs)

    monkeypatch.setattr(dream_module, "archive_note", crash_on_second_step)
    report = run_dream(settings, dry_run=False, apply_demotions=True)
    assert calls["archive"] == 1
    assert report.ok is False
    assert report.stage5_applied is False
    # Restore the real function and verify auto-rollback or explicit rollback recovers cleanly.
    monkeypatch.setattr(dream_module, "archive_note", real_archive)
    rb = rollback_dream(settings, report.run_id)
    assert rb["ok"] is True, rb
    assert placeholder.read_bytes() == orig_bytes
    assert not (settings.memory_root / "Archive" / "Demoted" / "Notes" / "EmptyNote.md").exists()


# ---------------------------------------------------------------------------
# Point 2 & 3: History isolation, deduplication, legacy .history/<id>.md, read API
# ---------------------------------------------------------------------------


def test_different_memory_ids_never_share_history_folder() -> None:
    a = note_store.note_history_folder_name("mem/a")
    b = note_store.note_history_folder_name("mem-a")
    c = note_store.note_history_folder_name("mem:a")
    assert len({a, b, c}) == 3


def test_history_keeps_secrets_unindexed_and_reads_legacy_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    secret_val = "ghp_" + "1234567890abcdef" * 2 + "1234"
    s1 = remember_slice(
        settings,
        topic="CredsNote",
        heading="Token",
        claim=f"Token is {secret_val}",
        kind="state",
    )
    # Pre-seed an existing legacy .history/<id>.md file.
    legacy_file = settings.memory_root / ".history" / f"{s1['memory_id']}.md"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_text(
        "## 2025-01-01T00:00:00Z replace mem-credsnote#token\n\n"
        "- timestamp: 2025-01-01T00:00:00Z\n"
        "- note: Notes/CredsNote.md\n"
        "- slice_id: mem-credsnote#token\n"
        "- old_sha256: " + ("a" * 64) + "\n"
        "- new_sha256: " + ("b" * 64) + "\n\n"
        "~~~~markdown\n## Token\n\nLegacy token value\n~~~~\n\n",
        encoding="utf-8",
    )

    s2 = remember_slice(
        settings,
        topic="CredsNote",
        heading="Token",
        claim="Token rotated out.",
        kind="state",
        slice_id=s1["slice_id"],
        expected_sha256=s1["slice_sha256"],
        mode="replace",
    )
    assert s2["applied"] is True

    normal = _call(settings, "memory_read", identity=s1["memory_id"])
    assert normal["history_count"] == 2

    hist = _call(settings, "memory_read", identity=s1["memory_id"], history=True, history_limit=1)
    assert hist["truncated"] is True
    assert hist["history_count"] == 2
    assert len(hist["versions"]) == 1

    hist_all = _call(settings, "memory_read", identity=s1["memory_id"], history=True)
    assert hist_all["truncated"] is False
    assert len(hist_all["versions"]) == 2
    # Newest first: new snapshot before legacy 2025 entry.
    assert hist_all["versions"][0]["legacy"] is False
    assert hist_all["versions"][1]["legacy"] is True

    # Exact secret text is preserved verbatim in history.
    v0 = _call(
        settings,
        "memory_read",
        identity=s1["memory_id"],
        version=hist_all["versions"][0]["version"],
    )
    assert secret_val in v0["content"]

    # Legacy entry is readable too.
    v_leg = _call(
        settings,
        "memory_read",
        identity=s1["memory_id"],
        version=hist_all["versions"][1]["version"],
    )
    assert "Legacy token value" in v_leg["content"]

    # History never enters the index or recall.
    build_index(settings, force=True)
    idx = current_index_path(settings)
    assert idx is not None
    import sqlite3

    with sqlite3.connect(idx) as conn:
        paths = [r[0] for r in conn.execute("SELECT path FROM documents")]
        chunks = " ".join(r[0] for r in conn.execute("SELECT text FROM chunks"))
    assert not any(".history" in p for p in paths)
    assert secret_val not in chunks


# ---------------------------------------------------------------------------
# Point 4: memory_restore (full note, section, undo-of-undo, refusals)
# ---------------------------------------------------------------------------


def test_memory_restore_section_undo_of_undo_and_refusals(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="ServicePorts", heading="HTTP", claim="HTTP port 8080.", kind="state")
    s2 = remember_slice(settings, topic="ServicePorts", heading="Metrics", claim="Metrics port 9090.", kind="fact", mode="append")
    mid = s1["memory_id"]

    # Replace HTTP with wrong value.
    r_bad = remember_slice(
        settings,
        topic="ServicePorts",
        heading="HTTP",
        claim="HTTP port 1234.",
        kind="state",
        slice_id=s1["slice_id"],
        expected_sha256=s1["slice_sha256"],
        mode="replace",
    )
    assert r_bad["applied"] is True

    hist = _call(settings, "memory_read", identity=mid, history=True)
    ver_before_bad = hist["versions"][0]["version"]
    ver_before_metrics = hist["versions"][1]["version"]
    cur_note = _call(settings, "memory_read", identity=mid)

    # Refuse when section did not exist in the requested older version.
    with pytest.raises(Exception, match="did not exist"):
        _call(
            settings,
            "memory_restore",
            identity=mid,
            version=ver_before_metrics,
            slice_id=s2["slice_id"],
            expected_sha256=cur_note["doc_sha256"],
        )

    # Refuse on stale expected_sha256.
    with pytest.raises(Exception, match="memory_read"):
        _call(
            settings,
            "memory_restore",
            identity=mid,
            version=ver_before_bad,
            slice_id=s1["slice_id"],
            expected_sha256="0" * 64,
        )

    # Restore only the HTTP section; Metrics stays untouched.
    restored = _call(
        settings,
        "memory_restore",
        identity=mid,
        version=ver_before_bad,
        slice_id=s1["slice_id"],
        expected_sha256=cur_note["doc_sha256"],
    )
    assert restored["applied"] is True
    assert restored["changed"] is True
    after_restore = _call(settings, "memory_read", identity=mid)
    assert "HTTP port 8080." in after_restore["content"]
    assert "Metrics port 9090." in after_restore["content"]

    # Undo can also be undone (the pre-restore version was recorded in history).
    hist2 = _call(settings, "memory_read", identity=mid, history=True)
    pre_restore_ver = hist2["versions"][0]["version"]
    undone = _call(
        settings,
        "memory_restore",
        identity=mid,
        version=pre_restore_ver,
        slice_id=s1["slice_id"],
        expected_sha256=after_restore["doc_sha256"],
    )
    assert undone["applied"] is True
    after_undo = _call(settings, "memory_read", identity=mid)
    assert "HTTP port 1234." in after_undo["content"]

    # Refuse if a history snapshot would change memory_id.
    hist_dir = note_store.note_history_dir(settings.memory_root, mid)
    bad_snap = hist_dir / "20260101T000000000000Z-deadbeef1234.md"
    bad_snap.write_text(_sample_note("mem-other-id", "Other", "## X\nText."), encoding="utf-8")
    with (hist_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "version": "20260101T000000000000Z-deadbeef1234",
                    "file": bad_snap.name,
                    "time": "2026-01-01T00:00:00.000000Z",
                    "before_sha256": "0" * 64,
                    "after_sha256": "1" * 64,
                    "action": "test",
                    "section_id": None,
                    "path": "Notes/ServicePorts.md",
                    "summary": "tampered id",
                }
            )
            + "\n"
        )
    with pytest.raises(Exception, match="memory_id"):
        _call(
            settings,
            "memory_restore",
            identity=mid,
            version="20260101T000000000000Z-deadbeef1234",
            expected_sha256=after_undo["doc_sha256"],
        )


# ---------------------------------------------------------------------------
# Point 5: Section updated=YYYY-MM-DD (UTC), invalid -> None, untouched unchanged
# ---------------------------------------------------------------------------


def test_section_updated_date_written_parsed_and_untouched_sections_kept(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    note_path = settings.memory_root / "Notes" / "Dates.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        _sample_note(
            "mem-dates",
            "Dates",
            "## Old Section\n\nStill here.\n\n"
            "## Bad Date\n"
            "%% slice: id=mem-dates#bad-date kind=fact status=active updated=not-a-date %%\n\n"
            "Bad date body.\n\n"
            "## Good Date\n"
            "%% slice: id=mem-dates#good-date kind=fact status=active updated=2025-07-04 %%\n\n"
            "Good date body.",
        ),
        encoding="utf-8",
    )
    slices_before = parse_markdown_slices(
        "mem-dates", "Dates", note_path.read_text(encoding="utf-8").split("---\n\n", 1)[1]
    )
    by_id = {s.slice_id: s for s in slices_before}
    assert by_id["mem-dates#old-section"].updated is None
    assert by_id["mem-dates#bad-date"].updated is None
    assert by_id["mem-dates#good-date"].updated == "2025-07-04"

    res = remember_slice(
        settings,
        topic="Dates",
        heading="Fresh",
        claim="Fresh claim.",
        kind="fact",
        mode="append",
    )
    assert res["applied"] is True
    today = date.today().isoformat()
    after = read_memory_note(settings, memory_id="mem-dates")
    after_by_id = {s["slice_id"]: s for s in after["slices"]}
    assert after_by_id["mem-dates#fresh"]["updated"] == today
    assert after_by_id["mem-dates#old-section"]["updated"] is None
    assert after_by_id["mem-dates#bad-date"]["updated"] is None
    assert after_by_id["mem-dates#good-date"]["updated"] == "2025-07-04"


# ---------------------------------------------------------------------------
# Point 6: Marks belong strictly to text + content_sha256 + trailing blank lines
# ---------------------------------------------------------------------------


def test_marks_belong_to_exact_text_return_on_restore_and_clear_on_validate(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="AlphaConfig", heading="Mode", claim="Mode is A.", kind="state")
    mid = s1["memory_id"]
    sid = s1["slice_id"]
    hash_a = s1["slice_sha256"]

    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)
    # Contradict text A.
    record_feedback(
        settings,
        target_id=mid,
        slice_id=sid,
        outcome="contradicted",
        evidence="ci/run-1.log",
        session_id="s1",
        now=t0,
    )
    read_a = read_memory_note(settings, memory_id=mid, slice_id=sid)
    assert read_a.get("contradicted") is True

    # Change to text B: mark for A must NOT apply to B.
    s2 = remember_slice(
        settings,
        topic="AlphaConfig",
        heading="Mode",
        claim="Mode is B.",
        kind="state",
        slice_id=sid,
        expected_sha256=hash_a,
        mode="replace",
    )
    hash_b = s2["slice_sha256"]
    assert hash_b != hash_a
    read_b = read_memory_note(settings, memory_id=mid, slice_id=sid)
    assert not read_b.get("contradicted")

    # Validate text B.
    record_feedback(
        settings,
        target_id=mid,
        slice_id=sid,
        outcome="validated",
        evidence="ci/run-2.log",
        session_id="s2",
        now=t0 + timedelta(days=2),
    )
    rollups = load_feedback_rollups(settings)
    assert rollups[(mid, sid)].hash_states[hash_b] == ["confirmed", 1]
    assert is_contradiction_active(rollups[(mid, sid)], hash_b) is False

    # Restore text A: its contradicted mark MUST come back even though B was validated in between.
    hist = read_memory_note(settings, memory_id=mid, history=True)
    restore_memory_note(
        settings,
        identity=mid,
        version=hist["versions"][0]["version"],
        slice_id=sid,
        expected_sha256=read_b["doc_sha256"],
    )
    read_a_again = read_memory_note(settings, memory_id=mid, slice_id=sid)
    assert read_a_again["slice_sha256"] == hash_a
    assert read_a_again.get("contradicted") is True

    # A later validated for text A clears contradicted for text A.
    record_feedback(
        settings,
        target_id=mid,
        slice_id=sid,
        outcome="validated",
        evidence="ci/run-3.log",
        session_id="s3",
        now=t0 + timedelta(days=4),
    )
    read_a_cleared = read_memory_note(settings, memory_id=mid, slice_id=sid)
    assert not read_a_cleared.get("contradicted")


def test_memory_feedback_content_sha256_stale_and_unknown(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    s1 = remember_slice(settings, topic="DigestMark", heading="Port", claim="Port 5000.", kind="state")
    mid = s1["memory_id"]
    sid = s1["slice_id"]
    hash_old = s1["slice_sha256"]

    # Update to new text.
    s2 = remember_slice(
        settings,
        topic="DigestMark",
        heading="Port",
        claim="Port 6000.",
        kind="state",
        slice_id=sid,
        expected_sha256=hash_old,
        mode="replace",
    )
    hash_new = s2["slice_sha256"]

    # Agent marks the OLD digest it read: stored against hash_old, NOT hash_new, and reply says so.
    reply = _call(
        settings,
        "memory_feedback",
        memory_id=mid,
        slice_id=sid,
        signal="contradicted",
        evidence_uri="src/cfg.py:12",
        content_sha256=hash_old,
    )
    assert reply["applied_to_current_text"] is False
    assert reply["recorded_content_hash"] == hash_old
    assert "earlier text" in reply["note"]

    # Current text is NOT contradicted, while old text IS contradicted.
    rollups = load_feedback_rollups(settings)
    assert is_contradiction_active(rollups[(mid, sid)], hash_new) is False
    assert is_contradiction_active(rollups[(mid, sid)], hash_old) is True

    # Unknown digest stores nothing and returns an error.
    with pytest.raises(Exception, match="Unknown digest"):
        _call(
            settings,
            "memory_feedback",
            memory_id=mid,
            slice_id=sid,
            signal="validated",
            evidence_uri="src/cfg.py:12",
            content_sha256="f" * 64,
        )
    rollups_after = load_feedback_rollups(settings)
    assert is_contradiction_active(rollups_after[(mid, sid)], hash_new) is False


def test_slice_hash_does_not_depend_on_trailing_blank_lines() -> None:
    a = parse_markdown_slices("mem-bl", "Blank", "## Sec\n\nBody text.\n")
    b = parse_markdown_slices("mem-bl", "Blank", "## Sec\n\nBody text.\n\n\n\n")
    assert a[0].slice_sha256 == b[0].slice_sha256


# ---------------------------------------------------------------------------
# Measured bug fix: every remember_slice result has slice_id & slice_sha256
# ---------------------------------------------------------------------------


def test_every_remember_slice_result_has_slice_id_and_slice_sha256(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    # 1. Brand-new note creation
    r_new = remember_slice(settings, topic="FreshNote", heading="Rule", claim="Rule one.", kind="fact")
    assert r_new["slice_id"] == "mem-freshnote#rule"
    assert len(r_new["slice_sha256"]) == 64

    # 2. Idempotent repeat on new note
    r_idem = remember_slice(settings, topic="FreshNote", heading="Rule", claim="Rule one.", kind="fact")
    assert r_idem["changed"] is False
    assert r_idem["slice_id"] == r_new["slice_id"]
    assert r_idem["slice_sha256"] == r_new["slice_sha256"]

    # 3. Heading-less note that gets its first normal section appended
    plain = settings.memory_root / "Notes" / "Headingless.md"
    plain.parent.mkdir(parents=True, exist_ok=True)
    plain.write_text(_sample_note("mem-headingless", "Headingless", "Plain preface body."), encoding="utf-8")
    r_plain = remember_slice(
        settings,
        topic="Headingless",
        heading="Added",
        claim="First real section.",
        kind="state",
    )
    assert r_plain["applied"] is True
    assert r_plain["slice_id"] == "mem-headingless#added"
    assert len(r_plain["slice_sha256"]) == 64

    # 4. Rejected replace also carries slice_id and slice_sha256
    r_rej = remember_slice(
        settings,
        topic="Headingless",
        heading="Added",
        claim="Changed text.",
        kind="state",
        mode="replace",
    )
    assert r_rej["applied"] is False
    assert r_rej["slice_id"] == r_plain["slice_id"]
    assert r_rej["slice_sha256"] == r_plain["slice_sha256"]
    assert r_rej["current_slice_content"] == "First real section."
    assert "Read current_slice_content first, then decide" in r_rej["reason"]
