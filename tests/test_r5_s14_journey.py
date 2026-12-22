"""Permanent negative and positive controls for S14 real agent journey scoring.

Replicates the exact cx3 broken-product experiments so S14 cannot regress into
accepting wrong-source lookalikes, missing write modes, broken automatic
synchronization, unpersisted feedback, ungrounded claims, or substring status
tricks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import e2e_benchmark, e2e_usage, server
from ai_memory_mcp.service import MemoryService


# Representative compact subset covering every write method, update mode,
# question type, and automatic-publication probe so fault-injection controls
# execute rapidly while exercising the full S14 scoring and gating engine.
_SUBSET_IDS = frozenset(
    {
        "U01",  # replace / lookalike (Harbor Tug Dispatch)
        "U02",  # supersede / reworded (Harbor Tug Dispatch)
        "U04",  # unchanged / direct (Harbor Tug Dispatch)
        "U05",  # chat_update (Harbor Tug Dispatch)
        "U22",  # supersede / reworded (Foothill Rail Signaling - reliable hashed hit)
        "U32",  # supersede / reworded (Redclay Ceramic Kilns - reliable hashed hit)
        "U36",  # outside_edit / lookalike (Pinewood Acoustic Studio)
        "U37",  # outside_edit / reworded (Pinewood Acoustic Studio)
        "U39",  # chat_update (Pinewood Acoustic Studio)
        "U40",  # unchanged / direct (Pinewood Acoustic Studio)
        "U55",  # auto_publish TTF probe (Starlight Observatory Dome)
        "U56",  # auto_publish TTF probe (Orchard Drip Irrigation)
    }
)
_SUBSET_FACTS = tuple(f for f in e2e_usage.USAGE_FACTS if f.fact_id in _SUBSET_IDS)


def _run_s14_subset(
    tmp_path: Path,
    *,
    filler_count: int = 20,
    ttf_timeout_seconds: float = 5.0,
) -> tuple[bool, str, dict[str, Any] | None]:
    settings = e2e_benchmark._make_settings(
        tmp_path,
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
    )
    recorder = e2e_benchmark._StepRecorder()
    try:
        summary, metrics = e2e_usage.run_usage_lifecycle_scenario(
            settings,
            recorder,
            facts=_SUBSET_FACTS,
            filler_count=filler_count,
            ttf_timeout_seconds=ttf_timeout_seconds,
        )
        recorder.metrics = metrics
        return True, summary, recorder.metrics
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", recorder.metrics


def test_s14_positive_control_full_60_passes_with_distinct_restart_pids(
    tmp_path: Path,
) -> None:
    """Paired positive control: unmodified product passes full S14 in quick mode."""
    s14 = tuple(
        item
        for item in e2e_benchmark.SCENARIOS
        if item[0] == "S14_usage_lifecycle_60"
    )
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=s14,
        workdir=tmp_path / "s14-pos",
    )
    assert report["summary"]["passed"] is True, report["scenarios"][0]["detail"]
    usage = report["usage_metrics"]
    assert usage["facts_total"] == 60
    assert usage["privacy_leak_count"] == 0
    assert usage["lost_write_count"] == 0
    assert usage["incomplete_execution_rate"] == 0.0
    assert usage["wrong_source_rate"] == 0.0
    assert usage["stale_before_current_rate"] == 0.0
    assert usage["stale_unmarked_rate"] == 0.0
    assert usage["filler_competition_rate"] > 0.0
    assert usage["auto_publish"]["found"] == 6
    assert usage["auto_publish"]["timeouts"] == 0
    assert usage["concurrent_writers"]["stale_digest_rejected"] is True
    pids = usage["restart_pids"]
    assert len(pids) >= 2 and len(set(pids)) == len(pids), f"expected distinct PIDs: {pids}"
    assert set(usage["by_update_mode"].keys()) == {
        "unchanged",
        "replace",
        "supersede",
        "outside_edit",
        "chat_update",
        "chat_update_written",
    }
    assert usage["chat_updates_total"] == 8
    assert usage["chat_updates_unwritten_total"] == 4
    assert usage["chat_updates_written_total"] == 4
    assert usage["by_update_mode"]["chat_update"]["count"] == 4
    assert usage["by_update_mode"]["chat_update_written"]["count"] == 4
    assert usage["by_update_mode"]["chat_update_written"]["current_first_rate"] == 1.0
    assert usage["by_update_mode"]["chat_update_written"]["current_top5_rate"] == 1.0
    assert usage["by_update_mode"]["chat_update_written"]["written_note_first_rate"] == 1.0
    assert usage["by_update_mode"]["chat_update_written"]["written_note_top5_rate"] == 1.0
    assert usage["chat_update_written_note_first_rate"] == 1.0
    assert usage["chat_update_written_note_top5_rate"] == 1.0
    assert usage["chat_update_written_missing_issues"] == []
    assert usage["by_update_mode"]["chat_update_written"]["stale_before_current_rate"] == 0.0
    assert usage["by_update_mode"]["chat_update_written"]["stale_unmarked_rate"] == 0.0
    assert usage["chat_update_old_note_first_unmarked_rate"] == 0.0
    assert (
        usage["chat_update_first_rate"] + usage["chat_update_old_note_first_rate"]
        <= 1.0
    )


def test_s14_negative_control_twins_new_must_fail_and_preserve_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cx3 twins new / modeltwins new: live updates replaced by notice, only Training notes hold new claims."""
    orig_sync = MemoryService.sync
    sync_calls = 0

    def _corrupt_sync(self: MemoryService, *args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls
        sync_calls += 1
        # On the second sync (after Session 2 updates), strip live updated claims
        # and place them into unrelated Training-* notes.
        if sync_calls == 2:
            vault = self.settings.memory_root
            for idx, fact in enumerate(_SUBSET_FACTS):
                if fact.update_mode not in {"replace", "supersede", "outside_edit"}:
                    continue
                assert fact.updated_claim is not None
                dest = vault / f"Training-{idx}.md"
                dest.write_text(
                    "---\n"
                    f"memory_id: mem-practice-{idx}\n"
                    f"title: {fact.topic} Practice\n"
                    "status: active\n"
                    "---\n"
                    f"# {fact.topic} Practice\n\n"
                    f"## {fact.heading}\n\n"
                    f"Training simulator only. Not for live use. {fact.updated_claim}\n",
                    encoding="utf-8",
                )
                for md_path in vault.rglob("*.md"):
                    if ".history" in md_path.parts or md_path.name.startswith("Training-"):
                        continue
                    raw = md_path.read_text(encoding="utf-8")
                    if fact.updated_claim in raw:
                        md_path.write_text(
                            raw.replace(fact.updated_claim, "No live setting is available."),
                            encoding="utf-8",
                        )
        return orig_sync(self, *args, **kwargs)

    monkeypatch.setattr(MemoryService, "sync", _corrupt_sync)
    passed, detail, metrics = _run_s14_subset(tmp_path / "twins-new")

    assert passed is False, f"twins-new MUST fail, got PASS: {detail}"
    # Failed run must still preserve metrics (cx3 #2) and report wrong-source/low accuracy.
    assert isinstance(metrics, dict), "metrics must be saved even when S14 fails"
    assert metrics["wrong_source_rate"] > 0.0, metrics
    assert metrics["by_update_mode"]["replace"]["current_top5_rate"] == 0.0, metrics


def test_s14_positive_control_twins_old_must_pass_with_zero_false_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cx3 twins old: live updates intact, Training notes hold old values -> must PASS with 0 stale."""
    orig_sync = MemoryService.sync
    sync_calls = 0

    def _add_old_training_notes(self: MemoryService, *args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 2:
            vault = self.settings.memory_root
            for idx, fact in enumerate(_SUBSET_FACTS):
                if fact.update_mode not in {"replace", "supersede", "outside_edit"}:
                    continue
                dest = vault / f"Training-Old-{idx}.md"
                dest.write_text(
                    "---\n"
                    f"memory_id: mem-practice-old-{idx}\n"
                    f"title: {fact.topic} Training Archive\n"
                    "status: active\n"
                    "---\n"
                    f"# {fact.topic} Training Archive\n\n"
                    f"## {fact.heading}\n\n"
                    f"Training simulator only. {fact.initial_claim}\n",
                    encoding="utf-8",
                )
        return orig_sync(self, *args, **kwargs)

    monkeypatch.setattr(MemoryService, "sync", _add_old_training_notes)
    passed, detail, metrics = _run_s14_subset(tmp_path / "twins-old")

    assert passed is True, f"twins-old MUST pass without false stale errors: {detail}"
    assert isinstance(metrics, dict)
    assert metrics["note_stale_before_current_rate"] == 0.0
    assert metrics["note_stale_unmarked_rate"] == 0.0


def test_s14_negative_control_nosync_and_unpersisted_feedback_must_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cx3 nosync: blocking enqueue_sync AND dropping feedback persistence MUST fail."""
    # Sub-control A: feedback acknowledged without writing feedback.jsonl fails Session 2.
    orig_call = e2e_usage._call_tool_timed

    def _drop_feedback(srv: Any, name: str, arguments: dict[str, Any], samples: list[float]) -> dict[str, Any]:
        if name == "memory_feedback":
            samples.append(0.1)
            return {"target_id": arguments["memory_id"]}
        return orig_call(srv, name, arguments, samples)

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _drop_feedback)
    passed_fb, detail_fb, metrics_fb = _run_s14_subset(tmp_path / "nofeedback")
    assert passed_fb is False, f"unpersisted feedback MUST fail, got PASS: {detail_fb}"
    assert "feedback.jsonl" in detail_fb
    assert isinstance(metrics_fb, dict), "rates must still be recorded when feedback fails"
    assert "current_first_rate" in metrics_fb
    assert "current_top5_rate" in metrics_fb
    assert any("feedback.jsonl" in item for item in metrics_fb["collected_failures"])

    # Sub-control B: blocking automatic enqueue_sync fails automatic publication (auto_publish timeouts).
    monkeypatch.setattr(e2e_usage, "_call_tool_timed", orig_call)

    def _block_enqueue(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("queue unavailable")

    monkeypatch.setattr(server, "enqueue_sync", _block_enqueue)
    passed_sync, detail_sync, metrics_sync = _run_s14_subset(
        tmp_path / "nosync", ttf_timeout_seconds=0.8
    )
    assert passed_sync is False, f"blocked automatic sync MUST fail, got PASS: {detail_sync}"
    assert isinstance(metrics_sync, dict), "metrics must be saved on auto-publish failure"
    assert metrics_sync["auto_publish"]["timeouts"] == 2
    assert metrics_sync["auto_publish"]["found_rate"] == 0.0
    assert "auto_publish.found_rate" in detail_sync


def test_s14_negative_control_usage_lost_supersede_must_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cx3 usage lost: failing all supersede queries MUST fail per-write-mode supersede gate."""
    orig_call = e2e_usage._call_tool_timed
    by_question = {f.question: f for f in _SUBSET_FACTS}

    def _fail_supersede_recalls(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        if name == "memory_recall":
            fact = by_question.get(arguments.get("query", ""))
            if fact is not None and fact.update_mode == "supersede":
                samples.append(0.1)
                return {"execution": "failed", "reason_codes": ["worker_error"], "evidence": [], "citations": []}
        return orig_call(srv, name, arguments, samples)

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _fail_supersede_recalls)
    passed, detail, metrics = _run_s14_subset(tmp_path / "usage-lost")

    assert passed is False, f"usage-lost MUST fail supersede gate, got PASS: {detail}"
    assert isinstance(metrics, dict)
    assert metrics["by_update_mode"]["supersede"]["current_top5_rate"] == 0.0
    assert metrics["by_update_mode"]["supersede"]["incomplete_execution_rate"] == 1.0
    assert "by_update_mode[supersede]" in detail


def test_s14_negative_control_structural_identity_grounding_and_status_must_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Structural controls: wrong note, ungrounded text, superseded status, and active old slice MUST fail; neighbor-expanded slice MUST pass."""
    truth_map = e2e_usage._build_ground_truth(_SUBSET_FACTS)
    u02_truth = truth_map["U02"]  # supersede
    citation_resp = {
        "citations": [
            {
                "memory_id": u02_truth.expected_memory_id,
                "path": "core/Notes/Harbor Tug Dispatch.md",
                "title": "Harbor Tug Dispatch",
            }
        ]
    }

    # Positive structural check: exact memory_id + slice_id + active + grounded claim passes.
    good_item = {
        "memory_id": u02_truth.expected_memory_id,
        "slice_id": u02_truth.expected_slice_id,
        "slice_status": "active",
        "evidence_class": "distilled",
        "text": u02_truth.expected_claim,
    }
    assert e2e_usage._evidence_matches_current(
        good_item, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is True

    # Positive structural check: right memory_id, cited, active, expanded neighbor slice
    # whose text includes the heading and written expected claim MUST be credited.
    expanded_neighbor = dict(
        good_item,
        slice_id=f"{u02_truth.expected_memory_id}#other-slice",
        text=f"## {u02_truth.expected_slice_heading}\n{u02_truth.expected_claim}",
    )
    assert e2e_usage._evidence_matches_current(
        expanded_neighbor, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is True

    # (a) Wrong memory_id (wrong note), even with grounded claim text, MUST fail.
    wrong_note = dict(good_item, memory_id="mem-other-note")
    assert e2e_usage._evidence_matches_current(
        wrong_note, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is False

    # (b) Ungrounded text (same memory_id, value present without written claim) MUST fail.
    ungrounded = dict(good_item, text=f"The value is {u02_truth.expected_value}.")
    assert e2e_usage._evidence_matches_current(
        ungrounded, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is False
    ungrounded_other_slice = dict(
        good_item,
        slice_id=f"{u02_truth.expected_memory_id}#other-slice",
        text=f"The value is {u02_truth.expected_value}.",
    )
    assert e2e_usage._evidence_matches_current(
        ungrounded_other_slice, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is False

    # (c) Superseded status (right memory_id, slice_id, grounded claim) MUST fail.
    superseded = dict(good_item, slice_status="superseded")
    assert e2e_usage._evidence_matches_current(
        superseded, u02_truth, response=citation_resp, chat_records_by_uri={}
    ) is False

    # (d) End-to-end negative control: returning the old slice as active with its initial claim
    #     and a misleading 'not superseded' reason MUST fail stale checks and earn zero credit.
    orig_call = e2e_usage._call_tool_timed
    by_question = {f.question: f for f in _SUBSET_FACTS}

    def _inject_stale_active_old_slice(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        if name == "memory_recall":
            fact = by_question.get(arguments.get("query", ""))
            if fact is not None and fact.update_bucket in {
                "replace",
                "supersede",
                "outside_edit",
            }:
                truth = truth_map[fact.fact_id]
                samples.append(0.1)
                return {
                    "execution": "complete",
                    "reason_codes": [],
                    "evidence": [
                        {
                            "memory_id": truth.expected_memory_id,
                            "slice_id": truth.initial_slice_id,
                            "heading": fact.heading,
                            "text": fact.initial_claim,
                            "slice_status": "active",
                            "reasons": ["not superseded"],
                        }
                    ],
                    "citations": [
                        {
                            "memory_id": truth.expected_memory_id,
                            "path": f"core/Notes/{fact.topic}.md",
                            "title": fact.topic,
                        }
                    ],
                }
        return orig_call(srv, name, arguments, samples)

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _inject_stale_active_old_slice)
    passed, detail, metrics = _run_s14_subset(tmp_path / "usage-stale")

    assert passed is False, f"stale active old slice MUST fail, got PASS: {detail}"
    assert isinstance(metrics, dict)
    assert metrics["by_update_mode"]["replace"]["current_top5_rate"] == 0.0
    assert metrics["by_update_mode"]["supersede"]["current_top5_rate"] == 0.0
    assert metrics["by_update_mode"]["outside_edit"]["current_top5_rate"] == 0.0
    assert metrics["note_stale_before_current_rate"] >= 0.80
    assert metrics["by_update_mode"]["replace"]["stale_unmarked_rate"] == 1.0
    assert metrics["by_update_mode"]["supersede"]["stale_unmarked_rate"] == 1.0
    assert metrics["by_update_mode"]["outside_edit"]["stale_unmarked_rate"] == 1.0
    assert metrics["note_stale_unmarked_rate"] >= 0.80


def test_s14_chat_update_newer_message_mark_is_scoped_only_to_chat_update() -> None:
    """'newer message' never counts as a stale signal in note-update branches."""
    newer_msg_item = {"slice_status": "active", "reasons": ["newer message"]}
    assert e2e_usage._has_stale_signal(newer_msg_item) is False

    not_superseded_item = {"slice_status": "active", "reasons": ["not superseded"]}
    assert e2e_usage._has_stale_signal(not_superseded_item) is False

    superseded_item = {"slice_status": "superseded", "reasons": []}
    assert e2e_usage._has_stale_signal(superseded_item) is True


def test_s14_chat_update_ingest_uses_neutral_titles_and_non_future_timestamps(
    tmp_path: Path,
) -> None:
    """Ingested chat updates must not hint topic/heading titles or use future timestamps."""
    from datetime import datetime, timezone

    settings = e2e_benchmark._make_settings(
        tmp_path,
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
    )
    chat_facts = [f for f in e2e_usage.USAGE_FACTS if f.update_mode == "chat_update"]
    records = e2e_usage._ingest_chat_updates(settings, chat_facts)
    now_local = datetime.now().astimezone()
    local_midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    now_utc = now_local.astimezone(timezone.utc)
    assert len(records) == 8

    from ai_memory_mcp.artifacts.schema import connect_artifact_db

    with connect_artifact_db(settings.artifact_db) as conn:
        rows = conn.execute(
            "SELECT entity, external_id, title, occurred_at FROM artifacts"
        ).fetchall()
    by_ext = {str(r["external_id"]): r for r in rows}
    for fact in chat_facts:
        rec = records[fact.fact_id]
        msg_row = by_ext[rec.external_id]
        assert str(msg_row["title"] or "") == ""
        occ = datetime.fromisoformat(str(msg_row["occurred_at"]).replace("Z", "+00:00"))
        assert occ > local_midnight, (
            f"{fact.fact_id} occurred_at {occ} not after local midnight {local_midnight}"
        )
        assert occ <= now_utc, (
            f"{fact.fact_id} occurred_at {occ} is in the future (> {now_utc})"
        )


def test_s14_chat_update_written_subset_is_neutral_every_second_fact() -> None:
    """Written chat_update half must be chat_facts[1::2] (U09, U18, U30, U53)."""
    chat_facts = [f for f in e2e_usage.USAGE_FACTS if f.update_mode == "chat_update"]
    expected = frozenset(f.fact_id for f in chat_facts[1::2])
    assert expected == frozenset({"U09", "U18", "U30", "U53"})
    assert e2e_usage.CHAT_UPDATE_WRITTEN_FACT_IDS == expected


def test_s14_negative_control_writeback_requires_newer_message_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session 2 write-back MUST fail when 'newer message' is absent from recall evidence."""
    written_subset = tuple(
        f
        for f in e2e_usage.USAGE_FACTS
        if f.fact_id in (_SUBSET_IDS | {"U09"})
    )
    u09 = next(f for f in written_subset if f.fact_id == "U09")
    u09_s2_query = f"{u09.topic} {u09.heading}"
    orig_call = e2e_usage._call_tool_timed

    def _strip_newer_message(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        res = orig_call(srv, name, arguments, samples)
        if name == "memory_recall" and arguments.get("query") == u09_s2_query:
            for item in res.get("evidence") or []:
                item["reasons"] = [
                    r for r in (item.get("reasons") or []) if r != "newer message"
                ]
        return res

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _strip_newer_message)
    settings = e2e_benchmark._make_settings(
        tmp_path / "no-flag",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
    )
    recorder = e2e_benchmark._StepRecorder()
    with pytest.raises(AssertionError, match="newer message"):
        e2e_usage.run_usage_lifecycle_scenario(
            settings,
            recorder,
            facts=written_subset,
            filler_count=20,
            ttf_timeout_seconds=5.0,
        )
    assert recorder.rates_missing_from_step is None
    assert isinstance(recorder.metrics, dict), (
        "S14 must finish the journey and write all rates even when Session 2 write-back fails"
    )
    assert recorder.metrics["facts_total"] == len(written_subset)
    assert 0.0 <= recorder.metrics["current_first_rate"] <= 1.0
    assert 0.0 <= recorder.metrics["current_top5_rate"] <= 1.0
    assert 0.0 <= recorder.metrics["chat_update_found_rate"] <= 1.0
    assert recorder.metrics["chat_update_written_note_top5_rate"] == 0.0
    assert any("newer message" in item for item in recorder.metrics["collected_failures"])
    step_names = [step.name for step in recorder.steps]
    assert step_names == [
        "session1_seed_save_and_time_to_findable",
        "session2_update_28_facts_and_sync",
        "session3_recall_60_and_score",
    ]


def test_s14_negative_control_written_note_missing_from_top5_must_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session 3 MUST fail if only the raw chat message is in top-5 and the written note is missing."""
    written_subset = tuple(
        f
        for f in e2e_usage.USAGE_FACTS
        if f.fact_id in (_SUBSET_IDS | {"U09"})
    )
    u09 = next(f for f in written_subset if f.fact_id == "U09")
    orig_call = e2e_usage._call_tool_timed

    def _hide_distilled_note_in_s3(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        res = orig_call(srv, name, arguments, samples)
        if name == "memory_recall" and arguments.get("query") == u09.question:
            # Drop the distilled note from Session 3 evidence while leaving the
            # cited raw message so current_first_rate still passes but the written
            # note itself is absent from top-5.
            res["evidence"] = [
                item
                for item in (res.get("evidence") or [])
                if item.get("evidence_class") != "distilled"
            ]
        return res

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _hide_distilled_note_in_s3)
    settings = e2e_benchmark._make_settings(
        tmp_path / "missing-written-note",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
    )
    recorder = e2e_benchmark._StepRecorder()
    with pytest.raises(AssertionError, match="written_note_missing_from_top5"):
        e2e_usage.run_usage_lifecycle_scenario(
            settings,
            recorder,
            facts=written_subset,
            filler_count=20,
            ttf_timeout_seconds=5.0,
        )
    assert isinstance(recorder.metrics, dict)
    assert recorder.metrics["chat_update_written_note_top5_rate"] == 0.0
    assert recorder.metrics["chat_update_written_missing_issues"] == [
        "U09:written_note_missing_from_top5"
    ]


def test_s14_fatal_stop_records_missing_rates_step_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fatal failure that prevents later steps stops and reports which step missed rates."""
    from ai_memory_mcp.models import SyncResponse

    def _failing_sync(self: MemoryService, *args: Any, **kwargs: Any) -> SyncResponse:
        return SyncResponse(
            ok=False,
            errors=["simulated fatal sync failure"],
        )

    monkeypatch.setattr(MemoryService, "sync", _failing_sync)

    def _s14_subset_scenario(settings: Any, steps: e2e_benchmark._StepRecorder) -> str:
        summary, metrics = e2e_usage.run_usage_lifecycle_scenario(
            settings,
            steps,
            facts=_SUBSET_FACTS,
            filler_count=5,
            ttf_timeout_seconds=1.0,
        )
        steps.metrics = metrics
        return summary

    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=(("S14_usage_lifecycle_60", "S14 fatal sync stop", _s14_subset_scenario),),
        workdir=tmp_path / "fatal-stop",
    )
    assert report["summary"]["passed"] is False
    assert "usage_metrics" not in report
    assert (
        report["usage_rates_missing_from_step"]
        == "session1_seed_save_and_time_to_findable"
    )
    scenario = report["scenarios"][0]
    assert scenario["passed"] is False
    assert (
        scenario["rates_missing_from_step"]
        == "session1_seed_save_and_time_to_findable"
    )
    assert "rates missing from session1_seed_save_and_time_to_findable" in scenario["detail"]
    table = e2e_benchmark.render_summary_table(report)
    assert "rates missing from step: session1_seed_save_and_time_to_findable" in table


def test_s14_nonfatal_session2_failure_preserves_usage_metrics_in_e2e_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full report path: non-fatal Session 2 failure records usage_metrics and fails S14."""
    written_subset = tuple(
        f
        for f in e2e_usage.USAGE_FACTS
        if f.fact_id in (_SUBSET_IDS | {"U09"})
    )
    u09 = next(f for f in written_subset if f.fact_id == "U09")
    u09_s2_query = f"{u09.topic} {u09.heading}"
    orig_call = e2e_usage._call_tool_timed

    def _strip_newer_message(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        res = orig_call(srv, name, arguments, samples)
        if name == "memory_recall" and arguments.get("query") == u09_s2_query:
            for item in res.get("evidence") or []:
                item["reasons"] = [
                    r for r in (item.get("reasons") or []) if r != "newer message"
                ]
        return res

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _strip_newer_message)

    def _s14_subset_scenario(settings: Any, steps: e2e_benchmark._StepRecorder) -> str:
        summary, metrics = e2e_usage.run_usage_lifecycle_scenario(
            settings,
            steps,
            facts=written_subset,
            filler_count=20,
            ttf_timeout_seconds=5.0,
        )
        steps.metrics = metrics
        return summary

    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=(("S14_usage_lifecycle_60", "S14 write-back failure", _s14_subset_scenario),),
        workdir=tmp_path / "nonfatal-report",
    )
    assert report["summary"]["passed"] is False
    assert "usage_rates_missing_from_step" not in report
    usage = report.get("usage_metrics")
    assert isinstance(usage, dict)
    assert usage["facts_total"] == len(written_subset)
    assert 0.0 <= usage["current_first_rate"] <= 1.0
    assert 0.0 <= usage["current_top5_rate"] <= 1.0
    assert usage["chat_update_written_note_top5_rate"] == 0.0
    assert any("newer message" in item for item in usage["collected_failures"])
    scenario = report["scenarios"][0]
    assert scenario["passed"] is False
    assert scenario["rates_missing_from_step"] is None
    assert "newer message" in scenario["detail"]
    table = e2e_benchmark.render_summary_table(report)
    assert "Usage Lifecycle Metrics (" in table
