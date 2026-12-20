"""Permanent negative and positive controls for S14 real agent journey scoring.

Replicates the exact cx3 broken-product experiments so S14 cannot regress into
accepting wrong-source lookalikes, missing write modes, broken automatic
synchronization, unpersisted feedback, negated evidence, or substring status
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
    }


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
    passed_fb, detail_fb, _ = _run_s14_subset(tmp_path / "nofeedback")
    assert passed_fb is False, f"unpersisted feedback MUST fail, got PASS: {detail_fb}"
    assert "feedback.jsonl" in detail_fb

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


def test_s14_negative_control_usage_stale_negation_and_not_superseded_must_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cx3 usage stale: 'Use OLD, not NEW' with reason 'not superseded' MUST fail."""
    orig_call = e2e_usage._call_tool_timed
    by_question = {f.question: f for f in _SUBSET_FACTS}
    truth_map = e2e_usage._build_ground_truth(_SUBSET_FACTS)

    def _inject_negated_stale(
        srv: Any, name: str, arguments: dict[str, Any], samples: list[float]
    ) -> dict[str, Any]:
        if name == "memory_recall":
            fact = by_question.get(arguments.get("query", ""))
            if fact is not None and fact.update_mode in {"replace", "supersede", "outside_edit"}:
                truth = truth_map[fact.fact_id]
                samples.append(0.1)
                return {
                    "execution": "complete",
                    "reason_codes": [],
                    "evidence": [
                        {
                            "memory_id": truth.expected_memory_id,
                            "heading": fact.heading,
                            "text": f"Use {fact.initial_value}, not {fact.current_value}.",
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

    monkeypatch.setattr(e2e_usage, "_call_tool_timed", _inject_negated_stale)
    passed, detail, metrics = _run_s14_subset(tmp_path / "usage-stale")

    assert passed is False, f"usage-stale MUST fail negation & status checks, got PASS: {detail}"
    assert isinstance(metrics, dict)
    # Negated NEW value must earn zero credit; unmarked OLD value must be flagged stale.
    assert metrics["by_update_mode"]["replace"]["current_top5_rate"] == 0.0
    assert metrics["note_stale_before_current_rate"] >= 0.80
    assert metrics["note_stale_unmarked_rate"] == 1.0
