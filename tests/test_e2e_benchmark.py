from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_memory_mcp import e2e_benchmark


EXPECTED_SCENARIO_IDS = {
    "S01_contradiction_visibility",
    "S02_whole_word_quoted_phrase",
    "S03_chat_redaction_scrub",
    "S04_no_relationship_hijack",
    "S05_identifier_note_and_chat",
    "S06_memory_remember_edges",
    "S07_frontmatter_isolation",
    "S08_dream_demote_rollback",
    "S09_needs_review_recall",
    "S10_mcp_tool_surface",
    "S11_feedback_mixups",
    "S12_chat_ingest_secrets",
    "S13_sync_journal_resilience",
    "S14_usage_lifecycle_60",
}


def test_e2e_benchmark_quick_mode_passes_and_records_latency(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "e2e-report.json"
    exit_code = e2e_benchmark.main(["--quick", "--output", str(output_path)])
    stdout = capfd.readouterr().out

    assert exit_code == 0, stdout
    assert output_path.is_file()
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert report["schema_version"] == 1
    assert report["config"]["embedding_provider"] == "hashed"
    assert report["config"]["reranker"] == "none"
    assert report["config"]["actual_provider"] == "hashed"
    assert report["config"]["actual_reranker"] == "none"
    assert report["execution_proof"]["release_mode"] is False
    assert report["execution_proof"]["errors"] == []
    assert report["summary"]["passed"] is True
    assert report["summary"]["scenarios_total"] == len(EXPECTED_SCENARIO_IDS)
    assert report["summary"]["scenarios_passed"] == len(EXPECTED_SCENARIO_IDS)
    assert report["summary"]["scenarios_failed"] == 0
    assert report["summary"]["failed_scenarios"] == []
    assert report["summary"]["total_latency_ms"] > 0

    seen_ids = {item["scenario_id"] for item in report["scenarios"]}
    assert seen_ids == EXPECTED_SCENARIO_IDS
    for item in report["scenarios"]:
        assert item["passed"] is True, item
        assert item["latency_ms"] >= 0
        assert len(item["steps"]) >= 1
        for step in item["steps"]:
            assert step["passed"] is True
            assert step["latency_ms"] >= 0

    assert "RESULT: PASS" in stdout
    assert str(output_path) in stdout

    usage = report.get("usage_metrics")
    assert isinstance(usage, dict)
    assert usage["facts_total"] == 60
    assert usage["facts_updated"] == 28
    assert usage["note_facts_updated"] == 20
    assert usage["chat_updates_total"] == 8
    assert usage["filler_notes_total"] >= 500
    assert usage["lookalike_notes_total"] >= 15
    assert usage["current_first_rate"] >= 0.40
    assert usage["current_top5_rate"] >= 0.60
    assert usage["stale_before_current_rate"] <= 0.05
    assert usage["stale_unmarked_rate"] <= 0.05
    assert usage["chat_update_found_rate"] >= 0.75
    assert 0.0 <= usage["chat_update_first_rate"] <= 1.0
    assert 0.0 <= usage["chat_update_old_note_first_unmarked_rate"] <= 1.0

    ttf = usage["time_to_findable_ms"]
    assert ttf["count"] == 6
    assert ttf["p50"] >= 0.0
    assert ttf["p95"] >= ttf["p50"]
    assert 0.0 <= ttf["found_within_5s_rate"] <= 1.0
    assert ttf["found_within_30s_rate"] >= 0.80

    by_qtype = usage["by_question_type"]
    assert set(by_qtype.keys()) == {"direct", "reworded", "lookalike", "chat_update"}
    assert sum(entry["count"] for entry in by_qtype.values()) == 60
    assert by_qtype["reworded"]["count"] >= 25
    assert by_qtype["lookalike"]["count"] >= 10
    assert by_qtype["chat_update"]["count"] == 8
    for qtype, entry in by_qtype.items():
        for key in (
            "current_first_rate",
            "current_top5_rate",
            "stale_before_current_rate",
            "stale_unmarked_rate",
        ):
            assert 0.0 <= entry[key] <= 1.0, (qtype, key, entry)

    latency = usage["latency_ms"]
    for op in ("remember", "recall", "read", "feedback", "sync"):
        assert op in latency
        assert latency[op]["count"] >= 1
        assert latency[op]["p50"] >= 0.0
        assert latency[op]["p95"] >= latency[op]["p50"]

    assert "Usage Lifecycle Metrics" in stdout
    assert "Time To Findable:" in stdout
    assert "QTYPE" in stdout
    assert "P50_MS" in stdout
    assert "P95_MS" in stdout


def test_e2e_usage_lifecycle_scenario_gating_and_metrics(tmp_path: Path) -> None:
    s14 = tuple(
        item
        for item in e2e_benchmark.SCENARIOS
        if item[0] == "S14_usage_lifecycle_60"
    )
    assert len(s14) == 1
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=s14,
        workdir=tmp_path / "usage-work",
    )
    assert report["summary"]["passed"] is True
    usage = report["usage_metrics"]
    assert usage["facts_total"] == 60
    assert usage["facts_updated"] == 28
    assert usage["filler_notes_total"] >= 500
    assert usage["time_to_findable_ms"]["count"] == 6
    assert set(usage["latency_ms"].keys()) == {
        "remember",
        "recall",
        "read",
        "feedback",
        "sync",
    }
    scenario_record = report["scenarios"][0]
    assert scenario_record["metrics"] == usage
    table = e2e_benchmark.render_summary_table(report)
    assert "Usage Lifecycle Metrics" in table
    assert "Time To Findable:" in table
    assert "Chat Updates:" in table
    assert "reworded" in table


def test_e2e_benchmark_gating_returns_nonzero_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _failing_scenario(settings, steps) -> str:
        def _boom() -> str:
            raise AssertionError("simulated regression failure")

        steps.run("simulated_check", _boom)
        return "unreachable"

    def _passing_scenario(settings, steps) -> str:
        steps.run("noop", lambda: "clean")
        return "clean"

    monkeypatch.setattr(
        e2e_benchmark,
        "SCENARIOS",
        (
            ("S_pass", "Passing scenario", _passing_scenario),
            ("S_fail", "Simulated failure", _failing_scenario),
        ),
    )

    output_path = tmp_path / "failing-report.json"
    exit_code = e2e_benchmark.main(["--quick", "--output", str(output_path)])
    stdout = capsys.readouterr().out

    assert exit_code == 1
    assert output_path.is_file()
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["summary"]["passed"] is False
    assert report["summary"]["scenarios_passed"] == 1
    assert report["summary"]["scenarios_failed"] == 1
    assert report["summary"]["failed_scenarios"] == ["S_fail"]
    failed = [s for s in report["scenarios"] if s["scenario_id"] == "S_fail"][0]
    assert failed["passed"] is False
    assert "simulated regression failure" in failed["detail"]
    assert failed["steps"][0]["passed"] is False
    assert "RESULT: FAIL" in stdout


def test_e2e_benchmark_quick_rejects_conflicting_provider_flags() -> None:
    with pytest.raises(SystemExit) as exc_info:
        e2e_benchmark.main(["--quick", "--embedding-provider", "model2vec"])
    assert exc_info.value.code == 2
