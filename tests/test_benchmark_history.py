"""Cover benchmark history extraction, allow-list validation, and JSONL recording."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


@pytest.fixture
def history_mod(project_root: Path):
    spec = importlib.util.spec_from_file_location("record_benchmark_history", project_root / "scripts" / "record_benchmark_history.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["record_benchmark_history"] = module
    spec.loader.exec_module(module)
    return module


def _reports() -> dict[str, dict[str, Any]]:
    return {
        "eval": {
            "benchmark": "eval", "benchmark_version": "1111" * 16 + "+g2", "run_at": "2026-12-20T14:22:10+00:00",
            "embedding_provider": "model2vec", "reranker": "none",
            "systems": {
                "production": {
                    "all": {"restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 22.1456, "latency_p95_ms": 39.8765},
                    "dev": {"mrr_at_10": 0.9211, "rank_1_rate": 0.89, "recall_at_5": 0.96, "ndcg_at_10": 0.9312},
                    "holdout": {"mrr_at_10": 0.9035, "rank_1_rate": 0.8725, "recall_at_5": 0.948, "ndcg_at_10": 0.9157},
                },
                "bm25": {"dev": {"mrr_at_10": 0.7812}, "holdout": {"mrr_at_10": 0.7644}},
            },
        },
        "eval-hard": {
            "benchmark": "eval-hard", "benchmark_version": "2222" * 16 + "+g2", "run_at": "2026-12-20T18:03:43+00:00",
            "embedding_provider": "model2vec", "reranker": "gte",
            "systems": {
                "production": {
                    "all": {"restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 1366.641, "latency_p95_ms": 1957.035},
                    "dev": {"mrr_at_10": 0.857, "rank_1_rate": 0.8228, "recall_at_5": 0.9114, "ndcg_at_10": 0.8693, "all_targets_rate": 0.9231},
                },
                "bm25": {"dev": {"mrr_at_10": 0.5373}}, "vectors_off": {"dev": {"mrr_at_10": 0.6582}},
            },
            "statistics": {"vectors_off_bootstrap": {"splits": {"dev": {"mrr_at_10": {"delta": 0.1988, "ci_low": 0.1468}, "recall_at_5": {"delta": 0.2595, "ci_low": 0.2051}}}}},
        },
        "real_world_benchmark": {
            "benchmark": "real_world_benchmark", "benchmark_version": "v2-standard", "completed": True, "run_at": "2026-12-20T16:10:00+00:00",
            "report": "/tmp/synthetic/report.json", "quality_failures": [], "performance_failures": [],
            "metrics": {
                "profile": "standard", "embedding_provider": "model2vec", "reranker": "gte", "cases": 17, "pass_rate": 1.0,
                "recall_at_5": 1.0, "mrr": 0.9705882, "probe_answer_rate": {"chat-fact": 1.0, "late-text": 0.85},
                "ann_candidate_recall_at_10": 0.9912, "markdown_vector_recall_at_10": 0.9955, "scope_leakage_rate": 0.0,
                "citation_failure_rate": 0.0, "recall_p50_ms": 14.2345, "recall_p95_ms": 31.8765, "mcp_recall_p50_ms": 20.111, "mcp_recall_p95_ms": 48.222,
            },
        },
        "e2e_benchmark": {
            "benchmark": "e2e_benchmark", "benchmark_version": "v3-s14", "run_at": "2026-12-20T17:14:41+00:00", "report_path": "/tmp/synthetic/e2e.json",
            "config": {"embedding_provider": "model2vec", "reranker": "gte", "actual_provider": "model2vec", "actual_reranker": "gte"},
            "execution_proof": {"release_mode": True},
            "summary": {"passed": True, "scenarios_total": 14, "scenarios_passed": 14, "total_latency_ms": 71824.519},
            "usage_metrics": {"current_first_rate": 0.7667, "current_top5_rate": 0.8833, "stale_before_current_rate": 0.0, "stale_unmarked_rate": 0.0, "chat_update_found_rate": 1.0, "chat_update_first_rate": 0.25, "wrong_source_rate": 0.0, "missing_rate": 0.1167, "privacy_leak_count": 0, "lost_write_count": 0, "latency_ms": {"recall": {"p50": 538.095, "p95": 597.82}}},
        },
    }


def test_build_rows_for_all_four_benchmarks(history_mod) -> None:
    reports = _reports()
    for name, report in reports.items():
        row = history_mod.build_history_row(report, device="cpu", note="synthetic run")
        assert tuple(row.keys()) == history_mod.REQUIRED_FIELDS
        assert row["benchmark"] == name and row["version"] == report["benchmark_version"] and row["date"] == "2026-12-20"
        line = history_mod.serialize_row(row)
        assert "\n" not in line and "/tmp/" not in line and json.loads(line) == row
    assert history_mod.build_history_row(reports["eval-hard"], device="gpu", note="h")["metrics"]["vector_lift_r5_delta"] == 0.2595
    assert history_mod.build_history_row(reports["real_world_benchmark"], note="r")["metrics"]["probe_late-text"] == 0.85
    assert history_mod.build_history_row(reports["e2e_benchmark"], note="e")["config"]["mode"] == "release"


def test_missing_benchmark_or_version_raises(history_mod) -> None:
    for key in ("benchmark", "benchmark_version"):
        with pytest.raises(ValueError, match=key):
            history_mod.build_history_row({k: v for k, v in _reports()["eval"].items() if k != key}, note="bad")


@pytest.mark.parametrize("bad_note", ["from /" + "Users/alice/repo", "win C:\\" + "work\\repo", "home ~/vault", "uri file:///tmp/a", "a@" + "example.org", "OneDrive" + " - Org/a"])
def test_validate_row_rejects_private_notes(history_mod, bad_note: str) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        history_mod.build_history_row(_reports()["eval"], note=bad_note)


def test_validate_row_allow_list_checks(history_mod) -> None:
    valid = history_mod.build_history_row(_reports()["eval"], note="ok")
    for bad, pat in (({**valid, "extra": 1}, "keys"), ({**valid, "version": "bad version/path"}, "version"), ({**valid, "config": {**valid["config"], "reranker": "bad value"}}, "config"), ({**valid, "metrics": {**valid["metrics"], "leak": "str"}}, "metrics")):
        with pytest.raises(ValueError, match=pat):
            history_mod.validate_row(bad)


def test_cli_append_and_dry_run(history_mod, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reports = _reports()
    paths = [str(tmp_path / f"{n}.json") for n in reports]
    for p, payload in zip(paths, reports.values()):
        Path(p).write_text(json.dumps(payload), encoding="utf-8")
    hist = tmp_path / "history.jsonl"
    assert history_mod.main([paths[0], "--history", str(hist), "--dry-run", "--note", "dry"]) == 0
    assert not hist.exists() and json.loads(capsys.readouterr().out.strip())["benchmark"] == "eval"
    assert history_mod.main([*paths, "--history", str(hist), "--device", "cpu", "--note", "phase 3"]) == 0
    capsys.readouterr()
    assert [json.loads(line)["benchmark"] for line in hist.read_text(encoding="utf-8").splitlines()] == list(reports.keys())
