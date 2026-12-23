"""Judge the report of a lane, and compare the reports of two runs."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

REPORT_KINDS = ("pytest", "eval", "quick_pool", "real_world", "e2e", "benchmark")

# Only these tests can skip. A test with an expected failure (xfail) is not a skip.
ALLOWED_SKIPS = {
    # Needs a file system that ignores case.
    "tests.test_review_fixes_slices::test_case_variant_path_is_the_same_file",
    "tests.test_note_write_safety::test_dream_finds_a_hand_written_file_with_another_letter_case",
    # Needs time.tzset, which Windows does not have.
    "tests.test_newer_message_flag::test_local_date_only_updated_boundaries_east_and_west_of_utc",
}
# The first of these values that a benchmark report has is its number of questions. It cannot be 0.
_COUNT_FIELDS = ("cases", "scenarios", "summary.scenarios_total", "suites", "questions", "queries", "lines")
_TIMING_KEYS = frozenset({"latency_ms", "elapsed_seconds", "run_at", "build_ms"})


@dataclass
class Judgement:
    """The result of a lane. The lane passes only when `problems` is empty."""

    problems: list[str]
    report: dict[str, Any] = field(default_factory=dict)
    test_counts: dict[str, int] | None = None
    failed_tests: list[str] = field(default_factory=list)


# --- pytest lanes ---


def _test_outcome(case: ET.Element) -> str:
    skipped = case.find("skipped")
    if case.find("failure") is not None:
        return "failures"
    if case.find("error") is not None:
        return "errors"
    if skipped is None:
        return "passed"
    return "xfailed" if skipped.get("type") == "pytest.xfail" else "skipped"


def judge_pytest(xml_path: Path | None, exit_code: int, collected: int) -> Judgement:
    """Require that all collected tests ran and that no test failed or skipped."""
    if xml_path is None:
        return Judgement([f"missing pytest junitxml result file (exit code {exit_code})"])
    try:
        cases = list(ET.parse(xml_path).iter("testcase"))
    except ET.ParseError as exc:
        return Judgement([f"unreadable junitxml report: {exc}"])

    names = {outcome: [] for outcome in ("passed", "failures", "errors", "skipped", "xfailed")}
    for case in cases:
        names[_test_outcome(case)].append(f"{case.get('classname')}::{case.get('name')}")
    test_count = len(set().union(*names.values()))  # A test with an error in its teardown has two entries.
    counts = {"tests": test_count, **{outcome: len(tests) for outcome, tests in names.items()}}

    problems = []
    if not cases:
        problems.append("pytest ran 0 tests")
    if test_count < collected:
        problems.append(f"test count {test_count} is lower than collected count {collected}")
    if counts["failures"] or counts["errors"]:
        problems.append(f"{counts['failures']} failed and {counts['errors']} errored test(s)")
    if unapproved := [name for name in names["skipped"] if name not in ALLOWED_SKIPS]:
        problems.append(f"{len(unapproved)} unapproved skipped test(s): {', '.join(unapproved[:5])}")
    if exit_code != 0:
        problems.append(f"pytest exited with code {exit_code}")
    return Judgement(problems, test_counts=counts, failed_tests=names["failures"] + names["errors"])


# --- benchmark lanes ---


def _read_report(path: Path) -> dict[str, Any] | None:
    """Return the JSON object in the file, or None if the file has no JSON object."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def judge_benchmark(lane: Any, report_path: Path | None, exit_code: int) -> Judgement:
    """Require all questions and a passing report, or for a negative control the expected failure."""
    problems = []
    if exit_code < 0:
        problems.append(f"process killed by signal {-exit_code}")
    if lane.expected_reason is None and exit_code != 0:
        problems.append(f"exited with code {exit_code}")
    if lane.expected_reason is not None and exit_code == 0:
        problems.append("expected control failure, but command exited 0")

    if report_path is None:
        return Judgement([*problems, "missing JSON report"])
    report = _read_report(report_path)
    if report is None:
        return Judgement([*problems, "unreadable JSON report"])
    problems += _count_problems(report, lane.required_counts)
    if lane.expected_reason is None:
        problems += _verdict_problems(lane.kind, report)
    else:
        matches, detail = check_control_reason(lane.expected_reason, report)
        if not matches:
            problems.append(f"wrong failure reason: {detail}")
    return Judgement(problems, report)


def _count_problems(report: dict[str, Any], required_counts: dict[str, int]) -> list[str]:
    """Refuse a report that shows no questions, or fewer questions than the lane must have."""
    given = [_size_at(report, path) for path in _COUNT_FIELDS if _value_at(report, path) is not None]
    problems = [] if any(given[:1]) else ["empty report: it shows no questions or scenarios"]
    for path, required in required_counts.items():
        if (found := _size_at(report, path)) < required:
            problems.append(f"fewer questions or scenarios than before: {path} is {found}, not {required}")
    return problems


def _size_at(report: dict[str, Any], path: str) -> int:
    value = _value_at(report, path)
    if isinstance(value, list):  # Rows with the same ID are one question.
        rows = [row if isinstance(row, dict) else {} for row in value]
        return len({row.get("id") or row.get("scenario_id") or number for number, row in enumerate(rows)})
    return len(value) if isinstance(value, dict) else value if type(value) is int else 0


def _section(report: dict[str, Any], name: str) -> dict[str, Any]:
    value = report.get(name)
    return value if isinstance(value, dict) else {}


def _verdict_problems(kind: str, report: dict[str, Any]) -> list[str]:
    """Require the explicit positive verdict that each kind of report has."""
    gate, summary = _section(report, "gate"), _section(report, "summary")
    if failures := report.get("quality_failures") or report.get("performance_failures"):
        return [f"report has quality or performance failures: {failures}"]
    if kind in ("eval", "quick_pool"):
        return [] if gate.get("passed") is True else [f"gate.passed is not True: {gate.get('failures')}"]
    if kind == "e2e":
        failed = summary.get("failed_scenarios")
        return [] if summary.get("passed") is True else [f"summary.passed is not True: {failed}"]
    if kind == "real_world":
        required = {"completed": True, "quality_failures": [], "performance_failures": []}
        verdict = {name: report.get(name) for name in required}
        return [] if verdict == required else [f"real_world verdict is not a pass: {verdict}"]
    verdicts = [gate.get("passed"), summary.get("passed"), *map(report.get, ("completed", "passed", "ok"))]
    given = [verdict for verdict in verdicts if verdict is not None]
    if given and all(verdict is True for verdict in given):
        return []
    return ["report has no passing verdict (gate.passed, summary.passed, completed, passed, or ok)"]


def check_control_reason(reason: str, report: dict[str, Any]) -> tuple[bool, str]:
    """Return if the end-to-end report failed for `reason`, and what the report shows."""
    if _section(report, "summary").get("passed") is not False:
        return False, "control report did not record summary.passed=False"
    proof = _section(report, "execution_proof")
    errors = " ".join(map(str, proof.get("errors") or []))
    failed = [scenario for scenario in report.get("scenarios") or [] if not scenario.get("passed")]
    failed_details = " ".join(str(scenario.get("detail")) for scenario in failed)

    if reason == "reranker_unavailable":
        marker = "check_runner sabotage: gte_unavailable"
        failures, scored = proof.get("reranker_failures") or 0, proof.get("reranker_scored_queries") or 0
        found = marker in f"{proof.get('reranker_failure_details')} {failed_details}"
        matches = failures > 0 and scored == 0 and "reranker" in errors and found
        return matches, f"expected {marker!r}: {failures=}, {scored=}, marker {found=}"
    if reason == "semantic_channel_empty":
        checked = proof.get("semantic_queries_checked") or 0
        hits = proof.get("semantic_queries_with_hits") or 0
        matches = checked > 0 and hits == 0 and "semantic candidates" in errors
        return matches, f"expected an empty semantic channel: {checked=}, {hits=}"
    # A private control gives the text of its own failure.
    marker = "check_runner sabotage: enqueue_sync_error" if reason == "enqueue_sync_error" else reason
    return marker in f"{errors} {failed_details}", f"expected {marker!r} in {failed_details[:160]!r}"


# --- one line for each lane ---


# For each kind of report: the section with the values, and the values to show.
_HEADLINE_VALUES = {
    "quick_pool": ("suites", (
        "eval.dev.mrr_at_10", "eval.baseline_diffs.mrr_at_10.delta", "eval.dev.recall_at_5",
        "hard.dev.mrr_at_10", "hard.baseline_diffs.mrr_at_10.delta", "hard.dev.recall_at_5",
    )),
    "eval": ("systems.production", (
        "dev.mrr_at_10", "dev.recall_at_5", "holdout.mrr_at_10", "all.restricted_leaks", "all.scope_leaks",
    )),
    "real_world": ("metrics", ("pass_rate", "mrr", "recall_at_5", "mcp_recall_p95_ms")),
    "e2e": ("usage_metrics", ("current_first_rate", "current_top5_rate", "privacy_leak_count")),
}


def extract_headline(kind: str, judgement: Judgement) -> str:
    """Return the main values of the report in one line of text."""
    values = judgement.test_counts
    if values is None:
        section, paths = _HEADLINE_VALUES.get(kind, ("", ()))
        values = {path: _value_at(judgement.report, f"{section}.{path}") for path in paths}
    return " ".join(f"{name}={value}" for name, value in values.items() if value is not None) or "-"


def _value_at(report: Any, path: str) -> Any:
    for key in path.split("."):
        report = report.get(key) if isinstance(report, dict) else None
    return round(report, 4) if isinstance(report, float) else report


# --- comparison with an earlier run ---


def compare_eval_reports(new_results: Sequence[Any], old_out_dir: Path) -> dict[str, dict[str, Any]]:
    """Compare each evaluation lane and each private lane with the same lane of an earlier run.

    The result has question IDs only for public development questions. For
    holdout questions and private lanes it has only a count.
    """
    summary = json.loads((old_out_dir / "summary.json").read_text(encoding="utf-8"))
    old_lanes = {lane["name"]: lane for lane in summary["lanes"]}
    changes: dict[str, dict[str, Any]] = {}
    for result in new_results:
        if result.kind not in ("eval", "quick_pool") and not result.private:
            continue
        new = _read_report(Path(result.report_path or ""))
        old_lane = old_lanes.get(result.name) or {}
        old = _read_report(Path(old_lane.get("report_path") or ""))
        if new is None or old is None:
            changes[result.name] = {"private": result.private, "missing": True}
        elif result.kind == "quick_pool":
            for suite, info in new["suites"].items():
                old_info = old["suites"][suite]
                changes[f"quick-{suite}-dev"] = _public_changes(
                    _read_report(Path(info["report_path"])) or {},
                    _read_report(Path(old_info["report_path"])) or {},
                )
        elif result.private or new.get("mode") == "private":
            old_line = (old_lane.get("passed"), old.get("lines") or old_lane.get("headline"))
            new_line = (result.passed, new.get("lines") or result.headline)
            changes[result.name] = {
                "private": True,
                "changed_count": len(_changed_rows(new, old)),
                "line_status": "same" if new_line == old_line else "different",
            }
        else:
            changes[result.name] = _public_changes(new, old)
    return changes


def _public_changes(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    changed = _changed_rows(new, old)
    dev_ids = [case_id for case_id, split in changed.items() if split == "dev"]
    others = len(changed) - len(dev_ids)
    return {"private": False, "dev_changed_ids": dev_ids, "holdout_changed_count": others}


def _changed_rows(new: dict[str, Any], old: dict[str, Any]) -> dict[str, str]:
    """Return the ID and the split of each question whose row changed."""
    new_rows = {row["id"]: row for row in new.get("cases") or []}
    old_rows = {row["id"]: row for row in old.get("cases") or []}
    return {
        case_id: (new_rows.get(case_id) or old_rows[case_id]).get("split", "unknown")
        for case_id in sorted(new_rows.keys() | old_rows.keys())
        if _without_timing(new_rows.get(case_id)) != _without_timing(old_rows.get(case_id))
    }


def _without_timing(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_timing(item) for key, item in value.items() if key not in _TIMING_KEYS}
    if isinstance(value, list):
        return [_without_timing(item) for item in value]
    return value
