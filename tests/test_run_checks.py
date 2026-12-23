"""Tests for scripts/run_checks.py, scripts/_quick_eval.py, model lock hook, and bootstrap."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from ai_memory_mcp import e2e_benchmark, evidence_check, retrieval_eval


def _load_script(name: str, relative: str, project_root: Path):
    path = project_root / relative
    scripts_dir = str(project_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_checks(project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = _load_script("run_checks", "scripts/run_checks.py", project_root)
    monkeypatch.setattr(module, "MODEL_LOCKS", (tmp_path / "locks" / "model.lock",), raising=False)
    return module


@pytest.fixture
def quick_eval(project_root: Path):
    return _load_script("_quick_eval", "scripts/_quick_eval.py", project_root)


@pytest.fixture
def history_mod(project_root: Path):
    return _load_script("record_benchmark_history", "scripts/record_benchmark_history.py", project_root)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The smallest report that shows a question. Each test adds the verdict that it needs.
ONE_QUESTION = {"cases": [{"id": "q1"}]}
OK_REPORT = {"ok": True, **ONE_QUESTION}


def _make_mini_tree(tmp_path: Path) -> Path:
    """Make a source tree with two tests and the question files of this repository."""
    tree = tmp_path / "mini-tree"
    for folder in ("src", "tests", "scripts"):
        (tree / folder).mkdir(parents=True)
    (tree / "benchmarks").symlink_to(PROJECT_ROOT / "benchmarks")
    (tree / "src" / "sample.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tree / "tests" / "test_mini.py").write_text(
        "def test_one():\n    assert 1 + 1 == 2\n\ndef test_two():\n    assert 2 + 2 == 4\n", encoding="utf-8"
    )
    return tree


def _write_report_cmd(report_path: Path, payload: dict[str, Any], exit_code: int = 0) -> list[str]:
    code = (
        "import json, pathlib, sys; "
        f"p = pathlib.Path({str(report_path)!r}); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        f"p.write_text(json.dumps({payload!r}), encoding='utf-8'); "
        f"sys.exit({exit_code})"
    )
    return [sys.executable, "-c", code]


def _fake_lane(run_checks, out: Path, payload: dict[str, Any] = OK_REPORT, *, name: str = "fake",
               code: str | None = None, exit_code: int = 0, **options: Any):
    """Return a lane that writes `payload`, or that runs `code` with the report path in sys.argv[1]."""
    report = out / "reports" / f"{name}.json"
    command = _write_report_cmd(report, payload, exit_code)
    if code is not None:
        command = [sys.executable, "-c", textwrap.dedent(code), str(report)]
    return run_checks.Lane(**{"name": name, "command": command, "report_path": report, **options})


def _pytest_lane(run_checks, out: Path, *selection: str, only_run: Sequence[str] = ()):
    """Return a lane that runs the selected tests. `only_run` leaves tests out after the collection."""
    report = out / "reports" / "pytest.xml"
    options = ["-p", "no:cacheprovider", "-o", "addopts=", f"--junitxml={report}"]
    return run_checks.Lane(
        name="pytest", kind="pytest", report_path=report, pytest_collect_args=[*selection],
        command=[sys.executable, "-m", "pytest", *options, *only_run, *selection],
    )


def _run(run_checks, lanes: list[Any], tree: Path, out: Path, **options: Any) -> dict[str, Any]:
    return run_checks.run_lanes(
        lanes, mode=options.pop("mode", "standard"), tree=tree, out_dir=out,
        python_bin=sys.executable, progress=lambda _m: None, **options,
    )


def _write_lanes_file(tmp_path: Path, *lanes: dict[str, Any]) -> Path:
    path = tmp_path / "lanes.json"
    path.write_text(json.dumps({"lanes": [*lanes]}), encoding="utf-8")
    return path


def _hook_env(**names: Any) -> dict[str, str]:
    """Return an environment with the hook. The names get the prefix CHECK_RUNNER_."""
    paths = [str(PROJECT_ROOT / "scripts" / "_check_hook"), str(PROJECT_ROOT / "src")]
    values = {f"CHECK_RUNNER_{name}": str(value) for name, value in names.items()}
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths), **values}


def _wait_for_end(pid: int) -> None:
    """Fail if the process still runs after 3 seconds."""
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"process {pid} still runs")


# ---------------------------------------------------------------------------
# 1. run_checks verdict and failure detection tests
# ---------------------------------------------------------------------------
def test_run_checks_all_good_passes(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    eval_report = {
        "gate": {"passed": True, "failures": []},
        "systems": {"production": {"dev": {"mrr_at_10": 0.9, "recall_at_5": 0.95}, "all": {"restricted_leaks": 0, "scope_leaks": 0}}},
        **ONE_QUESTION,
    }
    control_report = {
        "summary": {"passed": False, "scenarios_passed": 13, "scenarios_total": 14},
        "execution_proof": {
            "reranker_failures": 2,
            "reranker_scored_queries": 0,
            "reranker_failure_details": ["gte:check_runner sabotage: gte_unavailable"],
            "errors": ["release mode (gte) had 2 reranker failure(s)"],
        },
    }
    lanes = [
        _pytest_lane(run_checks, out, "tests/test_mini.py"),
        _fake_lane(run_checks, out, eval_report, name="fake-eval", kind="eval"),
        _fake_lane(
            run_checks, out, control_report, name="fake-control", exit_code=1, kind="e2e",
            expected="fail", expected_reason="reranker_unavailable",
        ),
    ]
    summary = _run(run_checks, lanes, _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "PASS"
    assert summary["passed"] is True
    rendered = run_checks.render_summary(summary)
    assert rendered.splitlines()[0] == "PASS"
    assert (out / "summary.json").is_file()


def test_run_checks_fails_on_failing_test(run_checks, tmp_path: Path) -> None:
    tree, out = _make_mini_tree(tmp_path), tmp_path / "out"
    (tree / "tests" / "test_fail.py").write_text("def test_broken():\n    assert False\n", encoding="utf-8")
    summary = _run(run_checks, [_pytest_lane(run_checks, out, "tests/test_fail.py")], tree, out)
    assert summary["verdict"] == "FAIL"
    assert summary["passed"] is False
    assert any("test_broken" in name for name in summary["failed_tests"])
    rendered = run_checks.render_summary(summary)
    assert rendered.splitlines()[0] == "FAIL"
    assert "test_broken" in rendered


def test_run_checks_fails_on_killed_process(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    lane = _fake_lane(run_checks, out, code="import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert summary["lanes"][0]["exit_code"] == -signal.SIGKILL
    assert any("signal" in reason for reason in summary["lanes"][0]["failure_reasons"])


def test_run_checks_fails_on_missing_report(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    summary = _run(run_checks, [_fake_lane(run_checks, out, code="pass")], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert any("missing JSON report" in r for r in summary["lanes"][0]["failure_reasons"])


@pytest.mark.parametrize(
    ("payload", "exit_code", "message"),
    [
        ({"summary": {"passed": True, "scenarios_passed": 14, "scenarios_total": 14}}, 0, "exited 0"),
        (
            {
                "summary": {"passed": False, "scenarios_passed": 13, "scenarios_total": 14},
                "execution_proof": {
                    "reranker_failures": 0, "reranker_scored_queries": 5, "errors": ["unrelated error"],
                },
                "scenarios": [{"scenario_id": "S01", "passed": False, "detail": "unrelated"}],
            },
            1, "wrong failure reason",
        ),
    ],
    ids=["control-passes", "wrong-reason"],
)
def test_run_checks_fails_when_control_does_not_fail_for_its_reason(
    run_checks, tmp_path: Path, payload: dict[str, Any], exit_code: int, message: str
) -> None:
    out = tmp_path / "out"
    lane = _fake_lane(
        run_checks, out, payload, exit_code=exit_code, kind="e2e",
        expected="fail", expected_reason="reranker_unavailable",
    )
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), out, mode="full")
    assert summary["verdict"] == "FAIL"
    assert any(message in r for r in summary["lanes"][0]["failure_reasons"])


def test_run_checks_fails_on_digest_change(run_checks, tmp_path: Path) -> None:
    tree, out = _make_mini_tree(tmp_path), tmp_path / "out"

    def _mutate() -> None:
        (tree / "src" / "sample.py").write_text("VALUE = 2\n", encoding="utf-8")

    summary = _run(run_checks, [_fake_lane(run_checks, out)], tree, out, before_end_hook=_mutate)
    assert summary["verdict"] == "FAIL"
    assert summary["digest_changed"] is True


def test_run_checks_fails_on_low_test_count(run_checks, tmp_path: Path) -> None:
    """The collection finds two tests, but the command runs only one."""
    out = tmp_path / "out"
    lane = _pytest_lane(run_checks, out, "tests/test_mini.py", only_run=["-k", "test_one"])
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert any("lower than collected count" in r for r in summary["lanes"][0]["failure_reasons"])


def test_run_checks_cli_nonzero_exit_on_fail(project_root: Path, tmp_path: Path) -> None:
    lanes_file = _write_lanes_file(tmp_path, {
        "name": "tiny-fail", "command": ["{python}", "-c", "import sys; sys.exit(1)"],
        "report": "{out}/reports/missing.json", "expected": "pass", "kind": "benchmark",
    })
    script = str(project_root / "scripts" / "run_checks.py")
    proc = subprocess.run(
        [
            sys.executable, script, "full", "--tree", str(_make_mini_tree(tmp_path)), "--out", str(tmp_path / "out"),
            "--lanes-file", str(lanes_file), "--only", "tiny-fail",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1, proc.stdout
    summary_lines = [line for line in proc.stdout.splitlines() if not line.startswith("[")]
    assert summary_lines[0] == "FAIL"


# ---------------------------------------------------------------------------
# 2. --compare privacy and row-diff tests
# ---------------------------------------------------------------------------
def test_compare_lists_dev_ids_and_hides_holdout_and_private_ids(run_checks, tmp_path: Path) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    (old_dir / "reports").mkdir(parents=True)
    (new_dir / "reports").mkdir(parents=True)

    old_pub = old_dir / "reports" / "eval.json"
    new_pub = new_dir / "reports" / "eval.json"
    old_pub.write_text(
        json.dumps({
            "mode": "fixture",
            "cases": [
                {"id": "dev-1", "split": "dev", "production": {"rr": 1.0, "latency_ms": 10.0}},
                {"id": "dev-2", "split": "dev", "production": {"rr": 0.5, "latency_ms": 12.0}},
                {"id": "holdout-secret-id", "split": "holdout", "production": {"rr": 1.0, "latency_ms": 9.0}},
            ],
        }),
        encoding="utf-8",
    )
    new_pub.write_text(
        json.dumps({
            "mode": "fixture",
            "cases": [
                # Only latency changed -> must NOT be flagged.
                {"id": "dev-1", "split": "dev", "production": {"rr": 1.0, "latency_ms": 99.0}},
                # rr changed -> must list dev-2.
                {"id": "dev-2", "split": "dev", "production": {"rr": 1.0, "latency_ms": 12.0}},
                # holdout changed -> count only, NEVER id.
                {"id": "holdout-secret-id", "split": "holdout", "production": {"rr": 0.5, "latency_ms": 9.0}},
            ],
        }),
        encoding="utf-8",
    )

    old_priv = old_dir / "reports" / "priv.json"
    new_priv = new_dir / "reports" / "priv.json"
    old_priv.write_text(
        json.dumps({
            "mode": "private",
            "cases": [
                {"id": "private-secret-q1", "split": "dev", "production": {"rr": 0.5, "latency_ms": 5.0}},
            ],
        }),
        encoding="utf-8",
    )
    new_priv.write_text(
        json.dumps({
            "mode": "private",
            "cases": [
                {"id": "private-secret-q1", "split": "dev", "production": {"rr": 1.0, "latency_ms": 5.0}},
            ],
        }),
        encoding="utf-8",
    )

    (old_dir / "summary.json").write_text(
        json.dumps({
            "lanes": [
                {"name": "eval-pub", "report_path": str(old_pub)},
                {"name": "eval-priv", "report_path": str(old_priv)},
            ]
        }),
        encoding="utf-8",
    )
    new_results = [
        run_checks.LaneResult(
            name="eval-pub", passed=True, expected="pass", expected_reason=None,
            exit_code=0, elapsed_seconds=1.0, lock_wait_seconds=0.0,
            report_path=str(new_pub), kind="eval", private=False,
        ),
        run_checks.LaneResult(
            name="eval-priv", passed=True, expected="pass", expected_reason=None,
            exit_code=0, elapsed_seconds=1.0, lock_wait_seconds=0.0,
            report_path=str(new_priv), kind="eval", private=True,
        ),
    ]
    diffs = run_checks.compare_eval_reports(new_results, old_dir)
    assert diffs["eval-pub"] == {
        "private": False,
        "dev_changed_ids": ["dev-2"],
        "holdout_changed_count": 1,
    }
    assert diffs["eval-priv"]["private"] is True
    assert diffs["eval-priv"]["changed_count"] == 1
    assert diffs["eval-priv"]["line_status"] in ("same", "different")
    rendered = run_checks.render_summary({
        "verdict": "PASS",
        "out_dir": str(new_dir),
        "lanes": [],
        "compare": diffs,
    })
    assert "dev-2" in rendered
    assert "holdout-secret-id" not in rendered
    assert "private-secret-q1" not in rendered


# ---------------------------------------------------------------------------
# 3. Quick split-and-merge equivalence and record_benchmark_history refusal
# ---------------------------------------------------------------------------
def test_quick_eval_split_and_merge_matches_single_process(
    quick_eval, history_mod, project_root: Path
) -> None:
    root = retrieval_eval.eval_root("eval")
    payload = retrieval_eval.load_cases(root / "cases.json")
    dev_cases = [c for c in payload["cases"] if c["split"] == "dev"][:8]
    # Include a holdout case in override to confirm quick drops holdout completely.
    holdout_case = next(c for c in payload["cases"] if c["split"] == "holdout")
    mixed = [*dev_cases, holdout_case]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_root / "src")
    single = quick_eval.run_quick_suites(
        suites=["eval"],
        embedding_provider="hashed",
        reranker="none",
        workers=1,
        cases_overrides={"eval": mixed},
        env=env,
    )["eval"]
    multi = quick_eval.run_quick_suites(
        suites=["eval"],
        embedding_provider="hashed",
        reranker="none",
        workers=4,
        cases_overrides={"eval": mixed},
        env=env,
    )["eval"]

    assert len(single["cases"]) == len(dev_cases)
    assert all(row["split"] == "dev" for row in single["cases"])
    assert "holdout" not in single["systems"]["production"]
    assert single["notice"] == quick_eval.QUICK_NOTICE
    assert single["quick"] is True

    def _strip_latency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = []
        for row in rows:
            copy = dict(row)
            prod = dict(row["production"])
            prod.pop("latency_ms", None)
            copy["production"] = prod
            cleaned.append(copy)
        return cleaned

    assert _strip_latency(single["cases"]) == _strip_latency(multi["cases"])

    # record_benchmark_history MUST refuse a quick report.
    with pytest.raises(ValueError, match="Quick"):
        history_mod.build_history_row(single, note="should refuse")


# ---------------------------------------------------------------------------
# 4. paired_grouped_bootstrap exact equivalence against old algorithm
# ---------------------------------------------------------------------------
def _old_paired_grouped_bootstrap(
    deltas: Sequence[float],
    groups: Sequence[str] | None = None,
    *,
    resamples: int = 1000,
    seed: int = 20260417,
) -> dict[str, float] | None:
    if not deltas:
        return None
    grouped: list[list[float]] = []
    if groups is not None and len(groups) == len(deltas):
        buckets: dict[str, list[float]] = {}
        for value, group in zip(deltas, groups):
            buckets.setdefault(str(group), []).append(float(value))
        grouped = list(buckets.values())
    else:
        grouped = [[float(value)] for value in deltas]
    g = len(grouped)
    mean_delta = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    sampled: list[float] = []
    for _ in range(resamples):
        total = 0.0
        count = 0
        for _ in range(g):
            bucket = grouped[rng.randrange(g)]
            total += sum(bucket)
            count += len(bucket)
        sampled.append(total / count if count else 0.0)
    sampled.sort()
    low_idx = int(math.floor(0.025 * resamples))
    high_idx = max(low_idx, int(math.ceil(0.975 * resamples)) - 1)
    return {
        "n": len(deltas),
        "n_groups": g,
        "delta": round(mean_delta, 4),
        "ci_low": round(sampled[low_idx], 4),
        "ci_high": round(sampled[high_idx], 4),
    }


@pytest.mark.parametrize("use_groups", [True, False])
def test_paired_grouped_bootstrap_exact_match_with_old_algorithm(use_groups: bool) -> None:
    gen = random.Random(999)
    n = 45
    mrr = [gen.uniform(-0.5, 0.5) for _ in range(n)]
    r5 = [gen.choice([-1.0, 0.0, 1.0]) for _ in range(n)]
    ndcg = [gen.uniform(-0.4, 0.6) for _ in range(n)]
    groups = [f"grp-{i % 11}" for i in range(n)] if use_groups else None

    many = evidence_check.paired_grouped_bootstrap_many(
        {"mrr_at_10": mrr, "recall_at_5": r5, "ndcg_at_10": ndcg},
        groups=groups,
        resamples=500,
        seed=42,
    )
    for name, values in (("mrr_at_10", mrr), ("recall_at_5", r5), ("ndcg_at_10", ndcg)):
        old = _old_paired_grouped_bootstrap(values, groups=groups, resamples=500, seed=42)
        single = evidence_check.paired_grouped_bootstrap(values, groups=groups, resamples=500, seed=42)
        assert many[name] == old
        assert single == old


# ---------------------------------------------------------------------------
# 5. Hook: model lock serialization + sabotages + --component + --ttf-timeout-seconds
# ---------------------------------------------------------------------------
def test_hook_model_lock_and_sabotages_via_sitecustomize(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    base_env = _hook_env(
        MODEL_LOCK_PATH=tmp_path / "model.lock", STATS_DIR=stats_dir, LANE_ID="lock-test"
    )

    # Verify lock wait recording when CrossEncoderReranker.score calls model.predict.
    lock_probe = textwrap.dedent(
        """\
        from ai_memory_mcp.rerank import CrossEncoderReranker
        class _FakeModel:
            def predict(self, pairs, **kwargs):
                return [0.75 for _ in pairs]
        r = CrossEncoderReranker()
        r._model = _FakeModel()
        r._probability = True
        out = r.score("q", ["d1", "d2"])
        assert out == [0.75, 0.75], out
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", lock_probe], env=base_env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    stat_files = list(stats_dir.glob("lock-test-*.jsonl"))
    assert len(stat_files) == 1
    kinds = {json.loads(ln)["k"] for ln in stat_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert {"wait", "model"}.issubset(kinds)

    # Verify each sabotage mode triggers cleanly without touching product files.
    sabotage_checks = [
        (
            "gte_unavailable",
            "from ai_memory_mcp.rerank import CrossEncoderReranker, RerankerUnavailable\n"
            "try:\n"
            "    CrossEncoderReranker().score('q', ['d'])\n"
            "except RerankerUnavailable:\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n",
        ),
        (
            "enqueue_sync_error",
            "from ai_memory_mcp import server, sync_worker\n"
            "for fn in (sync_worker.enqueue_sync, server.enqueue_sync):\n"
            "    try:\n"
            "        fn(None)\n"
            "    except RuntimeError:\n"
            "        continue\n"
            "    raise SystemExit(1)\n"
            "raise SystemExit(0)\n",
        ),
        (
            "semantic_empty",
            "from ai_memory_mcp.retrieval import RetrievalEngine\n"
            "assert RetrievalEngine._semantic(None, 'q', None, 5) == []\n",
        ),
    ]
    for mode, script in sabotage_checks:
        env = dict(base_env)
        env["CHECK_RUNNER_SABOTAGE"] = mode
        res = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False
        )
        assert res.returncode == 0, f"sabotage {mode} failed: {res.stderr}"


def test_retrieval_eval_component_flag_downgrades_only_shipping_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_report = {
        "schema_version": 1,
        "benchmark": "eval",
        "benchmark_version": "abc+g2",
        "label": "comp-test",
        "mode": "fixture",
        "suite": "eval",
        "run_at": "2026-12-22T00:00:00+00:00",
        "embedding_provider": "hashed",
        "reranker": "none",
        "contract_sha256": "abc",
        "elapsed_seconds": 0.1,
        "systems": {
            "production": {
                "all": {"mrr_at_10": 0.9, "rank_1_rate": 0.9, "recall_at_5": 0.9, "ndcg_at_10": 0.9, "all_targets_rate": None, "active_first_rate": 1.0, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 1.0, "latency_p95_ms": 2.0},
                "dev": {"mrr_at_10": 0.9, "rank_1_rate": 0.9, "recall_at_5": 0.9, "ndcg_at_10": 0.9, "all_targets_rate": None, "active_first_rate": 1.0, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 1.0, "latency_p95_ms": 2.0},
                "holdout": {"answerable": 0, "mrr_at_10": None, "rank_1_rate": None, "recall_at_5": None, "ndcg_at_10": None, "all_targets_rate": None, "active_first_rate": None, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": None, "latency_p95_ms": None},
                "categories": {},
            },
            "bm25": {
                "all": {"mrr_at_10": 0.8, "rank_1_rate": 0.8, "recall_at_5": 0.8, "ndcg_at_10": 0.8, "all_targets_rate": None, "active_first_rate": 1.0, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": None, "latency_p95_ms": None},
                "dev": {"mrr_at_10": 0.8, "rank_1_rate": 0.8, "recall_at_5": 0.8, "ndcg_at_10": 0.8, "all_targets_rate": None, "active_first_rate": 1.0, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": None, "latency_p95_ms": None},
                "holdout": {"answerable": 0, "mrr_at_10": None, "rank_1_rate": None, "recall_at_5": None, "ndcg_at_10": None, "all_targets_rate": None, "active_first_rate": None, "restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": None, "latency_p95_ms": None},
                "categories": {},
            },
        },
        "statistics": {},
        "cases": [],
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({
            "contract_sha256": "abc",
            "reranker": "none",
            "providers": {"hashed": {"headline": {"dev.mrr_at_10": 0.9}, "categories": {}}},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(retrieval_eval, "verify_contract", lambda root: "abc")
    monkeypatch.setattr(retrieval_eval, "run_evaluation", lambda **kwargs: dict(fake_report))

    # Default without --component fails only because of shipping rule.
    out1 = tmp_path / "out-default"
    rc_default = retrieval_eval.main([
        "--embedding-provider", "hashed",
        "--reranker", "none",
        "--skip-model2vec",
        "--baseline", str(baseline_path),
        "--output-dir", str(out1),
    ])
    assert rc_default == 1
    rep1 = json.loads(next(out1.glob("retrieval-eval-*.json")).read_text(encoding="utf-8"))
    assert any(item.startswith("shipping:") for item in rep1["gate"]["failures"])

    # With --component, shipping becomes a warning and healthy component run exits 0.
    out2 = tmp_path / "out-component"
    rc_comp = retrieval_eval.main([
        "--embedding-provider", "hashed",
        "--reranker", "none",
        "--skip-model2vec",
        "--component",
        "--baseline", str(baseline_path),
        "--output-dir", str(out2),
    ])
    assert rc_comp == 0
    rep2 = json.loads(next(out2.glob("retrieval-eval-*.json")).read_text(encoding="utf-8"))
    assert rep2["gate"]["passed"] is True
    assert any(item.startswith("shipping:") for item in rep2["gate"]["warnings"])


def test_e2e_cli_passes_ttf_timeout_seconds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "schema_version": 1,
            "benchmark": "e2e_benchmark",
            "benchmark_version": "v5-s14",
            "config": {"embedding_provider": "hashed", "reranker": "none", "model_host": "off"},
            "summary": {"passed": True, "scenarios_passed": 1, "scenarios_total": 1, "total_latency_ms": 1.0},
            "scenarios": [],
        }

    monkeypatch.setattr(e2e_benchmark, "run_e2e_benchmark", _fake_run)
    out = tmp_path / "e2e.json"
    rc = e2e_benchmark.main(["--quick", "--ttf-timeout-seconds", "5", "--output", str(out)])
    assert rc == 0
    assert captured["ttf_timeout_seconds"] == 5.0

    # Default stays None (so S14 uses TIME_TO_FINDABLE_TIMEOUT_SECONDS = 30.0).
    captured.clear()
    rc2 = e2e_benchmark.main(["--quick", "--output", str(out)])
    assert rc2 == 0
    assert captured["ttf_timeout_seconds"] is None


# ---------------------------------------------------------------------------
# 6. Round 2 tests: 0-test FAIL, score cache, tokenizer parity, scheduler, signals
# ---------------------------------------------------------------------------
def test_run_checks_fails_when_pytest_collects_zero_tests(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    lane = _pytest_lane(run_checks, out, "-k", "nonexistent_test_name_xyz", "tests/test_mini.py")
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert summary["passed"] is False
    assert any("0 tests" in reason for reason in summary["lanes"][0]["failure_reasons"])


def test_score_cache_hits_skip_model_load_no_text_stored_and_never_caches_failure(
    quick_eval, tmp_path: Path
) -> None:
    cache_db = tmp_path / "cache" / "gte-scores.sqlite3"
    hit_log_dir = tmp_path / "hits"
    env = _hook_env(
        STATS_DIR=tmp_path / "stats", LANE_ID="cache-probe", SCORE_CACHE_DB=cache_db,
        SCORE_CACHE_FP="fp-test-v1", SCORE_CACHE_LOG_DIR=hit_log_dir,
    )

    # Pass 1: cold cache -> calls _load and predict, writes only hashes + float scores;
    # a failing call raises RerankerUnavailable and is NOT cached.
    pass1 = textwrap.dedent(
        """\
        from ai_memory_mcp.rerank import CrossEncoderReranker, RerankerUnavailable
        loads = []
        class _FakeModel:
            def predict(self, pairs, **kwargs):
                if any("BOOM" in q for q, _ in pairs):
                    raise RuntimeError("boom")
                return [round(0.1 + 0.05 * i, 6) for i, _ in enumerate(pairs)]
        def _fake_load(self):
            loads.append(1)
            if self._model is None:
                self._model = _FakeModel()
                self._probability = True
            return self._model
        CrossEncoderReranker._load = _fake_load
        r = CrossEncoderReranker()
        s1 = r.score("secret query alpha", ["private doc one", "private doc two"])
        assert s1 == [0.1, 0.15], s1
        assert len(loads) >= 1
        try:
            r.score("BOOM failure query", ["bad doc"])
            raise SystemExit("expected RerankerUnavailable")
        except RerankerUnavailable:
            pass
        """
    )
    p1 = subprocess.run([sys.executable, "-c", pass1], env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr + p1.stdout

    # Inspect SQLite DB: only 1 entry (failure not cached), no raw query/document text stored.
    with sqlite3.connect(str(cache_db)) as conn:
        rows = conn.execute("SELECT k, v FROM scores").fetchall()
    assert len(rows) == 1
    key_text, val_text = rows[0]
    assert len(key_text) == 64 and all(c in "0123456789abcdef" for c in key_text)
    assert json.loads(val_text) == [0.1, 0.15]
    raw_bytes = cache_db.read_bytes()
    assert b"secret query alpha" not in raw_bytes
    assert b"private doc one" not in raw_bytes
    assert b"BOOM" not in raw_bytes

    # Pass 2: warm cache -> MUST NOT call _load at all; hits logged for recheck.
    pass2 = textwrap.dedent(
        """\
        from ai_memory_mcp.rerank import CrossEncoderReranker
        def _forbid_load(self):
            raise AssertionError("_load must not be called on a cache hit")
        CrossEncoderReranker._load = _forbid_load
        r = CrossEncoderReranker()
        s2 = r.score("secret query alpha", ["private doc one", "private doc two"])
        assert s2 == [0.1, 0.15], s2
        """
    )
    p2 = subprocess.run([sys.executable, "-c", pass2], env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, p2.stderr + p2.stdout

    # Recheck with matching scorer passes.
    ok_res = quick_eval.verify_cache_rechecks(
        cache_db=cache_db,
        hit_log_dir=hit_log_dir,
        scorer=lambda q, docs: [round(0.1 + 0.05 * i, 6) for i, _ in enumerate(docs)],
    )
    assert ok_res["ok"] is True
    assert ok_res["rechecked"] == 1
    assert ok_res["mismatches"] == 0

    # Recheck with 1-ULP difference moves cache DB aside and reports FAIL reason.
    bad_res = quick_eval.verify_cache_rechecks(
        cache_db=cache_db,
        hit_log_dir=hit_log_dir,
        scorer=lambda q, docs: [math.nextafter(0.1, 1.0), 0.15],
    )
    assert bad_res["ok"] is False
    assert bad_res["mismatches"] == 1
    assert "mismatch" in bad_res["reason"]
    assert not cache_db.exists()
    assert list(cache_db.parent.glob("gte-scores.sqlite3.bad-*"))


def test_score_cache_keeps_document_text_tokenizer_path_identical(tmp_path: Path) -> None:
    """document_text uses reranker.tokenizer without loading weights, so cached and uncached inputs match."""
    probe = textwrap.dedent(
        """\
        import json, os
        from ai_memory_mcp import rerank
        from ai_memory_mcp.models import SearchHit

        class _FakeTok:
            is_fast = True
            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
                tokens = text.split()
                offsets = []
                pos = 0
                for tok in tokens:
                    idx = text.find(tok, pos)
                    offsets.append((idx, idx + len(tok)))
                    pos = idx + len(tok)
                out = {"input_ids": list(range(len(tokens)))}
                if return_offsets_mapping:
                    out["offset_mapping"] = offsets
                return out

        rerank._cached_tokenizer = lambda model_name, errors=None: _FakeTok()

        seen_docs = []
        class _FakeModel:
            tokenizer = _FakeTok()
            def predict(self, pairs, **kwargs):
                seen_docs.append([d for _, d in pairs])
                return [0.8 for _ in pairs]

        rerank.CrossEncoderReranker._load = lambda self: (
            setattr(self, "_model", _FakeModel()) or setattr(self, "_probability", True) or self._model
        )
        hit1 = SearchHit(
            memory_id="mem-1",
            source_id="work",
            path="notes/a.md",
            title="Cache parity note",
            heading="Overview",
            text="word " * 120 + "target needle",
            score=0.5,
        )
        hit2 = SearchHit(
            memory_id="mem-2",
            source_id="work",
            path="notes/b.md",
            title="Second note",
            heading="Details",
            text="other " * 120 + "target context",
            score=0.4,
        )
        r1 = rerank.CrossEncoderReranker()
        out1 = rerank.rerank_hits("target needle", [hit1, hit2], r1, depth=5, limit=5)

        # Second call with fresh reranker instance hits cache without calling _load;
        # document_text must still produce the exact same tokenized document text.
        def _forbid_load(self):
            raise AssertionError("_load should not run on cache hit")
        rerank.CrossEncoderReranker._load = _forbid_load
        r2 = rerank.CrossEncoderReranker()
        tok, max_tok = rerank._reranker_tokenizer(r2)
        docs_on_hit = [
            rerank.document_text(h, query="target needle", tokenizer=tok, max_tokens=max_tok)
            for h in (hit1, hit2)
        ]
        out2 = rerank.rerank_hits("target needle", [hit1, hit2], r2, depth=5, limit=5)
        assert seen_docs == [docs_on_hit], (seen_docs, docs_on_hit)
        assert [h.score for h in out1.hits] == [h.score for h in out2.hits]
        assert [h.path for h in out1.hits] == [h.path for h in out2.hits]
        """
    )
    env = _hook_env(SCORE_CACHE_DB=tmp_path / "tok-cache.sqlite3", SCORE_CACHE_FP="fp-tok-parity")
    res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + res.stdout


@pytest.mark.parametrize(
    ("mode", "kind", "use_cache"),
    [
        ("standard", "eval", True), ("standard", "e2e", True), ("full", "eval", True), ("full", "e2e", True),
        ("quick", "pytest-like", True), ("quick", "quick_pool", False), ("quick", "quick_pool", True),
    ],
)
def test_only_the_quick_evaluation_uses_the_cache_folder(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, kind: str, use_cache: bool
) -> None:
    """The cache folder has the scores and the saved bytecode. A setting of the user cannot select it."""
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "bytecode-of-the-user"))
    monkeypatch.setenv("CHECK_RUNNER_SCORE_CACHE_DB", str(tmp_path / "scores-of-the-user"))
    out, cache_dir = tmp_path / "out", tmp_path / "cache"
    code = """
        import json, os, pathlib, sys
        seen = [sys.pycache_prefix, os.environ.get("CHECK_RUNNER_SCORE_CACHE_DB")]
        report = {"gate": {"passed": True}, "summary": {"passed": True}, "cases": [1], "seen": seen}
        pathlib.Path(sys.argv[1]).write_text(json.dumps(report), encoding="utf-8")
    """
    lane = _fake_lane(run_checks, out, code=code, kind="benchmark" if kind == "pytest-like" else kind)
    summary = _run(
        run_checks, [lane], _make_mini_tree(tmp_path), out, mode=mode, cache_dir=cache_dir, use_cache=use_cache
    )
    assert summary["passed"] is True, summary
    expected = [None, None]
    if kind == "quick_pool" and use_cache:
        expected = [str(cache_dir / "bytecode"), str(cache_dir / "gte-scores.sqlite3")]
    assert json.loads(lane.report_path.read_text(encoding="utf-8"))["seen"] == expected


def test_quick_shared_pool_runs_both_suites_and_matches_single_worker(
    quick_eval, project_root: Path
) -> None:
    eval_root = retrieval_eval.eval_root("eval")
    hard_root = retrieval_eval.eval_root("hard")
    eval_cases = [c for c in retrieval_eval.load_cases(eval_root / "cases.json")["cases"] if c["split"] == "dev"][:4]
    hard_cases = [
        c for c in retrieval_eval.load_cases(hard_root / "cases.json")["cases"]
        if c["split"] == "dev" and retrieval_eval._case_kind(c) == "answerable"
    ][:4]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_root / "src")

    single = quick_eval.run_quick_suites(
        suites=["eval", "hard"],
        embedding_provider="hashed",
        reranker="none",
        workers=1,
        cases_overrides={"eval": eval_cases, "hard": hard_cases},
        env=env,
    )
    pooled = quick_eval.run_quick_suites(
        suites=["eval", "hard"],
        embedding_provider="hashed",
        reranker="none",
        workers=4,
        cases_overrides={"eval": eval_cases, "hard": hard_cases},
        env=env,
    )
    for sk in ("eval", "hard"):
        assert len(single[sk]["cases"]) == 4
        for r1, r2 in zip(single[sk]["cases"], pooled[sk]["cases"]):
            c1, c2 = dict(r1), dict(r2)
            c1["production"] = {k: v for k, v in r1["production"].items() if k != "latency_ms"}
            c2["production"] = {k: v for k, v in r2["production"].items() if k != "latency_ms"}
            assert c1 == c2


def test_parallel_scheduler_runs_longest_first_and_allows_more_than_four_lanes(run_checks) -> None:
    started_order: list[str] = []
    max_active = 0
    active = 0
    lock = __import__("threading").Lock()
    barrier = __import__("threading").Event()

    lanes = [
        run_checks.Lane(name=f"light-{i}", command=[], est_seconds=10 + i * 5)
        for i in range(6)
    ]

    def _runner(lane):
        nonlocal active, max_active
        with lock:
            started_order.append(lane.name)
            active += 1
            max_active = max(max_active, active)
            if active >= 6:
                barrier.set()
        barrier.wait(timeout=2.0)
        time.sleep(0.05)
        with lock:
            active -= 1
        return run_checks.LaneResult(
            name=lane.name, passed=True, expected="pass", expected_reason=None,
            exit_code=0, elapsed_seconds=0.05, lock_wait_seconds=0.0,
            report_path=None, kind="benchmark", private=False, model_seconds=0.02,
        )

    results = run_checks._run_parallel(
        lanes, max_workers=6, runner=_runner, interrupted=lambda: False
    )
    assert len(results) == 6
    assert max_active == 6  # >4 concurrent non-CPU-heavy lanes allowed
    assert started_order[0] == "light-5"  # longest estimated lane launched first


def test_summary_renders_total_time_and_model_seconds_next_to_lock(run_checks, tmp_path: Path) -> None:
    summary = {
        "verdict": "PASS",
        "out_dir": str(tmp_path),
        "elapsed_seconds": 12.34,
        "cache": {"hits": 10, "misses": 2, "rechecks": 5, "mismatches": 0},
        "lanes": [
            {
                "name": "hard-model2vec-gte",
                "passed": True,
                "elapsed_seconds": 11.5,
                "model_seconds": 4.25,
                "lock_wait_seconds": 0.75,
                "headline": "dev MRR=0.8000",
            }
        ],
    }
    rendered = run_checks.render_summary(summary)
    assert "model=  4.25s  lock=  0.75s" in rendered
    assert "Total: 12.34s" in rendered
    assert "Score cache: hits=10 misses=2 rechecks=5 mismatches=0" in rendered


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_stops_child_and_detached_grandchild_session(
    project_root: Path, tmp_path: Path, sig: signal.Signals
) -> None:
    tree = _make_mini_tree(tmp_path)
    out = tmp_path / f"out-sig-{sig.name}"
    pid_file = tmp_path / f"pids-{sig.name}.json"
    spawner = tmp_path / f"spawn_{sig.name}.py"
    spawner.write_text(
        textwrap.dedent(
            f"""\
            import json, os, subprocess, sys, time
            from pathlib import Path
            grand = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            # Give grandchild time to run sitecustomize and record its PID.
            time.sleep(0.3)
            Path({str(pid_file)!r}).write_text(
                json.dumps({{"child": os.getpid(), "grandchild": grand.pid}}),
                encoding="utf-8",
            )
            time.sleep(60)
            """
        ),
        encoding="utf-8",
    )
    lanes_file = _write_lanes_file(tmp_path, {
        "name": "detached-tree", "command": ["{python}", str(spawner)],
        "report": "{out}/reports/never.json", "kind": "benchmark",
    })
    runner = subprocess.Popen(
        [
            sys.executable, str(project_root / "scripts" / "run_checks.py"), "full", "--tree", str(tree),
            "--out", str(out), "--lanes-file", str(lanes_file), "--only", "detached-tree",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.is_file(), "child did not spawn grandchild in time"
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        runner.send_signal(sig)
        runner.wait(timeout=10.0)
        assert runner.returncode != 0
        # Neither child nor detached-session grandchild may survive.
        for pid in pids.values():
            _wait_for_end(pid)
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()


# ---------------------------------------------------------------------------
# 7. Round 3 tests: MUST 1-5 + SHOULD 6-11, 13, 17
# ---------------------------------------------------------------------------
def test_non_empty_out_dir_refused_and_initial_fail_summary_written(run_checks, tmp_path: Path) -> None:
    tree, out = _make_mini_tree(tmp_path), tmp_path / "reused-out"
    out.mkdir()
    (out / "stale.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be empty"):
        _run(run_checks, [_fake_lane(run_checks, out)], tree, out)

    # Fresh out dir writes initial FAIL ("not finished") summary before lanes complete.
    fresh, seen = tmp_path / "fresh-out", tmp_path / "seen-initial.json"
    code = f"""
        import pathlib, shutil, sys
        shutil.copy({str(fresh / "summary.json")!r}, {str(seen)!r})
        pathlib.Path(sys.argv[1]).write_text({json.dumps(OK_REPORT)!r}, encoding="utf-8")
    """
    summary = _run(run_checks, [_fake_lane(run_checks, fresh, code=code)], tree, fresh)
    seen_initial = json.loads(seen.read_text(encoding="utf-8"))
    assert seen_initial["verdict"] == "FAIL"
    assert seen_initial["reason"] == "not finished"
    assert summary["verdict"] == "PASS"


def test_duplicate_lane_names_rejected_including_from_lanes_file(run_checks, tmp_path: Path) -> None:
    lanes_file = _write_lanes_file(
        tmp_path, {"name": "eval-model2vec-gte", "command": ["{python}", "-c", "pass"], "report": "{out}/r.json"}
    )
    with pytest.raises(ValueError, match="Duplicate lane name"):
        run_checks.build_lanes(
            "full", tree=PROJECT_ROOT, out_dir=tmp_path / "out", python_bin=sys.executable, lanes_file=lanes_file
        )
    out = tmp_path / "out2"
    dup = [run_checks.Lane(name="same", command=[], report_path=out / f"{letter}.json") for letter in "ab"]
    with pytest.raises(ValueError, match="Duplicate lane name"):
        _run(run_checks, dup, _make_mini_tree(tmp_path), out)


@pytest.mark.parametrize("kind", ["eval", "quick_pool", "e2e", "real_world", "benchmark"])
def test_empty_report_without_explicit_verdict_fails(run_checks, tmp_path: Path, kind: str) -> None:
    out = tmp_path / "out"
    summary = _run(run_checks, [_fake_lane(run_checks, out, {}, kind=kind)], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert summary["passed"] is False


def test_control_reasons_require_exact_sabotage_marker(run_checks) -> None:
    from _check_reports import check_control_reason

    # Unrelated S13 envelope failure or S14 timeout must NOT satisfy enqueue_sync_error control.
    unrelated_s13 = {
        "summary": {"passed": False},
        "execution_proof": {"errors": []},
        "scenarios": [{"scenario_id": "S13_sync_journal_resilience", "passed": False, "detail": "enqueue_sync left envelope files behind: [a.json]"}],
    }
    ok, _ = check_control_reason("enqueue_sync_error", unrelated_s13)
    assert ok is False

    unrelated_s14 = {
        "summary": {"passed": False},
        "execution_proof": {"errors": []},
        "usage_metrics": {"auto_publish": {"timeouts": 1}},
        "scenarios": [{"scenario_id": "S14_usage_lifecycle_60", "passed": False, "detail": "auto_publish.found_rate fell"}],
    }
    ok2, _ = check_control_reason("enqueue_sync_error", unrelated_s14)
    assert ok2 is False

    real_sabotage = {
        "summary": {"passed": False},
        "execution_proof": {"errors": []},
        "scenarios": [{"scenario_id": "S13_sync_journal_resilience", "passed": False, "detail": "RuntimeError: check_runner sabotage: enqueue_sync_error"}],
    }
    ok3, _ = check_control_reason("enqueue_sync_error", real_sabotage)
    assert ok3 is True

    # gte_unavailable requires the sabotage marker too, not just any reranker error.
    unrelated_gte = {
        "summary": {"passed": False},
        "execution_proof": {
            "reranker_failures": 1,
            "reranker_scored_queries": 0,
            "reranker_failure_details": ["gte:model missing"],
            "errors": ["release mode (gte) had 1 reranker failure(s)"],
        },
        "scenarios": [],
    }
    ok4, _ = check_control_reason("reranker_unavailable", unrelated_gte)
    assert ok4 is False


def test_unused_mode_args_rejected_partial_verdict_and_private_none_notice(
    project_root: Path, history_mod, run_checks, tmp_path: Path
) -> None:
    script = str(project_root / "scripts" / "run_checks.py")
    tree = _make_mini_tree(tmp_path)
    # --lanes-file with standard -> rejected
    p1 = subprocess.run(
        [sys.executable, script, "standard", "--tree", str(tree), "--lanes-file", str(tmp_path / "x.json")],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode != 0
    # --tests with standard -> rejected
    p2 = subprocess.run(
        [sys.executable, script, "standard", "--tree", str(tree), "--tests", "tests/test_mini.py"],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode != 0

    # Partial run marks verdict PASS (partial: 1 of 3 lanes), summary.partial=True, and marks report partial=True
    out = tmp_path / "out-partial"
    eval_payload = {
        "benchmark": "eval", "benchmark_version": "1" * 64 + "+g2", "run_at": "2026-12-22T00:00:00+00:00",
        "embedding_provider": "model2vec", "reranker": "gte", **ONE_QUESTION,
        "gate": {"passed": True, "failures": []},
        "systems": {"production": {
            "all": {"restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 10.0, "latency_p95_ms": 20.0},
            "dev": {"mrr_at_10": 0.9, "rank_1_rate": 0.85, "recall_at_5": 0.95, "ndcg_at_10": 0.91},
            "holdout": {"mrr_at_10": 0.88, "rank_1_rate": 0.82, "recall_at_5": 0.93, "ndcg_at_10": 0.89},
        }},
    }
    lane = _fake_lane(run_checks, out, eval_payload, kind="eval")
    summary = _run(run_checks, [lane], tree, out, mode="full", total_lanes_in_mode=3, has_private_lanes=False)
    assert summary["verdict"] == "PASS (partial: 1 of 3 lanes)"
    assert summary["partial"] is True
    rendered = run_checks.render_summary(summary)
    assert rendered.splitlines()[0] == "PASS (partial: 1 of 3 lanes)"
    assert "private lanes: none" in rendered
    annotated = json.loads(lane.report_path.read_text(encoding="utf-8"))
    assert annotated["partial"] is True
    with pytest.raises(ValueError, match="Partial"):
        history_mod.build_history_row(annotated, note="should refuse partial")


def test_unapproved_skip_fails_while_xfail_passes_and_pytest_env_scrubbed(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = _make_mini_tree(tmp_path)
    (tree / "tests" / "test_skip_xfail.py").write_text(
        textwrap.dedent(
            """\
            import os, pytest

            def test_env_scrubbed():
                assert "PYTEST_ADDOPTS" not in os.environ
                assert "PYTEST_PLUGINS" not in os.environ

            @pytest.mark.xfail(strict=True, reason="expected failure")
            def test_expected_xfail():
                assert False
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k does_not_match")
    monkeypatch.setenv("PYTEST_PLUGINS", "nonexistent_plugin")
    out_ok = tmp_path / "out-xfail-ok"
    res_ok = _run(run_checks, [_pytest_lane(run_checks, out_ok, "tests/test_skip_xfail.py")], tree, out_ok)
    assert res_ok["passed"] is True, res_ok

    (tree / "tests" / "test_unapproved_skip.py").write_text(
        "import pytest\ndef test_skipped():\n    pytest.skip('unexpected')\n", encoding="utf-8"
    )
    out_bad = tmp_path / "out-skip-fail"
    res_bad = _run(run_checks, [_pytest_lane(run_checks, out_bad, "tests/test_unapproved_skip.py")], tree, out_bad)
    assert res_bad["passed"] is False
    assert any("unapproved skipped" in r for r in res_bad["lanes"][0]["failure_reasons"])


def test_quick_baseline_regression_fails_and_latency_invalid_clears_history_latency(
    quick_eval, history_mod, run_checks, tmp_path: Path
) -> None:
    # Quick baseline gate must FAIL when MRR drops below baseline by more than tolerance.
    bad_rows = [{
        "id": "q1", "category": "cat", "split": "dev", "kind": "answerable",
        "query": "q", "superseded": False, "group": "g1",
        "production": {
            "rr": 0.0, "rank_1": 0.0, "recall_at_5": 0.0, "ndcg_at_10": 0.0,
            "all_targets": None, "active_first": None, "restricted_leaks": [], "scope_leaks": [], "latency_ms": 1.0,
        },
    }]
    baseline = {"providers": {"model2vec": {"headline": {"dev.mrr_at_10": 0.9, "dev.recall_at_5": 0.95}}}}
    rep = quick_eval.build_quick_report(
        suite="eval", rows=bad_rows, embedding_provider="model2vec", reranker="gte",
        contract_sha256="abc", baseline=baseline,
    )
    assert rep["gate"]["passed"] is False
    assert any("regression: dev.mrr_at_10" in f for f in rep["gate"]["failures"])
    assert rep["baseline_diffs"]["mrr_at_10"]["delta"] == -0.9

    # Concurrent non-quiet lanes mark latency_valid=False; history script records empty latency_ms={}.
    tree = _make_mini_tree(tmp_path)
    out = tmp_path / "out-lat"
    eval_obj = {
        "benchmark": "eval", "benchmark_version": "1" * 64 + "+g2", "run_at": "2026-12-22T00:00:00+00:00",
        "embedding_provider": "model2vec", "reranker": "gte", **ONE_QUESTION,
        "gate": {"passed": True, "failures": []},
        "systems": {"production": {
            "all": {"restricted_leaks": 0, "scope_leaks": 0, "latency_p50_ms": 15.0, "latency_p95_ms": 30.0},
            "dev": {"mrr_at_10": 0.9, "rank_1_rate": 0.85, "recall_at_5": 0.95, "ndcg_at_10": 0.91},
            "holdout": {"mrr_at_10": 0.88, "rank_1_rate": 0.82, "recall_at_5": 0.93, "ndcg_at_10": 0.89},
        }},
    }
    lanes = [_fake_lane(run_checks, out, eval_obj, name=name, kind="eval") for name in ("p1", "p2")]
    _run(run_checks, lanes, tree, out)
    written = json.loads(lanes[0].report_path.read_text(encoding="utf-8"))
    assert written["latency_valid"] is False
    row = history_mod.build_history_row(written, note="parallel run")
    assert row["latency_ms"] == {}


def test_digest_covers_top_level_files_and_lane_group_cleanup_stops_child(
    run_checks, tmp_path: Path
) -> None:
    tree = _make_mini_tree(tmp_path)
    top_file = tree / "pyproject.toml"
    top_file.write_text("[project]\nname = 'a'\n", encoding="utf-8")
    d1 = run_checks.compute_tree_digest(tree)
    top_file.write_text("[project]\nname = 'b'\n", encoding="utf-8")
    d2 = run_checks.compute_tree_digest(tree)
    assert d1 != d2

    # A lane whose leader exits while leaving a same-group child must have that child stopped.
    out, child_pid_file = tmp_path / "out-grp", tmp_path / "lingering.pid"
    code = f"""
        import pathlib, subprocess, sys
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pathlib.Path({str(child_pid_file)!r}).write_text(str(p.pid), encoding="utf-8")
        pathlib.Path(sys.argv[1]).write_text({json.dumps(OK_REPORT)!r}, encoding="utf-8")
    """
    summary = _run(run_checks, [_fake_lane(run_checks, out, code=code)], tree, out)
    assert summary["passed"] is True
    _wait_for_end(int(child_pid_file.read_text(encoding="utf-8")))


def test_compare_private_lane_lines_same_or_different(run_checks, tmp_path: Path) -> None:
    old_dir, new_dir = tmp_path / "old-priv", tmp_path / "new-priv"
    (old_dir / "reports").mkdir(parents=True)
    (new_dir / "reports").mkdir(parents=True)
    (old_dir / "summary.json").write_text(
        json.dumps({"lanes": [{"name": "priv-bench", "passed": True, "headline": "14/14 scenarios", "report_path": str(old_dir / "reports" / "p.json")}]}),
        encoding="utf-8",
    )
    (old_dir / "reports" / "p.json").write_text(json.dumps({"summary": {"passed": True}}), encoding="utf-8")
    new_p = new_dir / "reports" / "p.json"
    new_p.write_text(json.dumps({"summary": {"passed": True}}), encoding="utf-8")

    same_res = [run_checks.LaneResult(
        name="priv-bench", passed=True, expected="pass", expected_reason=None,
        exit_code=0, elapsed_seconds=1.0, lock_wait_seconds=0.0,
        report_path=str(new_p), kind="e2e", private=True, headline="14/14 scenarios",
    )]
    assert run_checks.compare_eval_reports(same_res, old_dir)["priv-bench"]["line_status"] == "same"

    diff_res = [run_checks.LaneResult(
        name="priv-bench", passed=True, expected="pass", expected_reason=None,
        exit_code=0, elapsed_seconds=1.0, lock_wait_seconds=0.0,
        report_path=str(new_p), kind="e2e", private=True, headline="13/14 scenarios",
    )]
    assert run_checks.compare_eval_reports(diff_res, old_dir)["priv-bench"]["line_status"] == "different"


def test_cleanup_never_targets_a_reused_process_number(run_checks, tmp_path: Path) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        record = tmp_path / f"{other.pid}.pid"
        record.write_text(f"{other.pid}\n", encoding="utf-8")
        registry = run_checks._ProcessRegistry(tmp_path)
        assert {process.pid for process in registry._running()} == {other.pid}
        # The record is older than the process: the number now belongs to another program.
        os.utime(record, (time.time() - 3600, time.time() - 3600))
        assert registry._running() == set()
        registry.stop_all()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_hook_keeps_python_dash_m_working(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ai_memory_mcp.rerank"], env=_hook_env(MODEL_LOCK_PATH=tmp_path / "model.lock"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_collected_count_leaves_out_deselected_tests(run_checks, tmp_path: Path) -> None:
    tree = _make_mini_tree(tmp_path)
    args = ["-k", "test_one", "tests/test_mini.py"]
    assert run_checks._collect_expected_tests(sys.executable, tree, args, dict(os.environ)) == 1


# ---------------------------------------------------------------------------
# 8. Round 4 tests: output folders, lane rules, start order, and honest details
# ---------------------------------------------------------------------------
def test_program_finds_its_output_folder_in_the_state_that_it_expects(run_checks, tmp_path: Path) -> None:
    """The folder of all reports exists. The folder of one lane does not: some programs refuse it."""
    out = tmp_path / "out"
    own_report = out / "reports" / "own" / "report.json"
    write = f"write_text({json.dumps(OK_REPORT)!r})"
    makes_its_folder = f"import pathlib, sys; p = pathlib.Path(sys.argv[2]); p.parent.mkdir(exist_ok=False); p.{write}"
    own = _fake_lane(run_checks, out, name="own", code=makes_its_folder, report_path=own_report)
    own.command.append(str(own_report))
    flat = _fake_lane(run_checks, out, name="flat", code=f"import pathlib, sys; pathlib.Path(sys.argv[1]).{write}")
    summary = _run(run_checks, [own, flat], _make_mini_tree(tmp_path), out)
    assert summary["passed"] is True, summary["lanes"]


def test_each_report_is_below_the_folder_that_the_program_gets(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    lanes = run_checks.build_lanes("full", tree=PROJECT_ROOT, out_dir=out, python_bin="python")
    for lane in lanes:
        if "--output-dir" in lane.command:
            folder = Path(lane.command[lane.command.index("--output-dir") + 1])
            assert folder == lane.report_path.parent == out / "reports" / lane.name
        else:
            assert lane.report_path.parent == out / "reports"
            assert str(lane.report_path) in lane.command[-1]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"report": "/elsewhere/old.json"}, "output directory"),
        ({"report": "{out}/../old.json"}, "output directory"),
        ({"expected": "fail"}, "expected_reason"),
        ({"expected": "fail", "expected_reason": ""}, "expected_reason"),
        ({"expected_reason": "some text"}, "expected_reason"),
        ({"expected": "maybe"}, "expected outcome"),
        ({"kind": "evaluation"}, "unknown kind"),
        ({"name": "../lane"}, "Lane name"),
        ({"report": "{out}/reports/e2e-release.json"}, "shares its report"),
        ({"report": "{out}/reports/sub/../e2e-release.json"}, "shares its report"),
        ({"use_model": True}, "unknown field"),
        ({"report": None}, "needs name, command, and report"),
    ],
)
def test_lane_that_can_hide_a_failure_is_refused(
    run_checks, tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    entry = {"name": "private", "command": ["{python}"], "report": "{out}/reports/private.json", **change}
    with pytest.raises(ValueError, match=message):
        run_checks.build_lanes(
            "full", tree=PROJECT_ROOT, out_dir=tmp_path / "out", python_bin="python",
            lanes_file=_write_lanes_file(tmp_path, entry),
        )


def test_run_without_lanes_is_refused(run_checks, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no lanes"):
        _run(run_checks, [], _make_mini_tree(tmp_path), tmp_path / "out")


@pytest.mark.parametrize(
    ("kind", "report"),
    [
        ("benchmark", {"completed": True, "passed": False}),
        ("benchmark", {"ok": True, "gate": {"passed": False}}),
        ("benchmark", {"completed": True, "quality_failures": ["mrr"]}),
        ("eval", {"gate": {"passed": True}, "performance_failures": ["p95"]}),
        ("real_world", {"completed": True}),
        ("real_world", {"completed": True, "quality_failures": ["mrr"], "performance_failures": []}),
    ],
)
def test_report_with_an_open_or_a_mixed_verdict_fails(
    run_checks, tmp_path: Path, kind: str, report: dict[str, Any]
) -> None:
    out = tmp_path / "out"
    lane = _fake_lane(run_checks, out, {**ONE_QUESTION, **report}, kind=kind)
    assert _run(run_checks, [lane], _make_mini_tree(tmp_path), out)["verdict"] == "FAIL"


def test_report_pattern_with_two_matches_fails(run_checks, tmp_path: Path) -> None:
    reports = tmp_path / "out" / "reports"
    code = (
        f"import pathlib; folder = pathlib.Path({str(reports)!r}); "
        "[(folder / f'r-{n}.json').write_text('{\"ok\": true}') for n in (1, 2)]"
    )
    lane = run_checks.Lane(name="two", command=[sys.executable, "-c", code], report_path=reports / "r-*.json")
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), tmp_path / "out")
    assert "missing JSON report" in summary["lanes"][0]["failure_reasons"]


def test_model_lanes_leave_places_for_the_other_lanes(run_checks) -> None:
    model = [
        run_checks.Lane(name=f"model-{n}", command=[], est_seconds=100 - n, uses_model=True) for n in range(6)
    ]
    other = [run_checks.Lane(name=f"other-{n}", command=[], est_seconds=10 - n) for n in range(2)]
    waiting, running = [*other, *model], []
    while waiting:
        lane = run_checks._next_lane(waiting, running)
        waiting.remove(lane)
        running.append(lane)
    assert [lane.name for lane in running] == [
        "model-0", "model-1", "model-2", "model-3", "other-0", "other-1", "model-4", "model-5",
    ]


def test_no_lane_starts_after_the_stop(run_checks, tmp_path: Path) -> None:
    registry = run_checks._ProcessRegistry(tmp_path)
    started: list[str] = []

    def _runner(lane):
        started.append(lane.name)
        registry.stop_all()

    lanes = [run_checks.Lane(name=f"lane-{n}", command=[]) for n in range(3)]
    run_checks._run_parallel(lanes, max_workers=1, runner=_runner, interrupted=registry.interrupted.is_set)
    assert len(started) == 1
    with pytest.raises(RuntimeError, match="No new lane"):
        registry.run([sys.executable, "-c", "pass"])


def test_lane_times_do_not_include_a_lane_with_a_longer_name(run_checks, tmp_path: Path) -> None:
    for name, seconds in (("eval-12", 1.0), ("eval-hard-34", 5.0)):
        line = json.dumps({"k": "model", "v": seconds}) + "\n"
        (tmp_path / f"{name}.jsonl").write_text(line, encoding="utf-8")
    assert run_checks._read_lane_stats(tmp_path, "eval")["model"] == 1.0


def test_sabotage_marker_is_the_error_name_that_the_product_logs() -> None:
    """The product log keeps only the class name of a reranker error, not its text."""
    script = textwrap.dedent(
        """\
        from ai_memory_mcp.rerank import CrossEncoderReranker, RerankerUnavailable
        try:
            CrossEncoderReranker().score("q", ["d"])
        except RerankerUnavailable as exc:
            print(type(exc).__name__)
        """
    )
    env = _hook_env(SABOTAGE="gte_unavailable")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.stdout.strip() == "check_runner sabotage: gte_unavailable", result.stderr


def test_compare_shows_changed_private_text_and_a_missing_report(run_checks, tmp_path: Path) -> None:
    def _result(name: str, report_path: Path):
        return run_checks.LaneResult(
            name=name, passed=True, expected="pass", expected_reason=None, exit_code=0,
            elapsed_seconds=1.0, lock_wait_seconds=0.0, report_path=str(report_path),
            kind="eval", private=True, headline="-",
        )

    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps({"lines": ["private value 1"]}), encoding="utf-8")
    new.write_text(json.dumps({"lines": ["private value 2"]}), encoding="utf-8")
    old_lane = {"name": "text", "passed": True, "headline": "-", "report_path": str(old)}
    (tmp_path / "summary.json").write_text(json.dumps({"lanes": [old_lane]}), encoding="utf-8")

    changes = run_checks.compare_eval_reports([_result("text", new), _result("added", new)], tmp_path)
    assert changes["text"]["line_status"] == "different"
    assert changes["added"]["missing"] is True
    rendered = run_checks.render_summary({"verdict": "PASS", "out_dir": "", "lanes": [], "compare": changes})
    assert "added: no report to compare" in rendered
    assert "private value" not in rendered
    assert run_checks.compare_eval_reports([_result("text", old)], tmp_path)["text"]["line_status"] == "same"


def test_quick_merge_refuses_lost_or_repeated_rows(quick_eval) -> None:
    cases = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert quick_eval._merge_rows(cases, [[{"id": "a"}, {"id": "c"}], [{"id": "b"}]]) == cases
    for parts in ([[{"id": "a"}], [{"id": "b"}]], [[{"id": "a"}, {"id": "c"}], [{"id": "a"}, {"id": "b"}]]):
        with pytest.raises(RuntimeError, match="rows for 3 questions"):
            quick_eval._merge_rows(cases, parts)


def test_quick_gate_refuses_a_baseline_of_a_different_contract(quick_eval) -> None:
    baseline = {"contract_sha256": "old", "providers": {"model2vec": {"headline": {}}}}
    report = quick_eval.build_quick_report(
        suite="eval", rows=[], embedding_provider="model2vec", reranker="gte",
        contract_sha256="new", baseline=baseline,
    )
    assert report["gate"]["passed"] is False


def test_quick_gate_refuses_a_run_without_a_recorded_value(quick_eval) -> None:
    baseline = {"contract_sha256": "same", "providers": {"model2vec": {"headline": {"dev.mrr_at_10": 0.9}}}}
    report = quick_eval.build_quick_report(
        suite="eval", rows=[], embedding_provider="model2vec", reranker="gte",
        contract_sha256="same", baseline=baseline,
    )
    assert report["gate"]["failures"] == ["baseline: the run has no value for dev.mrr_at_10"]


# ---------------------------------------------------------------------------
# 9. Round 5 tests: number of questions, late files, shared lock, and output folder
# ---------------------------------------------------------------------------
def _passing_report(lane: Any, missing: int = 0) -> dict[str, Any]:
    """Return a report with a positive verdict. Each count is `missing` below the necessary number."""
    report: dict[str, Any] = {
        "gate": {"passed": True}, "summary": {"passed": True},
        "completed": True, "quality_failures": [], "performance_failures": [],
    }
    for path, count in lane.required_counts.items():
        *parents, last = path.split(".")
        section = report
        for name in parents:
            section = section.setdefault(name, {})
        section[last] = count - missing if parents else [{"id": str(n)} for n in range(count - missing)]
    return report


@pytest.mark.parametrize(
    ("name", "smallest"),
    [("quick-dev", 100), ("eval-model2vec-gte", 500), ("hard-model2vec-none", 100), ("eval-hashed-none", 500),
     ("e2e-release", 14), ("real-world-none", 6), ("real-world-gte", 6)],
)
def test_benchmark_with_fewer_questions_than_the_suite_fails(
    run_checks, tmp_path: Path, name: str, smallest: int
) -> None:
    mode = "quick" if name == "quick-dev" else "full"
    lanes = run_checks.build_lanes(mode, tree=PROJECT_ROOT, out_dir=tmp_path, python_bin="python")
    lane = next(lane for lane in lanes if lane.name == name)
    assert min(lane.required_counts.values()) >= smallest
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_passing_report(lane)), encoding="utf-8")
    assert run_checks.judge_benchmark(lane, path, 0).problems == []
    path.write_text(json.dumps(_passing_report(lane, missing=1)), encoding="utf-8")
    problems = run_checks.judge_benchmark(lane, path, 0).problems
    assert len(problems) == len(lane.required_counts)
    for problem, (count_path, count) in zip(problems, lane.required_counts.items()):
        assert problem.endswith(f"than before: {count_path} is {count - 1}, not {count}")


def test_each_benchmark_lane_knows_its_number_of_questions(run_checks, tmp_path: Path) -> None:
    for mode in ("quick", "full"):
        for lane in run_checks.build_lanes(mode, tree=PROJECT_ROOT, out_dir=tmp_path, python_bin="python"):
            assert bool(lane.required_counts) is (lane.kind != "pytest"), lane.name


def test_question_counts_agree_with_the_benchmark_programs(run_checks, quick_eval) -> None:
    """A new question or scenario changes these files, so nobody can forget the count."""
    from _check_lanes import count_questions
    from ai_memory_mcp import real_world_benchmark

    counts = count_questions(PROJECT_ROOT)
    for suite in ("eval", "hard"):
        cases = retrieval_eval.load_cases(retrieval_eval.eval_root(suite) / "cases.json")["cases"]
        assert counts[suite] == {"cases": len(cases)}
        assert counts["quick_pool"][f"suites.{suite}.cases"] == len(quick_eval.select_quick_cases(suite, cases))
    assert counts["e2e"] == {"scenarios": len(e2e_benchmark.SCENARIOS)}
    probes = Counter(case["kind"] for case in real_world_benchmark.probe_cases())
    assert counts["real_world"] == {
        "cases": len(real_world_benchmark.load_contract()["cases"]),
        **{f"metrics.probe_cases.{kind}": count for kind, count in probes.items()},
    }


def test_tree_without_question_files_is_refused(run_checks, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cannot count the questions"):
        run_checks.build_lanes("standard", tree=tmp_path, out_dir=tmp_path / "out", python_bin="python")


def test_private_evaluation_needs_all_questions_of_its_own_file(run_checks, tmp_path: Path) -> None:
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"cases": [{"id": "a"}, {"id": "b"}]}), encoding="utf-8")
    command = ["{python}", "-m", "ai_memory_mcp.retrieval_eval", "--cases", str(questions)]
    lanes_file = _write_lanes_file(
        tmp_path,
        {"name": "own-eval", "command": command, "report": "reports/a.json"},
        {"name": "own-text", "command": ["x"], "report": "reports/b.json", "required_counts": {"lines": 3}},
    )
    lanes = run_checks.build_lanes(
        "full", tree=PROJECT_ROOT, out_dir=tmp_path / "out", python_bin="python", lanes_file=lanes_file
    )
    assert [lane.required_counts for lane in lanes[-2:]] == [{"cases": 2}, {"lines": 3}]


@pytest.mark.parametrize(
    "counts", [{}, {"cases": []}, {"summary": {"passed": True, "scenarios_total": 0}}, {"queries": 0}]
)
@pytest.mark.parametrize("kind", ["eval", "e2e", "benchmark"])
def test_report_without_questions_never_passes(
    run_checks, tmp_path: Path, kind: str, counts: dict[str, Any]
) -> None:
    out = tmp_path / "out"
    report = {"gate": {"passed": True}, "summary": {"passed": True}, **counts}
    summary = _run(run_checks, [_fake_lane(run_checks, out, report, kind=kind)], _make_mini_tree(tmp_path), out)
    assert summary["verdict"] == "FAIL"
    assert "empty report" in summary["lanes"][0]["failure_reasons"][0]


def test_detached_process_does_not_run_during_the_next_quiet_lane(run_checks, tmp_path: Path) -> None:
    """A parallel lane and a quiet lane each start a process in its own session, and exit directly.

    The process is not Python, so only its parent can record it.
    """
    out = tmp_path / "out"
    leaves_a_process = f"""
        import os, pathlib, subprocess, sys
        pathlib.Path(sys.argv[1]).write_text({json.dumps(OK_REPORT)!r})
        child = subprocess.Popen(["sleep", "60"], start_new_session=True)
        pathlib.Path(sys.argv[1] + ".pid").write_text(str(child.pid))
        os._exit(0)
    """
    finds_no_process = f"""
        import json, pathlib, psutil, sys
        pids = [int(path.read_text()) for path in pathlib.Path(sys.argv[1]).parent.glob("*.pid")]
        running = [pid for pid in pids if psutil.pid_exists(pid)]
        pathlib.Path(sys.argv[1]).write_text(json.dumps({{"ok": not running, "cases": pids}}))
    """
    lanes = [
        _fake_lane(run_checks, out, name="parallel", code=leaves_a_process),
        _fake_lane(run_checks, out, name="quiet-1", code=finds_no_process, quiet=True),
        _fake_lane(run_checks, out, name="quiet-2", code=leaves_a_process, quiet=True),
        _fake_lane(run_checks, out, name="quiet-3", code=finds_no_process, quiet=True),
    ]
    summary = _run(run_checks, lanes, _make_mini_tree(tmp_path), out)
    assert summary["passed"] is True, summary["lanes"]
    assert len(list((out / "reports").glob("*.pid"))) == 2


def test_report_that_a_left_over_process_writes_does_not_count(run_checks, tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = f"""
        import subprocess, sys
        late = (
            "import pathlib, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); "
            "time.sleep(0.4); pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", late, sys.argv[1], {json.dumps(OK_REPORT)!r}], stdout=subprocess.PIPE
        )
        child.stdout.readline()
    """
    lane = _fake_lane(run_checks, out, code=code)
    summary = _run(run_checks, [lane], _make_mini_tree(tmp_path), out)
    assert lane.report_path.is_file()  # The process did write the report, but too late.
    assert summary["lanes"][0]["failure_reasons"] == ["missing JSON report"]


def test_output_folder_in_the_tree_needs_to_be_ignored_by_git(run_checks, tmp_path: Path) -> None:
    tree = _make_mini_tree(tmp_path)
    inside, ignored = tree / "check-out", tree / "runs" / "check-out"
    with pytest.raises(ValueError, match="in the source tree"):
        _run(run_checks, [_fake_lane(run_checks, inside)], tree, inside)
    subprocess.run(["git", "init", "--quiet"], cwd=tree, check=True)
    (tree / ".gitignore").write_text("runs/\n", encoding="utf-8")
    with pytest.raises(ValueError, match="in the source tree"):
        _run(run_checks, [_fake_lane(run_checks, inside)], tree, inside)
    assert not inside.exists()
    assert _run(run_checks, [_fake_lane(run_checks, ignored)], tree, ignored)["verdict"] == "PASS"


def test_cleanup_never_stops_a_program_that_got_the_number_of_an_ended_lane(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The numbers of two ended lanes belong to a single process and to the leader of a new group."""
    registry = run_checks._ProcessRegistry(tmp_path)
    start_process = subprocess.Popen
    single = start_process(["sleep", "60"])
    others = [single]
    lane = SimpleNamespace(pid=single.pid, wait=lambda: 0)

    def _start_new_group(_exit_code: int) -> None:
        others.append(start_process(["sleep", "60"], start_new_session=True))
        lane.pid = others[-1].pid

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_options: lane)
    try:
        registry.run(["lane"], lambda _exit_code: registry.stop_running())
        assert single.poll() is None
        registry.run(["lane"], _start_new_group)
        assert others[-1].poll() is None
    finally:
        for other in others:
            other.kill()
            other.wait()


def test_each_allowed_skip_is_the_name_of_a_test(run_checks) -> None:
    from _check_reports import ALLOWED_SKIPS

    for name in ALLOWED_SKIPS:
        module, _, function = name.partition("::")
        source = (PROJECT_ROOT / f"{module.replace('.', '/')}.py").read_text(encoding="utf-8")
        assert f"\ndef {function}(" in source, name


def test_lane_does_not_import_from_the_python_path_of_the_user(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other-tree"
    other.mkdir()
    (other / "deleted_module.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(other))
    out = tmp_path / "out"
    summary = _run(
        run_checks, [_fake_lane(run_checks, out, code="import deleted_module")], _make_mini_tree(tmp_path), out
    )
    assert summary["lanes"][0]["exit_code"] == 1


def test_collected_count_comes_from_the_summary_line(run_checks, tmp_path: Path) -> None:
    tree = _make_mini_tree(tmp_path)
    (tree / "tests" / "test_ids.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('text', ['1 test collected', 'b', 'c'])\n"
        "def test_text(text):\n    pass\n",
        encoding="utf-8",
    )
    count = run_checks._collect_expected_tests(sys.executable, tree, ["tests/test_ids.py"], dict(os.environ))
    assert count == 3


def test_repeated_test_name_does_not_replace_a_missing_test(run_checks, tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    case = '<testcase classname="tests.test_a" name="test_one"/>'
    path.write_text(f"<testsuites><testsuite>{case}{case}</testsuite></testsuites>", encoding="utf-8")
    assert run_checks.judge_pytest(path, 0, collected=2).problems == [
        "test count 1 is lower than collected count 2"
    ]


def test_two_runs_with_different_output_folders_use_one_model_lock(run_checks, tmp_path: Path) -> None:
    tree, locks = _make_mini_tree(tmp_path), set()
    code = f"""
        import json, os, pathlib, sys
        report = {{**{OK_REPORT!r}, "lock": os.environ["CHECK_RUNNER_MODEL_LOCK_PATH"]}}
        pathlib.Path(sys.argv[1]).write_text(json.dumps(report))
    """
    for out in (tmp_path / "out-1", tmp_path / "out-2"):
        lane = _fake_lane(run_checks, out, code=code)
        assert _run(run_checks, [lane], tree, out)["passed"] is True
        locks.add(json.loads(lane.report_path.read_text(encoding="utf-8"))["lock"])
    assert len(locks) == 1


def test_model_lock_moves_to_one_fixed_file_when_the_cache_folder_is_read_only(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    unwritable = tmp_path / "file" / "model.lock"
    shared = tmp_path / "shared.lock"
    monkeypatch.setattr(run_checks, "MODEL_LOCKS", (unwritable, shared))
    assert run_checks._model_lock_file() == str(shared)
    monkeypatch.setattr(run_checks, "MODEL_LOCKS", (unwritable,))
    with pytest.raises(ValueError, match="Cannot write a lock file"):
        run_checks._model_lock_file()


def test_fixed_lock_file_does_not_change_with_the_temporary_folder_of_the_user(tmp_path: Path) -> None:
    script = "import run_checks; print(run_checks.MODEL_LOCKS[1])"
    outputs = [
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "scripts"), "TMPDIR": folder},
        ).stdout
        for folder in ("/tmp", str(tmp_path))
    ]
    assert outputs == ["/tmp/ai-memory-mcp-model.lock\n"] * 2


def test_history_rows_of_a_different_profile_and_blank_lines_do_not_count(run_checks, tmp_path: Path) -> None:
    from _check_lanes import count_questions

    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    for name in ("eval", "eval-hard", "real-world"):
        (benchmarks / name).symlink_to(PROJECT_ROOT / "benchmarks" / name)
    rows = [
        {"benchmark": benchmark, "config": config, "metrics": {name: count}}
        for benchmark, config, name, count in (
            ("real_world_benchmark", {"profile": "standard"}, "cases", 17),
            ("e2e_benchmark", {"mode": "release"}, "scenarios_total", 14),
            ("real_world_benchmark", {"profile": "smoke"}, "cases", 5),
            ("e2e_benchmark", {"mode": "quick"}, "scenarios_total", 1),
        )
    ]
    text = "\n\n".join(map(json.dumps, rows)) + "\n\n"
    (benchmarks / "history.jsonl").write_text(text, encoding="utf-8")
    counts = count_questions(tmp_path)
    assert counts["real_world"]["cases"] == 17
    assert counts["e2e"] == {"scenarios": 14}


@pytest.mark.parametrize(
    ("values", "problems"),
    [
        ({"cases": [{"id": "a"}, {"id": "b"}], "lines": []}, 0),
        ({"cases": [{"id": "a"}, {"id": "a"}]}, 1),
        ({"cases": [{"scenario_id": "a"}, {"scenario_id": "a"}]}, 1),
        ({"cases": ["text", "text"]}, 0),
        ({"cases": True}, 2),
        ({"cases": [], "lines": ["text"]}, 2),
    ],
)
def test_only_different_questions_count(run_checks, tmp_path: Path, values: dict[str, Any], problems: int) -> None:
    lane = _fake_lane(run_checks, tmp_path, required_counts={"cases": 2})
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"ok": True, **values}), encoding="utf-8")
    assert len(run_checks.judge_benchmark(lane, path, 0).problems) == problems


def test_lanes_file_without_lanes_shows_that_no_private_lane_ran(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def _stop(*_args: Any, **options: Any) -> None:
        seen.update(options)
        raise ValueError("stop")

    monkeypatch.setattr(run_checks, "run_lanes", _stop)
    own_lane = {"name": "own", "command": ["x"], "report": "reports/own.json"}
    for lanes, has_private_lanes in (([], False), ([own_lane], True)):
        run_checks.main(["full", "--lanes-file", str(_write_lanes_file(tmp_path, *lanes)), "--out", str(tmp_path)])
        assert seen["has_private_lanes"] is has_private_lanes


def test_cleanup_works_when_a_sandbox_hides_the_process_list(
    run_checks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _denied() -> list[int]:
        raise PermissionError("process list")

    monkeypatch.setattr("psutil.pids", _denied)
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        (tmp_path / f"{child.pid}.pid").write_text("", encoding="utf-8")
        registry = run_checks._ProcessRegistry(tmp_path)
        registry.run(["true"], int)
        registry.stop_running()
        assert child.wait(timeout=5) == -signal.SIGTERM
    finally:
        child.kill()
        child.wait()
