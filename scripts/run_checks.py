#!/usr/bin/env python3
"""Run the tests, benchmarks, and negative controls with one PASS or FAIL verdict.

docs/development.md describes the levels. This file starts the lanes and writes the verdict.
_check_lanes.py has the lanes, _check_reports.py the rules for a result, and _check_processes.py
the start and stop of processes. _quick_eval.py is the program of the quick level. Python loads
the code in _check_hook/ in each process of a run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
HOOK_DIR = _SCRIPTS_DIR / "_check_hook"
sys.path[:0] = [str(_SCRIPTS_DIR), str(HOOK_DIR)]

import check_shared  # noqa: E402
from _check_lanes import Lane, build_lanes, validate_lanes  # noqa: E402
from _check_processes import _ProcessRegistry  # noqa: E402
from _check_reports import (  # noqa: E402
    Judgement, compare_eval_reports, extract_headline, judge_benchmark, judge_pytest,
)
from _common import venv_python  # noqa: E402

QUICK_NOTICE = "quick: development questions only, not a release result"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ai-memory-mcp" / "quick-score-cache"
# All runs on this machine use the first of these files that they can write, because they share the GPU.
# The second path does not use TMPDIR, because that folder can differ between runs.
MODEL_LOCKS = (DEFAULT_CACHE_DIR.parent / "model.lock", Path("/tmp/ai-memory-mcp-model.lock"))
PARALLEL_LANES = 6
# A lane that waits for the model lock holds its place. So some places stay free for the other lanes.
PARALLEL_MODEL_LANES = 4

# "1771/1824 tests collected (53 deselected)": the first number is the selection.
_COLLECTED_RE = re.compile(r"(\d+)(?:/\d+)?\s+tests?\s+collected")


@dataclass
class LaneResult:
    name: str
    passed: bool
    expected: str
    expected_reason: str | None
    exit_code: int
    elapsed_seconds: float
    lock_wait_seconds: float
    report_path: str | None
    kind: str
    private: bool
    model_seconds: float = 0.0
    headline: str = ""
    failure_reasons: list[str] = field(default_factory=list)
    failed_tests: list[str] = field(default_factory=list)
    test_counts: dict[str, int] | None = None
    cache_stats: dict[str, int] | None = None


@dataclass
class _Run:
    """The parts that all lanes of one run share."""
    tree: Path
    out_dir: Path
    python: str
    partial: bool
    cache_env: dict[str, str]
    progress: Callable[[str], None]
    registry: _ProcessRegistry


# --- source tree ---


def compute_tree_digest(tree: Path) -> str:
    """Hash the names and the content of all source files."""
    if (tree / ".git").exists():
        command = ["git", "ls-files", "-co", "--exclude-standard", "-z"]
        names = subprocess.run(command, cwd=tree, capture_output=True, check=True).stdout.split(b"\0")
        files = {tree / os.fsdecode(name) for name in names if name}
    else:
        ignored = {"__pycache__", "runs"}
        parts = {path: path.relative_to(tree).parts for path in tree.rglob("*")}
        files = [path for path in parts if not any(name[0] == "." or name in ignored for name in parts[path])]
    digest = hashlib.sha256()
    for path in sorted(files):
        if path.is_file():
            content = path.read_bytes()
            digest.update(f"{path.relative_to(tree).as_posix()}\0{len(content)}\0".encode("utf-8"))
            digest.update(content)
    return digest.hexdigest()


def _refuse_output_in_tree(tree: Path, out_dir: Path) -> None:
    """Refuse an output folder whose files change the digest of the tree."""
    if out_dir.is_relative_to(tree):
        command = ["git", "check-ignore", "--quiet", f"{out_dir}/"]
        if subprocess.run(command, cwd=tree, capture_output=True).returncode != 0:
            raise ValueError(f"The output directory is in the source tree. Use a different one: {out_dir}")


def _python_for_tree(tree: Path) -> str:
    candidate = venv_python(tree / ".venv")
    return str(candidate) if candidate.is_file() else sys.executable


# --- one lane ---


def _model_lock_file() -> str:
    for path in MODEL_LOCKS:
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.open("a").close()
            return str(path)
    raise ValueError(f"Cannot write a lock file for the model: {MODEL_LOCKS}")


def _lane_environment(lane: Lane, run: _Run) -> dict[str, str]:
    """Return the environment of the user, without the settings that can change a result."""
    removed = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONOPTIMIZE", "PYTHONPYCACHEPREFIX")
    env = {
        name: value for name, value in os.environ.items()
        if name not in removed and not name.startswith(check_shared.PREFIX)
    }
    env["PYTHONPATH"] = os.pathsep.join([str(HOOK_DIR), str(run.tree / "src")])
    env[check_shared.LANE] = lane.name
    env[check_shared.LOCK_FILE] = _model_lock_file()
    env[check_shared.STATS_DIR] = str(run.out_dir / ".lane-stats")
    env[check_shared.PID_DIR] = str(run.out_dir / ".child-pids")
    return {**env, **(run.cache_env if lane.kind == "quick_pool" else {}), **lane.env}


def _collect_expected_tests(python: str, tree: Path, selection: Sequence[str], env: dict[str, str]) -> int:
    """Return how many tests pytest selects."""
    command = [python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-o", "addopts="]
    listing = subprocess.run([*command, *selection], cwd=tree, env=env, capture_output=True, text=True)
    if listing.returncode == 5:  # Pytest found no tests.
        return 0
    counts = _COLLECTED_RE.findall(listing.stdout)
    if listing.returncode != 0 or not counts:
        output = listing.stdout + listing.stderr
        raise RuntimeError(f"pytest --collect-only exited {listing.returncode}: {output}")
    return int(counts[-1])  # A test ID before the summary line can contain the same words.


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _find_report(lane: Lane, out_dir: Path) -> Path | None:
    pattern = lane.report_path.resolve().relative_to(out_dir.resolve())
    matches = list(out_dir.glob(str(pattern)))
    return matches[0] if len(matches) == 1 else None


def _execute_and_judge(lane: Lane, run: _Run) -> tuple[int, Path | None, Judgement]:
    env = _lane_environment(lane, run)
    collected = 0
    if lane.kind == "pytest":
        try:
            collected = _collect_expected_tests(run.python, run.tree, lane.pytest_collect_args, env)
        except RuntimeError as exc:
            return 2, None, Judgement([f"pytest collection failed: {exc}"])

    def judge(exit_code: int) -> tuple[int, Path | None, Judgement]:
        report_path = _find_report(lane, run.out_dir)
        if lane.kind == "pytest":
            return exit_code, report_path, judge_pytest(report_path, exit_code, collected)
        return exit_code, report_path, judge_benchmark(lane, report_path, exit_code)

    with (run.out_dir / "logs" / f"{lane.name}.log").open("wb") as log:
        return run.registry.run(lane.command, judge, cwd=run.tree, env=env, stdout=log, stderr=log)


def _read_lane_stats(stats_dir: Path, lane_name: str) -> Counter[str]:
    """Add the values that the hook recorded in all processes of the lane."""
    totals: Counter[str] = Counter()
    for path in stats_dir.glob("*.jsonl"):
        if path.stem.rpartition("-")[0] == lane_name:
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                totals[record["k"]] += record["v"]
    return totals


def _run_lane(lane: Lane, run: _Run, *, latency_valid: bool) -> LaneResult:
    run.progress(f"[start] {lane.name} ({'quiet' if lane.quiet else 'parallel'})")
    started = time.perf_counter()
    exit_code, report_path, judgement = _execute_and_judge(lane, run)
    if judgement.report:
        if run.partial:  # Both marks are for record_benchmark_history.py.
            judgement.report["partial"] = True
        if not latency_valid:
            judgement.report["latency_valid"] = False
        _write_json(report_path, judgement.report)

    stats = _read_lane_stats(run.out_dir / ".lane-stats", lane.name)
    cache_stats = None
    if lane.kind == "quick_pool":
        recheck = judgement.report.get("cache_recheck") or {}
        cache_stats = {
            "hits": int(stats["cache_hit"]), "misses": int(stats["cache_miss"]),
            "rechecks": recheck.get("rechecked", 0), "mismatches": recheck.get("mismatches", 0),
        }
    result = LaneResult(
        name=lane.name, kind=lane.kind, private=lane.private,
        expected=lane.expected, expected_reason=lane.expected_reason,
        passed=not judgement.problems, failure_reasons=judgement.problems, exit_code=exit_code,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        lock_wait_seconds=round(stats["wait"], 3), model_seconds=round(stats["model"], 3),
        report_path=str(report_path) if report_path else None,
        headline=extract_headline(lane.kind, judgement),
        failed_tests=judgement.failed_tests, test_counts=judgement.test_counts, cache_stats=cache_stats,
    )
    run.progress(f"[done]  {_lane_line(asdict(result))}")
    return result


# --- all lanes ---


def _next_lane(waiting: list[Lane], running: Iterable[Lane]) -> Lane:
    """Return the longest lane. If enough model lanes run, prefer a lane without the model."""
    if sum(lane.uses_model for lane in running) >= PARALLEL_MODEL_LANES:
        waiting = [lane for lane in waiting if not lane.uses_model] or waiting
    return max(waiting, key=lambda lane: lane.est_seconds)


def _run_parallel(
    lanes: Sequence[Lane], *, max_workers: int,
    runner: Callable[[Lane], LaneResult], interrupted: Callable[[], bool],
) -> dict[str, LaneResult]:
    waiting = list(lanes)
    running: dict[Future[LaneResult], Lane] = {}
    results: dict[str, LaneResult] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while running or (waiting and not interrupted()):
            while waiting and len(running) < max_workers and not interrupted():
                lane = _next_lane(waiting, running.values())
                waiting.remove(lane)
                running[pool.submit(runner, lane)] = lane
            for finished in wait(running, return_when=FIRST_COMPLETED).done:
                results[running.pop(finished).name] = finished.result()
    return results


@contextlib.contextmanager
def _stop_processes_at_end(run: _Run) -> Iterator[None]:
    """Stop all processes of the run at its end, and also after Ctrl-C or SIGTERM."""

    def on_signal(signum: int, _frame: Any) -> None:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        run.progress(f"[signal] received signal {signum}; stopping all processes of the run")
        run.registry.stop_all()
        raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, on_signal)
    try:
        yield
    finally:
        run.registry.stop_all()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _cache_environment(out_dir: Path, cache_dir: Path) -> dict[str, str]:
    """Return the settings of the quick level that save work between two runs."""
    return {
        check_shared.CACHE_DB: str(cache_dir.resolve() / "gte-scores.sqlite3"),
        check_shared.CACHE_HIT_LOG_DIR: str(out_dir / ".cache-hits"),
        # Without saved bytecode, each of the 9 processes compiles torch and transformers again.
        "PYTHONPYCACHEPREFIX": str(cache_dir.resolve() / "bytecode"),
        "PYTHONDONTWRITEBYTECODE": "",
    }


def _run_all(lanes: Sequence[Lane], run: _Run, max_workers: int) -> list[LaneResult]:
    """Run the parallel lanes. Then run each quiet lane alone, without processes of earlier lanes."""
    parallel = [lane for lane in lanes if not lane.quiet]
    with _stop_processes_at_end(run):
        results = _run_parallel(
            parallel, max_workers=max_workers, interrupted=run.registry.interrupted.is_set,
            runner=lambda lane: _run_lane(lane, run, latency_valid=len(parallel) == 1),
        )
        for lane in lanes:
            if lane.quiet:
                run.registry.stop_running()
                results[lane.name] = _run_lane(lane, run, latency_valid=True)
    return [results[lane.name] for lane in lanes]


def _final_values(results: list[LaneResult], digest_changed: bool, partial_note: str) -> dict[str, Any]:
    passed = all(result.passed for result in results) and not digest_changed
    return {
        "verdict": f"PASS{partial_note}" if passed else "FAIL",
        "passed": passed, "reason": None, "digest_changed": digest_changed,
        "failed_lanes": [result.name for result in results if not result.passed],
        "failed_tests": [test for result in results for test in result.failed_tests],
        "cache": next((result.cache_stats for result in results if result.cache_stats), None),
        "lanes": [asdict(result) for result in results],
    }


def run_lanes(
    lanes: Sequence[Lane], *, mode: str, tree: Path, out_dir: Path,
    python_bin: str | None = None, compare_dir: Path | None = None, max_workers: int = PARALLEL_LANES,
    cache_dir: Path | None = None, use_cache: bool = True,
    total_lanes_in_mode: int | None = None, has_private_lanes: bool = False,
    before_end_hook: Callable[[], None] | None = None, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the lanes and return the summary. `before_end_hook` lets a test change the tree."""
    tree, out_dir = tree.resolve(), out_dir.resolve()
    validate_lanes(lanes, out_dir)
    _refuse_output_in_tree(tree, out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {out_dir}")
    # A lane gets no folder of its own: some programs refuse an output folder that exists.
    for folder in ("reports", "logs", ".lane-stats", ".child-pids"):
        (out_dir / folder).mkdir(parents=True)

    started = time.perf_counter()
    lanes_total = total_lanes_in_mode or len(lanes)
    run = _Run(
        tree=tree, out_dir=out_dir, python=python_bin or _python_for_tree(tree),
        partial=len(lanes) < lanes_total, cache_env={}, registry=_ProcessRegistry(out_dir / ".child-pids"),
        progress=progress or (lambda message: print(message, flush=True)),
    )
    if mode == "quick" and use_cache:
        run.cache_env = _cache_environment(out_dir, cache_dir or DEFAULT_CACHE_DIR)

    # A run that stops early leaves this verdict.
    summary: dict[str, Any] = {
        "verdict": "FAIL", "passed": False, "reason": "not finished", "mode": mode,
        "notice": QUICK_NOTICE if mode == "quick" else None,
        "private_lanes_notice": "private lanes: none" if mode == "full" and not has_private_lanes else None,
        "partial": run.partial, "lanes_run": len(lanes), "lanes_total": lanes_total,
        "tree": str(tree), "out_dir": str(out_dir), "run_at": datetime.now(timezone.utc).isoformat(),
        "digest_start": compute_tree_digest(tree), "lanes": [],
    }
    _write_json(out_dir / "summary.json", summary)
    results = _run_all(lanes, run, max_workers)
    if before_end_hook is not None:
        before_end_hook()

    summary["digest_end"] = compute_tree_digest(tree)
    partial_note = f" (partial: {len(lanes)} of {lanes_total} lanes)" if run.partial else ""
    summary.update(_final_values(results, summary["digest_end"] != summary["digest_start"], partial_note))
    if compare_dir is not None:
        summary["compare"] = compare_eval_reports(results, compare_dir)
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    _write_json(out_dir / "summary.json", summary)
    return summary


# --- text output ---


def _lane_line(lane: dict[str, Any]) -> str:
    return (
        f"{lane['name']:<26} {'PASS' if lane['passed'] else 'FAIL'} {lane['elapsed_seconds']:>7.2f}s  "
        f"model={lane['model_seconds']:>6.2f}s  lock={lane['lock_wait_seconds']:>6.2f}s  {lane['headline']}"
    )


def _compare_line(name: str, change: dict[str, Any]) -> str:
    if change.get("missing"):
        return f"  {name}: no report to compare"
    if change["private"]:
        return f"  {name}: {change['changed_count']} changed row(s) (private; line: {change['line_status']})"
    changed, holdout = change["dev_changed_ids"], change["holdout_changed_count"]
    ids = ", ".join(changed) or "none"
    return f"  {name}: dev changed ({len(changed)}): {ids}; holdout changed: {holdout}"


def render_summary(summary: dict[str, Any]) -> str:
    lanes = summary["lanes"]
    lines = [summary["verdict"], summary.get("private_lanes_notice"), summary.get("notice")]
    if summary.get("digest_changed"):
        lines.append(f"DIGEST CHANGED: {summary['digest_start'][:12]} -> {summary['digest_end'][:12]}")
    failed = [lane for lane in lanes if not lane["passed"]]
    lines += [f"FAILED LANE: {lane['name']}: {'; '.join(lane['failure_reasons'])}" for lane in failed]
    lines += [f"FAILED TEST: {test}" for test in summary.get("failed_tests", [])]
    lines += [f"  {_lane_line(lane)}" for lane in lanes]
    if summary.get("cache"):
        lines.append("Score cache: " + " ".join(f"{name}={n}" for name, n in summary["cache"].items()))
    if summary.get("compare"):
        lines.append("Compare against previous output:")
        lines += [_compare_line(name, change) for name, change in summary["compare"].items()]
    lines.append(f"Total: {summary.get('elapsed_seconds', 0.0):.2f}s")
    lines.append(f"Summary: {Path(summary['out_dir']) / 'summary.json'}")
    return "\n".join(filter(None, lines))


# --- command line ---


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tests, benchmarks, and controls with one verdict.")
    parser.add_argument("mode", choices=("quick", "standard", "full"))
    parser.add_argument("--tree", type=Path, default=_SCRIPTS_DIR.parent, help="Source tree to check.")
    parser.add_argument("--out", type=Path, help="Empty or new output directory.")
    parser.add_argument("--compare", type=Path, help="Output directory of an earlier run.")
    parser.add_argument("--lanes-file", type=Path, help="Private lanes for the full level.")
    parser.add_argument("--only", nargs="+", help="Run only these lanes. The verdict is then partial.")
    parser.add_argument("--tests", nargs="+", default=[], help="Test files to add to the quick level.")
    parser.add_argument("--cache-dir", type=Path, help="Folder for the score cache of the quick level.")
    parser.add_argument("--no-cache", action="store_true", help="Do not use the score cache.")
    args = parser.parse_args(argv)
    if args.lanes_file and args.mode != "full":
        parser.error("--lanes-file is only valid with mode 'full'.")
    if args.mode != "quick" and (args.tests or args.cache_dir or args.no_cache):
        parser.error("--tests, --cache-dir, and --no-cache are only valid with mode 'quick'.")
    if args.compare and not (args.compare / "summary.json").is_file():
        parser.error(f"--compare needs the output directory of an earlier run: {args.compare}")
    return args


def _select_lanes(lanes: list[Lane], only: list[str]) -> list[Lane]:
    if unknown := set(only) - {lane.name for lane in lanes}:
        raise ValueError(f"Unknown lane name(s): {', '.join(sorted(unknown))}")
    return [lane for lane in lanes if lane.name in only]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    tree = args.tree.resolve()
    python = _python_for_tree(tree)
    out_dir = (args.out or Path(tempfile.mkdtemp(prefix=f"ai-memory-checks-{args.mode}-"))).resolve()
    try:
        all_lanes = build_lanes(
            args.mode, tree=tree, out_dir=out_dir, python_bin=python,
            extra_tests=args.tests, lanes_file=args.lanes_file,
        )
        summary = run_lanes(
            _select_lanes(all_lanes, args.only) if args.only else all_lanes,
            mode=args.mode, tree=tree, out_dir=out_dir, python_bin=python, compare_dir=args.compare,
            cache_dir=args.cache_dir, use_cache=not args.no_cache,
            total_lanes_in_mode=len(all_lanes), has_private_lanes=any(lane.private for lane in all_lanes),
        )
    except ValueError as exc:
        print(f"FAIL\n{exc}", flush=True)
        return 2
    except KeyboardInterrupt:
        print("FAIL\nINTERRUPTED: stopped all processes of the run", flush=True)
        return 130
    print(render_summary(summary), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
