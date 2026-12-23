#!/usr/bin/env python3
"""Run the development questions of both evaluation suites in one pool of worker processes.

The parent process builds and indexes one world for each suite. Each worker
opens these worlds and scores every n-th question. The parent puts the rows back
in order, applies the gate, and scores a sample of the cache hits again.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent / "_check_hook"))
import check_shared  # noqa: E402

from ai_memory_mcp import rerank, retrieval_eval  # noqa: E402
from ai_memory_mcp.freshness import reconcile_markdown  # noqa: E402
from ai_memory_mcp.service import MemoryService  # noqa: E402

QUICK_NOTICE = "quick: development questions only, not a release result"
WORKERS = 8


# --- score cache ---


class ScoreCache:
    """The saved reranker scores, and a model in this process that checks a sample.

    A background thread calculates the fingerprint and loads the model, because this takes some seconds.
    """

    def __init__(self, database: Path, hit_log_dir: Path) -> None:
        self._database = database
        self._hit_log_dir = hit_log_dir
        self._reranker = rerank.CrossEncoderReranker()
        self._background = ThreadPoolExecutor(max_workers=1)
        self._fingerprint = self._background.submit(check_shared.model_fingerprint)

    def worker_environment(self) -> dict[str, str]:
        """Turn the cache on for the workers. It stays off in this process."""
        environment = {check_shared.CACHE_FINGERPRINT: self._fingerprint.result()}
        if self._database.is_file():
            self._background.submit(self._reranker._load)  # Later than the builds: it slows them.
        return environment

    def recheck(self) -> dict[str, Any]:
        scorer = self._reranker.score
        return verify_cache_rechecks(cache_db=self._database, hit_log_dir=self._hit_log_dir, scorer=scorer)


def verify_cache_rechecks(
    *, cache_db: Path, hit_log_dir: Path, scorer: Callable[[str, list[str]], list[float]]
) -> dict[str, Any]:
    """Score a random 5% (at least 5) of the cache hits again. Each float must be identical."""
    logs = [log.read_text(encoding="utf-8").splitlines() for log in hit_log_dir.glob("hits-*.jsonl")]
    hits = {hit["key"]: hit for log in logs for hit in map(json.loads, log)}
    sample_size = min(len(hits), max(5, math.ceil(len(hits) * 0.05)))
    sample = random.SystemRandom().sample(sorted(hits), sample_size)
    result = {"rechecked": len(sample), "mismatches": 0, "ok": True, "reason": ""}
    for key in sample:
        hit = hits[key]
        if scorer(hit["query"], hit["documents"]) != hit["scores"]:
            moved_to = _move_cache_aside(cache_db)
            reason = f"score cache mismatch on recheck (key {key[:12]}). The cache is now {moved_to}"
            return {**result, "mismatches": 1, "ok": False, "reason": reason}
    return result


def _move_cache_aside(cache_db: Path) -> Path:
    target = cache_db.with_name(f"{cache_db.name}.bad-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    for suffix in ("", "-wal", "-shm"):
        source = Path(f"{cache_db}{suffix}")
        if source.exists():
            source.replace(f"{target}{suffix}")
    return target


# --- parent process ---


def select_quick_cases(suite: str, cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the development questions. The hard suite adds only its answerable questions."""
    dev = [case for case in cases if case["split"] == "dev"]
    return [case for case in dev if suite == "eval" or retrieval_eval._case_kind(case) == "answerable"]


def _build_world(
    suite: str, cases: Sequence[dict[str, Any]] | None, world_dir: Path, **models: str
) -> dict[str, Any]:
    """Build and index the world of one suite. Return what a worker needs to open it."""
    root = retrieval_eval.eval_root(suite)
    content = retrieval_eval.load_cases(root / "cases.json")
    opening = {
        "restricted_canaries": content.get("restricted_canaries", []),
        "hidden_subpaths": content.get("hidden_paths", []),
    }
    fixtures = root / "fixtures"
    world = retrieval_eval.build_world(
        world_dir, vault=fixtures / "vault", artifacts_json=fixtures / "artifacts.json", **opening, **models
    )
    with retrieval_eval.fixed_ranking_clock():
        sync = MemoryService(world.settings).sync()
        if not sync.ok:
            raise RuntimeError(f"The {suite} corpus did not index: {sync.errors}")
        reconcile_markdown(world.settings)
    selected = select_quick_cases(suite, content["cases"] if cases is None else cases)
    return {"world_dir": str(world_dir), "opening": opening, "cases": selected}


def run_quick_suites(
    *, suites: Sequence[str] = ("eval", "hard"), workers: int = WORKERS,
    embedding_provider: str = retrieval_eval.SHIPPING_PROVIDER,
    reranker: str = retrieval_eval.SHIPPING_RERANKER,
    cases_overrides: dict[str, list[dict[str, Any]]] | None = None,
    env: dict[str, str] | None = None, score_cache: ScoreCache | None = None,
) -> dict[str, dict[str, Any]]:
    """Return one report for each suite. `cases_overrides` replaces the questions in a test."""
    overrides = cases_overrides or {}
    models = {"embedding_provider": embedding_provider, "reranker": reranker}
    with tempfile.TemporaryDirectory(prefix="ai-memory-quick-") as temp:
        folder = Path(temp)
        worlds = {
            suite: _build_world(suite, overrides.get(suite), folder / f"world-{suite}", **models)
            for suite in suites
        }
        worker_env = dict(os.environ if env is None else env)
        if score_cache is not None:
            worker_env.update(score_cache.worker_environment())
        outputs = _run_workers({"workers": workers, "models": models, "worlds": worlds}, folder, worker_env)

    reports = {}
    for suite, world in worlds.items():
        root = retrieval_eval.eval_root(suite)
        baseline_file = root / retrieval_eval.baseline_name(reranker)
        reports[suite] = build_quick_report(
            suite=suite, rows=_merge_rows(world["cases"], [output[suite]["rows"] for output in outputs]),
            baseline=None if suite in overrides else json.loads(baseline_file.read_text(encoding="utf-8")),
            contract_sha256=retrieval_eval.verify_contract(root),
            execution_proof=dict(sum((Counter(output[suite]["proof"]) for output in outputs), Counter())),
            **models,
        )
    return reports


def _run_workers(spec: dict[str, Any], folder: Path, env: dict[str, str]) -> list[dict[str, Any]]:
    (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker-folder", str(folder), "--worker"]
    processes = [subprocess.Popen([*command, str(number)], env=env) for number in range(spec["workers"])]
    try:
        exit_codes = [process.wait() for process in processes]
    finally:
        for process in processes:
            process.kill()  # Does nothing after a normal end.
    if any(exit_codes):
        raise RuntimeError(f"A quick worker failed. Exit codes: {exit_codes}. The log shows the error.")
    return [_read_json(folder / f"rows-{number}.json") for number in range(spec["workers"])]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_rows(cases: list[dict[str, Any]], parts: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Put the rows of all workers in the order of the questions, one row for each question."""
    rows = {row["id"]: row for part in parts for row in part}
    if len(rows) != len(cases) or sum(map(len, parts)) != len(cases):
        raise RuntimeError(f"The workers returned {sum(map(len, parts))} rows for {len(cases)} questions.")
    return [rows[case["id"]] for case in cases]


def build_quick_report(
    *, suite: str, rows: list[dict[str, Any]], baseline: dict[str, Any] | None, **details: Any
) -> dict[str, Any]:
    """Build the report and apply the gate rules that need only development questions."""
    report = retrieval_eval.build_report(rows, mode="quick", suite=suite, label=f"quick-{suite}", **details)
    current = retrieval_eval.headline(report)
    failures = retrieval_eval.invariant_failures(report)
    diffs = {}
    if baseline is not None:
        if baseline.get("contract_sha256") != report["contract_sha256"]:
            failures.append("baseline: the baseline was recorded for a different contract")
        recorded = baseline["providers"][report["embedding_provider"]]["headline"]
        recorded = {name: recorded[name] for name in recorded if name.startswith("dev.")}
        recorded = {name: value for name, value in recorded.items() if value is not None}
        missing = {name for name in recorded if current[name] is None}
        failures += [f"baseline: the run has no value for {name}" for name in sorted(missing)]
        failures += retrieval_eval.regression_failures(current, recorded, retrieval_eval.DEFAULT_TOLERANCE)
        for name in recorded.keys() - missing:
            new, old = current[name], recorded[name]
            diffs[name.removeprefix("dev.")] = {"current": new, "baseline": old, "delta": round(new - old, 4)}
    for system in report["systems"].values():
        for summary in (system, *system["categories"].values()):
            summary.pop("holdout", None)
    report.update(
        quick=True, release_result=False, notice=QUICK_NOTICE, baseline_diffs=diffs,
        gate={"passed": not failures, "failures": failures, "warnings": [QUICK_NOTICE]},
    )
    return report


# --- worker process ---


def _run_worker(folder: Path, number: int) -> None:
    spec = _read_json(folder / "spec.json")
    output = {}
    for suite, world_spec in spec["worlds"].items():
        world = retrieval_eval.open_built_world(
            Path(world_spec["world_dir"]), log_dir=folder / f"logs-{number}" / suite,
            read_only_artifacts=True, **world_spec["opening"], **spec["models"],
        )
        cases = world_spec["cases"][number :: spec["workers"]]
        rows, proof = retrieval_eval.score_cases_on_world(world, cases)
        output[suite] = {"rows": rows, "proof": proof}
    (folder / f"rows-{number}.json").write_text(json.dumps(output), encoding="utf-8")


def _write_summary(output_dir: Path, reports: dict[str, dict[str, Any]], recheck: dict[str, Any]) -> bool:
    """Write the report of each suite and one summary with the verdict. Return the verdict."""
    suites = {}
    failures = [] if recheck["ok"] else [recheck["reason"]]
    for suite, report in reports.items():
        path = output_dir / f"quick-{suite}-dev.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        failures += [f"{suite}: {failure}" for failure in report["gate"]["failures"]]
        suites[suite] = {
            "cases": len(report["cases"]), "dev": report["systems"]["production"]["dev"],
            "baseline_diffs": report["baseline_diffs"], "report_path": str(path),
        }
    summary = {
        "quick": True, "release_result": False, "notice": QUICK_NOTICE, "suites": suites,
        "cache_recheck": recheck, "gate": {"passed": not failures, "failures": failures},
    }
    text = json.dumps(summary, indent=2)
    (output_dir / "quick-dev-summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return not failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the development questions of the retrieval evaluation.")
    parser.add_argument("--output-dir", type=Path, help="Folder for the reports.")
    parser.add_argument("--worker-folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        _run_worker(args.worker_folder, args.worker)
        return 0

    database = os.environ.get(check_shared.CACHE_DB)
    cache = ScoreCache(Path(database), Path(os.environ[check_shared.CACHE_HIT_LOG_DIR])) if database else None
    reports = run_quick_suites(score_cache=cache)
    recheck = cache.recheck() if cache else {"rechecked": 0, "mismatches": 0, "ok": True, "reason": ""}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return 0 if _write_summary(args.output_dir, reports, recheck) else 1


if __name__ == "__main__":
    raise SystemExit(main())
