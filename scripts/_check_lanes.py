"""The lanes of each check level. A lane is one test or benchmark command."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import check_shared
from _check_reports import REPORT_KINDS

QUICK_EVAL_SCRIPT = Path(__file__).resolve().parent / "_quick_eval.py"
_LANE_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")


@dataclass
class Lane:
    """One command and the rules for its result.

    `report_path` can contain `*`. Then exactly one file must match.
    `est_seconds` is the time without a wait for the model lock. It sets the start order.
    """

    name: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    quiet: bool = False  # The lane measures time, so it runs alone after the parallel lanes.
    expected: str = "pass"  # "pass", or "fail" for a negative control.
    expected_reason: str | None = None
    report_path: Path | None = None
    kind: str = "benchmark"  # One of REPORT_KINDS.
    private: bool = False
    pytest_collect_args: list[str] = field(default_factory=list)
    est_seconds: int = 30
    uses_model: bool = False
    benchmark: str = ""  # The key in `count_questions` that gives `required_counts`.
    # Path of a value in the report -> the smallest permitted number of questions or scenarios.
    required_counts: dict[str, int] = field(default_factory=dict)


def validate_lanes(lanes: Sequence[Lane], out_dir: Path) -> None:
    """Refuse lanes that can hide a failure or use the report of another run."""
    if not lanes:
        raise ValueError("There are no lanes to run.")
    names = [lane.name for lane in lanes]
    reports = [lane.report_path and lane.report_path.resolve() for lane in lanes]
    for lane in lanes:
        if names.count(lane.name) > 1:
            raise ValueError(f"Duplicate lane name: {lane.name}")
        if not _LANE_NAME_RE.fullmatch(lane.name):
            raise ValueError(f"Lane name {lane.name!r}: use only letters, digits, '.', '_', and '-'.")
        if lane.kind not in REPORT_KINDS:
            raise ValueError(f"Lane {lane.name!r} has an unknown kind {lane.kind!r}.")
        if lane.expected not in ("pass", "fail"):
            raise ValueError(f"Lane {lane.name!r} has an invalid expected outcome {lane.expected!r}.")
        if (lane.expected == "fail") != bool(lane.expected_reason):
            raise ValueError(f"Lane {lane.name!r}: expected 'fail' and expected_reason belong together.")
        if lane.report_path is None or not lane.report_path.resolve().is_relative_to(out_dir.resolve()):
            raise ValueError(f"Lane {lane.name!r} needs a report path in the output directory.")
        if reports.count(lane.report_path.resolve()) > 1:
            raise ValueError(f"Lane {lane.name!r} shares its report path with another lane.")


# --- number of questions ---


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def count_questions(tree: Path) -> dict[str, dict[str, int]]:
    """Return how many questions or scenarios the report of each benchmark must have.

    The numbers come from files that change with each benchmark change: the locked question files,
    and the newest history rows with the profile or the mode of the lanes.
    """
    benchmarks = tree / "benchmarks"
    eval_cases = _read_json(benchmarks / "eval" / "cases.json")["cases"]
    hard_cases = _read_json(benchmarks / "eval-hard" / "cases.json")["cases"]
    # The quick level uses the development questions, and from the hard suite only the answerable ones.
    eval_dev = [case for case in eval_cases if case["split"] == "dev"]
    hard_dev = [case for case in hard_cases if case["split"] == "dev"]
    hard_dev = [case for case in hard_dev if not (case.get("no_answer") or case.get("restricted"))]
    history = (benchmarks / "history.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in history if line.strip()]
    same = [row for row in rows if {"standard", "release"} & {*map(row["config"].get, ("profile", "mode"))}]
    newest = {row["benchmark"]: row["metrics"] for row in same}
    probes = _read_json(benchmarks / "real-world" / "contract.json").get("probe_cases", {})
    return {
        "quick_pool": {"suites.eval.cases": len(eval_dev), "suites.hard.cases": len(hard_dev)},
        "eval": {"cases": len(eval_cases)},
        "hard": {"cases": len(hard_cases)},
        "e2e": {"scenarios": newest["e2e_benchmark"]["scenarios_total"]},
        "real_world": {
            "cases": newest["real_world_benchmark"]["cases"],
            **{f"metrics.probe_cases.{kind}": count for kind, count in probes.items()},
        },
    }


# --- lanes ---
# `_fill_in` replaces {python}, {tree}, {out}, and {name}. Each benchmark makes its own report folder.

# For each kind: the module, the arguments for its output, and the report below {out}/reports.
_PROGRAMS = {
    "pytest": ("pytest", "-p no:cacheprovider -o addopts= --junitxml={out}/reports/{name}.xml", "{name}.xml"),
    "eval": (
        "ai_memory_mcp.retrieval_eval", "--label {name} --output-dir {out}/reports/{name}",
        "{name}/retrieval-eval-*.json",
    ),
    "real_world": (
        "ai_memory_mcp.real_world_benchmark", "--output-dir {out}/reports/{name}", "{name}/report.json",
    ),
    "e2e": ("ai_memory_mcp.e2e_benchmark", "--output {out}/reports/{name}.json", "{name}.json"),
}


def _lane(kind: str, name: str, arguments: str, est_seconds: int, **options: Any) -> Lane:
    module, output, report = _PROGRAMS[kind]
    benchmark = {"pytest": "", "eval": "hard" if "--suite hard" in arguments else "eval"}.get(kind, kind)
    options = {"uses_model": "--reranker gte" in arguments, "benchmark": benchmark, **options}
    command = ["{python}", "-m", module, *shlex.split(f"{arguments} {output}")]
    report_path = Path("{out}/reports", report)
    return Lane(name, command, kind=kind, report_path=report_path, est_seconds=est_seconds, **options)


def _control(name: str, sabotage: str, reason: str, *lane: Any, **options: Any) -> Lane:
    env = {check_shared.SABOTAGE: sabotage}
    return _lane("e2e", name, *lane, env=env, expected="fail", expected_reason=reason, **options)


_QUICK_LANE = Lane(
    "quick-dev", ["{python}", str(QUICK_EVAL_SCRIPT), "--output-dir", "{out}/reports"], kind="quick_pool",
    report_path=Path("{out}/reports/quick-dev-summary.json"), benchmark="quick_pool", uses_model=True,
)
_REAL_WORLD = "--profile standard --embedding-provider model2vec --reranker"
_MODEL2VEC = "--embedding-provider model2vec --reranker"
_HASHED = "--suite eval --embedding-provider hashed --reranker"
_RELEASE = "--embedding-provider model2vec --reranker gte --model-host off --allow-cpu"
_SHORT_WAIT = "--ttf-timeout-seconds 5"
# Only model2vec with gte is the shipping configuration. The other evaluations are component runs.
# The numbers are the times of a full run on an 18-core Mac, without the wait for the model lock.
_STANDARD_LANES = (
    _lane("pytest", "pytest-parallel", "-n 12 --dist worksteal -m 'not quiet'", 110,
          pytest_collect_args=["-m", "not quiet"]),
    _lane("eval", "eval-model2vec-gte", f"--suite eval {_MODEL2VEC} gte", 100),
    _lane("eval", "hard-model2vec-gte", f"--suite hard {_MODEL2VEC} gte", 85),
    _lane("eval", "eval-model2vec-none", f"--suite eval {_MODEL2VEC} none --component", 55),
    _lane("eval", "hard-model2vec-none", f"--suite hard {_MODEL2VEC} none --component", 36),
    _lane("pytest", "pytest-quiet", "-m quiet", 44, pytest_collect_args=["-m", "quiet"], quiet=True),
    _lane("e2e", "e2e-release", _RELEASE, 45, quiet=True),
    _lane("real_world", "real-world-none", f"{_REAL_WORLD} none", 25, quiet=True),
    _lane("real_world", "real-world-gte", f"{_REAL_WORLD} gte", 60, quiet=True),
)
_FULL_LANES = (
    *_STANDARD_LANES,
    _lane("eval", "eval-hashed-gte", f"{_HASHED} gte --skip-model2vec --component", 105),
    _lane("eval", "eval-hashed-none", f"{_HASHED} none --skip-model2vec --component", 45),
    _control("control-semantic-empty", "semantic_empty", "semantic_channel_empty", _RELEASE, 70),
    _control("control-gte-unavailable", "gte_unavailable", "reranker_unavailable",
             f"{_RELEASE} {_SHORT_WAIT}", 68, uses_model=False),
    _control("control-enqueue-sync", "enqueue_sync_error", "enqueue_sync_error",
             f"--quick {_SHORT_WAIT}", 57),
)


def load_extra_lanes(lanes_file: Path) -> list[Lane]:
    """Read private lanes. docs/development.md describes the format."""
    content = _read_json(lanes_file)
    if not isinstance(content, dict) or not isinstance(content.get("lanes"), list):
        raise ValueError("The lanes file must contain an object with a 'lanes' list.")
    lanes = []
    for entry in content["lanes"]:
        options = {"kind": "eval", "private": True, "est_seconds": 40, **entry}
        reports = [options.pop(name, None) for name in ("report", "report_path", "report_glob")]
        if not (entry.get("name") and entry.get("command") and any(reports)):
            raise ValueError("Each entry in the lanes file needs name, command, and report.")
        try:
            lanes.append(Lane(report_path=Path(next(filter(None, reports))), **options))
        except TypeError as exc:
            raise ValueError(f"Lane {entry['name']!r} has an unknown field: {exc}") from exc
    return lanes


def _fill_in(lane: Lane, places: dict[str, Any]) -> Lane:
    """Return a copy with the real values in the place of the names in braces."""

    def fill(value: Any) -> str:
        text = str(value)
        for name, real in {**places, "{name}": lane.name}.items():
            text = text.replace(name, str(real))
        return text

    return replace(
        lane, command=[fill(part) for part in lane.command],
        env={name: fill(value) for name, value in lane.env.items()},
        report_path=places["{out}"] / fill(lane.report_path),
    )


def build_lanes(
    mode: str, *, tree: Path, out_dir: Path, python_bin: str,
    extra_tests: Sequence[str] = (), lanes_file: Path | None = None,
) -> list[Lane]:
    if mode == "quick":
        lanes = [_QUICK_LANE]
        if extra_tests:
            tests = [*extra_tests]
            lanes.append(_lane("pytest", "pytest-quick", shlex.join(tests), 15, pytest_collect_args=tests))
    else:
        lanes = [*(_FULL_LANES if mode == "full" else _STANDARD_LANES)]
        if lanes_file is not None:
            lanes += load_extra_lanes(lanes_file)
    lanes = [_fill_in(lane, {"{python}": python_bin, "{tree}": tree, "{out}": out_dir}) for lane in lanes]
    try:
        counts = count_questions(tree)
        for lane in lanes:
            if lane.benchmark:
                lane.required_counts = counts[lane.benchmark]
            elif {"ai_memory_mcp.retrieval_eval", "--cases"} <= set(lane.command):
                question_file = Path(lane.command[lane.command.index("--cases") + 1])
                questions = len(_read_json(question_file)["cases"])
                lane.required_counts = {**lane.required_counts, "cases": questions}
    except (OSError, KeyError) as exc:
        raise ValueError(f"Cannot count the questions that a benchmark must have: {exc!r}") from exc
    validate_lanes(lanes, out_dir)
    return lanes
