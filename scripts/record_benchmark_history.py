#!/usr/bin/env python3
"""Record benchmark report summaries in benchmarks/history.jsonl."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

REQUIRED_FIELDS = ("date", "benchmark", "version", "config", "metrics", "latency_ms", "device", "note")
BENCHMARK_NAMES = ("eval", "eval-hard", "real_world_benchmark", "e2e_benchmark")
DEVICE_CHOICES = ("cpu", "gpu")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_FORBIDDEN_NOTE_PATTERNS = (
    ("Windows drive path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\", re.I)),
    ("UNC path", re.compile(r"(?<!:)\\\\[A-Za-z0-9_.-]+\\")),
    ("Unix absolute path", re.compile(r"(?<![A-Za-z0-9_.:/-])/(?:Users|home|private|tmp|var|etc|opt|mnt|Volumes|root|usr|Library|bin|sbin|dev|proc|sys|srv|run|System|Applications)(?:/|(?=$|[\s\"'`,;)\]}]))", re.I)),
    ("Unix home-relative path", re.compile(r"(?<![A-Za-z0-9_.-])~/")),
    ("file URI", re.compile(r"\bfile://", re.I)),
    ("email address", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("OneDrive path", re.compile(r"OneDrive\s*-\s*[^\\/\r\n]+[\\/]", re.I)),
)

_METRIC_SPECS: dict[str, tuple[tuple[str, str], ...]] = {
    "eval": (
        ("dev_mrr_at_10", "systems.production.dev.mrr_at_10"), ("dev_rank_1_rate", "systems.production.dev.rank_1_rate"),
        ("dev_recall_at_5", "systems.production.dev.recall_at_5"), ("dev_ndcg_at_10", "systems.production.dev.ndcg_at_10"),
        ("holdout_mrr_at_10", "systems.production.holdout.mrr_at_10"), ("holdout_rank_1_rate", "systems.production.holdout.rank_1_rate"),
        ("holdout_recall_at_5", "systems.production.holdout.recall_at_5"), ("holdout_ndcg_at_10", "systems.production.holdout.ndcg_at_10"),
        ("bm25_dev_mrr_at_10", "systems.bm25.dev.mrr_at_10"), ("bm25_holdout_mrr_at_10", "systems.bm25.holdout.mrr_at_10"),
    ),
    "eval-hard": (
        ("dev_mrr_at_10", "systems.production.dev.mrr_at_10"), ("dev_rank_1_rate", "systems.production.dev.rank_1_rate"),
        ("dev_recall_at_5", "systems.production.dev.recall_at_5"), ("dev_ndcg_at_10", "systems.production.dev.ndcg_at_10"),
        ("dev_all_targets_rate", "systems.production.dev.all_targets_rate"), ("bm25_dev_mrr_at_10", "systems.bm25.dev.mrr_at_10"),
        ("vectors_off_dev_mrr_at_10", "systems.vectors_off.dev.mrr_at_10"),
        ("vectors_off_mrr_delta", "statistics.vectors_off_bootstrap.splits.dev.mrr_at_10.delta"),
        ("vectors_off_mrr_ci_low", "statistics.vectors_off_bootstrap.splits.dev.mrr_at_10.ci_low"),
        ("vector_lift_r5_delta", "statistics.vector_lift_bootstrap.splits.dev.recall_at_5.delta"),
        ("vector_lift_r5_ci_low", "statistics.vector_lift_bootstrap.splits.dev.recall_at_5.ci_low"),
    ),
    "real_world_benchmark": (
        ("cases", "metrics.cases"), ("pass_rate", "metrics.pass_rate"), ("recall_at_5", "metrics.recall_at_5"),
        ("mrr", "metrics.mrr"), ("ann_candidate_recall_at_10", "metrics.ann_candidate_recall_at_10"),
        ("markdown_vector_recall_at_10", "metrics.markdown_vector_recall_at_10"),
        ("scope_leakage_rate", "metrics.scope_leakage_rate"), ("citation_failure_rate", "metrics.citation_failure_rate"),
    ),
    "e2e_benchmark": (
        ("current_first_rate", "usage_metrics.current_first_rate"), ("current_top5_rate", "usage_metrics.current_top5_rate"),
        ("stale_before_current_rate", "usage_metrics.stale_before_current_rate"), ("stale_unmarked_rate", "usage_metrics.stale_unmarked_rate"),
        ("chat_update_found_rate", "usage_metrics.chat_update_found_rate"), ("chat_update_first_rate", "usage_metrics.chat_update_first_rate"),
        ("wrong_source_rate", "usage_metrics.wrong_source_rate"), ("missing_rate", "usage_metrics.missing_rate"),
        ("privacy_leak_count", "usage_metrics.privacy_leak_count"), ("lost_write_count", "usage_metrics.lost_write_count"),
    ),
}
_LATENCY_SPECS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "eval": (("p50", ("systems.production.all.latency_p50_ms", "systems.production.dev.latency_p50_ms")), ("p95", ("systems.production.all.latency_p95_ms", "systems.production.dev.latency_p95_ms"))),
    "eval-hard": (("p50", ("systems.production.all.latency_p50_ms", "systems.production.dev.latency_p50_ms")), ("p95", ("systems.production.all.latency_p95_ms", "systems.production.dev.latency_p95_ms"))),
    "real_world_benchmark": (("p50", ("metrics.recall_p50_ms", "metrics.mcp_recall_p50_ms", "metrics.probe_recall_p50_ms")), ("p95", ("metrics.recall_p95_ms", "metrics.mcp_recall_p95_ms")), ("mcp_p50", ("metrics.mcp_recall_p50_ms",)), ("mcp_p95", ("metrics.mcp_recall_p95_ms",))),
    "e2e_benchmark": (("p50", ("usage_metrics.latency_ms.recall.p50",)), ("p95", ("usage_metrics.latency_ms.recall.p95",)), ("elapsed_ms", ("summary.total_latency_ms",))),
}


def _dig(obj: Any, path: str) -> Any:
    for key in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _num(value: Any, digits: int = 4) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if isinstance(value, int) else (round(value, digits) if math.isfinite(value) else None)


def _extract_date(report: dict[str, Any], date_override: str | None) -> str:
    if date_override is not None:
        text = date_override.strip()
        if not _DATE_RE.match(text):
            raise ValueError("Date must use the YYYY-MM-DD format.")
        return text
    candidate = str(report.get("run_at") or "").strip()[:10]
    return candidate if _DATE_RE.match(candidate) else datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _extract_body(report: dict[str, Any], benchmark: str) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    metrics: dict[str, Any] = {k: v for k, p in _METRIC_SPECS[benchmark] if (v := _num(_dig(report, p), 4)) is not None}
    latency = {k: v for k, ps in _LATENCY_SPECS[benchmark] if (v := next((n for p in ps if (n := _num(_dig(report, p), 3)) is not None), None)) is not None}
    if benchmark in ("eval", "eval-hard"):
        if not isinstance(_dig(report, "systems.production"), dict):
            raise ValueError("Retrieval evaluation report does not contain systems.production.")
        config = {"embedding_provider": str(report.get("embedding_provider") or _dig(report, "execution_proof.embedding_provider") or "unknown"), "reranker": str(report.get("reranker") or _dig(report, "execution_proof.reranker") or "none")}
        if benchmark == "eval-hard":
            for k, f in (("vector_lift_r5_delta", "delta"), ("vector_lift_r5_ci_low", "ci_low")):
                if k not in metrics and (v := _num(_dig(report, f"statistics.vectors_off_bootstrap.splits.dev.recall_at_5.{f}"))) is not None:
                    metrics[k] = v
        for leak in ("restricted_leaks", "scope_leaks"):
            total = _dig(report, f"systems.production.all.{leak}")
            metrics[leak] = int(total if total is not None else (_dig(report, f"systems.production.dev.{leak}") or 0) + (_dig(report, f"systems.production.holdout.{leak}") or 0))
        if not latency and (elapsed := _num(report.get("elapsed_seconds"), 3)) is not None:
            latency = {"elapsed_ms": round(float(elapsed) * 1000.0, 3)}
        return config, metrics, latency
    if benchmark == "real_world_benchmark":
        raw = report.get("metrics")
        if not isinstance(raw, dict):
            raise ValueError("Real-world benchmark report does not contain a metrics object.")
        config = {"embedding_provider": str(raw.get("embedding_provider") or "unknown"), "reranker": str(raw.get("reranker") or "none"), "profile": str(raw.get("profile") or report.get("profile") or "standard")}
        qf, pf = report.get("quality_failures"), report.get("performance_failures")
        metrics = {"passed": bool(report.get("completed", True) and not qf and not pf), **metrics, "quality_failures": len(qf) if isinstance(qf, list) else 0, "performance_failures": len(pf) if isinstance(pf, list) else 0}
        if isinstance(raw.get("probe_answer_rate"), dict):
            metrics.update({f"probe_{k}": float(r) for k, v in sorted(raw["probe_answer_rate"].items()) if (r := _num(v, 4)) is not None})
        return config, metrics, latency
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("End-to-end benchmark report does not contain a summary object.")
    config = {"embedding_provider": str(_dig(report, "config.actual_provider") or _dig(report, "config.embedding_provider") or _dig(report, "execution_proof.actual_provider") or "unknown"), "reranker": str(_dig(report, "config.actual_reranker") or _dig(report, "config.reranker") or _dig(report, "execution_proof.actual_reranker") or "none"), "mode": "release" if _dig(report, "execution_proof.release_mode") else "quick"}
    metrics = {"passed": bool(summary.get("passed", False)), "scenarios_passed": int(summary.get("scenarios_passed", 0)), "scenarios_total": int(summary.get("scenarios_total", 0)), **metrics}
    return config, metrics, latency


def build_history_row(report: dict[str, Any], *, device: str = "cpu", note: str = "", date: str | None = None) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise ValueError("Report payload must be a JSON object.")
    if report.get("quick") is True or report.get("mode") == "quick":
        raise ValueError("Quick development reports cannot be recorded in benchmark history.")
    if report.get("partial") is True:
        raise ValueError("Partial check reports cannot be recorded in benchmark history.")
    benchmark, version = report.get("benchmark"), report.get("benchmark_version")
    if not isinstance(benchmark, str) or benchmark not in BENCHMARK_NAMES:
        raise ValueError(f"Report must contain 'benchmark' in {BENCHMARK_NAMES}.")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Report must contain a non-empty string 'benchmark_version'.")
    config, metrics, latency_ms = _extract_body(report, benchmark)
    if report.get("latency_valid") is False:
        latency_ms = {}
    row = {"date": _extract_date(report, date), "benchmark": benchmark, "version": version.strip(), "config": config, "metrics": metrics, "latency_ms": latency_ms, "device": device, "note": " ".join(note.splitlines()).strip()}
    validate_row(row)
    return row


def validate_row(row: dict[str, Any]) -> None:
    if not isinstance(row, dict) or set(row.keys()) != set(REQUIRED_FIELDS):
        raise ValueError(f"History row keys must equal {REQUIRED_FIELDS}.")
    if not isinstance(row["date"], str) or not _DATE_RE.match(row["date"]):
        raise ValueError("Field 'date' must use the YYYY-MM-DD format.")
    if row["benchmark"] not in BENCHMARK_NAMES or row["device"] not in DEVICE_CHOICES:
        raise ValueError("Field 'benchmark' or 'device' has an unsupported value.")
    if not isinstance(row["version"], str) or not _SAFE_TOKEN_RE.match(row["version"]):
        raise ValueError("Field 'version' contains disallowed characters.")
    cfg = row["config"]
    if not isinstance(cfg, dict) or "embedding_provider" not in cfg or "reranker" not in cfg or any(not isinstance(k, str) or not isinstance(v, str) or not _SAFE_TOKEN_RE.match(v) for k, v in cfg.items()):
        raise ValueError("Field 'config' must map strings to allow-list tokens and include embedding_provider and reranker.")
    for section in ("metrics", "latency_ms"):
        mapping = row[section]
        if (
            not isinstance(mapping, dict)
            or (section == "metrics" and not mapping)
            or any(not isinstance(k, str) or not (isinstance(v, (bool, int)) or (isinstance(v, float) and math.isfinite(v))) for k, v in mapping.items())
        ):
            raise ValueError(f"Field '{section}' must be a non-empty mapping of bool, int, or finite float values.")
    if "passed" in row["metrics"] and not isinstance(row["metrics"]["passed"], bool):
        raise ValueError("Metric 'passed' must be a boolean.")
    note = row["note"]
    if not isinstance(note, str) or "\n" in note or "\r" in note:
        raise ValueError("Field 'note' must be a single-line string.")
    for label, pattern in _FORBIDDEN_NOTE_PATTERNS:
        if pattern.search(note):
            raise ValueError(f"Field 'note' contains a forbidden {label}.")


def serialize_row(row: dict[str, Any]) -> str:
    validate_row(row)
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def append_history_rows(history_path: Path, rows: list[dict[str, Any]]) -> list[str]:
    lines = [serialize_row(row) for row in rows]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = history_path.exists() and history_path.stat().st_size > 0 and history_path.read_bytes()[-1:] != b"\n"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.writelines((["\n"] if needs_nl else []) + [f"{line}\n" for line in lines])
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="record_benchmark_history.py", description="Append benchmark summary rows to benchmarks/history.jsonl.")
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--history", type=Path, default=Path("benchmarks/history.jsonl"))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    parser.add_argument("--note", default="")
    parser.add_argument("--date", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rows: list[dict[str, Any]] = []
    for p in args.reports:
        if not p.is_file():
            parser.error(f"Report file does not exist: {p.name}.")
        try:
            rows.append(build_history_row(json.loads(p.read_text(encoding="utf-8")), device=args.device, note=args.note, date=args.date))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            parser.error(f"Cannot record '{p.name}': {exc}")
    print("\n".join([serialize_row(r) for r in rows] if args.dry_run else append_history_rows(args.history, rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
