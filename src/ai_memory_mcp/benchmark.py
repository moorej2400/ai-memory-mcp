"""Legacy frozen connectivity check over the tiny fixture vault.

This runner verifies basic pipeline wiring, stale-layer warnings, and frozen
fixture recall connectivity. It is NOT a release retrieval quality gate; use
``ai-memory-retrieval-eval`` and ``ai-memory-real-world-benchmark`` for
graded quality and performance gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactPayload,
    ParsedArtifactBatch,
)
from .artifacts.schema import migrate_artifact_db
from .artifacts.store import ArtifactStore
from .evidence_check import (
    has_affirmative_value,
    line_grounded,
    normalize_text,
    response_execution_ok,
    strip_headings,
    substantive_span,
)
from .service import MemoryService
from .text import parse_document


def _benchmark_root() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks"


def contract_digest(root: Path) -> tuple[str, list[str]]:
    paths = [root / "cases.json", root / "fixtures" / "graph.json"]
    paths.extend(sorted((root / "fixtures" / "vault").rglob("*.md")))
    digest = hashlib.sha256()
    names: list[str] = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        names.append(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), names


def verify_contract(root: Path) -> dict[str, Any]:
    lock_path = root / "benchmark-lock.json"
    if not lock_path.exists():
        raise RuntimeError("Benchmark is not frozen: benchmark-lock.json is missing")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    digest, files = contract_digest(root)
    if lock.get("sha256") != digest or lock.get("files") != files:
        raise RuntimeError(
            "Frozen benchmark drift detected; restore the contract instead of "
            "changing it during performance work"
        )
    return lock


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(index, 0)]


def _benchmark_settings(root: Path, state_dir: Path) -> Settings:
    return Settings(
        memory_root=root / "fixtures" / "vault",
        state_dir=state_dir,
        graph_path=root / "fixtures" / "graph.json",
        embedding_provider="hashed",
        artifact_db=state_dir / "artifacts.sqlite3",
        artifact_objects_dir=state_dir / "artifact-objects",
        artifact_backup_dir=state_dir / "artifact-backups",
    )


def _latest_retrieval_diagnostics(settings: Settings) -> dict[str, Any]:
    path = settings.resolved_log_dir / "retrieval.jsonl"
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {}
    payload = json.loads(lines[-1])
    diagnostics = payload.get("diagnostics")
    return diagnostics if isinstance(diagnostics, dict) else {}


def _stale_probe_batch() -> ParsedArtifactBatch:
    manifest = ArtifactBatchManifest.model_validate(
        {
            "schema": "ai-memory/artifact-batch@1",
            "record": "batch",
            "batch_id": "benchmark-stale-probe",
            "source": "synthetic-chat",
            "source_instance": "benchmark",
            "observed_at": "2026-01-02T10:00:00Z",
            "event_count": 1,
        }
    )
    event = ArtifactEvent.model_validate(
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": "stale-probe-message",
            "source_updated_at": "2026-01-02T10:00:00Z",
            "payload": ArtifactPayload(
                text="A synthetic marker changes the canonical artifact counter."
            ).model_dump(mode="json"),
        }
    )
    return ParsedArtifactBatch(
        manifest=manifest,
        events=[event],
        input_sha256="a" * 64,
    )


def _load_fixture_bodies(vault_root: Path) -> dict[str, str]:
    bodies: dict[str, str] = {}
    if not vault_root.exists():
        return bodies
    for path in sorted(vault_root.rglob("*.md")):
        try:
            doc = parse_document(path, vault_root, source_id="core")
        except Exception:
            continue
        bodies[doc.memory_id] = normalize_text(strip_headings(doc.body))
    return bodies


def _evidence_body_valid(
    item: Any,
    canonical_bodies: dict[str, str],
    expected_text: str = "",
) -> bool:
    body = strip_headings(str(getattr(item, "text", "") or ""))
    if not body:
        return False
    source_norm = canonical_bodies.get(str(getattr(item, "memory_id", "") or ""), "")
    if source_norm:
        lines = [normalize_text(line) for line in body.splitlines() if normalize_text(line)]
        if not lines or not any(
            substantive_span(line, source_norm) and line_grounded(line, source_norm)
            for line in lines
        ):
            return False
    if expected_text and not has_affirmative_value(body, expected_text):
        return False
    return True


def run_benchmark(
    label: str,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    root = _benchmark_root()
    lock = verify_contract(root)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_root = output_root or root / "runs"
    state_dir = run_root / f"state-{run_stamp}"
    settings = _benchmark_settings(root, state_dir)
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    sync = service.sync()
    if not sync.ok or sync.index is None:
        raise RuntimeError("The benchmark generation did not publish.")
    status_before = service.status()
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))["cases"]
    canonical_bodies = _load_fixture_bodies(settings.memory_root)
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    reciprocal_ranks: list[float] = []
    recall_at_1 = recall_at_5 = 0
    scope_leaks = citation_failures = 0
    document_diversity: list[float] = []
    provider_latencies: dict[str, list[float]] = defaultdict(list)
    tag_stats: dict[str, list[bool]] = defaultdict(list)
    for case in cases:
        scope = case.get("scope", {})
        started = time.perf_counter()
        packet = service.recall(case["query"], limit=5, **scope)
        elapsed = (time.perf_counter() - started) * 1000
        latencies.append(elapsed)
        exec_ok, _exec_detail = response_execution_ok(packet)
        ids = [item.memory_id for item in packet.evidence]
        document_diversity.append(
            len(set(ids)) / len(ids) if ids else 1.0
        )
        diagnostics = _latest_retrieval_diagnostics(settings)
        for provider, value in diagnostics.get(
            "provider_latency_ms",
            {},
        ).items():
            if isinstance(value, (int, float)):
                provider_latencies[str(provider)].append(float(value))
        expected = set(case.get("expected_any", []))
        forbidden = set(case.get("forbidden", []))
        expected_text = str(case.get("expected_text", "") or "")
        cited_ids = {citation.memory_id for citation in packet.citations}
        if case.get("no_answer"):
            # Recall returns evidence, not a verdict. This case checks only leaks.
            passed, rank = exec_ok, None
        else:
            ranks = [
                index
                for index, item in enumerate(packet.evidence, start=1)
                if item.memory_id in expected
                and _evidence_body_valid(item, canonical_bodies, expected_text)
            ]
            rank = min(ranks) if ranks else None
            passed = exec_ok and rank is not None
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            recall_at_1 += int(rank == 1)
            recall_at_5 += int(rank is not None and rank <= 5)
        leaked = bool(forbidden & set(ids))
        scope_leaks += int(leaked)
        expected_path = case.get("expected_path")
        citation_ok = not expected_path or any(
            citation.path.endswith(expected_path)
            for citation in packet.citations
        )
        if expected and not case.get("no_answer"):
            citation_ok = citation_ok and bool(expected & cited_ids)
        citation_failures += int(not citation_ok)
        final_pass = passed and not leaked and citation_ok
        for tag in case.get("tags", []):
            tag_stats[tag].append(final_pass)
        results.append(
            {
                "id": case["id"],
                "passed": final_pass,
                "rank": rank,
                "returned": ids,
                "latency_ms": round(elapsed, 3),
                "leaked": leaked,
                "citation_ok": citation_ok,
            }
        )
    ArtifactStore(settings).apply_batch(_stale_probe_batch())
    stale_probe = service.recall(
        "ALPHA-142",
        repository="alpha",
        limit=1,
    )
    stale_layer_behavior = bool(
        stale_probe.evidence
        and any(
            "semantic data is older" in item or "semantic index is stale" in item
            for item in stale_probe.warnings
        )
        and service.status().ok is False
    )
    metrics = {
        "cases": len(cases),
        "passed": sum(int(result["passed"]) for result in results),
        "pass_rate": statistics.mean(result["passed"] for result in results),
        "recall_at_1": recall_at_1 / len(reciprocal_ranks),
        "recall_at_5": recall_at_5 / len(reciprocal_ranks),
        "mrr": statistics.mean(reciprocal_ranks),
        "scope_leakage_rate": scope_leaks / len(cases),
        "citation_failure_rate": citation_failures / len(cases),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "document_diversity_at_5": statistics.mean(document_diversity),
        "stale_layer_behavior": stale_layer_behavior,
        "per_layer_latency_ms": {
            provider: {
                "p50": statistics.median(values),
                "p95": _percentile(values, 0.95),
            }
            for provider, values in sorted(provider_latencies.items())
        },
        "index_elapsed_ms": sync.index.elapsed_ms,
        "generation_id": sync.generation_id,
        "layer_corpus": {
            "markdown_documents": status_before.index.documents,
            "markdown_chunks": status_before.index.chunks,
            "artifact_records": status_before.artifact_database.active_artifacts,
            "artifact_bursts": status_before.artifact_vector.bursts,
            "graph_nodes": status_before.graph.nodes,
            "graph_edges": status_before.graph.edges,
        },
        "tag_pass_rate": {
            tag: statistics.mean(values) for tag, values in sorted(tag_stats.items())
        },
    }
    report = {
        "label": label,
        "benchmark_role": "legacy_frozen_connectivity_check",
        "release_quality_gate": False,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_sha256": lock["sha256"],
        "metrics": metrics,
        "cases": results,
    }
    output = run_root / f"{run_stamp}-{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["output"] = str(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the legacy frozen AI-memory connectivity check "
            "(not a release quality gate)."
        )
    )
    parser.add_argument("--label", default="manual")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.label), indent=2))


if __name__ == "__main__":
    main()
