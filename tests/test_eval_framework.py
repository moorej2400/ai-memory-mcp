"""End-to-end evaluation tests AND anti-gaming fault-injection meta-tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import (
    artifact_database_status,
    connect_artifact_db,
    rebuild_artifact_fts,
)
from ai_memory_mcp.config import Settings
from ai_memory_mcp.eval_framework import run_realistic_evaluation
from ai_memory_mcp.generation import _active_generation_leases
from ai_memory_mcp.service import MemoryService


def test_realistic_evaluation_passes_with_bm25_floor(eval_world_copy: Settings) -> None:
    report = run_realistic_evaluation(eval_world_copy)

    assert report.passed, f"Evaluation failed: {report.failures}"
    assert report.production_mrr >= report.bm25_baseline_mrr
    assert report.retrieval_pass_rate == 1.0
    assert report.mutation_pass_rate == 1.0
    assert report.secret_masking_passed is True
    assert report.fts_integrity_ok is True


def test_meta_eval_catches_unmasked_secret_regression(
    eval_world_copy: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meta-test: disabling secret masking MUST cause the evaluator to FAIL."""
    # Every masking path reads the spans from this function.
    monkeypatch.setattr("ai_memory_mcp.masking.secret_spans", lambda text: [])

    report = run_realistic_evaluation(eval_world_copy)

    assert report.passed is False
    assert report.secret_masking_passed is False
    assert any("secret-masking" in f for f in report.failures)


def test_meta_fts_integrity_detects_and_repairs_drift(eval_world_copy: Settings) -> None:
    """Meta-test: corrupting artifacts_fts row alignment is detected and repaired."""
    assert artifact_database_status(eval_world_copy).integrity == "ok"

    # Simulate the exact production corruption: delete one row from artifacts_fts_docsize
    with connect_artifact_db(eval_world_copy.artifact_db, read_only=False) as conn:
        conn.execute(
            "DELETE FROM artifacts_fts_docsize WHERE id = (SELECT min(id) FROM artifacts_fts_docsize)"
        )
        conn.commit()

    broken = artifact_database_status(eval_world_copy)
    assert broken.integrity.startswith("fts_corrupt:")

    repaired = rebuild_artifact_fts(eval_world_copy)
    assert repaired["ok"] is True
    assert artifact_database_status(eval_world_copy).integrity == "ok"


def test_dead_pid_generation_lease_is_evicted_immediately(eval_world_copy: Settings) -> None:
    """Dead-PID leases must not pin old generations for 24 hours."""
    lease_file = eval_world_copy.state_dir / ".generation-lease-dead.json"
    lease_file.write_text(
        json.dumps({"generation_id": "gen-dead-pid", "pid": 999_999_999}),
        encoding="utf-8",
    )

    active = _active_generation_leases(eval_world_copy)

    assert "gen-dead-pid" not in active
    assert not lease_file.exists()


def test_exact_route_preserved_for_memory_id_without_raw_lexical_match(
    eval_world_copy: Settings,
) -> None:
    """An exact memory_id with no lexically matching raw artifact stays on the exact route."""
    service = MemoryService(eval_world_copy)
    assert service.sync().ok is True

    exact = service.recall("eval-gateway-deploy", limit=5)
    assert exact.intent == "exact"
    assert exact.evidence[0].memory_id == "eval-gateway-deploy"


def test_meta_eval_catches_missing_contradiction_visibility(
    eval_world_copy: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meta-test: suppressing contradiction visibility MUST fail the evaluator."""
    monkeypatch.setattr("ai_memory_mcp.recall_gate.contradiction_reason", lambda *a, **kw: None)

    report = run_realistic_evaluation(eval_world_copy)

    assert report.passed is False
    assert any("feedback-slice-level" in f for f in report.failures)


def test_meta_eval_catches_corrupted_artifacts_fts_docsize(
    eval_world_copy: Settings,
) -> None:
    """Meta-test: corrupting artifacts_fts_docsize MUST fail run_realistic_evaluation directly."""
    with connect_artifact_db(eval_world_copy.artifact_db, read_only=False) as conn:
        conn.execute(
            "DELETE FROM artifacts_fts_docsize WHERE id = (SELECT min(id) FROM artifacts_fts_docsize)"
        )
        conn.commit()

    report = run_realistic_evaluation(eval_world_copy)

    assert report.passed is False
    assert report.fts_integrity_ok is False
