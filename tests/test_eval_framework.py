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
from ai_memory_mcp.eval_framework import (
    build_realistic_eval_world,
    run_realistic_evaluation,
)
from ai_memory_mcp.generation import _active_generation_leases
from ai_memory_mcp.service import MemoryService


def test_realistic_evaluation_passes_with_bm25_floor(tmp_path: Path) -> None:
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    report = run_realistic_evaluation(settings)

    assert report.passed, f"Evaluation failed: {report.failures}"
    assert report.production_mrr >= report.bm25_baseline_mrr
    assert report.retrieval_pass_rate == 1.0
    assert report.mutation_pass_rate == 1.0
    assert report.secret_masking_passed is True
    assert report.fts_integrity_ok is True


def test_meta_eval_catches_unmasked_secret_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meta-test: disabling secret masking MUST cause the evaluator to FAIL."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    # Every masking path reads the spans from this function.
    monkeypatch.setattr("ai_memory_mcp.masking.secret_spans", lambda text: [])

    report = run_realistic_evaluation(settings)

    assert report.passed is False
    assert report.secret_masking_passed is False
    assert any("secret-masking" in f for f in report.failures)


def test_meta_fts_integrity_detects_and_repairs_drift(tmp_path: Path) -> None:
    """Meta-test: corrupting artifacts_fts row alignment is detected and repaired."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    assert artifact_database_status(settings).integrity == "ok"

    # Simulate the exact production corruption: delete one row from artifacts_fts_docsize
    with connect_artifact_db(settings.artifact_db, read_only=False) as conn:
        conn.execute(
            "DELETE FROM artifacts_fts_docsize WHERE id = (SELECT min(id) FROM artifacts_fts_docsize)"
        )
        conn.commit()

    broken = artifact_database_status(settings)
    assert broken.integrity.startswith("fts_corrupt:")

    repaired = rebuild_artifact_fts(settings)
    assert repaired["ok"] is True
    assert artifact_database_status(settings).integrity == "ok"


def test_dead_pid_generation_lease_is_evicted_immediately(tmp_path: Path) -> None:
    """Dead-PID leases must not pin old generations for 24 hours."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    lease_file = settings.state_dir / ".generation-lease-dead.json"
    lease_file.write_text(
        json.dumps({"generation_id": "gen-dead-pid", "pid": 999_999_999}),
        encoding="utf-8",
    )

    active = _active_generation_leases(settings)

    assert "gen-dead-pid" not in active
    assert not lease_file.exists()


def test_exact_route_preserved_for_memory_id_without_raw_lexical_match(tmp_path: Path) -> None:
    """An exact memory_id with no lexically matching raw artifact stays on the exact route."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    service = MemoryService(settings)
    assert service.sync().ok is True

    exact = service.recall("eval-gateway-deploy", limit=5)
    assert exact.intent == "exact"
    assert exact.evidence[0].memory_id == "eval-gateway-deploy"


def test_meta_eval_catches_missing_contradiction_visibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meta-test: suppressing contradiction visibility MUST fail the evaluator."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    monkeypatch.setattr("ai_memory_mcp.retrieval.contradiction_reason", lambda *a, **kw: None)

    report = run_realistic_evaluation(settings)

    assert report.passed is False
    assert any("feedback-slice-level" in f for f in report.failures)


def test_meta_eval_catches_corrupted_artifacts_fts_docsize(tmp_path: Path) -> None:
    """Meta-test: corrupting artifacts_fts_docsize MUST fail run_realistic_evaluation directly."""
    settings = build_realistic_eval_world(tmp_path, embedding_provider="hashed")
    with connect_artifact_db(settings.artifact_db, read_only=False) as conn:
        conn.execute(
            "DELETE FROM artifacts_fts_docsize WHERE id = (SELECT min(id) FROM artifacts_fts_docsize)"
        )
        conn.commit()

    report = run_realistic_evaluation(settings)

    assert report.passed is False
    assert report.fts_integrity_ok is False
