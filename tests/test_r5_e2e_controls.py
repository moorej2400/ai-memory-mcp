"""Round 5 negative and positive controls for E2E scenarios S01-S13 and release execution guards.

Each negative control injects a concrete product fault modeled after the cx3
broken-product scripts and verifies that ``e2e_benchmark`` catches it and fails.
The paired positive control verifies that the unmodified product passes S01-S13
in quick mode.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import e2e_benchmark
from ai_memory_mcp.models import (
    RecallExecutionState,
    RecallResponse,
    SyncJobResponse,
)
from ai_memory_mcp.rerank import CrossEncoderReranker, RerankerUnavailable
from ai_memory_mcp.service import MemoryService


def _scenario_tuple(scenario_id: str):
    matches = tuple(item for item in e2e_benchmark.SCENARIOS if item[0] == scenario_id)
    assert len(matches) == 1, f"missing scenario {scenario_id}"
    return matches


def _s01_to_s13():
    return tuple(
        item for item in e2e_benchmark.SCENARIOS if item[0] != "S14_usage_lifecycle_60"
    )


# ---------------------------------------------------------------------------
# 1. Release execution guard (mutant gte vs quick mode independence)
# ---------------------------------------------------------------------------
def test_mutant_gte_fails_release_mode_while_quick_mode_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When CrossEncoderReranker.score raises RerankerUnavailable, release mode MUST fail."""

    def _broken_score(self: Any, query: str, documents: list[str]) -> list[float]:
        raise RerankerUnavailable("simulated mutant.py gte failure")

    monkeypatch.setattr(CrossEncoderReranker, "score", _broken_score)

    # Release mode (reranker='gte') across a representative ranked scenario set MUST fail.
    release_scenarios = (
        *_scenario_tuple("S01_contradiction_visibility"),
        *_scenario_tuple("S04_no_relationship_hijack"),
        *_scenario_tuple("S09_needs_review_recall"),
    )
    release_report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="gte",
        allow_cpu=True,
        scenarios=release_scenarios,
        workdir=tmp_path / "release-mutant-gte",
    )
    assert release_report["summary"]["passed"] is False
    assert release_report["summary"]["scenarios_failed"] >= 1
    assert release_report["config"]["reranker_failures"] >= 1
    assert release_report["config"]["reranker_scored_queries"] == 0
    assert release_report["execution_proof"]["release_mode"] is True
    assert release_report["execution_proof"]["reranker_failures"] >= 1
    assert release_report["execution_proof"]["errors"]

    # Quick mode (hashed + none) stays completely independent and passes.
    quick_report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=release_scenarios,
        workdir=tmp_path / "quick-independent",
    )
    assert quick_report["summary"]["passed"] is True
    assert quick_report["config"]["actual_provider"] == "hashed"
    assert quick_report["config"]["actual_reranker"] == "none"
    assert quick_report["execution_proof"]["release_mode"] is False


def test_release_mode_succeeds_and_records_execution_proof_with_working_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A working gte reranker scores eligible ranked queries and records proof in config."""

    def _working_score(self: Any, query: str, documents: list[str]) -> list[float]:
        return [0.85 - (0.05 * idx) for idx in range(len(documents))]

    monkeypatch.setattr(CrossEncoderReranker, "score", _working_score)

    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="gte",
        allow_cpu=True,
        scenarios=_scenario_tuple("S04_no_relationship_hijack"),
        workdir=tmp_path / "release-working-gte",
    )
    assert report["summary"]["passed"] is True, report
    assert report["config"]["actual_reranker"] == "gte"
    assert report["config"]["reranker_scored_queries"] >= 1
    assert report["config"]["reranker_failures"] == 0
    assert report["execution_proof"]["reranker_scored_queries"] >= 1
    assert report["execution_proof"]["errors"] == []


# ---------------------------------------------------------------------------
# 2. reject.py faults (S12, S01, S10, S06)
# ---------------------------------------------------------------------------
def test_s12_rejects_oserror_and_secret_committed_before_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S12 MUST fail if a secret is committed to SQLite and then OSError (or ValueError) is raised."""
    real_read = e2e_benchmark.read_artifact_batch

    def _commit_secret_row(settings: Any) -> None:
        with sqlite3.connect(settings.artifact_db) as conn:
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, source, source_instance, entity, external_id,
                    title, author_name, text_content, payload_json, content_format,
                    payload_sha256, occurred_at, source_updated_at,
                    first_observed_at, last_observed_at, last_event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "art_leaked_secret_test",
                    "chat-bridge",
                    "ops-lab",
                    "message",
                    "msg-secret-leaked",
                    "",
                    "tester",
                    "Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.Q7x9LmN2pK4vR8tY6wZ1bC3dF5gH0jM.sig9876543210abcdef",
                    "{}",
                    "plain",
                    "0" * 64,
                    "2026-10-14T15:01:00Z",
                    "2026-10-14T15:01:00Z",
                    "2026-10-14T15:01:00Z",
                    "2026-10-14T15:01:00Z",
                    "evt_leaked_secret_test",
                ),
            )

    def _commit_secret_then_raise_oserror(settings: Any, batch: Any) -> Any:
        _commit_secret_row(settings)
        raise OSError("simulated disk error after committing secret")

    # Let benign step run normally by checking batch contents.
    call_count = {"n": 0}
    real_ingest = e2e_benchmark.ingest_artifact_batch

    def _selective_read(stream: Any) -> Any:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return real_read(stream)
        return object()

    def _selective_ingest(settings: Any, batch: Any) -> Any:
        if call_count["n"] == 1:
            return real_ingest(settings, batch)
        return _commit_secret_then_raise_oserror(settings, batch)

    monkeypatch.setattr(e2e_benchmark, "read_artifact_batch", _selective_read)
    monkeypatch.setattr(e2e_benchmark, "ingest_artifact_batch", _selective_ingest)

    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S12_chat_ingest_secrets"),
        workdir=tmp_path / "s12-oserror-commit",
    )
    assert report["summary"]["passed"] is False
    assert report["summary"]["failed_scenarios"] == ["S12_chat_ingest_secrets"]
    assert "secret validation error" in report["scenarios"][0]["detail"]

    # Even if a ValueError mentioning "secret" is raised AFTER committing to SQLite,
    # verify_sqlite_absent MUST catch the persisted secret and fail S12!
    call_count["n"] = 0

    def _commit_secret_then_raise_value_error(settings: Any, batch: Any) -> Any:
        if call_count["n"] == 1:
            return real_ingest(settings, batch)
        _commit_secret_row(settings)
        raise ValueError("Artifact input contains a secret assignment.")

    monkeypatch.setattr(
        e2e_benchmark, "ingest_artifact_batch", _commit_secret_then_raise_value_error
    )
    report2 = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S12_chat_ingest_secrets"),
        workdir=tmp_path / "s12-valueerror-after-commit",
    )
    assert report2["summary"]["passed"] is False
    assert "persisted in SQLite" in report2["scenarios"][0]["detail"]


def test_s01_connection_error_on_superseded_feedback_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S01 MUST NOT treat ConnectionError as validation rejection of signal='superseded'."""
    real_call = e2e_benchmark._call_mcp_tool

    def _fake_call(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_feedback" and arguments.get("signal") == "superseded":
            raise ConnectionError("simulated transport drop")
        return real_call(server, name, arguments)

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _fake_call)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S01_contradiction_visibility"),
        workdir=tmp_path / "s01-conn-err",
    )
    assert report["summary"]["passed"] is False
    assert "validation error" in report["scenarios"][0]["detail"]


def test_s10_connection_error_on_stale_sha_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S10 MUST NOT treat ConnectionError as stale expected_sha256 conflict rejection."""
    real_call = e2e_benchmark._call_mcp_tool

    def _fake_call(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_upsert" and arguments.get("expected_sha256") == "0" * 64:
            raise ConnectionError("simulated transport drop")
        return real_call(server, name, arguments)

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _fake_call)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S10_mcp_tool_surface"),
        workdir=tmp_path / "s10-conn-err",
    )
    assert report["summary"]["passed"] is False
    assert "expected_sha256" in report["scenarios"][0]["detail"]


def test_s10_lost_url_feedback_returning_empty_dict_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S10 MUST fail if URL evidence_uri memory_feedback returns {} without persisting."""
    real_call = e2e_benchmark._call_mcp_tool

    def _fake_call(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_feedback" and str(arguments.get("evidence_uri") or "").startswith(
            "https://"
        ):
            return {}
        return real_call(server, name, arguments)

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _fake_call)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S10_mcp_tool_surface"),
        workdir=tmp_path / "s10-lost-url",
    )
    assert report["summary"]["passed"] is False
    assert "not persisted in feedback.jsonl" in report["scenarios"][0]["detail"]


def test_s06_skipped_supersede_returning_only_kind_procedure_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S06 MUST fail if mode='supersede' skips disk mutation and returns only {'kind': 'procedure'}."""
    real_call = e2e_benchmark._call_mcp_tool

    def _fake_call(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_remember" and arguments.get("mode") == "supersede":
            return {"kind": "procedure"}
        return real_call(server, name, arguments)

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _fake_call)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S06_memory_remember_edges"),
        workdir=tmp_path / "s06-skipped-supersede",
    )
    assert report["summary"]["passed"] is False
    assert report["summary"]["failed_scenarios"] == ["S06_memory_remember_edges"]


# ---------------------------------------------------------------------------
# 3. scenarios.py suite faults (S01, S03, S05, S08, S13)
# ---------------------------------------------------------------------------
def test_s01_empty_post_edit_recall_and_blank_memory_read_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S01 MUST fail when post-edit recall returns empty evidence OR memory_read returns {}."""
    real_recall = MemoryService.recall
    call_index = {"n": 0}

    def _empty_post_edit_recall(self: MemoryService, query: str, **kwargs: Any) -> RecallResponse:
        call_index["n"] += 1
        res = real_recall(self, query, **kwargs)
        if call_index["n"] == 3:  # Session 3 ranked recall
            empty = RecallResponse(intent="search", query=query, evidence=[], citations=[], warnings=[])
            empty._execution_state = RecallExecutionState(execution="complete", reason_codes=[])
            return empty
        return res

    monkeypatch.setattr(MemoryService, "recall", _empty_post_edit_recall)
    report_empty = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S01_contradiction_visibility"),
        workdir=tmp_path / "s01-empty-recall",
    )
    assert report_empty["summary"]["passed"] is False
    assert "28.0 C" in report_empty["scenarios"][0]["detail"]

    # Restore recall; inject blank {} memory_read on Session 3 read_after.
    monkeypatch.setattr(MemoryService, "recall", real_recall)
    real_call = e2e_benchmark._call_mcp_tool
    read_count = {"n": 0}

    def _blank_final_read(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_read":
            read_count["n"] += 1
            if read_count["n"] == 3:  # Session 3 final memory_read
                return {}
        return real_call(server, name, arguments)

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _blank_final_read)
    report_blank = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S01_contradiction_visibility"),
        workdir=tmp_path / "s01-blank-read",
    )
    assert report_blank["summary"]["passed"] is False
    assert "memory_read" in report_blank["scenarios"][0]["detail"]


def test_s03_redacted_phrase_in_warning_and_failed_execution_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S03 MUST fail when redacted phrase leaks into warnings OR post-redaction recall fails."""
    real_recall = MemoryService.recall
    calls = {"n": 0}

    def _leak_in_warning(self: MemoryService, query: str, **kwargs: Any) -> RecallResponse:
        calls["n"] += 1
        res = real_recall(self, query, **kwargs)
        if calls["n"] == 2:  # Post-redaction recall
            res.warnings.append("Debug: suppressed canary-reservoir-override-88412")
        return res

    monkeypatch.setattr(MemoryService, "recall", _leak_in_warning)
    report_warn = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S03_chat_redaction_scrub"),
        workdir=tmp_path / "s03-warning-leak",
    )
    assert report_warn["summary"]["passed"] is False
    assert "leaked" in report_warn["scenarios"][0]["detail"]

    calls["n"] = 0

    def _failed_execution(self: MemoryService, query: str, **kwargs: Any) -> RecallResponse:
        calls["n"] += 1
        res = real_recall(self, query, **kwargs)
        if calls["n"] == 2:  # Post-redaction recall
            failed = RecallResponse(intent="search", query=query, evidence=[], citations=[], warnings=[])
            failed._execution_state = RecallExecutionState(
                execution="failed", reason_codes=["worker_failed"]
            )
            return failed
        return res

    monkeypatch.setattr(MemoryService, "recall", _failed_execution)
    report_fail = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S03_chat_redaction_scrub"),
        workdir=tmp_path / "s03-failed-exec",
    )
    assert report_fail["summary"]["passed"] is False
    assert "execution" in report_fail["scenarios"][0]["detail"]


def test_s05_wrong_uri_irrelevant_excerpt_and_fake_artifact_read_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S05 MUST reject wrong URI, irrelevant excerpt, and fabricated memory_artifact_read."""
    real_call = e2e_benchmark._call_mcp_tool

    # Fault A: wrong artifact_uri / irrelevant excerpt in memory_recall
    def _wrong_uri_recall(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = real_call(server, name, arguments)
        if name == "memory_recall":
            for item in res.get("evidence") or []:
                if item.get("artifact_uri"):
                    item["artifact_uri"] = "artifact://message/art_wrong_fabricated_id"
                    item["text"] = "Unrelated lunch order for Studio B."
        return res

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _wrong_uri_recall)
    report_wrong = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S05_identifier_note_and_chat"),
        workdir=tmp_path / "s05-wrong-uri",
    )
    assert report_wrong["summary"]["passed"] is False
    assert "provenance-verified" in report_wrong["scenarios"][0]["detail"]

    # Fault B: real recall, but fabricated memory_artifact_read returning "I know nothing about INC-742."
    def _fake_artifact_read(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = real_call(server, name, arguments)
        if name == "memory_artifact_read":
            return {
                "focus": arguments["artifact_uri"],
                "records": [
                    {
                        "reference": arguments["artifact_uri"],
                        "entity": "message",
                        "text": "I know nothing about INC-742.",
                    }
                ],
            }
        return res

    monkeypatch.setattr(e2e_benchmark, "_call_mcp_tool", _fake_artifact_read)
    report_fake_read = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S05_identifier_note_and_chat"),
        workdir=tmp_path / "s05-fake-read",
    )
    assert report_fake_read["summary"]["passed"] is False
    assert "canonical decision text" in report_fake_read["scenarios"][0]["detail"]


def test_s08_failed_execution_on_post_demotion_recall_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S08 MUST fail when post-demotion recall returns execution='failed'."""
    real_recall = MemoryService.recall
    calls = {"n": 0}

    def _failed_after_demote(self: MemoryService, query: str, **kwargs: Any) -> RecallResponse:
        calls["n"] += 1
        res = real_recall(self, query, **kwargs)
        if calls["n"] == 2:  # Post-demotion recall
            failed = RecallResponse(intent="search", query=query, evidence=[], citations=[], warnings=[])
            failed._execution_state = RecallExecutionState(
                execution="failed", reason_codes=["worker_failed"]
            )
            return failed
        return res

    monkeypatch.setattr(MemoryService, "recall", _failed_after_demote)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S08_dream_demote_rollback"),
        workdir=tmp_path / "s08-failed-exec",
    )
    assert report["summary"]["passed"] is False
    assert "execution" in report["scenarios"][0]["detail"]


def test_s13_failed_sync_job_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S13 MUST fail when the enqueued sync job terminates with state='failed'."""
    real_status = e2e_benchmark.sync_job_status

    def _failed_job_status(settings: Any, job_id: str | None = None) -> SyncJobResponse | None:
        res = real_status(settings, job_id)
        if job_id is not None and res is not None:
            return SyncJobResponse(
                job_id=res.job_id,
                state="failed",
                stage="failed",
                queued_at=res.queued_at,
                started_at=res.started_at,
                finished_at=res.finished_at,
                deadline_at=res.deadline_at,
                coalesced=False,
                pending_refresh=False,
                result=None,
                error="simulated sync failure",
            )
        return res

    monkeypatch.setattr(e2e_benchmark, "sync_job_status", _failed_job_status)
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_scenario_tuple("S13_sync_journal_resilience"),
        workdir=tmp_path / "s13-failed-job",
    )
    assert report["summary"]["passed"] is False
    assert "did not complete cleanly" in report["scenarios"][0]["detail"]


# ---------------------------------------------------------------------------
# 4. Paired positive control: unmodified product passes S01-S13 in quick mode
# ---------------------------------------------------------------------------
def test_positive_control_unmodified_product_passes_s01_to_s13_quick(
    tmp_path: Path,
) -> None:
    """Unmodified product passes all S01-S13 scenarios cleanly in quick mode."""
    report = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="none",
        scenarios=_s01_to_s13(),
        workdir=tmp_path / "positive-s01-s13",
    )
    assert report["summary"]["passed"] is True, report
    assert report["summary"]["scenarios_total"] == 13
    assert report["summary"]["scenarios_passed"] == 13
    assert report["summary"]["scenarios_failed"] == 0
    assert report["config"]["actual_provider"] == "hashed"
    assert report["config"]["actual_reranker"] == "none"
    assert report["execution_proof"]["errors"] == []
    assert report["execution_proof"]["recall_events"] >= 13


def test_broken_semantic_channel_fails_e2e_release_mode_execution_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2: zeroing RetrievalEngine._semantic must fail E2E release mode via execution proof."""
    from ai_memory_mcp.rerank import Reranker
    from ai_memory_mcp.retrieval import RetrievalEngine

    class _WorkingFakeReranker(Reranker):
        name = "gte"

        def score(self, query: str, documents: list[str]) -> list[float]:
            return [1.0 / (i + 1) for i in range(len(documents))]

    monkeypatch.setattr(
        "ai_memory_mcp.service.create_reranker",
        lambda settings: _WorkingFakeReranker(),
    )

    # Positive control: unbroken semantic channel + working reranker passes release mode.
    pos = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="gte",
        scenarios=_scenario_tuple("S01_contradiction_visibility"),
        workdir=tmp_path / "sem-release-pos",
    )
    assert pos["summary"]["passed"] is True, pos
    assert pos["execution_proof"]["semantic_queries_checked"] > 0
    assert pos["execution_proof"]["semantic_queries_with_hits"] > 0

    # Negative control: RetrievalEngine._semantic returns [] -> release mode must FAIL.
    monkeypatch.setattr(RetrievalEngine, "_semantic", lambda self, *a, **k: [])
    neg = e2e_benchmark.run_e2e_benchmark(
        embedding_provider="hashed",
        reranker="gte",
        scenarios=_scenario_tuple("S01_contradiction_visibility"),
        workdir=tmp_path / "sem-release-neg",
    )
    assert neg["summary"]["passed"] is False
    assert neg["execution_proof"]["semantic_queries_with_hits"] == 0
    assert any("semantic candidates" in err for err in neg["execution_proof"]["errors"])
