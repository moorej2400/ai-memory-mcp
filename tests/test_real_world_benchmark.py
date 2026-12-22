from __future__ import annotations

import inspect
import json
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from ai_memory_mcp import constants
from ai_memory_mcp.real_world_benchmark import (
    WorkloadProfile,
    compare_performance,
    probe_cases,
    run_benchmark,
    write_artifacts,
    write_vault,
    _validate_mcp_packet,
    _process_tree_resident_bytes,
    _reranker_device,
)


def test_real_world_fixture_is_deterministic_and_neutral(tmp_path: Path) -> None:
    profile = WorkloadProfile(
        filler_notes=2,
        conversations=2,
        messages_per_conversation=10,
        meetings=2,
        cues_per_meeting=12,
    )
    first_vault = write_vault(tmp_path / "first-vault", profile)
    second_vault = write_vault(tmp_path / "second-vault", profile)
    first_artifacts = write_artifacts(tmp_path / "first.jsonl", profile)
    second_artifacts = write_artifacts(tmp_path / "second.jsonl", profile)

    assert first_vault == second_vault
    assert first_artifacts == second_artifacts
    assert first_vault["documents"] == 106
    assert first_artifacts["events"] == 50

    generated = "\n".join(
        path.read_text(encoding="utf-8")
        for path in [tmp_path / "first.jsonl", *(tmp_path / "first-vault").rglob("*.md")]
    ).casefold()
    for private_term in ("sample-person", "sample-company", "/users/", "c:\\users\\"):
        assert private_term not in generated
    assert re.search(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", generated) is None


def test_real_world_smoke_profile_uses_memory_recall(tmp_path: Path) -> None:
    # The benchmark limits the memory of its process. A new process does not
    # hold memory from the tests that ran before this one.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        report = pool.submit(
            run_benchmark,
            tmp_path / "run",
            profile_name="smoke",
            embedding_provider="hashed",
            reranker="none",
            model_host="off",
            repeats=1,
        ).result()
    metrics = report["metrics"]

    assert report["quality_failures"] == []
    assert metrics["semantic_cases_executed"] is False
    assert metrics["cases"] == 15
    assert metrics["recall_at_5"] == 1.0
    assert metrics["scope_leakage_rate"] == 0.0
    assert metrics["probe_answer_rate"]["folder"] == 1.0
    assert metrics["probe_answer_rate"]["chat-fact"] == 1.0
    assert metrics["probe_answer_rate"]["linked-note"] >= 0.75
    assert metrics["citation_failure_rate"] == 0.0
    assert metrics["corpus"]["markdown_documents"] == 128
    assert metrics["corpus"]["artifact_events"] == 138
    assert metrics["corpus"]["graph_nodes"] > 0
    assert metrics["storage_bytes"] > 0
    assert metrics["recall_p95_ms"] >= metrics["recall_p50_ms"] > 0
    assert metrics["mcp_recall_p95_ms"] >= metrics["mcp_recall_p50_ms"] > 0
    assert metrics["mcp_transport_queries"] == 17 + len(probe_cases())
    assert metrics["mcp_quality_validated_queries"] == 17 + len(probe_cases())
    assert metrics["reranker"] == "none"
    assert metrics["reranker_device"] == "none"
    assert metrics["process_tree_peak_resident_bytes"] > 0
    assert "artifact_vector" in metrics["per_layer_latency_ms"]
    assert "semantic" in metrics["per_layer_latency_ms"]


def test_performance_comparison_reports_only_configured_regressions() -> None:
    current = {
        "generation_seconds": 12.0,
        "recall_p50_ms": 15.0,
        "recall_p95_ms": 42.0,
    }
    baseline = {
        "metrics": {
            "generation_seconds": 10.0,
            "recall_p50_ms": 10.0,
            "recall_p95_ms": 40.0,
        }
    }

    comparison = compare_performance(current, baseline, 1.25)

    assert comparison["failures"] == ["recall_p50_ms"]
    assert comparison["ratios"]["generation_seconds"] == pytest.approx(1.2)


def test_real_world_contract_contains_no_private_identifiers(
    project_root: Path,
) -> None:
    contract_path = project_root / "benchmarks" / "real-world" / "contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    text = json.dumps(contract).casefold()

    assert contract["schema_version"] == 1
    assert len(contract["cases"]) >= 14
    for private_term in ("sample-person", "sample-company", "/users/", "c:\\users\\"):
        assert private_term not in text
    assert re.search(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", text) is None


def test_serialized_quality_rejects_failed_execution_and_missing_citations():
    from ai_memory_mcp.models import RecallEvidence, RecallToolResponse

    case = {"id": "synthetic-case", "expected_any": ["expected"]}
    payload = RecallToolResponse(execution="failed", result_kind="empty", intent="search",
                                 query="synthetic query").model_dump()
    with pytest.raises(RuntimeError, match="incomplete"):
        _validate_mcp_packet(payload, case)
    payload["execution"] = "complete"
    with pytest.raises(RuntimeError, match="missed"):
        _validate_mcp_packet(payload, case)
    payload["evidence"] = [RecallEvidence(memory_id="expected", source_id="core", heading="",
                                          text="Expected evidence").model_dump()]
    payload["result_kind"] = "ranked"
    with pytest.raises(RuntimeError, match="cite"):
        _validate_mcp_packet(payload, case)


def test_memory_measurement_includes_all_worker_descendants(monkeypatch):
    import psutil
    from types import SimpleNamespace

    class Process:
        def __init__(self, size=100):
            self.size = size
        def children(self, recursive=False):
            assert recursive
            return [Process(200), Process(300)]
        def memory_info(self):
            return SimpleNamespace(rss=self.size)
    monkeypatch.setattr(psutil, "Process", Process)
    assert _process_tree_resident_bytes() == 600


def test_mcp_benchmark_overrides_ambient_resource_settings(artifact_settings, monkeypatch):
    from ai_memory_mcp.real_world_benchmark import _mcp_server_parameters
    from ai_memory_mcp.recall_worker import _deserialize_settings

    monkeypatch.setenv("AI_MEMORY_WORK_DIR", "/tmp/unrelated-vault")
    params = _mcp_server_parameters(artifact_settings)
    assert not any(key.startswith("AI_MEMORY_") for key in params.env or {})
    config_path = Path(params.args[params.args.index("--settings-json") + 1])
    loaded = _deserialize_settings(json.loads(config_path.read_text(encoding="utf-8")))
    assert loaded.recall_worker_count == artifact_settings.recall_worker_count
    assert loaded.memory_root == artifact_settings.memory_root


@pytest.mark.parametrize(
    ("text", "error_pattern"),
    [("", "empty evidence text"), ("Shuts down at 9410 kilopascals.", "expected answer text")],
)
def test_mcp_packet_validation_rejects_empty_and_wrong_value_bodies(text: str, error_pattern: str) -> None:
    from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallToolResponse

    case = {"id": "val-check", "expected_any": ["rw-machine-0"], "expected_text": "410 kilopascals"}
    packet = RecallToolResponse(
        execution="complete", result_kind="ranked", intent="search", query="pressure?",
        evidence=[RecallEvidence(memory_id="rw-machine-0", source_id="core", heading="Operation", text=text)],
        citations=[RecallCitation(memory_id="rw-machine-0", title="Falcon pump", path="core/Equipment/Falcon pump.md")],
    ).model_dump()
    with pytest.raises(RuntimeError, match=error_pattern):
        _validate_mcp_packet(packet, case)


def test_real_world_benchmark_defaults_to_shipping_configuration() -> None:
    sig = inspect.signature(run_benchmark)
    assert sig.parameters["embedding_provider"].default == "auto"
    assert sig.parameters["reranker"].default == constants.DEFAULT_RERANKER
    assert sig.parameters["model_host"].default == constants.MODEL_HOST_MODE
    assert _reranker_device("none") == "none"
    assert _reranker_device("gte") in ("cpu", "mps", "cuda")


def test_real_world_benchmark_checks_supporting_artifact_uris_and_requires_named_source() -> None:
    from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
    from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallToolResponse
    from ai_memory_mcp.real_world_benchmark import SOURCE, SOURCE_INSTANCE, _shows_the_answer

    anchor_id = artifact_id(SOURCE, SOURCE_INSTANCE, "message", "message-0002-000003")
    target_id = artifact_id(SOURCE, SOURCE_INSTANCE, "message", "target-fruit-link")
    anchor_uri = artifact_uri("message", anchor_id)
    target_uri = artifact_uri("message", target_id)
    case = {
        "id": "historical-fruit-link",
        "expected_artifacts": ["message:target-fruit-link"],
        "expected_text": "https://fruit.example",
    }
    text = (
        "Where can I buy apples for the weekend?\n"
        "Here is the link to buy the fruit you like: https://fruit.example"
    )
    unnamed_ev = RecallEvidence(
        memory_id=anchor_id,
        source_id="artifact-synthetic-chat",
        heading="message",
        text=text,
        evidence_class="raw",
        artifact_uri=anchor_uri,
    )
    assert _shows_the_answer([unnamed_ev], case) is False
    unnamed_packet = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query="apples link",
        evidence=[unnamed_ev],
        citations=[RecallCitation(memory_id=anchor_id, title="Chat", path=anchor_uri)],
    ).model_dump()
    with pytest.raises(RuntimeError, match="missed"):
        _validate_mcp_packet(unnamed_packet, case)

    named_ev = unnamed_ev.model_copy(update={"supporting_artifact_uris": [target_uri]})
    assert _shows_the_answer([named_ev], case) is True
    named_packet = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query="apples link",
        evidence=[named_ev],
        citations=[RecallCitation(memory_id=anchor_id, title="Chat", path=anchor_uri)],
    ).model_dump()
    _validate_mcp_packet(named_packet, case)
