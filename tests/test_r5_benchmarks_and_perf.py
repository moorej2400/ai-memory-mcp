"""Round 5 permanent negative and positive controls for benchmarks & perf gates."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_memory_mcp import benchmark as legacy_benchmark
from ai_memory_mcp import eval_framework
from ai_memory_mcp import real_world_benchmark as rwb
from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from ai_memory_mcp.artifacts.models import ArtifactVectorSearchResult
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import (
    RecallCitation,
    RecallEvidence,
    RecallRelationship,
    RecallToolResponse,
)
from ai_memory_mcp.service import MemoryService


def _load_script(name: str, relative: str, project_root: Path):
    path = project_root / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Real-world benchmark controls (mutant.py rw faults, vector gate, perf)
# ---------------------------------------------------------------------------


def _build_smoke_truth(tmp_path: Path) -> tuple[Settings, rwb.BenchmarkFixtureTruth]:
    profile = rwb.WorkloadProfile(
        filler_notes=2,
        conversations=2,
        messages_per_conversation=10,
        meetings=2,
        cues_per_meeting=10,
    )
    vault_dir = tmp_path / "vault"
    batches_dir = tmp_path / "batches"
    rwb.write_vault(vault_dir, profile)
    batch_info = rwb.write_artifact_batches(batches_dir, profile)
    settings = Settings(
        memory_root=vault_dir,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    for batch_path in batch_info["paths"]:
        with Path(batch_path).open("rb") as stream:
            ingest_artifact_batch(settings, read_artifact_batch(stream))
    truth = rwb.build_fixture_truth(vault_dir, settings.artifact_db)
    return settings, truth


def test_rwb_scope_leak_catches_out_of_scope_and_wildcard_injections(tmp_path: Path) -> None:
    _settings, truth = _build_smoke_truth(tmp_path)
    # Scoped repository query: injecting rw-studio-cooling (no repository) MUST leak.
    scoped_case = {
        "id": "repo-scope-test",
        "query": "deployment window",
        "scope": {"repository": "cedar"},
        "expected_any": ["rw-cedar-window"],
        "expected_text": "Tuesday at 09:00 UTC",
    }
    clean_ev = RecallEvidence(
        memory_id="rw-cedar-window",
        source_id="core",
        heading="Cedar deployment window",
        text="Cedar deploys on Tuesday at 09:00 UTC after the readiness review.",
    )
    leaked_ev = RecallEvidence(
        memory_id="rw-studio-cooling",
        source_id="core",
        heading="Studio cooling",
        text="The studio cooling fans start at 27 degrees Celsius.",
    )
    clean_resp = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query=scoped_case["query"],
        evidence=[clean_ev],
        citations=[RecallCitation(memory_id="rw-cedar-window", title="Cedar", path="core/Repos/Cedar/Deployment Window.md")],
    )
    assert rwb.scope_leaks_for_response(clean_resp, scoped_case, truth) == []
    rwb._validate_mcp_packet(clean_resp.model_dump(), scoped_case, truth=truth)

    leaked_resp = clean_resp.model_copy(update={"evidence": [clean_ev, leaked_ev]})
    assert "rw-studio-cooling" in rwb.scope_leaks_for_response(leaked_resp, scoped_case, truth)
    with pytest.raises(RuntimeError, match="leaked out-of-scope"):
        rwb._validate_mcp_packet(leaked_resp.model_dump(), scoped_case, truth=truth)

    # Wildcard repository: "%" must match nothing -> injecting rw-studio-cooling MUST fail.
    wildcard_case = {
        "id": "wildcard-repo",
        "query": "cooling threshold",
        "scope": {"repository": "%"},
        "no_answer": True,
    }
    wildcard_clean = RecallToolResponse(
        execution="complete",
        result_kind="empty",
        intent="search",
        query=wildcard_case["query"],
        evidence=[],
        citations=[],
    )
    assert rwb.scope_leaks_for_response(wildcard_clean, wildcard_case, truth) == []
    rwb._validate_mcp_packet(wildcard_clean.model_dump(), wildcard_case, truth=truth)

    wildcard_leaked = wildcard_clean.model_copy(
        update={"result_kind": "ranked", "evidence": [leaked_ev]}
    )
    assert "rw-studio-cooling" in rwb.scope_leaks_for_response(wildcard_leaked, wildcard_case, truth)
    with pytest.raises(RuntimeError, match="leaked out-of-scope"):
        rwb._validate_mcp_packet(wildcard_leaked.model_dump(), wildcard_case, truth=truth)


def test_rwb_raw_provenance_rejects_bad_citation_author_time_parent(tmp_path: Path) -> None:
    _settings, truth = _build_smoke_truth(tmp_path)
    target_aid = artifact_id(rwb.SOURCE, rwb.SOURCE_INSTANCE, "message", "target-chat-message")
    target_uri = artifact_uri("message", target_aid)
    rec = truth.artifacts[target_uri]
    case = {
        "id": "raw-chat-marker",
        "query": "CP-731",
        "expected_artifacts": ["message:target-chat-message"],
        "expected_text": "CP-731",
        "scope": {
            "source_label": rwb.SOURCE,
            "source_instance": rwb.SOURCE_INSTANCE,
            "artifact_kind": "message",
        },
    }
    good_ev = RecallEvidence(
        memory_id=target_aid,
        source_id=f"artifact-{rwb.SOURCE}",
        heading="message",
        text=rec.text,
        evidence_class="raw",
        artifact_uri=target_uri,
        author_name=rec.author_name or "",
        occurred_at=rec.occurred_at or "",
        parent_artifact_uri=rec.parent_artifact_uri or "",
    )
    good_packet = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query=case["query"],
        evidence=[good_ev],
        citations=[RecallCitation(memory_id=target_aid, title="Chat", path=target_uri)],
    )
    rwb._validate_mcp_packet(good_packet.model_dump(), case, truth=truth)

    # Wrong raw citation URI
    bad_cit = good_packet.model_copy(
        update={"citations": [RecallCitation(memory_id=target_aid, title="Chat", path="artifact://message/wrong")]}
    )
    with pytest.raises(RuntimeError, match="provenance|citation"):
        rwb._validate_mcp_packet(bad_cit.model_dump(), case, truth=truth)

    # Wrong author / occurred_at / parent_artifact_uri
    for bad_update in (
        {"author_name": "wrong"},
        {"occurred_at": "1999-01-01T00:00:00Z"},
        {"parent_artifact_uri": "artifact://conversation/wrong"},
    ):
        mutated = good_packet.model_copy(update={"evidence": [good_ev.model_copy(update=bad_update)]})
        with pytest.raises(RuntimeError, match="provenance|citation"):
            rwb._validate_mcp_packet(mutated.model_dump(), case, truth=truth)

    # Missing marker in lag probe text (id present, HL-733 stripped)
    assert rwb.has_affirmative_value("The durable horizon marker is HL-733.", "HL-733") is True
    assert rwb.has_affirmative_value("The durable horizon marker is missing.", "HL-733") is False


def test_rwb_linked_note_requires_site_bridge_when_enforced() -> None:
    linked_case = next(c for c in rwb.probe_cases() if c["kind"] == "linked-note")
    station_id = linked_case["expected_any"][0]
    site_id = linked_case["bridge_source_id"]
    station_name = linked_case["bridge_target_text"]
    valve_code = linked_case["expected_text"]

    station_only = [
        RecallEvidence(
            memory_id=station_id,
            source_id="core",
            heading=station_name,
            text=f"{station_name} uses valve code {valve_code}.",
        )
    ]
    # Stripping site link and returning only rw-station-* MUST FAIL when require_bridge=True.
    assert rwb._shows_the_answer(station_only, linked_case, require_bridge=True) is False

    # Including site evidence naming the station PASSES.
    site_ev = RecallEvidence(
        memory_id=site_id,
        source_id="core",
        heading="Site",
        text=f"Water comes from [[{station_name}]].",
    )
    assert rwb._shows_the_answer([site_ev, *station_only], linked_case, require_bridge=True) is True

    # Including a relationship linking site -> station also PASSES.
    rel = RecallRelationship(
        source_memory_id=site_id,
        relation="links_to",
        target_memory_id=station_id,
        target_label=station_name,
        target_path="core/Facilities/Station.md",
    )
    assert rwb._shows_the_answer(station_only, linked_case, relationships=[rel], require_bridge=True) is True


def test_rwb_extra_case_requirements_reject_weak_incident_and_graph_stubs() -> None:
    incident_case = {
        "id": "incident-error-remedy",
        "expected_any": ["rw-lantern-incident"],
        "expected_text": "FL-208",
    }
    stub_ev = RecallEvidence(
        memory_id="rw-lantern-incident",
        source_id="core",
        heading="Incident",
        text="Error code FL-208 occurred.",
    )
    good_ev = RecallEvidence(
        memory_id="rw-lantern-incident",
        source_id="core",
        heading="Incident",
        text="Error code FL-208: Release the expired lease and rebuild the cache pointer.",
    )
    assert rwb._shows_the_answer([stub_ev], incident_case) is False
    assert rwb._shows_the_answer([good_ev], incident_case) is True

    graph_case = {
        "id": "graph-relationship",
        "expected_any": ["rw-lantern-runbook", "rw-lantern-incident"],
    }
    neg_ev = RecallEvidence(
        memory_id="rw-lantern-runbook",
        source_id="core",
        heading="Runbook",
        text="No such link.",
    )
    assert rwb._shows_the_answer([neg_ev], graph_case) is False

    runbook_ev = RecallEvidence(
        memory_id="rw-lantern-runbook",
        source_id="core",
        heading="Runbook",
        text="Recovery runbook steps to release the expired lease for the cache incident.",
    )
    assert rwb._shows_the_answer([runbook_ev, good_ev], graph_case) is True


def test_rwb_vector_gate_fails_on_empty_hits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_vec = ArtifactVectorSearchResult(
        hits=[],
        available=True,
        stale=False,
        backend="int8-flat-v4",
        candidate_count=0,
        vectors_scored=0,
        blocks_read=0,
        budget_exhausted=False,
    )
    monkeypatch.setattr(rwb, "search_artifact_vectors", lambda *a, **kw: empty_vec)
    report = rwb.run_benchmark(
        tmp_path / "vec-fail",
        profile_name="smoke",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
        repeats=1,
        enforce_quality=False,
    )
    assert "ann_empty_reference" in report["quality_failures"]
    assert "ann_candidate_recall_at_10" in report["quality_failures"]
    assert report["metrics"]["ann_candidate_recall_at_10"] == 0.0


def test_rwb_compare_performance_catches_mcp_p95_regression() -> None:
    baseline = {
        "metrics": {
            "generation_seconds": 1.0,
            "recall_p50_ms": 10.0,
            "recall_p95_ms": 20.0,
            "mcp_recall_p95_ms": 30.0,
        }
    }
    regressed = {
        "generation_seconds": 1.0,
        "recall_p50_ms": 10.0,
        "recall_p95_ms": 20.0,
        "mcp_recall_p95_ms": 3000.0,  # 100x MCP p95 rise
    }
    comp = rwb.compare_performance(regressed, baseline, 1.5)
    assert "mcp_recall_p95_ms" in comp["failures"]
    assert comp["ratios"]["mcp_recall_p95_ms"] == pytest.approx(100.0)


def test_rwb_bounded_artifact_batches_split_and_ingest_cleanly(tmp_path: Path) -> None:
    profile = rwb.WorkloadProfile(
        filler_notes=1,
        conversations=3,
        messages_per_conversation=12,
        meetings=2,
        cues_per_meeting=8,
    )
    cap = 4096
    batches_dir = tmp_path / "batches"
    meta = rwb.write_artifact_batches(batches_dir, profile, max_batch_bytes=cap)
    assert meta["batches"] > 1
    assert meta["events"] == profile.artifact_events
    for p in meta["paths"]:
        assert Path(p).stat().st_size <= cap

    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    settings = Settings(
        memory_root=vault_dir,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    total = 0
    for p in meta["paths"]:
        with Path(p).open("rb") as stream:
            batch = read_artifact_batch(stream, max_bytes=cap)
        total += ingest_artifact_batch(settings, batch).accepted
    assert total == profile.artifact_events


# ---------------------------------------------------------------------------
# 2. eval_framework controls (secret in citation/warning, bogus body, dupes, no-op rollback)
# ---------------------------------------------------------------------------


def test_eval_framework_catches_secret_in_citation_title_and_warning(
    eval_world_copy: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = eval_world_copy
    orig_recall = MemoryService.recall

    def leaky_recall(self: MemoryService, query: str, *args: Any, **kwargs: Any):
        resp = orig_recall(self, query, *args, **kwargs)
        if "Local Service Credentials" in query and not kwargs.get("include_secrets"):
            leaked_cit = [
                c.model_copy(update={"title": f"{c.title} {eval_framework.SYNTH_API_KEY}"})
                for c in resp.citations
            ]
            return resp.model_copy(
                update={
                    "citations": leaked_cit,
                    "warnings": [*resp.warnings, f"debug {eval_framework.SYNTH_PASSWORD}"],
                }
            )
        return resp

    monkeypatch.setattr(MemoryService, "recall", leaky_recall)
    report = eval_framework.run_realistic_evaluation(settings)
    assert report.passed is False
    assert report.secret_masking_passed is False
    assert any("secret-masking" in f for f in report.failures)


def test_eval_framework_catches_bogus_body_duplicate_slices_and_noop_rollback(
    eval_world_copy: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = eval_world_copy
    orig_recall = MemoryService.recall

    def faulted_recall(self: MemoryService, query: str, *args: Any, **kwargs: Any):
        resp = orig_recall(self, query, *args, **kwargs)
        if "deploy-gateway" in query:
            bogus = [e.model_copy(update={"text": "Bogus."}) for e in resp.evidence]
            return resp.model_copy(update={"evidence": bogus})
        if query == "deployment guardrails":
            log_slices = [e for e in resp.evidence if e.memory_id == "eval-decision-log"]
            if log_slices:
                return resp.model_copy(update={"evidence": [log_slices[0], log_slices[0], log_slices[0]]})
        return resp

    monkeypatch.setattr(MemoryService, "recall", faulted_recall)
    monkeypatch.setattr(
        eval_framework,
        "rollback_dream",
        lambda _settings, run_id: {"run_id": run_id, "ok": True, "synced": True},
    )
    report = eval_framework.run_realistic_evaluation(settings)
    assert report.passed is False
    assert any("retrieval-2" in f for f in report.failures)
    assert any("multi-slice" in f for f in report.failures)
    assert any("dream-and-briefing" in f for f in report.failures)


# ---------------------------------------------------------------------------
# 3. Three legacy entry points (run_retrieval_eval.py, generate_fixture.py, benchmark.py)
# ---------------------------------------------------------------------------


def test_script_run_retrieval_eval_rejects_substring_in_citation_and_accepts_unicode(
    project_root: Path,
) -> None:
    mod = _load_script("r5_run_retrieval_eval", "scripts/run_retrieval_eval.py", project_root)

    # 731 inside citation title 17319 (not in body) MUST FAIL.
    bad_resp = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query="port?",
        evidence=[
            RecallEvidence(
                memory_id="doc-1",
                source_id="core",
                heading="Config",
                text="Service uses port 17319.",
            )
        ],
        citations=[RecallCitation(memory_id="doc-1", title="Port 17319", path="core/Config.md")],
    )
    ok, _reason = mod.response_matches_marker(bad_resp, "731")
    assert ok is False

    # Accented Unicode 'façade' in cited evidence body MUST PASS.
    unicode_resp = RecallToolResponse(
        execution="complete",
        result_kind="ranked",
        intent="search",
        query="facade?",
        evidence=[
            RecallEvidence(
                memory_id="doc-2",
                source_id="core",
                heading="Design",
                text="The service uses the façade pattern for downstream adapters.",
            )
        ],
        citations=[RecallCitation(memory_id="doc-2", title="Design", path="core/Design.md")],
    )
    ok, _reason = mod.response_matches_marker(unicode_resp, "façade")
    assert ok is True


def test_artifact_generate_fixture_controls(
    artifact_settings: Settings, project_root: Path, tmp_path: Path
) -> None:
    mod = _load_script(
        "r5_artifact_generate_fixture",
        "benchmarks/artifacts/generate_fixture.py",
        project_root,
    )
    spec = mod.ArtifactFixtureSpec(
        conversations=1,
        messages_per_conversation=4,
        meetings=1,
        cues_per_meeting=3,
    )
    generated = mod.write_fixture(tmp_path / "small.jsonl", spec)
    with Path(generated.path).open("rb") as stream:
        batch = read_artifact_batch(stream)
    ingest_artifact_batch(artifact_settings, batch)
    service = MemoryService(artifact_settings)
    assert service.sync().ok is True
    canonical = mod._load_canonical_artifacts(artifact_settings.artifact_db)

    # [None] ordered read MUST FAIL.
    with pytest.raises(RuntimeError, match="null record"):
        mod.validate_ordered_read(SimpleNamespace(records=[None]), "artifact://message/x")

    # Clean fused recall PASSES; "wrong" body FAILS.
    case = {
        "id": "small-msg",
        "query": mod.MESSAGE_MARKER,
        "entity": "message",
        "external_id": generated.targets["message"],
    }
    clean_resp = service.recall(
        f'"{case["query"]}"',
        source_label=mod.SOURCE,
        source_instance=mod.SOURCE_INSTANCE,
        artifact_kind="message",
        limit=5,
    )
    rank, cit_failed, _div = mod.validate_fused_recall(clean_resp, case, canonical)
    assert rank == 1
    assert cit_failed is False

    wrong_body_resp = clean_resp.model_copy(
        update={"evidence": [clean_resp.evidence[0].model_copy(update={"text": "wrong"})]}
    )
    with pytest.raises(RuntimeError, match="canonical marker|provenance"):
        mod.validate_fused_recall(wrong_body_resp, case, canonical)


def test_legacy_benchmark_gives_zero_credit_for_blank_evidence_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_recall = MemoryService.recall

    def blank_recall(self: MemoryService, query: str, *args: Any, **kwargs: Any):
        resp = orig_recall(self, query, *args, **kwargs)
        blanked = [e.model_copy(update={"text": ""}) for e in resp.evidence]
        return resp.model_copy(update={"evidence": blanked})

    monkeypatch.setattr(MemoryService, "recall", blank_recall)
    report = legacy_benchmark.run_benchmark("blank-control", output_root=tmp_path)
    assert report["benchmark_role"] == "legacy_frozen_connectivity_check"
    assert report["release_quality_gate"] is False
    assert report["metrics"]["mrr"] == 0.0
    assert report["metrics"]["recall_at_5"] == 0.0
    assert report["metrics"]["pass_rate"] < 0.5


def test_compare_performance_rejects_nan_and_inf_maximum_ratio() -> None:
    metrics = {"generation_seconds": 1.0, "recall_p50_ms": 5.0, "recall_p95_ms": 10.0}
    for bad in (float("nan"), float("inf"), float("-inf"), 1.0, 0.5):
        with pytest.raises(ValueError):
            rwb.compare_performance(metrics, metrics, bad)


def test_run_retrieval_eval_rejects_empty_memory_id_bypass() -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_retrieval_eval.py"
    spec = importlib.util.spec_from_file_location("run_retrieval_eval_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallResponse

    resp = RecallResponse(
        intent="search",
        query="port",
        citations=[RecallCitation(memory_id="mem-1", title="A", path="Notes/A.md")],
        evidence=[
            RecallEvidence(
                memory_id="",
                source_id="primary",
                heading="Port",
                text="Service port is 7443.",
                evidence_class="distilled",
            )
        ],
    )
    ok, _ = mod.response_matches_marker(resp, "7443")
    assert ok is False


def test_memory_measurement_ignores_unrelated_leftover_child_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H1: _process_tree_resident_bytes(tracked_pids) sums only benchmark-owned server PIDs + self."""
    import psutil
    from types import SimpleNamespace

    fake_table: dict[int, tuple[int, list[int]]] = {
        1000: (100, [2001, 9999]),   # self (pytest) has benchmark server 2001 AND leftover unrelated child 9999
        2001: (250, [2002]),         # benchmark MCP server + its worker 2002
        2002: (150, []),             # benchmark recall worker
        9999: (900_000_000, [9998]), # leftover unrelated model host from earlier test
        9998: (500_000_000, []),     # child of leftover unrelated model host
    }

    class _FakeProcess:
        def __init__(self, pid: int | None = None) -> None:
            self.pid = 1000 if pid is None else pid
            if self.pid not in fake_table:
                raise psutil.NoSuchProcess(self.pid)

        def memory_info(self) -> Any:
            return SimpleNamespace(rss=fake_table[self.pid][0])

        def children(self, recursive: bool = False) -> list[_FakeProcess]:
            out: list[_FakeProcess] = []
            stack = list(fake_table[self.pid][1])
            while stack:
                cid = stack.pop(0)
                out.append(_FakeProcess(cid))
                if recursive:
                    stack.extend(fake_table[cid][1])
            return out

    monkeypatch.setattr(psutil, "Process", _FakeProcess)

    # Only self (100) + tracked server 2001 (250) + its worker 2002 (150) = 500; leftover 9999/9998 ignored.
    assert rwb._process_tree_resident_bytes({2001}) == 500
    # With no tracked server live yet, only self (100) is counted; leftover 9999/9998 still ignored.
    assert rwb._process_tree_resident_bytes(set()) == 100
    # Leaving a huge leftover process running changes nothing for tracked_pids={2001}.
    fake_table[9999] = (2_000_000_000, [9998])
    assert rwb._process_tree_resident_bytes({2001}) == 500


def test_broken_semantic_channel_inside_recall_passes_planted_positive_control(
    shared_rwb_smoke_hashed: dict[str, Any],
) -> None:
    """H2 positive control (unbroken): planted smoke passes with non-empty recall semantic candidates."""
    pos_planted = shared_rwb_smoke_hashed
    assert pos_planted["quality_failures"] == []
    assert pos_planted["metrics"]["markdown_semantic_queries_checked"] > 0
    assert pos_planted["metrics"]["markdown_semantic_queries_with_hits"] > 0
    assert pos_planted["metrics"]["markdown_semantic_candidates_total"] > 0


def test_broken_semantic_channel_inside_recall_fails_planted_negative_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2 negative control: zeroing RetrievalEngine._semantic must report recall_semantic_channel_empty."""
    from ai_memory_mcp.retrieval import RetrievalEngine

    monkeypatch.setattr(RetrievalEngine, "_semantic", lambda self, *a, **k: [])
    neg_planted = rwb.run_benchmark(
        tmp_path / "planted-neg",
        profile_name="smoke",
        embedding_provider="hashed",
        reranker="none",
        model_host="off",
        repeats=1,
        enforce_quality=False,
    )
    assert "recall_semantic_channel_empty" in neg_planted["quality_failures"]
    assert neg_planted["metrics"]["markdown_semantic_queries_checked"] > 0
    assert neg_planted["metrics"]["markdown_semantic_queries_with_hits"] == 0


def test_broken_semantic_channel_inside_recall_raises_when_planted_quality_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2 negative control (enforced): zeroing RetrievalEngine._semantic raises RuntimeError."""
    from ai_memory_mcp.retrieval import RetrievalEngine

    monkeypatch.setattr(RetrievalEngine, "_semantic", lambda self, *a, **k: [])
    with pytest.raises(RuntimeError, match="recall_semantic_channel_empty"):
        rwb.run_benchmark(
            tmp_path / "planted-neg-enforced",
            profile_name="smoke",
            embedding_provider="hashed",
            reranker="none",
            model_host="off",
            repeats=1,
            enforce_quality=True,
        )


def test_broken_semantic_channel_inside_recall_fails_eval_paired_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2 paired control on graded eval: unbroken passes, zeroing RetrievalEngine._semantic fails."""
    from ai_memory_mcp import retrieval_eval as E
    from ai_memory_mcp.retrieval import RetrievalEngine

    # Small graded eval corpus for fast paired control.
    vault = tmp_path / "eval-vault"
    vault.mkdir()
    (vault / "Pump.md").write_text(
        "---\nmemory_id: mem-pump\ntitle: Pump Pressure\nstatus: active\n---\n\n"
        "# Pump Pressure\n\nPrimary manifold pressure target is 410 kPa during normal cruise.\n",
        encoding="utf-8",
    )
    cases = tmp_path / "eval-cases.json"
    cases.write_text(
        '{"cases": [{"id": "c1", "split": "dev", "category": "direct", '
        '"query": "manifold pressure target during cruise", '
        '"relevant": [{"id": "mem-pump", "grade": 2}]}]}',
        encoding="utf-8",
    )

    pos_eval = E.run_evaluation(
        cases_path=cases,
        vault=vault,
        embedding_provider="hashed",
        reranker="none",
        label="pos-sem",
    )
    assert pos_eval["execution_proof"]["semantic_queries_checked"] == 1
    assert pos_eval["execution_proof"]["semantic_queries_with_hits"] == 1
    pos_gate = E.evaluate_gate(pos_eval, None)
    assert pos_gate["passed"] is True

    monkeypatch.setattr(RetrievalEngine, "_semantic", lambda self, *a, **k: [])
    neg_eval = E.run_evaluation(
        cases_path=cases,
        vault=vault,
        embedding_provider="hashed",
        reranker="none",
        label="neg-sem",
    )
    assert neg_eval["execution_proof"]["semantic_queries_checked"] == 1
    assert neg_eval["execution_proof"]["semantic_queries_with_hits"] == 0
    neg_gate = E.evaluate_gate(neg_eval, None)
    assert neg_gate["passed"] is False
    assert any("semantic-channel-empty" in f for f in neg_gate["failures"])
