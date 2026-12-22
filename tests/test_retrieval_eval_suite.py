"""Tests for multi-suite retrieval evaluation, eval-hard contract, and vector-lift controls."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import embedding
from ai_memory_mcp import index as memory_index
from ai_memory_mcp import retrieval as memory_retrieval
from ai_memory_mcp import retrieval_eval as E
from ai_memory_mcp.artifacts import vector_index
from ai_memory_mcp.retrieval import RetrievalEngine


# ---------------------------------------------------------------------------
# Suite resolution and CLI --suite routing
# ---------------------------------------------------------------------------
def test_eval_root_supports_named_suites_and_preserves_default() -> None:
    default_root = E.eval_root()
    assert default_root == E.eval_root("eval")
    assert default_root.name == "eval"

    hard_root = E.eval_root("hard")
    assert hard_root.name == "eval-hard"
    assert hard_root.parent == default_root.parent

    with pytest.raises(ValueError, match="Unknown evaluation suite"):
        E.eval_root("nonexistent")
    with pytest.raises(ValueError, match="Unknown evaluation suite"):
        E.eval_root("default")


def test_default_eval_output_and_private_mode_labels_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault" / "Notes"
    vault.mkdir(parents=True)
    (vault / "Alpha.md").write_text(
        "---\nmemory_id: mem-alpha\ntitle: Alpha\nstatus: active\n---\n\n"
        "# Alpha\n\nAlpha service uses TCP port 4110.\n",
        encoding="utf-8",
    )
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "eval-dev-01",
                        "category": "exact_identifier",
                        "split": "dev",
                        "query": "Which TCP port does Alpha service use?",
                        "relevant": [{"id": "mem-alpha", "grade": 2}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Default run_evaluation omits vectors_off and renders the exact dad3ef9 header/column width.
    report = E.run_evaluation(
        cases_path=cases_path,
        vault=tmp_path / "vault",
        embedding_provider="hashed",
        label="default-check",
        suite="eval",
    )
    assert "vectors_off" not in report["systems"]
    assert "vectors_off_bootstrap" not in report["statistics"]
    assert "vector_lift_bootstrap" not in report["statistics"]
    gate = E.evaluate_gate(report, None, bm25_gating=False)
    assert "vector_lift" not in gate["tiers"]
    assert "vector_lift" not in gate["statistics"]
    summary = E.render_summary(report, gate)
    assert "suite=" not in summary
    assert "vectors_off" not in summary
    assert "Vector lift" not in summary
    assert f"{'system':<11}{'split':<9}" in summary
    assert f"{'production':<11}{'dev':<9}" in summary

    # Private mode CLI run must never label the report with suite=eval or run vectors_off.
    runs_dir = tmp_path / "runs"
    code = E.main(
        [
            "--cases",
            str(cases_path),
            "--vault",
            str(tmp_path / "vault"),
            "--embedding-provider",
            "hashed",
            "--reranker",
            "none",
            "--output-dir",
            str(runs_dir),
            "--label",
            "private-check",
        ]
    )
    assert code == 0
    saved_reports = list(runs_dir.glob("retrieval-eval-*-private-private-check.json"))
    assert len(saved_reports) == 1
    saved = json.loads(saved_reports[0].read_text(encoding="utf-8"))
    assert "suite" not in saved
    assert "vectors_off" not in saved["systems"]
    priv_summary = E.render_summary(saved, saved["gate"])
    assert "suite=" not in priv_summary
    assert "vectors_off" not in priv_summary

    # Explicit fixture CLI --quick on default eval does not run vectors_off.
    eval_copy = tmp_path / "eval"
    (eval_copy / "fixtures" / "vault" / "Notes").mkdir(parents=True)
    shutil.copy2(vault / "Alpha.md", eval_copy / "fixtures" / "vault" / "Notes" / "Alpha.md")
    (eval_copy / "fixtures" / "artifacts.json").write_text(json.dumps({"batches": []}), encoding="utf-8")
    shutil.copy2(cases_path, eval_copy / "cases.json")
    E.write_lock(eval_copy)
    monkeypatch.setattr(E, "eval_root", lambda suite="eval": eval_copy)
    captured: dict[str, Any] = {}
    real_run = E.run_evaluation

    def wrapped_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return real_run(**kwargs)

    monkeypatch.setattr(E, "run_evaluation", wrapped_run)
    code = E.main(
        [
            "--quick",
            "--output-dir",
            str(runs_dir),
            "--label",
            "quick-eval",
        ]
    )
    assert captured["include_vectors_off"] is False
    assert code in (0, 1)


def test_cli_suite_option_routes_paths_and_refresh_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hard_copy = tmp_path / "eval-hard"
    cases_path, vault, artifacts_path, provider = _build_zero_overlap_corpus(hard_copy / "fixtures")
    shutil.move(str(cases_path), str(hard_copy / "cases.json"))
    assert vault == hard_copy / "fixtures" / "vault"
    assert artifacts_path == hard_copy / "fixtures" / "artifacts.json"

    monkeypatch.setattr(
        E,
        "eval_root",
        lambda suite="eval": hard_copy if suite == "hard" else tmp_path / "eval",
    )

    assert E.main(["--suite", "hard", "--refresh-lock"]) == 0
    out = capsys.readouterr().out
    assert str(hard_copy / E.LOCK_NAME) in out
    digest = E.verify_contract(hard_copy)
    assert digest

    captured: dict[str, Any] = {}
    real_run_evaluation = E.run_evaluation

    def wrapped_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return real_run_evaluation(**kwargs)

    monkeypatch.setattr(E, "run_evaluation", wrapped_run)
    _patch_concept_provider(monkeypatch, provider)
    runs_dir = tmp_path / "runs"
    code = E.main(
        [
            "--suite",
            "hard",
            "--embedding-provider",
            "hashed",
            "--reranker",
            "none",
            "--skip-model2vec",
            "--write-baseline",
            "--output-dir",
            str(runs_dir),
            "--label",
            "suite-check",
        ]
    )
    assert code == 0
    assert captured["suite"] == "hard"
    assert captured["include_vectors_off"] is True
    assert captured["cases_path"] == hard_copy / "cases.json"
    assert (hard_copy / "baseline.json").is_file()
    saved_reports = list(runs_dir.glob("retrieval-eval-*-fixture-hard-suite-check.json"))
    assert len(saved_reports) == 1
    saved = json.loads(saved_reports[0].read_text(encoding="utf-8"))
    assert saved["suite"] == "hard"
    assert saved["cases"][0]["group"] == "proj-00:2026-10"
    assert "vectors_off" in saved["systems"]
    assert "vectors_off_bootstrap" in saved["statistics"]
    assert "vector_lift_bootstrap" in saved["statistics"]
    assert "bootstrap" in saved["statistics"]
    assert saved["gate"]["tiers"]["vector_lift"] == "gating"
    assert saved["gate"]["statistics"]["vector_lift"]["passed"] is True
    out = capsys.readouterr().out
    assert "suite=hard" in out
    assert "Vector lift (dev recall_at_5" in out
    assert "PASS" in out

    # When vector search fails on --suite hard, the CLI gate must FAIL with vector-lift.
    monkeypatch.setattr(
        RetrievalEngine,
        "_semantic",
        lambda self, query, scope, limit, *, details=None: [],
    )
    monkeypatch.setattr(
        vector_index,
        "search_artifact_vectors",
        lambda *args, **kwargs: vector_index.ArtifactVectorSearchResult(available=True),
    )
    fail_code = E.main(
        [
            "--suite",
            "hard",
            "--embedding-provider",
            "hashed",
            "--reranker",
            "none",
            "--skip-model2vec",
            "--write-baseline",
            "--output-dir",
            str(runs_dir),
            "--label",
            "suite-lift-fail",
        ]
    )
    assert fail_code == 1
    fail_reports = list(runs_dir.glob("retrieval-eval-*-fixture-hard-suite-lift-fail.json"))
    assert len(fail_reports) == 1
    failed = json.loads(fail_reports[0].read_text(encoding="utf-8"))
    assert failed["gate"]["passed"] is False
    assert any(item.startswith("vector-lift:") for item in failed["gate"]["failures"])
    fail_out = capsys.readouterr().out
    assert "Vector lift (dev recall_at_5" in fail_out
    assert "FAIL" in fail_out


def test_dev_only_suite_gate_and_summary_do_not_fail_on_missing_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, vault, artifacts, provider = _build_zero_overlap_corpus(tmp_path)
    _patch_concept_provider(monkeypatch, provider)
    report = E.run_evaluation(
        cases_path=cases,
        vault=vault,
        artifacts_json=artifacts,
        embedding_provider="hashed",
        suite="hard",
        label="dev-only",
        include_vectors_off=True,
    )
    assert report["suite"] == "hard"
    assert report["systems"]["production"]["holdout"]["mrr_at_10"] is None
    gate = E.evaluate_gate(report, None, bm25_gating=True)
    assert gate["passed"] is True, gate["failures"]
    assert gate["tiers"]["vector_lift"] == "gating"
    summary = E.render_summary(report, gate)
    assert "suite=hard" in summary
    assert "production minus vectors_off" in summary
    assert "production minus BM25" in summary
    assert "Vector lift (dev recall_at_5" in summary


# ---------------------------------------------------------------------------
# eval-hard suite contract: load, lock, and lint
# ---------------------------------------------------------------------------
def _eval_hard_ready() -> bool:
    root = E.eval_root("hard")
    return (
        (root / "cases.json").is_file()
        and (root / E.LOCK_NAME).is_file()
        and (root / "generate_fixtures.py").is_file()
    )


@pytest.mark.skipif(not _eval_hard_ready(), reason="benchmarks/eval-hard is not generated yet")
def test_eval_hard_suite_loads_with_expected_size_groups_and_kinds() -> None:
    hard_root = E.eval_root("hard")
    payload = E.load_cases(hard_root / "cases.json")
    cases = payload["cases"]
    assert all(case["split"] == "dev" for case in cases)

    answerable = [c for c in cases if not c.get("no_answer") and not c.get("restricted")]
    no_answer = [c for c in cases if c.get("no_answer")]
    groups = {str(c.get("group")) for c in answerable if c.get("group")}

    assert len(answerable) >= 150
    assert len(groups) >= 50
    assert len(no_answer) >= 15

    kinds = {c.get("category") for c in answerable}
    assert len(kinds) >= 6


@pytest.mark.skipif(not _eval_hard_ready(), reason="benchmarks/eval-hard is not generated yet")
def test_eval_hard_lock_verifies_and_detects_tampering(tmp_path: Path) -> None:
    hard_root = E.eval_root("hard")
    digest = E.verify_contract(hard_root)
    assert len(digest) == 64

    copy_root = tmp_path / "eval-hard-copy"
    shutil.copytree(hard_root, copy_root)
    assert E.verify_contract(copy_root) == digest

    cases_file = copy_root / "cases.json"
    cases_file.write_text(cases_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="contract changed"):
        E.verify_contract(copy_root)


def _load_eval_hard_generator():
    hard_root = E.eval_root("hard")
    gen_path = hard_root / "generate_fixtures.py"
    spec = importlib.util.spec_from_file_location("eval_hard_generate_fixtures", gen_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not _eval_hard_ready(), reason="benchmarks/eval-hard is not generated yet")
def test_eval_hard_lint_passes_with_zero_errors() -> None:
    hard_root = E.eval_root("hard")
    module = _load_eval_hard_generator()
    result = module.lint_suite(hard_root)
    assert result["ok"] is True, f"lint_suite reported errors: {result.get('errors')}"
    assert result["errors"] == []


@pytest.mark.skipif(not _eval_hard_ready(), reason="benchmarks/eval-hard is not generated yet")
def test_eval_hard_generator_matches_committed_fixtures_and_cleans_stale_files(
    tmp_path: Path,
) -> None:
    hard_root = E.eval_root("hard")
    module = _load_eval_hard_generator()
    regen_root = tmp_path / "regen"
    stale_note = regen_root / "fixtures" / "vault" / "Notes" / "stale-obsolete-note.md"
    stale_note.parent.mkdir(parents=True)
    stale_note.write_text("# Stale\n", encoding="utf-8")

    lint = module.write_suite(regen_root)
    assert lint["ok"] is True, lint.get("errors")
    assert not stale_note.exists(), "write_suite must remove stale vault notes"

    assert (regen_root / "cases.json").read_bytes() == (hard_root / "cases.json").read_bytes()
    assert (regen_root / "fixtures" / "artifacts.json").read_bytes() == (
        hard_root / "fixtures" / "artifacts.json"
    ).read_bytes()

    committed_vault = hard_root / "fixtures" / "vault"
    regen_vault = regen_root / "fixtures" / "vault"
    committed_files = sorted(p.relative_to(committed_vault) for p in committed_vault.rglob("*.md"))
    regen_files = sorted(p.relative_to(regen_vault) for p in regen_vault.rglob("*.md"))
    assert regen_files == committed_files
    for rel in committed_files:
        assert (regen_vault / rel).read_bytes() == (committed_vault / rel).read_bytes(), f"Drift in {rel}"

    committed_sources = hard_root / "fixtures" / "sources"
    regen_sources = regen_root / "fixtures" / "sources"
    committed_src_files = sorted(p.relative_to(committed_sources) for p in committed_sources.rglob("*.md"))
    regen_src_files = sorted(p.relative_to(regen_sources) for p in regen_sources.rglob("*.md"))
    assert regen_src_files == committed_src_files
    for rel in committed_src_files:
        assert (regen_sources / rel).read_bytes() == (committed_sources / rel).read_bytes(), f"Drift in {rel}"


@pytest.mark.skipif(not _eval_hard_ready(), reason="benchmarks/eval-hard is not generated yet")
def test_hashed_provider_fails_vector_lift_negative_control_on_eval_hard(
    tmp_path: Path,
) -> None:
    """Permanent negative control: hashed bag-of-words embeddings must FAIL eval-hard vector lift."""
    hard_root = E.eval_root("hard")
    payload = E.load_cases(hard_root / "cases.json")
    vector_cases = [
        c for c in payload["cases"] if c.get("category") in E.VECTOR_LIFT_CATEGORIES
    ]
    assert len(vector_cases) >= 40
    subset_path = tmp_path / "vector-cases.json"
    subset_path.write_text(json.dumps({"cases": vector_cases}), encoding="utf-8")

    report = E.run_evaluation(
        cases_path=subset_path,
        vault=hard_root / "fixtures" / "vault",
        artifacts_json=hard_root / "fixtures" / "artifacts.json",
        embedding_provider="hashed",
        suite="hard",
        label="hashed-negative-control",
        include_vectors_off=True,
    )
    lift = E.check_vector_lift(report)
    assert lift["metric"] == "recall_at_5"
    assert lift["categories"] == list(E.VECTOR_LIFT_CATEGORIES)
    assert lift["n"] == len(vector_cases)
    assert lift["passed"] is False, f"hashed provider unexpectedly passed vector lift: {lift}"
    assert lift["ci_low"] <= 0.0

    gate = E.evaluate_gate(report, None, bm25_gating=False)
    assert gate["passed"] is False
    assert any(item.startswith("vector-lift:") for item in gate["failures"])


def test_paired_bootstrap_systems_uses_explicit_groups() -> None:
    rows = []
    for g in range(10):
        for j in range(2):
            rows.append(
                {
                    "id": f"c-{g}-{j}",
                    "split": "dev",
                    "kind": "answerable",
                    "group": f"proj-{g}:2026-10",
                    "production": {"rr": 1.0, "recall_at_5": 1.0, "ndcg_at_10": 1.0},
                    "bm25": {"rr": 0.5, "recall_at_5": 0.5, "ndcg_at_10": 0.5},
                    "vectors_off": {"rr": 0.25, "recall_at_5": 0.25, "ndcg_at_10": 0.25},
                }
            )
    boot = E.paired_bootstrap_systems(rows, "production", "vectors_off", resamples=500, seed=7)
    assert boot["systems"] == ["production", "vectors_off"]
    dev = boot["splits"]["dev"]
    assert dev["n"] == 20
    assert dev["n_groups"] == 10
    assert dev["mrr_at_10"]["delta"] == pytest.approx(0.75)
    assert dev["mrr_at_10"]["ci_low"] == pytest.approx(0.75)
    assert dev["mrr_at_10"]["ci_high"] == pytest.approx(0.75)

    missing = E.check_vector_lift({"statistics": {}}, split="dev", metric="recall_at_5")
    assert missing["passed"] is False
    assert "Missing vectors-off" in missing["reason"]


# ---------------------------------------------------------------------------
# Vector-lift positive and negative controls (fast, offline, deterministic)
# ---------------------------------------------------------------------------
class _ConceptVectorProvider:
    """Deterministic local provider that maps zero-overlap paraphrase concepts to shared axes."""

    name = "hashed"
    model = "synthetic-concept-test"

    def __init__(self, concepts: list[tuple[tuple[str, ...], tuple[str, ...]]]):
        self._concepts = concepts
        self.dimensions = len(concepts) + 1

    def embed(self, text: str) -> dict[int, float]:
        lowered = text.casefold()
        vec: dict[int, float] = {}
        for idx, (doc_terms, query_terms) in enumerate(self._concepts):
            if any(term in lowered for term in doc_terms) or any(term in lowered for term in query_terms):
                vec[idx] = 1.0
        if not vec:
            vec[len(self._concepts)] = 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}


def _patch_concept_provider(
    monkeypatch: pytest.MonkeyPatch, provider: _ConceptVectorProvider
) -> None:
    """Route Markdown and artifact vector indexing/search to ``provider``."""
    resolver = lambda *args, **kwargs: provider
    monkeypatch.setattr(embedding, "resolve_provider", resolver)
    monkeypatch.setattr(memory_index, "resolve_provider", resolver)
    monkeypatch.setattr(memory_retrieval, "resolve_provider", resolver)
    monkeypatch.setattr(vector_index, "resolve_provider", resolver)
    vector_index._query_provider.cache_clear()


def _build_zero_overlap_corpus(tmp_path: Path) -> tuple[Path, Path, Path, _ConceptVectorProvider]:
    """Build a 24-group zero-overlap corpus (notes + raw artifact messages) needing vectors."""
    concepts: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
        ((f"cobalt{i:02d}", f"turbine{i:02d}"), (f"azure{i:02d}", f"rotor{i:02d}"))
        for i in range(24)
    ]
    artifact_concepts: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
        ((f"quartz{j:02d}", f"baffle{j:02d}"), (f"beryl{j:02d}", f"damper{j:02d}"))
        for j in range(4)
    ]
    vault = tmp_path / "vault"
    notes_dir = vault / "Notes"
    notes_dir.mkdir(parents=True)
    cases: list[dict[str, Any]] = []
    for i, ((doc_a, doc_b), (qry_a, qry_b)) in enumerate(concepts):
        memory_id = f"mem-zero-{i:02d}"
        (notes_dir / f"Note-{i:02d}.md").write_text(
            f"---\nmemory_id: {memory_id}\ntitle: Entry {i:02d}\nstatus: active\n---\n\n"
            f"# Entry {i:02d}\n\n"
            f"Procedure {doc_a} regulates {doc_b} output under threshold {300 + i}.\n",
            encoding="utf-8",
        )
        cases.append(
            {
                "id": f"zero-case-{i:02d}",
                "category": "paraphrase_zero_overlap" if i % 2 == 0 else "unidentified_entity",
                "split": "dev",
                "group": f"proj-{i:02d}:2026-10",
                "query": f"Explain {qry_a} {qry_b} behavior",
                "relevant": [{"id": memory_id, "grade": 2}],
            }
        )
    artifact_events: list[dict[str, Any]] = [
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": "conv-zero-ops",
            "source_updated_at": "2026-10-01T00:00:00Z",
            "payload": {"title": "Zero Overlap Ops Channel"},
        }
    ]
    for j, ((doc_a, doc_b), (qry_a, qry_b)) in enumerate(artifact_concepts):
        msg_id = f"msg-zero-{j:02d}"
        artifact_events.append(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": msg_id,
                "source_updated_at": f"2026-10-0{j + 2}T09:00:00Z",
                "payload": {
                    "occurred_at": f"2026-10-0{j + 2}T09:00:00Z",
                    "text": f"Dispatch {doc_a} calibrated {doc_b} limit at {500 + j}.",
                    "author": {"name": "Ashley Nguyen"},
                },
                "parent": {"entity": "conversation", "external_id": "conv-zero-ops"},
            }
        )
        cases.append(
            {
                "id": f"zero-art-case-{j:02d}",
                "category": "paraphrase_zero_overlap",
                "split": "dev",
                "group": f"art-proj-{j:02d}:2026-10",
                "query": f"What did {qry_a} {qry_b} set?",
                "relevant": [{"artifact": msg_id, "grade": 2}],
            }
        )
    artifacts_path = tmp_path / "artifacts.json"
    artifacts_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batches": [
                    {
                        "batch_id": "zero-overlap-chat",
                        "source": "synthetic-chat",
                        "source_instance": "zero-test",
                        "observed_at": "2026-10-10T00:00:00Z",
                        "events": artifact_events,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return cases_path, vault, artifacts_path, _ConceptVectorProvider(concepts + artifact_concepts)


def test_vector_lift_positive_and_negative_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path, vault, artifacts_path, provider = _build_zero_overlap_corpus(tmp_path)
    _patch_concept_provider(monkeypatch, provider)

    # Positive control: working vector channel resolves zero-overlap paraphrases,
    # while vectors-off control misses them -> grouped 95% CI is strictly > 0.
    positive_report = E.run_evaluation(
        cases_path=cases_path,
        vault=vault,
        artifacts_json=artifacts_path,
        embedding_provider="hashed",
        suite="hard",
        label="vector-lift-positive",
        include_vectors_off=True,
    )
    pos_lift = E.check_vector_lift(positive_report)
    assert pos_lift["metric"] == "recall_at_5"
    assert pos_lift["passed"] is True, pos_lift
    assert pos_lift["ci_low"] > 0.0
    assert pos_lift["delta"] > 0.5
    assert pos_lift["n_groups"] == 28

    # Artifact vector control check: production hits every zero-overlap artifact target,
    # while vectors_off misses every one (requires the search_artifact_vectors patch).
    art_rows = [r for r in positive_report["cases"] if r["id"].startswith("zero-art-case-")]
    assert len(art_rows) == 4
    assert all(r["production"]["recall_at_5"] == 1.0 for r in art_rows)
    assert all(r["vectors_off"]["recall_at_5"] == 0.0 for r in art_rows)

    # Verify production vs BM25 grouped bootstrap is also present and positive.
    bm25_dev = positive_report["statistics"]["bootstrap"]["splits"]["dev"]
    assert bm25_dev["n_groups"] == 28
    assert bm25_dev["mrr_at_10"]["ci_low"] > 0.0

    # Negative control: break vector search during production too ->
    # production minus vectors_off collapses to 0 -> check_vector_lift FAILS.
    monkeypatch.setattr(
        RetrievalEngine,
        "_semantic",
        lambda self, query, scope, limit, *, details=None: [],
    )
    monkeypatch.setattr(
        vector_index,
        "search_artifact_vectors",
        lambda *args, **kwargs: vector_index.ArtifactVectorSearchResult(available=True),
    )
    negative_report = E.run_evaluation(
        cases_path=cases_path,
        vault=vault,
        artifacts_json=artifacts_path,
        embedding_provider="hashed",
        suite="hard",
        label="vector-lift-negative",
        include_vectors_off=True,
    )
    neg_lift = E.check_vector_lift(negative_report)
    assert neg_lift["passed"] is False, neg_lift
    assert neg_lift["ci_low"] <= 0.0
    assert neg_lift["delta"] == pytest.approx(0.0)
