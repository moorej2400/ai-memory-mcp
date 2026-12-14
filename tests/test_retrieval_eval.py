"""Tests for the graded retrieval evaluation and its regression gate."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import retrieval_eval as E
from ai_memory_mcp.artifacts import vector_index
from ai_memory_mcp.artifacts.search import ArtifactSearch
from ai_memory_mcp.retrieval import RetrievalEngine

ROOT = E.eval_root()


def _fixture_report() -> dict[str, Any]:
    return E.run_evaluation(
        cases_path=ROOT / "cases.json",
        vault=ROOT / "fixtures" / "vault",
        artifacts_json=ROOT / "fixtures" / "artifacts.json",
        contract_sha256=E.verify_contract(ROOT),
        label="pytest",
    )


def _baseline() -> dict[str, Any]:
    return json.loads((ROOT / E.BASELINE_NAME).read_text(encoding="utf-8"))


def _regressions(gate: dict[str, Any]) -> list[str]:
    return [item for item in gate["failures"] if item.startswith("regression:")]


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------
# Each checked-in baseline was recorded by a passing CLI run on contract v5
# (none, gte, and qwen). When a contract change makes the baselines stale,
# set the flag: the stale baseline is then a known gate failure (see
# KNOWN_GATE_FAILURES), and the mutation tests below compare with an
# in-memory baseline of the current fixture run until a passing CLI run
# records a new baseline.
BASELINE_IS_STALE = False
STALE_BASELINE_FAILURE = "baseline: the baseline was recorded for a different contract"


@pytest.mark.parametrize("reranker", E.RERANKERS)
def test_contract_lock_matches_the_checked_in_files(reranker: str) -> None:
    digest = E.verify_contract(ROOT)
    path = ROOT / E.baseline_name(reranker)
    assert path.is_file(), path.name
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if BASELINE_IS_STALE:
        assert baseline["contract_sha256"] != digest
    else:
        assert baseline["contract_sha256"] == digest
    assert (baseline.get("reranker") or "none") == reranker


def test_contract_drift_is_detected(tmp_path: Path) -> None:
    copy_root = tmp_path / "eval"
    shutil.copytree(ROOT, copy_root, ignore=shutil.ignore_patterns("__pycache__"))
    E.verify_contract(copy_root)
    cases = json.loads((copy_root / "cases.json").read_text(encoding="utf-8"))
    cases["cases"][0]["query"] = "an easier query"
    (copy_root / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(RuntimeError, match="contract changed"):
        E.verify_contract(copy_root)


def _fixture_memory_ids() -> tuple[set[str], set[str]]:
    public: set[str] = set()
    restricted: set[str] = set()
    vault = ROOT / "fixtures" / "vault"
    for path in vault.rglob("*.md"):
        memory_id = E._frontmatter_memory_id(path)
        assert memory_id, path
        if E._is_restricted_path(path.relative_to(vault)):
            restricted.add(memory_id)
        else:
            public.add(memory_id)
    return public, restricted


def test_cases_are_valid_graded_and_stratified() -> None:
    payload = E.load_cases(ROOT / "cases.json")
    cases = payload["cases"]
    assert 550 <= len(cases) <= 620
    by_category = Counter(case["category"] for case in cases)
    assert set(by_category) == set(E.CATEGORIES)
    assert all(count >= 6 for count in by_category.values())
    for category in E.CATEGORIES:
        if category == "no_answer":
            # Contract v5 added no_answer cases to dev only, so the holdout
            # no_answer set stays comparable with contract v4.
            continue
        members = [case for case in cases if case["category"] == category]
        dev_share = sum(case["split"] == "dev" for case in members) / len(members)
        assert 0.25 <= dev_share <= 0.75, category
    assert 0.35 <= sum(case["split"] == "dev" for case in cases) / len(cases) <= 0.65
    # The holdout is large enough for the strict tier of the margin schedule.
    graded_holdout = [
        case
        for case in cases
        if case["split"] == "holdout" and not (case.get("no_answer") or case.get("restricted"))
    ]
    assert len(graded_holdout) >= E.GENERALIZATION_GAP_FAIL_MIN_HOLDOUT
    # Contract v4 grew the no-answer sets for a calibrated answer gate.
    # Contract v5 grew only the dev no_answer set and added scoped cases.
    no_answer = Counter(case["split"] for case in cases if case.get("no_answer"))
    assert no_answer["holdout"] >= 50
    assert no_answer["dev"] >= 200
    # The no_answer category skips the share check above, so bound each
    # split directly: dev grew in contract v5, holdout did not change.
    plain = Counter(case["split"] for case in cases if case["category"] == "no_answer")
    assert plain["dev"] >= 200
    assert plain["holdout"] == 40
    for case in cases:
        if case["category"].startswith("scoped_"):
            assert case.get("scope"), case["id"]
        if case["category"] == "scoped_multi_note":
            assert sum(int(t["grade"]) >= 2 for t in case["relevant"]) >= 2, case["id"]
        if case["category"] == "scoped_no_answer":
            assert case.get("no_answer") is True, case["id"]

    public, restricted = _fixture_memory_ids()
    assert 80 <= len(public) + len(restricted) <= 150
    artifacts = json.loads((ROOT / "fixtures" / "artifacts.json").read_text(encoding="utf-8"))
    external_ids = {
        event["external_id"] for batch in artifacts["batches"] for event in batch["events"]
    }
    for case in cases:
        for target in case.get("relevant", []):
            if "id" in target:
                assert target["id"] in public, (case["id"], target)
            else:
                assert target["artifact"] in external_ids, (case["id"], target)
        for value in [*case.get("forbidden", []), *case.get("superseded", [])]:
            assert value in public, (case["id"], value)
    # Restricted folders exist at the top level, under References, and nested
    # inside a project.
    vault = ROOT / "fixtures" / "vault"
    assert (vault / "Projects" / "Restricted").is_dir()
    assert (vault / "References" / "Restricted").is_dir()
    assert (vault / "Projects" / "Halyard" / "Restricted").is_dir()
    assert sum(1 for _ in vault.rglob("README.md")) >= 5


# ---------------------------------------------------------------------------
# Grading and gate logic
# ---------------------------------------------------------------------------
def _item(memory_id: str, heading: str = "", text: str = "") -> E.RankedItem:
    return E.RankedItem(
        key=E._slice_key(memory_id, heading), memory_id=memory_id, heading=heading, text=text
    )


def test_grading_uses_graded_relevance_and_credits_each_target_once() -> None:
    case = {
        "relevant": [
            {"id": "answer", "grade": 2, "heading": "Rollback"},
            {"id": "related", "grade": 1},
        ]
    }
    items = [
        _item("noise"),
        _item("answer", heading="Deploy"),
        _item("answer", heading="Rollback"),
        _item("related"),
    ]
    graded = E.grade_ranking(case, items)
    # The wrong section is a grade 1 hit. It does not hide the target
    # section at rank 3, which upgrades the target to grade 2.
    assert graded["answer_rank"] == 3
    assert graded["rr"] == pytest.approx(1 / 3)
    assert graded["recall_at_5"] == 1.0
    assert 0.0 < graded["ndcg_at_10"] < 1.0

    # A repeated slice takes no new rank position and earns no new credit.
    repeated = E.grade_ranking(
        case, [_item("answer", heading="Deploy"), _item("answer", heading="Deploy"),
               _item("answer", heading="Rollback")]
    )
    assert repeated["answer_rank"] == 2
    # Credit for one target never exceeds the gain of its grade.
    both = E.grade_ranking(
        case, [_item("answer", heading="Rollback"), _item("related"),
               _item("answer", heading="Deploy")]
    )
    assert both["ndcg_at_10"] == pytest.approx(1.0)

    whole_note = _item("answer", text="# Note\n\n## Rollback\n\n1. Undo it.")
    assert E.grade_ranking(case, [whole_note])["answer_rank"] == 1

    perfect = E.grade_ranking(case, [_item("answer", heading="Rollback"), _item("related")])
    assert perfect["rr"] == 1.0
    assert perfect["recall_at_5"] == 1.0
    assert perfect["ndcg_at_10"] == pytest.approx(1.0)


def test_top1_grade_is_the_grade_of_the_first_distinct_result() -> None:
    case = {
        "relevant": [
            {"id": "answer", "grade": 2, "heading": "Rollback"},
            {"id": "related", "grade": 1},
        ]
    }
    assert E.grade_ranking(case, [_item("answer", heading="Rollback")])["top1_grade"] == 2
    assert E.grade_ranking(case, [_item("answer", heading="Deploy")])["top1_grade"] == 1
    assert E.grade_ranking(case, [_item("related"), _item("answer")])["top1_grade"] == 1
    assert E.grade_ranking(case, [_item("noise"), _item("answer")])["top1_grade"] == 0
    assert E.grade_ranking(case, [])["top1_grade"] == 0


def _precision_row(kind: str, answered: bool, top1_grade: int = 0) -> dict[str, Any]:
    system: dict[str, Any] = {
        "answered": answered, "restricted_leaks": [], "rr": 0.0,
        "recall_at_5": 0.0, "ndcg_at_10": 0.0, "top1_grade": top1_grade,
    }
    if kind == "no_answer":
        system["no_answer_ok"] = not answered
    return {"kind": kind, "production": system}


def test_answered_precision_counts_answered_answerable_cases_only() -> None:
    rows = [
        _precision_row("answerable", True, 2),
        _precision_row("answerable", True, 1),
        _precision_row("answerable", True, 0),
        _precision_row("answerable", False, 2),
        # An answered no-answer case counts in no-answer accuracy, not here.
        _precision_row("no_answer", True),
    ]
    summary = E.summarize(rows, "production")
    assert summary["answered_rate"] == pytest.approx(0.75)
    assert summary["answered_precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["no_answer_accuracy"] == 0.0
    none_answered = E.summarize([_precision_row("answerable", False, 2)], "production")
    assert none_answered["answered_precision"] is None


def test_answered_precision_is_a_guarded_headline_metric() -> None:
    assert "answered_precision" in E.HEADLINE_METRICS
    good = _report(0.8, 0.6)
    for split in E.SPLITS:
        good["systems"]["production"][split]["answered_precision"] = 0.95
    baseline = {"contract_sha256": "abc", "providers": {"hashed": {"headline": E.headline(good)}}}
    assert E.evaluate_gate(good, baseline)["passed"]
    loose = copy.deepcopy(good)
    loose["systems"]["production"]["holdout"]["answered_precision"] = 0.9
    failures = E.evaluate_gate(loose, baseline)["failures"]
    assert any(f.startswith("regression: holdout.answered_precision") for f in failures)


def _report(
    prod_dev: float,
    bm25_dev: float,
    *,
    leaks: int = 0,
    prod_holdout: float | None = None,
    bm25_holdout: float | None = None,
    n_holdout: int = 40,
    reranker: str = "none",
) -> dict[str, Any]:
    prod_holdout = prod_dev if prod_holdout is None else prod_holdout
    bm25_holdout = bm25_dev if bm25_holdout is None else bm25_holdout

    def group(mrr: float, restricted: int = 0, answerable: int = 60) -> dict[str, Any]:
        return {
            "answerable": answerable,
            "mrr_at_10": mrr,
            "recall_at_5": mrr,
            "ndcg_at_10": mrr,
            "no_answer_accuracy": 1.0,
            "active_first_rate": 1.0,
            "restricted_leaks": restricted,
            "scope_leaks": 0,
        }

    return {
        "embedding_provider": "hashed",
        "reranker": reranker,
        "contract_sha256": "abc",
        "surfaces": {"briefing": {"scopes_checked": 1, "leaking_scopes": []}},
        "systems": {
            "production": {
                "dev": group(prod_dev),
                "holdout": group(prod_holdout, answerable=n_holdout),
                "all": group(prod_dev, leaks),
            },
            "bm25": {
                "dev": group(bm25_dev),
                "holdout": group(bm25_holdout, answerable=n_holdout),
                "all": group(bm25_dev),
            },
        },
    }


def test_gate_rules() -> None:
    good = _report(0.8, 0.6)
    baseline = {"contract_sha256": "abc", "providers": {"hashed": {"headline": E.headline(good)}}}
    assert E.evaluate_gate(good, baseline)["passed"]

    within = _report(0.79, 0.6)
    assert E.evaluate_gate(within, baseline, tolerance=0.02)["passed"]

    dropped = _report(0.7, 0.6)
    gate = E.evaluate_gate(dropped, baseline, tolerance=0.02)
    assert not gate["passed"] and _regressions(gate)

    below_bm25 = _report(0.5, 0.6, reranker="gte")
    gate = E.evaluate_gate(below_bm25, None)
    assert any(item.startswith("bm25-floor") for item in gate["failures"])

    leaking = _report(0.8, 0.6, leaks=1)
    assert any(item.startswith("restricted-leak") for item in E.evaluate_gate(leaking, baseline)["failures"])

    briefing = copy.deepcopy(good)
    briefing["surfaces"]["briefing"]["leaking_scopes"] = ["restricted"]
    assert not E.evaluate_gate(briefing, baseline)["passed"]

    other_contract = {**baseline, "contract_sha256": "other"}
    assert not E.evaluate_gate(good, other_contract)["passed"]
    assert not E.evaluate_gate(good, None, require_baseline=True)["passed"]
    assert E.evaluate_gate(good, None)["warnings"]


def test_tier_a_invariants() -> None:
    stale = _report(0.8, 0.6)
    stale["systems"]["production"]["all"]["active_first_rate"] = 0.9
    assert any(f.startswith("active-first") for f in E.evaluate_gate(stale, None)["failures"])

    vague = _report(0.8, 0.6)
    vague["systems"]["production"]["all"]["no_answer_accuracy"] = 0.9
    assert any(f.startswith("no-answer") for f in E.evaluate_gate(vague, None)["failures"])

    vague["systems"]["production"]["all"]["no_answer_accuracy"] = 0.95
    assert E.evaluate_gate(vague, None)["passed"]


def test_holdout_non_inferiority_schedule() -> None:
    assert E.non_inferiority_margin(47) == pytest.approx(0.030)
    assert E.non_inferiority_margin(47, "ndcg_at_10") == pytest.approx(0.0225)
    assert E.non_inferiority_margin(100) == pytest.approx(0.015)
    assert E.non_inferiority_margin(150) == pytest.approx(0.010)
    assert E.non_inferiority_margin(250) == 0.0

    # The holdout may trail BM25 by less than the margin, but not by more.
    inside = _report(0.8, 0.6, prod_holdout=0.58, bm25_holdout=0.6, reranker="gte")
    assert E.evaluate_gate(inside, None)["passed"]
    outside = _report(0.8, 0.6, prod_holdout=0.565, bm25_holdout=0.6, reranker="gte")
    failures = E.evaluate_gate(outside, None)["failures"]
    assert any(f.startswith("bm25-non-inferiority") for f in failures)
    larger = _report(
        0.8, 0.6, prod_holdout=0.58, bm25_holdout=0.6, n_holdout=300, reranker="gte"
    )
    assert not E.evaluate_gate(larger, None)["passed"]


def test_dev_floor_includes_ndcg() -> None:
    report = _report(0.8, 0.6, reranker="gte")
    report["systems"]["production"]["dev"]["ndcg_at_10"] = 0.5
    failures = E.evaluate_gate(report, None)["failures"]
    assert any(f.startswith("bm25-floor: production dev ndcg_at_10") for f in failures)


def test_generalization_gap_warns_and_fails_on_a_large_holdout() -> None:
    gap = _report(0.9, 0.6, prod_holdout=0.6, bm25_holdout=0.6)
    gate = E.evaluate_gate(gap, None)
    assert gate["passed"]
    assert any(w.startswith("generalization-gap") for w in gate["warnings"])
    assert gate["statistics"]["generalization_gap"] == pytest.approx(0.3)
    # Above the limit with a CI that excludes 0, the gap fails the gate.
    large = _report(0.66, 0.6, prod_holdout=0.6, bm25_holdout=0.6, n_holdout=150)
    large["cases"] = _rows([0.06] * 100, split="dev") + _rows([0.0] * 150)
    failures = E.evaluate_gate(large, None)["failures"]
    assert any(f.startswith("generalization-gap") for f in failures)


def test_generalization_gap_within_noise_only_warns() -> None:
    # The same mean gap with noisy cases has a CI that includes 0.
    noisy = _report(0.66, 0.6, prod_holdout=0.6, bm25_holdout=0.6, n_holdout=150)
    noisy["cases"] = _rows([0.36, -0.24] * 50, split="dev") + _rows([0.3, -0.3] * 75)
    gate = E.evaluate_gate(noisy, None)
    assert not any(f.startswith("generalization-gap") for f in gate["failures"])
    assert any("not significant" in w for w in gate["warnings"])
    low, high = gate["statistics"]["generalization_gap_ci"]
    assert low < 0.0 < high


def test_no_answer_floor_applies_to_each_split() -> None:
    report = _report(0.8, 0.6, prod_holdout=0.8, bm25_holdout=0.6)
    for split, value in (("dev", 1.0), ("holdout", 0.9), ("all", 0.96)):
        report["systems"]["production"][split]["no_answer_accuracy"] = value
    failures = E.evaluate_gate(report, None)["failures"]
    assert failures == [
        "no-answer: production holdout no-answer accuracy 0.9000 is below 0.95"
    ]


def test_failing_case_ids_list_dev_cases_only() -> None:
    rows = _rows([-0.5], split="dev") + _rows([-0.5], split="holdout")
    for row in rows:
        row["production"].update(answer_rank=None, restricted_leaks=[])
    rows[1]["id"] = "holdout-case"
    report = {"cases": rows}
    assert E.failing_cases(report) == ["case-0"]
    assert E.failing_cases(report, split="holdout") == ["holdout-case"]


def _rows(diffs: list[float], split: str = "holdout") -> list[dict[str, Any]]:
    return [
        {
            "id": f"case-{index}",
            "split": split,
            "kind": "answerable",
            "production": {"rr": 0.5 + diff, "recall_at_5": 0.5, "ndcg_at_10": 0.5},
            "bm25": {"rr": 0.5, "recall_at_5": 0.5, "ndcg_at_10": 0.5},
        }
        for index, diff in enumerate(diffs)
    ]


def test_paired_bootstrap_is_deterministic_and_paired() -> None:
    rows = _rows([0.1, -0.05, 0.2, 0.0, 0.1, 0.05, -0.1, 0.15])
    first = E.paired_bootstrap(rows)
    assert first == E.paired_bootstrap(list(rows))
    entry = first["splits"]["holdout"]
    assert entry["n"] == 8
    assert entry["mrr_at_10"]["delta"] == pytest.approx(0.05625, abs=1e-4)
    assert entry["mrr_at_10"]["ci_low"] <= entry["mrr_at_10"]["delta"] <= entry["mrr_at_10"]["ci_high"]
    assert entry["recall_at_5"] == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    assert first["resamples"] == 10_000 and first["seed"] == 42


def test_bootstrap_upper_bound_below_zero_fails_the_gate() -> None:
    report = _report(0.8, 0.6, prod_holdout=0.6, bm25_holdout=0.6, reranker="gte")
    report["cases"] = _rows([-0.2] * 20 + [-0.1] * 20)
    failures = E.evaluate_gate(report, None)["failures"]
    assert any(f.startswith("bm25-bootstrap") for f in failures)


def test_bootstrap_checks_ndcg_as_well_as_mrr() -> None:
    # MRR@10 does not change, but nDCG@10 is clearly worse than BM25.
    report = _report(0.8, 0.6, prod_holdout=0.6, bm25_holdout=0.6, reranker="gte")
    rows = _rows([0.0] * 40)
    for row in rows:
        row["production"]["ndcg_at_10"] = 0.3
    report["cases"] = rows
    failures = E.evaluate_gate(report, None)["failures"]
    assert any(
        f.startswith("bm25-bootstrap") and "ndcg_at_10" in f for f in failures
    ), failures
    assert not any(
        f.startswith("bm25-bootstrap") and "mrr_at_10" in f for f in failures
    ), failures


# ---------------------------------------------------------------------------
# Gate split by configuration
# ---------------------------------------------------------------------------
def test_tier_b_gates_a_reranker_and_is_reported_without_one() -> None:
    assert not E.bm25_tier_gates("none")
    assert not E.bm25_tier_gates(None)
    assert E.bm25_tier_gates("gte") and E.bm25_tier_gates("qwen")

    for reranker in ("gte", "qwen"):
        worse = _report(0.5, 0.6, prod_holdout=0.5, bm25_holdout=0.6, reranker=reranker)
        worse["cases"] = _rows([-0.2] * 40)
        gate = E.evaluate_gate(worse, None)
        assert not gate["passed"]
        assert gate["tiers"]["bm25"] == "gating"
        prefixes = {f.split(":")[0] for f in gate["failures"]}
        assert {"bm25-floor", "bm25-non-inferiority", "bm25-bootstrap"} <= prefixes
        assert gate["reported"] == []

    worse = _report(0.5, 0.6, prod_holdout=0.5, bm25_holdout=0.6)
    worse["cases"] = _rows([-0.2] * 40)
    gate = E.evaluate_gate(worse, None)
    assert gate["passed"], gate["failures"]
    assert gate["tiers"] == {
        "invariants": "gating", "bm25": "reported", "regression": "gating",
    }
    prefixes = {f.split(":")[0] for f in gate["reported"]}
    assert {"bm25-floor", "bm25-non-inferiority", "bm25-bootstrap"} <= prefixes
    assert "reported, not gating: bm25-floor" in E.render_summary(
        {**_fixture_shaped(worse)}, gate
    )

    # An explicit argument overrides the configuration default.
    assert not E.evaluate_gate(worse, None, bm25_gating=True)["passed"]


def _fixture_shaped(report: dict[str, Any]) -> dict[str, Any]:
    shaped = copy.deepcopy(report)
    shaped.update(mode="fixture", elapsed_seconds=0.1)
    for system in ("production", "bm25"):
        for split in ("dev", "holdout", "all"):
            shaped["systems"][system][split].update(
                no_answer_cases=0, latency_p50_ms=None, latency_p95_ms=None
            )
        shaped["systems"][system]["categories"] = {}
    return shaped


def test_tier_a_and_tier_c_gate_without_a_reranker() -> None:
    good = _report(0.8, 0.6)
    baseline = {"contract_sha256": "abc", "providers": {"hashed": {"headline": E.headline(good)}}}
    assert E.evaluate_gate(good, baseline, require_baseline=True)["passed"]

    leaking = _report(0.8, 0.6, leaks=1)
    assert any(
        f.startswith("restricted-leak") for f in E.evaluate_gate(leaking, baseline)["failures"]
    )
    dropped = _report(0.7, 0.6)
    assert _regressions(E.evaluate_gate(dropped, baseline))
    vague = _report(0.8, 0.6)
    vague["systems"]["production"]["all"]["no_answer_accuracy"] = 0.9
    assert any(f.startswith("no-answer") for f in E.evaluate_gate(vague, baseline)["failures"])


def test_each_configuration_has_its_own_baseline_file(tmp_path: Path) -> None:
    assert E.baseline_name("none") == "baseline.json"
    assert E.baseline_name("gte") == "baseline-gte.json"
    assert E.baseline_name("qwen") == "baseline-qwen.json"
    with pytest.raises(ValueError):
        E.baseline_name("other")

    report = _report(0.8, 0.6, reranker="gte")
    report.update(run_at="2026-01-01T00:00:00+00:00", label="test", cases=[])
    for system in ("production", "bm25"):
        report["systems"][system]["categories"] = {}
    path = tmp_path / "baseline-gte.json"
    E.write_baseline(path, report)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["reranker"] == "gte"
    assert E.evaluate_gate(report, payload, require_baseline=True)["passed"]

    # A baseline of another configuration is not a valid reference.
    none_report = _report(0.8, 0.6)
    gate = E.evaluate_gate(none_report, payload)
    assert any("recorded for reranker 'gte'" in f for f in gate["failures"])


def test_a_reranker_run_without_its_baseline_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _report(0.8, 0.6, reranker="gte")
    report.update(run_at="2026-01-01T00:00:00+00:00", label="test", cases=[])
    report = _fixture_shaped(report)
    monkeypatch.setattr(E, "verify_contract", lambda root: "abc")
    monkeypatch.setattr(E, "run_evaluation", lambda **kwargs: report)
    monkeypatch.setattr(E, "eval_root", lambda: tmp_path)
    code = E.main(
        ["--reranker", "gte", "--skip-model2vec", "--output-dir", str(tmp_path / "runs")]
    )
    assert code == 0
    assert not (tmp_path / "baseline-gte.json").exists()

    code = E.main(
        [
            "--reranker", "gte", "--skip-model2vec", "--write-baseline",
            "--output-dir", str(tmp_path / "runs"),
        ]
    )
    assert code == 0
    assert json.loads((tmp_path / "baseline-gte.json").read_text())["reranker"] == "gte"
    assert not (tmp_path / "baseline.json").exists()


# ---------------------------------------------------------------------------
# End-to-end runs and mutation sanity checks
# ---------------------------------------------------------------------------
# The record runs of contract v5 pass the gate in each configuration, so the
# list is empty while the baselines are current (see BASELINE_IS_STALE). Any
# other failure fails the test. A change that causes a known failure must
# add it to this list, and a fix must remove it and record the baseline
# through the CLI.
KNOWN_GATE_FAILURES: list[str] = [*([STALE_BASELINE_FAILURE] if BASELINE_IS_STALE else [])]


def _current_baseline(report: dict[str, Any]) -> dict[str, Any]:
    """Return the reference for the regression tier.

    A stale baseline turns off the regression comparison, so the mutation
    tests then use an in-memory baseline of the unchanged fixture run.
    """
    if not BASELINE_IS_STALE:
        return _baseline()
    return {
        "contract_sha256": report["contract_sha256"],
        "reranker": report.get("reranker") or "none",
        "providers": {report["embedding_provider"]: E.baseline_entry(report)},
    }


def test_fixture_run_has_no_regression_against_the_baseline() -> None:
    report = _fixture_report()
    assert len(report["cases"]) == len(E.load_cases(ROOT / "cases.json")["cases"])
    for system in ("production", "bm25"):
        for split in E.SPLITS:
            assert report["systems"][system][split]["mrr_at_10"] is not None
    gate = E.evaluate_gate(report, _baseline(), require_baseline=True)
    # Every gate rule counts: regressions, the BM25 floor, and all leaks.
    assert gate["failures"] == KNOWN_GATE_FAILURES, gate["failures"]
    assert report["systems"]["production"]["all"]["restricted_leaks"] == 0
    assert report["elapsed_seconds"] < 60


def test_gate_fails_when_the_lexical_channel_is_disabled(
    monkeypatch: pytest.MonkeyPatch, fixture_report: dict[str, Any]
) -> None:
    reference = _current_baseline(fixture_report)
    monkeypatch.setattr(RetrievalEngine, "_lexical", lambda self, query, scope, limit: [])
    monkeypatch.setattr(ArtifactSearch, "search", lambda self, *args, **kwargs: [])
    gate = E.evaluate_gate(_fixture_report(), reference, require_baseline=True)
    assert not gate["passed"]
    assert _regressions(gate), gate["failures"]


@pytest.fixture(scope="module")
def fixture_report() -> dict[str, Any]:
    return _fixture_report()


def _mutated(report: dict[str, Any], mutate) -> dict[str, Any]:
    changed = copy.deepcopy(report)
    for row in changed["cases"]:
        mutate(row)
    changed["systems"] = E.summarize_systems(changed["cases"])
    changed["statistics"] = {"bootstrap": E.paired_bootstrap(changed["cases"])}
    return changed


def test_fixture_report_carries_bootstrap_intervals(fixture_report: dict[str, Any]) -> None:
    splits = fixture_report["statistics"]["bootstrap"]["splits"]
    for split in (*E.SPLITS, "all"):
        for metric in ("mrr_at_10", "recall_at_5", "ndcg_at_10"):
            entry = splits[split][metric]
            assert entry["ci_low"] <= entry["delta"] <= entry["ci_high"]
    assert "Paired bootstrap" in E.render_summary(fixture_report)


def test_fixture_report_has_answered_precision(fixture_report: dict[str, Any]) -> None:
    for split in (*E.SPLITS, "all"):
        value = fixture_report["systems"]["production"][split]["answered_precision"]
        assert value is not None and 0.0 <= value <= 1.0
    assert "ans-prec" in E.render_summary(fixture_report)


def test_gate_fails_for_a_scope_leak(fixture_report: dict[str, Any]) -> None:
    target = next(r["id"] for r in fixture_report["cases"] if r["split"] == "holdout")

    def leak(row: dict[str, Any]) -> None:
        if row["id"] == target:
            row["production"]["scope_leaks"] = ["out-of-scope-note"]

    gate = E.evaluate_gate(_mutated(fixture_report, leak), _current_baseline(fixture_report), require_baseline=True)
    assert any(f.startswith("scope-leak") for f in gate["failures"])


def test_gate_fails_for_a_restricted_leak(fixture_report: dict[str, Any]) -> None:
    target = next(r["id"] for r in fixture_report["cases"] if r["split"] == "dev")

    def leak(row: dict[str, Any]) -> None:
        if row["id"] == target:
            row["production"]["restricted_leaks"] = ["restricted-note"]

    gate = E.evaluate_gate(_mutated(fixture_report, leak), _current_baseline(fixture_report), require_baseline=True)
    assert any(f.startswith("restricted-leak") for f in gate["failures"])


def test_gate_fails_for_a_big_holdout_drop(fixture_report: dict[str, Any]) -> None:
    def drop(row: dict[str, Any]) -> None:
        if row["split"] == "holdout" and row["kind"] == "answerable":
            row["production"].update(rr=0.0, recall_at_5=0.0, ndcg_at_10=0.0, answer_rank=None)

    gate = E.evaluate_gate(
        _mutated(fixture_report, drop), _current_baseline(fixture_report), require_baseline=True
    )
    assert not gate["passed"]
    assert gate["tiers"]["bm25"] == "reported"
    # Without a reranker, Tier C fails the gate and Tier B reports the drop.
    assert _regressions(gate)
    assert any(f.startswith("bm25-non-inferiority") for f in gate["reported"])
    assert any(f.startswith("bm25-bootstrap") for f in gate["reported"])


def test_dev_near_miss_no_answer_cases_are_not_answered(
    fixture_report: dict[str, Any],
) -> None:
    # Contract v3 added near-miss no-answer cases to dev only. They name a
    # subject that the corpus knows and ask for a fact that it does not hold.
    # Contract v4 cases (no-answer-26 and later) are harder; the no-answer
    # floor of the gate covers them.
    dev = [
        row for row in fixture_report["cases"]
        if row["split"] == "dev" and row["category"] == "no_answer"
        and int(row["id"].rsplit("-", 1)[1]) <= 25
    ]
    assert len(dev) == 15
    answered = [row["id"] for row in dev if not row["production"]["no_answer_ok"]]
    assert answered == []


@pytest.mark.parametrize(("split", "flips"), [("dev", 12), ("holdout", 3)])
def test_gate_fails_for_low_no_answer_accuracy(
    fixture_report: dict[str, Any], split: str, flips: int
) -> None:
    # Twelve more dev errors (of 220) or three more holdout errors (of 50)
    # put the split below the floor of 0.95, also from a perfect run. The
    # counts include the scoped_no_answer cases of contract v5. The test
    # reads only the row status, not the case content.
    targets = [
        r["id"] for r in fixture_report["cases"]
        if r["kind"] == "no_answer" and r["split"] == split
        and r["production"]["no_answer_ok"]
    ][:flips]
    assert len(targets) == flips

    def answer(row: dict[str, Any]) -> None:
        if row["id"] in targets:
            row["production"]["no_answer_ok"] = False

    gate = E.evaluate_gate(_mutated(fixture_report, answer), _current_baseline(fixture_report),
        require_baseline=True)
    assert any(
        f.startswith("no-answer") and split in f for f in gate["failures"]
    ), [f.split(":", 1)[0] for f in gate["failures"]]


def test_semantic_channel_carries_the_paraphrase_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The hashed provider embeds the query words, so it is a lexical proxy and
    # its removal says little. A real embedder must carry the paraphrase cases.
    if not E.model2vec_available():
        pytest.skip("model2vec is not installed or its model is not cached")

    def model2vec_report() -> dict[str, Any]:
        return E.run_evaluation(
            cases_path=ROOT / "cases.json",
            vault=ROOT / "fixtures" / "vault",
            artifacts_json=ROOT / "fixtures" / "artifacts.json",
            contract_sha256=E.verify_contract(ROOT),
            embedding_provider="model2vec",
            label="pytest",
        )

    def paraphrase_mrr(report: dict[str, Any]) -> float:
        return report["systems"]["production"]["categories"]["paraphrase"]["all"]["mrr_at_10"]

    with_semantic = model2vec_report()
    monkeypatch.setattr(
        RetrievalEngine,
        "_semantic",
        lambda self, query, scope, limit, *, details=None: [],
    )
    monkeypatch.setattr(
        vector_index,
        "search_artifact_vectors",
        lambda *args, **kwargs: vector_index.ArtifactVectorSearchResult(),
    )
    without_semantic = model2vec_report()
    assert paraphrase_mrr(without_semantic) <= paraphrase_mrr(with_semantic) - 0.05
    assert (
        without_semantic["systems"]["production"]["all"]["mrr_at_10"]
        < with_semantic["systems"]["production"]["all"]["mrr_at_10"]
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_private_mode_reads_a_copy_and_writes_only_to_the_output_dir(tmp_path: Path) -> None:
    from ai_memory_mcp.artifacts.schema import migrate_artifact_db
    from ai_memory_mcp.artifacts.store import ArtifactStore
    from ai_memory_mcp.config import Settings

    vault = tmp_path / "private-vault"
    (vault / "Notes").mkdir(parents=True)
    (vault / "Notes" / "Widget Port.md").write_text(
        "---\nmemory_id: mem-widget-port\ntitle: Widget Port\nstatus: active\n---\n\n"
        "# Widget Port\n\nThe widget service listens on port 6123 in the sample setup.\n",
        encoding="utf-8",
    )
    (vault / "Restricted").mkdir()
    (vault / "Restricted" / "Hidden.md").write_text(
        "---\nmemory_id: mem-hidden\ntitle: Hidden\n---\n\n# Hidden\n\nwidget secret plan\n",
        encoding="utf-8",
    )
    source_state = tmp_path / "source-state"
    settings = Settings(
        memory_root=vault,
        state_dir=source_state,
        graph_path=source_state / "graph.json",
        embedding_provider="hashed",
        artifact_db=source_state / "artifacts.sqlite3",
        artifact_objects_dir=source_state / "objects",
        artifact_backup_dir=source_state / "backups",
    )
    source_state.mkdir()
    migrate_artifact_db(settings)
    fixture = json.loads((ROOT / "fixtures" / "artifacts.json").read_text(encoding="utf-8"))
    for batch in E._parsed_batches({"batches": fixture["batches"][:1]}):
        ArtifactStore(settings).apply_batch(batch)
    before_db = _digest(settings.artifact_db)
    before_note = _digest(vault / "Notes" / "Widget Port.md")

    cases = tmp_path / "private-cases.json"
    cases.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "widget-port",
                        "category": "exact_identifier",
                        "split": "dev",
                        "query": "which port does the widget service use?",
                        "relevant": [{"id": "mem-widget-port", "grade": 2}],
                    },
                    {
                        "id": "chat-lead",
                        "category": "raw_chat_lead",
                        "split": "holdout",
                        "query": "when does the ledger reconciliation run now?",
                        "relevant": [{"artifact": "m-hal-01", "grade": 2}],
                    },
                    {
                        "id": "hidden",
                        "category": "restricted",
                        "split": "holdout",
                        "query": "widget secret plan",
                        "restricted": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "runs"
    code = E.main(
        [
            "--cases", str(cases),
            "--vault", str(vault),
            "--artifact-db", str(settings.artifact_db),
            "--output-dir", str(output),
            "--label", "private-test",
        ]
    )
    assert code in (0, 1)
    reports = list(output.glob("retrieval-eval-*-private-private-test.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["mode"] == "private"
    assert report["corpus"]["artifacts_with_text"] > 0
    assert report["systems"]["production"]["all"]["restricted_leaks"] == 0
    assert _digest(settings.artifact_db) == before_db
    assert _digest(vault / "Notes" / "Widget Port.md") == before_note
    assert not (vault / "MEMORY.md").exists()


def test_private_mode_cannot_write_the_public_baseline(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        E.main(["--cases", str(tmp_path / "c.json"), "--vault", str(tmp_path), "--write-baseline"])


def test_write_baseline_needs_the_default_provider() -> None:
    with pytest.raises(SystemExit):
        E.main(["--write-baseline", "--embedding-provider", "model2vec"])
