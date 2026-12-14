"""Regression tests for the second review: eval harness and ranking fixes."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ai_memory_mcp import retrieval_eval as E
from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import FeedbackRollup
from ai_memory_mcp.index import build_index, current_index_path
from ai_memory_mcp.models import EvidencePacket, ScopeFilter, SearchHit
from ai_memory_mcp.retrieval import (
    RetrievalEngine,
    _lookup_feedback_rollup,
    _order_note_slices,
    _query_coverage,
    _raw_band_trigger_reason,
    _raw_exact_reason,
    _short_name_keys,
    merge_artifact_evidence,
    raw_query_identifiers,
)
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import compound_subtokens

NOW = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )


def _write(root: Path, relative: str, frontmatter: str, body: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{frontmatter.strip()}\n---\n\n{body.strip()}\n", encoding="utf-8")


def _note(
    memory_id: str,
    text: str,
    *,
    heading: str = "",
    path: str = "",
    reasons: list[str] | None = None,
    updated: str = "2026-08-01",
) -> SearchHit:
    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=path or f"core/{memory_id}.md",
        title=memory_id,
        heading=heading,
        text=text,
        score=0.9,
        updated=updated,
        ranks={"lexical": 1},
        reasons=list(reasons or []),
    )


def _packet(status: str, notes: list[SearchHit]) -> EvidencePacket:
    return EvidencePacket(query="", answer_status=status, results=notes, plan={}, diagnostics={})


def _raw(
    artifact_id: str,
    text: str,
    *,
    evidence_class: str = "raw",
    occurred_at: datetime | None = datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
) -> ArtifactSearchHit:
    return ArtifactSearchHit(
        artifact_id=artifact_id,
        artifact_uri=f"artifact://message/{artifact_id}",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="Alex Rivera",
        text=text,
        occurred_at=occurred_at,
        score=0.9,
        evidence_class=evidence_class,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# #3: slice identity in grading
# ---------------------------------------------------------------------------
def _item(memory_id: str, heading: str = "") -> E.RankedItem:
    return E.RankedItem(
        key=E._slice_key(memory_id, heading), memory_id=memory_id, heading=heading, text=""
    )


def test_preface_at_rank_one_does_not_hide_the_target_section() -> None:
    case = {"relevant": [{"id": "hub", "grade": 2, "heading": "Reindex"}]}
    graded = E.grade_ranking(case, [_item("hub"), _item("other"), _item("hub", "Reindex")])
    assert graded["answer_rank"] == 3
    assert graded["rr"] == pytest.approx(1 / 3)
    assert graded["recall_at_5"] == 1.0
    assert 0.0 < graded["ndcg_at_10"] <= 1.0


def test_production_items_keep_one_key_per_slice() -> None:
    def evidence(heading: str) -> SimpleNamespace:
        return SimpleNamespace(
            evidence_class="distilled", memory_id="hub", heading=heading, text="", artifact_uri=None
        )

    response = SimpleNamespace(
        citations=[SimpleNamespace(memory_id="hub", path="core/Hub.md")],
        evidence=[evidence(""), evidence("Reindex"), evidence("Reindex")],
    )
    world = E.EvalWorld(settings=None, restricted_ids=set(), restricted_canaries=[])
    keys = [item.key for item in E.production_items(world, response)]
    assert keys[0] != keys[1]
    assert keys[1] == keys[2]


# ---------------------------------------------------------------------------
# #2 and #23: the BM25 baseline
# ---------------------------------------------------------------------------
def _bm25_world(tmp_path: Path) -> E.EvalWorld:
    vault = tmp_path / "source-vault"
    vault.mkdir()
    _write(
        vault,
        "Notes/Incident.md",
        "memory_id: mem-incident\ntitle: Cache Incident\nstatus: active\nidentifiers:\n  - ZED-4242",
        "# Cache Incident\n\nThe cache warmed slowly after the deploy.",
    )
    # Many short out-of-scope notes repeat the term, so they outrank the
    # in-scope note. A LIMIT before the scope filter loses the in-scope note.
    for index in range(230):
        _write(
            vault,
            f"Projects/Beta/Widget {index:03d}.md",
            f"memory_id: mem-beta-{index:03d}\ntitle: Widget {index:03d}\nstatus: active",
            "# Widget\n\nwidget widget widget.",
        )
    _write(
        vault,
        "Projects/Alpha/Long Note.md",
        "memory_id: mem-alpha-long\ntitle: Alpha Long Note\nstatus: active",
        "# Alpha Long Note\n\n" + " ".join(["filler text about other topics"] * 80) + " widget",
    )
    _write(
        vault,
        "Notes/Scoped.md",
        "memory_id: mem-scoped\ntitle: Scoped Widget\nstatus: active\n"
        "scope_kind: service\nscope_id: svc-one",
        "# Scoped Widget\n\nOne widget lives here.",
    )
    _write(
        vault,
        "Notes/Old Widget.md",
        "memory_id: mem-old-widget\ntitle: Old Widget\nstatus: superseded",
        "# Old Widget\n\nwidget widget widget widget.",
    )
    world = E.build_world(tmp_path / "work", vault=vault)
    service = MemoryService(world.settings)
    assert service.sync().ok
    return world


def test_bm25_baseline_indexes_frontmatter_ids_and_filters_scope_first(tmp_path: Path) -> None:
    world = _bm25_world(tmp_path)
    baseline = E.BM25Baseline(world)
    try:
        hits = baseline.search("ZED-4242", None)
        assert hits and hits[0].memory_id == "mem-incident"

        alpha = baseline.search("widget", {"project": "alpha"})
        assert [item.memory_id for item in alpha] == ["mem-alpha-long"]

        # A scope other than project also applies.
        scoped = baseline.search("widget", {"scope_id": "svc-one"})
        assert [item.memory_id for item in scoped] == ["mem-scoped"]

        # Without scope arguments, production recall keeps active notes only.
        unscoped = {item.memory_id for item in baseline.search("widget", None)}
        assert "mem-old-widget" not in unscoped
    finally:
        baseline.close()


# ---------------------------------------------------------------------------
# #18: gate blind spots and --write-baseline
# ---------------------------------------------------------------------------
def _report(
    *,
    dev: float = 0.8,
    holdout: float = 0.8,
    bm25_dev: float = 0.6,
    bm25_holdout: float = 0.6,
    scope_leaks: int = 0,
    active_first: float = 1.0,
    reranker: str = "none",
) -> dict[str, Any]:
    def group(mrr: float, leaks: int = 0) -> dict[str, Any]:
        return {
            "mrr_at_10": mrr,
            "recall_at_5": mrr,
            "ndcg_at_10": mrr,
            "no_answer_accuracy": 1.0,
            "active_first_rate": active_first,
            "restricted_leaks": 0,
            "scope_leaks": leaks,
        }

    return {
        "embedding_provider": "hashed",
        "reranker": reranker,
        "contract_sha256": "abc",
        "run_at": "2026-01-01T00:00:00+00:00",
        "label": "test",
        "mode": "fixture",
        "elapsed_seconds": 0.1,
        "surfaces": {"briefing": {"scopes_checked": 1, "leaking_scopes": []}},
        "systems": {
            "production": {
                "dev": group(dev),
                "holdout": group(holdout),
                "all": group(dev, scope_leaks),
                "categories": {},
            },
            "bm25": {
                "dev": group(bm25_dev),
                "holdout": group(bm25_holdout),
                "all": group(bm25_dev),
                "categories": {},
            },
        },
        "cases": [],
    }


def test_gate_checks_the_holdout_bm25_floor_scope_leaks_and_active_first() -> None:
    assert E.evaluate_gate(_report(), None)["passed"]

    holdout_gap = E.evaluate_gate(
        _report(holdout=0.5, bm25_holdout=0.6, reranker="gte"), None
    )
    assert any(
        item.startswith("bm25-non-inferiority") and "holdout" in item
        for item in holdout_gap["failures"]
    )

    leaking = E.evaluate_gate(_report(scope_leaks=1), None)
    assert any(item.startswith("scope-leak") for item in leaking["failures"])

    good = _report()
    baseline = {"contract_sha256": "abc", "providers": {"hashed": {"headline": E.headline(good)}}}
    assert "dev.active_first_rate" in E.headline(good)
    regressed = E.evaluate_gate(_report(active_first=0.5), baseline)
    assert any("active_first_rate" in item for item in regressed["failures"])


def test_write_baseline_refuses_a_failing_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(E, "verify_contract", lambda root: "abc")
    monkeypatch.setattr(
        E, "run_evaluation", lambda **kwargs: _report(scope_leaks=1)
    )
    baseline_path = tmp_path / "baseline.json"
    code = E.main(
        [
            "--write-baseline",
            "--skip-model2vec",
            "--json",
            "--baseline", str(baseline_path),
            "--output-dir", str(tmp_path / "runs"),
        ]
    )
    assert code == 1
    assert not baseline_path.exists()

    monkeypatch.setattr(E, "run_evaluation", lambda **kwargs: _report())
    code = E.main(
        [
            "--write-baseline",
            "--skip-model2vec",
            "--json",
            "--baseline", str(baseline_path),
            "--output-dir", str(tmp_path / "runs"),
        ]
    )
    assert code == 0
    assert json.loads(baseline_path.read_text(encoding="utf-8"))["providers"]["hashed"]


# ---------------------------------------------------------------------------
# #4: exact identifiers in raw chat
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query",
    [
        "how do we configure CI/CD deployments?",
        "is the file UTF-8?",
        "read/write access",
        "run the a/b test",
        "tier-1 support",
    ],
)
def test_common_slash_and_hyphen_words_are_not_raw_identifiers(query: str) -> None:
    assert raw_query_identifiers(query) == []


def test_tickets_prs_and_file_paths_are_raw_identifiers() -> None:
    assert raw_query_identifiers("who owns BRM-930?") == ["BRM-930"]
    assert raw_query_identifiers("status of PR #42") == ["PR #42"]
    assert raw_query_identifiers("see src/app/main.py") == ["src/app/main.py"]


def test_raw_path_match_respects_slash_boundaries() -> None:
    inside = _raw("raw-inside", "copied to other/config/app.yaml/backup yesterday")
    exact = _raw("raw-exact", "the default lives in config/app.yaml.")
    assert _raw_exact_reason("config/app.yaml", inside) is None
    assert _raw_exact_reason("where is config/app.yaml", exact) == "exact identifier"


def test_slash_word_in_chat_does_not_beat_an_answered_note(tmp_path: Path) -> None:
    note = _note(
        "mem-deploy",
        "Configure CI/CD deployments in the pipeline settings file.",
        reasons=["title match"],
    )
    merged = merge_artifact_evidence(
        "how do we configure CI/CD deployments?",
        _packet("answered", [note]),
        [_raw("burst-lol", "lol is CI/CD down?", evidence_class="burst")],
        settings=_settings(tmp_path),
        now=NOW,
        limit=5,
    )
    assert merged.results[0].memory_id == "mem-deploy"
    assert merged.answer_status == "answered"
    assert all("exact identifier" not in hit.reasons for hit in merged.results)


# ---------------------------------------------------------------------------
# #5: intent trigger
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query",
    [
        "which tool rotates the signing keys for the phone app's push messages?",
        "where do error messages for the importer go?",
        "why does the API call to the sync service fail?",
        "where are the meeting notes template files?",
        "list the recent decisions about storage",
    ],
)
def test_technical_phrases_do_not_trigger_message_intent(query: str) -> None:
    note = _note("mem-a", "Some unrelated text.")
    reason = _raw_band_trigger_reason(
        query,
        _packet("answered", [note]),
        [note],
        [SearchHit(memory_id="raw", source_id="artifact", path="", title="", heading="",
                   text="hello there", score=0.1, evidence_class="raw")],
    )
    assert reason != "intent"


def test_zero_coverage_raw_never_hides_an_answered_note(tmp_path: Path) -> None:
    note = _note(
        "tool-keyring",
        "Keyring Sync rotates the signing keys for push notifications on the phone app.",
    )
    merged = merge_artifact_evidence(
        "what did the team say in chat about signing key rotation?",
        _packet("answered", [note]),
        [
            _raw("raw-a", "Lunch is at noon on the third floor today, see you there."),
            _raw("raw-b", "Can somebody water the plants this weekend, please?"),
        ],
        settings=_settings(tmp_path),
        now=NOW,
        limit=5,
    )
    assert merged.results[0].memory_id == "tool-keyring"
    assert merged.answer_status == "answered"


def test_a_raw_lead_is_not_answered_by_the_note_that_follows(tmp_path: Path) -> None:
    # The status describes the first result. A non-exact raw message is a
    # lead, so an answered note at rank 2 does not make the packet answered.
    note = _note("mem-cutover", "The cutover moved to Friday after the review.")
    merged = merge_artifact_evidence(
        "what did Alex say in chat about the cutover?",
        _packet("answered", [note]),
        [_raw("raw-cutover", "Heads up: the cutover moved to Friday, not Thursday.")],
        settings=_settings(tmp_path),
        now=NOW,
        limit=5,
    )
    assert merged.results[0].evidence_class == "raw"
    assert merged.results[1].memory_id == "mem-cutover"
    assert merged.answer_status == "no_answer"


# ---------------------------------------------------------------------------
# #17: coverage symmetry and limit == 1
# ---------------------------------------------------------------------------
def test_note_coverage_counts_the_path_and_memory_id() -> None:
    note = _note("mem-halyard", "Unrelated words.", path="core/Projects/Halyard/README.md")
    assert _query_coverage({"halyard"}, note) == 1.0


def test_limit_one_returns_a_full_coverage_raw_lead(tmp_path: Path) -> None:
    note = _note("mem-other", "The release train leaves every Tuesday.")
    raw = _raw("raw-warmup", "In chat: the cache warmup now takes ten minutes after deploy.")
    merged = merge_artifact_evidence(
        "what was said in chat about the cache warmup?",
        _packet("answered", [note]),
        [raw],
        settings=_settings(tmp_path),
        now=NOW,
        limit=1,
    )
    assert [hit.memory_id for hit in merged.results] == ["raw-warmup"]

    no_answer = merge_artifact_evidence(
        "cache warmup duration",
        _packet("no_answer", [_note("mem-other", "The release train leaves every Tuesday.")]),
        [_raw("raw-warmup", "The cache warmup duration is ten minutes after each deploy.")],
        settings=_settings(tmp_path),
        now=NOW,
        limit=1,
    )
    assert [hit.memory_id for hit in no_answer.results] == ["raw-warmup"]


# ---------------------------------------------------------------------------
# #15: short names at the vault root
# ---------------------------------------------------------------------------
def test_root_file_stem_counts_as_a_short_name() -> None:
    assert "readme" in _short_name_keys("core/README.md", "Welcome")
    assert "readme" in _short_name_keys("core/proj-b/README.md", "Project B")


def test_superseding_a_bare_readme_does_not_hijack_a_nested_readme(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = settings.memory_root
    _write(root, "README.md", "memory_id: mem-root\ntitle: Welcome\nstatus: active",
           "# Welcome\n\nWelcome to the vault.")
    _write(root, "proj-b/README.md", "memory_id: mem-b\ntitle: Project B\nstatus: active",
           "# Project B\n\nThe zephyr gateway listens on port 7311.")
    _write(root, "Guide.md",
           "memory_id: mem-guide\ntitle: Guide\nstatus: active\nsupersedes:\n  - \"[[README]]\"",
           "# Guide\n\nA new welcome guide.")
    build_index(settings, force=True)
    packet = RetrievalEngine(settings).search("zephyr gateway port", limit=3)
    assert packet.results[0].memory_id == "mem-b"
    assert "redirected from superseded note" not in packet.results[0].reasons


# ---------------------------------------------------------------------------
# #16: frontmatter identifiers
# ---------------------------------------------------------------------------
def _frontmatter_vault(tmp_path: Path) -> Settings:
    settings = _settings(tmp_path)
    root = settings.memory_root
    _write(
        root,
        "Projects/Corvid/Corvid Handbook.md",
        "memory_id: cor-handbook\ntitle: Corvid Handbook\nstatus: active\n"
        "identifiers:\n  - COR-120\n"
        "supersedes:\n  - \"[[Projects/Corvid/README]]\"\n"
        "provenance:\n  - reference: archive/source/handbook.md",
        "# Corvid Handbook\n\nCorvid ships as one binary.\n\n"
        "## Install\n\nDownload the binary and run the installer.\n\n"
        "## Ownership\n\nThe developer tools team owns the release cadence.",
    )
    for index in range(3):
        _write(
            root,
            f"Notes/Tracking {index}.md",
            f"memory_id: mem-track-{index}\ntitle: Tracking {index}\nstatus: active",
            f"# Tracking {index}\n\nWhat is tracked under this board is reviewed weekly.",
        )
    build_index(settings, force=True)
    return settings


def test_only_declared_identifiers_reach_every_chunk(tmp_path: Path) -> None:
    settings = _frontmatter_vault(tmp_path)
    index_path = current_index_path(settings)
    assert index_path is not None
    with sqlite3.connect(index_path) as connection:
        rows = connection.execute(
            "SELECT c.ordinal, f.identifiers, c.identifiers FROM chunks c "
            "JOIN chunks_fts f ON f.chunk_id = c.chunk_id "
            "WHERE c.memory_id = 'cor-handbook' ORDER BY c.ordinal"
        ).fetchall()
    connection.close()
    assert len(rows) >= 2
    for ordinal, fts_identifiers, stored in rows:
        assert fts_identifiers == stored
        assert "COR-120" in fts_identifiers.split()
        assert "archive/source/handbook.md" not in fts_identifiers
        if ordinal > 0:
            assert "Projects/Corvid/README" not in fts_identifiers


def test_frontmatter_identifier_is_exact_evidence(tmp_path: Path) -> None:
    settings = _frontmatter_vault(tmp_path)
    packet = RetrievalEngine(settings).search("what is tracked under COR-120?", limit=5)
    top = packet.results[0]
    assert top.memory_id == "cor-handbook"
    assert any(reason.startswith("exact identifier") for reason in top.reasons)
    # A question keeps the exact match at rank 1, but the answer score sets
    # its status. A lookup with the same identifier answers without it.
    answerability = packet.diagnostics["answerability"]
    assert answerability["exact"] is True
    assert answerability["decision"] in {"score", "scoped_union"}
    lookup = RetrievalEngine(settings).search("COR-120 tracking", limit=5)
    assert lookup.results[0].memory_id == "cor-handbook"
    assert lookup.answer_status == "answered"
    assert lookup.diagnostics["answerability"]["decision"] == "exact"


# ---------------------------------------------------------------------------
# Lexical index and slice order
# ---------------------------------------------------------------------------
def test_compound_tokens_are_searchable_by_their_parts(tmp_path: Path) -> None:
    assert compound_subtokens("posting_batch_size LedgerSkewHigh") == [
        "posting", "batch", "size", "ledger", "skew", "high",
    ]
    settings = _settings(tmp_path)
    _write(
        settings.memory_root,
        "Service.md",
        "memory_id: mem-service\ntitle: Service\nstatus: active",
        "# Service\n\nThe service writes postings.\n\n"
        "## Configuration\n\n| Key | Default |\n| --- | --- |\n| posting_batch_size | 500 |\n\n"
        "## Overview Notes\n\nThe service has a batch mode.",
    )
    build_index(settings, force=True)
    lexical = RetrievalEngine(settings)._lexical("posting batch size", ScopeFilter(), 10)
    assert lexical[0].heading == "Configuration"


def test_slices_of_one_note_follow_lexical_rank_in_the_note_positions() -> None:
    preface = _note("hub", "Overview text.")
    preface.ranks = {"lexical": 2, "semantic": 1}
    preface.score = 1.0
    other = _note("other", "Other text.")
    other.score = 0.9
    section = _note("hub", "Stages text.", heading="Stages")
    section.ranks = {"lexical": 1, "semantic": 20}
    section.score = 0.8
    ordered = _order_note_slices([preface, other, section])
    assert [hit.heading for hit in ordered] == ["Stages", "", ""]
    assert [hit.memory_id for hit in ordered] == ["hub", "other", "hub"]
    assert [hit.score for hit in ordered] == [1.0, 0.9, 0.8]


# ---------------------------------------------------------------------------
# #21: legacy preface anchor
# ---------------------------------------------------------------------------
def test_feedback_lookup_accepts_the_legacy_preface_anchor() -> None:
    rollup = FeedbackRollup(
        target_id="mem-a",
        slice_id="overview",
        status="confirmed",
        validated_episodes=1,
        used_episodes=0,
        contradicted_count=0,
        pinned=False,
        superseded_by=None,
        last_content_hash=None,
        last_contradicted_hash=None,
        last_updated="2026-08-01T00:00:00Z",
    )
    hit = _note("mem-a", "Preface.")
    hit.slice_id = "mem-a#_overview"
    assert _lookup_feedback_rollup({("mem-a", "overview"): rollup}, hit) is rollup
