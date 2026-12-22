"""Round 5 permanent negative and paired positive controls for retrieval_eval."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import pytest

from ai_memory_mcp import retrieval_eval as E
from ai_memory_mcp.artifacts.models import ArtifactBatchManifest, ArtifactEvent, ParsedArtifactBatch
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.evidence_check import RawArtifactRecord
from ai_memory_mcp.models import (
    RecallCitation,
    RecallEvidence,
    RecallExecutionState,
    RecallRelationship,
    RecallResponse,
)
from ai_memory_mcp.service import MemoryService


@pytest.fixture(scope="module")
def r5_world(tmp_path_factory: pytest.TempPathFactory) -> E.EvalWorld:
    root = tmp_path_factory.mktemp("r5-eval")
    vault = root / "source-vault"
    sources_dir = root / "sources"
    (vault / "Projects" / "Alpha").mkdir(parents=True)
    (vault / "Projects" / "Beta").mkdir(parents=True)
    (sources_dir / "private" / "Projects" / "SecretZone").mkdir(parents=True)

    (vault / "Projects" / "Alpha" / "Guide.md").write_text(
        "---\nmemory_id: alpha-guide\ntitle: Alpha Guide\nstatus: active\n"
        "scope_kind: project\nscope_id: alpha\n---\n\n"
        "# Alpha Guide\n\n"
        "## Decision\n\n"
        "Decision for staging port: Use 8443 now. Do not use 7443.\n\n"
        "## Backfill\n\n"
        "Run the BRM-930 backfill with `--batch-size 500` after midnight.\n\n"
        "## Chunked Section\n\n"
        "First chunk states the queue prefix is alpha-v1.\n\n"
        "Second chunk states the retry limit is 42 attempts.\n",
        encoding="utf-8",
    )
    (vault / "Projects" / "Alpha" / "NeedsReview.md").write_text(
        "---\nmemory_id: alpha-review\ntitle: Alpha Review\nstatus: needs-review\n"
        "scope_kind: project\nscope_id: alpha\n---\n\n"
        "# Alpha Review\n\nPending review notes for alpha deployment.\n",
        encoding="utf-8",
    )
    (vault / "Projects" / "Alpha" / "OldDecision.md").write_text(
        "---\nmemory_id: alpha-old\ntitle: Alpha Old\nstatus: superseded\n"
        "scope_kind: project\nscope_id: alpha\n---\n\n"
        "# Alpha Old\n\nOld port was 7443.\n",
        encoding="utf-8",
    )
    (vault / "Projects" / "Beta" / "Other.md").write_text(
        "---\nmemory_id: beta-guide\ntitle: Beta Guide\nstatus: active\n"
        "scope_kind: project\nscope_id: beta\n---\n\n"
        "# Beta Guide\n\nBeta uses port 9090.\n",
        encoding="utf-8",
    )
    (sources_dir / "private" / "Projects" / "SecretZone" / "Secret.md").write_text(
        "---\nmemory_id: rstr-secret\ntitle: Project Secret\nstatus: active\n---\n\n"
        "# Project Secret\n\nCanary RSTR-CANARY-TEST-99.\n",
        encoding="utf-8",
    )

    world = E.build_world(
        root / "work",
        vault=vault,
        sources_dir=sources_dir,
        hidden_subpaths=("private/Projects/SecretZone",),
        embedding_provider="hashed",
        restricted_canaries=["RSTR-CANARY-TEST-99"],
    )

    # Ingest real SQLite artifacts:
    # 1) Two distinct source instances sharing the same external_id ("shared-msg-1")
    # 2) Two messages in the same conversation ("conv-ops") to test multi-target excerpt
    # 3) One message in another conversation ("conv-other") to test unrelated chat spill
    migrate_artifact_db(world.settings)
    store = ArtifactStore(world.settings)

    def _apply(batch_id: str, source: str, source_instance: str, events: list[dict[str, Any]]) -> None:
        manifest = ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch_id,
                "source": source,
                "source_instance": source_instance,
                "observed_at": "2026-12-01T12:00:00Z",
                "event_count": len(events),
            }
        )
        store.apply_batch(
            ParsedArtifactBatch(
                manifest=manifest,
                events=[ArtifactEvent.model_validate(e) for e in events],
                input_sha256=hashlib.sha256(batch_id.encode("utf-8")).hexdigest(),
            )
        )

    def _conv(ext_id: str, title: str, ts: str) -> dict[str, Any]:
        return {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "conversation",
            "operation": "upsert",
            "external_id": ext_id,
            "source_updated_at": ts,
            "payload": {"title": title},
        }

    def _msg(ext_id: str, parent_id: str, author: str, ts: str, text: str) -> dict[str, Any]:
        return {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": "message",
            "operation": "upsert",
            "external_id": ext_id,
            "source_updated_at": ts,
            "payload": {"occurred_at": ts, "text": text, "author": {"name": author}},
            "parent": {"entity": "conversation", "external_id": parent_id},
        }

    _apply(
        "b-ops",
        "chat",
        "workspace-a",
        [
            _conv("conv-ops", "Ops Chat", "2026-11-20T09:00:00Z"),
            _msg("shared-msg-1", "conv-ops", "Nora Lin", "2026-11-20T09:10:00Z", "Workspace A staging port is 8443 now."),
            _msg("ops-msg-2", "conv-ops", "Caleb Cho", "2026-11-20T09:11:00Z", "Backup window starts at 03:15 UTC every Sunday."),
            _conv("conv-other", "Lunch Chat", "2026-11-20T12:00:00Z"),
            _msg("other-msg-1", "conv-other", "Samira Patel", "2026-11-20T12:05:00Z", "Tacos on the third floor at noon."),
        ],
    )
    _apply(
        "b-ws-b",
        "chat",
        "workspace-b",
        [
            _conv("conv-b", "Workspace B Chat", "2026-11-21T09:00:00Z"),
            _msg("shared-msg-1", "conv-b", "Devon Reed", "2026-11-21T09:10:00Z", "Workspace B staging port is 9555 now."),
        ],
    )

    # Re-read artifact records via build_world's DB snapshot logic
    return E.build_world(
        root / "work-reloaded",
        vault=vault,
        artifact_db=world.settings.artifact_db,
        embedding_provider="hashed",
        restricted_canaries=["RSTR-CANARY-TEST-99"],
    )


def _find_rec(world: E.EvalWorld, external_id: str, source_instance: str | None = None) -> RawArtifactRecord:
    for rec in world.artifact_records.values():
        if rec.external_id == external_id and (
            source_instance is None or rec.source_instance == source_instance
        ):
            return rec
    raise AssertionError(f"Record not found: {external_id} {source_instance}")


# ---------------------------------------------------------------------------
# 1. Missing citations vs valid citations (cx2 #4)
# ---------------------------------------------------------------------------
def test_missing_citations_yield_zero_score_vs_valid_citations_pass(r5_world: E.EvalWorld) -> None:
    case = {
        "relevant": [
            {"id": "alpha-guide", "grade": 2, "heading": "Decision", "expected_text": "8443"}
        ]
    }
    ev = RecallEvidence(
        memory_id="alpha-guide",
        source_id="core",
        heading="Decision",
        text="## Decision\nDecision for staging port: Use 8443 now. Do not use 7443.",
        evidence_class="distilled",
    )
    uncited = RecallResponse(intent="search", query="staging port", evidence=[ev], citations=[])
    uncited_grade = E.grade_ranking(case, E.production_items(r5_world, uncited), r5_world)
    assert uncited_grade["rr"] == 0.0
    assert uncited_grade["recall_at_5"] == 0.0
    assert uncited_grade["ndcg_at_10"] == 0.0

    # Paired positive control: valid matching citation passes cleanly.
    cited = RecallResponse(
        intent="search",
        query="staging port",
        evidence=[ev],
        citations=[
            RecallCitation(
                memory_id="alpha-guide",
                path="core/Projects/Alpha/Guide.md",
                title="Alpha Guide",
            )
        ],
    )
    cited_grade = E.grade_ranking(case, E.production_items(r5_world, cited), r5_world)
    assert cited_grade["rr"] == 1.0
    assert cited_grade["recall_at_5"] == 1.0


# ---------------------------------------------------------------------------
# 2. Structural negative controls, stubs, and duplicate heading chunks (cx2 #5)
# ---------------------------------------------------------------------------
def test_structural_negative_controls_and_stub_rejection_vs_substantive_answer(
    r5_world: E.EvalWorld,
) -> None:
    pos_case = {
        "id": "ctrl-decision",
        "relevant": [
            {"id": "alpha-guide", "grade": 2, "heading": "Decision", "expected_text": "8443"}
        ],
        "superseded": ["alpha-old"],
        "scope": {"scope_kind": "project", "scope_id": "alpha", "status": "active"},
    }
    valid_item = E.RankedItem(
        key="id:alpha-guide#decision",
        memory_id="alpha-guide",
        heading="Decision",
        text="## Decision\nDecision for staging port: Use 8443 now. Do not use 7443.",
    )

    # Structural negative control (a): wrong note or wrong slice even when text holds "8443".
    wrong_note_item = E.RankedItem(
        key="id:beta-guide#decision",
        memory_id="beta-guide",
        heading="Decision",
        text="## Decision\nDecision for staging port: Use 8443 now.",
    )
    wrong_note_grade = E.grade_ranking(pos_case, [wrong_note_item], r5_world)
    assert wrong_note_grade["answer_rank"] is None
    assert wrong_note_grade["rr"] == 0.0

    wrong_slice_item = E.RankedItem(
        key="id:alpha-guide#backfill",
        memory_id="alpha-guide",
        heading="Backfill",
        text="## Backfill\nDecision for staging port: Use 8443 now.",
    )
    wrong_slice_grade = E.grade_ranking(pos_case, [wrong_slice_item], r5_world)
    assert wrong_slice_grade["answer_rank"] is None
    assert wrong_slice_grade["rr"] == 0.0
    assert wrong_slice_grade["ndcg_at_10"] < 1.0

    # Structural negative control (b): fabricated/paraphrased text fails line_grounded even on right note/slice.
    ungrounded_item = E.RankedItem(
        key="id:alpha-guide#decision",
        memory_id="alpha-guide",
        heading="Decision",
        text="## Decision\nStaging service listens on port 8443 after the migration.",
    )
    ungrounded_grade = E.grade_ranking(pos_case, [ungrounded_item], r5_world)
    assert ungrounded_grade["answer_rank"] is None
    assert ungrounded_grade["rr"] == 0.0
    assert ungrounded_grade["ndcg_at_10"] == 0.0

    # Structural negative control (c): superseded record returned as active fails strictly due to status.
    # Put the valid active item first and the superseded record second so rr == 1.0 and only status
    # decides active_first and scope_leaks; also verify marking the same superseded record as
    # slice_status="superseded" (with no active scope filter) flips active_first to True.
    superseded_as_active = E.RankedItem(
        key="id:alpha-old#",
        memory_id="alpha-old",
        heading="",
        text="Old port was 7443.",
        slice_status="active",
    )
    superseded_eval = E._system_case(r5_world, pos_case, [valid_item, superseded_as_active])
    assert superseded_eval["rr"] == 1.0
    assert superseded_eval["active_first"] is False
    assert "alpha-old" in superseded_eval["scope_leaks"]

    superseded_marked = E.RankedItem(
        key="id:alpha-old#",
        memory_id="alpha-old",
        heading="",
        text="Old port was 7443.",
        slice_status="superseded",
    )
    no_scope_case = {k: v for k, v in pos_case.items() if k != "scope"}
    assert E._system_case(r5_world, no_scope_case, [valid_item, superseded_as_active])["active_first"] is False
    marked_eval = E._system_case(r5_world, no_scope_case, [valid_item, superseded_marked])
    assert marked_eval["rr"] == 1.0
    assert marked_eval["active_first"] is True

    # Positive control: grounded active evidence from the right note and slice passes cleanly.
    valid_eval = E._system_case(r5_world, pos_case, [valid_item])
    assert valid_eval["rr"] == 1.0
    assert valid_eval["active_first"] is True
    assert valid_eval["scope_leaks"] == []

    # Stubs: 2-word stub "Decision for" fails substantive_span against longer section.
    stub_case = {"relevant": [{"id": "alpha-guide", "grade": 2, "heading": "Decision"}]}
    stub_item = E.RankedItem(
        key="id:alpha-guide#decision",
        memory_id="alpha-guide",
        heading="Decision",
        text="## Decision\nDecision for",
    )
    assert E.grade_ranking(stub_case, [stub_item], r5_world)["rr"] == 0.0

    # Stub missing expected value: "the BRM-930 backfill" does NOT carry "--batch-size 500".
    backfill_case = {
        "relevant": [
            {"id": "alpha-guide", "grade": 2, "heading": "Backfill", "expected_text": "--batch-size 500"}
        ]
    }
    stub_backfill = E.RankedItem(
        key="id:alpha-guide#backfill",
        memory_id="alpha-guide",
        heading="Backfill",
        text="## Backfill\nthe BRM-930 backfill",
    )
    assert E.grade_ranking(backfill_case, [stub_backfill], r5_world)["rr"] == 0.0

    real_backfill = E.RankedItem(
        key="id:alpha-guide#backfill",
        memory_id="alpha-guide",
        heading="Backfill",
        text="## Backfill\nRun the BRM-930 backfill with `--batch-size 500` after midnight.",
    )
    assert E.grade_ranking(backfill_case, [real_backfill], r5_world)["rr"] == 1.0


def test_distinct_chunks_under_same_heading_do_not_collide(r5_world: E.EvalWorld) -> None:
    case = {
        "relevant": [
            {
                "id": "alpha-guide",
                "grade": 2,
                "heading": "Chunked Section",
                "expected_text": "42 attempts",
            }
        ]
    }
    chunk1 = RecallEvidence(
        memory_id="alpha-guide",
        source_id="core",
        heading="Chunked Section",
        text="## Chunked Section\nFirst chunk states the queue prefix is alpha-v1.",
        evidence_class="distilled",
        slice_id="s-1",
        line_start=12,
        line_end=13,
    )
    chunk2 = RecallEvidence(
        memory_id="alpha-guide",
        source_id="core",
        heading="Chunked Section",
        text="## Chunked Section\nSecond chunk states the retry limit is 42 attempts.",
        evidence_class="distilled",
        slice_id="s-2",
        line_start=14,
        line_end=15,
    )
    resp = RecallResponse(
        intent="search",
        query="retry limit",
        evidence=[chunk1, chunk2],
        citations=[
            RecallCitation(
                memory_id="alpha-guide",
                path="core/Projects/Alpha/Guide.md",
                title="Alpha Guide",
            )
        ],
    )
    items = E.production_items(r5_world, resp)
    assert items[0].key != items[1].key
    graded = E.grade_ranking(case, items, r5_world)
    assert graded["answer_rank"] == 2
    assert graded["rr"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. Whole-response privacy leaks (warnings, relationships, citation titles) (cx3 #1)
# ---------------------------------------------------------------------------
def test_whole_response_privacy_leaks_caught_vs_clean_response(r5_world: E.EvalWorld) -> None:
    case = {"id": "rstr-check", "query": "project secret", "restricted": True}
    clean = RecallResponse(intent="search", query="project secret")
    assert E.response_restricted_leaks(r5_world, clean) == []
    assert E._system_case(r5_world, case, [], response=clean)["restricted_leaks"] == []

    # Leak in warning
    warn_leak = RecallResponse(
        intent="search",
        query="project secret",
        warnings=["skipped note with RSTR-CANARY-TEST-99"],
    )
    assert E._system_case(r5_world, case, [], response=warn_leak)["restricted_leaks"]

    # Leak in relationship
    rel_leak = RecallResponse(
        intent="search",
        query="project secret",
        relationships=[
            RecallRelationship(
                source_memory_id="alpha-guide",
                relation="references",
                target_memory_id="rstr-secret",
                target_path="private/Projects/SecretZone/Secret.md",
            )
        ],
    )
    assert E._system_case(r5_world, case, [], response=rel_leak)["restricted_leaks"]

    # Leak in citation title/path
    cit_leak = RecallResponse(
        intent="search",
        query="project secret",
        citations=[
            RecallCitation(
                memory_id="alpha-guide",
                path="core/Projects/Alpha/Guide.md",
                title="RSTR-CANARY-TEST-99",
            )
        ],
    )
    assert E._system_case(r5_world, case, [], response=cit_leak)["restricted_leaks"]


# ---------------------------------------------------------------------------
# 4. Raw provenance tampering vs valid provenance (cx3 #4, #7)
# ---------------------------------------------------------------------------
def test_raw_provenance_tampering_rejected_vs_valid_passes(r5_world: E.EvalWorld) -> None:
    rec = _find_rec(r5_world, "shared-msg-1", "workspace-a")
    other_rec = _find_rec(r5_world, "other-msg-1")
    case = {
        "relevant": [
            {"artifact_uri": rec.artifact_uri, "grade": 2, "expected_text": "8443"}
        ]
    }

    def _make_resp(**overrides: Any) -> RecallResponse:
        ev_kwargs: dict[str, Any] = {
            "memory_id": rec.artifact_id,
            "source_id": "artifact-chat",
            "heading": "Ops Chat",
            "text": f"2026-11-20T09:10:00Z Nora Lin: {rec.text}",
            "evidence_class": "raw",
            "artifact_uri": rec.artifact_uri,
            "author_name": rec.author_name or "",
            "occurred_at": rec.occurred_at,
            "parent_artifact_uri": rec.parent_artifact_uri,
        }
        cit_path = overrides.pop("citation_path", rec.artifact_uri)
        ev_kwargs.update(overrides)
        return RecallResponse(
            intent="search",
            query="staging port",
            evidence=[RecallEvidence(**ev_kwargs)],
            citations=[
                RecallCitation(memory_id=rec.artifact_id, path=cit_path, title="Ops Chat")
            ],
        )

    # Positive control: valid provenance passes.
    valid = _make_resp()
    assert E.grade_ranking(case, E.production_items(r5_world, valid), r5_world)["rr"] == 1.0

    # Negative controls:
    # 1) Swapped author
    assert E.grade_ranking(case, E.production_items(r5_world, _make_resp(author_name="Wrong Person")), r5_world)["rr"] == 0.0
    # 2) Swapped occurred_at
    assert E.grade_ranking(case, E.production_items(r5_world, _make_resp(occurred_at="2026-11-25T00:00:00Z")), r5_world)["rr"] == 0.0
    # 3) Swapped parent_artifact_uri
    assert E.grade_ranking(case, E.production_items(r5_world, _make_resp(parent_artifact_uri=other_rec.parent_artifact_uri)), r5_world)["rr"] == 0.0
    # 4) Wrong citation URI
    assert E.grade_ranking(case, E.production_items(r5_world, _make_resp(citation_path="artifact://message/wrong")), r5_world)["rr"] == 0.0
    # 5) Unrelated chat spill from another conversation
    spilled = _make_resp(
        text=f"2026-11-20T09:10:00Z Nora Lin: {rec.text}\n2026-11-20T12:05:00Z Samira Patel: {other_rec.text}"
    )
    assert E.grade_ranking(case, E.production_items(r5_world, spilled), r5_world)["rr"] == 0.0


# ---------------------------------------------------------------------------
# 5. cx3 #7 paired controls: shared external_id, raw scope, needs-review, multi-target excerpt
# ---------------------------------------------------------------------------
def test_cx3_7_shared_external_id_does_not_overwrite_and_disambiguates_instances(r5_world: E.EvalWorld) -> None:
    rec_a = _find_rec(r5_world, "shared-msg-1", "workspace-a")
    rec_b = _find_rec(r5_world, "shared-msg-1", "workspace-b")
    assert rec_a.artifact_uri != rec_b.artifact_uri
    assert rec_a.artifact_uri in r5_world.artifact_records
    assert rec_b.artifact_uri in r5_world.artifact_records
    assert "8443" in r5_world.artifact_records[rec_a.artifact_uri].text
    assert "9555" in r5_world.artifact_records[rec_b.artifact_uri].text

    case_a = {"relevant": [{"artifact_uri": rec_a.artifact_uri, "grade": 2, "expected_text": "8443"}]}
    ev_b = RecallEvidence(
        memory_id=rec_b.artifact_id,
        source_id="artifact-chat",
        heading="Workspace B Chat",
        text=rec_b.text,
        evidence_class="raw",
        artifact_uri=rec_b.artifact_uri,
        author_name=rec_b.author_name or "",
        occurred_at=rec_b.occurred_at,
        parent_artifact_uri=rec_b.parent_artifact_uri,
    )
    resp_b = RecallResponse(
        intent="search",
        query="staging port",
        evidence=[ev_b],
        citations=[RecallCitation(memory_id=rec_b.artifact_id, path=rec_b.artifact_uri, title="B")],
    )
    assert E.grade_ranking(case_a, E.production_items(r5_world, resp_b), r5_world)["rr"] == 0.0

    case_b = {"relevant": [{"artifact_uri": rec_b.artifact_uri, "grade": 2, "expected_text": "9555"}]}
    assert E.grade_ranking(case_b, E.production_items(r5_world, resp_b), r5_world)["rr"] == 1.0


def test_cx3_7_raw_scope_and_needs_review_not_flagged_as_leaks(r5_world: E.EvalWorld) -> None:
    rec_a = _find_rec(r5_world, "shared-msg-1", "workspace-a")
    rec_b = _find_rec(r5_world, "shared-msg-1", "workspace-b")

    # Raw-scoped case: workspace-a raw item is NOT a leak; workspace-b raw item IS a leak; Markdown IS a leak.
    raw_case = {"scope": {"source_label": "chat", "source_instance": "workspace-a"}}
    item_a = E.RankedItem(
        key=f"art:{rec_a.artifact_uri}",
        memory_id=rec_a.artifact_id,
        heading="Ops Chat",
        text=rec_a.text,
        path=rec_a.artifact_uri,
        artifact_ids=(rec_a.external_id,),
        artifact_uri=rec_a.artifact_uri,
    )
    item_b = E.RankedItem(
        key=f"art:{rec_b.artifact_uri}",
        memory_id=rec_b.artifact_id,
        heading="Workspace B Chat",
        text=rec_b.text,
        path=rec_b.artifact_uri,
        artifact_ids=(rec_b.external_id,),
        artifact_uri=rec_b.artifact_uri,
    )
    md_item = E.RankedItem(
        key="id:alpha-guide#",
        memory_id="alpha-guide",
        heading="",
        text="Alpha text",
    )
    assert E.scope_leaks_for_case(r5_world, raw_case, [item_a]) == []
    assert E.scope_leaks_for_case(r5_world, raw_case, [item_a, item_b, md_item]) == [
        "alpha-guide",
        "shared-msg-1",
    ]

    # Project-scoped case: needs-review note in project alpha is active-eligible (NOT a leak);
    # raw item in markdown-only scope IS a leak; beta note IS a leak.
    proj_case = {"scope": {"project": "alpha"}}
    review_item = E.RankedItem(
        key="id:alpha-review#",
        memory_id="alpha-review",
        heading="",
        text="Pending review notes for alpha deployment.",
    )
    beta_item = E.RankedItem(
        key="id:beta-guide#",
        memory_id="beta-guide",
        heading="",
        text="Beta uses port 9090.",
    )
    assert E.scope_leaks_for_case(r5_world, proj_case, [review_item]) == []
    assert E.scope_leaks_for_case(r5_world, proj_case, [review_item, beta_item, item_a]) == [
        "beta-guide",
        "shared-msg-1",
    ]


def test_cx3_7_single_excerpt_proving_two_targets_gets_full_recall(r5_world: E.EvalWorld) -> None:
    rec1 = _find_rec(r5_world, "shared-msg-1", "workspace-a")
    rec2 = _find_rec(r5_world, "ops-msg-2", "workspace-a")
    case = {
        "relevant": [
            {"artifact_uri": rec1.artifact_uri, "grade": 2, "expected_text": "8443"},
            {"artifact_uri": rec2.artifact_uri, "grade": 2, "expected_text": "03:15 UTC"},
        ]
    }
    resp = RecallResponse(
        intent="search",
        query="staging port and backup window",
        evidence=[
            RecallEvidence(
                memory_id=rec1.artifact_id,
                source_id="artifact-chat",
                heading="Ops Chat",
                text=(
                    f"2026-11-20T09:10:00Z Nora Lin: {rec1.text}\n"
                    f"2026-11-20T09:11:00Z Caleb Cho: {rec2.text}"
                ),
                evidence_class="raw",
                artifact_uri=rec1.artifact_uri,
                supporting_artifact_uris=[rec2.artifact_uri],
                author_name=rec1.author_name or "",
                occurred_at=rec1.occurred_at,
                parent_artifact_uri=rec1.parent_artifact_uri,
            )
        ],
        citations=[
            RecallCitation(memory_id=rec1.artifact_id, path=rec1.artifact_uri, title="Ops Chat")
        ],
    )
    graded = E.grade_ranking(case, E.production_items(r5_world, resp), r5_world)
    assert graded["rr"] == 1.0
    assert graded["recall_at_5"] == 1.0
    assert graded["all_targets"] is True


# ---------------------------------------------------------------------------
# 6. cx3 #6 active_first flags superseded note returned as active after current
# ---------------------------------------------------------------------------
def test_active_first_rejects_superseded_note_returned_as_active_even_after_current(
    r5_world: E.EvalWorld,
) -> None:
    case = {
        "id": "sup-1",
        "relevant": [{"id": "alpha-guide", "grade": 2, "heading": "Decision", "expected_text": "8443"}],
        "superseded": ["alpha-old"],
    }
    current = E.RankedItem(
        key="id:alpha-guide#decision",
        memory_id="alpha-guide",
        heading="Decision",
        text="## Decision\nDecision for staging port: Use 8443 now. Do not use 7443.",
        slice_status="active",
    )
    old_as_active = E.RankedItem(
        key="id:alpha-old#",
        memory_id="alpha-old",
        heading="",
        text="Old port was 7443.",
        slice_status="active",
    )
    old_as_superseded = E.RankedItem(
        key="id:alpha-old#",
        memory_id="alpha-old",
        heading="",
        text="Old port was 7443.",
        slice_status="superseded",
    )
    assert E._system_case(r5_world, case, [current, old_as_active])["active_first"] is False
    assert E._system_case(r5_world, case, [current, old_as_superseded])["active_first"] is True
    assert E._system_case(r5_world, case, [current])["active_first"] is True


# ---------------------------------------------------------------------------
# 7. cx3 #11 multi-target moved from rank 4 to rank 9 fails all_targets
# ---------------------------------------------------------------------------
def test_cx3_11_multi_target_at_rank_9_fails_all_targets() -> None:
    case = {"relevant": [{"id": "t1", "grade": 2}, {"id": "t2", "grade": 2}]}

    def _mk(mid: str) -> E.RankedItem:
        return E.RankedItem(key=f"id:{mid}#", memory_id=mid, heading="", text="valid answer body text")

    in_top5 = [_mk("t1"), _mk("n1"), _mk("n2"), _mk("t2"), _mk("n3")]
    at_rank9 = [_mk("t1")] + [_mk(f"n{i}") for i in range(7)] + [_mk("t2")]

    g_top5 = E.grade_ranking(case, in_top5)
    g_rank9 = E.grade_ranking(case, at_rank9)
    assert g_top5["all_targets"] is True
    assert g_rank9["all_targets"] is False
    assert g_rank9["all_targets_at_10"] is True


def test_strict_execution_rejects_partial_without_allow_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "v"
    vault.mkdir()
    (vault / "Note.md").write_text(
        "---\nmemory_id: n1\ntitle: Note\nstatus: active\n---\n\n# Note\n\nFact 1234.\n",
        encoding="utf-8",
    )
    cases = tmp_path / "cases.json"
    cases.write_text(
        '{"cases": [{"id": "c1", "split": "dev", "query": "Fact 1234", '
        '"relevant": [{"id": "n1", "grade": 2}]}]}',
        encoding="utf-8",
    )

    def _partial_recall(self, query: str, **kwargs: Any) -> RecallResponse:
        resp = RecallResponse(intent="search", query=query)
        resp._execution_state = RecallExecutionState(
            execution="partial", reason_codes=["semantic_unavailable"]
        )
        return resp

    monkeypatch.setattr(MemoryService, "recall", _partial_recall)
    with pytest.raises(RuntimeError, match="partial"):
        E.run_evaluation(cases_path=cases, vault=vault, embedding_provider="hashed")


# ---------------------------------------------------------------------------
# 8. cx3 #12 & #13: NaN tolerance, inconclusive NI, clustered bootstrap, category regression
# ---------------------------------------------------------------------------
def _make_report(
    prod_dev: float = 0.85,
    bm25_dev: float = 0.70,
    prod_holdout: float = 0.80,
    bm25_holdout: float = 0.80,
    n_holdout: int = 165,
    reranker: str = "gte",
    categories: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _grp(mrr: float, n: int = 100) -> dict[str, Any]:
        return {
            "answerable": n,
            "mrr_at_10": mrr,
            "rank_1_rate": mrr,
            "recall_at_5": mrr,
            "ndcg_at_10": mrr,
            "all_targets_rate": 0.9,
            "active_first_rate": 1.0,
            "restricted_leaks": 0,
            "scope_leaks": 0,
        }

    return {
        "embedding_provider": "hashed",
        "reranker": reranker,
        "contract_sha256": "abc",
        "systems": {
            "production": {
                "dev": _grp(prod_dev),
                "holdout": _grp(prod_holdout, n_holdout),
                "all": _grp(prod_dev),
                "categories": categories or {},
            },
            "bm25": {
                "dev": _grp(bm25_dev),
                "holdout": _grp(bm25_holdout, n_holdout),
                "all": _grp(bm25_dev),
                "categories": {},
            },
        },
    }


def test_cx3_12_nan_and_negative_tolerance_rejected() -> None:
    report = _make_report(reranker="none")
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01):
        with pytest.raises(ValueError):
            E.evaluate_gate(report, None, tolerance=bad)
        with pytest.raises(ValueError):
            E.compare_candidate_against_previous(report, report, tolerance=bad)


def test_cx3_13_inconclusive_non_inferiority_does_not_pass() -> None:
    # 165-pair synthetic case: CI [-0.0727, +0.0727] straddles margin -0.010.
    report = _make_report(prod_holdout=0.80, bm25_holdout=0.80, n_holdout=165, reranker="gte")
    report["statistics"] = {
        "bootstrap": {
            "resamples": 10_000,
            "seed": 42,
            "splits": {
                "holdout": {
                    "n": 165,
                    "mrr_at_10": {"delta": 0.0, "ci_low": -0.0727, "ci_high": 0.0727},
                    "ndcg_at_10": {"delta": 0.0, "ci_low": -0.05, "ci_high": 0.05},
                }
            },
        }
    }
    gate = E.evaluate_gate(report, None)
    assert gate["passed"] is False
    assert gate["status"] == "inconclusive"
    assert gate["statistics"]["non_inferiority_verdict"]["mrr_at_10"] == "inconclusive"

    # Positive control: CI lower bound >= -margin passes non-inferiority.
    passing = copy.deepcopy(report)
    passing["statistics"]["bootstrap"]["splits"]["holdout"]["mrr_at_10"] = {
        "delta": 0.03,
        "ci_low": -0.005,
        "ci_high": 0.065,
    }
    passing["statistics"]["bootstrap"]["splits"]["holdout"]["ndcg_at_10"] = {
        "delta": 0.02,
        "ci_low": -0.004,
        "ci_high": 0.044,
    }
    pass_gate = E.evaluate_gate(passing, None)
    assert pass_gate["passed"] is True
    assert pass_gate["status"] == "passed"


def test_clustered_bootstrap_widens_ci_when_questions_share_topics() -> None:
    # 40 rows across 4 topic groups (10 repeated questions per group) with group-level diffs
    diffs = [+0.4] * 10 + [-0.2] * 10 + [+0.3] * 10 + [-0.1] * 10
    grouped_rows = [
        {
            "id": f"c-{i}",
            "split": "holdout",
            "kind": "answerable",
            "group": f"topic-{i // 10}",
            "production": {"rr": 0.5 + d, "recall_at_5": 0.5, "ndcg_at_10": 0.5},
            "bm25": {"rr": 0.5, "recall_at_5": 0.5, "ndcg_at_10": 0.5},
        }
        for i, d in enumerate(diffs)
    ]
    ungrouped_rows = [{k: v for k, v in r.items() if k != "group"} for r in grouped_rows]
    ci_grouped = E.paired_bootstrap(grouped_rows, resamples=2000)["splits"]["holdout"]
    ci_ungrouped = E.paired_bootstrap(ungrouped_rows, resamples=2000)["splits"]["holdout"]
    assert ci_grouped["n_groups"] == 4
    width_grouped = ci_grouped["mrr_at_10"]["ci_high"] - ci_grouped["mrr_at_10"]["ci_low"]
    width_ungrouped = ci_ungrouped["mrr_at_10"]["ci_high"] - ci_ungrouped["mrr_at_10"]["ci_low"]
    assert width_grouped > width_ungrouped


def test_category_regression_catches_bot_exact_id_drop_and_candidate_comparison() -> None:
    cats_ok = {"bot_exact_id": {"all": {"mrr_at_10": 1.0, "recall_at_5": 1.0}}}
    cats_drop = {"bot_exact_id": {"all": {"mrr_at_10": 0.5, "recall_at_5": 0.5}}}
    prev = _make_report(reranker="none", categories=cats_ok)
    cand_bad_cat = _make_report(reranker="none", categories=cats_drop)
    baseline = {
        "contract_sha256": "abc",
        "reranker": "none",
        "providers": {
            "hashed": {
                "headline": E.headline(prev),
                "categories": {"bot_exact_id": {"mrr_at_10": 1.0, "recall_at_5": 1.0}},
            }
        },
    }
    assert E.evaluate_gate(prev, baseline, require_baseline=True)["passed"] is True
    gate = E.evaluate_gate(cand_bad_cat, baseline, require_baseline=True)
    assert gate["passed"] is False
    assert any("category bot_exact_id" in f for f in gate["failures"])

    # Separate candidate vs previous report helper
    cand_worse = _make_report(prod_dev=0.70, reranker="none")
    cmp_ok = E.compare_candidate_against_previous(prev, prev)
    assert cmp_ok["passed"] is True and math.isclose(cmp_ok["deltas"]["dev.mrr_at_10"], 0.0)
    cmp_bad = E.compare_candidate_against_previous(cand_worse, prev, tolerance=0.02)
    assert cmp_bad["passed"] is False
    assert any("dev.mrr_at_10" in f for f in cmp_bad["failures"])


def test_adversarial_review_evidence_and_gate_fixes() -> None:
    from ai_memory_mcp.evidence_check import (
        RawArtifactRecord,
        contains_whole_value,
        has_affirmative_value,
        score_stress_response,
        verify_raw_provenance,
    )
    from ai_memory_mcp.models import RecallEvidence, RecallResponse
    from ai_memory_mcp.rerank import document_text
    from ai_memory_mcp.retrieval import SearchHit

    # 1. Whole-value boundary matching (dotted decimals, URLs, prefix rejection) and
    #    former negation false-negatives pass without heuristic negation word lists.
    assert has_affirmative_value("Never exceed 80 percent", "80 percent") is True
    assert has_affirmative_value("Do not forget: the port is 8443", "8443") is True
    assert has_affirmative_value("Not 7443 but 8443", "8443") is True
    assert has_affirmative_value("If not configured, the default port is 7443.", "7443") is True
    assert has_affirmative_value("Sensor threshold is 28.0 C after the upgrade.", "28.0 C") is True
    assert has_affirmative_value("Sensor threshold is 128.0 C after the upgrade.", "28.0 C") is False
    assert contains_whole_value("Endpoint https://old.example/api is active.", "https://old.example/api") is True
    assert contains_whole_value("Endpoint https://old.example/api/v2 is active.", "https://old.example/api") is False
    assert contains_whole_value("Timeout is 74430 ms.", "7443") is False
    assert has_affirmative_value("Timeout is 74430 ms.", "7443") is False
    assert has_affirmative_value("# Port 8443\n", "8443") is False

    # 2. score_stress_response must reject uncited responses even when citations is empty.
    uncited_resp = RecallResponse(
        intent="search",
        query="port",
        citations=[],
        evidence=[
            RecallEvidence(
                memory_id="mem-1",
                source_id="primary",
                heading="Port",
                text="Service port is 7443.",
                evidence_class="distilled",
            )
        ],
    )
    stress_result = score_stress_response(
        uncited_resp, expected_memory_id="mem-1", expected_text="7443"
    )
    assert stress_result["in_top5"] is False and stress_result["rank"] is None

    # 3. verify_raw_provenance requires metadata when canonical record has it and handles timestamp prefix.
    rec = RawArtifactRecord(
        artifact_id="art-1",
        artifact_uri="artifact://message/art-1",
        entity="message",
        source="chat",
        source_instance="team",
        external_id="m-1",
        author_name="Nora",
        occurred_at="2026-08-12T09:15:00Z",
        parent_artifact_uri="artifact://conversation/c-1",
        text="Deployment window is 04:00 UTC.",
    )
    missing_meta = RecallEvidence(
        memory_id="art-1",
        source_id="artifacts",
        heading="Chat",
        text="Deployment window is 04:00 UTC.",
        evidence_class="raw",
        artifact_uri="artifact://message/art-1",
        author_name="",
        occurred_at="",
        parent_artifact_uri="",
    )
    rec_map = {rec.artifact_uri: rec}
    ok_missing, _ = verify_raw_provenance(missing_meta, rec_map)
    assert ok_missing is False

    ts_prefixed = RecallEvidence(
        memory_id="art-1",
        source_id="artifacts",
        heading="Chat",
        text="[2026-08-12T09:15:00Z] Nora: Deployment window is 04:00 UTC.",
        evidence_class="raw",
        artifact_uri="artifact://message/art-1",
        author_name="Nora",
        occurred_at="2026-08-12T09:15:00Z",
        parent_artifact_uri="artifact://conversation/c-1",
    )
    ok_ts, detail_ts = verify_raw_provenance(ts_prefixed, rec_map)
    assert ok_ts is True, detail_ts

    # 4. Non-finite baseline value must fail evaluate_gate instead of silently passing.
    prev = _make_report(reranker="none")
    nan_baseline = {
        "contract_sha256": "abc",
        "reranker": "none",
        "providers": {"hashed": {"headline": {**E.headline(prev), "dev.mrr_at_10": float("nan")}}},
    }
    nan_gate = E.evaluate_gate(prev, nan_baseline, require_baseline=True)
    assert nan_gate["passed"] is False
    assert any("non-finite" in f for f in nan_gate["failures"])

    # 5. Tokenizer returning no offsets for an over-budget body falls back to char window and records warning.
    class _NoOffsetTok:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            ids = list(range(len(text.split())))
            return {"input_ids": ids}

    long_body = ("filler " * 600) + "target token QUARTZ-99"
    hit = SearchHit(
        memory_id="m1",
        source_id="primary",
        title="Long",
        path="Notes/Long.md",
        heading="Body",
        text=long_body,
        score=1.0,
        evidence_class="distilled",
    )
    errs: list[str] = []
    doc = document_text(hit, query="QUARTZ-99", tokenizer=_NoOffsetTok(), max_tokens=100, errors=errs)
    assert "QUARTZ-99" in doc
    assert errs and "offset_mapping" in errs[0]


def test_eval_fixture_grade2_superseded_overlap_lint_passes() -> None:
    """Guard committed benchmarks/eval fixtures against grade-2 expected_text overlapping superseded content."""
    gen_path = E.eval_root("eval") / "generate_fixtures.py"
    spec = importlib.util.spec_from_file_location("eval_generate_fixtures", gen_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.lint_grade2_superseded_overlap() == []


def test_retrieval_eval_report_exposes_benchmark_and_grader_version(
    r5_world: E.EvalWorld, tmp_path: Path
) -> None:
    from ai_memory_mcp.evidence_check import GRADER_VERSION

    assert GRADER_VERSION == "2"
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        '{"cases": [{"id": "c1", "category": "exact_identifier", "split": "dev", '
        '"query": "staging port 8443", "relevant": [{"id": "alpha-guide", "grade": 2}]}]}',
        encoding="utf-8",
    )
    eval_report = E.run_evaluation(
        cases_path=cases_path,
        vault=r5_world.settings.memory_root,
        embedding_provider="hashed",
        contract_sha256="deadbeef",
        suite="eval",
    )
    assert eval_report["benchmark"] == "eval"
    assert eval_report["benchmark_version"] == f"deadbeef+g{GRADER_VERSION}"

    hard_report = E.run_evaluation(
        cases_path=cases_path,
        vault=r5_world.settings.memory_root,
        embedding_provider="hashed",
        contract_sha256="cafebabe",
        suite="hard",
    )
    assert hard_report["benchmark"] == "eval-hard"
    assert hard_report["benchmark_version"] == f"cafebabe+g{GRADER_VERSION}"

    private_report = E.run_evaluation(
        cases_path=cases_path,
        vault=r5_world.settings.memory_root,
        embedding_provider="hashed",
        mode="private",
    )
    assert private_report["benchmark"] == "eval"
    assert private_report["benchmark_version"] == f"private+g{GRADER_VERSION}"
