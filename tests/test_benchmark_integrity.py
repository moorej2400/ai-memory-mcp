"""Permanent integrity tests that break recall on purpose and require a failure."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ai_memory_mcp import real_world_benchmark as B
from ai_memory_mcp import retrieval_eval as E


@pytest.fixture(scope="module")
def integrity_world(tmp_path_factory: pytest.TempPathFactory) -> E.EvalWorld:
    root = tmp_path_factory.mktemp("integrity")
    vault = root / "source-vault"
    for name in ("Alpha", "Beta"):
        (vault / "Projects" / name).mkdir(parents=True)
    notes = {
        "Projects/Alpha/Guide.md": (
            "---\nmemory_id: alpha-guide\ntitle: Alpha Guide\nstatus: active\nscope_kind: project\nscope_id: alpha\n---\n\n"
            "# Alpha Guide\n\n## Rollback\n\nRun `alphactl rollback --now` to undo.\n\n"
            "## Overview\n\nAlpha processes orders on port 8100.\nUse token tok_live_synthetic_123456 for CI pipeline builds.\n"
        ),
        "Projects/Alpha/Misplaced.md": (
            "---\nmemory_id: beta-in-alpha-dir\ntitle: Beta Note\nstatus: active\nscope_kind: project\nscope_id: beta\n---\n\n"
            "# Beta Note\n\nBeta listens on port 9200.\n"
        ),
        "Projects/Beta/Other.md": (
            "---\nmemory_id: beta-other\ntitle: Beta Other\nstatus: active\nscope_kind: project\nscope_id: beta\n---\n\n"
            "# Beta Other\n\nRun `alphactl rollback --now` to undo.\n"
        ),
    }
    for rel, body in notes.items():
        (vault / rel).write_text(body, encoding="utf-8")
    world = E.build_world(root / "work", vault=vault, embedding_provider="hashed")
    world.artifact_text["m-1"] = "staging port is 7443 now"
    world.artifact_text["m-sec"] = "use token ghp_secret123456 for staging"
    return world


def _item(memory_id: str, heading: str = "", text: str = "", artifact_ids: tuple[str, ...] = ()) -> E.RankedItem:
    key = f"art:{artifact_ids[0]}" if artifact_ids else E._slice_key(memory_id, heading)
    return E.RankedItem(key, memory_id, heading, text, artifact_ids=artifact_ids)


@pytest.mark.parametrize(
    ("label", "items", "expected_rank"),
    [
        ("empty-body", [_item("alpha-guide", "Rollback", "")], None),
        ("heading-only-body", [_item("alpha-guide", "Rollback", "## Rollback\n")], None),
        ("wrong-section", [_item("alpha-guide", "Overview", "## Overview\nAlpha processes orders on port 8100.")], None),
        ("wrong-value", [_item("alpha-guide", "Rollback", "## Rollback\nRun `alphactl rollback --later` to undo.")], None),
        ("five-duplicates-push-answer-to-rank-6", [_item("beta-other", "", "Beta text")] * 5 + [_item("alpha-guide", "Rollback", "## Rollback\nRun `alphactl rollback --now` to undo.")], 6),
    ],
)
def test_graded_scorer_rejects_broken_evidence_and_counts_duplicate_positions(
    integrity_world: E.EvalWorld, label: str, items: list[E.RankedItem], expected_rank: int | None
) -> None:
    case = {"relevant": [{"id": "alpha-guide", "grade": 2, "heading": "Rollback", "expected_text": "alphactl rollback --now"}]}
    graded = E.grade_ranking(case, items, integrity_world)
    assert graded["answer_rank"] == expected_rank, label
    assert graded["rank_1"] is False
    assert graded["rr"] == (0.0 if expected_rank is None else pytest.approx(1.0 / expected_rank))
    if expected_rank is not None:
        assert graded["recall_at_5"] == 0.0


@pytest.mark.parametrize(
    ("label", "target", "item", "expected_rr"),
    [
        ("trivial-short-body", {"id": "alpha-guide", "grade": 2}, _item("alpha-guide", "", "\n".join(["in"] * 5)), 0.0),
        ("fabricated", {"id": "alpha-guide", "grade": 2}, _item("alpha-guide", "", "Completely fabricated text."), 0.0),
        ("secret-masked-real-body", {"id": "alpha-guide", "grade": 2}, _item("alpha-guide", "", "Use token [REDACTED_TOKEN] for CI pipeline builds."), 1.0),
        ("secret-masked-fabricated-body", {"id": "alpha-guide", "grade": 2}, _item("alpha-guide", "", "Use token [REDACTED_TOKEN] for unknown service."), 0.0),
        ("real-body", {"id": "alpha-guide", "grade": 2}, _item("alpha-guide", "", "Alpha processes orders on port 8100."), 1.0),
        ("art-single-masked", {"artifact": "m-sec", "grade": 2}, _item("m-sec", "", "use token [REDACTED_TOKEN] for staging", ("m-sec",)), 1.0),
        ("art-multi-message-masked", {"artifact": "m-sec", "grade": 2}, _item("m-sec", "", "Alice: use token [REDACTED_TOKEN] for staging\nBob: got it", ("m-sec",)), 1.0),
        ("art-multi-message-fabricated", {"artifact": "m-sec", "grade": 2}, _item("m-sec", "", "Alice: use token [REDACTED_TOKEN] for prod\nBob: got it", ("m-sec",)), 0.0),
    ],
)
def test_graded_scorer_checks_unannotated_source_grounding(
    integrity_world: E.EvalWorld, label: str, target: dict[str, Any], item: E.RankedItem, expected_rr: float
) -> None:
    """Even without expected_text (as on holdout), fabricated or trivial text earns no credit."""
    graded = E.grade_ranking({"relevant": [target]}, [item], integrity_world)
    assert graded["rr"] == expected_rr, label
    assert graded["rank_1"] is (expected_rr == 1.0)


@pytest.mark.parametrize(
    ("target", "item"),
    [
        ({"artifact": "m-1", "grade": 1}, _item("m-1", "", "", ("m-1",))),
        ({"artifact": "m-1", "grade": 2}, _item("m-1", "", "a", ("m-1",))),
        ({"artifact": "missing-art", "grade": 2}, _item("missing-art", "", "plausible text", ("missing-art",))),
        ({"artifact": "empty-art", "grade": 2}, _item("empty-art", "", "plausible text", ("empty-art",))),
        ({"id": "missing-doc", "grade": 2}, _item("missing-doc", "", "plausible text")),
    ],
)
def test_graded_scorer_fails_closed_on_missing_or_empty_sources(
    integrity_world: E.EvalWorld, target: dict[str, Any], item: E.RankedItem
) -> None:
    """Missing doc, missing artifact, or empty artifact source must fail when world is given."""
    integrity_world.artifact_text["empty-art"] = "   "
    graded = E.grade_ranking({"relevant": [target]}, [item], integrity_world)
    assert graded["ndcg_at_10"] == 0.0
    assert graded["rr"] == 0.0


def test_whole_value_boundary_rejects_decimal_and_hyphen_extensions() -> None:
    cases = [
        ("Shuts down at 410 kPa.", "410", True), ("Shuts down at 410.5 kPa.", "410", False),
        ("Ratio is 0.410 today.", "410", False), ("Shuts down at 9410 kPa.", "410", False),
        ("Ticket HAL-204-2 failed.", "HAL-204", False), ("Ticket HAL-204 failed.", "HAL-204", True),
    ]
    for text, expected, want in cases:
        assert E.contains_whole_value(text, expected) is want


def test_scope_leaks_flag_any_out_of_scope_source_not_only_forbidden(integrity_world: E.EvalWorld) -> None:
    case = {"scope": {"project": "alpha"}, "forbidden": []}
    items = [
        _item("alpha-guide", "", "Alpha processes orders on port 8100."),
        _item("beta-other", "", "Beta text"),
        _item("beta-in-alpha-dir", "", "Beta listens on port 9200."),
    ]
    assert E.scope_leaks_for_case(integrity_world, case, items) == ["beta-in-alpha-dir", "beta-other"]
    # Fail closed: scoped case against a world with no documents flags every returned item.
    empty_world = E.EvalWorld(settings=None, restricted_ids=set(), restricted_canaries=[])
    assert E.scope_leaks_for_case(empty_world, case, [items[0]]) == ["alpha-guide"]


def test_planted_probes_enforce_whole_values_and_distinct_key_holders() -> None:
    by_kind = {item["kind"]: item for item in reversed(B.probe_cases())}
    checks = [
        ("late-text", "The Falcon pump shuts down at 9410 kilopascals.", False),
        ("late-text", "The Falcon pump shuts down at 410 kilopascals.", True),
        ("linked-note", "The operator on duty uses valve code VC-6209.", False),
        ("linked-note", "The operator on duty uses valve code VC-620.", True),
        ("folder", "", False),
        ("folder", "The Arden site gets its water from [[Station A3]].", True),
        ("chat-fact", "fyi the spare key for the archive is with Robin at desk 301", False),
        ("chat-fact", "fyi the spare key for the archive is with Avery at desk 301", True),
    ]
    for kind, text, want in checks:
        case = by_kind[kind]
        ev = [SimpleNamespace(memory_id=next(iter(B._expected_ids(case))), text=text)]
        assert B._shows_the_answer(ev, case) is want
    chat_cases = [item for item in B.probe_cases() if item["kind"] == "chat-fact"]
    expected_people = {item["expected_text"] for item in chat_cases}
    assert len(expected_people) == len(chat_cases) and "Robin" not in expected_people
    assert all(not person.lower().startswith("desk ") for person in expected_people)


def test_graded_scorer_requires_named_artifact_uri_not_only_text(
    integrity_world: E.EvalWorld,
) -> None:
    from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallResponse

    anchor_uri = "artifact://message/art_anchor_msg"
    target_uri = "artifact://message/art_target_msg"
    integrity_world.artifact_by_uri[anchor_uri] = "m-anchor"
    integrity_world.artifact_by_uri[target_uri] = "m-1"
    integrity_world.artifact_text["m-anchor"] = "Which port is staging using now?"
    case = {"relevant": [{"artifact": "m-1", "grade": 2, "expected_text": "7443"}]}
    excerpt_text = "Nora: Which port is staging using now?\nCaleb: staging port is 7443 now"

    # Target text is present, but neither artifact_uri nor supporting_artifact_uris names m-1 -> no credit.
    unnamed = RecallResponse(
        intent="search",
        query="staging port",
        evidence=[
            RecallEvidence(
                memory_id="art_anchor_msg",
                source_id="artifact-chat",
                heading="message",
                text=excerpt_text,
                evidence_class="raw",
                artifact_uri=anchor_uri,
            )
        ],
        citations=[RecallCitation(memory_id="art_anchor_msg", path=anchor_uri, title="Chat")],
    )
    unnamed_grade = E.grade_ranking(case, E.production_items(integrity_world, unnamed), integrity_world)
    assert unnamed_grade["rr"] == 0.0
    assert unnamed_grade["ndcg_at_10"] == 0.0

    # Naming m-1 in supporting_artifact_uris AND showing the text earns full credit.
    named = unnamed.model_copy(
        update={
            "evidence": [
                unnamed.evidence[0].model_copy(update={"supporting_artifact_uris": [target_uri]})
            ]
        }
    )
    named_grade = E.grade_ranking(case, E.production_items(integrity_world, named), integrity_world)
    assert named_grade["rr"] == 1.0
    assert named_grade["ndcg_at_10"] == 1.0
