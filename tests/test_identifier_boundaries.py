"""An identifier matches only as a whole identifier, never inside a longer one."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.retrieval import (
    RetrievalEngine,
    _raw_exact_reason,
)


def _raw(text: str) -> ArtifactSearchHit:
    return ArtifactSearchHit(
        artifact_id="art_1", artifact_uri="artifact://message/1", source="chat",
        source_instance="sample", entity="message", title="", text=text, score=1.0,
    )


@pytest.mark.parametrize(
    ("query", "text"),
    (
        ("EX-12 status", "Rollout notes for EX-123."),
        ("what did PR #42 change", "PR #420 changed the retry budget."),
        ("who owns src/a.py", "The owner of x/src/a.py is the platform team."),
        ("EX-12 status", "Set EX-12_debug before the run."),
        ("EX-12 status", "Rollout notes for EX-12-3 and EX-12.5."),
        ("what did PR #42 change", "PR #42beta changed the retry budget."),
        ("what did PR #42 change", "pull request 42_old changed the budget."),
        ("ERR_SYNC status", "The client shows ERR_SYNC_LOST."),
    ),
)
def test_a_longer_identifier_does_not_hold_a_shorter_one(query: str, text: str) -> None:
    assert _raw_exact_reason(query, _raw(text)) is None


@pytest.mark.parametrize(
    ("query", "text"),
    (
        ("EX-12 status", "Rollout notes for EX-12."),
        ("EX-12 status", "Tracked in tracker/browse/EX-12 since May."),
        ("who owns src/a.py", "The owner of src/a.py is the platform team."),
        ("who owns src/a.py", "The owner of ./src/a.py is the platform team."),
        ("EX-12 status", "Closed (EX-12). Then EX-13."),
        ("what did PR #42 change", "See PR#42, merged."),
    ),
)
def test_the_same_identifier_still_matches(query: str, text: str) -> None:
    assert _raw_exact_reason(query, _raw(text)) == "exact identifier"


def _hit(memory_id: str, text: str, title: str = "") -> SearchHit:
    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=f"core/{memory_id}.md",
        title=title or memory_id,
        heading="",
        text=text,
        score=0.5,
        ranks={"lexical": 1},
    )


def test_rerank_bonus_needs_the_whole_identifier() -> None:
    hits = [_hit("longer", "Rollout notes for EX-123."), _hit("exact", "Rollout notes for EX-12.")]
    ranked = RetrievalEngine._rerank_hits(
        "EX-12", hits, 5, datetime(2026, 12, 1, tzinfo=timezone.utc)
    )
    reasons = {hit.memory_id: hit.reasons for hit in ranked}
    assert any(reason.startswith("exact identifier") for reason in reasons["exact"])
    # The query text is also a substring of the longer one. That is not an
    # exact phrase match.
    assert not any(reason.startswith("exact") for reason in reasons["longer"])


@pytest.mark.parametrize(
    ("query", "longer", "same"),
    (
        ("EX-12", "Set EX-12_debug now.", "Set EX-12 now."),
        ('"v2.3"', "Ship v2.3_beta now.", "Ship v2.3 now."),
        ("PR #42", "Merge PR #42beta now.", "Merge PR #42 now."),
    ),
)
def test_a_longer_identifier_gives_no_exact_reason(query: str, longer: str, same: str) -> None:
    ranked = RetrievalEngine._rerank_hits(
        query, [_hit("longer", longer), _hit("same", same)], 5,
        datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    reasons = {hit.memory_id: hit.reasons for hit in ranked}
    assert not any(reason.startswith("exact") for reason in reasons["longer"])
    assert any(reason.startswith("exact") for reason in reasons["same"])


def test_the_index_extracts_whole_identifiers_only() -> None:
    from ai_memory_mcp.text import query_identifiers

    assert query_identifiers("EX-12-3, EX-12.5, EX-12_debug, PR #42beta") == []
    assert query_identifiers("EX-12, (EX-13). PR #42") == ["EX-12", "EX-13", "PR #42"]
    assert query_identifiers("tracker/browse/EX-12") == ["tracker/browse/EX-12"]


def test_raw_reason_needs_the_whole_identifier() -> None:
    def raw(text: str) -> ArtifactSearchHit:
        return ArtifactSearchHit(
            artifact_id="a1", artifact_uri="artifact://message/a1", source="chat",
            source_instance="sample", external_id="sample:1", entity="message",
            title="", text=text, score=1.0, evidence_class="raw",
        )

    assert _raw_exact_reason("EX-12", raw("deploying EX-123 now")) is None
    assert _raw_exact_reason("EX-12", raw("deploying EX-12 now")) == "exact identifier"
    assert _raw_exact_reason("src/a.py", raw("see x/src/a.py")) is None
    assert _raw_exact_reason("EX-12", raw("set EX-12_debug now")) is None
    assert _raw_exact_reason("PR #42", raw("merge PR #42beta now")) is None
    assert _raw_exact_reason('"PR #42"', raw("merge PR #42beta now")) is None
    assert _raw_exact_reason('"v2.3"', raw("ship v2.3_beta now")) is None
    assert _raw_exact_reason("PR #42", raw("merge PR #42 now")) == "exact identifier"
    assert _raw_exact_reason('"v2.3"', raw("ship v2.3 now")) == "exact phrase"
    # Inside quotes, the complete phrase must match.
    assert _raw_exact_reason('"PR 42 merged"', raw("PR 42 was rejected")) is None
    assert _raw_exact_reason('"PR 42"', raw("PR42 is a sensor code.")) is None
    assert _raw_exact_reason('"PR 42 was rejected"', raw("PR 42 was rejected")) == "exact phrase"
    # An identifier counts only when each quoted phrase matches.
    assert _raw_exact_reason('PR 42 "merged successfully"', raw("PR 42 was rejected")) is None
    assert _raw_exact_reason('PR 42 "was rejected"', raw("PR 42 was rejected")) == "exact identifier"


@pytest.mark.parametrize(
    ("query", "exact"),
    (
        ('"PR 42 merged"', False), ('"PR 42 was rejected"', True), ('"PR 42"', True),
        ('PR 42 "merged successfully"', False), ('PR 42 "was rejected"', True),
        # Two declared identifiers are not one phrase.
        ('"PR 42 rollback"', False), ('"rollback"', True),
        ('"EX-12 moved"', False), ('"EX-12"', True), ("EX-12", True),
    ),
)
def test_a_quoted_identifier_matches_only_as_a_phrase_in_a_note(query: str, exact: bool) -> None:
    hit = _hit("note", "PR 42 was rejected.")
    hit.segment_id = "note:0"
    # The frontmatter declares EX-12. The note text does not show it.
    ranked = RetrievalEngine._rerank_hits(
        query, [hit], 5, datetime(2026, 12, 1, tzinfo=timezone.utc),
        chunk_identifiers={"note:0": "EX-12\nPR 42\nrollback"},
    )
    assert any(reason.startswith("exact") for reason in ranked[0].reasons) is exact


@pytest.mark.parametrize(
    ("query", "longer", "same"),
    (
        ('"PR 42"', "PR 420 is ready.", "PR 42 is ready."),
        ('"PR 42"', "merged PR 42beta", "merged PR 42."),
        ('"release v2.3"', "release v2.30; cancel v2.3", "release v2.3; cancel v2.30"),
        ('"v2.3 release"', "cancel v2.3, the dev2.3 release", "the v2.3 release"),
        ('"see src/a.py"', "see src/a.py/b and src/a.py", "see src/a.py."),
    ),
)
def test_a_phrase_matches_only_at_identifier_boundaries(
    query: str, longer: str, same: str
) -> None:
    ranked = RetrievalEngine._rerank_hits(
        query, [_hit("longer", longer), _hit("same", same)], 5,
        datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    reasons = {hit.memory_id: hit.reasons for hit in ranked}
    assert "exact phrase" not in reasons["longer"]
    assert "exact phrase" in reasons["same"]
    phrase = query.strip('"')
    hits = [
        ArtifactSearchHit(
            artifact_id="art_1", artifact_uri="artifact://message/1", source="chat",
            source_instance="sample", external_id="sample:1", entity="message", title="",
            text=text, score=1.0,
        )
        for text in (longer, same)
    ]
    # The text of the path example also holds the whole path on its own.
    if "/" not in phrase:
        assert _raw_exact_reason(f'"{phrase}"', hits[0]) is None
    assert _raw_exact_reason(f'"{phrase}"', hits[1]) is not None


def test_a_plain_phrase_requires_whole_word_boundaries() -> None:
    from ai_memory_mcp.text import phrase_in

    assert not phrase_in("retry budget", "the retry budgets")
    assert phrase_in("retry budget", "the retry budget is fixed")
    assert not phrase_in("port", "how to export csv")
    assert phrase_in("src/a.py", "open ./src/a.py now")
    assert not phrase_in("src/a.py", "open x/src/a.py now")
