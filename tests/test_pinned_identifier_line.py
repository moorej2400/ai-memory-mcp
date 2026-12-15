"""The identifier line of a pinned note follows the title and survives truncation."""

from __future__ import annotations

from datetime import datetime, timezone

from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.rerank import DOCUMENT_MAX_CHARACTERS, document_text, pinned_document_text
from ai_memory_mcp.rerank_mlx import qwen_document_text
from ai_memory_mcp.retrieval import RetrievalEngine

LONG_BODY = "The rollout notes describe each canary step in detail. " * 60


def _pinned(reasons: list[str]) -> SearchHit:
    return SearchHit(
        memory_id="mem-rollout", source_id="core", path="core/rollout.md",
        title="Rollout notes", heading="Canary steps", text=LONG_BODY, score=0.5,
        reasons=reasons,
    )


def test_the_identifier_line_comes_right_after_the_title() -> None:
    hit = _pinned(["exact identifier: HAL-7"])
    for to_text in (document_text, qwen_document_text):
        text = pinned_document_text(hit, to_text)
        lines = text.split("\n")
        assert lines[0].startswith("Rollout notes")
        assert lines[1] == "Identifiers: HAL-7"
        assert len(text) <= DOCUMENT_MAX_CHARACTERS


def test_the_reason_keeps_the_spelling_of_the_query() -> None:
    hit = SearchHit(
        memory_id="mem-rollout", source_id="core", path="core/rollout.md",
        title="Rollout notes", heading="", text="Canary steps.", score=0.5,
        ranks={"lexical": 1}, segment_id="chunk-1",
    )
    ranked = RetrievalEngine._rerank_hits(
        "who owns HAL-7?", [hit], 5, datetime(2026, 12, 1, tzinfo=timezone.utc),
        chunk_identifiers={"chunk-1": "hal-7"},
    )
    assert "exact identifier: HAL-7" in ranked[0].reasons
    assert pinned_document_text(ranked[0]).split("\n")[1] == "Identifiers: HAL-7"


def test_a_longer_identifier_in_the_text_does_not_hide_the_line() -> None:
    hit = SearchHit(
        memory_id="mem-rollout", source_id="core", path="core/rollout.md",
        title="Rollout notes", heading="", text="HAL-70 moved the canary.", score=0.5,
        reasons=["exact identifier: HAL-7"],
    )
    assert pinned_document_text(hit).split("\n")[1] == "Identifiers: HAL-7"
