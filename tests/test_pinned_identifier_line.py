"""The exact identifier reason of a note keeps the spelling of the query."""

from __future__ import annotations

from datetime import datetime, timezone

from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine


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
