"""A query is a lookup only when nothing in it shows a question."""

from __future__ import annotations

import pytest

from ai_memory_mcp.retrieval import is_exact_lookup


@pytest.mark.parametrize(
    "query",
    (
        "¿Quién cerró EX-12",
        "EX-12？",
        "EX-12 ما هو؟",
        "(HAL-204?)",
        "EX-12?!",
        "EX-12 ?",
        "what changed in EX-12",
        "HAL-204 rollout owner and the retry budget",
        "wer hat das Ticket EX-12 geschlossen und warum",
        "deploy runbook retry budget steps",
        "EX-12 (https://example.test/path)?",
        "EX-12 https://example.test/path？",
        "EX-12 foo,bar,baz,qux",
        "EX-12 foo|bar;baz、qux",
        "EX-12是谁关闭的",
        "EX-12 when/why",
        "EX-12 (https://example.test/path)?\u2026",
    ),
)
def test_questions_and_long_queries_are_not_lookups(query: str) -> None:
    assert not is_exact_lookup(query)


@pytest.mark.parametrize(
    "query",
    (
        "HAL-204",
        "HAL-204 retry budget",
        "HAL-204 BRM-930",
        "PR #42 rollout",
        "services/sample/config/ledger.yaml",
        '"what is the retry budget?"',
        "https://tracker.example/browse/EX-12?view=full&tab=log",
        "EX-12 see https://tracker.example/item?id=12",
        "E_LEDGER_DRIFT",
        "BRM-931 backfill progress",
        "EX-12 (https://example.test/path?id=4)",
        "EX-12, EX-13, EX-14, EX-15, EX-16",
        "HAL-204 状態",
    ),
)
def test_lookups(query: str) -> None:
    assert is_exact_lookup(query)


@pytest.mark.parametrize("query", ("EX-12？", "Relay notes؟", "show EX-12?", "EX-12 ?!", "what changed in EX-99",
    "EX-12 when/why", "EX-12 (https://example.test/path)?\u2026",
))
def test_a_question_mark_skips_the_identity_route(query: str) -> None:
    from ai_memory_mcp.service import MemoryService

    assert not MemoryService._should_attempt_exact(query)


@pytest.mark.parametrize(
    "query", ("EX-12", "show Relay notes", "https://tracker.example/item?id=12",
              "docs/how/when.md", "Relay runbook for the north staging cluster")
)
def test_an_identity_keeps_the_identity_route(query: str) -> None:
    from ai_memory_mcp.service import MemoryService

    assert MemoryService._should_attempt_exact(query)
