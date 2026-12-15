"""The note text cache and the slice eligibility of the answer gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp import retrieval as retrieval_module
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import ScopeFilter, SearchHit
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    return Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
    )


def _write(vault: Path, name: str, title: str, body: str) -> None:
    path = vault / "Notes" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            "---", "schema_version: 2", f"memory_id: mem-{name}", f"title: {title}",
            "type: memory", "record_type: note", "status: active",
            "created: 2026-01-01", "updated: 2026-01-02", "---", "",
            f"# {title}", "", body.strip(), "",
        ]),
        encoding="utf-8",
    )


def _hit(memory_id: str) -> SearchHit:
    return SearchHit(
        memory_id=memory_id, source_id="core", path=f"core/{memory_id}.md",
        title="", heading="", text="", score=0.5,
    )


def test_a_cache_read_keeps_the_loaded_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    words = ("amberline", "basaltine", "cobaltine", "dunewood")
    for word in words:
        _write(settings.memory_root, word, "Sample note", f"The marker {word[::-1]} is here.")
    service = MemoryService(settings)
    assert service.sync().ok
    engine = service.engine
    monkeypatch.setattr(retrieval_module, "NOTE_TEXT_CACHE_SIZE", 2)
    for _ in range(2):
        for word in words:
            # Every read returns the slice text of its note, also when the
            # cache is full.
            assert word[::-1] in engine._note_text(_hit(f"mem-{word}")).casefold()
            assert len(engine._note_text_cache) <= 2
    # A batch load larger than the limit keeps every note of the batch.
    engine._load_note_slices([f"mem-{word}" for word in words[:3]])
    for word in words[:3]:
        assert word[::-1] in engine._note_text(_hit(f"mem-{word}")).casefold()


SLICED_BODY = """
## Current Procedure
%% slice: id=mem-sliced#current kind=procedure status=active %%
Restart the relay with the standard drain step.

## Old Procedure
%% slice: id=mem-sliced#old kind=procedure status=superseded superseded_by=mem-sliced#current %%
Restart the relay with the zebracorn flag.
"""


@pytest.fixture
def sliced_service(tmp_path: Path) -> MemoryService:
    settings = _settings(tmp_path)
    _write(settings.memory_root, "sliced", "Relay restart", SLICED_BODY)
    _write(settings.memory_root, "other", "Cache policy", "The cache keeps entries for ten minutes.")
    service = MemoryService(settings)
    assert service.sync().ok
    return service


def test_the_answer_gate_reads_only_eligible_slices(sliced_service: MemoryService) -> None:
    engine = sliced_service.engine
    active = engine._note_text(_hit("mem-sliced"))
    assert "drain" in active
    assert "zebracorn" not in active
    # A recall of superseded content reads every slice.
    every = engine._note_text(_hit("mem-sliced"), active_slices_only=False)
    assert "zebracorn" in every


def test_idf_counts_only_eligible_slices(sliced_service: MemoryService) -> None:
    idf = sliced_service.engine._query_term_idf(["zebracorn", "drain"])
    # No active slice holds the word, so it cannot separate an answer.
    assert idf["zebracorn"] == 0.0
    assert idf["drain"] > 0.0


def test_a_superseded_slice_does_not_satisfy_the_identifier_rule(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write(
        settings.memory_root, "relay", "Relay restart",
        SLICED_BODY.replace("zebracorn flag", "flag of HAL-777"),
    )
    _write(settings.memory_root, "other", "Cache policy", "The cache keeps entries for ten minutes.")
    service = MemoryService(settings)
    assert service.sync().ok
    engine = service.engine
    text = engine._note_text(_hit("mem-relay"))
    assert "HAL-777" not in text
    union = engine.scoped_union(
        "relay restart HAL-777",
        [_hit("mem-relay"), _hit("mem-other")],
        scope=ScopeFilter(path_prefix="Notes"),
    )
    assert union is not None
    assert union["first_note_identifiers"] == 0
