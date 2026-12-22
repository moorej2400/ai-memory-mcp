"""The note text of the ranking rules holds only eligible slices."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        artifact_db=tmp_path / "state" / "artifacts.sqlite3",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
    )
    migrate_artifact_db(settings)
    return settings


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


def test_the_note_text_holds_only_eligible_slices(sliced_service: MemoryService) -> None:
    engine = sliced_service.engine
    active = engine._note_text(_hit("mem-sliced"), active_slices_only=True)
    assert "drain" in active
    assert "zebracorn" not in active
    # A recall of superseded content reads every slice.
    every = engine._note_text(_hit("mem-sliced"), active_slices_only=False)
    assert "zebracorn" in every
