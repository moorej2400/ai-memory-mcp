"""A wrong argument gives its own message, not a server failure."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import load_feedback_rollups
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, body in (
        ("pump", "Pump summary.\n\n## Overview\n\nAn overview section.\n\n## Speed\n\nSlow."),
        ("valve", "The valve opens left."),
    ):
        (vault / f"{name}.md").write_text(
            f"---\nmemory_id: mem-{name}\ntitle: {name}\nstatus: active\n---\n\n# {name}\n\n{body}\n",
            encoding="utf-8",
        )
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects", artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    return settings


def _call(settings: Settings, name: str, **arguments: object) -> object:
    manager = create_server(settings)._tool_manager
    return asyncio.run(manager.call_tool(name, arguments))


@pytest.mark.parametrize("version", ("1", "2"))
@pytest.mark.parametrize(
    ("arguments", "message"),
    (
        ({"query": "   "}, "query must not be empty"),
        ({"query": "pump", "domain": "work", "root_scope": "home"}, "the same domain"),
        ({"query": "pump", "domain": "work", "author_name": "Sam"}, "cannot be combined"),
        ({"query": "pump", "date_from": "2026-01-01T00:00:00"}, "timezone"),
    ),
)
def test_a_wrong_recall_argument_gives_its_own_message(
    settings: Settings, arguments: dict, message: str, version: str
) -> None:
    with pytest.raises(Exception, match=f"(?i){message}") as error:
        _call(settings, "memory_recall", response_version=version, **arguments)
    assert "worker failed" not in str(error.value)


def test_the_preface_id_opens_the_note(settings: Settings) -> None:
    note = _call(settings, "memory_read", identity="mem-pump", slice_id="mem-pump#_overview")
    assert "Pump summary." in note["content"]
    assert len(note["slices"]) == 2
    note = _call(settings, "memory_read", identity="mem-valve", slice_id="#_overview")
    assert note["slice_id"] == "mem-valve#_overview"
    # A section with the heading "Overview" keeps its own ID.
    note = _call(settings, "memory_read", identity="mem-pump", slice_id="mem-pump#overview")
    assert "An overview section." in note["content"] and "slices" not in note


def test_feedback_rejects_an_unknown_memory_id(settings: Settings) -> None:
    with pytest.raises(Exception, match="Memory note not found for memory_id='mem-missing'"):
        _call(settings, "memory_feedback", memory_id="mem-missing", signal="used")
    assert load_feedback_rollups(settings) == {}
    _call(settings, "memory_feedback", memory_id="mem-valve", signal="used")
    assert load_feedback_rollups(settings)


def test_a_moved_note_is_not_mistaken_for_the_note_at_its_old_path(settings: Settings) -> None:
    root = settings.memory_root
    text = (root / "valve.md").read_text(encoding="utf-8")
    (root / "valve.md").rename(root / "archive.md")
    (root / "valve.md").write_text(text.replace("mem-valve", "mem-other"), encoding="utf-8")
    assert _call(settings, "memory_read", identity="mem-valve")["relative_path"] == "archive.md"
    assert _call(settings, "memory_feedback", memory_id="mem-valve", signal="used")[
        "target_id"
    ] == "mem-valve"
    (root / "archive.md").unlink()
    for name, arguments in (
        ("memory_read", {"identity": "mem-valve"}),
        ("memory_feedback", {"memory_id": "mem-valve", "signal": "used"}),
    ):
        with pytest.raises(Exception, match="Memory note not found for memory_id='mem-valve'"):
            _call(settings, name, **arguments)
    assert {target for target, _ in load_feedback_rollups(settings)} == {"mem-valve"}
