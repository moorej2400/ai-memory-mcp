"""A failed or interrupted index upgrade keeps the published index in use."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import ai_memory_mcp.index as index_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.capture import upsert_memory
from ai_memory_mcp.config import Settings
from ai_memory_mcp.embedding import HashedProvider
from ai_memory_mcp.index import build_index, current_index_path
from ai_memory_mcp.service import MemoryService

NOTE = (
    "---\nschema_version: 2\nmemory_id: mem-{0}\ntitle: {0}\ntype: memory\nrecord_type: note\n"
    "domain: work\nstatus: active\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
    "provenance:\n  - source: test\n---\n\n# {0}\n\nNotes about {0}.\n"
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Return a vault with two notes and a published index of version 16."""
    vault = tmp_path / "vault"
    vault.mkdir()
    for name in ("alpha", "bravo"):
        (vault / f"{name}.md").write_text(NOTE.format(name), encoding="utf-8")
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects", artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    _set_metadata(current_index_path(settings), "schema_version", "16")
    return settings


def _set_metadata(path: Path | None, key: str, value: str) -> None:
    assert path is not None
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE metadata SET value = ? WHERE key = ?", (value, key))


@pytest.mark.parametrize("build", ("sync", "interrupted", "command"))
def test_a_failed_upgrade_keeps_the_duplicate_id_check(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, build: str
) -> None:
    published = current_index_path(settings, any_schema=True)
    real = index_module.parse_document

    def unreadable(path: Path, *args: object, **kwargs: object):
        if path.name == "bravo.md":
            raise OSError("transient read failure")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(index_module, "parse_document", unreadable)
        if build == "command":
            # The standalone index command publishes its own pointer.
            assert build_index(settings)["parse_errors"]
        elif build == "interrupted":
            # The process stops after the build wrote its incomplete snapshot.
            assert build_index(settings, publish_pointer=False)["parse_errors"]
        else:
            assert not MemoryService(settings).sync().ok
            assert list(settings.state_dir.glob("index-*.sqlite")) == [published]
    assert current_index_path(settings) is None
    assert current_index_path(settings, any_schema=True) == published
    with pytest.raises(ValueError, match="already exists at bravo.md"):
        upsert_memory(
            settings.memory_root, relative_path="copy.md", markdown=NOTE.format("bravo"),
            state_dir=settings.state_dir,
        )
    service = MemoryService(settings)
    assert "index_upgrade_required" in service.recall("alpha")._execution_state.reason_codes
    assert service.sync().ok
    assert {item.memory_id for item in service.recall("notes about bravo").evidence} >= {"mem-bravo"}


def test_an_upgrade_keeps_the_embedding_provider(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_metadata(current_index_path(settings, any_schema=True), "embedding_provider", "model2vec")
    requested: list[str] = []

    def resolve(name: str, **_: object) -> HashedProvider:
        requested.append(name)
        return HashedProvider(64)

    monkeypatch.setattr(index_module, "resolve_provider", resolve)
    object.__setattr__(settings, "embedding_provider", "auto")
    build_index(settings, publish_pointer=False)
    assert requested == ["model2vec"]
