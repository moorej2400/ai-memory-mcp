from __future__ import annotations

import sqlite3
from pathlib import Path

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import load_current_generation, manifest_component_path
from ai_memory_mcp.index import SCHEMA_VERSION
from ai_memory_mcp.service import MemoryService

FRONTMATTER_ONLY_ID = "SAMPLE-2041"
RELATED_ONLY_ID = "SAMPLE-3307"
DECLARED_ONLY_ID = "SAMPLE-4512"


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
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )


def _write_note(vault: Path, relative_path: str, frontmatter: list[str], body: str) -> None:
    path = vault / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(["---", *frontmatter, "---", "", body.strip(), ""]),
        encoding="utf-8",
    )


def _write_corpus(settings: Settings) -> None:
    _write_note(
        settings.memory_root,
        "Notes/Ledger Migration.md",
        [
            "schema_version: 2",
            "memory_id: mem-ledger-migration",
            "title: Ledger Migration",
            "type: memory",
            "record_type: note",
            "domain: work",
            "status: active",
            "scope_kind: ticket",
            f"scope_id: {FRONTMATTER_ONLY_ID}",
            "related:",
            f"  - {RELATED_ONLY_ID}",
            "identifiers:",
            f"  - {DECLARED_ONLY_ID}",
            "updated: 2026-01-02",
        ],
        "# Ledger Migration\n\n"
        "## Plan\n\n"
        "Move the ledger tables to the new storage cluster in two phases.\n\n"
        "## Rollback\n\n"
        "Restore the previous snapshot when the row counts do not match.\n",
    )
    _write_note(
        settings.memory_root,
        "Notes/Unrelated.md",
        [
            "schema_version: 2",
            "memory_id: mem-unrelated",
            "title: Unrelated Note",
            "type: memory",
            "record_type: note",
            "domain: work",
            "status: active",
            "updated: 2026-01-02",
        ],
        "# Unrelated Note\n\nThe garden needs water on Tuesday mornings.\n",
    )


def _synced_service(tmp_path: Path) -> MemoryService:
    settings = _settings(tmp_path)
    _write_corpus(settings)
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    assert service.sync().ok
    return service


def test_frontmatter_scope_id_is_found_by_exact_lookup(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)

    response = service.recall(FRONTMATTER_ONLY_ID)

    assert response.status == "answered"
    assert response.evidence
    assert response.evidence[0].memory_id == "mem-ledger-migration"


def test_frontmatter_related_and_declared_identifiers_are_found(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)

    for identifier in (RELATED_ONLY_ID, DECLARED_ONLY_ID):
        response = MemoryService(service.settings).recall(identifier)
        assert response.status == "answered", identifier
        assert response.evidence[0].memory_id == "mem-ledger-migration"


def _downgrade_to_previous_schema(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        for column in (
            "slice_id",
            "slice_kind",
            "slice_status",
            "slice_sha256",
            "line_start",
            "line_end",
        ):
            connection.execute(f"ALTER TABLE chunks DROP COLUMN {column}")
        connection.execute(
            "UPDATE metadata SET value = '11' WHERE key = 'schema_version'"
        )


def test_recall_on_previous_schema_generation_reports_upgrade(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)
    generation = load_current_generation(service.settings)
    assert generation is not None
    markdown_path = manifest_component_path(
        service.settings, generation, "markdown_snapshot"
    )
    assert markdown_path is not None
    _downgrade_to_previous_schema(markdown_path)
    assert SCHEMA_VERSION != 11

    # A fresh service models the first recall after a package upgrade.
    response = MemoryService(service.settings).recall("ledger storage cluster")

    assert "index_upgrade_required" in response._execution_state.reason_codes
    assert any("memory_sync" in warning for warning in response.warnings)
    assert not any("no such column" in warning for warning in response.warnings)


def test_sync_after_upgrade_restores_markdown_recall(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)
    generation = load_current_generation(service.settings)
    assert generation is not None
    markdown_path = manifest_component_path(
        service.settings, generation, "markdown_snapshot"
    )
    assert markdown_path is not None
    _downgrade_to_previous_schema(markdown_path)

    upgraded = MemoryService(service.settings)
    assert upgraded.sync().ok
    response = upgraded.recall(FRONTMATTER_ONLY_ID)

    assert "index_upgrade_required" not in response._execution_state.reason_codes
    assert response.status == "answered"


def test_frontmatter_identifiers_stay_in_the_lexical_index(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)
    generation = load_current_generation(service.settings)
    assert generation is not None
    markdown_path = manifest_component_path(
        service.settings, generation, "markdown_snapshot"
    )
    assert markdown_path is not None

    with sqlite3.connect(markdown_path) as connection:
        chunk_count = connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id = 'mem-ledger-migration'"
        ).fetchone()[0]
        for identifier in (FRONTMATTER_ONLY_ID, RELATED_ONLY_ID, DECLARED_ONLY_ID):
            rows = connection.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ?",
                (f'identifiers : "{identifier}"',),
            ).fetchall()
            matched = {row[0] for row in rows}
            assert matched, identifier
            assert all(
                chunk_id.startswith("mem-ledger-migration:") for chunk_id in matched
            )
            # Frontmatter describes the whole note, so each chunk keeps the value.
            assert len(matched) == chunk_count


def test_frontmatter_identifier_with_extra_terms_reaches_lexical_ranking(
    tmp_path: Path,
) -> None:
    service = _synced_service(tmp_path)

    response = service.recall(f"{FRONTMATTER_ONLY_ID} status")

    ledger = [
        item for item in response.evidence if item.memory_id == "mem-ledger-migration"
    ]
    assert ledger
    assert any("lexical" in reason for item in ledger for reason in item.reasons)


def test_status_marks_previous_schema_generation_as_stale(tmp_path: Path) -> None:
    service = _synced_service(tmp_path)
    generation = load_current_generation(service.settings)
    assert generation is not None
    markdown_path = manifest_component_path(
        service.settings, generation, "markdown_snapshot"
    )
    assert markdown_path is not None
    _downgrade_to_previous_schema(markdown_path)

    status = MemoryService(service.settings).status()

    assert str(status.index.schema_version) == "11"
    assert status.index.stale is True
