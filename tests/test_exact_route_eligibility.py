"""The identity route answers only from eligible text of a note."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService


def _write(root: Path, name: str, body: str, extra: str = "") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.md").write_text(
        f"---\nmemory_id: mem-{name}\ntitle: {name.title()} notes\nstatus: active\n{extra}---\n\n"
        f"# {name.title()} notes\n\n{body}\n",
        encoding="utf-8",
    )


OLD = (
    "## Current\n\nThe relay drains before a restart. See HAL-100.\n\n"
    "## Earlier\n%% slice: id=mem-{name}#earlier kind=fact status={status} %%\n\n"
    "{old} set the earlier drain window.\n"
)


@pytest.fixture
def service(tmp_path: Path) -> MemoryService:
    vault = tmp_path / "vault"
    _write(vault, "relay", OLD.format(name="relay", status="superseded", old="HAL-777"))
    _write(vault, "pilot", OLD.format(name="pilot", status="archived", old="HAL-888"))
    _write(
        vault, "berth", OLD.format(name="berth", status="superseded", old="HAL-999"),
        extra="identifiers: [HAL-999, HAL-555]\n",
    )
    _write(vault, "crane", "The flag EX-12_debug and the branch EX-12-3 exist.")
    _write(
        vault, "flags", "The flag HAL-321_debug is enabled.", extra="identifiers: [HAL-321]\n"
    )
    _write(vault, "cache", "The cache keeps entries for ten minutes.")
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", audit_logging_enabled=False, log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3", artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    service = MemoryService(settings)
    assert service.sync().ok
    return service


@pytest.mark.parametrize("query", ("HAL-777", "show HAL-777", "HAL-888", "EX-12"))
def test_an_ineligible_identifier_does_not_use_the_exact_route(service: MemoryService, query: str) -> None:
    response = service.recall(query)
    assert response._diagnostics["route"] != "exact"


@pytest.mark.parametrize(
    ("query", "memory_id"),
    (
        ("HAL-100", "mem-relay"), ("HAL-555", "mem-berth"),
        # The frontmatter declares it for the whole note.
        ("HAL-999", "mem-berth"),
        ("mem-relay", "mem-relay"), ("Relay notes", "mem-relay"),
    ),
)
def test_an_eligible_identity_uses_the_exact_route(
    service: MemoryService, query: str, memory_id: str
) -> None:
    if query == "HAL-100":
        # Three notes hold this ticket ID in active text.
        memory_id = service.recall(query).evidence[0].memory_id
    response = service.recall(query)
    assert response._diagnostics["route"] == "exact"
    assert response.evidence[0].memory_id == memory_id


def test_an_earlier_index_is_rebuilt_and_gives_the_same_result(
    service: MemoryService,
) -> None:
    # An index of version 16 has no declared HAL-999 on the active section.
    # It must not match until the next synchronization rebuilds it.
    import sqlite3

    expected = {
        query: service.recall(query).model_dump(mode="json")
        for query in ("HAL-999", "HAL-777", "HAL-321", "EX-12")
    }
    with sqlite3.connect(service.engine.index.path) as connection:
        connection.execute("UPDATE metadata SET value = '16' WHERE key = 'schema_version'")
        connection.execute("UPDATE chunks SET identifiers = ''")
        connection.execute("DELETE FROM document_identity_aliases WHERE priority >= 4")
    upgraded = MemoryService(service.settings)
    before = upgraded.recall("HAL-999")
    assert "index_upgrade_required" in before._execution_state.reason_codes
    assert not before.evidence
    assert upgraded.sync().ok
    for query, response in expected.items():
        assert upgraded.recall(query).model_dump(mode="json") == response


def test_a_declared_identifier_finds_its_note(service: MemoryService) -> None:
    for query in ("HAL-321", "what is the HAL-321 flag"):
        response = service.recall(query)
        assert response.evidence[0].memory_id == "mem-flags"


def test_a_declared_identifier_with_a_space_is_one_identifier(service: MemoryService) -> None:
    path = service.settings.memory_root / "declared.md"
    path.write_text(
        '---\nmemory_id: mem-declared\ntitle: Other\nstatus: active\n'
        'identifiers: ["PR 42"]\n---\n\n# Other\n\nNo number here.\n', encoding="utf-8",
    )
    assert service.sync().ok
    response = service.recall("PR 42")
    assert response.evidence[0].memory_id == "mem-declared"
    for part in ("PR", "42"):
        assert service.recall(part)._diagnostics["route"] != "exact"


def test_two_declared_identifiers_are_not_one_phrase(service: MemoryService) -> None:
    (service.settings.memory_root / "two.md").write_text(
        '---\nmemory_id: mem-two\ntitle: Deployment\nstatus: active\n'
        'identifiers: ["rollback", "pr 42"]\n---\n\n# Deployment\n\n'
        'The deployment succeeded. No rollback was required.\n', encoding="utf-8",
    )
    assert service.sync().ok
    reasons = service.recall('"PR 42 rollback"').evidence[0].reasons
    assert not [reason for reason in reasons if reason.startswith("exact")]
    assert service.recall("PR 42").evidence[0].memory_id == "mem-two"


def test_a_recall_of_superseded_notes_reads_every_section(service: MemoryService) -> None:
    from ai_memory_mcp.models import ScopeFilter

    found = service.engine.get("HAL-777", ScopeFilter(status=""))
    assert found["found"]


@pytest.mark.parametrize("query", ("HAL-555", "mem-berth", "Berth notes"))
def test_an_exact_answer_shows_no_superseded_section(
    service: MemoryService, query: str
) -> None:
    response = service.recall(query)
    assert response._diagnostics["route"] == "exact"
    assert "earlier drain window" not in response.evidence[0].text
    assert "HAL-100" in response.evidence[0].text


def test_a_full_read_keeps_the_superseded_section(service: MemoryService) -> None:
    from ai_memory_mcp.slices import read_memory_note

    note = read_memory_note(service.settings, memory_id="mem-berth")
    assert "earlier drain window" in note["content"]
    response = service.recall("mem-berth", status="")
    assert "earlier drain window" in response.evidence[0].text


def test_a_note_with_only_superseded_sections_does_not_answer(service: MemoryService) -> None:
    _write(
        service.settings.memory_root, "wharf",
        "## Old\n%% slice: id=mem-wharf#old kind=fact status=superseded %%\n\nGone text.",
    )
    assert service.sync().ok
    response = service.recall("Wharf notes")
    # The note has no active text, so the search decides the status.
    assert response._diagnostics["route"] == "search"
    assert "mem-wharf" not in {item.memory_id for item in response.evidence}
    assert "Gone text" not in response.model_dump_json()


def test_the_relationship_route_shows_no_superseded_section(service: MemoryService) -> None:
    response = service.recall("relationship between Relay notes and Pilot notes")
    assert response.intent == "relationship"
    assert all("earlier drain window" not in item.text for item in response.evidence)


def test_a_name_of_two_notes_uses_the_ranked_route(service: MemoryService) -> None:
    for name in ("owner-a", "owner-b"):
        (service.settings.memory_root / f"{name}.md").write_text(
            f"---\nmemory_id: mem-{name}\ntitle: Who owns the relay\nstatus: active\n"
            "aliases: [Relay owner]\n---\n\n# Who owns the relay\n\n"
            f"The team of {name} owns the relay.\n",
            encoding="utf-8",
        )
    assert service.sync().ok
    for query in ("Who owns the relay", "Relay owner", "show Relay owner"):
        response = service.recall(query)
        assert response._diagnostics["route"] == "search"
        assert {"mem-owner-a", "mem-owner-b"} <= {item.memory_id for item in response.evidence}
    # A unique identity and a scope with one such note keep the exact route.
    for scope in ({"query": "mem-owner-a"}, {"query": "Relay owner", "path_prefix": "owner-a"}):
        response = service.recall(**scope)
        assert response._diagnostics["route"] == "exact"
        assert response.evidence[0].memory_id == "mem-owner-a"
