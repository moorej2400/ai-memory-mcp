"""The identity route answers only from eligible text of a note."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService


def _write(root: Path, name: str, body: str, extra: str = "", status: str = "active") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.md").write_text(
        f"---\nmemory_id: mem-{name}\ntitle: {name.title()} notes\nstatus: {status}\n{extra}---\n\n"
        f"# {name.title()} notes\n\n{body}\n",
        encoding="utf-8",
    )


OLD = (
    "## Current\n\nThe relay drains before a restart. See HAL-100.\n\n"
    "## Earlier\n%% slice: id=mem-{name}#earlier kind=fact status={status} %%\n\n"
    "{old} set the earlier drain window.\n"
)


def _make_service(tmp_path: Path, notes: list[tuple[str, str, str, str]]) -> MemoryService:
    vault = tmp_path / "vault"
    for name, body, extra, status in notes:
        _write(vault, name, body, extra=extra, status=status)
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


@pytest.fixture
def service(tmp_path: Path) -> MemoryService:
    return _make_service(tmp_path, [
        ("relay", OLD.format(name="relay", status="superseded", old="HAL-777"), "", "active"),
        ("pilot", OLD.format(name="pilot", status="archived", old="HAL-888"), "", "active"),
        ("berth", OLD.format(name="berth", status="superseded", old="HAL-999"), "identifiers: [HAL-999, HAL-555]\n", "active"),
        ("crane", "The flag EX-12_debug and the branch EX-12-3 exist.", "", "active"),
        ("flags", "The flag HAL-321_debug is enabled.", "identifiers: [HAL-321]\n", "active"),
        ("cache", "The cache keeps entries for ten minutes.", "", "active"),
    ])


@pytest.mark.parametrize("query", ("HAL-777", "show HAL-777", "HAL-888", "EX-12"))
def test_an_ineligible_identifier_does_not_use_the_exact_route(service: MemoryService, query: str) -> None:
    response = service.recall(query)
    assert response._diagnostics["route"] != "exact"


@pytest.mark.parametrize(
    ("query", "memory_id"),
    (
        ("HAL-555", "mem-berth"),
        # The frontmatter declares it for the whole note.
        ("HAL-999", "mem-berth"),
        ("mem-relay", "mem-relay"), ("Relay notes", "mem-relay"),
    ),
)
def test_an_eligible_identity_uses_the_exact_route(
    service: MemoryService, query: str, memory_id: str
) -> None:
    response = service.recall(query)
    assert response._diagnostics["route"] == "exact"
    assert response.evidence[0].memory_id == memory_id


def test_a_ticket_id_in_three_notes_returns_the_three_notes(service: MemoryService) -> None:
    response = service.recall("HAL-100")
    assert response._diagnostics["route"] != "exact"
    assert {item.memory_id for item in response.evidence[:3]} == {"mem-relay", "mem-pilot", "mem-berth"}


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


def test_relationship_phrasing_uses_normal_search_without_superseded_sections(
    service: MemoryService,
) -> None:
    response = service.recall("relationship between Relay notes and Pilot notes")
    assert response.intent == "search"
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


_RETIRED = "## Retired\n%% slice: id=mem-{n}#retired kind=fact status={s} %%\n\nThe ceiling was {p} psi."


@pytest.mark.parametrize(
    ("notes", "forbidden_text", "forbidden_id", "expected_first"),
    [
        ([("old", "The Glider turbine shutdown pressure is 109 psi.", "", "active"),
          ("new", _RETIRED.format(n="new", s="archived", p=904), "supersedes: [mem-old]\n", "active")],
         "904 psi", "mem-new", "mem-old"),
        ([("a", "The Glider turbine shutdown pressure is 109 psi.", "", "active"),
          ("b", "The Glider turbine shutdown pressure is 205 psi.", "supersedes: [mem-a]\n", "active"),
          ("c", _RETIRED.format(n="c", s="superseded", p=999), "supersedes: [mem-b]\n", "active")],
         "999 psi", "mem-c", None),
        ([("a", "The Glider turbine shutdown pressure is 109 psi.", "", "active"),
          ("b", "The Glider turbine shutdown pressure is 205 psi.", "supersedes: [mem-a]\n", "active"),
          ("c", "The ceiling was 999 psi.", "supersedes: [mem-b]\n", "archived")],
         "999 psi", "mem-c", None),
    ],
)
def test_superseded_redirect_does_not_return_inactive_replacement(
    tmp_path: Path, notes: list[tuple[str, str, str, str]],
    forbidden_text: str, forbidden_id: str, expected_first: str | None,
) -> None:
    service = _make_service(tmp_path, notes)
    search = service.recall("Glider turbine shutdown pressure?")
    assert search.evidence
    assert all(forbidden_text not in i.text and i.memory_id != forbidden_id and i.slice_status != "archived" for i in search.evidence)
    if expected_first is not None:
        assert search.evidence[0].memory_id == expected_first
    exact = service.recall(f"mem-{notes[0][0]}")
    assert exact._diagnostics["route"] == "exact"
    assert not any(forbidden_id in w for w in exact.warnings)
    assert not any(r.startswith("superseded by ") for r in exact.evidence[0].reasons)


@pytest.mark.parametrize(
    ("lookup_status", "mid_body"),
    [
        (None, "The Glider turbine shutdown pressure is 205 psi."),
        ("superseded", "The Glider turbine shutdown pressure is 205 psi."),
        (None, _RETIRED.format(n="mid", s="archived", p=205)),
    ],
)
def test_superseded_chain_and_exact_lookup_reports_active_successor(
    tmp_path: Path, lookup_status: str | None, mid_body: str,
) -> None:
    is_sup = lookup_status == "superseded"
    service = _make_service(tmp_path, [
        ("old", "The Glider turbine shutdown pressure is 109 psi.", "superseded_by: mem-mid\n" if is_sup else "", "superseded" if is_sup else "active"),
        ("mid", mid_body, "supersedes: [mem-old]\n", "active"),
        ("cur", "The Glider turbine shutdown pressure is 905 psi.", "supersedes: [mem-mid]\n", "active"),
    ])
    search = service.recall("Glider turbine shutdown pressure?")
    assert search.evidence[0].memory_id == "mem-cur"
    assert "905 psi" in search.evidence[0].text
    exact = service.recall("mem-old", **({"status": lookup_status} if lookup_status is not None else {}))
    assert exact._diagnostics["route"] == "exact"
    assert exact.evidence[0].memory_id == "mem-old"
    assert "109 psi" in exact.evidence[0].text
    assert "superseded by mem-cur" in exact.evidence[0].reasons
    assert any("mem-cur" in w for w in exact.warnings)


@pytest.mark.parametrize(("exact_count", "limit"), ((6, 8), (12, 8), (18, 20), (25, 20)))
def test_exact_identifier_matches_are_never_evicted_by_channel_leaders(
    exact_count: int, limit: int
) -> None:
    from datetime import datetime, timezone
    from ai_memory_mcp.models import SearchHit
    from ai_memory_mcp.retrieval import RetrievalEngine

    def _mk(mid: str, title: str, text: str, score: float, lex: int, sem: int) -> SearchHit:
        return SearchHit(
            memory_id=mid, source_id="core", path=f"core/{mid}.md", title=title,
            heading="", text=text, score=score, ranks={"lexical": lex, "semantic": sem}, segment_id=f"c-{mid}",
        )

    hits = [
        *(_mk(f"mem-id{i:02d}", f"ZQ-118 log {i:02d}", f"ZQ-118 work checked by team {i}.", 0.55 - i * 0.001, i + 2, i + 2) for i in range(exact_count)),
        *(_mk(f"mem-o{i:02d}", f"Outage review {i:02d}", f"The outage review looked at what finally fixed the outage in week {i}.", 0.45 - i * 0.001, 1 + i, exact_count + 1 + i) for i in range(15)),
    ]
    ranked = RetrievalEngine._rerank_hits(
        "What finally fixed the outage in ZQ-118?", hits, limit, datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    expected = min(exact_count, limit)
    assert sum(hit.memory_id.startswith("mem-id") for hit in ranked) == expected
    assert all(hit.memory_id.startswith("mem-id") for hit in ranked[:expected])


@pytest.mark.parametrize("query", ("ZQ-118", "get ZQ-118"))
def test_an_identifier_that_several_notes_hold_returns_all_of_them(tmp_path: Path, query: str) -> None:
    notes = [
        (f"pump{index}", f"Team {index} checked the pump for ZQ-118.", "", "active")
        for index in range(4)
    ]
    service = _make_service(tmp_path, [*notes, ("cache", "The cache keeps entries for ten minutes.", "", "active")])
    response = service.recall(query)
    assert response.intent != "exact"
    assert {item.memory_id for item in response.evidence[:4]} == {f"mem-pump{index}" for index in range(4)}


def test_an_identifier_that_one_note_holds_still_uses_the_exact_route(tmp_path: Path) -> None:
    service = _make_service(tmp_path, [
        ("pump", "Team 1 checked the pump for ZQ-118.", "", "active"),
        ("cache", "The cache keeps entries for ten minutes.", "", "active"),
    ])
    response = service.recall("ZQ-118")
    assert response.intent == "exact"
    assert [item.memory_id for item in response.evidence] == ["mem-pump"]


def test_a_title_match_wins_over_notes_that_only_mention_the_identifier(tmp_path: Path) -> None:
    service = _make_service(tmp_path, [
        ("zq-118", "The pump ticket.", "", "active"),
        ("other1", "Team 1 mentioned ZQ-118.", "", "active"),
        ("other2", "Team 2 mentioned ZQ-118.", "", "active"),
    ])
    response = service.recall("zq-118 notes")
    assert response.intent == "exact"
    assert response.evidence[0].memory_id == "mem-zq-118"
