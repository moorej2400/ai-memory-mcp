"""Recall with date_from and date_to: what changed in a period, in notes and chats."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ParsedArtifactBatch,
)
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.recall_gate import in_period, period_bound
from ai_memory_mcp.recall_worker import _close_pools
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService

OLD, NEW = "2026-03-10", "2026-09-16"
WEEK = {"date_from": "2026-09-14", "date_to": "2026-09-20"}
TOPICS = ("conveyor speed", "label printer", "pallet scanner", "dock schedule", "alarm routing")


def _old(topic: str) -> str:
    return f"The {topic} uses the standard setting. The team reviews the {topic} each quarter."


def _new(topic: str) -> str:
    return f"The {topic} now uses a lower setting, because the pilot run failed."


def _note(
    vault: Path,
    name: str,
    project: str,
    updated: str | None,
    sections: list[tuple[str, str, str | None]],
    *extra: str,
) -> None:
    lines = [
        "---", "schema_version: 2", f"memory_id: mem-{name}",
        f"title: {name.replace('-', ' ').title()}", "type: memory", "record_type: note",
        "domain: work", "status: active", f"projects: [{project}]",
        *([f"updated: {updated}"] if updated else []),
        *extra, "provenance:", "  - source: synthetic", "---", "",
    ]
    for number, (heading, text, own_date) in enumerate(sections):
        own = f" updated={own_date}" if own_date else ""
        lines += [
            f"## {heading}",
            f"%% slice: id=mem-{name}#s{number} kind=fact status=active{own} %%",
            "", text, "",
        ]
    (vault / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


def _message(external_id: str, text: str, at: str) -> ArtifactEvent:
    return ArtifactEvent.model_validate({
        "schema": "ai-memory/artifact-event@1", "record": "event", "entity": "message",
        "operation": "upsert", "external_id": external_id, "source_updated_at": at,
        "payload": {"text": text, "occurred_at": at, "content_format": "plain"},
    })


def _service(root: Path, events: list[ArtifactEvent], **options) -> MemoryService:
    """Index the vault below ``root`` and the messages."""
    settings = Settings(
        memory_root=root / "vault", state_dir=root / "state", graph_path=root / "graph.json",
        embedding_provider="hashed", reranker="none", audit_logging_enabled=False,
        log_dir=root / "logs", artifact_db=root / "artifacts.sqlite3",
        artifact_objects_dir=root / "objects", artifact_backup_dir=root / "backups",
        **options,
    )
    migrate_artifact_db(settings)
    if events:
        manifest = ArtifactBatchManifest.model_validate({
            "schema": "ai-memory/artifact-batch@1", "record": "batch", "batch_id": "batch-1",
            "source": "chat-source", "source_instance": "workspace",
            "observed_at": "2026-10-01T00:00:00Z", "event_count": len(events),
        })
        ArtifactStore(settings).apply_batch(
            ParsedArtifactBatch(manifest=manifest, events=events, input_sha256="a" * 64)
        )
    service = MemoryService(settings)
    assert service.sync().ok
    return service


@pytest.fixture(scope="module")
def new_york():
    """Use a time zone behind UTC, so that a local date and a UTC date can differ."""
    if not hasattr(time, "tzset"):
        pytest.skip("This system cannot change the time zone of a process.")
    before = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    yield
    if before is None:
        os.environ.pop("TZ")
    else:
        os.environ["TZ"] = before
    time.tzset()


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory, new_york: None) -> MemoryService:
    root = tmp_path_factory.mktemp("period")
    vault = root / "vault"
    vault.mkdir()
    # One long note holds an old and a new section for each topic.
    _note(vault, "atlas-handbook", "atlas", NEW, [
        section
        for topic in TOPICS
        for section in ((topic, _old(topic), OLD), (f"{topic} change", _new(topic), NEW))
    ])
    # Separate notes, so the note date is the only date.
    _note(vault, "dune-tiles", "dune", OLD, [("Tiles", _old("map tiles"), None)])
    _note(vault, "dune-tiles-update", "dune", NEW, [("Tiles", _new("map tiles"), None)])
    # Only the roof changed, but the note has the date of that change.
    _note(vault, "garden-shed", "garden", NEW, [
        ("Shed lock", "The shed lock uses a brass key.", None),
        ("Shed roof", "The shed roof got new shingles.", NEW),
    ])
    _note(vault, "crane-first-day", "harbor", "2026-09-14", [("Crane", "New crane cable.", None)])
    _note(vault, "crane-last-day", "harbor", "2026-09-20", [("Crane", "New crane hook.", None)])
    _note(vault, "crane-before", "harbor", "2026-09-13", [("Crane", "Old crane cable.", None)])
    _note(vault, "crane-after", "harbor", "2026-09-21", [("Crane", "Later crane hook.", None)])
    # 02:30 UTC is still the day before in the local zone.
    _note(vault, "lamp-in", "lamp", "2026-09-21T02:30:00Z", [("Lamp", "Green lamp lens.", None)])
    _note(vault, "lamp-out", "lamp", "2026-09-14T02:30:00Z", [("Lamp", "Red lamp lens.", None)])
    _note(vault, "quarry-drill", "quarry", None, [("Drill", "The quarry drill is new.", None)])
    _note(vault, "quarry-truck", "quarry", "soon", [("Truck", "The quarry truck is new.", None)])
    return _service(root, [
        _message("old", "The map tiles of dune look fine.", "2026-03-11T15:00:00Z"),
        _message("new", "The map tiles of dune broke, so Lee replaced them.", "2026-09-17T15:00:00Z"),
        _message("night", "Kim replaced the lamp bulb.", "2026-09-21T02:40:00Z"),
        _message("too-early", "Kim cleaned the lamp bulb.", "2026-09-14T02:40:00Z"),
    ])


def _names(response) -> list[str]:
    return [item.slice_id or item.text for item in response.evidence]


@pytest.mark.parametrize(
    ("query", "filters", "first"),
    [
        *(
            (f"What changed about the {topic}?", {"project": "atlas"}, f"mem-atlas-handbook#s{2 * i + 1}")
            for i, topic in enumerate(TOPICS)
        ),
        ("What is new about the map tiles?", {"project": "dune"}, "mem-dune-tiles-update#s0"),
        ("What changed about the map tiles of dune?", {}, "mem-dune-tiles-update#s0"),
        ("Who replaced the lamp bulb?", {}, "Kim replaced the lamp bulb."),
        ("lamp", {"project": "lamp"}, "mem-lamp-in#s0"),
        # A dated section comes before a section that only has the date of its note.
        ("What changed at the shed lock?", {"project": "garden"}, "mem-garden-shed#s1"),
        # The ID of a note does not open the complete note with its old sections.
        ("mem-dune-tiles-update", {}, "mem-dune-tiles-update#s0"),
    ],
)
def test_the_change_in_the_period_comes_first(
    service: MemoryService, query: str, filters: dict, first: str
) -> None:
    response = service.recall(query, **filters, **WEEK)
    assert _names(response)[0] == first
    text = " ".join(item.text for item in response.evidence)
    for outside in ("standard setting", "Old crane", "Later crane", "Red lamp", "look fine", "cleaned"):
        assert outside not in text


def test_a_question_without_a_topic_returns_all_changes(service: MemoryService) -> None:
    response = service.recall("What changed?", project="atlas", **WEEK)
    assert set(_names(response)) == {f"mem-atlas-handbook#s{n}" for n in (1, 3, 5, 7, 9)}
    assert {item.updated for item in response.evidence} == {NEW}
    assert any("changed in this period: 5. Returned: 5." in w for w in response.warnings)

    response = service.recall("What changed?", project="atlas", limit=2, **WEEK)
    assert len(response.evidence) == 2
    assert any("Returned: 2. To see the others" in w for w in response.warnings)


def test_a_period_without_a_note_filter_finds_notes_and_chats(service: MemoryService) -> None:
    response = service.recall("map tiles of dune", **WEEK)
    assert _names(response)[:2] == [
        "mem-dune-tiles-update#s0", "The map tiles of dune broke, so Lee replaced them.",
    ]
    assert not any("Chats were not searched" in w for w in response.warnings)
    # A raw artifact filter still searches only chats.
    response = service.recall("map tiles of dune", artifact_kind="message", **WEEK)
    assert {item.evidence_class for item in response.evidence} <= {"raw", "burst"}
    assert _names(response)[0] == "The map tiles of dune broke, so Lee replaced them."


def test_both_border_days_are_in_the_period(service: MemoryService) -> None:
    names = _names(service.recall("crane", project="harbor", **WEEK))
    assert set(names) == {"mem-crane-first-day#s0", "mem-crane-last-day#s0"}


def test_an_undated_section_is_marked_and_comes_last(service: MemoryService) -> None:
    evidence = service.recall("shed", project="garden", **WEEK).evidence
    assert [(item.slice_id, item.date_scope) for item in evidence] == [
        ("mem-garden-shed#s1", None), ("mem-garden-shed#s0", "note"),
    ]
    # The text of the undated section does not hide under the date of the other section.
    assert "brass key" not in evidence[0].text


def test_an_empty_result_tells_what_was_not_searched(service: MemoryService) -> None:
    response = service.recall("What changed at the quarry?", project="quarry", **WEEK)
    assert response.evidence == []
    assert response._execution_state.execution == "complete"
    [summary] = [w for w in response.warnings if "in this period" in w]
    assert "changed in this period: 0." in summary
    assert "no valid date: 2." in summary
    assert "Chats were not searched" in summary


def test_recall_without_a_period_is_unchanged(service: MemoryService) -> None:
    response = service.recall("map tiles", project="dune")
    assert set(_names(response)) == {"mem-dune-tiles-update#s0", "mem-dune-tiles#s0"}
    assert not any("period" in w for w in response.warnings)
    assert service.recall("mem-garden-shed").intent == "exact"


def test_wrong_periods_give_a_clear_error(service: MemoryService) -> None:
    with pytest.raises(ValueError, match="must not be later"):
        service.recall("crane", date_from="2026-09-20", date_to="2026-09-14")
    with pytest.raises(ValueError, match="timezone"):
        service.recall("crane", date_from="2026-09-20T10:00:00")
    with pytest.raises(ValueError, match="too far"):
        service.recall("crane", date_to="9999-12-31")


def test_a_date_is_a_complete_local_day(new_york: None) -> None:
    start, end = period_bound("2026-09-14"), period_bound(date(2026, 9, 14), end=True)
    assert start == datetime(2026, 9, 14, 4, tzinfo=timezone.utc)
    assert end == datetime(2026, 9, 15, 3, 59, 59, 999999, tzinfo=timezone.utc)
    # A change at an unknown time of the day can be after the start of the period.
    noon = datetime(2026, 9, 14, 16, tzinfo=timezone.utc)
    assert in_period("2026-09-14", noon, None) and in_period("2026-09-14", None, noon)
    assert not in_period("2026-09-13", noon, None) and not in_period("2026-09-15", None, noon)
    assert not in_period("", None, noon)


def test_plain_dates_and_a_note_filter_cross_the_mcp_boundary(service: MemoryService) -> None:
    manager = create_server(service.settings)._tool_manager
    try:
        result = asyncio.run(
            manager.call_tool("memory_recall", {"query": "crane", "project": "harbor", **WEEK})
        )
    finally:
        _close_pools()
    assert {item.slice_id for item in result.evidence} == {
        "mem-crane-first-day#s0", "mem-crane-last-day#s0",
    }


def _summary(response) -> str:
    [summary] = [w for w in response.warnings if "in this period" in w]
    return summary


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    (tmp_path / "vault").mkdir()
    return tmp_path / "vault"


@pytest.mark.parametrize("query", ["What changed?", "gamma widget", "mem-widget-old"])
def test_a_replaced_note_never_looks_current(vault: Path, query: str) -> None:
    # The replacement is in the period.
    _note(vault, "widget-old", "in", "2026-09-18", [("Widget", "Gamma widget is red.", None)])
    _note(vault, "widget-new", "in", "2026-09-19", [("Widget", "Gamma widget is blue.", None)],
          "supersedes: [mem-widget-old]")
    service = _service(vault.parent, [])
    response = service.recall(query, project="in", **WEEK)
    assert _names(response) == ["mem-widget-new#s0"]
    assert "left out" not in _summary(response)


@pytest.mark.parametrize("query", ["What changed?", "gamma widget", "mem-widget-old"])
def test_a_replacement_outside_the_period_is_named(vault: Path, query: str) -> None:
    _note(vault, "widget-old", "out", NEW, [("Widget", "Gamma widget is red.", None)],
          "superseded_by: mem-widget-new")
    _note(vault, "widget-new", "out", "2026-09-25", [("Widget", "Gamma widget is blue.", None)])
    response = _service(vault.parent, []).recall(query, project="out", **WEEK)
    assert response.evidence == []
    assert "replaces them: 1. Current notes: mem-widget-new." in _summary(response)
    assert not any("Redirected" in warning for warning in response.warnings)


def test_the_changed_section_of_a_replacement_is_returned(vault: Path) -> None:
    _note(vault, "widget-old", "mix", NEW, [("Widget", "Gamma widget is red.", None)],
          "superseded_by: mem-widget-new")
    _note(vault, "widget-new", "mix", "2026-09-17", [
        ("Widget", "Gamma widget is blue.", OLD), ("Cable", "The cable is longer.", "2026-09-17"),
    ])
    response = _service(vault.parent, []).recall("gamma widget", project="mix", **WEEK)
    assert _names(response) == ["mem-widget-new#s1"]


@pytest.mark.parametrize("query", ["What changed?", "gamma widget"])
def test_a_replacement_that_needs_review_gives_the_usual_warning(vault: Path, query: str) -> None:
    _note(vault, "widget-old", "rev", NEW, [("Widget", "Gamma widget is red.", None)])
    _note(vault, "widget-new", "rev", "2026-09-25", [("Widget", "Gamma widget is blue.", None)],
          "supersedes: [mem-widget-old]")
    path = vault / "widget-new.md"
    path.write_text(path.read_text().replace("status: active", "status: needs-review", 1))
    response = _service(vault.parent, []).recall(query, project="rev", **WEEK)
    assert _names(response) == ["mem-widget-old#s0"]
    assert any("mem-widget-new" in w and "needs-review" in w for w in response.warnings)


@pytest.mark.parametrize("query", ["Any news?", "undated text"])
def test_certain_changes_fill_the_places_before_undated_sections(vault: Path, query: str) -> None:
    _note(vault, "long-note", "long", NEW, [
        *((f"Plain {n}", f"Undated text {n}.", None) for n in range(5)),
        *((f"Dated {n}", f"Dated text {n}.", NEW) for n in range(3)),
    ])
    response = _service(vault.parent, []).recall(query, project="long", limit=5, **WEEK)
    # The ranking finds three undated sections. They keep their places, but the
    # two free places are for changes that are certain.
    assert _names(response)[:2] == ["mem-long-note#s5", "mem-long-note#s6"]
    assert [item.date_scope for item in response.evidence] == [None, None, "note", "note", "note"]


@pytest.mark.parametrize(
    ("query", "filters", "names"),
    [
        ("mem-dune-tiles", {}, []),
        ('"standard setting"', {"project": "atlas"}, []),
        ("too-early", {}, []),
        ("KEY-404", {}, []),
        ("night", {}, ["Kim replaced the lamp bulb."]),
        ('"lower setting"', {"project": "dune"}, ["mem-dune-tiles-update#s0"]),
    ],
)
def test_an_exact_question_gets_only_its_matches(
    service: MemoryService, query: str, filters: dict, names: list[str]
) -> None:
    response = service.recall(query, **filters, **WEEK)
    assert _names(response) == names
    if query == "night":
        assert response.intent == "exact"


def test_a_day_includes_the_hour_that_a_clock_change_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("This system cannot change the time zone of a process.")
    with monkeypatch.context() as patch:
        patch.setenv("TZ", "America/Santiago")
        time.tzset()
        end = period_bound("2026-04-04", end=True)
        next_start = period_bound("2026-04-05")
    time.tzset()
    assert next_start == datetime(2026, 4, 5, 4, tzinfo=timezone.utc)
    assert next_start - end == timedelta(microseconds=1)


def test_the_section_list_does_not_go_into_the_plan(service: MemoryService) -> None:
    scope = ScopeFilter(project="atlas")
    scope.changed = service.engine.changed_sections(scope, period_bound(NEW), None)
    assert len(scope.changed.sections) == 5
    packet = service.engine.search("What changed about the label printer?", scope=scope)
    assert {hit.segment_id for hit in packet.results} <= set(scope.changed.sections)
    assert not packet.plan["scope"].get("changed")


def test_all_notes_that_declare_an_identifier_are_returned(vault: Path) -> None:
    for name in ("shelf", "cable"):
        _note(vault, name, "ids", NEW, [(name.title(), f"The {name} is long.", None)],
              "identifiers: [WKT-233]")
    _note(vault, "lamp", "ids", NEW, [("Lamp", "The lamp is red.", None)])
    response = _service(vault.parent, []).recall("WKT-233", project="ids", **WEEK)
    assert sorted(_names(response)) == ["mem-cable#s0", "mem-shelf#s0"]


@pytest.mark.parametrize("query", ["on-call", "v2.7", "500", "UTF-8", 'What about "no such text"?'])
def test_a_word_with_a_sign_or_a_digit_is_an_ordinary_question(
    service: MemoryService, query: str
) -> None:
    response = service.recall(query, project="dune", **WEEK)
    assert _names(response) == ["mem-dune-tiles-update#s0"]
    assert "only its matches" not in _summary(response)


def test_a_sentence_with_a_quoted_phrase_gets_the_other_changes_too(vault: Path) -> None:
    _note(vault, "long-note", "long", NEW, [
        (f"Part {n}", f"Text {n} about the pump.", NEW) for n in range(9)
    ])
    service = _service(vault.parent, [])
    plain = service.recall("What is new at the pump?", project="long", limit=9, **WEEK)
    quoted = service.recall('What is new at "the pump"?', project="long", limit=9, **WEEK)
    assert len(plain.evidence) == len(quoted.evidence) == 9


def test_the_redirect_is_told_when_the_current_note_is_returned(vault: Path) -> None:
    _note(vault, "widget-old", "in", "2026-09-18", [("Widget", "Gamma widget is red.", None)])
    _note(vault, "widget-new", "in", "2026-09-19", [("Widget", "Gamma widget is blue.", None)],
          "supersedes: [mem-widget-old]")
    response = _service(vault.parent, []).recall("mem-widget-old", project="in", **WEEK)
    assert _names(response) == ["mem-widget-new#s0"]
    assert any("Redirected from superseded note mem-widget-old" in w for w in response.warnings)


@pytest.fixture(scope="module")
def hidden_and_absent(tmp_path_factory: pytest.TempPathFactory) -> list[MemoryService]:
    """One service whose index still has a note that is now hidden, and one without the note."""
    services = []
    for name in ("hidden", "absent"):
        root = tmp_path_factory.mktemp(name)
        vault, other = root / "vault", root / "other"
        vault.mkdir()
        other.mkdir()
        _note(vault, "cable", "ids", NEW, [("Cable", "The cable is long.", None)],
              "identifiers: [DUP-55]", "aliases: [Shared plan]")
        if name == "hidden":
            _note(other, "secret", "ids", NEW, [("Zebra", "Zebra text.", None)],
                  "identifiers: [SEC-77, DUP-55]", "aliases: [Shadow plan, Shared plan]")
            _note(other, "retired", "ids", OLD, [("Zebra", "Zebra text.", None)])
            path = other / "retired.md"
            path.write_text(path.read_text().replace("status: active", "status: superseded"))
        service = _service(
            root, [_message("mem-secret", "Kim moved the shelf.", "2026-09-17T15:00:00Z")],
            retrieval_sources=(MemorySource("other", other),),
        )
        if name == "hidden":
            service = MemoryService(replace(service.settings, hidden_paths=(other / "secret.md", path)))
        services.append(service)
    return services


@pytest.mark.parametrize("period", [WEEK, {}], ids=["period", "no period"])
@pytest.mark.parametrize("scope", [{}, {"project": "ids"}], ids=["all", "project"])
@pytest.mark.parametrize("query", ["mem-secret", "mem-retired", "SEC-77", "Shadow plan", "DUP-55", "Shared plan"])
def test_a_hidden_note_is_like_an_absent_note(
    hidden_and_absent: list[MemoryService], query: str, scope: dict, period: dict
) -> None:
    hidden, absent = (service.recall(query, **scope, **period) for service in hidden_and_absent)
    assert (hidden.intent, _names(hidden)) == (absent.intent, _names(absent))
    # The hidden setting is new, so the index gives this warning.
    assert [w for w in hidden.warnings if "freshness" not in w] == absent.warnings


def test_a_ticket_in_an_old_section_does_not_return_the_other_sections(vault: Path) -> None:
    _note(vault, "mixed", "ids", NEW, [
        ("Old ticket", "Fixed WKT-777 long ago.", OLD), ("Shed", "Painted the shed green.", NEW),
    ])
    service = _service(vault.parent, [])
    assert _names(service.recall("WKT-777", project="ids", **WEEK)) == []
    # The memory ID names the complete note.
    assert _names(service.recall("mem-mixed", project="ids", **WEEK)) == ["mem-mixed#s1"]


@pytest.mark.parametrize("new_date", ["2026-09-25", "2026-09-17"], ids=["outside", "inside"])
def test_the_id_of_a_superseded_note_is_an_exact_id(vault: Path, new_date: str) -> None:
    _note(vault, "retired", "ids", OLD, [("Pump", "The pump is red.", None)],
          "superseded_by: mem-current")
    path = vault / "retired.md"
    path.write_text(path.read_text().replace("status: active", "status: superseded"))
    _note(vault, "current", "ids", new_date, [("Pump", "The pump is blue.", None)])
    _note(vault, "noise", "ids", NEW, [("Lamp", "The lamp is new.", None)])
    response = _service(vault.parent, []).recall("mem-retired", project="ids", **WEEK)
    inside = new_date == "2026-09-17"
    assert _names(response) == (["mem-current#s0"] if inside else [])
    assert any("Redirected" in warning for warning in response.warnings) == inside


def test_the_id_of_a_note_also_returns_its_replacement_that_needs_review(vault: Path) -> None:
    _note(vault, "pump-old", "ids", NEW, [("Pump", "The pump is red.", None)],
          "superseded_by: mem-pump-new")
    _note(vault, "pump-new", "ids", "2026-09-17", [("Pump", "The pump is blue.", None)])
    path = vault / "pump-new.md"
    path.write_text(path.read_text().replace("status: active", "status: needs-review", 1))
    _note(vault, "noise", "ids", NEW, [("Lamp", "The lamp is new.", None)])
    response = _service(vault.parent, []).recall("mem-pump-old", project="ids", **WEEK)
    assert sorted(_names(response)) == ["mem-pump-new#s0", "mem-pump-old#s0"]
    assert not any("does not include" in warning for warning in response.warnings)


EXACT = ["WKT-900", '"north wing"']


def _pair(vault: Path, old_date: str, new_date: str, *, status: str = "active") -> MemoryService:
    """Index a note with a ticket, the note that replaces it, and other notes."""
    _note(vault, "pump-old", "ids", old_date, [("Pump", "WKT-900 for the north wing.", None)],
          "superseded_by: mem-pump-new")
    _note(vault, "pump-new", "ids", new_date, [("Pump", "The pump is blue.", None)])
    path = vault / "pump-new.md"
    path.write_text(path.read_text().replace("status: active", f"status: {status}", 1))
    _note(vault, "noise", "ids", NEW, [("Lamp", "The lamp is new.", None)])
    for n in range(4):  # Other replaced notes must not hide the name of the current note.
        _note(vault, f"a{n}", "ids", NEW, [("Fan", f"Fan {n}.", None)], f"superseded_by: mem-b{n}")
        _note(vault, f"b{n}", "ids", "2026-09-25", [("Fan", f"Fan {n} is off.", None)])
    return _service(vault.parent, [])


@pytest.mark.parametrize("old_date", [NEW, OLD], ids=["old changed", "old not changed"])
@pytest.mark.parametrize("query", EXACT)
def test_an_exact_match_on_a_replaced_note_returns_the_replacement(
    vault: Path, query: str, old_date: str
) -> None:
    service = _pair(vault, old_date, "2026-09-17")
    response = service.recall(query, project="ids", **WEEK)
    assert _names(response) == ["mem-pump-new#s0"]
    assert any("Redirected from superseded note mem-pump-old" in w for w in response.warnings)
    # The recall without a period also gives the current note.
    assert service.recall(query, project="ids").evidence[0].memory_id == "mem-pump-new"


@pytest.mark.parametrize("query", [*EXACT, "mem-pump-old"])
def test_an_exact_match_names_a_replacement_outside_the_period(vault: Path, query: str) -> None:
    response = _pair(vault, NEW, "2026-09-25").recall(query, project="ids", **WEEK)
    assert response.evidence == []
    assert "replaces them: 1. Current notes: mem-pump-new." in _summary(response)


@pytest.mark.parametrize("query", EXACT)
def test_an_exact_match_also_returns_a_replacement_that_needs_review(
    vault: Path, query: str
) -> None:
    service = _pair(vault, NEW, "2026-09-17", status="needs-review")
    response = service.recall(query, project="ids", **WEEK)
    assert sorted(_names(response)) == ["mem-pump-new#s0", "mem-pump-old#s0"]


@pytest.mark.parametrize("query", EXACT)
def test_an_exact_match_does_not_return_the_other_sections_of_its_note(
    vault: Path, query: str
) -> None:
    _note(vault, "mixed", "ids", NEW, [
        ("Old ticket", "WKT-900 for the north wing.", OLD), ("Shed", "The shed is green.", NEW),
    ])
    assert _names(_service(vault.parent, []).recall(query, project="ids", **WEEK)) == []
