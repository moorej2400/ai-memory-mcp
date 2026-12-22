"""Filters, mentions, limits, and errors that can mislead a calling model."""

from __future__ import annotations

import pytest

from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import load_feedback_rollups
from ai_memory_mcp.models import ScopeFilter
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import EXACT_NOTE_MAX_CHARACTERS, MemoryService
from ai_memory_mcp.slices import SliceNotFoundError, remember_slice
from test_wrong_note_and_hidden_text import note, settings  # noqa: F401


def recall(settings: Settings, query: str, **scope) -> list:
    service = MemoryService(settings)
    assert service.sync().ok
    return service.recall(query, **scope).evidence


@pytest.mark.parametrize(
    ("prefix", "wanted"),
    [
        ("Projects/Alpha", {"mem-a", "mem-a-index"}),
        ("core/Projects/Alpha/", {"mem-a", "mem-a-index"}),
        ("projects/alpha/a.md", {"mem-a"}),
        ("Projects/Al", set()),
        ("/", {"mem-a", "mem-a-index", "mem-b"}),
        ("Projects", {"mem-a", "mem-a-index", "mem-b"}),
    ],
)
def test_path_prefix_stops_at_a_folder(settings: Settings, prefix: str, wanted: set) -> None:
    note(settings, "Projects/Alpha.md", "mem-a-index", "Alpha index", "Shared deploy keyword.")
    note(settings, "Projects/Alpha/a.md", "mem-a", "Alpha one", "Shared deploy keyword.")
    note(settings, "Projects/Alpha-Private/b.md", "mem-b", "Alpha two", "Shared deploy keyword.")
    found = recall(settings, "shared deploy keyword", path_prefix=prefix)
    assert {item.memory_id for item in found} == wanted


def test_a_title_inside_a_word_is_not_a_mention(settings: Settings) -> None:
    note(settings, "Notes/rate.md", "mem-rate", "rate", "Interest.")
    note(settings, "Notes/port.md", "mem-port", "port", "Harbor.")
    note(settings, "Notes/Migration.md", "mem-mig", "Data migration", "Migrate, then export.")
    service = MemoryService(settings)
    assert service.sync().ok
    assert service.recall("How does migrate relate to export?").intent == "search"
    assert service.recall("How does the rate relate to the port?").intent == "search"
    # Mention matching itself still requires whole-word boundaries.
    assert service.engine.mentioned_documents("How does migrate relate to export?", ScopeFilter()) == []
    mentioned_ids = {
        str(doc["memory_id"])
        for doc in service.engine.mentioned_documents("How does the rate relate to the port?", ScopeFilter())
    }
    assert mentioned_ids == {"mem-rate", "mem-port"}


def test_a_long_exact_note_is_cut_with_a_flag(settings: Settings) -> None:
    note(settings, "Notes/Long.md", "mem-long", "Long", "Line of text.\n" * 4000)
    note(settings, "Notes/Short.md", "mem-short", "Short", "One line.")
    (item,) = recall(settings, "mem-long")
    assert (len(item.text), item.continuation) == (EXACT_NOTE_MAX_CHARACTERS, True)
    assert not recall(settings, "mem-short")[0].continuation


def test_remember_slice_resolves_existing_note_outside_notes_dir(settings: Settings) -> None:
    existing = note(settings, "Ops/Cache.md", "mem-cache", "Cache", "Ten.")
    receipt = remember_slice(settings, claim="Eleven.", topic="Cache")
    assert receipt["path"] == "Ops/Cache.md"
    assert "Eleven." in existing.read_text(encoding="utf-8")


def test_feedback_checks_the_slice_and_reports_a_partial_batch(settings: Settings) -> None:
    note(settings, "Notes/Deploy.md", "mem-deploy", "Deploy", "Intro.\n\n## Strategy\n\nBlue.")
    assert MemoryService(settings).sync().ok
    feedback = create_server(settings)._tool_manager._tools["memory_feedback"].fn
    used = {"memory_id": "mem-deploy", "signal": "used", "reason": "applied"}
    for slice_id in ("strategy", "mem-deploy#strategy"):
        feedback(**used, slice_id=slice_id)
    with pytest.raises(SliceNotFoundError):
        feedback(**used, slice_id="no-such-slice")
    with pytest.raises(ValueError, match="Item 2 of 3 failed.*recorded the 1 items"):
        feedback(items=[used, {**used, "memory_id": "mem-gone"}, used])
    assert set(load_feedback_rollups(settings)) == {
        ("mem-deploy", "mem-deploy#strategy"), ("mem-deploy", "")
    }


def test_related_notes_stay_inside_the_scope(settings: Settings) -> None:
    for folder, name in (("A", "one"), ("A", "two"), ("B", "three")):
        path = note(settings, f"{folder}/{name}.md", f"mem-{name}", name.title(), f"Text {name}.")
        path.write_text(path.read_text().replace(
            "provenance:", "related:\n  - '[[Two]]'\n  - '[[B/three|Three]]'\nprovenance:", 1))
    service = MemoryService(settings)
    assert service.sync().ok

    def related(**scope) -> list[str]:
        items = service.recall("mem-one", **scope).relationships
        return [item.target_label for item in items if item.relation == "declared-related"
                and item.target_path is None]

    assert related() == ["[[Two]]", "[[B/three|Three]]"]
    assert related(path_prefix="A") == ["[[Two]]"]
