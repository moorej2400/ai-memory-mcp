"""The ranking rules that place raw messages among the notes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import EvidencePacket, SearchHit
from ai_memory_mcp.retrieval import (
    _document_vocabulary,
    _unmatched_query_concepts,
    merge_artifact_evidence,
)
from ai_memory_mcp.service import MemoryService


def _concepts(query: str, text: str) -> list[tuple[str, str]]:
    return _unmatched_query_concepts(query, *_document_vocabulary(text))


def test_an_absent_two_word_concept_is_reported() -> None:
    text = "Avery Stone. Time zone: Europe/Lisbon. Pager alias: @pager-gantry."
    assert _concepts("what is Avery Stone's phone number?", text) == [("phone", "number")]
    assert _concepts("what is Avery Stone's pager alias?", text) == []


def test_one_absent_word_is_not_a_concept() -> None:
    # A paraphrase often has one new word next to a known word.
    text = "The local queue listens on port 7400."
    assert _concepts("which port does the local queue use?", text) == []


def test_stopwords_numbers_and_stems_do_not_count_as_absent() -> None:
    text = "Restore drills run every quarter."
    assert _concepts("how often do we restore it?", text) == []
    assert _concepts("restoring drill", text) == []
    assert _concepts("android 12 crash", "crash report") == []


def test_identifier_parts_count_as_present() -> None:
    text = "The `worker_batch_size` setting defaults to 20."
    assert _concepts("gantry worker batch size", text) == []


_NOW = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)


def _merge_settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )


def _note(memory_id: str, text: str) -> SearchHit:
    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=f"core/{memory_id}.md",
        title=memory_id,
        heading="",
        text=text,
        score=0.9,
        updated="2026-08-01",
        ranks={"lexical": 1},
    )


def _message(artifact_id: str, text: str) -> ArtifactSearchHit:
    return ArtifactSearchHit(
        artifact_id=artifact_id,
        artifact_uri=f"artifact://message/{artifact_id}",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        author_name="Sam Reed",
        text=text,
        occurred_at=datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
        score=0.9,
        evidence_class="raw",  # type: ignore[arg-type]
    )


def _merge(
    tmp_path: Path, query: str, notes: list[SearchHit], raws: list[ArtifactSearchHit],
    *, limit: int = 5, notes_match: bool = True,
) -> list[str]:
    packet = EvidencePacket(
        query=query, results=notes, plan={}, diagnostics={}, notes_match=notes_match
    )
    merged = merge_artifact_evidence(
        query, packet, raws, settings=_merge_settings(tmp_path), now=_NOW, limit=limit
    )
    return [hit.memory_id for hit in merged.results]


NOTE_TEXT = "The local gantry queue listens on port 7400."


def test_a_message_on_the_topic_leads_when_the_query_asks_for_a_message(tmp_path: Path) -> None:
    assert _merge(
        tmp_path,
        "what did Sam say in chat about the gantry queue port?",
        [_note("proj-gantry", NOTE_TEXT)],
        [_message("msg-lunch", "Gantry queue standup moved, lunch after.")],
    ) == ["msg-lunch", "proj-gantry"]


def test_a_message_without_a_topic_term_follows_the_note(tmp_path: Path) -> None:
    assert _merge(
        tmp_path,
        "what was said in chat about the gantry queue port?",
        [_note("proj-gantry", NOTE_TEXT)],
        [_message("msg-plants", "Can somebody water the plants this weekend?")],
    ) == ["proj-gantry", "msg-plants"]


def test_an_exact_message_leads(tmp_path: Path) -> None:
    assert _merge(
        tmp_path,
        "GNT-512",
        [_note("proj-gantry", NOTE_TEXT)],
        [_message("msg-ticket", "GNT-512 is fixed in the next build.")],
    ) == ["msg-ticket", "proj-gantry"]


def _old_message(name: str, text: str) -> ArtifactSearchHit:
    message = _message(name, text)
    message.occurred_at = datetime(2026, 7, 1, tzinfo=timezone.utc)
    return message


QUESTION = "how does the gantry queue pick a port?"
LEADS = [
    _old_message("msg-port", "The gantry queue port comes from the config file."),
    _old_message("msg-queue", "The gantry queue restarts after a new port."),
    _old_message("msg-other", "Somebody asked about the gantry port."),
]


@pytest.mark.parametrize("limit", (1, 2, 3, 5, 8))
def test_a_message_never_takes_the_place_of_a_matching_note(tmp_path: Path, limit: int) -> None:
    names = [f"note-{index}" for index in range(8)]
    result = _merge(tmp_path, QUESTION, [_note(name, NOTE_TEXT) for name in names], LEADS, limit=limit)
    assert result == names[:limit]


@pytest.mark.parametrize(("limit", "leads"), ((2, 0), (3, 1), (4, 2), (8, 2)))
def test_messages_fill_the_places_after_the_matching_notes(
    tmp_path: Path, limit: int, leads: int
) -> None:
    notes = [_note(name, NOTE_TEXT) for name in ("note-0", "note-1")]
    result = _merge(tmp_path, QUESTION, notes, LEADS, limit=limit)
    assert result[:2] == ["note-0", "note-1"]
    assert len(result) == 2 + leads
    assert all(name.startswith("msg-") for name in result[2:])


def test_messages_stay_in_the_list_when_only_weak_notes_match(tmp_path: Path) -> None:
    notes = [_note(f"note-{index}", "The release train leaves on Tuesday.") for index in range(6)]
    result = _merge(tmp_path, QUESTION, notes, LEADS, limit=5, notes_match=False)
    assert len([name for name in result if name.startswith("msg-")]) == 2
    assert result[0].startswith("msg-")


UNRELATED_LEADS = [
    _old_message("msg-lunch", "Remember to order sandwiches for Friday lunch."),
    _old_message("msg-plants", "Please water the lobby ferns before the weekend."),
]


def test_unrelated_chats_do_not_evict_notes_when_notes_are_weak(tmp_path: Path) -> None:
    notes = [_note(f"note-{index}", "The release train leaves on Tuesday.") for index in range(5)]
    result = _merge(tmp_path, QUESTION, notes, UNRELATED_LEADS, limit=5, notes_match=False)
    assert result == [f"note-{index}" for index in range(5)]


def test_unrelated_chats_follow_notes_when_places_are_free(tmp_path: Path) -> None:
    notes = [_note(f"note-{index}", "The release train leaves on Tuesday.") for index in range(2)]
    result = _merge(tmp_path, QUESTION, notes, UNRELATED_LEADS, limit=5, notes_match=False)
    assert result == ["note-0", "note-1", "msg-lunch", "msg-plants"]


@pytest.mark.parametrize(
    ("query", "attempt"),
    (
        ("EX-12", True),
        ("show Relay notes", True),
        ("docs/how/when.md", True),
        ("Relay runbook for the north staging cluster", True),
        ("Relay notes?", False),
        ("how does the relay host send the nightly report to the team", False),
    ),
)
def test_the_identity_route_is_for_short_text_that_is_not_a_question(
    query: str, attempt: bool
) -> None:
    assert MemoryService._should_attempt_exact(query) is attempt
