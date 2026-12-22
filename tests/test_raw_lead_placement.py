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
    *, limit: int = 5, notes_match: bool = True, for_rerank: bool = False,
) -> list[str]:
    packet = EvidencePacket(
        query=query, results=notes, plan={}, diagnostics={}, notes_match=notes_match
    )
    merged = merge_artifact_evidence(
        query, packet, raws, settings=_merge_settings(tmp_path), now=_NOW, limit=limit,
        for_rerank=for_rerank,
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


def _old_message(
    name: str, text: str, *, score: float = 0.9, evidence_class: str = "raw"
) -> ArtifactSearchHit:
    message = _message(name, text)
    message.occurred_at = datetime(2026, 7, 1, tzinfo=timezone.utc)
    message.score = score
    message.evidence_class = evidence_class  # type: ignore[assignment]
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


@pytest.mark.parametrize(("limit", "leads"), ((2, 0), (3, 1), (4, 2), (8, 3)))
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


def _apply_events(settings: Settings, batch_id: str, events: list[dict[str, object]], source: str = "chat") -> None:
    import hashlib
    from ai_memory_mcp.artifacts.models import ParsedArtifactBatch
    from ai_memory_mcp.artifacts.store import ArtifactStore

    full = [{"schema": "ai-memory/artifact-event@1", "record": "event", "operation": "upsert", **e} for e in events]
    ArtifactStore(settings).apply_batch(ParsedArtifactBatch.model_validate({
        "manifest": {
            "schema": "ai-memory/artifact-batch@1", "record": "batch", "batch_id": batch_id,
            "source": source, "source_instance": "default", "observed_at": "2026-06-05T12:00:00Z",
            "event_count": len(full),
        },
        "events": full,
        "input_sha256": hashlib.sha256(batch_id.encode("utf-8")).hexdigest(),
    }))


def _apply_chat_batch(settings: Settings, batch_id: str, conv_id: str, title: str, messages: list[dict[str, object]]) -> None:
    events: list[dict[str, object]] = [{
        "entity": "conversation", "external_id": conv_id, "source_updated_at": "2026-06-05T09:00:00Z",
        "payload": {"title": title, "occurred_at": "2026-06-05T09:00:00Z", "text": ""},
    }]
    for i, m in enumerate(messages, start=1):
        op = str(m.get("operation", "upsert"))
        ts = str(m.get("occurred_at") or f"2026-06-05T09:{i:02d}:00Z")
        ev: dict[str, object] = {
            "entity": "message", "operation": op, "external_id": m["id"],
            "parent": {"entity": "conversation", "external_id": conv_id},
            "source_sequence": i, "source_updated_at": ts,
        }
        if op == "redact":
            ev["payload"] = {"reason": "test-redaction"}
        elif op != "delete":
            pl: dict[str, object] = {"occurred_at": ts, "text": m["text"]}
            if "author" in m:
                pl["author"] = {"id": str(m["author"]).lower(), "name": str(m["author"])}
            if "links" in m:
                pl["links"] = m["links"]
            ev["payload"] = pl
        events.append(ev)
    _apply_events(settings, batch_id, events)


@pytest.mark.parametrize(
    ("note_count", "raw_count", "limit", "notes_match", "exp_notes", "exp_raw"),
    [(1, 7, 8, False, 1, 7), (20, 12, 20, True, 20, 8), (20, 2, 20, True, 20, 2), (5, 20, 20, True, 5, 15)],
)
def test_rerank_merge_preserves_full_note_window_and_appends_bounded_raw(
    tmp_path: Path, note_count: int, raw_count: int, limit: int, notes_match: bool, exp_notes: int, exp_raw: int,
) -> None:
    notes = [_note(f"note-{i}", f"The spring garden plan {i} lists seeds.") for i in range(note_count)]
    raws = [_old_message(f"msg-{i}", f"Spring retreat discussion message {i}.") for i in range(raw_count)]
    ids = _merge(tmp_path, "Which venue was chosen for the spring retreat?", notes, raws, limit=limit, notes_match=notes_match, for_rerank=True)
    assert [i for i in ids if i.startswith("note-")] == [f"note-{i}" for i in range(exp_notes)]
    assert sum(i.startswith("msg-") for i in ids) == exp_raw


@pytest.mark.parametrize("for_rerank", (False, True))
def test_exact_raw_merge_fills_free_places_with_non_exact_raw(tmp_path: Path, for_rerank: bool) -> None:
    notes = [_note("note-0", "General release notes for the harbour dock.")]
    raws = [
        _old_message("msg-exact", "PAY-311 fix deployed after the check."),
        _old_message("msg-1", "Follow-up chat about the dock timing."),
        _old_message("msg-2", "Another dock timing message without the ticket."),
    ]
    assert _merge(tmp_path, "PAY-311 dock timing", notes, raws, limit=4, for_rerank=for_rerank) == [
        "msg-exact", "note-0", "msg-1", "msg-2",
    ]


def test_exact_raw_hits_are_not_capped_at_rerank_extra_raw_max(tmp_path: Path) -> None:
    notes = [_note(f"note-{i}", f"General release plan {i}.") for i in range(16)]
    raws = [_old_message(f"msg-ex-{i}", f"PAY-311 update {i} deployed.") for i in range(12)]
    ids = _merge(tmp_path, "PAY-311 release", notes, raws, limit=20, for_rerank=True)
    assert [i for i in ids if i.startswith("msg-ex-")] == [f"msg-ex-{i}" for i in range(12)]
    assert len([i for i in ids if i.startswith("note-")]) == 16


def test_unqualified_low_vector_chat_noise_excluded_from_rerank_extras(tmp_path: Path) -> None:
    q = "Which venue was chosen for the spring retreat?"
    notes = [_note(f"note-{i}", f"Spring retreat venue plan {i} with logistics.") for i in range(20)]
    noise = [_old_message(f"noise-{i}", f"Unrelated kitchen lunch order chatter {i}.", score=0.25, evidence_class="burst") for i in range(10)]
    assert _merge(tmp_path, q, notes, noise, limit=20, for_rerank=True) == [f"note-{i}" for i in range(20)]
    qualified = [
        _old_message("raw-fts", "Unrelated lunch chatter matched via artifact FTS."),
        _old_message("raw-cov", "Brief note about the spring retreat schedule.", score=0.20, evidence_class="burst"),
        _old_message("raw-vec", "Unrelated wording with high semantic score.", score=0.55, evidence_class="burst"),
        _old_message("raw-exact", 'Confirming "spring retreat" in chat.', score=0.10, evidence_class="burst"),
    ]
    mixed = _merge(tmp_path, 'Which venue was chosen for the "spring retreat"?', notes, noise + qualified, limit=20, for_rerank=True)
    assert len(mixed) == 24 and {"raw-fts", "raw-cov", "raw-vec", "raw-exact"} <= set(mixed)
    assert not any(m.startswith("noise-") for m in mixed)
    free = _merge(tmp_path, q, notes[:14], noise, limit=20, for_rerank=True)
    assert free[:14] == [f"note-{i}" for i in range(14)] and len(free) == 20


def test_deduplicate_raw_hits_compares_complete_text_beyond_160_chars(tmp_path: Path) -> None:
    prefix = "Release log for the shipping console. " + ("Relevant information follows. " * 5)
    assert len(prefix) > 160
    first = _old_message("msg-90", prefix + "The motor controller is set to 90.")
    second = _old_message("msg-40", prefix + "The motor controller is set to 40.")
    first.parent_artifact_uri = second.parent_artifact_uri = "artifact://transcript/tr-1"
    merged = merge_artifact_evidence("What are the two motor controller settings?", None, [first, second], settings=_merge_settings(tmp_path), now=_NOW, limit=8)
    assert {hit.memory_id for hit in merged.results} == {"msg-90", "msg-40"}


def test_thread_excerpt_safety_exact_id_and_echo_isolation(tmp_path: Path) -> None:
    settings = _merge_settings(tmp_path)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    (settings.memory_root / "Dummy.md").write_text("---\nmemory_id: mem-dummy\ntitle: Dummy\nstatus: active\n---\n\nUnrelated.\n", encoding="utf-8")
    _apply_chat_batch(settings, "b-reply", "conv-gate", "Gate thread", [
        {"id": "m1", "author": "Nora", "text": "What did we decide about the orchard gate color?"},
        {"id": "m2", "author": "Caleb", "text": "Teal with a white trim.", "links": [{"relation": "reply-to", "target": {"entity": "message", "external_id": "m1"}}]},
        {"id": "m3", "author": "Alice", "text": "[ai-memory-bot] Internal echo summary about orchard gate color."},
        {"id": "m4", "author": "Nora", "text": "Also backup password: SampleValue9876 for shed."},
        {"id": "m5", "author": "Caleb", "text": "Old draft that gets redacted."},
        {"id": "m5", "author": "Caleb", "text": "", "operation": "redact", "occurred_at": "2026-06-05T09:07:00Z"},
        {"id": "m6", "author": "Caleb", "text": "Deleted draft that should not appear."},
        {"id": "m6", "author": "Caleb", "text": "", "operation": "delete", "occurred_at": "2026-06-05T09:08:00Z"},
    ])
    service = MemoryService(settings)
    assert service.sync().ok
    res = service.recall("What did we decide about the orchard gate color?", artifact_kind="message")
    assert len(res.evidence) == 1
    text = res.evidence[0].text
    assert "orchard gate color?" in text and "Teal with a white trim." in text
    assert all(bad not in text for bad in ("Internal echo summary", "[ai-memory-bot]", "Old draft", "Deleted draft"))
    assert "SampleValue9876" not in res.model_dump_json() and "[REDACTED_SECRET]" in text
    # Even without artifact_kind filter (with burst vectors), [ai-memory-bot] text never leaks.
    unfiltered = service.recall("orchard gate color")
    assert "[ai-memory-bot]" not in unfiltered.model_dump_json() and "Internal echo summary" not in unfiltered.model_dump_json()
    # Author filter restricts neighbors to that author only.
    by_author = service.recall("What did we decide about the orchard gate color?", artifact_kind="message", author_name="Nora")
    assert by_author.evidence and all("Teal with a white trim." not in item.text for item in by_author.evidence)
    # Exact lookup by URI or external_id with active Markdown index never expands neighbors.
    for lookup in (res.evidence[0].artifact_uri, "m1"):
        exact = service.recall(lookup)
        assert exact.evidence and "orchard gate color?" in exact.evidence[0].text
        assert "Teal with a white trim." not in exact.evidence[0].text


def test_meeting_scope_blocks_out_of_date_meeting_and_chat_reply_links(tmp_path: Path) -> None:
    settings = _merge_settings(tmp_path)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    _apply_events(settings, "b-meet", [
        {"entity": "meeting", "external_id": "mtg-old", "source_updated_at": "2026-01-10T10:00:00Z",
         "payload": {"title": "Old Mtg", "occurred_at": "2026-01-10T10:00:00Z", "text": ""}},
        {"entity": "transcript", "external_id": "tr-old", "parent": {"entity": "meeting", "external_id": "mtg-old"},
         "source_updated_at": "2026-01-10T10:00:00Z", "payload": {"title": "Old Tr", "occurred_at": "2026-01-10T10:00:00Z", "text": ""}},
        {"entity": "transcript-cue", "external_id": "cue-old", "parent": {"entity": "transcript", "external_id": "tr-old"},
         "source_sequence": 1, "source_updated_at": "2026-01-10T10:01:00Z",
         "payload": {"occurred_at": "2026-01-10T10:01:00Z", "author": {"id": "a", "name": "Alex"}, "text": "LEGACY_OLD_MEETING_SECRET"}},
        {"entity": "conversation", "external_id": "conv-x", "source_updated_at": "2026-06-05T09:00:00Z",
         "payload": {"title": "Side Chat", "occurred_at": "2026-06-05T09:00:00Z", "text": ""}},
        {"entity": "message", "external_id": "chat-leak", "parent": {"entity": "conversation", "external_id": "conv-x"},
         "source_sequence": 1, "source_updated_at": "2026-06-05T09:01:00Z",
         "payload": {"occurred_at": "2026-06-05T09:01:00Z", "author": {"id": "b", "name": "Bea"}, "text": "OUTSIDE_CHAT_LEAK"}},
        {"entity": "meeting", "external_id": "mtg-new", "source_updated_at": "2026-06-05T10:00:00Z",
         "payload": {"title": "New Mtg", "occurred_at": "2026-06-05T10:00:00Z", "text": ""}},
        {"entity": "transcript", "external_id": "tr-new", "parent": {"entity": "meeting", "external_id": "mtg-new"},
         "source_updated_at": "2026-06-05T10:00:00Z", "payload": {"title": "New Tr", "occurred_at": "2026-06-05T10:00:00Z", "text": ""}},
        {"entity": "transcript-cue", "external_id": "cue-new", "parent": {"entity": "transcript", "external_id": "tr-new"},
         "source_sequence": 1, "source_updated_at": "2026-06-05T10:01:00Z",
         "payload": {
             "occurred_at": "2026-06-05T10:01:00Z", "author": {"id": "a", "name": "Alex"},
             "text": "Confirmed harbor beacon calibration.",
             "links": [
                 {"relation": "reply-to", "target": {"entity": "transcript-cue", "external_id": "cue-old"}},
                 {"relation": "reply-to", "target": {"entity": "message", "external_id": "chat-leak"}},
             ],
         }},
    ], source="meeting")
    service = MemoryService(settings)
    assert service.sync().ok
    res = service.recall("harbor beacon calibration", artifact_kind="meeting", date_from="2026-06-01T00:00:00Z")
    assert res.evidence
    dumped = res.model_dump_json()
    assert "Confirmed harbor beacon calibration." in dumped
    assert "LEGACY_OLD_MEETING_SECRET" not in dumped
    assert "OUTSIDE_CHAT_LEAK" not in dumped


def test_reranker_and_fallback_preserve_note_and_chat_lead_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_memory_mcp.rerank import NullReranker, RerankerUnavailable

    class VenueOracle:
        name = "oracle"
        def score(self, query: str, documents: list[str]) -> list[float]:
            return [0.95 if "Pinecrest Hall" in doc else 0.2 for doc in documents]

    class BrokenReranker:
        name = "gte"
        def score(self, query: str, documents: list[str]) -> list[float]:
            raise RerankerUnavailable("offline")

    settings = _merge_settings(tmp_path)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    (settings.memory_root / "Retreat.md").write_text(
        "---\nmemory_id: mem-retreat\ntitle: Spring retreat venue\nstatus: active\n---\n\n"
        "# Spring retreat venue\n\nThe official spring retreat venue is Pinecrest Hall.\n",
        encoding="utf-8",
    )
    _apply_chat_batch(settings, "b-noise", "conv-noise", "Chat", [
        {"id": f"noise-{i}", "text": f"Random spring retreat venue chatter number {i} still undecided."}
        for i in range(12)
    ])
    service = MemoryService(settings)
    assert service.sync().ok
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: VenueOracle())
    res = service.recall("Which venue was chosen for the spring retreat?", limit=8)
    assert res.evidence[0].memory_id == "mem-retreat" and res.evidence[0].evidence_class == "distilled"
    # On RerankerUnavailable, chat-intent query at limit=1 matches reranker='none' order.
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: NullReranker())
    none_res = service.recall("what did chat say about the spring retreat venue?", limit=1)
    monkeypatch.setattr(MemoryService, "_reranker", lambda self: BrokenReranker())
    fb_res = service.recall("what did chat say about the spring retreat venue?", limit=1)
    assert [e.memory_id for e in fb_res.evidence] == [e.memory_id for e in none_res.evidence]
    assert fb_res.evidence[0].evidence_class != "distilled"


def test_excerpt_names_collapsed_matching_messages_only_and_preserves_note_support(
    tmp_path: Path,
) -> None:
    from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
    from ai_memory_mcp.artifacts.search import ArtifactSearch

    settings = _merge_settings(tmp_path)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    _apply_chat_batch(settings, "b-cite", "conv-cite", "Fruit chat", [
        {"id": "m-neighbor", "author": "Sam", "text": "Unrelated coffee chat before."},
        {"id": "m-ask", "author": "Nora", "text": "Where can I buy orchard pears this weekend?"},
        {"id": "m-reply", "author": "Caleb", "text": "Buy orchard pears at https://pears.example now.",
         "links": [{"relation": "reply-to", "target": {"entity": "message", "external_id": "m-ask"}}]},
        {"id": "m-late", "author": "Nora", "text": "Orchard pears backup: " + ("x" * 240)},
    ])
    ask_uri = artifact_uri("message", artifact_id("chat", "default", "message", "m-ask"))
    reply_uri = artifact_uri("message", artifact_id("chat", "default", "message", "m-reply"))
    neighbor_uri = artifact_uri("message", artifact_id("chat", "default", "message", "m-neighbor"))
    late_uri = artifact_uri("message", artifact_id("chat", "default", "message", "m-late"))
    (settings.memory_root / "PearNote.md").write_text(
        f"---\nmemory_id: mem-pear-note\ntitle: Pear supply note\nstatus: active\n"
        f"artifact_references:\n  - {reply_uri}\n---\n\n# Pear supply note\n\n"
        "The team keeps orchard pear supplier records.\n",
        encoding="utf-8",
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # Two matching messages collapse into one excerpt naming both, excluding non-matching neighbors.
    res = service.recall("Where can I buy orchard pears?", artifact_kind="message", author_name=None)
    assert len(res.evidence) == 1
    ev = res.evidence[0]
    assert ev.artifact_uri in {ask_uri, reply_uri}
    other_match = reply_uri if ev.artifact_uri == ask_uri else ask_uri
    assert other_match in ev.supporting_artifact_uris
    assert ev.artifact_uri not in ev.supporting_artifact_uris
    assert len(ev.supporting_artifact_uris) == len(set(ev.supporting_artifact_uris))
    # Every visible non-anchor row displayed in the excerpt keeps its own URI in supporting_artifact_uris.
    search = ArtifactSearch(settings)
    fts_hits = [h for h in search.search("Where can I buy orchard pears?", limit=10)]
    fts_excerpts, _ = search.build_excerpts(fts_hits, query="Where can I buy orchard pears?")
    assert len(fts_excerpts) == 1
    assert fts_excerpts[0].artifact_uri in {ask_uri, reply_uri}
    assert neighbor_uri in fts_excerpts[0].supporting_artifact_uris
    assert other_match in fts_excerpts[0].supporting_artifact_uris
    assert "Unrelated coffee chat" in fts_excerpts[0].text

    # Messages cut off by max_chars are NOT listed in supporting_artifact_uris.
    raw_hits = [h for h in search.search("orchard pears", limit=10) if h.external_id in {"m-ask", "m-reply", "m-late"}]
    raw_hits.sort(key=lambda h: {"m-ask": 0, "m-reply": 1, "m-late": 2}[h.external_id])
    excerpts, _ = search.build_excerpts(raw_hits, query="orchard pears", max_chars=160)
    ask_excerpt = next(h for h in excerpts if h.artifact_uri == ask_uri)
    assert reply_uri in ask_excerpt.supporting_artifact_uris
    assert late_uri not in ask_excerpt.supporting_artifact_uris
    assert "backup:" not in ask_excerpt.text

    # Distilled notes keep their existing artifact_references in supporting_artifact_uris.
    note_res = service.recall("mem-pear-note")
    assert note_res.evidence and note_res.evidence[0].supporting_artifact_uris == [reply_uri]

    # Merging an unexpanded exact-ID hit with an expanded FTS excerpt keeps shown's empty support list.
    exact_hit = _message("m-exact", "Single exact message text.").model_copy(
        update={"matched_identity": "TICKET-999", "score": 1.0, "supporting_artifact_uris": []}
    )
    expanded_hit = _message("m-exact", "Single exact message text.\nReply line.").model_copy(
        update={"score": 0.6, "supporting_artifact_uris": [reply_uri]}
    )
    merged = merge_artifact_evidence(
        "TICKET-999", None, [exact_hit, expanded_hit], settings=settings, now=_NOW, limit=5
    )
    assert len(merged.results) == 1
    assert merged.results[0].text == "Single exact message text."
    assert merged.results[0].supporting_artifact_uris == []
