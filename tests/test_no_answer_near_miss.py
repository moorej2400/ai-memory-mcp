"""Near-miss no-answer questions and the answer score.

A near-miss question names a subject that the memory knows, but asks for a
fact that no note states. Word overlap on the subject must not make such a
question look answered.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import retrieval
from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import build_index
from ai_memory_mcp.models import EvidencePacket, SearchHit
from ai_memory_mcp.retrieval import (
    _document_vocabulary,
    _unmatched_query_concepts,
    merge_artifact_evidence,
)
from ai_memory_mcp.service import MemoryService

NOTES = (
    (
        "People/Avery Stone.md",
        "person-avery-stone",
        "Avery Stone",
        "Owns [[Gantry]] and the release dashboards.\n\n"
        "## Contact\n\n"
        "- Time zone: Europe/Lisbon\n"
        "- Pager alias: `@pager-gantry`\n"
        "- Backup: Rowan Pike\n",
    ),
    (
        "Projects/Gantry/README.md",
        "proj-gantry-readme",
        "Gantry",
        "Gantry is the build queue.\n\n"
        "## Local Setup\n\n"
        "Run `make gantry-dev`. The local queue listens on port 7400.\n\n"
        "## Configuration\n\n"
        "The `worker_batch_size` setting defaults to 20.\n",
    ),
    # Distractors give the corpus a realistic semantic spread, so that one
    # note does not lead the semantic ranking only because it is the only
    # person note.
    (
        "People/Rowan Pike.md",
        "person-rowan-pike",
        "Rowan Pike",
        "Owns [[Spindle]].\n\n"
        "## Contact\n\n"
        "- Time zone: America/Denver\n"
        "- Pager alias: `@pager-spindle`\n"
        "- Backup: Avery Stone\n",
    ),
    (
        "Projects/Spindle/README.md",
        "proj-spindle-readme",
        "Spindle",
        "Spindle is the artifact cache.\n\n"
        "## Local Setup\n\n"
        "Run `make spindle-dev`. The local cache listens on port 7500.\n",
    ),
    (
        "Teams/Team Build.md",
        "team-build",
        "Team Build",
        "Members: [[Avery Stone]], [[Rowan Pike]].\n\n"
        "## Rota\n\n"
        "The rota hands over on Monday at 09:00 UTC.\n",
    ),
)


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


def _service(tmp_path: Path) -> MemoryService:
    vault = tmp_path / "vault"
    for relative, memory_id, title, body in NOTES:
        path = vault / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(
                (
                    "---",
                    f"memory_id: {memory_id}",
                    f"title: {title}",
                    "status: active",
                    "updated: 2026-07-20",
                    "---",
                    "",
                    f"# {title}",
                    "",
                    body,
                )
            ),
            encoding="utf-8",
        )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
    )
    build_index(settings, force=True)
    return MemoryService(settings)


NEAR_MISS_PAIRS = (
    # (question that the note answers, near-miss question, note)
    (
        "what is Avery Stone's pager alias?",
        "what is Avery Stone's phone number?",
        "person-avery-stone",
    ),
    (
        "what port does the local Gantry queue listen on?",
        # The person notes hold "time zone", the Gantry note does not.
        "what time zone does the Gantry build queue use?",
        "proj-gantry-readme",
    ),
)


@pytest.mark.parametrize(("answer", "near_miss", "memory_id"), NEAR_MISS_PAIRS)
def test_a_near_miss_question_is_not_answered(
    tmp_path: Path, answer: str, near_miss: str, memory_id: str
) -> None:
    packet = _service(tmp_path).engine.search(near_miss)
    assert packet.results[0].memory_id == memory_id
    assert packet.answer_status == "no_answer"
    score = packet.diagnostics["answerability"]["score"]
    assert score <= retrieval.ANSWER_SCORE_THRESHOLD


@pytest.mark.parametrize(("answer", "near_miss", "memory_id"), NEAR_MISS_PAIRS)
def test_the_answer_scores_above_the_near_miss_on_the_same_note(
    tmp_path: Path, answer: str, near_miss: str, memory_id: str
) -> None:
    service = _service(tmp_path)
    answered = service.engine.search(answer)
    missed = service.engine.search(near_miss)
    assert answered.results[0].memory_id == missed.results[0].memory_id == memory_id
    answered_parts = answered.diagnostics["answerability"]
    missed_parts = missed.diagnostics["answerability"]
    assert answered_parts["idf_coverage"] > missed_parts["idf_coverage"]
    assert answered_parts["score"] > missed_parts["score"]


def test_the_threshold_decides_the_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    answer, near_miss, _ = NEAR_MISS_PAIRS[0]
    low = service.engine.search(near_miss).diagnostics["answerability"]["score"]
    high = service.engine.search(answer).diagnostics["answerability"]["score"]
    monkeypatch.setattr(retrieval, "ANSWER_SCORE_THRESHOLD", (low + high) / 2)
    assert service.engine.search(answer).answer_status == "answered"
    assert service.engine.search(near_miss).answer_status == "no_answer"


def test_the_score_and_its_parts_are_in_the_top_hit_signals(tmp_path: Path) -> None:
    packet = _service(tmp_path).engine.search(NEAR_MISS_PAIRS[0][0])
    parts = packet.diagnostics["answerability"]
    signals = packet.results[0].signals
    for name in ("score", "idf_coverage", "title_idf_coverage", "margin"):
        assert signals[f"answer_{name}"] == parts[name]
    expected = (
        parts["idf_coverage"]
        + retrieval.ANSWER_TITLE_WEIGHT * parts["title_idf_coverage"]
        + retrieval.ANSWER_MARGIN_WEIGHT * max(0.0, parts["margin"])
    )
    assert parts["score"] == pytest.approx(expected, abs=1e-5)
    assert parts["threshold"] == retrieval.ANSWER_SCORE_THRESHOLD


def test_a_rare_term_weighs_more_than_a_common_term() -> None:
    assert retrieval._bm25_plus_idf(100, 90) < retrieval._bm25_plus_idf(100, 2)
    # No note can hold a term that no note holds, so it has no weight.
    assert retrieval._bm25_plus_idf(100, 0) == 0.0
    assert retrieval._bm25_plus_idf(100, 1) > 0.0
    idf = {"common": 0.1, "rare": 2.0}
    assert retrieval._idf_coverage(idf, {"common"}, set()) == pytest.approx(0.1 / 2.1)
    assert retrieval._idf_coverage(idf, {"rare"}, set()) == pytest.approx(2.0 / 2.1)
    assert retrieval._idf_coverage({}, {"rare"}, set()) == 0.0


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("HAL-204", ["hal-204"]),
        ("what changed in tessera v3.9?", ["v3.9"]),
        ("what does error E_TURBINE_STALL mean?", ["e_turbine_stall"]),
        ("open config/quillon/crawler.yaml", ["config/quillon/crawler.yaml"]),
        ("what changed in release 2026.12?", ["2026.12"]),
        ("who owns the follow-up, e.g. the review?", []),
        ("what is the port for the android 12 build?", []),
        # Everyday prose that only looks like an identifier.
        ("who owns the CI/CD pipeline?", []),
        ("is the volume read/write?", []),
        ("which A/B test won?", []),
        ("do we use blue/green deploys?", []),
        ("does it need a key and/or a token?", []),
        ("is the desk staffed 24/7?", []),
        ("is the file UTF-8?", []),
        ("which hash, SHA-256?", []),
        ("who handles tier-1 support?", []),
        ("who came 1st, 2nd, and 3rd?", []),
        ("what is the 95th percentile?", []),
        ("does the job time out after 30s?", []),
        ("is the budget 100ms per call?", []),
        ("does the cache hold 2GB?", []),
        ("is the standup at 3pm?", []),
        ("what are the Q3 goals?", []),
        ("does the job start at 09:00?", []),
        ("what is the p99 latency?", []),
        ("who is the 3rd-party vendor for the 24-hour desk?", []),
        # Identifiers that an earlier rule missed.
        ("what changed in 1.2.3?", ["1.2.3"]),
        ("what changed in release 2.0?", ["2.0"]),
        ("does it run on python 3.9?", ["3.9"]),
        ("who closed #123?", ["#123"]),
        ("what happened on 2026-08-01?", ["2026-08-01"]),
        ("who merged PR #42?", ["pr #42"]),
        ("who merged PR#42 and hal-204?", ["pr#42", "hal-204"]),
    ],
)
def test_formal_identifiers_of_a_query(query: str, expected: list[str]) -> None:
    assert retrieval._formal_identifiers(query) == expected


@pytest.mark.parametrize(
    ("identifier", "text", "present"),
    [
        ("pr #42", "Merged in PR 42 last week.", True),
        ("pr #42", "Merged in PR#42.", True),
        ("pr #42", "Merged in pull request #42.", True),
        ("pr #42", "See #42 for the diff.", True),
        ("pr #42", "Merged in PR 421.", False),
        ("#123", "Issue 123 is closed.", True),
        ("#123", "Issue 1234 is closed.", False),
        ("v2.3", "Release 2.3 adds a flag.", True),
        ("2.3", "Release v2.3 adds a flag.", True),
        ("2026-08-01", "The change shipped on 2026-08-01.", True),
        ("2026-08-01", "The change shipped on 2026-08-02.", False),
    ],
)
def test_a_formal_identifier_matches_its_common_forms(
    identifier: str, text: str, present: bool
) -> None:
    assert retrieval._formal_identifier_present(identifier, text.casefold()) is present


def test_an_absent_formal_identifier_vetoes_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A threshold below every score isolates the veto.
    monkeypatch.setattr(retrieval, "ANSWER_SCORE_THRESHOLD", -1.0)
    service = _service(tmp_path)
    present = service.engine.search("what is the worker_batch_size default?")
    assert present.answer_status == "answered"
    assert present.diagnostics["answerability"]["unmatched_identifiers"] == []
    absent = service.engine.search("what is the worker_batch_size default in v9.1?")
    assert absent.results[0].memory_id == "proj-gantry-readme"
    assert absent.answer_status == "no_answer"
    assert absent.diagnostics["answerability"]["unmatched_identifiers"] == ["v9.1"]


def test_an_exact_phrase_answers_below_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retrieval, "ANSWER_SCORE_THRESHOLD", 99.0)
    packet = _service(tmp_path).engine.search('"the local queue listens on port 7400"')
    assert packet.results[0].memory_id == "proj-gantry-readme"
    assert packet.diagnostics["answerability"]["exact"] is True
    assert packet.answer_status == "answered"


def test_a_long_phrase_without_quotes_uses_the_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # More than three plain words can be a question without a mark, so the
    # exact phrase match keeps rank 1 but does not answer alone.
    monkeypatch.setattr(retrieval, "ANSWER_SCORE_THRESHOLD", 99.0)
    packet = _service(tmp_path).engine.search("the local queue listens on port 7400")
    assert packet.results[0].memory_id == "proj-gantry-readme"
    assert packet.answer_status == "no_answer"


def test_the_answer_score_does_not_change_the_ranking_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The raw band order uses the ranking status, so the threshold must not
    # change it.
    service = _service(tmp_path)
    query = NEAR_MISS_PAIRS[0][0]
    before = service.engine.search(query).diagnostics["ranking_answer_status"]
    monkeypatch.setattr(retrieval, "ANSWER_SCORE_THRESHOLD", 99.0)
    after = service.engine.search(query).diagnostics["ranking_answer_status"]
    assert before == after


# ---------------------------------------------------------------------------
# The packet status describes the first result
# ---------------------------------------------------------------------------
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


def _answered_note(memory_id: str, text: str) -> SearchHit:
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


def _merge(tmp_path: Path, query: str, notes: list[SearchHit], raws: list[ArtifactSearchHit]):
    return merge_artifact_evidence(
        query,
        EvidencePacket(query=query, answer_status="answered", results=notes, plan={}, diagnostics={}),
        raws,
        settings=_merge_settings(tmp_path),
        now=_NOW,
        limit=5,
    )


def test_a_wrong_raw_lead_does_not_take_the_status_of_a_lower_note(tmp_path: Path) -> None:
    # The query asks for a message. A message on the same topic leads, but
    # it does not answer the question. The answered note is at rank 2.
    merged = _merge(
        tmp_path,
        "what did Sam say in chat about the gantry queue port?",
        [_answered_note("proj-gantry", "The local gantry queue listens on port 7400.")],
        [_message("msg-lunch", "Gantry queue standup moved, lunch after.")],
    )
    assert merged.results[0].evidence_class == "raw"
    assert merged.results[1].memory_id == "proj-gantry"
    assert merged.answer_status == "no_answer"


def test_an_answered_note_at_rank_one_keeps_the_status(tmp_path: Path) -> None:
    # The message shares no topic term, so the note leads.
    merged = _merge(
        tmp_path,
        "what was said in chat about the gantry queue port?",
        [_answered_note("proj-gantry", "The local gantry queue listens on port 7400.")],
        [_message("msg-plants", "Can somebody water the plants this weekend?")],
    )
    assert merged.results[0].memory_id == "proj-gantry"
    assert merged.answer_status == "answered"


def test_an_exact_raw_lead_is_answered(tmp_path: Path) -> None:
    merged = _merge(
        tmp_path,
        "GNT-512",
        [_answered_note("proj-gantry", "The local gantry queue listens on port 7400.")],
        [_message("msg-ticket", "GNT-512 is fixed in the next build.")],
    )
    assert merged.results[0].evidence_class == "raw"
    assert merged.answer_status == "answered"


def test_an_exact_raw_lead_without_a_query_identifier_is_not_answered(
    tmp_path: Path,
) -> None:
    # The message matches HAL-204 exactly, but it does not name v9.1. The
    # identifier veto applies to a raw first result as to a note.
    query = "what changed for HAL-204 in v9.1?"
    notes = [_answered_note("proj-gantry", "The local gantry queue listens on port 7400.")]
    merged = _merge(tmp_path, query, notes, [_message("msg-hal", "HAL-204 is fixed.")])
    assert merged.results[0].evidence_class == "raw"
    assert merged.answer_status == "no_answer"
    answerability = merged.diagnostics["answerability"]
    assert answerability["first_result"] == "raw"
    assert answerability["decision"] == "identifier_veto"
    assert answerability["unmatched_identifiers"] == ["v9.1"]
    # A question with an exact raw match stays a lead.
    merged = _merge(
        tmp_path, query, notes, [_message("msg-hal", "HAL-204 is fixed in v9.1.")]
    )
    assert merged.answer_status == "no_answer"
    assert merged.diagnostics["answerability"]["decision"] == "raw_lead"
    # A lookup with an exact raw match answers.
    lookup = "HAL-204 v9.1 fix"
    merged = _merge(
        tmp_path, lookup, notes, [_message("msg-hal", "HAL-204 is fixed in v9.1.")]
    )
    assert merged.answer_status == "answered"
    assert merged.diagnostics["answerability"]["decision"] == "exact"
    assert merged.diagnostics["answerability"]["unmatched_identifiers"] == []


def test_raw_hits_stay_as_leads_when_the_answer_score_says_no_answer(
    tmp_path: Path,
) -> None:
    # The older ranking status says answered, so the band order keeps the
    # notes first. The answer score says no_answer, so the raw hits stay in
    # the list as leads after the notes.
    query = "how does the gantry queue pick a port?"
    note = _answered_note("proj-gantry", "The local gantry queue listens on port 7400.")
    message = _message("msg-port", "The gantry queue port comes from the config file.")
    message.occurred_at = datetime(2026, 7, 1, tzinfo=timezone.utc)

    def merged(answer_status: str):
        return merge_artifact_evidence(
            query,
            EvidencePacket(
                query=query,
                answer_status=answer_status,
                results=[note],
                plan={},
                diagnostics={"ranking_answer_status": "answered"},
            ),
            [message],
            settings=_merge_settings(tmp_path),
            now=_NOW,
            limit=5,
        )

    answered = merged("answered")
    assert [hit.evidence_class for hit in answered.results] == ["distilled"]
    leads = merged("no_answer")
    assert [hit.evidence_class for hit in leads.results] == ["distilled", "raw"]
    assert leads.answer_status == "no_answer"
    assert leads.diagnostics["answerability"]["first_result"] == "markdown"


def test_a_word_that_no_note_holds_has_no_weight(tmp_path: Path) -> None:
    # No note holds "kubernetes" or "namespace". Such a word cannot tell an
    # answer from a near miss, so the IDF coverage ignores it. The answer
    # score then rests on the other words, the title, and the margin.
    engine = _service(tmp_path).engine
    idf = engine._query_term_idf(["kubernetes", "namespace", "gantry", "queue"])
    assert idf["kubernetes"] == idf["namespace"] == 0.0
    assert idf["gantry"] > 0.0 and idf["queue"] > 0.0
    tokens, stems = _document_vocabulary("Gantry is the build queue.")
    assert retrieval._idf_coverage(idf, tokens, stems) == pytest.approx(1.0)


def test_one_note_in_scope_gets_no_margin(tmp_path: Path) -> None:
    # Without a runner-up, the margin is 0. The score of the only note is
    # then its coverage, not its coverage plus its full fusion score.
    service = _service(tmp_path)
    packet = service.engine.search(
        "what time zone does the Gantry build queue use?",
        scope=retrieval.ScopeFilter(path_prefix="Projects/Gantry"),
    )
    assert {hit.memory_id for hit in packet.results} == {"proj-gantry-readme"}
    parts = packet.diagnostics["answerability"]
    assert parts["margin"] == 0.0
    assert parts["score"] == pytest.approx(
        parts["idf_coverage"] + retrieval.ANSWER_TITLE_WEIGHT * parts["title_idf_coverage"],
        abs=1e-5,
    )
    assert packet.answer_status == "no_answer"


def test_an_exact_match_does_not_read_document_frequencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)

    def fail(self, terms):
        raise AssertionError("the exact path must not read document frequencies")

    monkeypatch.setattr(retrieval.RetrievalEngine, "_query_term_idf", fail)
    packet = service.engine.search('"the local queue listens on port 7400"')
    assert packet.diagnostics["answerability"]["exact"] is True
    assert packet.diagnostics["answerability"]["score"] is None
    assert packet.answer_status == "answered"


def test_document_frequencies_count_active_notes_by_light_stem(tmp_path: Path) -> None:
    service = _service(tmp_path)
    engine = service.engine
    with engine.index.connection() as connection:
        frequencies = engine._document_frequencies(
            connection, ["listen", "listens", "rota", "absentword", "pager"]
        )
    # Five active notes. "listens" and "listen" share a light stem, so both
    # count the two notes that say "listens".
    assert frequencies[""] == 5
    assert frequencies["listen"] == frequencies["listens"] == 2
    assert frequencies["rota"] == 1
    assert frequencies["absentword"] == 0
    assert frequencies["pager"] == 2


def test_cached_document_frequencies_do_not_open_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _service(tmp_path).engine
    first = engine._query_term_idf(["gantry", "port"])
    monkeypatch.setattr(
        type(engine.index),
        "connection",
        lambda self: (_ for _ in ()).throw(AssertionError("index opened")),
    )
    assert engine._query_term_idf(["port", "gantry"]) == first
    assert engine._query_term_idf(["port"])["port"] == first["port"]


def test_archived_notes_do_not_count_in_document_frequencies(tmp_path: Path) -> None:
    service = _service(tmp_path)
    archived = tmp_path / "vault" / "Archive" / "Old Gantry.md"
    archived.parent.mkdir(parents=True, exist_ok=True)
    archived.write_text(
        "---\nmemory_id: old-gantry\ntitle: Old Gantry\nstatus: archived\n---\n\n"
        "# Old Gantry\n\nThe old gantry queue listens on port 7300.\n",
        encoding="utf-8",
    )
    build_index(service.settings, force=True)
    engine = MemoryService(service.settings).engine
    with engine.index.connection() as connection:
        frequencies = engine._document_frequencies(connection, ["gantry"])
    assert frequencies[""] == 5
    with engine.index.connection() as connection:
        total = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    assert total == 6
