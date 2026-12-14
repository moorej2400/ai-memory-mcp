"""Near-miss no-answer questions.

A near-miss question names a subject that the memory knows, but asks for a
fact that no note states. Word overlap on the subject must not make such a
question look answered.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp import retrieval
from ai_memory_mcp.config import Settings
from ai_memory_mcp.index import build_index
from ai_memory_mcp.retrieval import _document_vocabulary, _unmatched_query_concepts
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


@pytest.mark.parametrize(
    "query",
    [
        "what is Avery Stone's phone number?",
        "which Kubernetes namespace does Gantry run in?",
    ],
)
def test_a_near_miss_question_is_not_answered(tmp_path: Path, query: str) -> None:
    service = _service(tmp_path)
    packet = service.engine.search(query)
    assert packet.answer_status == "no_answer", packet.results[0].memory_id
    assert packet.diagnostics["unmatched_query_concepts"]


def test_the_rule_is_what_rejects_the_near_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the rule, word overlap on the subject answers the question.
    service = _service(tmp_path)
    query = "what is Avery Stone's phone number?"
    monkeypatch.setattr(retrieval, "_unmatched_query_concepts", lambda *args: [])
    assert service.engine.search(query).answer_status == "answered"


@pytest.mark.parametrize(
    ("query", "memory_id"),
    [
        ("what is Avery Stone's pager alias?", "person-avery-stone"),
        ("what port does the local Gantry queue listen on?", "proj-gantry-readme"),
    ],
)
def test_a_question_that_the_note_answers_stays_answered(
    tmp_path: Path, query: str, memory_id: str
) -> None:
    service = _service(tmp_path)
    packet = service.engine.search(query)
    assert packet.answer_status == "answered"
    assert packet.results[0].memory_id == memory_id
    assert packet.diagnostics["unmatched_query_concepts"] == []
