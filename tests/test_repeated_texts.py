"""Copies of one text do not fill the protected places, but lists and rules stay."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp import retrieval
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import MemorySource, Settings
from ai_memory_mcp.models import SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.text import HEADING_RE, normalized_text

RULE = "Never deploy on a Friday after 15:00."


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    vault, state = tmp_path / "vault", tmp_path / "state"
    vault.mkdir()
    result = Settings(
        memory_root=vault, state_dir=state, graph_path=state / "graph.json",
        embedding_provider="hashed", reranker="none", model_host="off",
        audit_logging_enabled=False, log_dir=tmp_path / "logs",
        artifact_db=state / "artifacts.sqlite3", artifact_objects_dir=state / "objects",
        artifact_backup_dir=state / "backups",
    )
    migrate_artifact_db(result)
    return result


def _write(folder: Path, name: str, title: str, body: str, status: str = "active") -> None:
    (folder / f"{name}.md").write_text(
        f"---\nschema_version: 2\nmemory_id: mem-{name}\ntitle: {title}\ntype: memory\n"
        f"status: {status}\ncreated: 2026-01-01\nupdated: 2026-02-01\n---\n\n# {title}\n\n{body}\n",
        encoding="utf-8",
    )


def _recall(settings: Settings, query: str, limit: int = 5) -> list[str]:
    return [item.memory_id for item in MemoryService(settings).recall(query, limit=limit).evidence]


def _sync(settings: Settings) -> None:
    assert MemoryService(settings).sync().ok


def test_a_list_stays_complete_when_other_notes_name_the_same_person(settings: Settings) -> None:
    owners = {f"mem-owner-{i}" for i in range(5)}
    for i in range(5):
        _write(settings.memory_root, f"owner-{i}", f"Part{i} service", "## Owner\n\nKim Reyes")
        _write(settings.memory_root, f"sync-{i}", f"Weekly sync {i}", f"Kim Reyes joined weekly sync {i} about topic {i}.")
    _sync(settings)
    assert set(_recall(settings, "Which services does Kim Reyes own?")) == owners


def test_a_rule_in_many_notes_stays_first(settings: Settings) -> None:
    for i in range(25):
        _write(settings.memory_root, f"handbook-{i}", f"Handbook {i}", f"## Deploy rule\n\n{RULE}")
    for i in range(5):
        _write(settings.memory_root, f"social-{i}", f"Social {i}", f"We will celebrate the deploy on Friday with lunch {i}.")
    _sync(settings)
    assert _recall(settings, "When can we deploy on a Friday?")[0].startswith("mem-handbook")


@pytest.mark.parametrize("kind", ["hidden", "superseded"])
def test_notes_that_the_request_cannot_see_do_not_change_the_order(
    settings: Settings, tmp_path: Path, kind: str
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    settings = replace(settings, retrieval_sources=(MemorySource(source_id="other", root=other),))
    text = "## Rule\n\nShared text."
    _write(settings.memory_root, "policy", "Alpha policy", text)
    _write(settings.memory_root, "noise", "Noise", "A long note about many things that also names alpha one time.")
    _sync(settings)
    alone = _recall(settings, "alpha")
    assert alone[0] == "mem-policy"
    for i in range(21):
        _write(other, f"copy-{i}", f"Copy {i}", text, "superseded" if kind == "superseded" else "active")
    _sync(settings)
    seen = replace(settings, hidden_paths=(other,)) if kind == "hidden" else settings
    assert _recall(seen, "alpha") == alone


def _window(query: str, copy_text: str) -> list[str]:
    """Return the reranker window of 10 places for 10 copies and 10 other passages.

    The vectors rank the copies first. The other passages have better total scores,
    except other-0, which only a protected place can bring into the window.
    """
    copies = [("copy", i, copy_text, i + 1, 0.4) for i in range(10)]
    others = [("other", i, f"Distinct text {i}", i + 11, 0.1 if i == 0 else 0.9) for i in range(10)]
    hits = [
        SearchHit(
            memory_id=f"{kind}-{i}", source_id="core", path=f"core/{kind}-{i}.md", title=f"{kind} {i}",
            heading="", text=text, score=score, ranks={"semantic": rank}, segment_id=f"{kind}-{i}:0",
        )
        for kind, i, text, rank, score in copies + others
    ]
    window = RetrievalEngine._rerank_hits(
        query, hits, 10, datetime(2026, 6, 1, tzinfo=timezone.utc), for_reranker=True
    )
    return [hit.memory_id for hit in window]


def test_copies_of_a_template_text_do_not_fill_the_protected_places() -> None:
    window = _window("pump pressure", "## Pump\nNothing  was recorded.")
    assert [name for name in window if name.startswith("copy")] == ["copy-0"]
    assert "other-0" in window


def test_copies_that_hold_a_query_term_keep_the_protected_places() -> None:
    window = _window("who owns the pump, Kim Reyes?", "## Owner\nKim Reyes")
    assert sum(name.startswith("copy") for name in window) == 7


def test_the_text_work_stops_when_the_protected_places_are_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: list[str] = []
    without_heading: list[str] = []

    class Heading:
        def sub(self, new: str, text: str, count: int = 0) -> str:
            without_heading.append(text)
            return HEADING_RE.sub(new, text, count=count)

    monkeypatch.setattr(retrieval, "normalized_text", lambda t: compared.append(t) or normalized_text(t))
    monkeypatch.setattr(retrieval, "HEADING_RE", Heading())
    # Each copy holds a query term, so the first seven copies fill the quota.
    _window("who owns the pump, Kim Reyes?", "## Owner\nKim Reyes")
    assert compared == ["## Owner\nKim Reyes"] * 7
    # The first copy has no earlier text to repeat.
    assert len(without_heading) == 6
