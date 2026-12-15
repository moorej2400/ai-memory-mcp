"""The exact reason of a raw result comes from the text that the result shows."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.config import Settings
from ai_memory_mcp.retrieval import merge_artifact_evidence, rerank_answer_status

NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)
URI = "artifact://message/msg-1"


def _record(text: str, score: float, evidence_class: str, **extra) -> ArtifactSearchHit:
    return ArtifactSearchHit(
        artifact_id="msg-1", artifact_uri=URI, entity="message", source="chat-source",
        source_instance="workspace", external_id="chat:msg-1", text=text, score=score,
        occurred_at=datetime(2026, 8, 30, tzinfo=timezone.utc),
        evidence_class=evidence_class,  # type: ignore[arg-type]
        **extra,
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_root=tmp_path / "vault", state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json", embedding_provider="hashed",
        artifact_db=tmp_path / "a.sqlite3", artifact_objects_dir=tmp_path / "o",
        artifact_backup_dir=tmp_path / "b",
    )


def test_the_reason_and_the_shown_text_come_from_one_record(tmp_path: Path) -> None:
    records = [
        _record("the deploy window moved to Friday", 0.5, "raw"),
        _record("the deploy window notes from the call", 0.9, "burst"),
        _record("HAL-204 moved the deploy window", 0.6, "raw"),
    ]
    packet = merge_artifact_evidence(
        "HAL-204", None, records, settings=_settings(tmp_path), now=NOW, limit=3
    )
    top = packet.results[0]
    exact = any(reason.startswith("exact") for reason in top.reasons)
    assert exact == ("HAL-204" in top.text)


def test_the_shown_title_comes_from_the_record_of_the_reason(tmp_path: Path) -> None:
    # The burst and the raw record share a URI but not a title.
    records = [
        _record("the window moved", 0.9, "raw", title="message"),
        _record("the window notes", 0.5, "burst", title="deploy window"),
    ]
    packet = merge_artifact_evidence(
        '"deploy window"', None, records, settings=_settings(tmp_path), now=NOW, limit=3
    )
    top = packet.results[0]
    assert "exact phrase" in top.reasons
    assert "deploy window" in f"{top.title}\n{top.text}"


def test_the_highest_score_shows_its_text_without_an_exact_match(tmp_path: Path) -> None:
    records = [
        _record("the deploy window moved", 0.9, "raw", title="first"),
        _record("the deploy window notes", 0.5, "burst", title="second"),
        _record("the deploy window plan", 0.7, "raw", title="third"),
    ]
    packet = merge_artifact_evidence(
        "window plan owner", None, records, settings=_settings(tmp_path), now=NOW, limit=3
    )
    top = packet.results[0]
    assert (top.title, top.text) == ("first", "the deploy window moved")
    assert not any(reason.startswith("exact") for reason in top.reasons)


@pytest.mark.parametrize("burst", (False, True))
def test_a_provider_alias_answers_a_lookup(tmp_path: Path, burst: bool) -> None:
    # The identity lookup matched a provider alias of the artifact. The
    # alias is not in the text, but it names the artifact exactly, so the
    # identifier rule must not reject it.
    records = [_record("window moved", 0.4, "raw", matched_identity="ALIAS-77")]
    if burst:
        records.insert(0, _record("the deploy window notes", 0.8, "burst"))
    packet = merge_artifact_evidence(
        "ALIAS-77", None, records, settings=_settings(tmp_path), now=NOW, limit=3
    )
    assert "exact identifier" in packet.results[0].reasons
    assert packet.diagnostics["answerability"]["decision"] == "exact"
    assert packet.answer_status == "answered"
    status, details = rerank_answer_status(
        "ALIAS-77", packet.results, "gte",
        first_stage_status="answered", first_stage_top=packet.results[0],
    )
    assert (status, details["decision"]) == ("answered", "exact")


@pytest.mark.parametrize(
    ("query", "evidence_class"), (('"deploy window"', "burst"), ('"window moved"', "raw"))
)
def test_the_evidence_class_names_the_record_of_the_shown_text(
    tmp_path: Path, query: str, evidence_class: str
) -> None:
    records = [
        _record("the window moved", 0.9, "raw", title="message"),
        _record("the window notes", 0.5, "burst", title="deploy window"),
    ]
    packet = merge_artifact_evidence(
        query, None, records, settings=_settings(tmp_path), now=NOW, limit=3
    )
    top = packet.results[0]
    shown = {"burst": records[1], "raw": records[0]}[evidence_class]
    assert (top.text, top.title, top.evidence_class) == (
        shown.text, shown.title, evidence_class
    )
