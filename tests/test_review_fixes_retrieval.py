"""Regression tests for retrieval ranking and feedback safety review findings."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.models import ArtifactSearchHit
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import (
    compute_feedback_adjustment,
    load_feedback_rollups,
    record_feedback,
)
from ai_memory_mcp.index import build_index
from ai_memory_mcp.models import EvidencePacket, SearchHit
from ai_memory_mcp.retrieval import RetrievalEngine, merge_artifact_evidence
from ai_memory_mcp.server import create_server

NOW = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    base = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )
    return dataclasses.replace(base, **overrides)


def _write_note(
    vault: Path,
    relative_path: str,
    *,
    memory_id: str,
    title: str,
    body: str,
    updated: str = "2026-01-02",
    extra: list[str] | None = None,
) -> Path:
    path = vault / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {title}",
        "type: memory",
        "status: active",
        "created: 2026-01-01",
        f"updated: {updated}",
        *(extra or []),
        "---",
        "",
        f"# {title}",
        "",
        body.strip(),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _hit(packet: EvidencePacket, memory_id: str) -> SearchHit:
    return next(h for h in packet.results if h.memory_id == memory_id)


# --- Finding 1: feedback is logged but has zero ranking weight by default ---


def test_feedback_ranking_disabled_by_default_but_still_recorded(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    assert settings.feedback_ranking_enabled is False
    _write_note(
        settings.memory_root,
        "Notes/Alpha Cache.md",
        memory_id="mem-alpha-cache",
        title="Alpha Cache",
        body="Default cache ttl is 300 seconds for alpha responses.",
    )
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 300 seconds for beta responses.",
    )
    build_index(settings, force=True)
    record_feedback(
        settings,
        target_id="mem-alpha-cache",
        outcome="validated",
        evidence="src/cache/config.py:42",
        session_id="sess-1",
    )
    record_feedback(
        settings,
        target_id="mem-beta-cache",
        outcome="contradicted",
        evidence="src/cache/config.py:99",
    )
    rollups = load_feedback_rollups(settings)
    assert rollups[("mem-alpha-cache", "")].validated_episodes == 1
    assert rollups[("mem-beta-cache", "")].status == "contradicted"

    packet = RetrievalEngine(settings).search("default cache ttl 300 seconds", limit=5)
    for memory_id in ("mem-alpha-cache", "mem-beta-cache"):
        hit = _hit(packet, memory_id)
        assert hit.signals.get("feedback_delta", 0.0) == 0.0
        assert "verified by feedback" not in hit.reasons
        assert "flagged by feedback" not in hit.reasons

    enabled = dataclasses.replace(settings, feedback_ranking_enabled=True)
    boosted = RetrievalEngine(enabled).search("default cache ttl 300 seconds", limit=5)
    assert _hit(boosted, "mem-alpha-cache").signals["feedback_delta"] > 0.0
    assert _hit(boosted, "mem-beta-cache").signals["feedback_delta"] < 0.0


def test_compute_feedback_adjustment_defaults_to_disabled(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    rollup = record_feedback(
        settings,
        target_id="mem-any",
        outcome="contradicted",
        evidence="ci/run-17.log",
    )
    assert compute_feedback_adjustment(rollup, relevance_score=0.9) == (0.0, [])
    delta, _ = compute_feedback_adjustment(rollup, relevance_score=0.9, enabled=True)
    assert delta < 0.0


def test_feedback_ranking_env_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("AI_MEMORY_FEEDBACK_RANKING_ENABLED", "true")
    assert Settings.from_env().feedback_ranking_enabled is True
    monkeypatch.setenv("AI_MEMORY_FEEDBACK_RANKING_ENABLED", "false")
    assert Settings.from_env().feedback_ranking_enabled is False


def test_feedback_superseded_redirect_respects_ranking_flag(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Old Guidance.md",
        memory_id="mem-old-guide",
        title="Old Guidance",
        body="Legacy velvet token expiry is 12 hours.",
    )
    _write_note(
        settings.memory_root,
        "Notes/New Guidance.md",
        memory_id="mem-new-guide",
        title="New Guidance",
        body="Modern session lifecycle uses rotating credentials.",
    )
    build_index(settings, force=True)
    record_feedback(
        settings,
        target_id="mem-old-guide",
        outcome="superseded",
        superseded_by="mem-new-guide",
        evidence="docs/changelog.md:3",
    )
    off = RetrievalEngine(settings).search("Legacy velvet token expiry", limit=3)
    assert off.results[0].memory_id == "mem-old-guide"
    on = RetrievalEngine(
        dataclasses.replace(settings, feedback_ranking_enabled=True)
    ).search("Legacy velvet token expiry", limit=3)
    assert on.results[0].memory_id == "mem-new-guide"


# --- Finding 2: the MCP tool cannot pin or unpin ---


def test_mcp_memory_feedback_cannot_pin_even_with_actor_user(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Auth Service.md",
        memory_id="mem-auth-svc",
        title="Auth Service",
        body="Access tokens expire in 15 minutes.",
    )
    build_index(settings, force=True)
    fb_tool = create_server(settings)._tool_manager._tools["memory_feedback"].fn

    for signal in ("pin", "unpin"):
        with pytest.raises(ValueError, match="ai-memory-pin"):
            fb_tool(memory_id="mem-auth-svc", signal=signal, reason="x", actor="user")
        with pytest.raises(ValueError, match="ai-memory-pin"):
            fb_tool(
                items=[
                    {
                        "memory_id": "mem-auth-svc",
                        "signal": signal,
                        "reason": "x",
                        "actor": "user",
                    }
                ]
            )
    assert ("mem-auth-svc", "") not in load_feedback_rollups(settings)

    # Agent feedback through MCP is always recorded as actor 'agent'.
    fb_tool(
        memory_id="mem-auth-svc",
        signal="used",
        reason="answered a question",
        actor="user",
    )
    journal = (settings.state_dir / "feedback.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["actor"] for line in journal.splitlines()] == ["agent"]


def test_pin_cli_is_the_user_only_pin_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ai_memory_mcp import cli

    settings = _settings(tmp_path)
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(sys, "argv", ["ai-memory-pin", "mem-auth-svc"])
    cli.pin_main()
    assert load_feedback_rollups(settings)[("mem-auth-svc", "")].pinned is True
    monkeypatch.setattr(sys, "argv", ["ai-memory-pin", "--unpin", "mem-auth-svc"])
    cli.pin_main()
    assert load_feedback_rollups(settings)[("mem-auth-svc", "")].pinned is False


def test_pin_cli_entry_point_is_declared() -> None:
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'ai-memory-pin = "ai_memory_mcp.cli:pin_main"' in pyproject


# --- Finding 3: superseded requires an existing successor ---


def test_superseded_requires_existing_successor(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Old Guidance.md",
        memory_id="mem-old-guide",
        title="Old Guidance",
        body="Legacy guidance.",
    )
    _write_note(
        settings.memory_root,
        "Notes/New Guidance.md",
        memory_id="mem-new-guide",
        title="New Guidance",
        body="Modern guidance.",
    )
    build_index(settings, force=True)

    for bogus in ("mem-does-not-exist", "Notes/Missing.md", "free text claim"):
        with pytest.raises(ValueError, match="superseded_by"):
            record_feedback(
                settings,
                target_id="mem-old-guide",
                outcome="superseded",
                superseded_by=bogus,
                evidence="docs/changelog.md:3",
            )
    with pytest.raises(ValueError, match="itself"):
        record_feedback(
            settings,
            target_id="mem-old-guide",
            outcome="superseded",
            superseded_by="mem-old-guide",
            evidence="docs/changelog.md:3",
        )
    assert ("mem-old-guide", "") not in load_feedback_rollups(settings)

    for valid in (
        "mem-new-guide",
        "Notes/New Guidance.md",
        "core/Notes/New Guidance.md",
        "[[Notes/New Guidance]]",
        "mem-new-guide#policy",
    ):
        rollup = record_feedback(
            settings,
            target_id="mem-old-guide",
            outcome="superseded",
            superseded_by=valid,
            evidence="docs/changelog.md:3",
        )
        assert rollup.status == "superseded"


def test_superseded_successor_found_on_disk_before_indexing(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/New Guidance.md",
        memory_id="mem-new-guide",
        title="New Guidance",
        body="Modern guidance.",
    )
    rollup = record_feedback(
        settings,
        target_id="mem-old-guide",
        outcome="superseded",
        superseded_by="mem-new-guide",
        evidence="docs/changelog.md:3",
    )
    assert rollup.superseded_by == "mem-new-guide"


def test_mcp_superseded_with_unknown_successor_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_note(
        settings.memory_root,
        "Notes/Old Guidance.md",
        memory_id="mem-old-guide",
        title="Old Guidance",
        body="Legacy guidance.",
    )
    build_index(settings, force=True)
    fb_tool = create_server(settings)._tool_manager._tools["memory_feedback"].fn
    with pytest.raises(ValueError, match="superseded_by"):
        fb_tool(
            memory_id="mem-old-guide",
            signal="superseded",
            reason="newer note exists",
            superseded_by="mem-imaginary",
        )


# --- Finding 4: supersedes redirect does not key on ambiguous stems or titles ---


def test_supersedes_with_path_does_not_hijack_other_same_stem_notes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault,
        "proj-a/README.md",
        memory_id="mem-proj-a-readme",
        title="README",
        body="Project alpha uses the amber pipeline.",
    )
    _write_note(
        vault,
        "proj-b/README.md",
        memory_id="mem-proj-b-readme",
        title="README",
        body="Project beta uses the violet pipeline.",
    )
    _write_note(
        vault,
        "proj-a/Successor.md",
        memory_id="mem-proj-a-successor",
        title="Alpha Successor",
        body="Project alpha replacement overview for the amber rollout.",
        extra=["supersedes:", '  - "[[proj-a/README]]"'],
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    beta = engine.search("Project beta violet pipeline", limit=3)
    assert beta.results[0].memory_id == "mem-proj-b-readme"
    assert "redirected from superseded note" not in beta.results[0].reasons

    alpha = engine.search("Project alpha amber pipeline", limit=3)
    assert alpha.results[0].memory_id == "mem-proj-a-successor"
    assert "redirected from superseded note" in alpha.results[0].reasons


def test_supersedes_with_ambiguous_bare_stem_does_not_redirect(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    vault = settings.memory_root
    _write_note(
        vault,
        "proj-a/README.md",
        memory_id="mem-proj-a-readme",
        title="Alpha Readme",
        body="Project alpha uses the amber pipeline.",
    )
    _write_note(
        vault,
        "proj-b/README.md",
        memory_id="mem-proj-b-readme",
        title="Beta Readme",
        body="Project beta uses the violet pipeline.",
    )
    _write_note(
        vault,
        "Successor.md",
        memory_id="mem-successor",
        title="Successor",
        body="General replacement overview.",
        extra=["supersedes:", '  - "[[README]]"'],
    )
    _write_note(
        vault,
        "Unique Topic.md",
        memory_id="mem-unique-topic",
        title="Unique Topic",
        body="Unique quartz handbook content.",
    )
    _write_note(
        vault,
        "Unique Successor.md",
        memory_id="mem-unique-successor",
        title="Unique Successor",
        body="Replacement handbook.",
        extra=["supersedes:", '  - "[[Unique Topic]]"'],
    )
    build_index(settings, force=True)
    engine = RetrievalEngine(settings)

    beta = engine.search("Project beta violet pipeline", limit=3)
    assert beta.results[0].memory_id == "mem-proj-b-readme"
    alpha = engine.search("Project alpha amber pipeline", limit=3)
    assert alpha.results[0].memory_id == "mem-proj-a-readme"

    # A stem that is unique in the vault still resolves.
    unique = engine.search("Unique quartz handbook content", limit=3)
    assert unique.results[0].memory_id == "mem-unique-successor"


# --- Findings 5 and 7: raw artifact filters ---


def _distilled_packet() -> EvidencePacket:
    return EvidencePacket(
        query="q",
        answer_status="answered",
        results=[
            SearchHit(
                memory_id="mem-deploy",
                source_id="core",
                path="core/Deploy.md",
                title="Deployment procedure",
                heading="Steps",
                text="Run the standard deployment procedure.",
                score=0.9,
                updated="2026-08-01",
            )
        ],
        plan={"retrievers": ["lexical"]},
        diagnostics={},
    )


def _raw(
    artifact_id: str,
    text: str,
    *,
    author: str = "Alex Rivera",
    evidence_class: str = "raw",
    external_id: str = "",
) -> ArtifactSearchHit:
    return ArtifactSearchHit(
        artifact_id=artifact_id,
        artifact_uri=f"artifact://message/{artifact_id}",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        external_id=external_id,
        author_name=author,
        text=text,
        occurred_at=datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc),
        score=0.9,
        evidence_class=evidence_class,  # type: ignore[arg-type]
    )


def _raw_ids(packet: EvidencePacket) -> list[str]:
    return [h.memory_id for h in packet.results if h.evidence_class != "distilled"]


def test_bot_filter_keeps_exact_lookup_and_generic_bot_authors(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ci_bot = _raw(
        "raw-ci",
        "Build 4821 failed on the release branch during the integration stage.",
        author="ci-bot",
    )
    copilot = _raw(
        "raw-copilot",
        "Suggested change: rename the retry helper for the integration stage.",
        author="copilot",
    )
    self_echo = _raw(
        "raw-echo",
        "[ai-memory-bot] Automatic sync summary for the integration stage.",
        author="ai-memory-bot",
        external_id="echo-77",
    )
    triggered = merge_artifact_evidence(
        "what was said in chat about the integration stage",
        _distilled_packet(),
        [ci_bot, copilot, self_echo],
        settings=settings,
        now=NOW,
        limit=6,
    )
    ids = _raw_ids(triggered)
    assert "raw-ci" in ids
    assert "raw-copilot" in ids
    assert "raw-echo" not in ids

    exact = merge_artifact_evidence(
        "echo-77",
        _distilled_packet(),
        [self_echo],
        settings=settings,
        now=NOW,
        limit=6,
    )
    assert "raw-echo" in _raw_ids(exact)

    quoted = merge_artifact_evidence(
        '"Automatic sync summary"',
        _distilled_packet(),
        [self_echo],
        settings=settings,
        now=NOW,
        limit=6,
    )
    assert "raw-echo" in _raw_ids(quoted)


def test_self_echo_authors_are_configurable(tmp_path: Path) -> None:
    settings = _settings(tmp_path, self_echo_authors=("release-relay",))
    hits = [
        _raw("raw-relay", "Relay posted the integration stage summary.", author="release-relay"),
        _raw("raw-default", "Default marker posted integration stage notes.", author="ai-memory-bot"),
    ]
    packet = merge_artifact_evidence(
        "what was said in chat about the integration stage",
        _distilled_packet(),
        hits,
        settings=settings,
        now=NOW,
        limit=6,
    )
    ids = _raw_ids(packet)
    assert "raw-relay" not in ids
    assert "raw-default" in ids


def test_short_informative_bursts_are_kept_and_chit_chat_dropped(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    bursts = [
        _raw("burst-ok", "ok thanks", evidence_class="burst"),
        _raw("burst-lol", "lol sure", evidence_class="burst"),
        _raw("burst-url", "see https://example.test/x", evidence_class="burst"),
        _raw("burst-digit", "port is 8443", evidence_class="burst"),
        _raw("burst-ident", "use retry_backoff", evidence_class="burst"),
        _raw("burst-dotted", "set cache.ttl", evidence_class="burst"),
    ]
    kept: set[str] = set()
    for burst in bursts:
        # The raw band keeps at most two leads, so check each burst alone.
        packet = merge_artifact_evidence(
            "what was said in chat recently",
            _distilled_packet(),
            [burst],
            settings=settings,
            now=NOW,
            limit=12,
        )
        kept.update(_raw_ids(packet))
    assert kept == {"burst-url", "burst-digit", "burst-ident", "burst-dotted"}


# --- Finding 6: document-level contradiction auto-clear ---


def _contradiction_fixture(tmp_path: Path) -> tuple[Settings, Path]:
    settings = _settings(tmp_path, feedback_ranking_enabled=True)
    note = _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 300 seconds for beta responses.",
    )
    return settings, note


def test_contradiction_survives_whitespace_and_updated_bump(tmp_path: Path) -> None:
    settings, _ = _contradiction_fixture(tmp_path)
    build_index(settings, force=True)
    record_feedback(
        settings,
        target_id="mem-beta-cache",
        outcome="contradicted",
        evidence="src/cache/config.py:99",
    )
    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl   is 300 seconds\nfor beta responses.\n\n",
        updated="2026-06-30",
    )
    build_index(settings, force=True)
    packet = RetrievalEngine(settings).search("default cache ttl 300 seconds", limit=5)
    assert _hit(packet, "mem-beta-cache").signals["feedback_delta"] < 0.0

    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 600 seconds for beta responses.",
    )
    build_index(settings, force=True)
    cleared = RetrievalEngine(settings).search("default cache ttl seconds", limit=5)
    assert _hit(cleared, "mem-beta-cache").signals.get("feedback_delta", 0.0) >= 0.0


def test_contradiction_recorded_before_indexing_gets_hash_and_clears(
    tmp_path: Path,
) -> None:
    settings, _ = _contradiction_fixture(tmp_path)
    rollup = record_feedback(
        settings,
        target_id="mem-beta-cache",
        outcome="contradicted",
        evidence="src/cache/config.py:99",
    )
    assert rollup.last_contradicted_hash is not None

    build_index(settings, force=True)
    packet = RetrievalEngine(settings).search("default cache ttl 300 seconds", limit=5)
    assert _hit(packet, "mem-beta-cache").signals["feedback_delta"] < 0.0

    _write_note(
        settings.memory_root,
        "Notes/Beta Cache.md",
        memory_id="mem-beta-cache",
        title="Beta Cache",
        body="Default cache ttl is 600 seconds for beta responses.",
    )
    build_index(settings, force=True)
    cleared = RetrievalEngine(settings).search("default cache ttl seconds", limit=5)
    assert _hit(cleared, "mem-beta-cache").signals.get("feedback_delta", 0.0) >= 0.0


def test_pin_cli_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "from ai_memory_mcp.cli import pin_main; pin_main()", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--unpin" in result.stdout


# ---------------------------------------------------------------------------
# Raw evidence placement (retrieval eval regression fixes)
# ---------------------------------------------------------------------------
def _raw_hit(artifact_id: str, text: str, **extra):
    from ai_memory_mcp.artifacts.search import ArtifactSearchHit

    return ArtifactSearchHit(
        artifact_id=artifact_id,
        artifact_uri=f"artifact://message/{artifact_id}",
        entity="message",
        source="chat-source",
        source_instance="workspace",
        text=text,
        score=0.5,
        **extra,
    )


def _note(memory_id: str, text: str, *, updated: str = "2026-01-01", reasons=None):
    from ai_memory_mcp.models import SearchHit

    return SearchHit(
        memory_id=memory_id,
        source_id="core",
        path=f"core/{memory_id}.md",
        title=memory_id,
        heading="",
        text=text,
        score=0.5,
        updated=updated,
        reasons=list(reasons or []),
    )


def _packet(status: str, notes):
    from ai_memory_mcp.models import EvidencePacket

    return EvidencePacket(
        query="", answer_status=status, results=notes, plan={}, diagnostics={}
    )


def test_identifier_inside_message_text_is_an_exact_raw_match(tmp_path):
    from ai_memory_mcp.retrieval import _raw_exact_reason

    hit = _raw_hit(
        "build-msg",
        "Pipeline failed at stage contract-tests (SAMPLE-55821)",
        author_name="ci-bot[bot]",
    )
    assert _raw_exact_reason("SAMPLE-55821", hit) == "exact identifier"
    assert _raw_exact_reason("SAMPLE-5582", hit) is None


def test_exact_identifier_message_leads_unrelated_notes(tmp_path):
    from datetime import datetime, timezone

    from ai_memory_mcp.retrieval import merge_artifact_evidence

    settings = _settings(tmp_path)
    notes = [_note(f"note-{i}", "Unrelated release notes.") for i in range(8)]
    merged = merge_artifact_evidence(
        "SAMPLE-55821",
        _packet("no_answer", notes),
        [_raw_hit("build-msg", "Build failed (SAMPLE-55821)", author_name="ci-bot[bot]")],
        settings=settings,
        now=datetime(2026, 12, 1, tzinfo=timezone.utc),
        limit=10,
    )
    assert merged.results[0].memory_id == "build-msg"


def test_newer_message_follows_top_note_instead_of_the_tail(tmp_path):
    from datetime import datetime, timezone

    from ai_memory_mcp.retrieval import merge_artifact_evidence

    settings = _settings(tmp_path)
    notes = [
        _note("runbook", "The reconciliation job runs nightly at 01:00 UTC."),
        *[_note(f"filler-{i}", "Other topic entirely.") for i in range(8)],
    ]
    newer = _raw_hit(
        "update-msg",
        "The nightly reconciliation job now runs at 02:30 UTC.",
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
    )
    merged = merge_artifact_evidence(
        "when does the nightly reconciliation job run",
        _packet("answered", notes),
        [newer],
        settings=settings,
        now=datetime(2026, 12, 1, tzinfo=timezone.utc),
        limit=10,
    )
    ids = [hit.memory_id for hit in merged.results]
    assert ids[0] == "runbook"
    assert ids[1] == "update-msg"


def test_weak_message_stays_after_notes(tmp_path):
    from datetime import datetime, timezone

    from ai_memory_mcp.retrieval import merge_artifact_evidence

    settings = _settings(tmp_path)
    notes = [_note(f"note-{i}", "Queue backend decision and partition plan.") for i in range(4)]
    weak = _raw_hit(
        "weak-msg",
        "thanks, see you at standup about it",
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
    )
    merged = merge_artifact_evidence(
        "queue backend partition plan decision",
        _packet("answered", notes),
        [weak],
        settings=settings,
        now=datetime(2026, 12, 1, tzinfo=timezone.utc),
        limit=10,
    )
    ids = [hit.memory_id for hit in merged.results]
    assert ids.index("weak-msg") > max(ids.index(f"note-{i}") for i in range(4))


def test_message_request_leads_with_raw_even_when_markdown_has_no_answer(tmp_path):
    from datetime import datetime, timezone

    from ai_memory_mcp.retrieval import merge_artifact_evidence

    settings = _settings(tmp_path)
    notes = [_note(f"filler-{i}", "Weekly status filler text.") for i in range(6)]
    target = _raw_hit(
        "link-msg",
        "Here is the link to buy the fruit you like: https://fruit.example",
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
    )
    merged = merge_artifact_evidence(
        "Someone sent me a link to buy apples. Find the message.",
        _packet("no_answer", notes),
        [target],
        settings=settings,
        now=datetime(2026, 12, 1, tzinfo=timezone.utc),
        limit=5,
    )
    assert merged.results[0].memory_id == "link-msg"


def test_message_queue_is_not_a_request_for_messages():
    from ai_memory_mcp.models import EvidencePacket
    from ai_memory_mcp.retrieval import _raw_band_trigger_reason

    note = _note("queue-decision", "Use the shared event log for async work.")
    packet = EvidencePacket(
        query="", answer_status="answered", results=[note], plan={}, diagnostics={}
    )
    raw = [_note("msg", "unrelated chat")]
    assert (
        _raw_band_trigger_reason(
            "which message queue backend do we use for async work?",
            packet,
            [note],
            raw,
        )
        != "intent"
    )
    assert (
        _raw_band_trigger_reason("find the message about the queue", packet, [note], raw)
        == "intent"
    )
