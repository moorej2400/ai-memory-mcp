"""Regression tests for artifact excerpt masking, ranges, provenance, boundaries, and SQL batching."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from ai_memory_mcp import constants
from ai_memory_mcp.artifacts.context import active_ancestor_predicate
from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.models import ArtifactScope, ArtifactSearchHit, ParsedArtifactBatch
from ai_memory_mcp.artifacts.schema import connect_artifact_db, migrate_artifact_db
from ai_memory_mcp.artifacts.search import (
    ArtifactSearch,
    _meeting_ancestor_expression,
    _scope_where,
)
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.artifacts.vector_index import search_artifact_vectors
from ai_memory_mcp.config import Settings
from ai_memory_mcp import masking
from ai_memory_mcp.models import RecallCitation, RecallEvidence, RecallResponse
from ai_memory_mcp.recall_masking import RecallMasker
from ai_memory_mcp.service import MemoryService


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    (vault / "note.md").write_text(
        "---\nmemory_id: mem-unrelated\ntitle: Unrelated\nstatus: active\n---\n\nGeneral.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "state" / "graph.json",
        embedding_provider="hashed",
        reranker="none",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )
    migrate_artifact_db(settings)
    return settings


def _apply_events(
    settings: Settings,
    batch_id: str,
    events: list[dict[str, object]],
    *,
    source: str = "chat",
    source_instance: str = "default",
) -> None:
    full = [
        {"schema": "ai-memory/artifact-event@1", "record": "event", "operation": "upsert", **e}
        for e in events
    ]
    ArtifactStore(settings).apply_batch(
        ParsedArtifactBatch.model_validate(
            {
                "manifest": {
                    "schema": "ai-memory/artifact-batch@1",
                    "record": "batch",
                    "batch_id": batch_id,
                    "source": source,
                    "source_instance": source_instance,
                    "observed_at": "2026-01-05T12:00:00Z",
                    "event_count": len(full),
                },
                "events": full,
                "input_sha256": hashlib.sha256(batch_id.encode("utf-8")).hexdigest(),
            }
        )
    )


def _msg_event(
    ext_id: str,
    conv_id: str,
    text: str,
    occurred_at: str,
    *,
    seq: int,
    author: str = "",
    title: str | None = None,
    links: list[dict[str, object]] | None = None,
    entity: str = "message",
    parent_entity: str = "conversation",
) -> dict[str, object]:
    payload: dict[str, object] = {"occurred_at": occurred_at, "text": text}
    if author:
        payload["author"] = {"id": author.lower(), "name": author}
    if title is not None:
        payload["title"] = title
    if links:
        payload["links"] = links
    return {
        "entity": entity,
        "external_id": ext_id,
        "parent": {"entity": parent_entity, "external_id": conv_id},
        "source_sequence": seq,
        "source_updated_at": occurred_at,
        "payload": payload,
    }


def _container_event(
    entity: str,
    ext_id: str,
    occurred_at: str,
    *,
    title: str = "",
    parent: tuple[str, str] | None = None,
) -> dict[str, object]:
    event: dict[str, object] = {
        "entity": entity,
        "external_id": ext_id,
        "source_updated_at": occurred_at,
        "payload": {"title": title, "occurred_at": occurred_at, "text": ""},
    }
    if parent is not None:
        event["parent"] = {"entity": parent[0], "external_id": parent[1]}
    return event


# ---------------------------------------------------------------------------
# Finding 1: Excerpt masking & formatting (multiline secrets, tables, code)
# ---------------------------------------------------------------------------


def test_multiline_secret_in_neighbor_and_matched_row_masked_and_include_secrets_works(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    _apply_events(
        settings,
        "b-sec",
        [
            _container_event("conversation", "conv-1", f"{ts}00Z", title="Malachite thread"),
            _msg_event("m0", "conv-1", "When is the malachite meeting?", f"{ts}01Z", seq=1, author="Nora"),
            _msg_event("m1", "conv-1", "eight", f"{ts}02Z", seq=2, author="Caleb"),
            _msg_event(
                "m2",
                "conv-1",
                "passphrase: |\n  sunshine\n  pumpkin",
                f"{ts}03Z",
                seq=3,
                author="Nora",
            ),
            _container_event("conversation", "conv-2", f"{ts}00Z", title="Puffin thread"),
            _msg_event(
                "p0",
                "conv-2",
                "puffin checklist\npassphrase: |\n  amber\n  stone",
                f"{ts}01Z",
                seq=1,
                author="Nora",
            ),
            _msg_event("p1", "conv-2", "all done", f"{ts}02Z", seq=2, author="Caleb"),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    # build_excerpts returns raw excerpts and raw excerpt_sources; masking runs at the response boundary.
    search = ArtifactSearch(settings)
    hits = search.search("malachite")
    excerpts, excerpt_sources = search.build_excerpts(hits, query="malachite")
    assert excerpts
    assert "sunshine" in excerpts[0].text
    assert "pumpkin" in excerpts[0].text
    assert excerpts[0].artifact_id in excerpt_sources
    assert any("sunshine" in body for body in excerpt_sources[excerpts[0].artifact_id][2:])

    resp_m = RecallResponse(
        intent="search",
        query="malachite",
        evidence=[
            RecallEvidence(
                memory_id=excerpts[0].artifact_id,
                source_id="chat",
                heading=excerpts[0].title,
                text=excerpts[0].text,
                evidence_class="raw",
            )
        ],
    )
    assert RecallMasker(resp_m, sources=lambda ids: {i: excerpt_sources[i] for i in ids if i in excerpt_sources}).apply()
    assert "sunshine" not in resp_m.evidence[0].text
    assert "pumpkin" not in resp_m.evidence[0].text
    assert "[REDACTED_SECRET]" in resp_m.evidence[0].text

    hits_p = search.search("puffin")
    excerpts_p, sources_p = search.build_excerpts(hits_p, query="puffin")
    assert excerpts_p
    assert "amber" in excerpts_p[0].text and "stone" in excerpts_p[0].text
    resp_p_unit = RecallResponse(
        intent="search",
        query="puffin",
        evidence=[
            RecallEvidence(
                memory_id=excerpts_p[0].artifact_id,
                source_id="chat",
                heading=excerpts_p[0].title,
                text=excerpts_p[0].text,
                evidence_class="raw",
            )
        ],
    )
    assert RecallMasker(resp_p_unit, sources=lambda ids: {i: sources_p[i] for i in ids if i in sources_p}).apply()
    assert "amber" not in resp_p_unit.evidence[0].text and "stone" not in resp_p_unit.evidence[0].text
    assert "[REDACTED_SECRET]" in resp_p_unit.evidence[0].text

    # End-to-end recall with default include_secrets=False masks neighbor and matched multiline passphrases.
    res = service.recall("malachite", artifact_kind="message")
    assert res.evidence
    dumped = res.model_dump_json()
    assert "sunshine" not in dumped
    assert "pumpkin" not in dumped
    assert "[REDACTED_SECRET]" in res.evidence[0].text

    # Matched row containing multiline passphrase is also masked.
    res_p = service.recall("puffin", artifact_kind="message")
    assert res_p.evidence
    dumped_p = res_p.model_dump_json()
    assert "amber" not in dumped_p
    assert "stone" not in dumped_p
    assert "[REDACTED_SECRET]" in res_p.evidence[0].text


def test_multiline_secret_in_transcript_cue_and_metadata_title_masked(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    _apply_events(
        settings,
        "b-cue-sec",
        [
            _container_event("meeting", "mtg-1", f"{ts}00Z", title="Mackerel Review"),
            _container_event(
                "transcript",
                "tr-1",
                f"{ts}00Z",
                title="Transcript",
                parent=("meeting", "mtg-1"),
            ),
            _msg_event(
                "c0",
                "tr-1",
                "The mackerel lease ends when?",
                f"{ts}01Z",
                seq=1,
                author="Alex",
                title="Vault password: SampleSecret9911",
                entity="transcript-cue",
                parent_entity="transcript",
            ),
            _msg_event(
                "c1",
                "tr-1",
                "passphrase: |\n  cobalt\n  quartz",
                f"{ts}02Z",
                seq=2,
                author="Bea",
                entity="transcript-cue",
                parent_entity="transcript",
            ),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    search = ArtifactSearch(settings)
    hits = search.search("mackerel", ArtifactScope(entities=("meeting",)))
    raw_excerpts, raw_sources = search.build_excerpts(
        hits, ArtifactScope(entities=("meeting",)), query="mackerel"
    )
    assert raw_excerpts
    assert "cobalt" in raw_excerpts[0].text and "quartz" in raw_excerpts[0].text
    assert "SampleSecret9911" in raw_excerpts[0].title
    cue_resp = RecallResponse(
        intent="search",
        query="mackerel",
        evidence=[
            RecallEvidence(
                memory_id=raw_excerpts[0].artifact_id,
                source_id="chat",
                heading=raw_excerpts[0].title,
                text=raw_excerpts[0].text,
                evidence_class="raw",
            )
        ],
        citations=[
            RecallCitation(
                memory_id=raw_excerpts[0].artifact_id,
                path=raw_excerpts[0].artifact_uri,
                title=raw_excerpts[0].title,
            )
        ],
    )
    assert RecallMasker(
        cue_resp,
        sources=lambda ids: {i: raw_sources[i] for i in ids if i in raw_sources},
    ).apply()
    assert "cobalt" not in cue_resp.evidence[0].text and "quartz" not in cue_resp.evidence[0].text
    assert "SampleSecret9911" not in cue_resp.evidence[0].text
    assert "SampleSecret9911" not in cue_resp.evidence[0].heading
    assert "SampleSecret9911" not in cue_resp.citations[0].title
    assert "[REDACTED_SECRET]" in cue_resp.evidence[0].text

    res = service.recall("mackerel", artifact_kind="meeting")
    assert res.evidence
    dumped = res.model_dump_json()
    assert "cobalt" not in dumped
    assert "quartz" not in dumped
    assert "SampleSecret9911" not in dumped
    assert "[REDACTED_SECRET]" in res.evidence[0].text


def test_excerpt_preserves_line_breaks_tables_and_code_indentation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    structured = "## Threshold\n| x | y |\n| 1 | 2 |\n    if ready:\n        start()"
    _apply_events(
        settings,
        "b-fmt",
        [
            _container_event("conversation", "conv-fmt", f"{ts}00Z", title="Flamingo"),
            _msg_event("f0", "conv-fmt", "flamingo schedule", f"{ts}01Z", seq=1, author="Nora"),
            _msg_event("f1", "conv-fmt", structured, f"{ts}02Z", seq=2, author="Caleb"),
        ],
    )
    search = ArtifactSearch(settings)
    hits = search.search("flamingo")
    excerpts, _ = search.build_excerpts(hits, query="flamingo")
    assert excerpts
    text = excerpts[0].text
    assert "## Threshold\n| x | y |\n| 1 | 2 |\n    if ready:\n        start()" in text


# ---------------------------------------------------------------------------
# Finding 8: Merge overlapping source ranges, not whole artifacts
# ---------------------------------------------------------------------------


def test_non_overlapping_spans_of_same_long_artifact_both_survive_build_excerpts(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:00Z"
    msg = (
        "Previous ZX-715 limit not yet agreed.\n"
        + ("routine checks completed without incident. " * 260)
        + "\nZX-715 limit: MAGENTA."
    )
    _apply_events(
        settings,
        "b-span",
        [
            _container_event("conversation", "ch", ts, title="Limit thread"),
            _msg_event("m1", "ch", msg, ts, seq=1, author="Nora"),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    q = "ZX-715 limit?"
    search = ArtifactSearch(settings)
    sc = ArtifactScope(entities=("message",))
    fts_hits = search.search(q, sc)
    vec_hits = search_artifact_vectors(settings, q, sc, 100).hits
    assert fts_hits and vec_hits

    magenta_vec = [h for h in vec_hits if "MAGENTA" in h.text]
    assert magenta_vec, "Expected a vector hit containing MAGENTA near the end of the long message"

    excerpts, _ = search.build_excerpts(fts_hits + vec_hits, sc, query=q)
    magenta_excerpts = [h for h in excerpts if "MAGENTA" in h.text]
    assert magenta_excerpts, f"MAGENTA span was discarded by build_excerpts: {[(h.segment_start, h.segment_end) for h in excerpts]}"
    assert any((h.segment_start or 0) > 5000 for h in magenta_excerpts)


def test_non_overlapping_span_survives_even_with_neighbors_present(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    msg = (
        "Previous ZX-715 limit not yet agreed.\n"
        + ("routine checks completed without incident. " * 260)
        + "\nZX-715 limit: MAGENTA."
    )
    _apply_events(
        settings,
        "b-span-nb",
        [
            _container_event("conversation", "ch", f"{ts}00Z", title="Limit thread"),
            _msg_event("m0", "ch", "Starting ZX-715 review", f"{ts}01Z", seq=1, author="Alex"),
            _msg_event("m1", "ch", msg, f"{ts}02Z", seq=2, author="Nora"),
            _msg_event("m2", "ch", "Thanks for checking.", f"{ts}03Z", seq=3, author="Alex"),
        ],
    )
    search = ArtifactSearch(settings)
    aid = artifact_id("chat", "default", "message", "m1")
    uri = artifact_uri("message", aid)
    tail_start = msg.index("ZX-715 limit: MAGENTA.") - 100
    tail_end = len(msg)
    head_hit = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        text=msg[:5000],
        score=0.7,
        evidence_class="raw",
        segment_start=0,
        segment_end=5000,
    )
    tail_hit = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        text=msg[tail_start:tail_end],
        score=0.9,
        evidence_class="burst",
        segment_start=tail_start,
        segment_end=tail_end,
    )
    excerpts, _ = search.build_excerpts([head_hit, tail_hit], query="ZX-715 limit?")
    assert any("MAGENTA" in h.text and (h.segment_start or 0) >= tail_start for h in excerpts)


# ---------------------------------------------------------------------------
# Finding 9: Excerpt boundaries & per-row provenance (URI, speaker, time)
# ---------------------------------------------------------------------------


def test_cross_conversation_reply_link_does_not_cross_boundary(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:00Z"
    _apply_events(
        settings,
        "b-cross",
        [
            _container_event("conversation", "cat", ts, title="Cat"),
            _container_event("conversation", "dog", ts, title="Dog"),
            _msg_event("q", "cat", "malachite schedule?", ts, seq=1, author="Nora"),
            _msg_event("a", "cat", "eight", "2026-01-01T00:00:03Z", seq=2, author="Caleb"),
            _msg_event(
                "b",
                "dog",
                "unrelated answer from dog",
                "2026-01-02T00:00:03Z",
                seq=5,
                author="Dana",
                links=[{"relation": "reply-to", "target": {"entity": "message", "external_id": "q"}}],
            ),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok

    search = ArtifactSearch(settings)
    hits = search.search("malachite", ArtifactScope(entities=("message",)))
    excerpts, _ = search.build_excerpts(hits, ArtifactScope(entities=("message",)), query="malachite")
    assert excerpts
    assert "eight" in excerpts[0].text
    assert "unrelated answer from dog" not in excerpts[0].text

    res = service.recall("malachite", artifact_kind="message")
    assert res.evidence
    dumped = res.model_dump_json()
    assert "eight" in dumped
    assert "unrelated answer from dog" not in dumped


def test_keyword_only_excerpt_carries_per_row_provenance_for_pulled_neighbors(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    _apply_events(
        settings,
        "b-prov",
        [
            _container_event("meeting", "m", f"{ts}00Z", title="Lease review"),
            _container_event(
                "transcript", "tr", f"{ts}00Z", title="Transcript", parent=("meeting", "m")
            ),
            _msg_event(
                "c0",
                "tr",
                "The mackerel lease ends when?",
                f"{ts}01Z",
                seq=1,
                author="Nora",
                entity="transcript-cue",
                parent_entity="transcript",
            ),
            _msg_event(
                "c1",
                "tr",
                "next Tuesday",
                f"{ts}02Z",
                seq=2,
                author="Caleb",
                entity="transcript-cue",
                parent_entity="transcript",
            ),
            _msg_event(
                "c2",
                "tr",
                "rotate this code",
                f"{ts}03Z",
                seq=3,
                author="Nora",
                entity="transcript-cue",
                parent_entity="transcript",
            ),
        ],
    )
    search = ArtifactSearch(settings)
    hits = search.search("mackerel")
    assert len(hits) == 1
    excerpts, _ = search.build_excerpts(hits, query="mackerel")
    assert len(excerpts) == 1
    ex = excerpts[0]
    c0_uri = artifact_uri("transcript-cue", artifact_id("chat", "default", "transcript-cue", "c0"))
    c1_uri = artifact_uri("transcript-cue", artifact_id("chat", "default", "transcript-cue", "c1"))
    c2_uri = artifact_uri("transcript-cue", artifact_id("chat", "default", "transcript-cue", "c2"))
    assert "next Tuesday" in ex.text
    assert "rotate this code" in ex.text
    # Each pulled row keeps its own artifact URI in supporting_artifact_uris.
    assert c1_uri in ex.supporting_artifact_uris
    assert c2_uri in ex.supporting_artifact_uris
    assert c0_uri not in ex.supporting_artifact_uris
    # Each displayed row carries speaker and timestamp attribution.
    assert "2026-01-01T00:00:01Z" in ex.text and "Nora" in ex.text
    assert "2026-01-01T00:00:02Z" in ex.text and "Caleb" in ex.text
    assert "2026-01-01T00:00:03Z" in ex.text


# ---------------------------------------------------------------------------
# Finding 13: Batch neighbor SQL queries in build_excerpts
# ---------------------------------------------------------------------------


def test_build_excerpts_batches_neighbor_queries(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    events: list[dict[str, object]] = []
    for c in range(4):
        cid = f"conv-{c}"
        events.append(_container_event("conversation", cid, f"2026-01-01T0{c}:00:00Z", title=f"Conv {c}"))
        for m in range(15):
            events.append(
                _msg_event(
                    f"m-{c}-{m}",
                    cid,
                    f"quartz status update {c}-{m}",
                    f"2026-01-01T0{c}:{m:02d}:00Z",
                    seq=m + 1,
                    author="Nora",
                )
            )
    _apply_events(settings, "b-batch", events)

    search = ArtifactSearch(settings)
    hits = search.search("quartz", limit=60)
    assert len(hits) >= 40

    real_connect = sqlite3.connect
    sql_log: list[str] = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(sql_log.append)
        return conn

    with patch.object(sqlite3, "connect", traced_connect):
        excerpts, _ = search.build_excerpts(hits, query="quartz")

    assert excerpts
    neighbor_queries = [s for s in sql_log if "artifact_source_order" in s]
    # Previously 2 queries per anchor (>80 queries). Batched should be far smaller.
    assert len(neighbor_queries) <= 15, f"Too many neighbor SQL queries: {len(neighbor_queries)}"


# ---------------------------------------------------------------------------
# Task C: Mask artifacts once at response boundary
# ---------------------------------------------------------------------------


def test_build_excerpts_does_not_call_secret_spans_and_merges_non_overlapping_sources(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    pad = " ".join(f"filler{i}" for i in range(400))
    body = (
        'north bridge opening password: "alphaquote secretphrase"\n'
        + pad
        + '\nmiddle section token: "middlevalue8899" '
        + pad
        + '\nsouth bridge closing password: "omegaquote secretphrase"'
    )
    _apply_events(
        settings,
        "b-no-mask",
        [
            _container_event("conversation", "conv-long", f"{ts}00Z", title="Long thread"),
            _msg_event("m-long", "conv-long", body, f"{ts}01Z", seq=1, author="Nora"),
            _msg_event("m-other", "conv-long", "neighbor note", f"{ts}02Z", seq=2, author="Caleb"),
        ],
    )
    search = ArtifactSearch(settings)
    aid = artifact_id("chat", "default", "message", "m-long")
    uri = artifact_uri("message", aid)
    mid_pos = body.index("middle section")
    tail_pos = body.index("south bridge")
    hit_mid = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        anchor_artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        external_id="m-long",
        title="Long thread",
        text=body[mid_pos : mid_pos + 32],
        score=0.9,
        segment_start=mid_pos,
        segment_end=mid_pos + 32,
        evidence_class="raw",
    )
    hit_tail = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        anchor_artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        external_id="m-long",
        title="Long thread",
        text=body[tail_pos : tail_pos + 40],
        score=0.8,
        segment_start=tail_pos,
        segment_end=tail_pos + 40,
        evidence_class="raw",
    )
    with patch.object(masking, "secret_spans", wraps=masking.secret_spans) as spy:
        excerpts, excerpt_sources = search.build_excerpts([hit_mid, hit_tail], query="bridge")
    assert spy.call_count == 0
    assert len(excerpts) == 2
    assert aid in excerpt_sources
    # Tuple shape is (anchor_title, anchor_uri, *distinct_raw_bodies) without joining rows.
    assert excerpt_sources[aid][1] == uri
    assert body in excerpt_sources[aid][2:]

    # Truncated quotes in both sub-span excerpts are masked at the response boundary.
    response = RecallResponse(
        intent="search",
        query="bridge",
        evidence=[
            RecallEvidence(
                memory_id=ex.artifact_id,
                source_id="chat",
                heading=ex.title,
                text=ex.text,
                evidence_class="raw",
            )
            for ex in excerpts
        ],
    )
    assert RecallMasker(response, sources=lambda ids: {i: excerpt_sources[i] for i in ids if i in excerpt_sources}).apply()
    dumped = response.model_dump_json()
    assert "middlevalue" not in dumped
    assert "omegaquote" not in dumped
    assert "[REDACTED_SECRET]" in response.evidence[0].text
    assert "[REDACTED_SECRET]" in response.evidence[1].text


def test_build_excerpts_merges_two_non_overlapping_hits_on_same_aid_without_overwrite(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    pad = " ".join(f"word{i}" for i in range(400))
    anchor_body = "head intro " + pad + '\ntail password: "tailsecretvalue99"'
    neighbor_body = "neighbor password: neighborsecretvalue77"
    _apply_events(
        settings,
        "b-merge",
        [
            _container_event("conversation", "conv-m", f"{ts}00Z", title="Merge thread"),
            _msg_event("m-anchor", "conv-m", anchor_body, f"{ts}01Z", seq=1, author="Nora"),
            _msg_event("m-nbr", "conv-m", neighbor_body, f"{ts}02Z", seq=2, author="Caleb"),
        ],
    )
    search = ArtifactSearch(settings)
    aid = artifact_id("chat", "default", "message", "m-anchor")
    uri = artifact_uri("message", aid)
    tail_start = anchor_body.index("tail password:")
    head_hit = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        anchor_artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        external_id="m-anchor",
        title="Merge thread",
        text=anchor_body,
        score=1.0,
        segment_start=0,
        segment_end=len(anchor_body),
        evidence_class="raw",
    )
    sub_hit = ArtifactSearchHit(
        artifact_id=aid,
        artifact_uri=uri,
        anchor_artifact_uri=uri,
        entity="message",
        source="chat",
        source_instance="default",
        external_id="m-anchor",
        title="Merge thread",
        text=anchor_body[tail_start : tail_start + 26],
        score=0.8,
        segment_start=tail_start,
        segment_end=tail_start + 26,
        evidence_class="raw",
    )
    # Put sub-span first so it is not collapsed into the full-row hit, then full-row expansion adds neighbor.
    # Use non-overlapping head hit [0, 30) and tail sub-span hit so both emit on the same aid.
    short_head_hit = head_hit.model_copy(update={"text": anchor_body[:30], "segment_start": 0, "segment_end": 30})
    excerpts, excerpt_sources = search.build_excerpts(
        [sub_hit, short_head_hit], query="intro"
    )
    assert len(excerpts) == 2
    # Now also check multi-row expansion + sub-span on same aid by having full-row first (covers anchor)
    # and verifying anchor, neighbor, and their newline-joined pair are recorded for cross-message masking.
    excerpts2, sources2 = search.build_excerpts([head_hit], query="intro", max_chars=8000)
    assert len(excerpts2) == 1
    bodies = sources2[aid][2:]
    assert anchor_body in bodies
    assert neighbor_body in bodies
    assert f"{anchor_body}\n{neighbor_body}" in bodies
    # Sub-span first followed by multi-row expansion also preserves all bodies without overwrite.
    assert anchor_body in excerpt_sources[aid][2:]


def test_reply_password_in_next_message_is_masked_on_default_recall(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    secret = "Tr0ub4dor" + "99xk"
    _apply_events(
        settings,
        "b-m1",
        [
            _container_event("conversation", "conv-m1", f"{ts}00Z", title="Walrus thread"),
            _msg_event(
                "m0",
                "conv-m1",
                "walrus gateway login, the password:",
                f"{ts}01Z",
                seq=1,
                author="Caleb",
            ),
            _msg_event("m1", "conv-m1", secret, f"{ts}02Z", seq=2, author="Nora"),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok
    default_res = service.recall("walrus gateway", artifact_kind="message", limit=5)
    assert default_res.evidence
    dumped_default = default_res.model_dump_json(exclude={"query"})
    assert secret not in dumped_default
    assert "[REDACTED_SECRET]" in dumped_default

    unmasked_res = service.recall(
        "walrus gateway", artifact_kind="message", limit=5, include_secrets=True
    )
    assert unmasked_res.evidence
    assert secret in unmasked_res.model_dump_json(exclude={"query"})


def test_unreturned_secret_candidate_does_not_trigger_masking_warning(tmp_path: Path) -> None:
    """Unreturned candidates are never scanned by secret_spans and emit no masking warning."""
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    secret = "SecretValue" + "NotReturned99"
    _apply_events(
        settings,
        "b-unret",
        [
            _container_event("conversation", "conv-a", f"{ts}00Z", title="Alpha"),
            _msg_event(
                "m-top",
                "conv-a",
                "zephyr checklist zephyr checklist zephyr checklist",
                f"{ts}01Z",
                seq=1,
                author="Nora",
            ),
            _msg_event(
                "m-top-nbr",
                "conv-a",
                "zephyr checklist confirmed",
                f"{ts}02Z",
                seq=2,
                author="Alex",
            ),
            _container_event("conversation", "conv-b", f"{ts}00Z", title="Beta"),
            _msg_event(
                "m-low",
                "conv-b",
                f"zephyr note password: {secret}",
                f"{ts}03Z",
                seq=1,
                author="Caleb",
            ),
            _msg_event(
                "m-low-nbr",
                "conv-b",
                "zephyr follow up",
                f"{ts}04Z",
                seq=2,
                author="Dana",
            ),
        ],
    )
    service = MemoryService(settings)
    assert service.sync().ok
    scanned_texts: list[str] = []
    real_secret_spans = masking.secret_spans

    def _spy(text: str) -> list[masking.SecretSpan]:
        scanned_texts.append(text)
        return real_secret_spans(text)

    with patch.object(masking, "secret_spans", side_effect=_spy):
        res = service.recall("zephyr checklist", artifact_kind="message", limit=1)
    assert len(res.evidence) == 1
    assert "zephyr checklist" in res.evidence[0].text
    assert not any("masked" in w.lower() for w in res.warnings)
    assert not any(secret in text for text in scanned_texts)


def test_expired_token_message_ranks_first_before_response_masking(tmp_path: Path) -> None:
    """build_excerpts keeps raw text before ranking so masked plain words stay rankable."""
    settings = _settings(tmp_path)
    ts = "2026-01-01T00:00:"
    _apply_events(
        settings,
        "b-rank",
        [
            _container_event("conversation", "conv-r1", f"{ts}00Z", title="Auth incident"),
            _msg_event(
                "m-exp",
                "conv-r1",
                "token: expired during gateway deploy",
                f"{ts}01Z",
                seq=1,
                author="Nora",
            ),
            _msg_event(
                "m-exp2",
                "conv-r1",
                "gateway deploy resumed",
                f"{ts}02Z",
                seq=2,
                author="Caleb",
            ),
            _container_event("conversation", "conv-r2", f"{ts}00Z", title="Other deploy"),
            _msg_event(
                "m-other",
                "conv-r2",
                "gateway deploy checklist complete",
                f"{ts}03Z",
                seq=1,
                author="Alex",
            ),
        ],
    )
    search = ArtifactSearch(settings)
    hits = search.search("token expired gateway deploy", limit=5)
    excerpts, _ = search.build_excerpts(hits, query="token expired gateway deploy")
    exp_id = artifact_id("chat", "default", "message", "m-exp")
    exp_excerpt = next(ex for ex in excerpts if ex.artifact_id == exp_id)
    # Before response masking, build_excerpts preserves "expired" so rankers and rerankers see it.
    assert "expired" in exp_excerpt.text
    assert "[REDACTED_SECRET]" not in exp_excerpt.text

    service = MemoryService(settings)
    assert service.sync().ok
    res = service.recall("token expired gateway deploy", artifact_kind="message", limit=2)
    assert res.evidence
    assert res.evidence[0].memory_id == exp_id
    # Response masking runs after ranking and hides the base-rule value in default recall output.
    assert "expired" not in res.evidence[0].text
    assert "[REDACTED_SECRET]" in res.evidence[0].text


# ---------------------------------------------------------------------------
# Indexed range neighbor queries (no ROW_NUMBER / no temp B-tree sort)
# ---------------------------------------------------------------------------


def _reference_row_number_build_excerpts(
    search: ArtifactSearch,
    hits: list[ArtifactSearchHit],
    scope: ArtifactScope | None = None,
    *,
    query: str = "",
) -> tuple[list[ArtifactSearchHit], dict[str, tuple[str, ...]]]:
    """Verify build_excerpts output against a simple Python reference over canonical rows."""
    selected_scope = scope or ArtifactScope()
    scope_conditions, scope_params = _scope_where(selected_scope, "a")
    base_where = " AND ".join(
        [
            "a.deleted_at IS NULL",
            "a.redacted_at IS NULL",
            "a.last_event_id != ''",
            active_ancestor_predicate("a"),
            *scope_conditions,
        ]
    )
    excerpts, sources = search.build_excerpts(hits, scope=scope, query=query)
    with connect_artifact_db(search.settings.artifact_db, read_only=True) as conn:
        rows = conn.execute(
            f"SELECT a.artifact_id, a.parent_artifact_id, a.entity, a.text_content, "
            f"o.order_group, o.order_value "
            f"FROM artifacts AS a "
            f"JOIN artifact_source_order AS o ON o.artifact_id = a.artifact_id "
            f"WHERE o.active = 1 AND {base_where}",
            scope_params,
        ).fetchall()
        by_id = {str(r["artifact_id"]): r for r in rows}
        by_group: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for r in rows:
            if r["parent_artifact_id"]:
                by_group.setdefault((str(r["parent_artifact_id"]), str(r["entity"])), []).append(r)
        for group in by_group.values():
            group.sort(key=lambda r: (int(r["order_group"]), r["order_value"], str(r["artifact_id"])))
        reply_edges = {
            (str(r[0]), str(r[1]))
            for r in conn.execute("SELECT source_artifact_id, target_artifact_id FROM artifact_links")
        }
        by_anchor_excerpt = {ex.artifact_id: ex for ex in excerpts}
        for hit in hits:
            anchor = by_id.get(hit.artifact_id)
            if anchor is None or hit.artifact_id not in by_anchor_excerpt:
                continue
            ex = by_anchor_excerpt[hit.artifact_id]
            group = by_group.get((str(anchor["parent_artifact_id"]), str(anchor["entity"])), [])
            pos = next((i for i, r in enumerate(group) if str(r["artifact_id"]) == hit.artifact_id), None)
            if pos is None:
                continue
            before_n = constants.EXCERPT_WINDOW_BEFORE
            after_n = constants.EXCERPT_WINDOW_AFTER
            expected_before = group[max(0, pos - before_n) : pos] if before_n > 0 else []
            expected_after = group[pos + 1 : pos + 1 + after_n] if after_n > 0 else []
            expected_seq = [*expected_before, anchor, *expected_after]
            # Every expected before/anchor/after row in the excerpt must appear in strict
            # chronological order (reversing "before" order fails both assertions below).
            neighbor_uris = [
                artifact_uri(str(r["entity"]), str(r["artifact_id"]))
                for r in [*expected_before, *expected_after]
            ]
            present_uris = [u for u in ex.supporting_artifact_uris if u in neighbor_uris]
            ordered_expected = [u for u in neighbor_uris if u in present_uris]
            assert present_uris == ordered_expected
            has_reply = any(hit.artifact_id in edge for edge in reply_edges)
            if (
                not has_reply
                and len(expected_seq) > 1
                and len(ex.text) < constants.CONTEXT_MAX_CHARS - 20
                and len(excerpts) == len(hits)
            ):
                assert present_uris == neighbor_uris
            positions = [
                ex.text.index(snippet)
                for r in expected_seq
                if (snippet := str(r["text_content"])[:40]) and snippet in ex.text
            ]
            assert positions == sorted(positions)
            if len(expected_seq) > 1 and len(ex.text) < constants.CONTEXT_MAX_CHARS - 20:
                assert len(positions) == len(expected_seq)
    return excerpts, sources


def test_build_excerpts_indexed_neighbors_match_reference_edge_cases(tmp_path: Path) -> None:
    """Indexed neighbor range queries match legacy ROW_NUMBER across ordering and scope edge cases."""
    settings = _settings(tmp_path)
    conv_id = artifact_id("chat", "default", "conversation", "conv-edge")
    meet_id = artifact_id("chat", "default", "meeting", "meet-edge")

    events: list[dict[str, object]] = [
        _container_event("conversation", "conv-edge", "2026-01-01T00:00:00Z", title="Edge Conv"),
        # Start-of-conversation hit + timestamp ties + reply links + deleted/redacted/placeholder rows
        _msg_event("m-00", "conv-edge", "cobalt alpha start", "2026-01-01T00:01:00Z", seq=1, author="Nora"),
        _msg_event("m-01", "conv-edge", "tie one", "2026-01-01T00:02:00Z", seq=2, author="Caleb"),
        _msg_event("m-02", "conv-edge", "tie two cobalt", "2026-01-01T00:02:00Z", seq=3, author="Nora"),
        _msg_event("m-03", "conv-edge", "tie three", "2026-01-01T00:02:00Z", seq=4, author="Alex"),
        _msg_event("m-04-del", "conv-edge", "deleted neighbor", "2026-01-01T00:03:00Z", seq=5, author="Caleb"),
        _msg_event("m-05-red", "conv-edge", "redacted neighbor", "2026-01-01T00:04:00Z", seq=6, author="Caleb"),
        _msg_event("m-06-rawdel", "conv-edge", "raw sql deleted", "2026-01-01T00:04:30Z", seq=7, author="Caleb"),
        _msg_event("m-07", "conv-edge", "mid cobalt anchor", "2026-01-01T00:05:00Z", seq=8, author="Nora"),
        _msg_event(
            "m-08-reply",
            "conv-edge",
            "reply to m-00",
            "2026-01-01T00:06:00Z",
            seq=9,
            author="Caleb",
            links=[{"relation": "reply-to", "target": {"entity": "message", "external_id": "m-00"}}],
        ),
        # Missing occurred_at messages (fallback order_group)
        {
            "entity": "message",
            "external_id": "m-09-notime-a",
            "parent": {"entity": "conversation", "external_id": "conv-edge"},
            "source_sequence": 10,
            "source_updated_at": "2026-01-01T00:07:00Z",
            "payload": {"text": "notime cobalt a", "author": {"id": "nora", "name": "Nora"}},
        },
        {
            "entity": "message",
            "external_id": "m-10-notime-b",
            "parent": {"entity": "conversation", "external_id": "conv-edge"},
            "source_sequence": 11,
            "source_updated_at": "2026-01-01T00:08:00Z",
            "payload": {"text": "notime neighbor b", "author": {"id": "caleb", "name": "Caleb"}},
        },
        _msg_event("m-11-end", "conv-edge", "cobalt omega end", "2026-01-01T00:09:00Z", seq=12, author="Nora"),
        # Meeting -> transcript -> transcript-cues
        _container_event("meeting", "meet-edge", "2026-01-01T01:00:00Z", title="Edge Meeting"),
        _container_event(
            "transcript",
            "tr-edge",
            "2026-01-01T01:00:00Z",
            title="Edge Transcript",
            parent=("meeting", "meet-edge"),
        ),
        _msg_event("c-0", "tr-edge", "cue zero", "2026-01-01T01:00:01Z", seq=1, author="Nora", entity="transcript-cue", parent_entity="transcript"),
        _msg_event("c-1", "tr-edge", "cue one cobalt", "2026-01-01T01:00:02Z", seq=2, author="Caleb", entity="transcript-cue", parent_entity="transcript"),
        _msg_event("c-2", "tr-edge", "cue two", "2026-01-01T01:00:03Z", seq=3, author="Nora", entity="transcript-cue", parent_entity="transcript"),
        _msg_event("c-3", "tr-edge", "cue three cobalt", "2026-01-01T01:00:04Z", seq=4, author="Alex", entity="transcript-cue", parent_entity="transcript"),
    ]
    _apply_events(settings, "b-edge-1", events)
    # Apply proper delete and redact events via store, plus a raw SQL tombstone & placeholder
    # to verify base_where filters even if artifact_source_order.active were stale.
    _apply_events(
        settings,
        "b-edge-2",
        [
            {
                "operation": "delete",
                "entity": "message",
                "external_id": "m-04-del",
                "source_updated_at": "2026-01-01T00:10:00Z",
            },
            {
                "operation": "redact",
                "entity": "message",
                "external_id": "m-05-red",
                "source_updated_at": "2026-01-01T00:10:01Z",
                "payload": {"reason": "Synthetic test redaction"},
            },
        ],
    )
    raw_del_id = artifact_id("chat", "default", "message", "m-06-rawdel")
    with connect_artifact_db(settings.artifact_db) as conn:
        conn.execute(
            "UPDATE artifacts SET deleted_at = '2026-01-01T00:11:00Z' WHERE artifact_id = ?",
            (raw_del_id,),
        )
        # Also insert a placeholder row (last_event_id = '') and mixed int/float order_value
        # and an explicit order_group=3 row with order_value=0 to exercise all tie/group paths.
        placeholder_id = artifact_id("chat", "default", "message", "m-placeholder")
        conn.execute(
            "INSERT INTO artifacts (artifact_id, entity, source, source_instance, external_id, "
            "parent_artifact_id, title, author_name, text_content, occurred_at, source_updated_at, "
            "first_observed_at, last_observed_at, last_event_id, payload_json, payload_sha256) "
            "VALUES (?, 'message', 'chat', 'default', 'm-placeholder', ?, 'Edge Conv', 'Nora', "
            "'placeholder body', '2026-01-01T00:05:30Z', '2026-01-01T00:05:30Z', "
            "'2026-01-01T00:05:30Z', '2026-01-01T00:05:30Z', '', '{}', ?)",
            (placeholder_id, conv_id, "0" * 64),
        )
        conn.execute(
            "INSERT INTO artifact_source_order VALUES (?, ?, 'message', 1, 2, 1767225930.5)",
            (placeholder_id, conv_id),
        )
        notime_b_id = artifact_id("chat", "default", "message", "m-10-notime-b")
        conn.execute(
            "UPDATE artifact_source_order SET order_group = 3, order_value = 0 WHERE artifact_id = ?",
            (notime_b_id,),
        )
        conn.commit()

    search = ArtifactSearch(settings)
    scopes: list[ArtifactScope | None] = [
        None,
        ArtifactScope(author_name="Nora"),
        ArtifactScope(
            date_from=datetime(2026, 1, 1, 0, 1, 30, tzinfo=timezone.utc),
            date_to=datetime(2026, 1, 1, 0, 6, 30, tzinfo=timezone.utc),
        ),
        ArtifactScope(parent=conv_id),
        ArtifactScope(entities=("meeting",)),
    ]
    for scope in scopes:
        hits = search.search("cobalt", scope=scope, limit=20)
        assert hits, f"Expected hits for scope={scope}"
        excerpts, _ = _reference_row_number_build_excerpts(search, hits, scope=scope, query="cobalt")
        assert excerpts
        # Ensure deleted, redacted, raw-deleted, and placeholder texts never leak into excerpts.
        combined = "\n".join(ex.text for ex in excerpts)
        assert "deleted neighbor" not in combined
        assert "redacted neighbor" not in combined
        assert "raw sql deleted" not in combined
        assert "placeholder body" not in combined
    # Also verify before_n == 0 and after_n == 0 edge cases without error.
    all_hits = search.search("cobalt", limit=20)
    with patch.object(constants, "EXCERPT_WINDOW_BEFORE", 0):
        ex_no_before, _ = _reference_row_number_build_excerpts(search, all_hits, query="cobalt")
        assert ex_no_before
    with patch.object(constants, "EXCERPT_WINDOW_AFTER", 0):
        ex_no_after, _ = _reference_row_number_build_excerpts(search, all_hits, query="cobalt")
        assert ex_no_after
    # Also verify single-anchor query path (no UNION ALL wrapper).
    ex_single, _ = _reference_row_number_build_excerpts(search, [all_hits[0]], query="cobalt")
    assert len(ex_single) == 1
    assert meet_id  # referenced meeting container exists


def test_build_excerpts_neighbor_query_plan_uses_covering_index_without_temp_btree(
    tmp_path: Path,
) -> None:
    """EXPLAIN QUERY PLAN for neighbor SQL must use artifact_source_order_neighbors with no temp B-tree."""
    settings = _settings(tmp_path)
    events: list[dict[str, object]] = [
        _container_event("conversation", "conv-eqp", "2026-01-01T00:00:00Z", title="EQP Conv"),
    ]
    for i in range(30):
        events.append(
            _msg_event(
                f"m-{i:02d}",
                "conv-eqp",
                f"quartzite message {i}",
                f"2026-01-01T00:{i:02d}:00Z",
                seq=i + 1,
                author="Nora" if i % 2 == 0 else "Caleb",
            )
        )
    _apply_events(settings, "b-eqp", events)
    search = ArtifactSearch(settings)
    hits = search.search("quartzite", limit=20)
    assert len(hits) >= 10

    captured_sql: list[tuple[str, tuple[object, ...] | list[object]]] = []
    real_connect = sqlite3.connect

    class _RecordingConnection(sqlite3.Connection):
        def execute(self, sql: str, parameters=()):
            if "artifact_source_order" in sql and "ORDER BY o.order_group" in sql:
                captured_sql.append((sql, list(parameters)))
            return super().execute(sql, parameters)

    def traced_connect(*args, **kwargs):
        kwargs["factory"] = _RecordingConnection
        return real_connect(*args, **kwargs)

    scopes = [
        None,
        ArtifactScope(source="chat", source_instance="default", author_name="Nora"),
        ArtifactScope(
            date_from=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            date_to=datetime(2026, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
        ),
        ArtifactScope(parent=artifact_id("chat", "default", "conversation", "conv-eqp")),
    ]
    for scope in scopes:
        captured_sql.clear()
        scoped_hits = search.search("quartzite", scope=scope, limit=15)
        assert scoped_hits
        with patch.object(sqlite3, "connect", traced_connect):
            excerpts, _ = search.build_excerpts(scoped_hits, scope=scope, query="quartzite")
        assert excerpts
        assert len(captured_sql) == 2, f"Expected 2 batched neighbor queries (before/after), got {len(captured_sql)}"
        with connect_artifact_db(settings.artifact_db, read_only=True) as conn:
            for sql, params in captured_sql:
                plan_lines = [
                    str(row["detail"])
                    for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)
                ]
                assert any(
                    "USING COVERING INDEX artifact_source_order_neighbors" in line
                    for line in plan_lines
                ), f"Missing covering index in plan for scope={scope}: {plan_lines}"
                assert not any(
                    "USE TEMP B-TREE FOR ORDER BY" in line for line in plan_lines
                ), f"Unexpected TEMP B-TREE in plan for scope={scope}: {plan_lines}"


def test_short_reply_exact_repeat_collapses_same_parent_author_and_preserves_question_recall(
    tmp_path: Path,
) -> None:
    """Short replies keep up to 5 newest copies; querying the reply words returns recent contexts,
    while querying an earlier question still finds and expands older collapsed replies."""
    settings = _settings(tmp_path)
    events = [
        _container_event("conversation", "conv-short", "2026-01-01T00:00:00Z", title="Short Replies"),
    ]
    topics = [
        "database failover on Friday",
        "cache warm-up policy",
        "TLS certificate rotation",
        "queue retry backoff",
        "billing webhook timeout",
        "archive legacy logs tomorrow",
        "region drain rehearsal",
    ]
    for i, topic in enumerate(topics):
        events.append(_msg_event(f"q{i}", "conv-short", f"Should we approve {topic}?", f"2026-01-01T{i:02d}:01:00Z", seq=i*2+1, author="Caleb"))
        events.append(_msg_event(f"a{i}", "conv-short", "Approved", f"2026-01-01T{i:02d}:02:00Z", seq=i*2+2, author="Nora"))
    # Same short text by a different author stays separate.
    events.append(_msg_event("alex0", "conv-short", "Approved", "2026-01-01T12:00:00Z", seq=50, author="Alex"))
    _apply_events(settings, "b-short", events)
    search = ArtifactSearch(settings)

    # Querying the reply word itself ("Approved") returns Nora's 5 newest copies (a2..a6)
    # plus Alex's copy, collapsing only Nora's oldest copies (a0, a1).
    reply_hits = search.search("Approved", limit=20)
    reply_ids = {h.external_id for h in reply_hits}
    assert reply_ids == {"a2", "a3", "a4", "a5", "a6", "alex0"}
    excerpts, _ = search.build_excerpts(reply_hits, query="Approved")
    combined = "\n".join(ex.text for ex in excerpts)
    assert "region drain rehearsal" in combined
    assert "TLS certificate rotation" in combined
    assert "database failover on Friday" not in combined

    # Querying the earlier topic ("database failover") still finds q0 and expands Nora's a0 reply.
    failover_hits = search.search("database failover", limit=10)
    assert [h.external_id for h in failover_hits] == ["q0"]
    failover_excerpts, _ = search.build_excerpts(failover_hits, query="database failover")
    assert len(failover_excerpts) == 1
    assert "Nora: Approved" in failover_excerpts[0].text

    # Direct ID lookup still retrieves the oldest collapsed reply a0.
    a0_id = artifact_id("chat", "default", "message", "a0")
    assert search.get(f"artifact://message/{a0_id}") is not None
