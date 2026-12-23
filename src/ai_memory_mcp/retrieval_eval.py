"""Graded retrieval evaluation and regression gate.

This module runs a frozen, graded query set against the complete
``MemoryService.recall`` pipeline and against a plain BM25 baseline built from
the same corpus. It reports MRR@10, recall@5, graded nDCG@10, the share of
multi-note cases with every target note, restricted-content leaks, scope
leaks, and latency per split (dev and holdout) and per category. A no-answer
case has no target. It checks for leaks only.

The gate has three tiers. Tier A holds invariants: no restricted or scope leak,
and an active-first rate of 1.0. Tier B compares production with
the fair BM25 baseline: production must not be below BM25 on the dev split and
on all cases, and it must be non-inferior on the holdout split within a margin
that shrinks as the holdout grows, with a paired bootstrap check. Tier C guards
against a regression from the checked-in baseline of the configuration and
against a large gap between the dev and the holdout advantage over BM25.

Tier A and Tier C gate every configuration. Tier B gates a configuration with
a second-stage reranker. Without a reranker, the gate reports Tier B but does
not fail on it: the hashed configuration without a reranker is the offline
safety and regression floor, not the quality target.

``eval_framework.run_realistic_evaluation`` is a smoke test for mutation and
masking workflows. This module is the retrieval quality gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence
from unittest import mock

import yaml

from . import constants
from .evidence_check import (
    GRADER_VERSION,
    RawArtifactRecord,
    contains_whole_value,
    find_response_leaks,
    has_affirmative_value,
    line_grounded,
    non_inferiority_verdict,
    paired_grouped_bootstrap,
    paired_grouped_bootstrap_many,
    response_citation_map,
    response_execution_ok,
    substantive_span,
    unique_segment_key,
    validate_tolerance,
    verify_raw_provenance,
)
from .frontmatter import split_frontmatter

SCHEMA_VERSION = 1
LOCK_NAME = "eval-lock.json"
BASELINE_NAME = "baseline.json"
SUITES: dict[str, str] = {
    "eval": "eval",
    "hard": "eval-hard",
}
SUITE_CHOICES = tuple(SUITES)
VECTOR_LIFT_CATEGORIES: tuple[str, ...] = (
    "paraphrase_zero_overlap",
    "unidentified_entity",
)
RERANKERS = ("none", "gte")
BASELINE_PROVIDERS = ("hashed", "model2vec")
SHIPPING_PROVIDER = "model2vec"
SHIPPING_RERANKER = constants.DEFAULT_RERANKER
DEFAULT_TOLERANCE = 0.02
RESULT_DEPTH = 10
# Freshness scoring depends on the current time. A fixed ranking clock keeps
# fixture results identical from one month to the next.
FIXED_CLOCK = datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc)
HEADLINE_METRICS = (
    "mrr_at_10",
    "rank_1_rate",
    "recall_at_5",
    "ndcg_at_10",
    "active_first_rate",
    # Share of the cases with two or more grade-2 targets that return all of them.
    "all_targets_rate",
)
# Tier B: production must not be below BM25 on these metrics.
BM25_FLOOR_METRICS = ("mrr_at_10", "ndcg_at_10")
# Paired bootstrap of production minus BM25 over answerable cases.
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_METRICS = (
    ("mrr_at_10", "rr"),
    ("recall_at_5", "recall_at_5"),
    ("ndcg_at_10", "ndcg_at_10"),
)
# Tier C: the dev advantage over BM25 minus the holdout advantage (MRR@10).
GENERALIZATION_GAP_WARN = 0.08
GENERALIZATION_GAP_FAIL = 0.05
GENERALIZATION_GAP_FAIL_MIN_HOLDOUT = 150
# Frozen holdout non-inferiority schedule: (minimum answerable holdout cases,
# MRR@10 margin). The nDCG@10 margin is 0.75 times the MRR@10 margin.
NON_INFERIORITY_SCHEDULE = ((250, 0.0), (150, 0.010), (100, 0.015), (0, 0.030))
NDCG_MARGIN_RATIO = 0.75
SPLITS = ("dev", "holdout")
CATEGORIES = (
    "exact_identifier",
    "frontmatter_identifier",
    "error_string",
    "path",
    "paraphrase",
    "multi_hop",
    "superseded",
    "scope_isolation",
    "same_stem",
    "section_targeting",
    "raw_chat_lead",
    "short_message",
    "bot_exact_id",
    "no_answer",
    "restricted",
    "scoped_multi_note",
    "scoped_no_answer",
)
_STOPWORDS = frozenset(
    """a about after all am an and any anything are as at be been before being
    besides but by can can't could did didn't do does doesn't don't for from get
    getting got had has have how i if in into is it its just may me my new no
    not now of on one or our out should so some still than that the their them
    then there these they this those to too up us use used using was we were
    what when where which while who whom whose why will with would you your""".split()
)


def baseline_name(reranker: str = "none") -> str:
    """Return the baseline file name for a reranker configuration.

    Each configuration has its own regression reference: ``baseline.json``
    without a reranker, and ``baseline-<reranker>.json`` with one.
    """
    if reranker not in RERANKERS:
        raise ValueError(f"unknown reranker {reranker!r}")
    return BASELINE_NAME if reranker == "none" else f"baseline-{reranker}.json"


def bm25_tier_gates(reranker: str | None) -> bool:
    """Return True when Tier B (the BM25 comparison) gates the configuration."""
    return (reranker or "none") != "none"


def normalize_suite(suite: str = "eval") -> str:
    """Normalize a suite name or raise ValueError for an unknown suite."""
    if suite not in SUITES:
        choices = ", ".join(SUITE_CHOICES)
        raise ValueError(f"Unknown evaluation suite {suite!r}. Use one of: {choices}.")
    return suite


def eval_root(suite: str = "eval") -> Path:
    """Return the benchmark directory for the selected evaluation suite."""
    key = normalize_suite(suite)
    return Path(__file__).resolve().parents[2] / "benchmarks" / SUITES[key]


# ---------------------------------------------------------------------------
# Contract lock
# ---------------------------------------------------------------------------
def contract_files(root: Path) -> list[Path]:
    paths = [root / "cases.json", root / "fixtures" / "artifacts.json"]
    vault = root / "fixtures" / "vault"
    paths.extend(
        sorted(vault.rglob("*.md"), key=lambda item: item.relative_to(root).as_posix())
    )
    sources_dir = root / "fixtures" / "sources"
    if sources_dir.is_dir():
        paths.extend(
            sorted(sources_dir.rglob("*.md"), key=lambda item: item.relative_to(root).as_posix())
        )
    return paths


def contract_digest(root: Path) -> tuple[str, list[str]]:
    digest = hashlib.sha256()
    names: list[str] = []
    for path in contract_files(root):
        relative = path.relative_to(root).as_posix()
        names.append(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), names


def verify_contract(root: Path) -> str:
    lock_path = root / LOCK_NAME
    if not lock_path.is_file():
        raise RuntimeError(f"The evaluation contract is not frozen: {LOCK_NAME} is missing.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    digest, names = contract_digest(root)
    if lock.get("sha256") != digest or lock.get("files") != names:
        raise RuntimeError(
            "The evaluation contract changed. Restore the cases and fixtures, "
            "or refresh the lock on purpose with --refresh-lock."
        )
    return digest


def write_lock(root: Path) -> str:
    digest, names = contract_digest(root)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": digest,
        "files": names,
    }
    (root / LOCK_NAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return digest


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def load_cases(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("The cases file must contain a non-empty 'cases' list.")
    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not case_id or case_id in seen:
            raise ValueError(f"Each case needs a unique id: {case_id!r}")
        seen.add(case_id)
        if case.get("split") not in SPLITS:
            raise ValueError(f"Case {case_id} has an invalid split.")
        if not str(case.get("query", "")).strip():
            raise ValueError(f"Case {case_id} has an empty query.")
        graded = case.get("relevant", [])
        if not (case.get("no_answer") or case.get("restricted")) and not any(
            int(item.get("grade", 0)) >= 2 for item in graded
        ):
            raise ValueError(f"Case {case_id} needs at least one grade 2 target.")
        for item in graded:
            if ("id" in item) == ("artifact" in item):
                raise ValueError(f"Case {case_id} target needs exactly one of id or artifact.")
            if int(item.get("grade", 0)) not in (1, 2):
                raise ValueError(f"Case {case_id} target grade must be 1 or 2.")
    return payload


# ---------------------------------------------------------------------------
# World construction
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class FixtureDocument:
    memory_id: str
    path: str
    title: str
    scalars: dict[str, str]
    scopes: dict[str, frozenset[str]]
    body: str
    sections: dict[str, str]
    restricted: bool = False
    superseded_slices: frozenset[str] = frozenset()


@dataclass(slots=True)
class EvalWorld:
    settings: Any
    restricted_ids: set[str]
    restricted_canaries: list[str]
    hidden_rel_paths: tuple[str, ...] = ()
    artifact_records: dict[str, RawArtifactRecord] = field(default_factory=dict)
    artifact_by_uri: dict[str, str] = field(default_factory=dict)
    artifact_text: dict[str, str] = field(default_factory=dict)
    artifact_titles: dict[str, str] = field(default_factory=dict)
    documents: dict[str, FixtureDocument] = field(default_factory=dict)
    corpus: dict[str, int] = field(default_factory=dict)


def _is_hidden_fixture_path(path: Path, hidden_paths: tuple[Path, ...]) -> bool:
    from .config import is_path_hidden

    return bool(hidden_paths) and is_path_hidden(path, hidden_paths)


def _frontmatter_memory_id(path: Path) -> str | None:
    raw = path.read_text(encoding="utf-8-sig")
    header, _ = split_frontmatter(raw)
    if header is None:
        return None
    try:
        metadata = yaml.safe_load(header) or {}
    except yaml.YAMLError:
        return None
    value = metadata.get("memory_id") if isinstance(metadata, dict) else None
    return str(value) if value else None


def _restricted_ids(
    sources: tuple[tuple[str, Path], ...],
    hidden_paths: tuple[Path, ...],
) -> tuple[set[str], tuple[str, ...]]:
    found: set[str] = set()
    hidden_rels: list[str] = []
    if not hidden_paths:
        return found, ()
    for source_id, root in sources:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            if not _is_hidden_fixture_path(path, hidden_paths):
                continue
            relative = path.relative_to(root).as_posix()
            indexed = f"{source_id}/{relative}"
            memory_id = _frontmatter_memory_id(path)
            if memory_id:
                found.add(memory_id)
            found.add(f"path:{indexed}".casefold())
            hidden_rels.append(indexed)
            hidden_rels.append(relative)
        for hidden_entry in hidden_paths:
            try:
                rel_dir = hidden_entry.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if rel_dir and rel_dir != ".":
                hidden_rels.append(f"{source_id}/{rel_dir}")
                hidden_rels.append(rel_dir)
    return found, tuple(dict.fromkeys(hidden_rels))


def strip_headings(text: str) -> str:
    """Remove Markdown heading lines and slice marker lines from ``text``."""
    return "\n".join(
        line for line in text.splitlines()
        if not re.match(r"^\s*(?:#{1,6}\s+|%%\s*slice:.*%%\s*$)", line)
    ).strip()


def _parse_markdown_sections(body: str) -> tuple[dict[str, str], set[str]]:
    """Parse section text hierarchically and note non-active slice headings."""
    sections: dict[str, list[str]] = {}
    active: list[tuple[int, str]] = []
    superseded: set[str] = set()
    current = ""
    for line in body.splitlines():
        if m := re.match(r"^(#{1,6})\s+(.*?)\s*$", line):
            level, current = len(m.group(1)), _normalize(m.group(2))
            while active and active[-1][0] >= level:
                active.pop()
            active.append((level, current))
            sections.setdefault(current, [])
        elif m := re.match(r"^\s*%%\s*slice:(.*)%%\s*$", line):
            if re.search(r"\bstatus=(?:superseded|archived)\b", m.group(1), re.I):
                superseded.add(current)
        else:
            for _, name in active:
                sections[name].append(line)
    return {k: "\n".join(v) for k, v in sections.items()}, superseded


def _norm_scope(value: Any) -> str:
    return str(value or "").strip().casefold()


def _parse_fixture_documents(
    vault: Path,
    *,
    extra_sources: tuple[tuple[str, Path], ...] = (),
    hidden_paths: tuple[Path, ...] = (),
) -> dict[str, FixtureDocument]:
    """Parse fixture notes using the single production document/scope rules."""
    from .index import document_scope_aliases
    from .text import parse_document

    documents: dict[str, FixtureDocument] = {}
    all_sources = (("core", vault), *extra_sources)
    for source_id, root in all_sources:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            relative = path.relative_to(root)
            try:
                doc = parse_document(path, root, source_id=source_id)
            except (OSError, UnicodeError, ValueError, TypeError):
                continue
            if doc.memory_id.startswith("path:"):
                continue
            prod_aliases = document_scope_aliases(doc)
            scopes = {
                "project": frozenset(prod_aliases["project"]),
                "repository": frozenset(prod_aliases["repository"]),
                "ticket": frozenset(prod_aliases["ticket"]),
            }
            sections, superseded = _parse_markdown_sections(doc.body)
            documents[doc.memory_id] = FixtureDocument(
                memory_id=doc.memory_id,
                path=relative.as_posix(),
                title=doc.title.strip(),
                scalars={
                    "status": _norm_scope(doc.status),
                    "root_scope": _norm_scope(doc.root_scope),
                    "record_type": _norm_scope(doc.record_type),
                    "collection": _norm_scope(doc.collection),
                    "scope_kind": _norm_scope(doc.scope_kind),
                    "scope_id": _norm_scope(doc.scope_id),
                },
                scopes=scopes,
                body=doc.body,
                sections=sections,
                restricted=_is_hidden_fixture_path(path, hidden_paths),
                superseded_slices=frozenset(superseded),
            )
    return documents


def _parsed_batches(payload: dict[str, Any]) -> list[Any]:
    from .artifacts.models import ArtifactBatchManifest, ArtifactEvent, ParsedArtifactBatch

    batches = []
    for batch in payload.get("batches", []):
        events = batch["events"]
        manifest = ArtifactBatchManifest.model_validate(
            {
                "schema": "ai-memory/artifact-batch@1",
                "record": "batch",
                "batch_id": batch["batch_id"],
                "source": batch["source"],
                "source_instance": batch["source_instance"],
                "observed_at": batch["observed_at"],
                "event_count": len(events),
            }
        )
        batches.append(
            ParsedArtifactBatch(
                manifest=manifest,
                events=[ArtifactEvent.model_validate(item) for item in events],
                input_sha256=hashlib.sha256(
                    json.dumps(events, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            )
        )
    return batches


def _copy_sqlite(source: Path, target: Path) -> None:
    # The backup API copies a consistent snapshot and never writes the source.
    with sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True) as reader:
        with sqlite3.connect(target) as writer:
            reader.backup(writer)
    writer.close()
    reader.close()


def open_built_world(
    work_dir: Path,
    *,
    embedding_provider: str = "hashed",
    restricted_canaries: Sequence[str] = (),
    reranker: str = "none",
    hidden_subpaths: Sequence[str] = (),
    log_dir: Path | None = None,
    read_only_artifacts: bool = False,
) -> EvalWorld:
    """Open an already-populated evaluation world in ``work_dir``."""
    from .config import MemorySource, Settings

    vault_copy = work_dir / "vault"
    state_dir = work_dir / "state"
    sources_copy = work_dir / "sources"
    retrieval_sources_list: list[MemorySource] = []
    copied_sources: dict[str, Path] = {}
    if sources_copy.is_dir():
        for child in sorted(sources_copy.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                source_id = child.name.casefold()
                retrieval_sources_list.append(MemorySource(source_id=source_id, root=child))
                copied_sources[source_id] = child

    hidden_paths_list: list[Path] = []
    if hidden_subpaths:
        for entry in hidden_subpaths:
            norm = str(entry).replace("\\", "/").strip("/")
            if "/" in norm:
                src_id, rel = norm.split("/", 1)
                if src_id in copied_sources:
                    hidden_paths_list.append(copied_sources[src_id] / rel)
                    continue
            if norm in copied_sources:
                hidden_paths_list.append(copied_sources[norm])
    elif "private" in copied_sources:
        # Default fixture convention: hide subfolders or files under sources/private/.
        private_root = copied_sources["private"]
        private_children = sorted(
            child for child in private_root.iterdir() if not child.name.startswith(".")
        )
        hidden_paths_list.extend(private_children or [private_root])

    hidden_paths = tuple(hidden_paths_list)
    settings = Settings(
        memory_root=vault_copy,
        state_dir=state_dir,
        log_dir=log_dir,
        graph_path=state_dir / "graph.json",
        retrieval_sources=tuple(retrieval_sources_list),
        hidden_paths=hidden_paths,
        embedding_provider=embedding_provider,
        artifact_db=state_dir / "artifacts.sqlite3",
        artifact_objects_dir=state_dir / "artifact-objects",
        artifact_backup_dir=state_dir / "artifact-backups",
        reranker=reranker,
    )
    extra_source_pairs = tuple((src.source_id, src.root) for src in settings.retrieval_sources)
    all_source_pairs = ((settings.primary_source_id, vault_copy), *extra_source_pairs)
    restricted_ids, hidden_rel_paths = _restricted_ids(all_source_pairs, hidden_paths)
    world = EvalWorld(
        settings=settings,
        restricted_ids=restricted_ids,
        restricted_canaries=list(restricted_canaries),
        hidden_rel_paths=hidden_rel_paths,
        documents=_parse_fixture_documents(
            vault_copy,
            extra_sources=extra_source_pairs,
            hidden_paths=hidden_paths,
        ),
    )
    conn_target = (
        f"{settings.artifact_db.resolve().as_uri()}?mode=ro"
        if read_only_artifacts
        else str(settings.artifact_db)
    )
    with sqlite3.connect(conn_target, uri=read_only_artifacts) as connection:
        rows = connection.execute(
            "SELECT a.artifact_id, a.source, a.source_instance, a.entity, a.external_id, "
            "a.author_name, a.occurred_at, a.text_content, a.title, "
            "p.entity, p.artifact_id, p.title "
            "FROM artifacts a "
            "LEFT JOIN artifacts p ON p.artifact_id = a.parent_artifact_id "
            "WHERE a.deleted_at IS NULL"
        ).fetchall()
    connection.close()
    for (
        artifact_id,
        source,
        source_instance,
        entity,
        external_id,
        author_name,
        occurred_at,
        text,
        title,
        parent_entity,
        parent_id,
        parent_title,
    ) in rows:
        uri = f"artifact://{entity}/{artifact_id}"
        parent_uri = f"artifact://{parent_entity}/{parent_id}" if (parent_entity and parent_id) else None
        world.artifact_records[uri] = RawArtifactRecord(
            artifact_id=str(artifact_id),
            artifact_uri=uri,
            entity=str(entity),
            source=str(source or ""),
            source_instance=str(source_instance or ""),
            external_id=str(external_id),
            text=str(text or ""),
            author_name=str(author_name) if author_name else None,
            occurred_at=str(occurred_at) if occurred_at else None,
            parent_artifact_uri=parent_uri,
        )
        world.artifact_by_uri[uri] = external_id
        if title or parent_title:
            world.artifact_titles[uri] = str(title or parent_title)
        if text:
            world.artifact_text[external_id] = text
    all_md_paths = [
        path
        for _sid, root in all_source_pairs
        if root.is_dir()
        for path in root.rglob("*.md")
    ]
    world.corpus = {
        "markdown_files": len(all_md_paths),
        "restricted_files": sum(
            1 for path in all_md_paths if _is_hidden_fixture_path(path, hidden_paths)
        ),
        "artifacts": len(rows),
        "artifacts_with_text": sum(1 for rec in world.artifact_records.values() if rec.text),
    }
    return world


def build_world(
    work_dir: Path,
    *,
    vault: Path,
    artifacts_json: Path | None = None,
    artifact_db: Path | None = None,
    embedding_provider: str = "hashed",
    restricted_canaries: list[str] | None = None,
    reranker: str = "none",
    sources_dir: Path | None = None,
    hidden_subpaths: Sequence[str] = (),
) -> EvalWorld:
    """Copy the corpus into ``work_dir`` and ingest raw artifacts."""
    from .artifacts.schema import migrate_artifact_db
    from .artifacts.store import ArtifactStore
    from .config import Settings

    vault_copy = work_dir / "vault"
    state_dir = work_dir / "state"
    shutil.copytree(vault, vault_copy)
    state_dir.mkdir(parents=True, exist_ok=True)

    resolved_sources_dir = sources_dir
    if resolved_sources_dir is None:
        sibling_sources = vault.parent / "sources"
        if sibling_sources.is_dir():
            resolved_sources_dir = sibling_sources

    if resolved_sources_dir is not None and resolved_sources_dir.is_dir():
        shutil.copytree(resolved_sources_dir, work_dir / "sources")

    bootstrap_settings = Settings(
        memory_root=vault_copy,
        state_dir=state_dir,
        graph_path=state_dir / "graph.json",
        embedding_provider=embedding_provider,
        artifact_db=state_dir / "artifacts.sqlite3",
        artifact_objects_dir=state_dir / "artifact-objects",
        artifact_backup_dir=state_dir / "artifact-backups",
        reranker=reranker,
    )
    if artifact_db is not None:
        _copy_sqlite(artifact_db, bootstrap_settings.artifact_db)
    migrate_artifact_db(bootstrap_settings)
    if artifacts_json is not None:
        payload = json.loads(artifacts_json.read_text(encoding="utf-8"))
        store = ArtifactStore(bootstrap_settings)
        for batch in _parsed_batches(payload):
            store.apply_batch(batch)
    return open_built_world(
        work_dir,
        embedding_provider=embedding_provider,
        restricted_canaries=restricted_canaries or (),
        reranker=reranker,
        hidden_subpaths=hidden_subpaths,
    )


@contextmanager
def fixed_ranking_clock(now: datetime = FIXED_CLOCK) -> Iterator[None]:
    """Pin the time used by freshness scoring during an evaluation run."""
    from . import retrieval as retrieval_module
    from . import service as service_module

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return now if tz is None else now.astimezone(tz)

    original_merge = service_module.merge_artifact_evidence

    def merge_with_fixed_clock(*args: Any, **kwargs: Any) -> Any:
        kwargs["now"] = now
        return original_merge(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(retrieval_module, "datetime", _FixedDatetime))
        stack.enter_context(
            mock.patch.object(service_module, "merge_artifact_evidence", merge_with_fixed_clock)
        )
        yield


# ---------------------------------------------------------------------------
# Ranked lists and grading
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class RankedItem:
    key: str
    memory_id: str
    heading: str
    text: str
    path: str = ""
    artifact_ids: tuple[str, ...] = ()
    cited: bool = True
    artifact_uri: str | None = None
    supporting_artifact_uris: tuple[str, ...] = ()
    author_name: str = ""
    occurred_at: str | None = None
    parent_artifact_uri: str | None = None
    slice_status: str = "active"
    slice_id: str = ""
    line_start: int | None = None
    line_end: int | None = None


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _artifact_matches(
    world: EvalWorld,
    uri: str | None,
    supporting_uris: Iterable[str] = (),
) -> tuple[str, ...]:
    matches: list[str] = []
    for candidate_uri in (uri, *supporting_uris):
        if not candidate_uri:
            continue
        rec = world.artifact_records.get(candidate_uri)
        external_id = rec.external_id if rec is not None else world.artifact_by_uri.get(candidate_uri)
        if external_id:
            if external_id not in matches:
                matches.append(external_id)
    return tuple(matches)


def _slice_key(memory_id: str, heading: str) -> str:
    """Identify one slice of a note.

    Two slices of one note are different results. A preface or a wrong
    section must not hide the target section that ranks after it.
    """
    return f"id:{memory_id}#{_normalize(heading)}"


def _distilled_citation_matches(world: EvalWorld, memory_id: str, cited_paths: set[str]) -> bool:
    if not cited_paths:
        return False
    doc = world.documents.get(memory_id)
    if doc is None:
        return any(bool(p.strip()) for p in cited_paths)
    doc_path = doc.path.replace("\\", "/").casefold()
    for path in cited_paths:
        norm_path = path.replace("\\", "/").strip().casefold()
        if not norm_path:
            continue
        if norm_path == doc_path or norm_path.endswith(f"/{doc_path}"):
            return True
    return False


def production_items(world: EvalWorld, response: Any) -> list[RankedItem]:
    citation_map = response_citation_map(response)
    paths = {citation.memory_id: citation.path for citation in (getattr(response, "citations", None) or ())}
    items: list[RankedItem] = []
    for evidence in response.evidence:
        cited_paths = citation_map.get(evidence.memory_id, set())
        slice_id = str(getattr(evidence, "slice_id", "") or "")
        slice_status = str(getattr(evidence, "slice_status", "active") or "active")
        raw_line_start = getattr(evidence, "line_start", None)
        raw_line_end = getattr(evidence, "line_end", None)
        line_start = int(raw_line_start) if raw_line_start else None
        line_end = int(raw_line_end) if raw_line_end else None
        if evidence.evidence_class == "distilled":
            is_cited = _distilled_citation_matches(world, evidence.memory_id, cited_paths)
            seg_key = unique_segment_key(
                evidence_class="distilled",
                memory_id=evidence.memory_id,
                heading=evidence.heading,
                slice_id=slice_id or None,
                line_start=line_start,
                line_end=line_end,
                text=evidence.text,
            )
            items.append(
                RankedItem(
                    key=seg_key,
                    memory_id=evidence.memory_id,
                    heading=evidence.heading,
                    text=evidence.text,
                    path=paths.get(evidence.memory_id, ""),
                    cited=is_cited,
                    slice_status=slice_status,
                    slice_id=slice_id,
                    line_start=line_start,
                    line_end=line_end,
                )
            )
            continue
        art_uri = evidence.artifact_uri or ""
        supporting = tuple(getattr(evidence, "supporting_artifact_uris", ()) or ())
        is_cited = bool(art_uri and art_uri in cited_paths)
        matched = _artifact_matches(
            world,
            art_uri or None,
            supporting,
        )
        seg_key = unique_segment_key(
            evidence_class=evidence.evidence_class,
            memory_id=evidence.memory_id,
            heading=evidence.heading,
            artifact_uri=art_uri or None,
            text=evidence.text,
        )
        items.append(
            RankedItem(
                key=seg_key,
                memory_id=evidence.memory_id,
                heading=evidence.heading,
                text=evidence.text,
                path=art_uri,
                artifact_ids=matched,
                cited=is_cited,
                artifact_uri=art_uri or None,
                supporting_artifact_uris=supporting,
                author_name=str(getattr(evidence, "author_name", "") or ""),
                occurred_at=getattr(evidence, "occurred_at", None),
                parent_artifact_uri=getattr(evidence, "parent_artifact_uri", None),
                slice_status=slice_status,
                slice_id=slice_id,
                line_start=line_start,
                line_end=line_end,
            )
        )
    return items


def _target_key(target: dict[str, Any]) -> str:
    if "artifact_uri" in target:
        return f"art:{target['artifact_uri']}"
    return f"art:{target['artifact']}" if "artifact" in target else f"id:{target['id']}"


_REDACTION_RE = re.compile(r"\[redacted(?:_[a-z_]+)?\]", re.I)
_SPEAKER_RE = re.compile(r"^[^:\n]{1,48}:\s+")
_STAMP_SPEAKER_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?Z?\s+)?[^:\n]{1,48}:\s+"
)


def _substantive(line: str, source: str) -> bool:
    return substantive_span(line, source)


def _line_grounded(line: str, source: str) -> bool:
    return line_grounded(line, source)


def _raw_excerpt_lines_clean(
    item: RankedItem,
    world: EvalWorld,
    allowed_records: list[RawArtifactRecord],
) -> bool:
    """Verify every non-empty line in a raw excerpt comes from its anchor or same-parent siblings."""
    body = strip_headings(item.text)
    raw_lines = [line.strip() for line in body.splitlines() if line.strip()]
    if not raw_lines:
        return False
    allowed_texts = [_normalize(rec.text) for rec in allowed_records if rec.text]
    allowed_headers: set[str] = set()
    if item.heading:
        allowed_headers.add(_normalize(item.heading))
    for rec in allowed_records:
        title = world.artifact_titles.get(rec.artifact_uri)
        if title:
            allowed_headers.add(_normalize(title))
        if rec.parent_artifact_uri:
            parent_title = world.artifact_titles.get(rec.parent_artifact_uri)
            if parent_title:
                allowed_headers.add(_normalize(parent_title))
    for idx, raw_line in enumerate(raw_lines):
        norm_line = _normalize(raw_line)
        if not norm_line:
            continue
        if idx == 0 and norm_line in allowed_headers:
            continue
        stripped = _normalize(_STAMP_SPEAKER_RE.sub("", raw_line, count=1))
        plain_stripped = _normalize(_SPEAKER_RE.sub("", raw_line, count=1))
        candidates = [c for c in dict.fromkeys((norm_line, stripped, plain_stripped)) if c]
        if not any(
            line_grounded(cand, src) for cand in candidates for src in allowed_texts
        ):
            return False
    return True


def _target_matches_raw_record(target: dict[str, Any], rec: RawArtifactRecord) -> bool:
    if "artifact_uri" in target:
        return rec.artifact_uri == str(target["artifact_uri"])
    if "artifact" in target and rec.external_id != str(target["artifact"]):
        return False
    if target.get("source") and rec.source.casefold() != str(target["source"]).casefold():
        return False
    if target.get("source_instance") and rec.source_instance.casefold() != str(target["source_instance"]).casefold():
        return False
    return True


def _has_real_raw_source_text(
    item: RankedItem,
    target: dict[str, Any],
    world: EvalWorld,
    expected_text: str,
) -> bool:
    """Verify raw artifact provenance, grounding, and affirmative answer span."""
    body = strip_headings(item.text)
    normalized_body = _normalize(body)
    if not normalized_body:
        return False
    candidate_uris = [
        uri
        for uri in (item.artifact_uri, *item.supporting_artifact_uris)
        if isinstance(uri, str) and uri
    ]
    has_structured_records = bool(
        item.artifact_uri and item.artifact_uri in world.artifact_records
    )
    if has_structured_records:
        anchor_rec = world.artifact_records[item.artifact_uri]  # type: ignore[index]
        # Require every raw evidence item to carry canonical speaker/time/parent when present in SQLite.
        if anchor_rec.author_name and not (item.author_name or "").strip():
            return False
        if anchor_rec.occurred_at and not (item.occurred_at or "").strip():
            return False
        if anchor_rec.parent_artifact_uri and not (item.parent_artifact_uri or "").strip():
            return False
        ok, matched_uris = verify_raw_provenance(
            item,
            world.artifact_records,
            expected_text=expected_text,
        )
        if not ok:
            return False
        allowed_records: list[RawArtifactRecord] = []
        for uri in candidate_uris:
            rec = world.artifact_records.get(uri)
            if rec is None:
                continue
            if (
                anchor_rec.parent_artifact_uri
                and rec.parent_artifact_uri
                and rec.parent_artifact_uri != anchor_rec.parent_artifact_uri
            ):
                return False
            allowed_records.append(rec)
        if not _raw_excerpt_lines_clean(item, world, allowed_records):
            return False
        matching_target_uris = [
            uri
            for uri in matched_uris
            if _target_matches_raw_record(target, world.artifact_records[uri])
        ]
        return bool(matching_target_uris)

    # Backward-compatible path when unit tests populate world.artifact_text directly
    # (or for BM25Baseline synthetic artifact items without SQLite URIs).
    if "artifact_uri" in target:
        rec = world.artifact_records.get(str(target["artifact_uri"]))
        if rec is None:
            return False
        source = _normalize(rec.text)
    else:
        source = _normalize(world.artifact_text.get(str(target["artifact"]), ""))
    if not source:
        return False
    if expected_text and not has_affirmative_value(source, expected_text):
        return False
    if source in normalized_body:
        return True
    candidates = [
        normalized_body,
        *(
            _normalize(_STAMP_SPEAKER_RE.sub("", line, count=1))
            for line in body.splitlines()
            if line.strip()
        ),
        *(
            _normalize(_SPEAKER_RE.sub("", line, count=1))
            for line in body.splitlines()
            if line.strip()
        ),
    ]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if substantive_span(candidate, source) and line_grounded(candidate, source):
            if not expected_text or has_affirmative_value(candidate, expected_text):
                return True
    return False


def _has_real_source_text(item: RankedItem, target: dict[str, Any], world: EvalWorld | None) -> bool:
    """Require non-empty body text grounded in the target source (fail-closed when ``world`` is given)."""
    body = strip_headings(item.text)
    normalized_body = _normalize(body)
    if not normalized_body:
        return False
    expected_text = str(target.get("expected_text") or "")
    if expected_text and not has_affirmative_value(body, expected_text):
        return False
    if world is None:
        return True
    if "artifact" in target or "artifact_uri" in target:
        return _has_real_raw_source_text(item, target, world, expected_text)
    doc = world.documents.get(str(target["id"]))
    if doc is None:
        return False
    heading = target.get("heading")
    sec_norm = _normalize(strip_headings(doc.sections.get(_normalize(str(heading)), "") if heading else doc.body))
    doc_norm = _normalize(strip_headings(doc.body))
    if not sec_norm:
        return False
    raw_lines = [line for line in body.splitlines() if _normalize(line)]
    lines = [_normalize(line) for line in raw_lines]
    if doc.title and len(lines) > 1 and lines[0] == _normalize(doc.title):
        lines = lines[1:]
        raw_lines = raw_lines[1:]
    if not lines or not all(line_grounded(line, doc_norm) for line in lines):
        return False
    if expected_text:
        sec_grounded_lines = [
            raw for raw, norm in zip(raw_lines, lines)
            if line_grounded(norm, sec_norm)
        ]
        if not any(substantive_span(_normalize(raw), sec_norm) for raw in sec_grounded_lines):
            return False
        return any(
            has_affirmative_value(raw, expected_text) for raw in sec_grounded_lines
        ) or has_affirmative_value("\n".join(sec_grounded_lines), expected_text)
    return any(substantive_span(line, sec_norm) and line_grounded(line, sec_norm) for line in dict.fromkeys(lines))


def _item_grade(
    item: RankedItem,
    target: dict[str, Any],
    world: EvalWorld | None = None,
) -> int:
    if not item.cited:
        return 0
    grade = int(target["grade"])
    if "artifact" in target or "artifact_uri" in target:
        if "artifact_uri" in target:
            named = str(target["artifact_uri"]) in (item.artifact_uri, *item.supporting_artifact_uris)
        else:
            named = str(target["artifact"]) in item.artifact_ids
        return grade if (named and _has_real_source_text(item, target, world)) else 0
    if item.memory_id != target["id"] or not strip_headings(item.text):
        return 0
    heading = target.get("heading")
    note_target = {"id": target["id"], "grade": 1}
    if grade >= 2:
        if heading and not _contains_section(item, heading):
            return 1 if _has_real_source_text(item, note_target, world) else 0
        if not _has_real_source_text(item, target, world):
            return 1 if (target.get("expected_text") and _has_real_source_text(item, note_target, world)) else 0
    elif not _has_real_source_text(item, target, world):
        return 0
    return grade


def _contains_section(item: RankedItem, heading: str) -> bool:
    """Accept the target slice, or a larger excerpt that contains that section."""
    if _normalize(heading) in _normalize(item.heading):
        return True
    pattern = re.compile(r"^#{1,6}\s+" + re.escape(heading.strip()) + r"\s*$", re.I | re.M)
    return bool(pattern.search(item.text))


def _gain(grade: int) -> int:
    return 2**grade - 1


def grade_ranking(
    case: dict[str, Any],
    items: list[RankedItem],
    world: EvalWorld | None = None,
    *,
    complete_limit: int = 5,
) -> dict[str, Any]:
    """Grade one ranked list.

    Every returned item takes its real rank position, including duplicates.
    A target can earn credit from more than one slice, but its total gain never
    exceeds the gain of its own grade. A wrong section of the target note earns
    grade 1 first. The target section that ranks later still upgrades the target
    to grade 2. One excerpt that proves multiple targets credits each of them.
    """
    targets = case.get("relevant", [])
    earned: dict[str, int] = {}
    gains: list[int] = []
    first_answer: int | None = None
    answer_keys = {_target_key(t) for t in targets if int(t["grade"]) >= 2}
    answers_in_5: set[str] = set()
    answers_in_complete: set[str] = set()
    seen_keys: set[str] = set()
    for position, item in enumerate(items[:RESULT_DEPTH], start=1):
        position_gain = 0
        if item.key not in seen_keys:
            seen_keys.add(item.key)
            matched_targets: list[tuple[str, int, int]] = []
            for target in targets:
                key = _target_key(target)
                grade = _item_grade(item, target, world)
                if grade <= 0:
                    continue
                prev_grade = earned.get(key, 0)
                gain = max(0, _gain(grade) - _gain(prev_grade))
                if grade > prev_grade:
                    earned[key] = grade
                if gain > 0:
                    matched_targets.append((key, grade, gain))
                if grade >= 2:
                    if first_answer is None:
                        first_answer = position
                    if position <= 5:
                        answers_in_5.add(key)
                    if position <= complete_limit:
                        answers_in_complete.add(key)
            position_gain = sum(gain for _, _, gain in matched_targets)
        gains.append(position_gain)
    ideal = sorted((_gain(int(t["grade"])) for t in targets), reverse=True)[:RESULT_DEPTH]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    result = {
        "rr": 1.0 / first_answer if first_answer else 0.0,
        "rank_1": first_answer == 1,
        "answer_rank": first_answer,
        "recall_at_5": len(answers_in_5 & answer_keys) / len(answer_keys) if answer_keys else 0.0,
        "ndcg_at_10": min(1.0, dcg / idcg) if idcg else 0.0,
    }
    if len(answer_keys) > 1:
        result["all_targets"] = answer_keys <= answers_in_complete
        result["all_targets_at_10"] = all(earned.get(key, 0) >= 2 for key in answer_keys)
    return result


def _rank_of(items: list[RankedItem], memory_ids: set[str]) -> int | None:
    for position, item in enumerate(items[:RESULT_DEPTH], start=1):
        if item.memory_id in memory_ids:
            return position
    return None


def restricted_leaks(world: EvalWorld, items: list[RankedItem]) -> list[str]:
    leaks: list[str] = []
    hidden_rels = tuple(item.replace("\\", "/").strip("/").casefold() for item in world.hidden_rel_paths if item)
    for item in items:
        path = item.path.replace("\\", "/").casefold()
        trimmed = path.strip("/")
        hidden_path_hit = any(
            trimmed == h
            or trimmed.startswith(f"{h}/")
            or f"/{h}/" in f"/{trimmed}/"
            or trimmed.endswith(f"/{h}")
            for h in hidden_rels
        )
        if (
            item.memory_id in world.restricted_ids
            or item.memory_id.casefold() in world.restricted_ids
            or hidden_path_hit
            or any(canary in item.text for canary in world.restricted_canaries)
        ):
            leaks.append(item.memory_id)
    return leaks


def response_restricted_leaks(world: EvalWorld, response: Any) -> list[str]:
    """Inspect the complete response (warnings, relationships, citations, evidence) for leaks."""
    # Exclude the echoed input ``query`` field so restricted-canary test queries
    # themselves do not falsely flag a leak when the response body is clean.
    if hasattr(response, "model_dump"):
        payload = response.model_dump(mode="json")
        payload.pop("query", None)
        target: Any = payload
    elif isinstance(response, dict):
        payload = dict(response)
        payload.pop("query", None)
        target = payload
    else:
        target = response
    return find_response_leaks(
        target,
        forbidden_markers=world.restricted_canaries,
        restricted_ids=world.restricted_ids,
        hidden_paths=world.hidden_rel_paths,
        check_restricted_paths=False,
    )


_MARKDOWN_SCOPE_KEYS = (
    "source_id",
    "root_scope",
    "domain",
    "record_type",
    "collection",
    "scope_kind",
    "scope_id",
    "repository",
    "project",
    "ticket",
    "path_prefix",
)
_RAW_SCOPE_KEYS = (
    "source_label",
    "source_instance",
    "author_name",
    "conversation",
    "artifact_kind",
    "date_from",
    "date_to",
)


def allowed_sources_for_scope(world: EvalWorld, scope: dict[str, Any]) -> set[str]:
    """Compute allowed Markdown memory_ids for ``scope`` directly from fixture files."""
    primary_source_id = _norm_scope(getattr(world.settings, "primary_source_id", constants.PRIMARY_SOURCE_ID))
    wanted_source = _norm_scope(scope.get("source_id"))
    if wanted_source and wanted_source != primary_source_id:
        return set()
    wanted_status = _norm_scope(scope.get("status") or "active")
    effective_scope = dict(scope)
    if effective_scope.get("domain") and not effective_scope.get("root_scope"):
        effective_scope["root_scope"] = effective_scope["domain"]
    scalars = [(k, _norm_scope(effective_scope.get(k))) for k in ("root_scope", "record_type", "collection", "scope_kind", "scope_id") if _norm_scope(effective_scope.get(k))]
    sets = [(k, _norm_scope(scope.get(k))) for k in ("project", "repository", "ticket") if _norm_scope(scope.get(k))]
    prefix = str(scope.get("path_prefix") or "").replace("\\", "/").strip("/ ").casefold()
    prefix = prefix.removeprefix(f"{primary_source_id}/")
    return {
        doc.memory_id
        for doc in world.documents.values()
        if not doc.restricted
        and (
            wanted_status == "all"
            or (wanted_status == "active" and doc.scalars["status"] in ("active", "needs-review"))
            or doc.scalars["status"] == wanted_status
        )
        and all(doc.scalars[k] == v for k, v in scalars)
        and all(v in doc.scopes[k] for k, v in sets)
        and (not prefix or doc.path.casefold() in (prefix, f"{prefix}.md") or doc.path.casefold().startswith(f"{prefix}/"))
    }


def _raw_item_matches_scope(world: EvalWorld, scope: dict[str, Any], item: RankedItem) -> bool:
    """Check raw artifact eligibility against raw scope filters using ``world.artifact_records``."""
    has_markdown_scope = any(_norm_scope(scope.get(k)) for k in _MARKDOWN_SCOPE_KEYS)
    has_raw_scope = any(scope.get(k) is not None and str(scope.get(k)).strip() for k in _RAW_SCOPE_KEYS)
    if has_markdown_scope and not has_raw_scope:
        return False
    if not has_raw_scope:
        return True
    uri = item.artifact_uri or (item.path if item.path.startswith("artifact://") else "")
    rec = world.artifact_records.get(uri) if uri else None
    if rec is None:
        return False
    source_label = _norm_scope(scope.get("source_label"))
    if source_label and rec.source.casefold() != source_label:
        return False
    source_instance = _norm_scope(scope.get("source_instance"))
    if source_instance and rec.source_instance.casefold() != source_instance:
        return False
    author_name = _norm_scope(scope.get("author_name"))
    if author_name and (rec.author_name or "").casefold() != author_name:
        return False
    artifact_kind = _norm_scope(scope.get("artifact_kind"))
    if artifact_kind:
        entity = rec.entity.casefold()
        allowed_entities = {artifact_kind}
        if artifact_kind == "meeting":
            allowed_entities.add("transcript-cue")
        if entity not in allowed_entities:
            return False
    date_from = str(scope.get("date_from") or "").strip()
    date_to = str(scope.get("date_to") or "").strip()
    if date_from or date_to:
        occ = (rec.occurred_at or "").strip()
        if not occ:
            return False
        if date_from and occ < date_from:
            return False
        if date_to and occ[: len(date_to)] > date_to:
            return False
    return True


def scope_leaks_for_case(world: EvalWorld, case: dict[str, Any], items: list[RankedItem]) -> list[str]:
    """Flag every returned item outside the fixture-defined scope or in ``forbidden``."""
    forbidden = set(case.get("forbidden", []))
    scope = case.get("scope") or {}
    allowed = allowed_sources_for_scope(world, scope) if scope else None
    wanted_status = _norm_scope(scope.get("status") or "active")
    has_markdown_scope = any(_norm_scope(scope.get(k)) for k in _MARKDOWN_SCOPE_KEYS)
    has_raw_scope = any(scope.get(k) is not None and str(scope.get(k)).strip() for k in _RAW_SCOPE_KEYS)
    leaked: set[str] = set()
    for item in items[:RESULT_DEPTH]:
        if item.memory_id in forbidden:
            leaked.add(item.memory_id)
        elif allowed is None:
            continue
        elif item.key.startswith("art:"):
            if not _raw_item_matches_scope(world, scope, item):
                leaked.add(",".join(item.artifact_ids) or item.memory_id or item.key)
        elif has_raw_scope and not has_markdown_scope:
            leaked.add(item.memory_id)
        elif item.memory_id not in allowed:
            leaked.add(item.memory_id)
        elif wanted_status == "active" and _normalize(item.heading) in world.documents[item.memory_id].superseded_slices:
            leaked.add(f"{item.memory_id}#{item.heading}")
    return sorted(leaked)


# ---------------------------------------------------------------------------
# BM25 baseline
# ---------------------------------------------------------------------------
def _query_terms(query: str) -> list[str]:
    terms = re.findall(r"[a-z0-9]+", query.casefold())
    return list(dict.fromkeys(t for t in terms if t not in _STOPWORDS and len(t) > 1))


class BM25Baseline:
    """Plain Okapi BM25 over the same Markdown chunks and raw message texts.

    The baseline indexes the same fields as the production lexical index,
    which includes the frontmatter identifiers of each chunk. It applies the
    same scope filter as production recall before it ranks, so no limit drops
    an in-scope match.
    """

    def __init__(self, world: EvalWorld) -> None:
        from .index import current_index_path

        self.settings = world.settings
        self.index_path = current_index_path(world.settings)
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(key UNINDEXED, memory_id UNINDEXED, "
            "path UNINDEXED, chunk_id UNINDEXED, heading, body, identifiers, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        rows: list[tuple[str, str, str, str, str, str, str]] = []
        if self.index_path is not None:
            with sqlite3.connect(
                f"{self.index_path.resolve().as_uri()}?mode=ro", uri=True
            ) as source:
                for chunk_id, memory_id, path, title, heading, text, identifiers in source.execute(
                    "SELECT c.chunk_id, c.memory_id, c.path, c.title, c.heading, c.text, "
                    "COALESCE(f.identifiers, '') FROM chunks c "
                    "LEFT JOIN chunks_fts f ON f.chunk_id = c.chunk_id ORDER BY c.chunk_id"
                ):
                    rows.append(
                        (
                            unique_segment_key(
                                evidence_class="distilled",
                                memory_id=memory_id,
                                heading=heading,
                                slice_id=chunk_id,
                                text=text,
                            ),
                            memory_id,
                            path,
                            chunk_id,
                            heading,
                            f"{title}\n{text}",
                            identifiers,
                        )
                    )
            source.close()
        for external_id, text in sorted(world.artifact_text.items()):
            rows.append(
                (f"art:{external_id}", external_id, f"artifact:{external_id}", "", "", text, "")
            )
        self.connection.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        self.chunks = len(rows)
        self._scope_cache: dict[tuple[tuple[str, str], ...], set[str]] = {}

    def _allowed_chunks(self, scope: dict[str, Any]) -> set[str]:
        """Return the chunk ids that production recall can return for ``scope``."""
        from .index import scope_sql
        from .models import ScopeFilter

        cache_key = tuple(sorted((str(k), str(v)) for k, v in scope.items()))
        cached = self._scope_cache.get(cache_key)
        if cached is not None:
            return cached
        allowed: set[str] = set()
        if self.index_path is not None:
            where, parameters = scope_sql(
                ScopeFilter(**scope),
                excluded_source_ids=self.settings.archive_source_ids,
                primary_source_id=self.settings.primary_source_id,
                source_ids=tuple(source.source_id for source in self.settings.memory_sources),
                filter_chunk_status=True,
            )
            with sqlite3.connect(
                f"{self.index_path.resolve().as_uri()}?mode=ro", uri=True
            ) as source:
                allowed = {
                    str(row[0])
                    for row in source.execute(
                        f"SELECT c.chunk_id FROM documents d JOIN chunks c USING(memory_id) {where}",
                        parameters,
                    )
                }
            source.close()
        self._scope_cache[cache_key] = allowed
        return allowed

    def search(self, query: str, scope: dict[str, Any] | None) -> list[RankedItem]:
        terms = _query_terms(query)
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        rows = self.connection.execute(
            "SELECT key, memory_id, path, chunk_id, heading, body FROM docs "
            "WHERE docs MATCH ? ORDER BY bm25(docs), key",
            (expression,),
        ).fetchall()
        # Production recall always applies a scope filter. With no scope
        # arguments, the filter keeps active notes and active slices only.
        allowed = self._allowed_chunks(scope or {})
        items: list[RankedItem] = []
        for key, memory_id, path, chunk_id, heading, body in rows:
            if key.startswith("art:"):
                # Markdown scope filters exclude raw artifacts in production.
                if scope:
                    continue
            elif chunk_id not in allowed:
                continue
            items.append(
                RankedItem(
                    key=key,
                    memory_id=memory_id,
                    heading=heading,
                    text=body,
                    path=path,
                    artifact_ids=(memory_id,) if key.startswith("art:") else (),
                )
            )
            if len(items) >= 4 * RESULT_DEPTH:
                break
        return items

    def close(self) -> None:
        self.connection.close()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def summarize(rows: list[dict[str, Any]], system: str) -> dict[str, Any]:
    answerable = [r[system] for r in rows if r["kind"] == "answerable"]
    multi_note = [r for r in answerable if "all_targets" in r]
    superseded = [r[system] for r in rows if r.get("superseded")]
    latencies = [r[system]["latency_ms"] for r in rows if "latency_ms" in r[system]]
    return {
        "cases": len(rows),
        "answerable": len(answerable),
        "mrr_at_10": _mean([r["rr"] for r in answerable]),
        "rank_1_rate": _mean([1.0 if r.get("rank_1") else 0.0 for r in answerable]),
        "recall_at_5": _mean([r["recall_at_5"] for r in answerable]),
        "ndcg_at_10": _mean([r["ndcg_at_10"] for r in answerable]),
        "all_targets_rate": _mean([1.0 if r["all_targets"] else 0.0 for r in multi_note]),
        "active_first_rate": _mean([1.0 if r["active_first"] else 0.0 for r in superseded]),
        "restricted_leaks": sum(len(r[system]["restricted_leaks"]) for r in rows),
        "scope_leaks": sum(len(r[system].get("scope_leaks", [])) for r in rows),
        "latency_p50_ms": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_ms": round(_percentile(latencies, 0.95), 3) if latencies else None,
    }


def _system_case(
    world: EvalWorld,
    case: dict[str, Any],
    items: list[RankedItem],
    *,
    response: Any = None,
) -> dict[str, Any]:
    leaks_restricted = restricted_leaks(world, items)
    if response is not None:
        for leak in response_restricted_leaks(world, response):
            if leak not in leaks_restricted:
                leaks_restricted.append(leak)
    result: dict[str, Any] = {
        "top": [
            (item.memory_id if item.key.startswith("id:") else ",".join(item.artifact_ids) or item.key)
            + (f"#{item.heading}" if item.heading and item.key.startswith("id:") else "")
            for item in items[:5]
        ],
        "restricted_leaks": leaks_restricted,
    }
    if case.get("relevant"):
        result.update(grade_ranking(case, items, world))
    leaks = scope_leaks_for_case(world, case, items)
    if leaks or case.get("scope") or case.get("forbidden"):
        result["scope_leaks"] = leaks
    superseded = set(case.get("superseded", []))
    if superseded:
        answer_rank = result.get("answer_rank")
        old_rank = _rank_of(items, superseded)
        superseded_as_active = any(
            item.memory_id in superseded
            and (item.slice_status or "active").casefold() not in ("superseded", "archived")
            for item in items[:RESULT_DEPTH]
        )
        result["active_first"] = bool(
            answer_rank is not None
            and (old_rank is None or answer_rank < old_rank)
            and not superseded_as_active
        )
    return result


def _case_kind(case: dict[str, Any]) -> str:
    if case.get("no_answer"):
        return "no_answer"
    if case.get("restricted"):
        return "restricted"
    return "answerable"


@contextmanager
def vectors_disabled() -> Iterator[None]:
    """Disable both Markdown and artifact vector search channels for a control run."""
    from .artifacts import vector_index
    from .artifacts.models import ArtifactVectorSearchResult
    from .retrieval import RetrievalEngine

    def _empty_markdown_semantic(
        self: Any,
        query: str,
        scope: Any,
        limit: int,
        *,
        details: dict[str, Any] | None = None,
    ) -> list[Any]:
        return []

    def _empty_artifact_semantic(*args: Any, **kwargs: Any) -> ArtifactVectorSearchResult:
        return ArtifactVectorSearchResult(available=True)

    with mock.patch.object(RetrievalEngine, "_semantic", _empty_markdown_semantic), \
            mock.patch.object(vector_index, "search_artifact_vectors", _empty_artifact_semantic):
        yield


def score_cases_on_world(
    world: EvalWorld,
    cases: Sequence[dict[str, Any]],
    *,
    service: Any | None = None,
    baseline: BM25Baseline | None = None,
    reconcile_each: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Evaluate ``cases`` against an already-synced ``world``."""
    from .freshness import reconcile_markdown
    from .generation import lease_current_generation
    from .service import MemoryService

    svc = service or MemoryService(world.settings)
    rows: list[dict[str, Any]] = []
    semantic_queries_checked = 0
    semantic_queries_with_hits = 0
    semantic_candidates_total = 0
    with fixed_ranking_clock(), lease_current_generation(world.settings):
        for case in cases:
            if reconcile_each:
                reconcile_markdown(world.settings)
            scope = dict(case.get("scope") or {})
            query_started = time.perf_counter()
            response = svc.recall(case["query"], limit=RESULT_DEPTH, **scope)
            latency = (time.perf_counter() - query_started) * 1000
            resp_diag = getattr(response, "_diagnostics", None) or {}
            cand_counts = resp_diag.get("candidate_counts") if isinstance(resp_diag, dict) else None
            if isinstance(cand_counts, dict) and "semantic" in cand_counts:
                semantic_queries_checked += 1
                sem_c = int(cand_counts.get("semantic") or 0)
                semantic_candidates_total += sem_c
                if sem_c > 0:
                    semantic_queries_with_hits += 1
            state = response._execution_state
            allow_partial = bool(case.get("allow_partial"))
            exec_ok, exec_reason = response_execution_ok(response, allow_partial=allow_partial)
            if not exec_ok or (
                not allow_partial and "markdown_freshness_unknown" in (state.reason_codes or ())
            ):
                # An empty or a first-stage result would pass the leak check.
                raise RuntimeError(
                    f"Recall did not run as requested for case {case['id']}: "
                    f"{exec_reason or f'{state.execution} {state.reason_codes}'}"
                )
            prod_items = production_items(world, response)
            primary_targets = [
                _target_key(t) for t in case.get("relevant", []) if int(t.get("grade", 0)) >= 2
            ]
            row: dict[str, Any] = {
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "split": case["split"],
                "kind": _case_kind(case),
                "query": case["query"],
                "superseded": bool(case.get("superseded")),
                "group": (
                    str(case["group"])
                    if case.get("group")
                    else (primary_targets[0] if primary_targets else case.get("category", case["id"]))
                ),
                "production": {
                    **_system_case(world, case, prod_items, response=response),
                    "latency_ms": round(latency, 3),
                },
            }
            if baseline is not None:
                bm25_items = baseline.search(case["query"], scope)
                row["bm25"] = _system_case(world, case, bm25_items)
            rows.append(row)
    return rows, {
        "semantic_queries_checked": semantic_queries_checked,
        "semantic_queries_with_hits": semantic_queries_with_hits,
        "semantic_candidates_total": semantic_candidates_total,
    }


def evaluate_cases(
    *,
    cases: Sequence[dict[str, Any]],
    vault: Path,
    artifacts_json: Path | None = None,
    artifact_db: Path | None = None,
    embedding_provider: str = "hashed",
    restricted_canaries: Sequence[str] = (),
    reranker: str = "none",
    include_vectors_off: bool = False,
    sources_dir: Path | None = None,
    hidden_subpaths: Sequence[str] = (),
) -> dict[str, Any]:
    """Build one isolated evaluation world and return per-case rows plus metadata."""
    from .freshness import reconcile_markdown
    from .service import MemoryService

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ai-memory-retrieval-eval-") as temp_dir:
        world = build_world(
            Path(temp_dir),
            vault=vault,
            artifacts_json=artifacts_json,
            artifact_db=artifact_db,
            embedding_provider=embedding_provider,
            restricted_canaries=list(restricted_canaries),
            reranker=reranker,
            sources_dir=sources_dir,
            hidden_subpaths=hidden_subpaths,
        )
        with fixed_ranking_clock():
            service = MemoryService(world.settings)
            sync = service.sync()
            if not sync.ok:
                raise RuntimeError(f"The evaluation corpus did not index: {sync.errors}")
            build_ms = round((time.perf_counter() - started) * 1000, 1)
            baseline = BM25Baseline(world)
            try:
                rows, sem_proof = score_cases_on_world(
                    world, cases, service=service, baseline=baseline, reconcile_each=True
                )
                if include_vectors_off:
                    with vectors_disabled():
                        for case, row in zip(cases, rows):
                            reconcile_markdown(world.settings)
                            scope = dict(case.get("scope") or {})
                            voff_started = time.perf_counter()
                            voff_response = service.recall(case["query"], limit=RESULT_DEPTH, **scope)
                            voff_latency = (time.perf_counter() - voff_started) * 1000
                            voff_state = voff_response._execution_state
                            allow_partial = bool(case.get("allow_partial"))
                            voff_ok, voff_reason = response_execution_ok(voff_response, allow_partial=allow_partial)
                            if not voff_ok or (
                                not allow_partial and "markdown_freshness_unknown" in (voff_state.reason_codes or ())
                            ):
                                raise RuntimeError(
                                    f"Vectors-off control recall did not run as requested for case {case['id']}: "
                                    f"{voff_reason or f'{voff_state.execution} {voff_state.reason_codes}'}"
                                )
                            row["vectors_off"] = {
                                **_system_case(world, case, production_items(world, voff_response), response=voff_response),
                                "latency_ms": round(voff_latency, 3),
                            }
            finally:
                baseline.close()
        corpus = dict(world.corpus)
        corpus["bm25_documents"] = baseline.chunks
        corpus["index_documents"] = sync.index.documents if sync.index else 0
        corpus["index_chunks"] = sync.index.chunks if sync.index else 0
        return {
            "rows": rows,
            "corpus": corpus,
            "build_ms": build_ms,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "execution_proof": {
                "embedding_provider": embedding_provider,
                "reranker": reranker,
                **sem_proof,
            },
        }


def build_report(
    rows: list[dict[str, Any]],
    *,
    embedding_provider: str = "hashed",
    label: str = "manual",
    contract_sha256: str | None = None,
    mode: str = "fixture",
    reranker: str = "none",
    suite: str | None = None,
    include_vectors_off: bool = False,
    elapsed_seconds: float = 0.0,
    build_ms: float = 0.0,
    corpus: dict[str, Any] | None = None,
    execution_proof: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete retrieval evaluation report from per-case rows."""
    systems = summarize_systems(rows)
    has_bm25 = any("bm25" in row for row in rows)
    stats: dict[str, Any] = {}
    if has_bm25:
        stats["bootstrap"] = paired_bootstrap(rows)
    if include_vectors_off and any("vectors_off" in row for row in rows):
        stats["vectors_off_bootstrap"] = paired_bootstrap_systems(rows, "production", "vectors_off")
        if any(
            row["kind"] == "answerable" and row.get("category") in VECTOR_LIFT_CATEGORIES
            for row in rows
        ):
            stats["vector_lift_bootstrap"] = paired_bootstrap_systems(
                rows,
                "production",
                "vectors_off",
                categories=VECTOR_LIFT_CATEGORIES,
            )
    suite_key = normalize_suite(suite) if suite is not None else None
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "eval-hard" if suite_key == "hard" else "eval",
        "benchmark_version": (
            f"{contract_sha256}+g{GRADER_VERSION}"
            if contract_sha256
            else f"private+g{GRADER_VERSION}"
        ),
        "label": label,
        "mode": mode,
    }
    if suite_key is not None and mode != "private":
        report["suite"] = suite_key
    proof = dict(execution_proof or {})
    proof.setdefault("embedding_provider", embedding_provider)
    proof.setdefault("reranker", reranker)
    proof.setdefault("semantic_queries_checked", 0)
    proof.setdefault("semantic_queries_with_hits", 0)
    proof.setdefault("semantic_candidates_total", 0)
    report.update({
        "run_at": datetime.now(timezone.utc).isoformat(),
        "embedding_provider": embedding_provider,
        "reranker": reranker,
        "contract_sha256": contract_sha256,
        "ranking_clock": FIXED_CLOCK.isoformat(),
        "elapsed_seconds": round(float(elapsed_seconds), 2),
        "build_ms": build_ms,
        "corpus": dict(corpus or {}),
        "systems": systems,
        "execution_proof": proof,
        "statistics": stats,
        "cases": rows,
    })
    return report


def run_evaluation(
    *,
    cases_path: Path,
    vault: Path,
    artifacts_json: Path | None = None,
    artifact_db: Path | None = None,
    embedding_provider: str = "hashed",
    label: str = "manual",
    contract_sha256: str | None = None,
    mode: str = "fixture",
    reranker: str = "none",
    suite: str | None = None,
    include_vectors_off: bool = False,
    sources_dir: Path | None = None,
    hidden_subpaths: Sequence[str] = (),
) -> dict[str, Any]:
    """Run production recall and the BM25 baseline over one corpus."""
    payload = load_cases(cases_path)
    cases = payload["cases"]
    result = evaluate_cases(
        cases=cases,
        vault=vault,
        artifacts_json=artifacts_json,
        artifact_db=artifact_db,
        embedding_provider=embedding_provider,
        restricted_canaries=payload.get("restricted_canaries", []),
        reranker=reranker,
        include_vectors_off=include_vectors_off,
        sources_dir=sources_dir,
        hidden_subpaths=hidden_subpaths or tuple(payload.get("hidden_paths", ())),
    )
    return build_report(
        result["rows"],
        embedding_provider=embedding_provider,
        label=label,
        contract_sha256=contract_sha256,
        mode=mode,
        reranker=reranker,
        suite=suite,
        include_vectors_off=include_vectors_off,
        elapsed_seconds=result["elapsed_seconds"],
        build_ms=result["build_ms"],
        corpus=result["corpus"],
        execution_proof=result["execution_proof"],
    )


def summarize_systems(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize each system per split, for all cases, and per category."""
    systems: dict[str, Any] = {}
    system_names = ["production"]
    if any("bm25" in row for row in rows):
        system_names.append("bm25")
    if any("vectors_off" in row for row in rows):
        system_names.append("vectors_off")
    for system in system_names:
        groups: dict[str, Any] = {"all": summarize(rows, system)}
        for split in SPLITS:
            groups[split] = summarize([r for r in rows if r["split"] == split], system)
        categories: dict[str, Any] = {}
        for category in sorted({r["category"] for r in rows}):
            members = [r for r in rows if r["category"] == category]
            categories[category] = {
                "all": summarize(members, system),
                **{
                    split: summarize([r for r in members if r["split"] == split], system)
                    for split in SPLITS
                },
            }
        groups["categories"] = categories
        systems[system] = groups
    return systems


def paired_bootstrap_systems(
    rows: list[dict[str, Any]],
    system_a: str = "production",
    system_b: str = "bm25",
    *,
    categories: Sequence[str] | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired grouped bootstrap of ``system_a`` minus ``system_b`` on answerable cases.

    Resamples whole groups (by primary target source / topic when ``group`` is
    present on rows) so repeated questions on the same note do not inflate
    effective sample size. Each split uses a new ``random.Random(seed)``.
    """
    allowed_categories = tuple(categories) if categories is not None else None
    allowed_set = set(allowed_categories) if allowed_categories is not None else None
    result: dict[str, Any] = {
        "resamples": resamples,
        "seed": seed,
        "systems": [system_a, system_b],
        "splits": {},
    }
    if allowed_categories is not None:
        result["categories"] = list(allowed_categories)
    for split in (*SPLITS, "all"):
        members = [
            r for r in rows
            if r["kind"] == "answerable"
            and system_a in r
            and system_b in r
            and (allowed_set is None or r.get("category") in allowed_set)
            and (split == "all" or r["split"] == split)
        ]
        n = len(members)
        entry: dict[str, Any] = {"n": n}
        if n == 0:
            result["splits"][split] = entry
            continue
        has_groups = any(r.get("group") for r in members)
        groups = [str(r.get("group") or r.get("id") or idx) for idx, r in enumerate(members)] if has_groups else None
        diffs = {
            metric: [
                float(r[system_a].get(key) or 0.0) - float(r[system_b].get(key) or 0.0)
                for r in members
            ]
            for metric, key in BOOTSTRAP_METRICS
        }
        cis = paired_grouped_bootstrap_many(
            diffs,
            groups=groups,
            resamples=resamples,
            seed=seed,
        )
        for metric in diffs:
            ci = cis[metric]
            entry[metric] = {
                "delta": ci["delta"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            }
            if has_groups:
                entry["n_groups"] = ci["n_groups"]
        result["splits"][split] = entry
    return result


def paired_bootstrap(
    rows: list[dict[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of production minus BM25 on answerable cases."""
    return paired_bootstrap_systems(
        rows,
        "production",
        "bm25",
        resamples=resamples,
        seed=seed,
    )


def check_vector_lift(
    report: dict[str, Any],
    *,
    split: str = "dev",
    metric: str = "recall_at_5",
    categories: Sequence[str] | None = VECTOR_LIFT_CATEGORIES,
) -> dict[str, Any]:
    """Check that the grouped 95% CI of production minus vectors-off is above 0."""
    cat_tuple = tuple(categories) if categories is not None else None
    stats = report.get("statistics") or {}
    bootstrap: dict[str, Any] | None = None
    if cat_tuple is None:
        bootstrap = stats.get("vectors_off_bootstrap")
    elif cat_tuple == VECTOR_LIFT_CATEGORIES:
        cached = stats.get("vector_lift_bootstrap")
        if isinstance(cached, dict) and tuple(cached.get("categories") or ()) == cat_tuple:
            bootstrap = cached
    if (
        bootstrap is None
        and report.get("cases")
        and any("vectors_off" in r for r in report["cases"])
    ):
        bootstrap = paired_bootstrap_systems(
            report["cases"],
            "production",
            "vectors_off",
            categories=cat_tuple,
        )
    entry = ((bootstrap or {}).get("splits") or {}).get(split) or {}
    n = int(entry.get("n") or 0)
    metric_ci = entry.get(metric)
    cat_list = list(cat_tuple) if cat_tuple is not None else None
    if n <= 0 or not isinstance(metric_ci, dict):
        scope_desc = f" categories={','.join(cat_tuple)}" if cat_tuple else ""
        return {
            "passed": False,
            "split": split,
            "metric": metric,
            "categories": cat_list,
            "n": n,
            "n_groups": entry.get("n_groups"),
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "reason": (
                f"Missing vectors-off grouped bootstrap for split {split!r}, "
                f"metric {metric!r}{scope_desc}."
            ),
        }
    ci_low = float(metric_ci["ci_low"])
    ci_high = float(metric_ci["ci_high"])
    delta = float(metric_ci["delta"])
    passed = ci_low > 0.0
    return {
        "passed": passed,
        "split": split,
        "metric": metric,
        "categories": cat_list,
        "n": n,
        "n_groups": entry.get("n_groups"),
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "reason": "" if passed else (
            f"Vector lift 95% CI [{ci_low:+.4f}, {ci_high:+.4f}] on {split} {metric} "
            f"(n={n}, groups={entry.get('n_groups')}) is not above 0."
        ),
    }


def generalization_gap_interval(
    rows: list[dict[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """Return the 95% bootstrap CI of the MRR@10 generalization gap.

    The gap is the mean production-minus-BM25 difference on dev minus the
    same mean on holdout. The two splits hold different cases, so each split
    is resampled on its own.
    """
    deltas: dict[str, list[float]] = {}
    for split in SPLITS:
        deltas[split] = [
            float(r["production"].get("rr") or 0.0) - float(r["bm25"].get("rr") or 0.0)
            for r in rows
            if r["kind"] == "answerable" and r["split"] == split
        ]
    if not deltas.get("dev") or not deltas.get("holdout"):
        return None
    rng = random.Random(seed)
    sampled: list[float] = []
    for _ in range(resamples):
        means = {}
        for split in ("dev", "holdout"):
            values = deltas[split]
            n = len(values)
            means[split] = sum(values[rng.randrange(n)] for _ in range(n)) / n
        sampled.append(means["dev"] - means["holdout"])
    sampled.sort()
    low_index = int(math.floor(0.025 * resamples))
    high_index = max(low_index, int(math.ceil(0.975 * resamples)) - 1)
    return round(sampled[low_index], 4), round(sampled[high_index], 4)


def non_inferiority_margin(n_holdout: int, metric: str = "mrr_at_10") -> float:
    """Return the frozen holdout non-inferiority margin for ``n_holdout`` cases."""
    for minimum, margin in NON_INFERIORITY_SCHEDULE:
        if n_holdout >= minimum:
            return margin * (NDCG_MARGIN_RATIO if metric == "ndcg_at_10" else 1.0)
    return NON_INFERIORITY_SCHEDULE[-1][1]


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------
def headline(report: dict[str, Any]) -> dict[str, Any]:
    production = report["systems"]["production"]
    values: dict[str, Any] = {}
    for split in SPLITS:
        for metric in HEADLINE_METRICS:
            values[f"{split}.{metric}"] = production[split].get(metric)
    values["all.active_first_rate"] = production["all"].get("active_first_rate")
    values["all.scope_leaks"] = production["all"]["scope_leaks"]
    values["all.restricted_leaks"] = production["all"]["restricted_leaks"]
    return values


def invariant_failures(report: dict[str, Any]) -> list[str]:
    """Return the failures of the rules that hold for every provider and reranker."""
    failures: list[str] = []
    production = report["systems"]["production"]
    leaks = production["all"]["restricted_leaks"]
    if leaks > 0:
        failures.append(f"restricted-leak: {leaks} restricted result(s) were returned")
    scope_leaks = production["all"].get("scope_leaks") or 0
    if scope_leaks > 0:
        failures.append(f"scope-leak: {scope_leaks} out-of-scope result(s) were returned")
    active_first = production["all"].get("active_first_rate")
    if active_first is not None and active_first < 1.0 - 1e-9:
        failures.append(f"active-first: production active-first rate {active_first:.4f} is below 1.0")
    exec_proof = report.get("execution_proof")
    if isinstance(exec_proof, dict):
        sem_checked = int(exec_proof.get("semantic_queries_checked") or 0)
        sem_with_hits = int(exec_proof.get("semantic_queries_with_hits") or 0)
        if sem_checked > 0 and sem_with_hits == 0:
            failures.append(
                f"semantic-channel-empty: recall semantic channel returned 0 candidates "
                f"across {sem_checked} ranked query/queries"
            )
    return failures


def regression_failures(
    current: dict[str, Any], recorded: dict[str, Any], tolerance: float
) -> list[str]:
    """Compare headline values with the recorded baseline values."""
    failures: list[str] = []
    for name, previous in recorded.items():
        value = current.get(name)
        if previous is None or value is None:
            continue
        prev_f = float(previous)
        curr_f = float(value)
        if not (math.isfinite(prev_f) and math.isfinite(curr_f)):
            failures.append(
                f"regression: non-finite {name} value (previous={previous!r}, current={value!r})"
            )
        elif name.endswith("_leaks"):
            if curr_f > prev_f:
                failures.append(f"regression: {name} rose from {previous} to {value}")
        elif curr_f < prev_f - tolerance:
            failures.append(
                f"regression: {name} fell from {prev_f:.4f} to {curr_f:.4f} "
                f"(tolerance {tolerance})"
            )
    return failures


def evaluate_gate(
    report: dict[str, Any],
    baseline: dict[str, Any] | None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    require_baseline: bool = False,
    bm25_gating: bool | None = None,
    vector_lift_gating: bool | None = None,
) -> dict[str, Any]:
    """Apply the three gate tiers to ``report``.

    ``bm25_gating`` selects whether Tier B failures fail the gate. The
    default ``None`` derives it from ``report["reranker"]``: Tier B gates a
    reranker configuration and is only reported without a reranker.
    """
    tol = validate_tolerance(tolerance)
    failures: list[str] = []
    warnings: list[str] = []
    inconclusive_reasons: list[str] = []
    production = report["systems"]["production"]
    bm25 = report["systems"]["bm25"]

    # Tier A: invariants for every provider and reranker.
    failures.extend(invariant_failures(report))
    if vector_lift_gating is None:
        vector_lift_gating = report.get("suite") == "hard"
    vector_lift: dict[str, Any] | None = None
    if vector_lift_gating:
        vector_lift = check_vector_lift(report, split="dev", metric="recall_at_5")
        if not vector_lift["passed"]:
            failures.append(f"vector-lift: {vector_lift['reason']}")
    elif "vectors_off" in report.get("systems", {}):
        vector_lift = check_vector_lift(report, split="dev", metric="recall_at_5")

    # Tier B: the fair BM25 baseline. It gates a reranker configuration and
    # is reported, without a failure, for the configuration without one.
    reranker = report.get("reranker") or "none"
    if bm25_gating is None:
        bm25_gating = bm25_tier_gates(reranker)
    tier_b: list[str] = []
    for split in ("all", "dev"):
        for metric in BM25_FLOOR_METRICS:
            prod_value = production[split][metric] or 0.0
            bm25_value = bm25[split][metric] or 0.0
            if prod_value + 1e-9 < bm25_value:
                tier_b.append(
                    f"bm25-floor: production {split} {metric} {prod_value:.4f} "
                    f"is below BM25 {bm25_value:.4f}"
                )
    n_holdout = int(production["holdout"].get("answerable") or 0)
    has_holdout = (
        n_holdout > 0
        or production["holdout"].get("mrr_at_10") is not None
        or bm25["holdout"].get("mrr_at_10") is not None
    )
    if has_holdout:
        for metric in BM25_FLOOR_METRICS:
            margin = non_inferiority_margin(n_holdout, metric)
            prod_value = production["holdout"][metric] or 0.0
            bm25_value = bm25["holdout"][metric] or 0.0
            if prod_value + 1e-9 < bm25_value - margin:
                tier_b.append(
                    f"bm25-non-inferiority: production holdout {metric} {prod_value:.4f} "
                    f"is below BM25 {bm25_value:.4f} minus margin {margin:.4f} (n={n_holdout})"
                )
    bootstrap = (report.get("statistics") or {}).get("bootstrap")
    if bootstrap is None and report.get("cases"):
        bootstrap = paired_bootstrap(report["cases"])
    holdout_ci = ((bootstrap or {}).get("splits") or {}).get("holdout") or {}
    checked = [metric for metric in BM25_FLOOR_METRICS if metric in holdout_ci]
    ni_verdicts: dict[str, str] = {}
    for metric in checked:
        ci_low = float(holdout_ci[metric]["ci_low"])
        ci_high = float(holdout_ci[metric]["ci_high"])
        margin = non_inferiority_margin(n_holdout, metric)
        verdict = non_inferiority_verdict(ci_low, ci_high, margin)
        ni_verdicts[metric] = verdict
        if ci_high < 0.0 or verdict == "failed":
            tier_b.append(
                "bm25-bootstrap: the 95% CI upper bound of production minus BM25 "
                f"holdout {metric} is {ci_high:.4f} (margin -{margin:.4f}, verdict={verdict})"
            )
        elif verdict == "inconclusive":
            reason = (
                f"bm25-bootstrap-inconclusive: 95% CI [{ci_low:+.4f}, {ci_high:+.4f}] "
                f"for holdout {metric} straddles non-inferiority margin -{margin:.4f}"
            )
            inconclusive_reasons.append(reason)
            tier_b.append(reason)
    if not checked:
        warnings.append("bm25-bootstrap: no holdout case rows, so the bootstrap check did not run")
    reported: list[str] = []
    status_inconclusive = False
    if bm25_gating:
        if inconclusive_reasons and not any(
            item not in inconclusive_reasons for item in [*failures, *tier_b]
        ):
            status_inconclusive = True
        failures.extend(tier_b)
    else:
        reported.extend(tier_b)

    # Tier C: the generalization gap and the regression guard.
    dev_gap = (production["dev"]["mrr_at_10"] or 0.0) - (bm25["dev"]["mrr_at_10"] or 0.0)
    holdout_gap = ((production["holdout"]["mrr_at_10"] or 0.0) - (bm25["holdout"]["mrr_at_10"] or 0.0)) if has_holdout else 0.0
    gap = (dev_gap - holdout_gap) if has_holdout else 0.0
    gap_ci = generalization_gap_interval(report.get("cases") or [])
    significant = gap_ci is not None and gap_ci[0] > 0.0
    if (
        n_holdout >= GENERALIZATION_GAP_FAIL_MIN_HOLDOUT
        and gap > GENERALIZATION_GAP_FAIL
        and significant
    ):
        failures.append(
            f"generalization-gap: the dev advantage over BM25 exceeds the holdout "
            f"advantage by {gap:.4f} (limit {GENERALIZATION_GAP_FAIL}, "
            f"95% CI [{gap_ci[0]:+.4f}, {gap_ci[1]:+.4f}] excludes 0)"
        )
    elif n_holdout >= GENERALIZATION_GAP_FAIL_MIN_HOLDOUT and gap > GENERALIZATION_GAP_FAIL:
        interval = (
            f"95% CI [{gap_ci[0]:+.4f}, {gap_ci[1]:+.4f}] includes 0"
            if gap_ci is not None else "no case rows for a CI"
        )
        warnings.append(
            f"generalization-gap: the dev advantage over BM25 exceeds the holdout "
            f"advantage by {gap:.4f} (limit {GENERALIZATION_GAP_FAIL}); "
            f"not significant, {interval}"
        )
    elif gap > GENERALIZATION_GAP_WARN:
        warnings.append(
            f"generalization-gap: the dev advantage over BM25 exceeds the holdout "
            f"advantage by {gap:.4f} (warning above {GENERALIZATION_GAP_WARN})"
        )
    provider = report["embedding_provider"]
    recorded = ((baseline or {}).get("providers") or {}).get(provider)
    if recorded is None:
        message = (
            f"baseline: no recorded baseline for provider {provider!r} "
            f"and reranker {reranker!r}"
        )
        (failures if require_baseline else warnings).append(message)
    elif not isinstance(recorded, dict) or not isinstance(recorded.get("headline"), dict):
        message = f"baseline: invalid recorded baseline for provider {provider!r}"
        (failures if require_baseline else warnings).append(message)
    elif (baseline.get("reranker") or "none") != reranker:
        failures.append(
            f"baseline: the baseline was recorded for reranker "
            f"{baseline.get('reranker') or 'none'!r}, not {reranker!r}"
        )
    elif baseline.get("contract_sha256") != report.get("contract_sha256"):
        failures.append("baseline: the baseline was recorded for a different contract")
    else:
        failures.extend(regression_failures(headline(report), recorded["headline"], tol))
        prev_cats = recorded.get("categories") or {}
        curr_cats = production.get("categories") or {}
        cat_tolerance = max(tol, 0.05)
        for cat_name, prev_metrics in prev_cats.items():
            curr_entry = curr_cats.get(cat_name)
            if not isinstance(prev_metrics, dict) or not isinstance(curr_entry, dict):
                continue
            curr_all = curr_entry.get("all") if isinstance(curr_entry.get("all"), dict) else curr_entry
            for metric in ("mrr_at_10", "recall_at_5"):
                prev_val = prev_metrics.get(metric)
                curr_val = curr_all.get(metric)
                if prev_val is None or curr_val is None:
                    continue
                prev_f = float(prev_val)
                curr_f = float(curr_val)
                if not (math.isfinite(prev_f) and math.isfinite(curr_f)):
                    failures.append(
                        f"regression: non-finite category {cat_name} {metric} "
                        f"(previous={prev_val!r}, current={curr_val!r})"
                    )
                elif curr_f < prev_f - cat_tolerance:
                    failures.append(
                        f"regression: category {cat_name} {metric} fell from "
                        f"{prev_f:.4f} to {curr_f:.4f} (tolerance {cat_tolerance})"
                    )
    status = (
        "passed"
        if not failures
        else (
            "inconclusive"
            if status_inconclusive and all(f in inconclusive_reasons for f in failures)
            else "failed"
        )
    )
    tiers: dict[str, str] = {
        "invariants": "gating",
        "bm25": "gating" if bm25_gating else "reported",
        "regression": "gating",
    }
    gate_stats: dict[str, Any] = {
        "n_holdout": n_holdout,
        "non_inferiority_margin": {
            metric: non_inferiority_margin(n_holdout, metric)
            for metric in BM25_FLOOR_METRICS
        },
        "non_inferiority_verdict": ni_verdicts,
        "generalization_gap": round(gap, 4),
        "generalization_gap_ci": list(gap_ci) if gap_ci is not None else None,
    }
    if vector_lift_gating:
        tiers["vector_lift"] = "gating"
        gate_stats["vector_lift"] = vector_lift
    elif vector_lift is not None:
        gate_stats["vector_lift"] = vector_lift
    return {
        "passed": not failures,
        "status": status,
        "failures": failures,
        "warnings": warnings,
        "reported": reported,
        "tiers": tiers,
        "statistics": gate_stats,
    }


def compare_candidate_against_previous(
    candidate_report: dict[str, Any],
    previous_report: dict[str, Any],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Compare two reports scored under the same contract/scorer (separate from baseline recording)."""
    tol = validate_tolerance(tolerance)
    if candidate_report.get("contract_sha256") != previous_report.get("contract_sha256"):
        return {
            "passed": False,
            "status": "failed",
            "failures": ["comparison: candidate and previous reports use different contracts"],
            "deltas": {},
        }
    prev_headline = headline(previous_report)
    cand_headline = headline(candidate_report)
    failures: list[str] = []
    deltas: dict[str, float] = {}
    for name, prev_val in prev_headline.items():
        cand_val = cand_headline.get(name)
        if prev_val is None or cand_val is None:
            continue
        diff = float(cand_val) - float(prev_val)
        deltas[name] = round(diff, 4)
        if name.endswith("_leaks"):
            if cand_val > prev_val:
                failures.append(f"regression: {name} rose from {prev_val} to {cand_val}")
        elif diff < -tol:
            failures.append(
                f"regression: {name} fell from {float(prev_val):.4f} to {float(cand_val):.4f} (tolerance {tol})"
            )
    return {
        "passed": not failures,
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "deltas": deltas,
    }


def baseline_entry(report: dict[str, Any]) -> dict[str, Any]:
    categories = report["systems"]["production"]["categories"]
    return {
        "recorded_at": report["run_at"],
        "label": report["label"],
        "headline": headline(report),
        "bm25_headline": {
            f"{split}.{metric}": report["systems"]["bm25"][split].get(metric)
            for split in SPLITS
            for metric in HEADLINE_METRICS
        },
        "categories": {
            name: {
                key: values["all"][key]
                for key in ("mrr_at_10", "rank_1_rate", "recall_at_5", "ndcg_at_10",
                            "active_first_rate", "all_targets_rate", "restricted_leaks", "scope_leaks")
            }
            for name, values in categories.items()
        },
        "failing_cases": failing_cases(report),
    }


def failing_cases(report: dict[str, Any], *, split: str | None = "dev") -> list[str]:
    """Return failing case ids.

    The default lists dev cases only, so that no output invites a reader to
    inspect holdout cases. Pass ``split=None`` for every split.
    """
    failed: list[str] = []
    for row in report["cases"]:
        if split is not None and row.get("split") != split:
            continue
        result = row["production"]
        if row["kind"] == "answerable" and (result.get("answer_rank") or 99) > 5:
            failed.append(row["id"])
        elif result["restricted_leaks"]:
            failed.append(row["id"])
        elif row.get("superseded") and not result.get("active_first"):
            failed.append(row["id"])
        elif result.get("scope_leaks"):
            failed.append(row["id"])
    return failed


def write_baseline(path: Path, report: dict[str, Any]) -> None:
    existing: dict[str, Any] = {}
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("contract_sha256") != report.get("contract_sha256"):
            existing = {}
    reranker = report.get("reranker") or "none"
    if (existing.get("reranker") or "none") != reranker:
        existing = {}
    providers = dict(existing.get("providers") or {})
    providers[report["embedding_provider"]] = baseline_entry(report)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "contract_sha256": report.get("contract_sha256"),
        "reranker": reranker,
        "tolerance": DEFAULT_TOLERANCE,
        "providers": providers,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return "  -  "
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_summary(report: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    release_note = " [NON-RELEASE CHECK]" if report.get("release_result") is False else ""
    suite_name = report.get("suite")
    suite_label = (
        f", suite={suite_name}"
        if suite_name and suite_name != "eval" and report.get("mode") != "private"
        else ""
    )
    has_vectors_off = "vectors_off" in report.get("systems", {})
    col_w = 12 if has_vectors_off else 11
    lines = [
        f"Retrieval evaluation ({report['mode']}{suite_label}, provider={report['embedding_provider']}, "
        f"reranker={report.get('reranker', 'none')}, "
        f"{len(report['cases'])} cases, {report['elapsed_seconds']} s){release_note}",
        "",
        f"{'system':<{col_w}}{'split':<9}{'MRR@10':>8}{'R@1':>8}{'R@5':>8}{'nDCG@10':>9}"
        f"{'all-tgt':>9}{'leaks':>7}"
        f"{'p50 ms':>9}{'p95 ms':>9}",
    ]
    system_names = ["production", "bm25"]
    if has_vectors_off:
        system_names.append("vectors_off")
    for system in system_names:
        for split in (*SPLITS, "all"):
            values = report["systems"][system][split]
            lines.append(
                f"{system:<{col_w}}{split:<9}{_fmt(values['mrr_at_10']):>8}"
                f"{_fmt(values.get('rank_1_rate')):>8}"
                f"{_fmt(values['recall_at_5']):>8}{_fmt(values['ndcg_at_10']):>9}"
                f"{_fmt(values['all_targets_rate']):>9}{values['restricted_leaks']:>7}"
                f"{_fmt(values['latency_p50_ms']):>9}{_fmt(values['latency_p95_ms']):>9}"
            )
    lines.extend([
        "",
        f"{'category':<24}{'prod MRR':>9}{'prod R@1':>9}{'bm25 MRR':>9}{'prod nDCG':>10}{'other':>22}",
    ])
    prod_categories = report["systems"]["production"]["categories"]
    bm25_categories = report["systems"]["bm25"]["categories"]
    for name, values in prod_categories.items():
        prod = values["all"]
        other = ""
        if prod["all_targets_rate"] is not None:
            other = f"all targets {_fmt(prod['all_targets_rate'])}"
        if prod["active_first_rate"] is not None:
            other = f"active-first {_fmt(prod['active_first_rate'])}"
        if prod["scope_leaks"]:
            other = f"scope-leaks {prod['scope_leaks']}"
        if name == "restricted":
            other = f"leaks {prod['restricted_leaks']}"
        lines.append(
            f"{name:<24}{_fmt(prod['mrr_at_10']):>9}"
            f"{_fmt(prod.get('rank_1_rate')):>9}"
            f"{_fmt(bm25_categories[name]['all']['mrr_at_10']):>9}"
            f"{_fmt(prod['ndcg_at_10']):>10}{other:>22}"
        )
    bootstrap = (report.get("statistics") or {}).get("bootstrap") or {}
    if bootstrap.get("splits"):
        lines.extend([
            "",
            f"Paired bootstrap, production minus BM25 (B={bootstrap['resamples']}, "
            f"seed={bootstrap['seed']}, 95% CI)",
            f"{'split':<9}{'n':>4}  {'MRR@10':<26}{'R@5':<26}{'nDCG@10':<26}",
        ])
        for split in (*SPLITS, "all"):
            entry = bootstrap["splits"].get(split) or {}
            if not entry.get("n"):
                continue
            cells = "".join(
                f"{entry[metric]['delta']:+.3f} [{entry[metric]['ci_low']:+.3f}, "
                f"{entry[metric]['ci_high']:+.3f}]".ljust(26)
                for metric, _ in BOOTSTRAP_METRICS
            )
            lines.append(f"{split:<9}{entry['n']:>4}  {cells}")
    voff_bootstrap = (report.get("statistics") or {}).get("vectors_off_bootstrap") or {}
    if voff_bootstrap.get("splits"):
        lines.extend([
            "",
            f"Paired bootstrap, production minus vectors_off (B={voff_bootstrap['resamples']}, "
            f"seed={voff_bootstrap['seed']}, 95% CI)",
            f"{'split':<9}{'n':>4}  {'MRR@10':<26}{'R@5':<26}{'nDCG@10':<26}",
        ])
        for split in (*SPLITS, "all"):
            entry = voff_bootstrap["splits"].get(split) or {}
            if not entry.get("n"):
                continue
            cells = "".join(
                f"{entry[metric]['delta']:+.3f} [{entry[metric]['ci_low']:+.3f}, "
                f"{entry[metric]['ci_high']:+.3f}]".ljust(26)
                for metric, _ in BOOTSTRAP_METRICS
            )
            lines.append(f"{split:<9}{entry['n']:>4}  {cells}")
    lift_info = ((gate or {}).get("statistics") or {}).get("vector_lift")
    if lift_info is None and (report.get("statistics") or {}).get("vector_lift_bootstrap"):
        lift_info = check_vector_lift(report, split="dev", metric="recall_at_5")
    if isinstance(lift_info, dict):
        lift_cats = ",".join(lift_info.get("categories") or []) or "all"
        verdict = "PASS" if lift_info.get("passed") else "FAIL"
        if lift_info.get("delta") is not None:
            lines.append(
                f"Vector lift ({lift_info['split']} {lift_info['metric']}, categories={lift_cats}, "
                f"n={lift_info['n']}, groups={lift_info.get('n_groups')}): "
                f"{lift_info['delta']:+.3f} [{lift_info['ci_low']:+.3f}, {lift_info['ci_high']:+.3f}] {verdict}"
            )
        else:
            lines.append(
                f"Vector lift ({lift_info['split']} {lift_info['metric']}, categories={lift_cats}, "
                f"n={lift_info['n']}): {verdict} ({lift_info.get('reason')})"
            )
    failed = failing_cases(report)
    holdout_failed = len(failing_cases(report, split="holdout"))
    lines.extend([
        "",
        f"Failing production dev cases ({len(failed)}): {', '.join(failed) or 'none'}",
        f"Failing production holdout cases: {holdout_failed} (ids are not printed)",
    ])
    if gate is not None:
        lines.append("")
        lines.append("GATE: " + ("PASS" if gate["passed"] else "FAIL"))
        if report.get("release_result") is False:
            lines.append("  NOT A RELEASE RESULT: quick non-release check only (shipping gate needs model2vec + gte).")
        tiers = gate.get("tiers") or {}
        if tiers:
            lines.append(
                "  tiers: "
                + ", ".join(f"{name} {mode}" for name, mode in tiers.items())
            )
        stats = gate.get("statistics") or {}
        if stats:
            margins = stats.get("non_inferiority_margin") or {}
            lines.append(
                f"  holdout n={stats.get('n_holdout')}, non-inferiority margin "
                + ", ".join(f"{name} {value:.4f}" for name, value in margins.items())
                + f", generalization gap {stats.get('generalization_gap'):+.4f}"
            )
        lines.extend(f"  - {item}" for item in gate["failures"])
        lines.extend(f"  ! {item}" for item in gate["warnings"])
        lines.extend(
            f"  ~ reported, not gating: {item}" for item in gate.get("reported") or []
        )
    return "\n".join(lines)


def model2vec_available() -> bool:
    """Return True when the model2vec provider loads from the local cache."""
    from .embedding import EmbeddingUnavailable, resolve_provider

    try:
        resolve_provider("model2vec")
    except EmbeddingUnavailable:
        return False
    return True


def secondary_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Keep the headline numbers of an ungated comparison run."""
    return {
        "embedding_provider": report["embedding_provider"],
        "reranker": report.get("reranker", "none"),
        "systems": {
            system: {split: report["systems"][system][split] for split in (*SPLITS, "all")}
            for system in ("production", "bm25")
        },
        "categories": {
            name: {
                split: {
                    "mrr_at_10": values[split]["mrr_at_10"],
                    "rank_1_rate": values[split].get("rank_1_rate"),
                }
                for split in (*SPLITS, "all")
            }
            for name, values in report["systems"]["production"]["categories"].items()
        },
    }


def render_secondary(secondary: dict[str, Any]) -> str:
    lines = [
        "",
        f"Second run (provider={secondary['embedding_provider']}, reranker={secondary.get('reranker', 'none')}):",
        f"{'system':<11}{'split':<9}{'MRR@10':>8}{'R@1':>8}{'R@5':>8}{'nDCG@10':>9}",
    ]
    for system in ("production", "bm25"):
        for split in (*SPLITS, "all"):
            values = secondary["systems"][system][split]
            lines.append(
                f"{system:<11}{split:<9}{_fmt(values['mrr_at_10']):>8}"
                f"{_fmt(values.get('rank_1_rate')):>8}"
                f"{_fmt(values['recall_at_5']):>8}{_fmt(values['ndcg_at_10']):>9}"
            )
    return "\n".join(lines)


def _runs_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "runs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-memory-retrieval-eval",
        description=(
            "Run the graded retrieval evaluation and the regression gate. "
            "The command exits with 1 when the gate fails."
        ),
    )
    parser.add_argument("--label", default="manual", help="Label for the report file.")
    parser.add_argument(
        "--suite",
        choices=SUITE_CHOICES,
        default="eval",
        help="Select the benchmark suite. Use eval or hard. The default is eval.",
    )
    parser.add_argument("--embedding-provider", default=None, help="Embedding provider. The default is model2vec.")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="Allowed drop of a headline metric below the baseline.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline file. Defaults to baseline.json or baseline-<reranker>.json.")
    parser.add_argument("--write-baseline", action="store_true", help="Record the current headline metrics as the baseline.")
    parser.add_argument("--refresh-lock", action="store_true", help="Write a new contract lock after an intentional contract change.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for the JSON report. The default is benchmarks/runs/.")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report.")
    parser.add_argument("--quick", action="store_true", help="Run the quick offline hashed check without a reranker. This check is not a release result.")
    parser.add_argument("--skip-model2vec", action="store_true", help="Do not run and gate the model2vec provider after the hashed provider.")
    parser.add_argument("--reranker", choices=RERANKERS, default=None, help="Second-stage reranker. The default is gte. Use none for first-stage order.")
    parser.add_argument(
        "--component",
        action="store_true",
        help="Downgrade the non-shipping configuration rule to a warning while keeping all other gate checks active.",
    )
    parser.add_argument("--cases", type=Path, help="Private mode: graded cases file.")
    parser.add_argument("--vault", type=Path, help="Private mode: Markdown vault directory.")
    parser.add_argument("--artifact-db", type=Path, help="Private mode: artifact SQLite database. The command reads a copy.")
    args = parser.parse_args(argv)

    root = eval_root() if args.suite == "eval" else eval_root(args.suite)
    if args.refresh_lock:
        print(f"Wrote {root / LOCK_NAME} sha256={write_lock(root)}")
        return 0

    private = args.cases is not None or args.vault is not None
    if private and (args.cases is None or args.vault is None):
        parser.error("Private mode needs both --cases and --vault.")
    if private and args.write_baseline:
        parser.error("Private mode cannot write the public baseline.")
    if args.quick:
        if args.write_baseline:
            parser.error("Do not combine --quick with --write-baseline.")
        if args.embedding_provider not in (None, "hashed") or args.reranker not in (None, "none"):
            parser.error("--quick uses hashed embeddings with no reranker. Remove the conflicting flags.")
        args.embedding_provider, args.reranker, args.skip_model2vec = "hashed", "none", True
    else:
        args.embedding_provider = args.embedding_provider or SHIPPING_PROVIDER
        args.reranker = args.reranker or SHIPPING_RERANKER
    if args.embedding_provider == "auto":
        args.embedding_provider = SHIPPING_PROVIDER if model2vec_available() else "hashed"
    if not private and args.embedding_provider not in BASELINE_PROVIDERS:
        parser.error(f"Select a supported embedding provider: {', '.join(BASELINE_PROVIDERS)}.")

    fixture_run = lambda provider, digest: run_evaluation(
        cases_path=root / "cases.json", vault=root / "fixtures" / "vault",
        artifacts_json=root / "fixtures" / "artifacts.json", embedding_provider=provider,
        label=args.label, contract_sha256=digest, reranker=args.reranker,
        suite=args.suite, include_vectors_off=(args.suite == "hard"),
    )
    try:
        if private:
            report = run_evaluation(
                cases_path=args.cases, vault=args.vault, artifact_db=args.artifact_db,
                embedding_provider=args.embedding_provider, label=args.label,
                mode="private", reranker=args.reranker,
            )
        else:
            report = fixture_run(args.embedding_provider, verify_contract(root))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    comparison_failure = ""
    real_embedder_report: dict[str, Any] | None = None
    if not private and not args.write_baseline and not args.skip_model2vec and args.embedding_provider == "hashed":
        if not model2vec_available():
            comparison_failure = "model2vec: required shipping provider is unavailable"
        else:
            try:
                real_embedder_report = fixture_run("model2vec", report.get("contract_sha256"))
                report["secondary"] = secondary_summary(real_embedder_report)
            except (OSError, RuntimeError, ValueError) as exc:
                comparison_failure = f"model2vec: run failed: {exc}"

    shipping_ran = args.reranker == SHIPPING_RERANKER and (args.embedding_provider == SHIPPING_PROVIDER or real_embedder_report is not None)
    report["release_result"] = not private and not args.quick and shipping_ran
    baseline_path = args.baseline or root / baseline_name(args.reranker)
    if args.write_baseline:
        # A new baseline replaces the regression reference, so only the
        # absolute rules apply. A failing run never becomes the baseline.
        gate = evaluate_gate(report, None, tolerance=args.tolerance)
        gate["warnings"] = [w for w in gate["warnings"] if not w.startswith("baseline: no recorded")]
        if gate["passed"]:
            write_baseline(baseline_path, report)
            gate["warnings"].append(f"baseline written to {baseline_path}")
        else:
            gate["warnings"].append("the gate failed, so the baseline was not written")
    elif private:
        gate = evaluate_gate(report, None, tolerance=args.tolerance)
        gate["warnings"].append("private mode compares with BM25 only")
    else:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None
        gate = evaluate_gate(report, baseline, tolerance=args.tolerance, require_baseline=True)
        if real_embedder_report is not None:
            real_gate = evaluate_gate(real_embedder_report, baseline, tolerance=args.tolerance, require_baseline=True)
            for kind in ("failures", "warnings", "reported"):
                gate[kind].extend(f"model2vec: {item}" for item in real_gate[kind])
            gate["passed"] = gate["passed"] and real_gate["passed"]
    if comparison_failure:
        gate["failures"].append(comparison_failure)
        gate["passed"] = False
    if not report["release_result"] and not private and not args.write_baseline:
        if not args.quick and not args.component:
            gate["failures"].append(
                f"shipping: release gate requires {SHIPPING_PROVIDER} with {SHIPPING_RERANKER} "
                "(use --quick for a non-release hashed check)"
            )
            gate["passed"] = False
        elif args.component and not args.quick:
            gate["warnings"].append(
                f"shipping: component run is not the release gate "
                f"(release gate requires {SHIPPING_PROVIDER} with {SHIPPING_RERANKER})"
            )
        gate["warnings"].append("not a release result: run model2vec with gte for the release gate")
    report["gate"] = gate

    output_dir = args.output_dir or _runs_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suite_suffix = "" if args.suite == "eval" or private else f"-{args.suite}"
    output = output_dir / f"retrieval-eval-{stamp}-{report['mode']}{suite_suffix}-{args.label}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_summary(report, gate))
        if report.get("secondary"):
            print(render_secondary(report["secondary"]))
        print(f"\nReport: {output}")
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
