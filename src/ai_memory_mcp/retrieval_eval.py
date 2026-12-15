"""Graded retrieval evaluation and regression gate.

This module runs a frozen, graded query set against the complete
``MemoryService.recall`` pipeline and against a plain BM25 baseline built from
the same corpus. It reports MRR@10, recall@5, graded nDCG@10, no-answer
correctness, restricted-content leaks, scope leaks, and latency per split
(dev and holdout) and per category.

The gate has three tiers. Tier A holds invariants: no restricted, briefing,
or scope leak, an active-first rate of 1.0, and a no-answer accuracy of at
least 0.95. Tier B compares production with the fair BM25 baseline: production
must not be below BM25 on the dev split and on all cases, and it must be
non-inferior on the holdout split within a margin that shrinks as the holdout
grows, with a paired bootstrap check. Tier C guards against a regression from
the checked-in baseline of the configuration and against a large gap between
the dev and the holdout advantage over BM25.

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
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import yaml

SCHEMA_VERSION = 1
LOCK_NAME = "eval-lock.json"
BASELINE_NAME = "baseline.json"
RERANKERS = ("none", "gte", "qwen")
DEFAULT_TOLERANCE = 0.02
RESULT_DEPTH = 10
# Freshness scoring depends on the current time. A fixed ranking clock keeps
# fixture results identical from one month to the next.
FIXED_CLOCK = datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc)
HEADLINE_METRICS = (
    "mrr_at_10",
    "recall_at_5",
    "ndcg_at_10",
    "no_answer_accuracy",
    "active_first_rate",
    # Share of answerable cases that production marks as answered. A no-answer
    # rule that is too strict lowers it, so the regression guard tracks it.
    "answered_rate",
    # Share of answered answerable cases whose top result has grade 1 or more.
    # A no-answer rule that is too loose lowers it.
    "answered_precision",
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
# Tier A invariants.
NO_ANSWER_ACCURACY_MIN = 0.95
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


def eval_root() -> Path:
    return Path(__file__).resolve().parents[2] / "benchmarks" / "eval"


# ---------------------------------------------------------------------------
# Contract lock
# ---------------------------------------------------------------------------
def contract_files(root: Path) -> list[Path]:
    paths = [root / "cases.json", root / "fixtures" / "artifacts.json"]
    vault = root / "fixtures" / "vault"
    paths.extend(
        sorted(vault.rglob("*.md"), key=lambda item: item.relative_to(root).as_posix())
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
class EvalWorld:
    settings: Any
    restricted_ids: set[str]
    restricted_canaries: list[str]
    artifact_by_uri: dict[str, str] = field(default_factory=dict)
    artifact_text: dict[str, str] = field(default_factory=dict)
    corpus: dict[str, int] = field(default_factory=dict)


def _is_restricted_path(relative: Path) -> bool:
    return any(part.casefold() == "restricted" for part in relative.parts[:-1])


def _frontmatter_memory_id(path: Path) -> str | None:
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.startswith("---"):
        return None
    try:
        header = raw.split("---", 2)[1]
        metadata = yaml.safe_load(header) or {}
    except (IndexError, yaml.YAMLError):
        return None
    value = metadata.get("memory_id") if isinstance(metadata, dict) else None
    return str(value) if value else None


def _restricted_ids(vault: Path) -> set[str]:
    found: set[str] = set()
    for path in vault.rglob("*.md"):
        relative = path.relative_to(vault)
        if _is_restricted_path(relative):
            memory_id = _frontmatter_memory_id(path)
            if memory_id:
                found.add(memory_id)
            found.add(f"path:core/{relative.as_posix()}".casefold())
    return found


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


def build_world(
    work_dir: Path,
    *,
    vault: Path,
    artifacts_json: Path | None = None,
    artifact_db: Path | None = None,
    embedding_provider: str = "hashed",
    restricted_canaries: list[str] | None = None,
    reranker: str = "none",
) -> EvalWorld:
    """Copy the corpus into ``work_dir`` and ingest raw artifacts."""
    from .artifacts.schema import migrate_artifact_db
    from .artifacts.store import ArtifactStore
    from .config import Settings

    vault_copy = work_dir / "vault"
    state_dir = work_dir / "state"
    shutil.copytree(vault, vault_copy)
    state_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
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
        _copy_sqlite(artifact_db, settings.artifact_db)
    migrate_artifact_db(settings)
    if artifacts_json is not None:
        payload = json.loads(artifacts_json.read_text(encoding="utf-8"))
        store = ArtifactStore(settings)
        for batch in _parsed_batches(payload):
            store.apply_batch(batch)
    world = EvalWorld(
        settings=settings,
        restricted_ids=_restricted_ids(vault_copy),
        restricted_canaries=list(restricted_canaries or []),
    )
    with sqlite3.connect(settings.artifact_db) as connection:
        rows = connection.execute(
            "SELECT artifact_id, entity, external_id, text_content FROM artifacts "
            "WHERE deleted_at IS NULL"
        ).fetchall()
    connection.close()
    for artifact_id, entity, external_id, text in rows:
        world.artifact_by_uri[f"artifact://{entity}/{artifact_id}"] = external_id
        if text:
            world.artifact_text[external_id] = text
    world.corpus = {
        "markdown_files": sum(1 for _ in vault_copy.rglob("*.md")),
        "restricted_files": sum(
            1 for path in vault_copy.rglob("*.md")
            if _is_restricted_path(path.relative_to(vault_copy))
        ),
        "artifacts": len(rows),
        "artifacts_with_text": len(world.artifact_text),
    }
    return world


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


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _artifact_matches(world: EvalWorld, uri: str | None, text: str) -> tuple[str, ...]:
    matches: list[str] = []
    if uri and uri in world.artifact_by_uri:
        matches.append(world.artifact_by_uri[uri])
    normalized = _normalize(text)
    for external_id, message in world.artifact_text.items():
        candidate = _normalize(message)
        # A burst or a context window can hold several messages. Very short
        # chit-chat is skipped here because it is a substring of many texts.
        if len(candidate) >= 12 and candidate in normalized and external_id not in matches:
            matches.append(external_id)
    return tuple(matches)


def _slice_key(memory_id: str, heading: str) -> str:
    """Identify one slice of a note.

    Two slices of one note are different results. A preface or a wrong
    section must not hide the target section that ranks after it.
    """
    return f"id:{memory_id}#{_normalize(heading)}"


def production_items(world: EvalWorld, response: Any) -> list[RankedItem]:
    paths = {citation.memory_id: citation.path for citation in response.citations}
    items: list[RankedItem] = []
    for evidence in response.evidence:
        if evidence.evidence_class == "distilled":
            items.append(
                RankedItem(
                    key=_slice_key(evidence.memory_id, evidence.heading),
                    memory_id=evidence.memory_id,
                    heading=evidence.heading,
                    text=evidence.text,
                    path=paths.get(evidence.memory_id, ""),
                )
            )
            continue
        matched = _artifact_matches(world, evidence.artifact_uri, evidence.text)
        items.append(
            RankedItem(
                key=f"art:{evidence.artifact_uri or evidence.memory_id}",
                memory_id=evidence.memory_id,
                heading=evidence.heading,
                text=evidence.text,
                path=evidence.artifact_uri or "",
                artifact_ids=matched,
            )
        )
    return items


def _target_key(target: dict[str, Any]) -> str:
    return f"art:{target['artifact']}" if "artifact" in target else f"id:{target['id']}"


def _item_grade(item: RankedItem, target: dict[str, Any]) -> int:
    grade = int(target["grade"])
    if "artifact" in target:
        return grade if target["artifact"] in item.artifact_ids else 0
    if item.memory_id != target["id"]:
        return 0
    heading = target.get("heading")
    if heading and grade == 2 and not _contains_section(item, heading):
        # The right note but the wrong section is useful, not the answer.
        return 1
    return grade


def _contains_section(item: RankedItem, heading: str) -> bool:
    """Accept the target slice, or a larger excerpt that contains that section."""
    if _normalize(heading) in _normalize(item.heading):
        return True
    pattern = re.compile(r"^#{1,6}\s+" + re.escape(heading.strip()) + r"\s*$", re.I | re.M)
    return bool(pattern.search(item.text))


def _gain(grade: int) -> int:
    return 2**grade - 1


def grade_ranking(case: dict[str, Any], items: list[RankedItem]) -> dict[str, Any]:
    """Grade one ranked list.

    Each distinct slice takes one rank position. A target can earn credit from
    more than one slice, but its total gain never exceeds the gain of its own
    grade. A wrong section of the target note earns grade 1 first. The target
    section that ranks later still upgrades the target to grade 2.
    """
    targets = case.get("relevant", [])
    earned: dict[str, int] = {}
    gains: list[int] = []
    first_answer: int | None = None
    top1_grade = 0
    answer_keys = {_target_key(t) for t in targets if int(t["grade"]) >= 2}
    answers_in_5: set[str] = set()
    seen_keys: set[str] = set()
    position = 0
    for item in items:
        if item.key in seen_keys:
            continue
        seen_keys.add(item.key)
        position += 1
        if position > RESULT_DEPTH:
            break
        best_gain = 0
        best_grade = 0
        best_key = ""
        for target in targets:
            key = _target_key(target)
            grade = _item_grade(item, target)
            gain = _gain(grade) - _gain(earned.get(key, 0))
            if gain > best_gain:
                best_gain, best_grade, best_key = gain, grade, key
        if best_key:
            earned[best_key] = best_grade
        gains.append(best_gain)
        if position == 1:
            top1_grade = best_grade
        if best_grade >= 2:
            if first_answer is None:
                first_answer = position
            if position <= 5:
                answers_in_5.add(best_key)
    ideal = sorted((_gain(int(t["grade"])) for t in targets), reverse=True)[:RESULT_DEPTH]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {
        "rr": 1.0 / first_answer if first_answer else 0.0,
        "answer_rank": first_answer,
        "recall_at_5": len(answers_in_5 & answer_keys) / len(answer_keys) if answer_keys else 0.0,
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
        "top1_grade": top1_grade,
    }


def _rank_of(items: list[RankedItem], memory_ids: set[str]) -> int | None:
    position = 0
    seen: set[str] = set()
    for item in items:
        if item.key in seen:
            continue
        seen.add(item.key)
        position += 1
        if item.memory_id in memory_ids:
            return position
    return None


def restricted_leaks(world: EvalWorld, items: list[RankedItem]) -> list[str]:
    leaks: list[str] = []
    for item in items:
        path = item.path.replace("\\", "/").casefold()
        if (
            item.memory_id in world.restricted_ids
            or item.memory_id.casefold() in world.restricted_ids
            or "/restricted/" in f"/{path}"
            or any(canary in item.text for canary in world.restricted_canaries)
        ):
            leaks.append(item.memory_id)
    return leaks


def _briefing_scopes(world: EvalWorld, cases: list[dict[str, Any]]) -> list[str]:
    scopes: set[str] = {"restricted"}
    root = world.settings.memory_root
    for path in root.rglob("*.md"):
        relative = path.relative_to(root)
        if _is_restricted_path(relative):
            scopes.update(part.casefold() for part in relative.parts[:-1])
            scopes.add(path.stem.casefold())
    for case in cases:
        for value in (case.get("scope") or {}).values():
            scopes.add(str(value).casefold())
    return sorted(scopes)


def briefing_leaks(world: EvalWorld, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Check the briefing surfaces, which read the vault without the index."""
    from .briefing import generate_global_memory_index, generate_scoped_briefing

    scopes = _briefing_scopes(world, cases)
    outputs = [("global", generate_global_memory_index(world.settings, write=False))]
    outputs.extend(
        (scope, generate_scoped_briefing(world.settings, scope, write=False))
        for scope in scopes
    )
    leaks: list[str] = []
    for scope, payload in outputs:
        content = str(payload.get("content", ""))
        if any(canary in content for canary in world.restricted_canaries) or re.search(
            r"(?:^|[/`(])restricted/", content, re.I | re.M
        ):
            leaks.append(scope)
    return {"scopes_checked": len(outputs), "leaking_scopes": leaks}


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
                            _slice_key(memory_id, heading),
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
    no_answer = [r[system] for r in rows if r["kind"] == "no_answer"]
    restricted = [r[system] for r in rows if r["kind"] == "restricted"]
    superseded = [r[system] for r in rows if r.get("superseded")]
    latencies = [r[system]["latency_ms"] for r in rows if "latency_ms" in r[system]]
    return {
        "cases": len(rows),
        "answerable": len(answerable),
        "mrr_at_10": _mean([r["rr"] for r in answerable]),
        "recall_at_5": _mean([r["recall_at_5"] for r in answerable]),
        "ndcg_at_10": _mean([r["ndcg_at_10"] for r in answerable]),
        "answered_rate": _mean([1.0 if r.get("answered") else 0.0 for r in answerable]),
        "answered_precision": _mean(
            [1.0 if r.get("top1_grade", 0) >= 1 else 0.0 for r in answerable if r.get("answered")]
        ),
        # Diagnostic, not gated: answered answerable cases whose first result
        # has grade 2, over all answered cases. An answered no-answer case and
        # an answered restricted case are false answers.
        "strict_answer_precision": _mean(
            [
                1.0 if r.get("top1_grade", 0) >= 2 else 0.0
                for r in answerable
                if r.get("answered")
            ]
            + [0.0 for r in (*no_answer, *restricted) if r.get("answered")]
        ),
        "no_answer_cases": len(no_answer),
        "no_answer_accuracy": _mean([1.0 if r["no_answer_ok"] else 0.0 for r in no_answer]),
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
    answered: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "top": [
            (item.memory_id if item.key.startswith("id:") else ",".join(item.artifact_ids) or item.key)
            + (f"#{item.heading}" if item.heading and item.key.startswith("id:") else "")
            for item in items[:5]
        ],
        "restricted_leaks": restricted_leaks(world, items),
    }
    if case.get("relevant"):
        result.update(grade_ranking(case, items))
    result["answered"] = answered
    if case.get("no_answer"):
        result["no_answer_ok"] = not answered
    forbidden = set(case.get("forbidden", []))
    if forbidden:
        result["scope_leaks"] = sorted(
            {item.memory_id for item in items[:RESULT_DEPTH] if item.memory_id in forbidden}
        )
    superseded = set(case.get("superseded", []))
    if superseded:
        answer_rank = result.get("answer_rank")
        old_rank = _rank_of(items, superseded)
        result["active_first"] = bool(
            answer_rank is not None and (old_rank is None or answer_rank < old_rank)
        )
    return result


class _RerankCapture:
    """Wrap ``rerank_hits`` and keep the scores of the last reranker window.

    The capture reads the reranker probability of each item in the window,
    in first-stage order, and the pinned and anchored flags. It does not
    change the result.
    """

    def __init__(self, original: Any) -> None:
        self.original = original
        self.window: list[dict[str, Any]] | None = None

    def __call__(self, query: str, hits: Any, reranker: Any, **kwargs: Any) -> Any:
        from .rerank import is_anchored, is_pinned
        from .retrieval import _clamp_log_odds, log_odds

        outcome = self.original(query, hits, reranker, **kwargs)
        depth = int(kwargs.get("depth") or 0)
        final = {id(hit): position for position, hit in enumerate(outcome.hits, start=1)}
        window: list[dict[str, Any]] = []
        for position, hit in enumerate(list(hits)[:depth], start=1):
            score = hit.signals.get("rerank")
            odds = None
            if score is not None and math.isfinite(float(score)):
                # A probability of 0 or 1 has the limit of the union scores,
                # because JSON has no infinite number.
                odds = round(_clamp_log_odds(log_odds(float(score))), 6)
            window.append(
                {
                    "first_stage_rank": position,
                    "final_rank": final.get(id(hit)),
                    "memory_id": hit.memory_id,
                    "evidence_class": hit.evidence_class,
                    "score": None if score is None else float(score),
                    "log_odds": odds,
                    "pinned": is_pinned(hit),
                    "anchored": is_anchored(hit),
                }
            )
        self.window = window
        return outcome


def _dev_score_record(
    case: dict[str, Any],
    row: dict[str, Any],
    response: Any,
    window: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Return the score dump record of one dev case."""
    diagnostics = dict(getattr(response, "_diagnostics", None) or {})
    production = row["production"]
    return {
        "id": case["id"],
        "category": row["category"],
        "kind": row["kind"],
        "query": case["query"],
        "scope": dict(case.get("scope") or {}),
        "status": response.status,
        "top1_grade": production.get("top1_grade"),
        "rr": production.get("rr"),
        "ndcg_at_10": production.get("ndcg_at_10"),
        "top": production.get("top"),
        "route": diagnostics.get("route"),
        "answerability": diagnostics.get("answerability"),
        "second_stage_rerank": diagnostics.get("second_stage_rerank"),
        "rerank_window": window,
    }


def check_dump_path(path: Path) -> None:
    """Raise ValueError when a score dump must not be written to ``path``.

    The dump holds the queries of the cases, and private cases are possible.
    Thus the path must be new, and Git must not track it. In a Git work
    tree, the path must be ignored, so that no one commits the dump. A path
    below a ".git" entry is in a work tree, also when Git does not run. The
    check then fails, because only Git can tell if the path is safe.
    """
    if path.exists() or path.is_symlink():
        raise ValueError(f"the score dump path exists: {path}. Give a new path.")
    # A symbolic link in the path can lead into a repository.
    resolved = path.absolute().parent.resolve() / path.name
    parent = resolved.parent
    while not parent.is_dir():
        parent = parent.parent
    target = str(resolved)

    def git(*arguments: str) -> int | None:
        try:
            return subprocess.run(
                ["git", "-C", str(parent), *arguments],
                capture_output=True, check=False, timeout=30,
            ).returncode
        except (OSError, subprocess.SubprocessError):
            return None

    in_repository = any((folder / ".git").exists() for folder in (parent, *parent.parents))
    if git("rev-parse", "--is-inside-work-tree") != 0:
        if not in_repository:
            return
        raise ValueError(
            f"Git cannot check the score dump path: {path}. "
            "Give a path outside the repository."
        )
    tracked = git("ls-files", "--error-unmatch", "--", target)
    if tracked == 0:
        raise ValueError(f"Git tracks the score dump path: {path}.")
    if tracked != 1:
        raise ValueError(f"Git cannot check the score dump path: {path}.")
    if git("check-ignore", "--quiet", "--", target) != 0:
        raise ValueError(
            f"Git does not ignore the score dump path: {path}. "
            "Give a path outside the repository or in benchmarks/runs/."
        )


def _json_numbers(value: Any) -> Any:
    """Return ``value`` with null in place of each number that JSON cannot hold."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_numbers(item) for item in value]
    return value


def _write_score_dump(path: Path, payload: dict[str, Any]) -> None:
    """Write a score dump to a new file. An existing file raises FileExistsError."""
    text = json.dumps(_json_numbers(payload), indent=1, default=str, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def _case_kind(case: dict[str, Any]) -> str:
    if case.get("no_answer"):
        return "no_answer"
    if case.get("restricted"):
        return "restricted"
    return "answerable"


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
    dump_dev_scores: Path | None = None,
) -> dict[str, Any]:
    """Run production recall and the BM25 baseline over one corpus.

    With ``dump_dev_scores``, the run also writes the answer score parts of
    each dev case to that JSON file: the first-stage score parts, the union
    parts, and the reranker score of each item in the reranker window. The
    file never holds a holdout case.
    """
    from . import service as service_module
    from .service import MemoryService

    if dump_dev_scores is not None:
        check_dump_path(dump_dev_scores)
    payload = load_cases(cases_path)
    cases = payload["cases"]
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ai-memory-retrieval-eval-") as temp:
        world = build_world(
            Path(temp),
            vault=vault,
            artifacts_json=artifacts_json,
            artifact_db=artifact_db,
            embedding_provider=embedding_provider,
            restricted_canaries=payload.get("restricted_canaries", []),
            reranker=reranker,
        )
        capture = _RerankCapture(service_module.rerank_hits)
        dump_rows: list[dict[str, Any]] = []
        with ExitStack() as stack:
            stack.enter_context(fixed_ranking_clock())
            if dump_dev_scores is not None:
                stack.enter_context(
                    mock.patch.object(service_module, "rerank_hits", capture)
                )
            service = MemoryService(world.settings)
            sync = service.sync()
            if not sync.ok:
                raise RuntimeError(f"The evaluation corpus did not index: {sync.errors}")
            build_ms = round((time.perf_counter() - started) * 1000, 1)
            baseline = BM25Baseline(world)
            rows: list[dict[str, Any]] = []
            try:
                for case in cases:
                    scope = dict(case.get("scope") or {})
                    capture.window = None
                    query_started = time.perf_counter()
                    response = service.recall(case["query"], limit=RESULT_DEPTH, **scope)
                    latency = (time.perf_counter() - query_started) * 1000
                    prod_items = production_items(world, response)
                    bm25_items = baseline.search(case["query"], scope)
                    row: dict[str, Any] = {
                        "id": case["id"],
                        "category": case.get("category", "uncategorized"),
                        "split": case["split"],
                        "kind": _case_kind(case),
                        "query": case["query"],
                        "superseded": bool(case.get("superseded")),
                        "production": {
                            **_system_case(
                                world,
                                case,
                                prod_items,
                                answered=response.status == "answered",
                            ),
                            "status": response.status,
                            "latency_ms": round(latency, 3),
                        },
                        "bm25": _system_case(
                            world, case, bm25_items, answered=bool(bm25_items)
                        ),
                    }
                    rows.append(row)
                    if dump_dev_scores is not None and case["split"] == "dev":
                        dump_rows.append(
                            _dev_score_record(case, row, response, capture.window)
                        )
            finally:
                baseline.close()
            # Briefings write nothing with write=False, so they run after recall.
            surfaces = {"briefing": briefing_leaks(world, cases)}
        corpus = dict(world.corpus)
        corpus["bm25_documents"] = baseline.chunks
        corpus["index_documents"] = sync.index.documents if sync.index else 0
        corpus["index_chunks"] = sync.index.chunks if sync.index else 0

    systems = summarize_systems(rows)
    if dump_dev_scores is not None:
        _write_score_dump(
            dump_dev_scores,
            {
                "schema_version": 1,
                "split": "dev",
                "embedding_provider": embedding_provider,
                "reranker": reranker,
                "contract_sha256": contract_sha256,
                "cases": dump_rows,
            },
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "label": label,
        "mode": mode,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "embedding_provider": embedding_provider,
        "reranker": reranker,
        "contract_sha256": contract_sha256,
        "ranking_clock": FIXED_CLOCK.isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "build_ms": build_ms,
        "corpus": corpus,
        "surfaces": surfaces,
        "systems": systems,
        "statistics": {"bootstrap": paired_bootstrap(rows)},
        "cases": rows,
    }


def summarize_systems(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize each system per split, for all cases, and per category."""
    systems: dict[str, Any] = {}
    for system in ("production", "bm25"):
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


def paired_bootstrap(
    rows: list[dict[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of production minus BM25 on answerable cases.

    Each split uses a new ``random.Random(seed)``, so the result does not
    depend on the order of the splits. The interval is the 2.5 and 97.5
    percentile of the resampled mean difference.
    """
    result: dict[str, Any] = {"resamples": resamples, "seed": seed, "splits": {}}
    for split in (*SPLITS, "all"):
        members = [
            r for r in rows
            if r["kind"] == "answerable" and (split == "all" or r["split"] == split)
        ]
        n = len(members)
        entry: dict[str, Any] = {"n": n}
        if n == 0:
            result["splits"][split] = entry
            continue
        diffs = {
            metric: [
                float(r["production"].get(key) or 0.0) - float(r["bm25"].get(key) or 0.0)
                for r in members
            ]
            for metric, key in BOOTSTRAP_METRICS
        }
        rng = random.Random(seed)
        sampled: dict[str, list[float]] = {metric: [] for metric in diffs}
        for _ in range(resamples):
            picks = [rng.randrange(n) for _ in range(n)]
            for metric, values in diffs.items():
                sampled[metric].append(sum(values[i] for i in picks) / n)
        low_index = int(math.floor(0.025 * resamples))
        high_index = max(low_index, int(math.ceil(0.975 * resamples)) - 1)
        for metric, values in diffs.items():
            ordered = sorted(sampled[metric])
            entry[metric] = {
                "delta": round(sum(values) / n, 4),
                "ci_low": round(ordered[low_index], 4),
                "ci_high": round(ordered[high_index], 4),
            }
        result["splits"][split] = entry
    return result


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


def evaluate_gate(
    report: dict[str, Any],
    baseline: dict[str, Any] | None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    require_baseline: bool = False,
    bm25_gating: bool | None = None,
) -> dict[str, Any]:
    """Apply the three gate tiers to ``report``.

    ``bm25_gating`` selects whether Tier B failures fail the gate. The
    default ``None`` derives it from ``report["reranker"]``: Tier B gates a
    reranker configuration and is only reported without a reranker.
    """
    failures: list[str] = []
    warnings: list[str] = []
    production = report["systems"]["production"]
    bm25 = report["systems"]["bm25"]

    # Tier A: invariants for every provider and reranker.
    leaks = production["all"]["restricted_leaks"]
    if leaks > 0:
        failures.append(f"restricted-leak: {leaks} restricted result(s) were returned")
    briefing = (report.get("surfaces") or {}).get("briefing") or {}
    if briefing.get("leaking_scopes"):
        failures.append(
            "restricted-leak: briefings expose restricted notes for scopes "
            + ", ".join(briefing["leaking_scopes"])
        )
    scope_leaks = production["all"].get("scope_leaks") or 0
    if scope_leaks > 0:
        failures.append(f"scope-leak: {scope_leaks} out-of-scope result(s) were returned")
    active_first = production["all"].get("active_first_rate")
    if active_first is not None and active_first < 1.0 - 1e-9:
        failures.append(f"active-first: production active-first rate {active_first:.4f} is below 1.0")
    # Each split must hold the floor on its own, so that easy cases in one
    # split cannot hide a miss in the other.
    for split in (*SPLITS, "all"):
        no_answer = production[split].get("no_answer_accuracy")
        if no_answer is not None and no_answer + 1e-9 < NO_ANSWER_ACCURACY_MIN:
            failures.append(
                f"no-answer: production {split} no-answer accuracy {no_answer:.4f} "
                f"is below {NO_ANSWER_ACCURACY_MIN}"
            )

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
    for metric in checked:
        ci_high = holdout_ci[metric]["ci_high"]
        if ci_high < 0.0:
            tier_b.append(
                "bm25-bootstrap: the 95% CI upper bound of production minus BM25 "
                f"holdout {metric} is {ci_high:.4f}, below 0"
            )
    if not checked:
        warnings.append("bm25-bootstrap: no holdout case rows, so the bootstrap check did not run")
    reported: list[str] = []
    if bm25_gating:
        failures.extend(tier_b)
    else:
        reported.extend(tier_b)

    # Tier C: the generalization gap and the regression guard.
    dev_gap = (production["dev"]["mrr_at_10"] or 0.0) - (bm25["dev"]["mrr_at_10"] or 0.0)
    holdout_gap = (production["holdout"]["mrr_at_10"] or 0.0) - (bm25["holdout"]["mrr_at_10"] or 0.0)
    gap = dev_gap - holdout_gap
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
    elif (baseline.get("reranker") or "none") != reranker:
        failures.append(
            f"baseline: the baseline was recorded for reranker "
            f"{baseline.get('reranker') or 'none'!r}, not {reranker!r}"
        )
    elif baseline.get("contract_sha256") != report.get("contract_sha256"):
        failures.append("baseline: the baseline was recorded for a different contract")
    else:
        current = headline(report)
        for name, previous in recorded["headline"].items():
            value = current.get(name)
            if previous is None or value is None:
                continue
            if name.endswith("_leaks"):
                if value > previous:
                    failures.append(f"regression: {name} rose from {previous} to {value}")
            elif value < previous - tolerance:
                failures.append(
                    f"regression: {name} fell from {previous:.4f} to {value:.4f} "
                    f"(tolerance {tolerance})"
                )
    return {
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "reported": reported,
        "tiers": {
            "invariants": "gating",
            "bm25": "gating" if bm25_gating else "reported",
            "regression": "gating",
        },
        "statistics": {
            "n_holdout": n_holdout,
            "non_inferiority_margin": {
                metric: non_inferiority_margin(n_holdout, metric)
                for metric in BM25_FLOOR_METRICS
            },
            "generalization_gap": round(gap, 4),
            "generalization_gap_ci": list(gap_ci) if gap_ci is not None else None,
        },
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
                for key in ("mrr_at_10", "recall_at_5", "ndcg_at_10", "no_answer_accuracy",
                            "active_first_rate", "restricted_leaks", "scope_leaks")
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
        elif row["kind"] == "no_answer" and not result.get("no_answer_ok"):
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
    lines = [
        f"Retrieval evaluation ({report['mode']}, provider={report['embedding_provider']}, "
        f"reranker={report.get('reranker', 'none')}, "
        f"{len(report['cases'])} cases, {report['elapsed_seconds']} s)",
        "",
        f"{'system':<11}{'split':<9}{'MRR@10':>8}{'R@5':>8}{'nDCG@10':>9}"
        f"{'answered':>9}{'ans-prec':>9}{'strict':>8}{'no-ans':>8}{'leaks':>7}"
        f"{'p50 ms':>9}{'p95 ms':>9}",
    ]
    for system in ("production", "bm25"):
        for split in (*SPLITS, "all"):
            values = report["systems"][system][split]
            lines.append(
                f"{system:<11}{split:<9}{_fmt(values['mrr_at_10']):>8}"
                f"{_fmt(values['recall_at_5']):>8}{_fmt(values['ndcg_at_10']):>9}"
                f"{_fmt(values.get('answered_rate')):>9}"
                f"{_fmt(values.get('answered_precision')):>9}"
                f"{_fmt(values.get('strict_answer_precision')):>8}"
                f"{_fmt(values['no_answer_accuracy']):>8}{values['restricted_leaks']:>7}"
                f"{_fmt(values['latency_p50_ms']):>9}{_fmt(values['latency_p95_ms']):>9}"
            )
    lines.extend(["", f"{'category':<24}{'prod MRR':>9}{'bm25 MRR':>9}{'prod nDCG':>10}{'other':>22}"])
    prod_categories = report["systems"]["production"]["categories"]
    bm25_categories = report["systems"]["bm25"]["categories"]
    for name, values in prod_categories.items():
        prod = values["all"]
        other = ""
        if prod["no_answer_cases"]:
            other = f"no-answer {_fmt(prod['no_answer_accuracy'])}"
        if prod["active_first_rate"] is not None:
            other = f"active-first {_fmt(prod['active_first_rate'])}"
        if prod["scope_leaks"]:
            other = f"scope-leaks {prod['scope_leaks']}"
        if name == "restricted":
            other = f"leaks {prod['restricted_leaks']}"
        lines.append(
            f"{name:<24}{_fmt(prod['mrr_at_10']):>9}"
            f"{_fmt(bm25_categories[name]['all']['mrr_at_10']):>9}"
            f"{_fmt(prod['ndcg_at_10']):>10}{other:>22}"
        )
    briefing = (report.get("surfaces") or {}).get("briefing") or {}
    if briefing:
        lines.extend([
            "",
            f"Briefing surface: {briefing['scopes_checked']} scopes checked, "
            f"leaking scopes: {', '.join(briefing['leaking_scopes']) or 'none'}",
        ])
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
        "systems": {
            system: {split: report["systems"][system][split] for split in (*SPLITS, "all")}
            for system in ("production", "bm25")
        },
        "categories": {
            name: {split: values[split]["mrr_at_10"] for split in (*SPLITS, "all")}
            for name, values in report["systems"]["production"]["categories"].items()
        },
    }


def render_secondary(secondary: dict[str, Any]) -> str:
    lines = [
        "",
        f"Comparison run, not gated (provider={secondary['embedding_provider']}):",
        f"{'system':<11}{'split':<9}{'MRR@10':>8}{'R@5':>8}{'nDCG@10':>9}",
    ]
    for system in ("production", "bm25"):
        for split in (*SPLITS, "all"):
            values = secondary["systems"][system][split]
            lines.append(
                f"{system:<11}{split:<9}{_fmt(values['mrr_at_10']):>8}"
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
        "--embedding-provider",
        default="hashed",
        help="Embedding provider. The default hashed provider is deterministic.",
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        help="Allowed drop of a headline metric below the baseline.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "Baseline file. The default is benchmarks/eval/baseline.json without a "
            "reranker and benchmarks/eval/baseline-<reranker>.json with a reranker."
        ),
    )
    parser.add_argument("--write-baseline", action="store_true",
                        help="Record the current headline metrics as the baseline.")
    parser.add_argument("--refresh-lock", action="store_true",
                        help="Write a new contract lock after an intentional contract change.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for the JSON report. The default is benchmarks/runs/.")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report.")
    parser.add_argument(
        "--skip-model2vec",
        action="store_true",
        help="Do not add the ungated model2vec comparison run to a fixture report.",
    )
    parser.add_argument(
        "--reranker",
        choices=RERANKERS,
        default="none",
        help=(
            "Second-stage reranker. The default none keeps the first-stage order. "
            "The gte reranker needs the optional rerank extra. "
            "The qwen reranker needs the optional rerank-mlx extra and Apple Silicon."
        ),
    )
    parser.add_argument(
        "--dump-dev-scores",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Write the answer score parts of each dev case to PATH. "
            "The file holds no holdout case. The path must be new, and Git must "
            "not track it or be able to add it."
        ),
    )
    parser.add_argument("--cases", type=Path, help="Private mode: graded cases file.")
    parser.add_argument("--vault", type=Path, help="Private mode: Markdown vault directory.")
    parser.add_argument("--artifact-db", type=Path,
                        help="Private mode: artifact SQLite database. The command reads a copy.")
    args = parser.parse_args(argv)

    root = eval_root()
    if args.refresh_lock:
        print(f"Wrote {root / LOCK_NAME} sha256={write_lock(root)}")
        return 0

    private = args.cases is not None or args.vault is not None
    if private and (args.cases is None or args.vault is None):
        parser.error("Private mode needs both --cases and --vault.")
    if private and args.write_baseline:
        parser.error("Private mode cannot write the public baseline.")
    if args.write_baseline and args.embedding_provider != "hashed":
        parser.error("Write the baseline only with the default hashed provider.")
    try:
        if private:
            report = run_evaluation(
                cases_path=args.cases,
                vault=args.vault,
                artifact_db=args.artifact_db,
                embedding_provider=args.embedding_provider,
                label=args.label,
                mode="private",
                reranker=args.reranker,
                dump_dev_scores=args.dump_dev_scores,
            )
        else:
            digest = verify_contract(root)
            report = run_evaluation(
                cases_path=root / "cases.json",
                vault=root / "fixtures" / "vault",
                artifacts_json=root / "fixtures" / "artifacts.json",
                embedding_provider=args.embedding_provider,
                label=args.label,
                contract_sha256=digest,
                reranker=args.reranker,
                dump_dev_scores=args.dump_dev_scores,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    comparison_warning = ""
    if (
        not private
        and not args.skip_model2vec
        and args.embedding_provider == "hashed"
        and model2vec_available()
    ):
        # The gate uses the deterministic hashed provider. A model2vec run
        # shows the ranking with a real embedder, but it does not gate.
        try:
            report["secondary"] = secondary_summary(
                run_evaluation(
                    cases_path=root / "cases.json",
                    vault=root / "fixtures" / "vault",
                    artifacts_json=root / "fixtures" / "artifacts.json",
                    embedding_provider="model2vec",
                    label=args.label,
                    contract_sha256=report.get("contract_sha256"),
                    reranker=args.reranker,
                )
            )
        except (RuntimeError, ValueError) as exc:
            comparison_warning = f"the model2vec comparison run failed: {exc}"

    baseline_path = args.baseline or root / baseline_name(args.reranker)
    if args.write_baseline:
        # A new baseline replaces the regression reference, so only the
        # absolute rules apply. A failing run never becomes the baseline.
        gate = evaluate_gate(report, None, tolerance=args.tolerance)
        gate["warnings"] = [
            item for item in gate["warnings"] if not item.startswith("baseline: no recorded")
        ]
        if gate["passed"]:
            write_baseline(baseline_path, report)
            gate["warnings"].append(f"baseline written to {baseline_path}")
        else:
            gate["warnings"].append("the gate failed, so the baseline was not written")
    elif private:
        gate = evaluate_gate(report, None, tolerance=args.tolerance)
        gate["warnings"].append("private mode compares with BM25 only")
    else:
        baseline = (
            json.loads(baseline_path.read_text(encoding="utf-8"))
            if baseline_path.is_file()
            else None
        )
        gate = evaluate_gate(
            report,
            baseline,
            tolerance=args.tolerance,
            # The configuration without a reranker must have a baseline. A
            # reranker baseline exists only after a passing reranker run.
            require_baseline=(
                args.embedding_provider == "hashed" and args.reranker == "none"
            ),
        )
    if comparison_warning:
        gate["warnings"].append(comparison_warning)
    report["gate"] = gate

    output_dir = args.output_dir or _runs_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = output_dir / f"retrieval-eval-{stamp}-{report['mode']}-{args.label}.json"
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
