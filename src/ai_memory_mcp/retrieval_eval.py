"""Graded retrieval evaluation and regression gate.

This module runs a frozen, graded query set against the complete
``MemoryService.recall`` pipeline and against a plain BM25 baseline built from
the same corpus. It reports MRR@10, recall@5, graded nDCG@10, the share of
multi-note cases with every target note, restricted-content leaks, scope
leaks, and latency per split (dev and holdout) and per category. A no-answer
case has no target. It checks for leaks only.

The gate has three tiers. Tier A holds invariants: no restricted, briefing,
or scope leak, and an active-first rate of 1.0. Tier B compares production with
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
from typing import Any, Iterator
from unittest import mock

import yaml

from . import constants
from .frontmatter import split_frontmatter

SCHEMA_VERSION = 1
LOCK_NAME = "eval-lock.json"
BASELINE_NAME = "baseline.json"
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
    artifact_by_uri: dict[str, str] = field(default_factory=dict)
    artifact_text: dict[str, str] = field(default_factory=dict)
    documents: dict[str, FixtureDocument] = field(default_factory=dict)
    corpus: dict[str, int] = field(default_factory=dict)


def _is_restricted_path(relative: Path) -> bool:
    return any(part.casefold() == "restricted" for part in relative.parts[:-1])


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


def _repo_aliases(value: str) -> set[str]:
    cleaned = _norm_scope(value)
    aliases = {cleaned} if cleaned else set()
    if "/" in cleaned:
        aliases.add(cleaned.rsplit("/", 1)[-1])
    parts = [p for p in cleaned.split("--") if p] if "--" in cleaned else []
    if len(parts) >= 2:
        aliases.update((parts[-1], "/".join(parts[1:])))
    return aliases


def _parse_fixture_documents(vault: Path) -> dict[str, FixtureDocument]:
    """Parse Markdown notes directly from the vault, independent of production indexing."""
    def _vals(raw: Any) -> list[str]:
        items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, str) else [])
        return [_norm_scope(v) for v in items if _norm_scope(v)]

    documents: dict[str, FixtureDocument] = {}
    for path in sorted(vault.rglob("*.md")):
        relative = path.relative_to(vault)
        header, body = split_frontmatter(path.read_text(encoding="utf-8-sig"))
        try:
            loaded = yaml.safe_load(header) if header is not None else {}
        except yaml.YAMLError:
            loaded = {}
        meta = loaded if isinstance(loaded, dict) else {}
        memory_id = str(meta.get("memory_id") or "").strip()
        if not memory_id:
            continue
        primary = meta.get("primary_scope") if isinstance(meta.get("primary_scope"), dict) else {}
        scope_kind = _norm_scope(primary.get("kind") or meta.get("scope_kind") or "reference")
        scope_id = _norm_scope(primary.get("id") or meta.get("scope_id") or "")
        dirs = [_norm_scope(part) for part in relative.parts[:-1]]
        path_vals = lambda marker: {dirs[i + 1] for i, p in enumerate(dirs[:-1]) if p == marker and dirs[i + 1]}
        collect = lambda kinds, keys, marker: (
            ({scope_id} if scope_kind in kinds and scope_id else set())
            | {v for k in keys for v in _vals(meta.get(k))}
        ) or path_vals(marker)
        scopes = {
            "project": frozenset(collect(("project",), ("projects", "related_projects"), "projects")),
            "repository": frozenset(
                a for v in collect(("repo", "repository"), ("repos", "related_repos"), "repos") for a in _repo_aliases(v)
            ),
            "ticket": frozenset(collect(("ticket",), ("identifiers",), "tickets")),
        }
        sections, superseded = _parse_markdown_sections(body)
        documents[memory_id] = FixtureDocument(
            memory_id=memory_id,
            path=relative.as_posix(),
            title=str(meta.get("title") or "").strip(),
            scalars={
                "status": _norm_scope(meta.get("status") or "active"),
                "root_scope": _norm_scope(meta.get("root_scope") or "general"),
                "record_type": _norm_scope(meta.get("record_type") or meta.get("type") or "note"),
                "collection": _norm_scope(meta.get("collection") or ""),
                "scope_kind": scope_kind,
                "scope_id": scope_id,
            },
            scopes=scopes,
            body=body,
            sections=sections,
            restricted=_is_restricted_path(relative),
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
        documents=_parse_fixture_documents(vault_copy),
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


def _artifact_matches(
    world: EvalWorld,
    uri: str | None,
    supporting_uris: Iterable[str] = (),
) -> tuple[str, ...]:
    matches: list[str] = []
    for candidate_uri in (uri, *supporting_uris):
        if candidate_uri and candidate_uri in world.artifact_by_uri:
            external_id = world.artifact_by_uri[candidate_uri]
            if external_id not in matches:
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
        matched = _artifact_matches(
            world,
            evidence.artifact_uri,
            getattr(evidence, "supporting_artifact_uris", ()),
        )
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


def contains_whole_value(text: str, expected: str) -> bool:
    """Match ``expected`` on whole-value boundaries (no code/number extensions)."""
    cleaned = expected.strip()
    if not cleaned:
        return True
    prefix = (
        (r"(?<![A-Za-z0-9_-])" + (r"(?<!\d\.)" if cleaned[0].isdigit() else ""))
        if re.match(r"^[A-Za-z0-9_]", cleaned) else ""
    )
    suffix = (
        (r"(?![A-Za-z0-9_-])" + (r"(?!\.\d)" if cleaned[-1].isdigit() else ""))
        if re.search(r"[A-Za-z0-9_]$", cleaned) else ""
    )
    return bool(re.search(f"{prefix}{re.escape(cleaned)}{suffix}", text, re.I))


_REDACTION_RE = re.compile(r"\[redacted(?:_[a-z_]+)?\]", re.I)
_SPEAKER_RE = re.compile(r"^[^:\n]{1,48}:\s+")


def _substantive(line: str, source: str) -> bool:
    return len(line.split()) >= 2 or len(line) >= len(source)


def _line_grounded(line: str, source: str) -> bool:
    """Return True when ``line`` (possibly secret-masked) appears in ``source``."""
    if not line:
        return False
    if line in source:
        return True
    if not _REDACTION_RE.search(line):
        return False
    parts = [_normalize(p) for p in _REDACTION_RE.split(line) if _normalize(p)]
    cursor = 0
    for part in parts:
        pos = source.find(part, cursor)
        if pos < 0:
            return False
        cursor = pos + len(part)
    return bool(parts)


def _has_real_source_text(item: RankedItem, target: dict[str, Any], world: EvalWorld | None) -> bool:
    """Require non-empty body text grounded in the target source (fail-closed when ``world`` is given)."""
    body = strip_headings(item.text)
    normalized_body = _normalize(body)
    if not normalized_body:
        return False
    if target.get("expected_text") and not contains_whole_value(body, str(target["expected_text"])):
        return False
    if world is None:
        return True
    lines = [_normalize(line) for line in body.splitlines() if _normalize(line)]
    if "artifact" in target:
        source = _normalize(world.artifact_text.get(str(target["artifact"]), ""))
        if not source:
            return False
        if source in normalized_body:
            return True
        candidates = [normalized_body, *(_normalize(_SPEAKER_RE.sub("", line, count=1)) for line in body.splitlines() if line.strip())]
        return any(
            _substantive(c, source) and _line_grounded(c, source)
            for c in candidates if c
        )
    doc = world.documents.get(str(target["id"]))
    if doc is None:
        return False
    heading = target.get("heading")
    sec_norm = _normalize(strip_headings(doc.sections.get(_normalize(str(heading)), "") if heading else doc.body))
    doc_norm = _normalize(strip_headings(doc.body))
    if not sec_norm:
        return False
    if doc.title and len(lines) > 1 and lines[0] == _normalize(doc.title):
        lines = lines[1:]
    if not lines or not all(_line_grounded(line, doc_norm) for line in lines):
        return False
    return any(_substantive(line, sec_norm) and _line_grounded(line, sec_norm) for line in dict.fromkeys(lines))


def _item_grade(
    item: RankedItem,
    target: dict[str, Any],
    world: EvalWorld | None = None,
) -> int:
    grade = int(target["grade"])
    if "artifact" in target:
        return grade if (target["artifact"] in item.artifact_ids and _has_real_source_text(item, target, world)) else 0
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
) -> dict[str, Any]:
    """Grade one ranked list.

    Every returned item takes its real rank position, including duplicates.
    A target can earn credit from more than one slice, but its total gain never
    exceeds the gain of its own grade. A wrong section of the target note earns
    grade 1 first. The target section that ranks later still upgrades the target
    to grade 2.
    """
    targets = case.get("relevant", [])
    earned: dict[str, int] = {}
    gains: list[int] = []
    first_answer: int | None = None
    answer_keys = {_target_key(t) for t in targets if int(t["grade"]) >= 2}
    answers_in_5: set[str] = set()
    seen_keys: set[str] = set()
    for position, item in enumerate(items[:RESULT_DEPTH], start=1):
        best_gain = 0
        best_grade = 0
        best_key = ""
        if item.key not in seen_keys:
            seen_keys.add(item.key)
            for target in targets:
                key = _target_key(target)
                grade = _item_grade(item, target, world)
                gain = _gain(grade) - _gain(earned.get(key, 0))
                if gain > best_gain:
                    best_gain, best_grade, best_key = gain, grade, key
        if best_key:
            earned[best_key] = best_grade
        gains.append(best_gain)
        if best_grade >= 2:
            if first_answer is None:
                first_answer = position
            if position <= 5:
                answers_in_5.add(best_key)
    ideal = sorted((_gain(int(t["grade"])) for t in targets), reverse=True)[:RESULT_DEPTH]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    result = {
        "rr": 1.0 / first_answer if first_answer else 0.0,
        "rank_1": first_answer == 1,
        "answer_rank": first_answer,
        "recall_at_5": len(answers_in_5 & answer_keys) / len(answer_keys) if answer_keys else 0.0,
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
    }
    if len(answer_keys) > 1:
        result["all_targets"] = all(earned.get(key, 0) >= 2 for key in answer_keys)
    return result


def _rank_of(items: list[RankedItem], memory_ids: set[str]) -> int | None:
    for position, item in enumerate(items[:RESULT_DEPTH], start=1):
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


def allowed_sources_for_scope(world: EvalWorld, scope: dict[str, Any]) -> set[str]:
    """Compute allowed Markdown memory_ids for ``scope`` directly from fixture files."""
    primary_source_id = _norm_scope(getattr(world.settings, "primary_source_id", constants.PRIMARY_SOURCE_ID))
    wanted_source = _norm_scope(scope.get("source_id"))
    if wanted_source and wanted_source != primary_source_id:
        return set()
    wanted_status = _norm_scope(scope.get("status") or "active")
    scalars = [(k, _norm_scope(scope.get(k))) for k in ("root_scope", "record_type", "collection", "scope_kind", "scope_id") if _norm_scope(scope.get(k))]
    sets = [(k, _norm_scope(scope.get(k))) for k in ("project", "repository", "ticket") if _norm_scope(scope.get(k))]
    prefix = str(scope.get("path_prefix") or "").replace("\\", "/").strip("/ ").casefold()
    prefix = prefix.removeprefix(f"{primary_source_id}/")
    return {
        doc.memory_id
        for doc in world.documents.values()
        if not doc.restricted
        and (wanted_status == "all" or doc.scalars["status"] == wanted_status)
        and all(doc.scalars[k] == v for k, v in scalars)
        and all(v in doc.scopes[k] for k, v in sets)
        and (not prefix or doc.path.casefold() in (prefix, f"{prefix}.md") or doc.path.casefold().startswith(f"{prefix}/"))
    }


def scope_leaks_for_case(world: EvalWorld, case: dict[str, Any], items: list[RankedItem]) -> list[str]:
    """Flag every returned item outside the fixture-defined scope or in ``forbidden``."""
    forbidden = set(case.get("forbidden", []))
    scope = case.get("scope") or {}
    allowed = allowed_sources_for_scope(world, scope) if scope else None
    wanted_status = _norm_scope(scope.get("status") or "active")
    leaked: set[str] = set()
    for item in items[:RESULT_DEPTH]:
        if item.memory_id in forbidden:
            leaked.add(item.memory_id)
        elif allowed is None:
            continue
        elif item.key.startswith("art:"):
            leaked.add(",".join(item.artifact_ids) or item.memory_id or item.key)
        elif item.memory_id not in allowed:
            leaked.add(item.memory_id)
        elif wanted_status == "active" and _normalize(item.heading) in world.documents[item.memory_id].superseded_slices:
            leaked.add(f"{item.memory_id}#{item.heading}")
    return sorted(leaked)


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
        result.update(grade_ranking(case, items, world))
    leaks = scope_leaks_for_case(world, case, items)
    if leaks or case.get("scope") or case.get("forbidden"):
        result["scope_leaks"] = leaks
    superseded = set(case.get("superseded", []))
    if superseded:
        answer_rank = result.get("answer_rank")
        old_rank = _rank_of(items, superseded)
        result["active_first"] = bool(
            answer_rank is not None and (old_rank is None or answer_rank < old_rank)
        )
    return result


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
) -> dict[str, Any]:
    """Run production recall and the BM25 baseline over one corpus."""
    from .service import MemoryService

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
        with fixed_ranking_clock():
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
                    query_started = time.perf_counter()
                    response = service.recall(case["query"], limit=RESULT_DEPTH, **scope)
                    latency = (time.perf_counter() - query_started) * 1000
                    state = response._execution_state
                    if state.execution == "failed" or "reranker_unavailable" in state.reason_codes:
                        # An empty or a first-stage result would pass the leak check.
                        raise RuntimeError(
                            f"Recall did not run as requested for case {case['id']}: "
                            f"{state.execution} {state.reason_codes}"
                        )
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
                            **_system_case(world, case, prod_items),
                            "latency_ms": round(latency, 3),
                        },
                        "bm25": _system_case(world, case, bm25_items),
                    }
                    rows.append(row)
            finally:
                baseline.close()
            # Briefings write nothing with write=False, so they run after recall.
            surfaces = {"briefing": briefing_leaks(world, cases)}
        corpus = dict(world.corpus)
        corpus["bm25_documents"] = baseline.chunks
        corpus["index_documents"] = sync.index.documents if sync.index else 0
        corpus["index_chunks"] = sync.index.chunks if sync.index else 0

    systems = summarize_systems(rows)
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
    lines = [
        f"Retrieval evaluation ({report['mode']}, provider={report['embedding_provider']}, "
        f"reranker={report.get('reranker', 'none')}, "
        f"{len(report['cases'])} cases, {report['elapsed_seconds']} s){release_note}",
        "",
        f"{'system':<11}{'split':<9}{'MRR@10':>8}{'R@1':>8}{'R@5':>8}{'nDCG@10':>9}"
        f"{'all-tgt':>9}{'leaks':>7}"
        f"{'p50 ms':>9}{'p95 ms':>9}",
    ]
    for system in ("production", "bm25"):
        for split in (*SPLITS, "all"):
            values = report["systems"][system][split]
            lines.append(
                f"{system:<11}{split:<9}{_fmt(values['mrr_at_10']):>8}"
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
    parser.add_argument("--cases", type=Path, help="Private mode: graded cases file.")
    parser.add_argument("--vault", type=Path, help="Private mode: Markdown vault directory.")
    parser.add_argument("--artifact-db", type=Path, help="Private mode: artifact SQLite database. The command reads a copy.")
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
        if not args.quick:
            gate["failures"].append(
                f"shipping: release gate requires {SHIPPING_PROVIDER} with {SHIPPING_RERANKER} "
                "(use --quick for a non-release hashed check)"
            )
            gate["passed"] = False
        gate["warnings"].append("not a release result: run model2vec with gte for the release gate")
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
