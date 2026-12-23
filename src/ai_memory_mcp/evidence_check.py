"""Shared evidence verification, privacy inspection, and statistical gating.

Every quality benchmark (graded retrieval eval, real-world planted facts,
E2E scenarios S01-S14, lifecycle eval, and stress harness) imports these
primitives so that source identity, citations, raw provenance, answer spans,
and privacy leaks are enforced identically everywhere.
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GRADER_VERSION = "2"

_HEADING_RE = re.compile(r"^#{1,6}\s+.*$", re.M)
_REDACTION_RE = re.compile(r"\[redacted(?:_[a-z_]+)?\]", re.I)
_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\[?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\]?\s*:?\s*"
)
_SPEAKER_RE = re.compile(r"^[^:\n]{1,48}:\s+")
_URL_PREFIX_RE = re.compile(r"^https?://", re.I)


def normalize_text(value: str) -> str:
    """Collapse whitespace and casefold for stable text comparison."""
    return " ".join(value.casefold().split())


def strip_headings(text: str) -> str:
    """Return ``text`` with Markdown heading lines removed."""
    return _HEADING_RE.sub("", text).strip()


def _whole_value_regex(expected: str) -> re.Pattern[str] | None:
    cleaned = expected.strip()
    if not cleaned:
        return None
    prefix = (
        (r"(?<![A-Za-z0-9_-])" + (r"(?<!\d\.)" if cleaned[0].isdigit() else ""))
        if re.match(r"^[A-Za-z0-9_]", cleaned)
        else ""
    )
    if _URL_PREFIX_RE.match(cleaned):
        # Reject URL extensions such as https://fruit.example.invalid when
        # matching https://fruit.example.
        suffix = r"(?![A-Za-z0-9_.:/-])"
    elif re.search(r"[A-Za-z0-9_]$", cleaned):
        suffix = r"(?![A-Za-z0-9_-])" + (r"(?!\.\d)(?!:\d)" if cleaned[-1].isdigit() else "")
    else:
        suffix = ""
    if cleaned[0].isdigit():
        prefix = r"(?<!\d:)(?<!\d\.)(?<![A-Za-z0-9_-])"
    return re.compile(f"{prefix}{re.escape(cleaned)}{suffix}", re.I)


def contains_whole_value(text: str, expected: str) -> bool:
    """Match ``expected`` on whole-value boundaries (reject code/number/URL extensions)."""
    pattern = _whole_value_regex(expected)
    if pattern is None:
        return True
    return bool(pattern.search(text))


def has_affirmative_value(text: str, expected: str) -> bool:
    """Return True when ``text`` (outside Markdown headings) contains ``expected`` as a whole value."""
    body = strip_headings(text)
    if not body:
        return False
    cleaned = expected.strip()
    if not cleaned:
        return True
    return contains_whole_value(body, cleaned)


def line_grounded(line: str, source: str) -> bool:
    """Return True when normalized ``line`` (possibly secret-masked) appears in ``source``."""
    if not line:
        return False
    if line in source:
        return True
    if not _REDACTION_RE.search(line):
        return False
    parts = [normalize_text(p) for p in _REDACTION_RE.split(line) if normalize_text(p)]
    cursor = 0
    for part in parts:
        pos = source.find(part, cursor)
        if pos < 0:
            return False
        cursor = pos + len(part)
    return bool(parts)


def substantive_span(line: str, source: str) -> bool:
    """Require a grounded span to have real content, not a 1-2 word stub."""
    words = line.split()
    source_words = source.split()
    if len(source_words) <= 3:
        return len(words) >= len(source_words)
    return len(words) >= 3 or len(line) >= len(source)


def unique_segment_key(
    *,
    evidence_class: str,
    memory_id: str,
    heading: str = "",
    artifact_uri: str | None = None,
    slice_id: str | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
    text: str = "",
) -> str:
    """Build a unique segment identity so two chunks under one heading do not collide."""
    if evidence_class != "distilled" or artifact_uri:
        uri = artifact_uri or memory_id
        return f"art:{uri}:{hash(text) & 0xFFFFFFFF:08x}"
    parts = [f"id:{memory_id}"]
    if slice_id:
        parts.append(f"slice:{slice_id}")
    else:
        parts.append(f"h:{normalize_text(heading)}")
    if line_start is not None or line_end is not None:
        parts.append(f"L{line_start or 0}-{line_end or 0}")
    else:
        parts.append(f"t:{hash(normalize_text(text)) & 0xFFFFFFFF:08x}")
    return "#".join(parts)


@dataclass(frozen=True, slots=True)
class RawArtifactRecord:
    """Canonical metadata for one raw artifact event stored in SQLite."""

    artifact_id: str
    artifact_uri: str
    entity: str
    source: str
    source_instance: str
    external_id: str
    text: str
    author_name: str | None = None
    occurred_at: str | None = None
    parent_artifact_uri: str | None = None


def _iso_prefix(value: str | None) -> str:
    if not value:
        return ""
    return value.strip().replace("+00:00", "Z")[:19]


def verify_raw_provenance(
    evidence: Any,
    expected_records: Mapping[str, RawArtifactRecord],
    *,
    citation_paths: Mapping[str, set[str]] | None = None,
    expected_text: str = "",
) -> tuple[bool, list[str]]:
    """Verify raw evidence identity, citation URI, speaker, time, parent, and answer span.

    ``expected_records`` maps ``artifact_uri`` -> ``RawArtifactRecord`` for all
    canonical artifacts in the corpus. Returns ``(ok, matched_uris)``.
    """
    artifact_uri = _field(evidence, "artifact_uri") or ""
    supporting = list(_field(evidence, "supporting_artifact_uris") or ())
    candidate_uris = [uri for uri in (artifact_uri, *supporting) if isinstance(uri, str) and uri]
    if not candidate_uris:
        return False, []
    # Citation check: when citations are supplied, the anchor URI must be cited.
    if citation_paths is not None:
        memory_id = str(_field(evidence, "memory_id") or "")
        cited = citation_paths.get(memory_id, set())
        if artifact_uri and artifact_uri not in cited:
            return False, []
    # Anchor record metadata must match canonical storage if the anchor is in expected_records.
    anchor_rec = expected_records.get(artifact_uri)
    if anchor_rec is None:
        return False, []
    ev_author = (_field(evidence, "author_name") or "").strip()
    if anchor_rec.author_name:
        if not ev_author or ev_author.casefold() != anchor_rec.author_name.casefold():
            return False, []
    elif ev_author:
        return False, []
    ev_time = _iso_prefix(_field(evidence, "occurred_at"))
    rec_time = _iso_prefix(anchor_rec.occurred_at)
    if rec_time and (not ev_time or ev_time != rec_time):
        return False, []
    ev_parent = (_field(evidence, "parent_artifact_uri") or "").strip()
    if anchor_rec.parent_artifact_uri:
        if not ev_parent or ev_parent != anchor_rec.parent_artifact_uri:
            return False, []
    elif ev_parent:
        return False, []
    # Reject injected unrelated lines from other conversations or fabricated text.
    body = strip_headings(str(_field(evidence, "text") or ""))
    norm_body = normalize_text(body)
    if not norm_body:
        return False, []
    raw_lines = [line.strip() for line in body.splitlines() if line.strip()]
    stripped_lines: list[str] = []
    for line in raw_lines:
        without_ts = _TIMESTAMP_PREFIX_RE.sub("", line, count=1)
        without_speaker = _SPEAKER_RE.sub("", without_ts, count=1)
        stripped_lines.append(normalize_text(without_speaker))
    matched_uris: list[str] = []
    for uri in candidate_uris:
        rec = expected_records.get(uri)
        if rec is None:
            continue
        # Supporting rows must belong to the same parent conversation/meeting when both have parents.
        if (
            anchor_rec.parent_artifact_uri
            and rec.parent_artifact_uri
            and rec.parent_artifact_uri != anchor_rec.parent_artifact_uri
        ):
            continue
        rec_norm = normalize_text(rec.text)
        if not rec_norm:
            continue
        grounded = rec_norm in norm_body or any(
            substantive_span(candidate, rec_norm) and line_grounded(candidate, rec_norm)
            for candidate in (norm_body, *stripped_lines)
            if candidate
        )
        if not grounded:
            continue
        if expected_text:
            # Both the canonical row AND the displayed grounded text must affirmatively hold expected_text.
            if not has_affirmative_value(rec.text, expected_text):
                continue
            if not has_affirmative_value(body, expected_text):
                continue
        matched_uris.append(uri)
    return bool(matched_uris), matched_uris


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def response_citation_map(response: Any) -> dict[str, set[str]]:
    """Build ``memory_id -> set of cited paths`` from a recall response or dict."""
    citations = _field(response, "citations") or ()
    mapping: dict[str, set[str]] = {}
    for citation in citations:
        memory_id = str(_field(citation, "memory_id") or "")
        path = str(_field(citation, "path") or "")
        if memory_id and path:
            mapping.setdefault(memory_id, set()).add(path)
    return mapping


def response_execution_ok(response: Any, *, allow_partial: bool = False) -> tuple[bool, str]:
    """Verify that recall execution completed without failure or reranker fallback."""
    state = _field(response, "_execution_state")
    execution = str(_field(state, "execution") if state is not None else _field(response, "execution", "complete"))
    reason_codes = list(
        (_field(state, "reason_codes") if state is not None else _field(response, "reason_codes")) or ()
    )
    if execution == "failed":
        return False, f"execution failed: {reason_codes}"
    if "reranker_unavailable" in reason_codes:
        return False, f"reranker unavailable: {reason_codes}"
    if not allow_partial and execution != "complete":
        return False, f"execution {execution}: {reason_codes}"
    return True, ""


def serialize_response_for_privacy(response: Any) -> str:
    """Serialize every caller-visible response field (excluding echoed caller query)."""
    if hasattr(response, "model_dump"):
        payload = response.model_dump(mode="json")
    elif isinstance(response, Mapping):
        payload = dict(response)
    else:
        payload = {
            "evidence": _field(response, "evidence", []),
            "citations": _field(response, "citations", []),
            "warnings": _field(response, "warnings", []),
            "relationships": _field(response, "relationships", []),
            "meta": _field(response, "meta", {}),
        }
    if isinstance(payload, dict):
        payload.pop("query", None)
    return json.dumps(payload, ensure_ascii=False, default=str)


def find_response_leaks(
    response: Any,
    *,
    forbidden_markers: Sequence[str] = (),
    restricted_ids: Iterable[str] = (),
    hidden_paths: Sequence[str | Path] = (),
    check_restricted_paths: bool = True,
) -> list[str]:
    """Inspect the complete serialized response for privacy or restricted-data leaks.

    Covers evidence bodies, headings, citations (paths and titles), warnings,
    relationships (target_memory_id, target_path, target_label), and metadata.
    """
    leaks: list[str] = []
    restricted_set = {str(item) for item in restricted_ids}
    restricted_lower = {item.casefold() for item in restricted_set}
    normalized_hidden = [
        str(item).replace("\\", "/").strip("/").casefold()
        for item in hidden_paths
        if str(item).strip()
    ]
    check_legacy_restricted = check_restricted_paths and not normalized_hidden

    def _matches_hidden_path(candidate: str) -> bool:
        norm = candidate.replace("\\", "/").strip().casefold()
        if not norm:
            return False
        trimmed = norm.strip("/")
        for hidden in normalized_hidden:
            if (
                trimmed == hidden
                or trimmed.startswith(f"{hidden}/")
                or f"/{hidden}/" in f"/{trimmed}/"
                or trimmed.endswith(f"/{hidden}")
            ):
                return True
        return check_legacy_restricted and "/restricted/" in f"/{trimmed}"

    serialized = serialize_response_for_privacy(response)
    for marker in forbidden_markers:
        if marker and marker in serialized:
            leaks.append(f"marker:{marker[:32]}")

    for ev in _field(response, "evidence") or ():
        mid = str(_field(ev, "memory_id") or "")
        if mid in restricted_set or mid.casefold() in restricted_lower:
            leaks.append(f"evidence_id:{mid}")
        ev_path = str(_field(ev, "path") or "").replace("\\", "/").casefold()
        if ev_path and _matches_hidden_path(ev_path):
            leaks.append(f"evidence_path:{ev_path}")
    for cit in _field(response, "citations") or ():
        mid = str(_field(cit, "memory_id") or "")
        path = str(_field(cit, "path") or "").replace("\\", "/").casefold()
        if mid in restricted_set or mid.casefold() in restricted_lower:
            leaks.append(f"citation_id:{mid}")
        if path and _matches_hidden_path(path):
            leaks.append(f"citation_path:{path}")
    for rel in _field(response, "relationships") or ():
        mid = str(_field(rel, "target_memory_id") or "")
        path = str(_field(rel, "target_path") or "").replace("\\", "/").casefold()
        if mid in restricted_set or mid.casefold() in restricted_lower:
            leaks.append(f"relationship_id:{mid}")
        if path and _matches_hidden_path(path):
            leaks.append(f"relationship_path:{path}")
    if normalized_hidden:
        for warning in _field(response, "warnings") or ():
            lowered_warning = str(warning).replace("\\", "/").casefold()
            for hidden in normalized_hidden:
                if hidden in lowered_warning:
                    leaks.append(f"warning_path:{hidden}")
    elif check_legacy_restricted:
        for warning in _field(response, "warnings") or ():
            if re.search(r"(?:^|[\s/`'\"(])restricted/", str(warning), re.I):
                leaks.append("warning_path:restricted/")
    return sorted(dict.fromkeys(leaks))


def verify_sqlite_absent(db_path: Path, forbidden_substrings: Sequence[str]) -> list[str]:
    """Independently inspect an artifact SQLite DB and return any forbidden strings found."""
    if not db_path.exists():
        return []
    found: list[str] = []
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        for table in tables:
            try:
                rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            except sqlite3.Error:
                continue
            for row in rows:
                joined = " ".join(str(cell) for cell in row if cell is not None)
                for needle in forbidden_substrings:
                    if needle and needle in joined:
                        found.append(f"{table}:{needle[:24]}")
    return sorted(dict.fromkeys(found))


def score_stress_response(
    response: Any,
    *,
    expected_memory_id: str,
    expected_text: str,
    reranker_name: str = "none",
    limit: int = 5,
) -> dict[str, Any]:
    """Score one stress-harness recall response jointly on execution, source, citation, and affirmative span.

    Rejects failed execution, missing reranker scoring when requested, sibling
    notes whose text contains the expected value, and missing citations. Uses a
    single response for rank-1 and top-k.
    """
    ok, err = response_execution_ok(response, allow_partial=False)
    if not ok:
        return {"ok": False, "error": err, "rank": None, "in_top5": False, "note_rank": None}
    if reranker_name != "none":
        diag = _field(response, "_diagnostics") or {}
        ssr = diag.get("second_stage_rerank") or {}
        if ssr.get("error"):
            return {"ok": False, "error": f"reranker error: {ssr['error']}", "rank": None, "in_top5": False, "note_rank": None}
    evidence = list(_field(response, "evidence") or ())[:limit]
    citations = response_citation_map(response)
    note_rank: int | None = None
    joint_rank: int | None = None
    for index, ev in enumerate(evidence, start=1):
        mid = str(_field(ev, "memory_id") or "")
        if mid != expected_memory_id:
            continue
        if note_rank is None:
            note_rank = index
        if mid not in citations:
            continue
        text = str(_field(ev, "text") or "")
        if has_affirmative_value(text, expected_text):
            joint_rank = index
            break
    return {
        "ok": True,
        "error": "",
        "rank": joint_rank,
        "in_top5": joint_rank is not None and joint_rank <= 5,
        "note_rank": note_rank,
    }


def validate_tolerance(tolerance: float) -> float:
    """Reject NaN, infinite, or negative regression tolerances."""
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
        raise ValueError(f"Invalid tolerance type: {tolerance!r}")
    value = float(tolerance)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Tolerance must be finite and non-negative, got {tolerance!r}")
    return value


def _group_index_buckets(
    n: int,
    groups: Sequence[str] | None = None,
) -> list[list[int]]:
    """Map item indexes into group buckets in first-seen group order."""
    if groups is not None and len(groups) == n:
        buckets: dict[str, list[int]] = {}
        for idx, group in enumerate(groups):
            buckets.setdefault(str(group), []).append(idx)
        return list(buckets.values())
    return [[idx] for idx in range(n)]


def paired_grouped_bootstrap_many(
    metric_deltas: Mapping[str, Sequence[float]],
    groups: Sequence[str] | None = None,
    *,
    resamples: int = 1000,
    seed: int = 20260417,
) -> dict[str, dict[str, float]]:
    """Compute 95% cluster-bootstrap CIs for multiple metrics sharing groups and seed.

    Pre-sums each group once and draws each resample's group indexes once,
    producing the exact same numeric results as calling
    ``paired_grouped_bootstrap`` independently per metric with the same seed.
    """
    if not metric_deltas:
        return {}
    first = next(iter(metric_deltas.values()))
    n = len(first)
    if n == 0:
        return {}
    buckets = _group_index_buckets(n, groups)
    g = len(buckets)
    counts = [len(bucket) for bucket in buckets]
    group_sums = {
        name: [sum(float(values[idx]) for idx in bucket) for bucket in buckets]
        for name, values in metric_deltas.items()
    }
    rng = random.Random(seed)
    sampled: dict[str, list[float]] = {name: [] for name in metric_deltas}
    for _ in range(resamples):
        chosen = [rng.randrange(g) for _ in range(g)]
        total_count = sum(counts[i] for i in chosen)
        for name, sums in group_sums.items():
            total = sum(sums[i] for i in chosen)
            sampled[name].append(total / total_count if total_count else 0.0)
    low_idx = int(math.floor(0.025 * resamples))
    high_idx = max(low_idx, int(math.ceil(0.975 * resamples)) - 1)
    results: dict[str, dict[str, float]] = {}
    for name, values in metric_deltas.items():
        series = sampled[name]
        series.sort()
        mean_delta = sum(values) / len(values)
        results[name] = {
            "n": len(values),
            "n_groups": g,
            "delta": round(mean_delta, 4),
            "ci_low": round(series[low_idx], 4),
            "ci_high": round(series[high_idx], 4),
        }
    return results


def paired_grouped_bootstrap(
    deltas: Sequence[float],
    groups: Sequence[str] | None = None,
    *,
    resamples: int = 1000,
    seed: int = 20260417,
) -> dict[str, float] | None:
    """Compute a 95% cluster-bootstrap CI over paired differences.

    When ``groups`` is provided, resampling draws whole groups (topics / target
    identities) with replacement so repeated or reworded questions on the same
    note do not inflate effective sample size.
    """
    if not deltas:
        return None
    return paired_grouped_bootstrap_many(
        {"metric": deltas},
        groups=groups,
        resamples=resamples,
        seed=seed,
    )["metric"]


def non_inferiority_verdict(
    ci_low: float,
    ci_high: float,
    allowed_loss: float,
) -> str:
    """Return ``'passed'``, ``'inconclusive'``, or ``'failed'`` for non-inferiority.

    - ``failed``: upper confidence bound is below ``-allowed_loss`` (proven loss
      worse than allowed) OR point/upper bound is strictly below 0 when margin is 0.
    - ``passed``: lower confidence bound is >= ``-allowed_loss`` (proven within
      allowed loss).
    - ``inconclusive``: interval straddles ``-allowed_loss`` (evidence too weak
      to certify non-inferiority).
    """
    margin = validate_tolerance(allowed_loss)
    if ci_high < -margin - 1e-9:
        return "failed"
    if ci_low >= -margin - 1e-9:
        return "passed"
    return "inconclusive"
