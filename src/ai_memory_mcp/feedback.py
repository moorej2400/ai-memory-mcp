"""Zero-sync sidecar feedback and epistemic validation ledger.

Stores online agent/user feedback in `.ai-memory/state/feedback.sqlite3` (WAL)
and append-only `feedback.jsonl` so feedback takes effect immediately without
mutating Markdown or triggering `memory_sync`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .artifacts.schema import ClosingSQLiteConnection
from .audit import file_lock
from .config import Settings
from .constants import (
    FEEDBACK_MAX_POSITIVE_BOOST,
    FEEDBACK_RELEVANCE_GATE_MIN as RELEVANCE_GATE_MIN,
)
from .recall_masking import reject_masked_references

FeedbackOutcome = Literal[
    "used",
    "validated",
    "contradicted",
    "superseded",
    "pin",
    "unpin",
]

VALID_OUTCOMES = frozenset(
    {"used", "validated", "contradicted", "superseded", "pin", "unpin"}
)
_SELF_CITATION_RE = re.compile(
    r"memory://|\bmem-[a-z0-9]|\[\[[^\]]+\]\]",
    re.IGNORECASE,
)
ROLLING_DEDUP_SECONDS = 86400.0
FEEDBACK_SUPERSEDED_PENALTY = -0.15
FEEDBACK_CONTRADICTED_PENALTY = -0.12


@dataclass(frozen=True, slots=True)
class FeedbackRollup:
    target_id: str
    slice_id: str
    status: str  # unconfirmed | confirmed | contradicted | superseded
    validated_episodes: int
    used_episodes: int
    contradicted_count: int
    pinned: bool
    superseded_by: str | None
    last_content_hash: str | None
    last_contradicted_hash: str | None
    last_updated: str


def feedback_db_path(settings: Settings) -> Path:
    return settings.state_dir / "feedback.sqlite3"


def feedback_jsonl_path(settings: Settings) -> Path:
    return settings.state_dir / "feedback.jsonl"


def _connect_feedback(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if read_only:
        conn = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=5.0,
            factory=ClosingSQLiteConnection,
        )
    else:
        conn = sqlite3.connect(
            path,
            timeout=10.0,
            factory=ClosingSQLiteConnection,
        )
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    conn.row_factory = sqlite3.Row
    return conn


def init_feedback_db(settings: Settings) -> Path:
    path = feedback_db_path(settings)
    with _connect_feedback(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS feedback_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                utc_day TEXT NOT NULL,
                session_id TEXT,
                target_id TEXT NOT NULL,
                slice_id TEXT NOT NULL DEFAULT '',
                content_hash TEXT,
                outcome TEXT NOT NULL,
                evidence TEXT,
                superseded_by TEXT,
                actor TEXT NOT NULL DEFAULT 'agent',
                episode_key TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_feedback_target
                ON feedback_events(target_id, slice_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_episode
                ON feedback_events(target_id, slice_id, outcome, episode_key);

            CREATE TABLE IF NOT EXISTS feedback_rollups (
                target_id TEXT NOT NULL,
                slice_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                validated_episodes INTEGER NOT NULL DEFAULT 0,
                used_episodes INTEGER NOT NULL DEFAULT 0,
                contradicted_count INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                superseded_by TEXT,
                last_content_hash TEXT,
                last_contradicted_hash TEXT,
                last_updated TEXT NOT NULL,
                PRIMARY KEY (target_id, slice_id)
            );
            """
        )
        conn.commit()
    return path


EVIDENCE_REQUIRED_OUTCOMES = frozenset({"validated", "contradicted", "superseded"})


def _validate_evidence(
    outcome: str,
    evidence: str | None,
    actor: str,
    *,
    superseded_by: str | None = None,
) -> str | None:
    cleaned = (evidence or "").strip()
    if outcome in EVIDENCE_REQUIRED_OUTCOMES:
        if not cleaned:
            raise ValueError(
                f"Outcome '{outcome}' requires a concrete external evidence reference."
            )
        if _SELF_CITATION_RE.search(cleaned):
            raise ValueError(
                "Circular memory self-citation is rejected; cite external ground truth "
                "(code path, command output, artifact:// URI, or user confirmation)."
            )
        successor = _wikilink_destination(superseded_by or "")
        if successor and _same_reference(cleaned, successor):
            raise ValueError(
                "The superseded_by value is not evidence. Cite external ground truth "
                "that shows the successor replaces this memory."
            )
    if outcome in {"pin", "unpin"} and actor != "user":
        raise ValueError("Only actor='user' may pin or unpin a memory.")
    return cleaned or None


def _parse_event_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _same_reference(evidence: str, successor: str) -> bool:
    """Return True when the evidence text only names the successor note."""

    def forms(value: str) -> set[str]:
        cleaned = _wikilink_destination(value).strip().strip("/").casefold()
        if not cleaned:
            return set()
        result = {cleaned}
        if cleaned.endswith(".md"):
            result.add(cleaned[:-3])
        result.add(cleaned.rsplit("/", 1)[-1])
        if cleaned.endswith(".md"):
            result.add(cleaned[:-3].rsplit("/", 1)[-1])
        return result

    return bool(forms(evidence) & forms(successor))


def count_distinct_episodes(
    events: Any,
) -> int:
    """Count distinct episodes in ordered `(session_id, timestamp)` events.

    An event starts a new episode only when its session id differs from every
    counted session and it is at least ROLLING_DEDUP_SECONDS after the last
    counted event. Feedback rollups and MEMORY.md promotion share this rule.
    """
    counter = _EpisodeCounter()
    for session_id, timestamp in events:
        counter.add(session_id, timestamp)
    return counter.count


class _EpisodeCounter:
    __slots__ = ("count", "sessions", "last_ts")

    def __init__(self) -> None:
        self.count = 0
        self.sessions: set[str] = set()
        self.last_ts: datetime | None = None

    def add(self, session_id: str | None, timestamp: datetime | str | None) -> bool:
        sess = str(session_id or "").strip()
        event_ts = (
            _parse_event_timestamp(timestamp)
            if isinstance(timestamp, str) or timestamp is None
            else timestamp.astimezone(timezone.utc)
        )
        same_session = bool(sess and sess in self.sessions)
        within_window = (
            self.last_ts is not None
            and event_ts is not None
            and abs((event_ts - self.last_ts).total_seconds()) < ROLLING_DEDUP_SECONDS
        )
        if same_session or within_window:
            return False
        self.count += 1
        self.last_ts = event_ts
        if sess:
            self.sessions.add(sess)
        return True


def _hash_kind(value: str | None) -> str:
    return "body" if (value or "").startswith(BODY_HASH_PREFIX) else "raw"


def _recompute_rollup(
    conn: sqlite3.Connection,
    target_id: str,
    slice_id: str,
    now_iso: str,
) -> FeedbackRollup:
    rows = conn.execute(
        """
        SELECT outcome, session_id, episode_key, content_hash, superseded_by, timestamp
        FROM feedback_events
        WHERE target_id = ? AND slice_id = ?
        ORDER BY event_id ASC
        """,
        (target_id, slice_id),
    ).fetchall()

    validated_counter = _EpisodeCounter()
    used_counter = _EpisodeCounter()
    contradicted_count = 0
    contradicted_active = False
    pinned = False
    superseded_by: str | None = None
    last_content_hash: str | None = None
    last_contradicted_hash: str | None = None

    for row in rows:
        outcome = str(row["outcome"])
        ch = str(row["content_hash"]) if row["content_hash"] else None
        if (
            ch
            and contradicted_active
            and last_contradicted_hash
            and _hash_kind(ch) != _hash_kind(last_contradicted_hash)
        ):
            # A pre-v2 contradiction stores a raw file digest. The first
            # normalized body hash after the upgrade cannot prove an edit, so
            # it becomes the new baseline instead of clearing the contradiction.
            last_contradicted_hash = ch
        if ch:
            last_content_hash = ch
        if outcome == "validated":
            validated_counter.add(row["session_id"], row["timestamp"])
            if contradicted_active and ch and ch != last_contradicted_hash:
                contradicted_active = False
        elif outcome == "used":
            used_counter.add(row["session_id"], row["timestamp"])
        elif outcome == "contradicted":
            contradicted_count += 1
            last_contradicted_hash = ch if ch else last_content_hash
            contradicted_active = True
        elif outcome == "superseded" and row["superseded_by"]:
            superseded_by = str(row["superseded_by"])
        elif outcome == "pin":
            pinned = True
        elif outcome == "unpin":
            pinned = False

    validated_episodes = validated_counter.count
    used_episodes = used_counter.count

    if (
        contradicted_active
        and last_content_hash
        and last_contradicted_hash
        and last_content_hash != last_contradicted_hash
    ):
        contradicted_active = False

    if superseded_by:
        status = "superseded"
    elif contradicted_active:
        status = "contradicted"
    elif validated_episodes > 0:
        status = "confirmed"
    else:
        status = "unconfirmed"

    conn.execute(
        """
        INSERT INTO feedback_rollups (
            target_id, slice_id, status, validated_episodes, used_episodes,
            contradicted_count, pinned, superseded_by, last_content_hash,
            last_contradicted_hash, last_updated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(target_id, slice_id) DO UPDATE SET
            status = excluded.status,
            validated_episodes = excluded.validated_episodes,
            used_episodes = excluded.used_episodes,
            contradicted_count = excluded.contradicted_count,
            pinned = excluded.pinned,
            superseded_by = excluded.superseded_by,
            last_content_hash = excluded.last_content_hash,
            last_contradicted_hash = excluded.last_contradicted_hash,
            last_updated = excluded.last_updated
        """,
        (
            target_id,
            slice_id,
            status,
            validated_episodes,
            used_episodes,
            contradicted_count,
            1 if pinned else 0,
            superseded_by,
            last_content_hash,
            last_contradicted_hash,
            now_iso,
        ),
    )
    return FeedbackRollup(
        target_id=target_id,
        slice_id=slice_id,
        status=status,
        validated_episodes=validated_episodes,
        used_episodes=used_episodes,
        contradicted_count=contradicted_count,
        pinned=pinned,
        superseded_by=superseded_by,
        last_content_hash=last_content_hash,
        last_contradicted_hash=last_contradicted_hash,
        last_updated=now_iso,
    )


BODY_HASH_PREFIX = "body-sha256:"


def note_body_hash(body: str) -> str:
    """Hash a note body without frontmatter and insignificant whitespace.

    A frontmatter `updated:` bump or a whitespace-only edit keeps this hash.
    Only a change to the note text clears a document-level contradiction.
    """
    normalized = " ".join(body.split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"{BODY_HASH_PREFIX}{digest}"


def _wikilink_destination(value: str) -> str:
    cleaned = value.strip()
    if cleaned.startswith("[[") and cleaned.endswith("]]"):
        cleaned = cleaned[2:-2]
    return cleaned.split("|", 1)[0].strip().replace("\\", "/")


def _path_candidates(value: str) -> list[str]:
    cleaned = value.strip().strip("/")
    if not cleaned:
        return []
    candidates = [cleaned]
    if not cleaned.casefold().endswith(".md"):
        candidates.append(f"{cleaned}.md")
    return candidates


def _find_note_on_disk(settings: Settings, identity: str) -> Any | None:
    """Find a vault note by memory_id or path when the index does not list it."""
    from .index import _eligible_markdown
    from .text import parse_document

    paths = {candidate.casefold() for candidate in _path_candidates(identity)}
    wanted_id = identity.strip()
    if not wanted_id:
        return None
    for source in settings.memory_sources:
        if not source.root.is_dir():
            continue
        for path in _eligible_markdown(source.root):
            relative = path.relative_to(source.root).as_posix()
            if (
                relative.casefold() in paths
                or f"{source.source_id}/{relative}".casefold() in paths
            ):
                try:
                    return parse_document(path, source.root, source.source_id)
                except (OSError, UnicodeError, ValueError):
                    return None
            try:
                raw = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError):
                continue
            if wanted_id not in raw:
                continue
            try:
                document = parse_document(path, source.root, source.source_id)
            except (OSError, UnicodeError, ValueError):
                continue
            if document.memory_id == wanted_id:
                return document
    return None


def _open_current_index(settings: Settings) -> sqlite3.Connection | None:
    from .index import current_index_path

    index_path = current_index_path(settings)
    if index_path is None:
        return None
    try:
        conn = sqlite3.connect(
            index_path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=2.0,
            factory=ClosingSQLiteConnection,
        )
    except sqlite3.Error:
        return None
    return conn


def _superseding_target_exists(settings: Settings, value: str) -> bool:
    """Return True when the successor is a real note in the index or the vault.

    The successor must match a memory_id or a note path. A title or a file
    stem also counts when exactly one note has it.
    """
    from .index import _normalized_alias

    destination = _wikilink_destination(value)
    note_part = destination.split("#", 1)[0].strip()
    if not note_part:
        return False
    candidates = [
        alias
        for alias in (
            _normalized_alias(candidate) for candidate in _path_candidates(note_part)
        )
        if alias
    ]
    conn = _open_current_index(settings)
    if conn is not None:
        try:
            with conn:
                for alias in candidates:
                    rows = conn.execute(
                        """
                        SELECT DISTINCT memory_id, priority
                        FROM document_identity_aliases
                        WHERE identity = ? COLLATE NOCASE AND priority <= 3
                        """,
                        (alias,),
                    ).fetchall()
                    if any(int(row[1]) <= 1 for row in rows):
                        return True
                    if len({str(row[0]) for row in rows}) == 1 and rows:
                        return True
        except sqlite3.Error:
            pass
    return _find_note_on_disk(settings, note_part) is not None


def _lookup_current_content_hash(
    settings: Settings,
    target_id: str,
    slice_id: str | None = None,
) -> str | None:
    """Look up a note's or slice's current hash for edit auto-clear.

    Document-level feedback uses the normalized body hash. When the index
    does not list the note yet, the hash comes from the note on disk.
    """
    clean_slice = (slice_id or "").strip()
    conn = _open_current_index(settings)
    if conn is not None:
        try:
            with conn:
                if clean_slice:
                    bare = clean_slice.lstrip("#")
                    qualified = (
                        clean_slice
                        if "#" in clean_slice and not clean_slice.startswith("#")
                        else f"{target_id}#{bare}"
                    )
                    row = conn.execute(
                        """
                        SELECT slice_sha256 FROM slices
                        WHERE memory_id = ? AND (slice_id = ? OR slice_id = ?)
                        LIMIT 1
                        """,
                        (target_id, clean_slice, qualified),
                    ).fetchone()
                    return str(row[0]) if row and row[0] else None
                row = conn.execute(
                    "SELECT body FROM documents WHERE memory_id = ?",
                    (target_id,),
                ).fetchone()
                if row is not None:
                    return note_body_hash(str(row[0] or ""))
        except sqlite3.Error:
            pass
    document = _find_note_on_disk(settings, target_id)
    if document is None:
        return None
    if clean_slice:
        from .slices import _find_matching_slice, parse_markdown_slices

        bare = clean_slice.lstrip("#")
        selector = bare if "#" in bare else f"{document.memory_id}#{bare}"
        matched = _find_matching_slice(
            parse_markdown_slices(
                document.memory_id,
                document.title,
                document.body,
                default_status=document.status,
            ),
            selector,
        )
        return matched.slice_sha256 if matched is not None else None
    return note_body_hash(document.body)


def record_feedback(
    settings: Settings,
    *,
    target_id: str,
    outcome: str,
    slice_id: str | None = None,
    content_hash: str | None = None,
    evidence: str | None = None,
    superseded_by: str | None = None,
    session_id: str | None = None,
    actor: str = "agent",
    now: datetime | None = None,
) -> FeedbackRollup:
    """Record one feedback event immediately (no memory_sync required)."""
    reject_masked_references(target_id, slice_id, superseded_by)
    normalized_outcome = outcome.strip().casefold()
    alias_map = {"confirmed": "validated", "helpful": "used", "stale": "contradicted"}
    normalized_outcome = alias_map.get(normalized_outcome, normalized_outcome)
    if normalized_outcome not in VALID_OUTCOMES:
        raise ValueError(
            f"Unsupported outcome '{outcome}'. Expected one of {sorted(VALID_OUTCOMES)}."
        )
    if normalized_outcome == "superseded":
        successor = (superseded_by or "").strip()
        if not successor:
            raise ValueError("Outcome 'superseded' requires superseded_by.")
        successor_note = _wikilink_destination(successor).split("#", 1)[0].strip()
        if successor_note.casefold() == target_id.strip().casefold():
            raise ValueError("A memory cannot be superseded by itself.")
        if not _superseding_target_exists(settings, successor):
            raise ValueError(
                f"Outcome 'superseded' requires an existing successor note. "
                f"The superseded_by value '{successor}' does not match a "
                f"memory_id or note path."
            )
    cleaned_evidence = _validate_evidence(
        normalized_outcome,
        evidence,
        actor,
        superseded_by=superseded_by if normalized_outcome == "superseded" else None,
    )

    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = ts.isoformat()
    utc_day = ts.strftime("%Y-%m-%d")
    norm_target = target_id.strip()
    norm_slice = (slice_id or "").strip()
    if content_hash is None:
        content_hash = _lookup_current_content_hash(
            settings, norm_target, slice_id=norm_slice
        )
    # 24-hour distinct-episode deduplication key
    episode_key = f"{utc_day}:{(session_id or '').strip() or 'default'}"

    db_path = init_feedback_db(settings)
    lock_path = settings.state_dir / "feedback.lock"
    with file_lock(lock_path, timeout_seconds=10.0):
        with _connect_feedback(db_path) as conn:
            conn.execute(
                """
                INSERT INTO feedback_events (
                    timestamp, utc_day, session_id, target_id, slice_id,
                    content_hash, outcome, evidence, superseded_by, actor,
                    episode_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    utc_day,
                    session_id,
                    norm_target,
                    norm_slice,
                    content_hash,
                    normalized_outcome,
                    cleaned_evidence,
                    (superseded_by or "").strip() or None,
                    actor,
                    episode_key,
                ),
            )
            rollup = _recompute_rollup(conn, norm_target, norm_slice, now_iso)
            conn.commit()
        journal = feedback_jsonl_path(settings)
        entry = {
            "timestamp": now_iso,
            "target_id": norm_target,
            "slice_id": norm_slice,
            "content_hash": content_hash,
            "outcome": normalized_outcome,
            "evidence": cleaned_evidence,
            "superseded_by": (superseded_by or "").strip() or None,
            "actor": actor,
            "episode_key": episode_key,
        }
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
    return rollup


def load_feedback_rollups(settings: Settings) -> dict[tuple[str, str], FeedbackRollup]:
    """Load all materialized feedback rollups in a single fast read."""
    path = feedback_db_path(settings)
    if not path.is_file():
        return {}
    try:
        with _connect_feedback(path, read_only=True) as conn:
            rows = conn.execute("SELECT * FROM feedback_rollups").fetchall()
    except sqlite3.Error:
        return {}
    result: dict[tuple[str, str], FeedbackRollup] = {}
    for row in rows:
        rollup = FeedbackRollup(
            target_id=str(row["target_id"]),
            slice_id=str(row["slice_id"]),
            status=str(row["status"]),
            validated_episodes=int(row["validated_episodes"]),
            used_episodes=int(row["used_episodes"]),
            contradicted_count=int(row["contradicted_count"]),
            pinned=bool(row["pinned"]),
            superseded_by=row["superseded_by"],
            last_content_hash=row["last_content_hash"],
            last_contradicted_hash=row["last_contradicted_hash"],
            last_updated=str(row["last_updated"]),
        )
        result[(rollup.target_id, rollup.slice_id)] = rollup
    return result


def compute_feedback_adjustment(
    rollup: FeedbackRollup | None,
    *,
    relevance_score: float,
    current_content_hash: str | None = None,
    enabled: bool = False,
) -> tuple[float, list[str]]:
    """Compute a bounded, relevance-gated ranking adjustment with edit auto-clear.

    The adjustment is 0.0 unless the caller passes enabled=True. Retrieval
    passes Settings.feedback_ranking_enabled, which is off by default.

    Safety rules:
    1. Passive recall has 0.0 weight (not stored here).
    2. Relevance gate: positive boosts require relevance_score >= RELEVANCE_GATE_MIN (0.45).
    3. Bounded cap: max positive boost <= 0.05 (below exact ID/phrase bonuses).
    4. Edit auto-clear: if current_content_hash != last_contradicted_hash,
       prior contradiction penalties automatically clear.
    """
    if not enabled or rollup is None:
        return 0.0, []

    reasons: list[str] = []
    # Rule 4: Edit auto-clear for stale/contradicted penalties
    contradicted_active = rollup.status == "contradicted"
    if (
        contradicted_active
        and current_content_hash
        and rollup.last_contradicted_hash
        and current_content_hash != rollup.last_contradicted_hash
    ):
        contradicted_active = False

    if rollup.status == "superseded" and rollup.superseded_by:
        reasons.append(f"superseded by {rollup.superseded_by}")
        return FEEDBACK_SUPERSEDED_PENALTY, reasons

    if contradicted_active:
        reasons.append("contradicted by external evidence")
        return FEEDBACK_CONTRADICTED_PENALTY, reasons

    # Rule 3: Relevance gate for positive boosts
    if relevance_score < RELEVANCE_GATE_MIN:
        return 0.0, reasons
    gate = min(1.0, (relevance_score - RELEVANCE_GATE_MIN) / 0.30)

    effective_mass = float(rollup.validated_episodes) + min(
        1.5, 0.35 * float(rollup.used_episodes)
    )
    boost = 0.035 * min(1.0, math.log1p(effective_mass) / math.log(6.0))
    if rollup.pinned:
        boost += 0.015
        reasons.append("pinned")
    if rollup.validated_episodes > 0:
        reasons.append(f"validated ({rollup.validated_episodes} episodes)")
    return round(gate * min(FEEDBACK_MAX_POSITIVE_BOOST, boost), 6), reasons


def offline_exposure_counts_from_audit(
    settings: Settings,
    known_memory_ids: list[str],
) -> dict[str, int]:
    """Hash-join retrieval.jsonl identity_sha256 for offline pruning telemetry ONLY."""
    log_path = settings.resolved_log_dir / "retrieval.jsonl"
    counts = {mem_id: 0 for mem_id in known_memory_ids}
    if not log_path.is_file() or not known_memory_ids:
        return counts
    by_hash = {
        hashlib.sha256(mem_id.encode("utf-8")).hexdigest(): mem_id
        for mem_id in known_memory_ids
    }
    try:
        with log_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                evidence = event.get("response", {}).get("evidence", [])
                if not isinstance(evidence, list):
                    continue
                for item in evidence:
                    if not isinstance(item, dict):
                        continue
                    digest = item.get("identity_sha256")
                    if isinstance(digest, str) and digest in by_hash:
                        counts[by_hash[digest]] += 1
    except OSError:
        pass
    return counts
