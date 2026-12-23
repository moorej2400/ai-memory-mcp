"""Zero-sync sidecar feedback and epistemic validation ledger.

Stores online agent/user feedback in `.ai-memory/state/feedback.sqlite3` (WAL)
and append-only `feedback.jsonl` so feedback takes effect immediately without
mutating Markdown or triggering `memory_sync`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .artifacts.schema import ClosingSQLiteConnection
from .audit import file_lock
from .config import Settings
from .frontmatter import plain_lines, split_frontmatter
from .recall_masking import reject_masked_references
from .text import iter_fence_lines

FeedbackOutcome = Literal[
    "used",
    "validated",
    "contradicted",
    "pin",
    "unpin",
]

VALID_OUTCOMES = frozenset(
    {"used", "validated", "contradicted", "pin", "unpin"}
)
_SELF_CITATION_RE = re.compile(
    r"memory://|\[\[[^\]]+\]\]|(?<![A-Za-z0-9_./:-])\bmem-[a-z0-9][a-z0-9_-]*(?![A-Za-z0-9_./:-])",
    re.IGNORECASE,
)
ROLLING_DEDUP_SECONDS = 86400.0
CONTRADICTION_REASON = "contradicted by external evidence"


@dataclass(frozen=True, slots=True)
class FeedbackRollup:
    target_id: str
    slice_id: str
    status: str  # unconfirmed | confirmed | contradicted
    validated_episodes: int
    used_episodes: int
    contradicted_count: int
    pinned: bool
    superseded_by: str | None
    last_content_hash: str | None
    last_contradicted_hash: str | None
    last_updated: str
    # Text hash -> [status, validated episodes], in the order of the last mark.
    hash_states: dict[str, list[Any]] | None = None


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
                reason TEXT,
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
                hash_states TEXT,
                PRIMARY KEY (target_id, slice_id)
            );
            """
        )
        columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(feedback_events)").fetchall()
        }
        if "reason" not in columns:
            conn.execute("ALTER TABLE feedback_events ADD COLUMN reason TEXT")
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(feedback_rollups)")}
        if "hash_states" not in columns:
            conn.execute("ALTER TABLE feedback_rollups ADD COLUMN hash_states TEXT")
        conn.commit()
        if _stale_rollups(conn):
            conn.execute("BEGIN IMMEDIATE")
            # Read again: another process can write a row before this transaction starts.
            for row in _stale_rollups(conn):
                _recompute_rollup(conn, *row)
            conn.commit()
    return path


def _stale_rollups(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """Return the rows without states. A process of an earlier release does not write them."""
    return [
        (row["target_id"], row["slice_id"], row["last_updated"])
        for row in conn.execute(
            "SELECT * FROM feedback_rollups r WHERE EXISTS (SELECT 1 FROM feedback_events e "
            "WHERE e.target_id = r.target_id AND e.slice_id = r.slice_id)"
        )
        if _saved_hash_states(row["hash_states"], row["last_updated"]) is None
    ]


def _saved_hash_states(saved: Any, last_updated: str) -> dict[str, list[Any]] | None:
    """Return the states of a rollup row, or None for old or damaged states."""
    try:
        value = json.loads(saved or "{}")
        if value["at"] != last_updated:
            return None
        return {key: [str(status), int(count)] for key, (status, count) in value["states"].items()}
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


EVIDENCE_REQUIRED_OUTCOMES = frozenset({"validated", "contradicted"})


def _validate_evidence(
    outcome: str,
    evidence: str | None,
    actor: str,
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


def _hash_kind(value: str) -> int:
    """Rank a stored hash: 0 no hash, 1 a file or section digest, 2 a note body hash."""
    return 2 if value.startswith(BODY_HASH_PREFIX) else 1 if value else 0


def _state_for_text(states: dict[str, list[Any]], content_hash: str) -> list[Any]:
    """Return `[status, validated episodes]` of one text.

    Earlier releases stored marks without a hash, or with a file digest. Such a
    mark applies only while no mark with the current kind of hash exists.
    """
    kind = _hash_kind(content_hash)
    if content_hash not in states and all(_hash_kind(key) < kind for key in states):
        return next(reversed(states.values()), ["unconfirmed", 0])
    return states.get(content_hash, ["unconfirmed", 0])


def _recompute_rollup(
    conn: sqlite3.Connection,
    target_id: str,
    slice_id: str,
    now_iso: str,
    *,
    current_hash: str | None = None,
) -> FeedbackRollup:
    rows = conn.execute(
        """
        SELECT outcome, session_id, episode_key, content_hash, timestamp
        FROM feedback_events
        WHERE target_id = ? AND slice_id = ?
        ORDER BY event_id ASC
        """,
        (target_id, slice_id),
    ).fetchall()

    states: dict[str, list[Any]] = {}
    validated: dict[str, _EpisodeCounter] = {}
    used_counter = _EpisodeCounter()
    contradicted_count = 0
    pinned = False
    last_content_hash: str | None = None
    last_contradicted_hash: str | None = None
    for row in rows:
        outcome = str(row["outcome"])
        content_hash = str(row["content_hash"] or "")
        last_content_hash = content_hash or last_content_hash
        key = last_content_hash or ""
        state = states.pop(key, None)
        if state is None:
            state = ["unconfirmed", 0]
            if _state_for_text(states, key)[0] == "contradicted":
                # The first hash of a newer kind cannot prove an edit, so it
                # takes over the older contradiction.
                state[0] = "contradicted"
                last_contradicted_hash = key
        states[key] = state
        if outcome == "used":
            used_counter.add(row["session_id"], row["timestamp"])
        elif outcome == "validated":
            counter = validated.setdefault(key, _EpisodeCounter())
            counter.add(row["session_id"], row["timestamp"])
            state[:] = ["confirmed", counter.count]
        elif outcome == "contradicted":
            contradicted_count += 1
            last_contradicted_hash = key or None
            state[0] = "contradicted"
        else:
            pinned = outcome == "pin"
    used_episodes = used_counter.count
    active_hash = current_hash or last_content_hash or ""
    status, validated_episodes = _state_for_text(states, active_hash)

    conn.execute(
        """
        INSERT INTO feedback_rollups (
            target_id, slice_id, status, validated_episodes, used_episodes,
            contradicted_count, pinned, superseded_by, last_content_hash,
            last_contradicted_hash, last_updated, hash_states
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(target_id, slice_id) DO UPDATE SET
            status = excluded.status,
            validated_episodes = excluded.validated_episodes,
            used_episodes = excluded.used_episodes,
            contradicted_count = excluded.contradicted_count,
            pinned = excluded.pinned,
            superseded_by = excluded.superseded_by,
            last_content_hash = excluded.last_content_hash,
            last_contradicted_hash = excluded.last_contradicted_hash,
            last_updated = excluded.last_updated,
            hash_states = excluded.hash_states
        """,
        (
            target_id,
            slice_id,
            status,
            validated_episodes,
            used_episodes,
            contradicted_count,
            1 if pinned else 0,
            None,
            last_content_hash,
            last_contradicted_hash,
            now_iso,
            json.dumps({"at": now_iso, "states": states}),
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
        superseded_by=None,
        last_content_hash=last_content_hash,
        last_contradicted_hash=last_contradicted_hash,
        last_updated=now_iso,
        hash_states=states,
    )


BODY_HASH_PREFIX = "body-sha256:"


def note_body_hash(body: str) -> str:
    """Hash a note body without frontmatter and insignificant whitespace.

    A changed `updated` date or a whitespace-only edit keeps this hash. Only a
    change to the note text clears a document-level contradiction.
    """
    if "updated=" in body:
        from .slices import undated_comment

        lines = iter_fence_lines(plain_lines(body))
        body = "\n".join(line if fenced else undated_comment(line) for line, fenced in lines)
    normalized = " ".join(body.split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"{BODY_HASH_PREFIX}{digest}"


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
        for path in _eligible_markdown(source.root, hidden_paths=settings.hidden_paths):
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


def _identity_matches_document(
    document: Any,
    wanted_id: str,
    paths: set[str],
    relative: str,
    source_id: str,
) -> bool:
    if document.memory_id == wanted_id:
        return True
    return (
        relative.casefold() in paths
        or f"{source_id}/{relative}".casefold() in paths
    )


def _find_note_via_index(settings: Settings, identity: str) -> Any | None:
    """Resolve a single note file from the SQLite index and parse it from disk."""
    from .capture import safe_memory_path
    from .config import is_path_hidden
    from .text import parse_document

    wanted_id = identity.strip()
    if not wanted_id:
        return None
    conn = _open_current_index(settings)
    if conn is None:
        return None

    candidates = _path_candidates(wanted_id)
    paths = {candidate.casefold() for candidate in candidates}
    source_map = {source.source_id: source for source in settings.memory_sources}
    prefixed_candidates: list[str] = []
    for candidate in candidates:
        norm_candidate = candidate.replace("\\", "/")
        prefixed_candidates.append(norm_candidate)
        for source_id in source_map:
            prefix = f"{source_id}/"
            if not norm_candidate.startswith(prefix):
                prefixed_candidates.append(f"{prefix}{norm_candidate}")

    row = None
    try:
        with conn:
            row = conn.execute(
                "SELECT source_id, path FROM documents WHERE memory_id = ?",
                (wanted_id,),
            ).fetchone()
            if row is None and prefixed_candidates:
                unique_paths = list(dict.fromkeys(prefixed_candidates))
                placeholders = ", ".join("?" for _ in unique_paths)
                row = conn.execute(
                    f"SELECT source_id, path FROM documents "
                    f"WHERE path COLLATE NOCASE IN ({placeholders}) LIMIT 1",
                    unique_paths,
                ).fetchone()
    except sqlite3.Error:
        return None

    if row is None:
        return None
    source_id = str(row[0])
    indexed_path = str(row[1])
    source = source_map.get(source_id)
    if source is None or not source.root.is_dir():
        return None
    try:
        disk_path = safe_memory_path(
            source.root,
            indexed_path,
            primary_source_id=source_id,
        )
    except ValueError:
        return None
    if settings.hidden_paths:
        raw_rel = indexed_path.replace("\\", "/")
        prefix = f"{source_id}/"
        if raw_rel.startswith(prefix):
            raw_rel = raw_rel[len(prefix) :]
        if is_path_hidden(source.root / raw_rel, settings.hidden_paths) or is_path_hidden(
            disk_path, settings.hidden_paths
        ):
            return None
    if not disk_path.is_file():
        return None
    try:
        document = parse_document(disk_path, source.root.resolve(), source_id)
        relative = disk_path.relative_to(source.root.resolve()).as_posix()
    except (OSError, UnicodeError, ValueError):
        return None
    if _identity_matches_document(document, wanted_id, paths, relative, source_id):
        return document
    return None


def _resolve_note_document(settings: Settings, identity: str) -> Any | None:
    """Resolve a note using index-first single-file disk read, with full scan fallback."""
    document = _find_note_via_index(settings, identity)
    if document is not None:
        return document
    return _find_note_on_disk(settings, identity)


def _feedback_sections(document: Any) -> list[Any]:
    from .slices import parse_note_parts

    return parse_note_parts(
        document.memory_id, document.title, document.body, default_status=document.status
    )


def _canonicalize_slice_id_with_document(
    target_id: str,
    slice_id: str | None,
    document: Any | None,
) -> str:
    clean_slice = (slice_id or "").strip()
    if not clean_slice:
        return ""
    norm_target = target_id.strip()
    if document is not None:
        from .slices import _find_matching_slice

        matched = _find_matching_slice(_feedback_sections(document), clean_slice)
        if matched is not None:
            return matched.slice_id
    if clean_slice.startswith("#"):
        return f"{norm_target}{clean_slice}"
    if "#" not in clean_slice:
        return f"{norm_target}#{clean_slice}"
    return clean_slice


def canonicalize_slice_id(
    settings: Settings,
    target_id: str,
    slice_id: str | None,
) -> str:
    """Normalize a slice identifier to the canonical key used across feedback and briefings."""
    clean_slice = (slice_id or "").strip()
    if not clean_slice:
        return ""
    norm_target = target_id.strip()
    document = _resolve_note_document(settings, norm_target)
    return _canonicalize_slice_id_with_document(norm_target, clean_slice, document)


def current_content_hash(document: Any, slice_id: str | None = None) -> str | None:
    """Return the hash of the current text of a note or of one of its parts."""
    from .slices import _find_matching_slice

    if not (slice_id or "").strip():
        return note_body_hash(document.body)
    matched = _find_matching_slice(_feedback_sections(document), slice_id)
    return matched.slice_sha256 if matched is not None else None


def _lookup_current_content_hash_with_document(
    settings: Settings,
    target_id: str,
    slice_id: str | None = None,
    *,
    document: Any | None = None,
) -> str | None:
    if document is not None:
        return current_content_hash(document, slice_id)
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
    return None


def _lookup_current_content_hash(
    settings: Settings,
    target_id: str,
    slice_id: str | None = None,
) -> str | None:
    """Look up a note's or slice's current hash for edit auto-clear.

    Resolves the note path from the SQLite index first and parses that single
    file from disk so pre-sync feedback hashes the latest Markdown bytes,
    falling back to a disk scan or SQLite body only if needed.
    """
    document = _resolve_note_document(settings, target_id)
    return _lookup_current_content_hash_with_document(
        settings, target_id, slice_id=slice_id, document=document
    )


def record_feedback(
    settings: Settings,
    *,
    target_id: str,
    outcome: str,
    slice_id: str | None = None,
    content_hash: str | None = None,
    evidence: str | None = None,
    reason: str | None = None,
    session_id: str | None = None,
    actor: str = "agent",
    now: datetime | None = None,
) -> FeedbackRollup:
    """Record one feedback event immediately (no memory_sync required)."""
    reject_masked_references(target_id, slice_id)
    normalized_outcome = outcome.strip().casefold()
    alias_map = {"confirmed": "validated", "helpful": "used", "stale": "contradicted"}
    normalized_outcome = alias_map.get(normalized_outcome, normalized_outcome)
    if normalized_outcome not in VALID_OUTCOMES:
        raise ValueError(
            f"Unsupported outcome '{outcome}'. Expected one of {sorted(VALID_OUTCOMES)}."
        )
    cleaned_evidence = _validate_evidence(
        normalized_outcome,
        evidence,
        actor,
    )
    cleaned_reason = (reason or "").strip() or None

    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = ts.isoformat()
    utc_day = ts.strftime("%Y-%m-%d")
    norm_target = target_id.strip()
    resolved_doc = _resolve_note_document(settings, norm_target)
    # A given hash can name an old text of a section that does not exist now. Then a full
    # section ID stays as it is, because its heading can belong to another section today.
    keep_id = content_hash is not None and "#" in (slice_id or "")
    norm_slice = _canonicalize_slice_id_with_document(
        norm_target, slice_id, None if keep_id else resolved_doc
    )
    current_hash = (
        _lookup_current_content_hash_with_document(
            settings, norm_target, slice_id=norm_slice, document=resolved_doc
        )
        if resolved_doc is not None or content_hash is None
        else None
    )
    if content_hash is None:
        content_hash = current_hash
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
                    content_hash, outcome, evidence, reason, superseded_by, actor,
                    episode_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    cleaned_reason,
                    None,
                    actor,
                    episode_key,
                ),
            )
            rollup = _recompute_rollup(
                conn,
                norm_target,
                norm_slice,
                now_iso,
                current_hash=current_hash if current_hash is not None else content_hash,
            )
            conn.commit()
        journal = feedback_jsonl_path(settings)
        entry = {
            "timestamp": now_iso,
            "target_id": norm_target,
            "slice_id": norm_slice,
            "content_hash": content_hash,
            "outcome": normalized_outcome,
            "evidence": cleaned_evidence,
            "reason": cleaned_reason,
            "actor": actor,
            "episode_key": episode_key,
        }
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
    return rollup


def load_feedback_rollups(
    settings: Settings, *, errors: list[str] | None = None
) -> dict[tuple[str, str], FeedbackRollup]:
    """Load all feedback rollups in one read. A read error goes to ``errors``."""
    path = feedback_db_path(settings)
    if not path.exists():
        return {}

    def read() -> tuple[dict[tuple[str, str], FeedbackRollup], bool]:
        rollups: dict[tuple[str, str], FeedbackRollup] = {}
        complete = True
        with _connect_feedback(path, read_only=True) as conn:
            # An earlier release has no `hash_states`. A later one can add a column.
            table = conn.execute("PRAGMA table_info(feedback_rollups)")
            names = [row["name"] for row in table if row["name"] in FeedbackRollup.__slots__]
            for row in conn.execute(f"SELECT {', '.join(names)} FROM feedback_rollups"):
                values = dict(zip(names, row))
                states = _saved_hash_states(values.get("hash_states"), values["last_updated"])
                complete = complete and states is not None
                values["hash_states"] = states
                values["pinned"] = bool(values["pinned"])
                rollups[values["target_id"], values["slice_id"]] = FeedbackRollup(**values)
        return rollups, complete

    try:
        rollups, complete = read()
        if not complete:
            try:
                # The states of a row are old or damaged. Compute them one time.
                init_feedback_db(settings)
                rollups, _ = read()
            except (OSError, sqlite3.Error):
                pass  # Without write access, the stored status of the row applies.
        return rollups
    except (OSError, sqlite3.Error) as exc:
        if errors is not None:
            errors.append(str(exc))
        return {}


def is_contradiction_active(
    rollup: FeedbackRollup | None,
    current_content_hash: str | None,
) -> bool:
    """Return True when a contradiction rollup is still active for the current content."""
    if rollup is None:
        return False
    if rollup.hash_states is not None and current_content_hash:
        return _state_for_text(rollup.hash_states, current_content_hash)[0] == "contradicted"
    if rollup.status != "contradicted":
        return False
    if (
        current_content_hash
        and rollup.last_contradicted_hash
        and _hash_kind(current_content_hash) == _hash_kind(rollup.last_contradicted_hash)
        and current_content_hash != rollup.last_contradicted_hash
    ):
        return False
    return True


def contradiction_reason(
    rollup: FeedbackRollup | None,
    current_content_hash: str | None,
) -> str | None:
    """Return the contradiction reason label when active, otherwise None."""
    if is_contradiction_active(rollup, current_content_hash):
        return CONTRADICTION_REASON
    return None


def resolve_feedback_rollup(
    rollups: dict[tuple[str, str], FeedbackRollup],
    memory_id: str,
    slice_id: str | None = None,
) -> FeedbackRollup | None:
    """Resolve the most specific feedback rollup for a note or slice."""
    norm_memory = memory_id.strip()
    clean_slice = (slice_id or "").strip()
    if clean_slice:
        candidates: list[str] = [clean_slice]
        if "#" in clean_slice:
            short_slug = clean_slice.split("#", 1)[1].strip()
            if short_slug:
                candidates.extend(
                    (short_slug, f"#{short_slug}", f"{norm_memory}#{short_slug}")
                )
        else:
            candidates.extend((f"#{clean_slice}", f"{norm_memory}#{clean_slice}"))
        seen: set[str] = set()
        for candidate in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            found = rollups.get((norm_memory, candidate))
            if found is not None:
                return found
    return rollups.get((norm_memory, ""))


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


def _parse_version(data: bytes, memory_id: str = "") -> tuple[set[str], str, list[Any]]:
    """Return the digests of a complete note text, its body hash, and its parts."""
    from .slices import parse_note_parts

    text = data.decode("utf-8-sig", errors="replace")
    body = split_frontmatter(text)[1]
    body_hash = note_body_hash(body)
    whole = {hashlib.sha256(data).hexdigest(), hashlib.sha256(text.encode()).hexdigest(), body_hash}
    return whole, body_hash, parse_note_parts(memory_id, "", body)


def text_digests(data: bytes) -> list[str]:
    """Return every digest that can name this note text or one of its sections."""
    whole, _, sections = _parse_version(data)
    names = (*whole, *(section.slice_sha256 for section in sections))
    return sorted({name.removeprefix(BODY_HASH_PREFIX) for name in names})


def resolve_digest_for_feedback(
    settings: Settings,
    *,
    target_id: str,
    slice_id: str | None,
    digest: str,
) -> tuple[str, bool, str | None]:
    """Find the text that a `slice_sha256` or `doc_sha256` names.

    Return `(content_hash to store, is the current text, slice ID in that text)`.
    Raise ValueError when no current or saved text of the note has this digest.
    """
    from .note_store import note_versions, version_bytes
    from .slices import _find_matching_slice

    document = _resolve_note_document(settings, target_id.strip())
    if document is None:
        raise ValueError(f"Memory note {target_id!r} was not found.")
    wanted = digest.strip()
    prefix = wanted.removeprefix(BODY_HASH_PREFIX)[:12]

    def match(data: bytes, current: bool) -> tuple[str, bool, str | None] | None:
        whole, body_hash, sections = _parse_version(data, document.memory_id)
        if not slice_id:
            return (body_hash, current, None) if wanted in whole else None
        section = _find_matching_slice(sections, slice_id)
        if section is None or wanted not in {*whole, section.slice_sha256}:
            # An old text can have the section with a different slice ID.
            old = () if current else sections
            section = next((s for s in old if s.slice_sha256 == wanted), None)
        return (section.slice_sha256, current, section.slice_id) if section else None

    root = next(s.root for s in settings.memory_sources if s.source_id == document.source_id)
    path = root / document.path.removeprefix(f"{document.source_id}/")
    if found := match(path.read_bytes(), True):
        return found
    for version in note_versions(root.resolve(), document.memory_id):
        # The log keeps the short digests, so most versions need no file read.
        known = version["digests"]
        if (known is None or prefix in known) and (slice_id or not version["legacy"]):
            if found := match(version_bytes(version), False):
                return found
    raise ValueError(
        f"Unknown digest {wanted!r} for {document.memory_id!r}"
        + (f" slice {slice_id!r}" if slice_id else "")
        + ". Nothing was stored. Call memory_read or memory_recall to get a valid digest."
        + ("" if slice_id else " For the digest of a section, also give its slice_id.")
    )
