from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any

from .artifacts.schema import ClosingSQLiteConnection
from .audit import file_lock
from .intake import parse_markdown


def safe_memory_path(
    root: Path,
    relative: str,
    *,
    primary_source_id: str = "core",
) -> Path:
    raw = relative.replace("\\", "/")
    prefix = f"{primary_source_id}/"
    if primary_source_id and raw.startswith(prefix):
        raw = raw[len(prefix) :]
    normalized = PurePosixPath(raw)
    if normalized.is_absolute() or not normalized.parts:
        raise ValueError("The memory path must be relative to the writable vault.")
    if any(part in {"", ".", ".."} or part.startswith(".") for part in normalized.parts):
        raise ValueError("The memory path contains a hidden or unsafe segment.")
    if normalized.suffix.casefold() != ".md":
        raise ValueError("The memory path must end with .md.")
    target = root.joinpath(*normalized.parts).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("The memory path escapes the writable vault.")
    return target


PENDING_IDS_FILE = "pending-ids.json"
_PENDING_MAX_AGE_SECONDS = 7 * 24 * 3600
_PENDING_MAX_ENTRIES = 2000


def _same_file(left: Path, right: Path) -> bool:
    """Compare two vault paths. Case-insensitive volumes (APFS, NTFS) count
    `Notes/A.md` and `notes/a.md` as one file, so equal strings are not
    required."""
    if left == right:
        return True
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _canonical_existing_path(root: Path, target: Path) -> Path:
    """Return the on-disk spelling of an existing target below `root`.

    On a case-insensitive volume a caller can name an existing note with a
    different letter case. Keep the stored spelling so the write does not
    rename the note.
    """
    if not target.exists():
        return target
    current = root
    for part in target.relative_to(root).parts:
        exact = current / part
        try:
            names = os.listdir(current)
        except OSError:
            return target
        if part in names:
            current = exact
            continue
        folded = part.casefold()
        match = next((name for name in names if name.casefold() == folded), None)
        if match is None:
            return target
        current = current / match
    return current if _same_file(current, target) else target


def _pending_ids_path(root: Path) -> Path:
    return root / ".ai-memory" / PENDING_IDS_FILE


def _load_pending_ids(root: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_pending_ids_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): value
        for key, value in data.items()
        if isinstance(value, dict) and isinstance(value.get("path"), str)
    }


def _record_pending_id(root: Path, memory_id: str, relative_path: str) -> None:
    """Remember a capture write until the derived index can see it.

    The caller holds the capture lock. Entries are hints only: every reader
    verifies the file frontmatter before it trusts an entry.
    """
    now = time.time()
    pending = {
        key: value
        for key, value in _load_pending_ids(root).items()
        if now - float(value.get("written_at") or 0) < _PENDING_MAX_AGE_SECONDS
    }
    pending[memory_id] = {"path": relative_path, "written_at": now}
    if len(pending) > _PENDING_MAX_ENTRIES:
        newest = sorted(
            pending.items(),
            key=lambda item: float(item[1].get("written_at") or 0),
            reverse=True,
        )[:_PENDING_MAX_ENTRIES]
        pending = dict(newest)
    path = _pending_ids_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".pending", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(pending, stream, sort_keys=True)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _file_memory_id(path: Path) -> str | None:
    try:
        metadata, _, error = parse_markdown(path.read_text(encoding="utf-8-sig"))
    except OSError:
        return None
    if error is not None:
        return None
    value = metadata.get("memory_id")
    return str(value) if value else None


def recent_capture_path(root: Path, memory_id: str) -> Path | None:
    """Return the vault file of a recent capture write for `memory_id`.

    The derived index can lag behind capture writes. This bounded lookup reads
    one small record and verifies the frontmatter of at most one file.
    """
    root = root.resolve()
    entry = _load_pending_ids(root).get(memory_id)
    if entry is None:
        return None
    try:
        candidate = safe_memory_path(root, str(entry["path"]), primary_source_id="")
    except ValueError:
        return None
    if candidate.is_file() and _file_memory_id(candidate) == memory_id:
        return candidate
    return None


def _existing_identity_paths(
    root: Path,
    memory_id: str,
    target: Path,
    *,
    state_dir: Path | None = None,
    primary_source_id: str = "core",
) -> list[tuple[str, bool]]:
    """Return ``(path, is_primary)`` entries for notes already using ``memory_id``."""
    from .config import Settings
    from .index import _eligible_markdown, current_index_path

    resolved_state = state_dir or (root / ".ai-memory" / "indexes")
    index_path: Path | None = None
    if resolved_state.is_dir():
        probe_settings = Settings(
            memory_root=root,
            state_dir=resolved_state,
            graph_path=resolved_state / "graph.json",
            primary_source_id=primary_source_id,
        )
        index_path = current_index_path(probe_settings, any_schema=True)

    if index_path is not None and index_path.is_file():
        collisions: list[tuple[str, bool]] = []
        prefix = f"{primary_source_id}/"
        try:
            with sqlite3.connect(
                index_path.resolve().as_uri() + "?mode=ro",
                uri=True,
                factory=ClosingSQLiteConnection,
            ) as conn:
                rows = conn.execute(
                    "SELECT source_id, path FROM documents WHERE memory_id = ?",
                    (memory_id,),
                ).fetchall()
            for row_source, row_path in rows:
                rel = str(row_path)
                if str(row_source) == primary_source_id:
                    rel_local = rel[len(prefix) :] if rel.startswith(prefix) else rel
                    candidate = (root / rel_local).resolve()
                    if _same_file(candidate, target):
                        continue
                    if not candidate.is_file():
                        continue
                    collisions.append((rel_local, True))
                else:
                    collisions.append((rel, False))
            # The index lags behind capture writes until the next sync. Check
            # the recent-write record so two fast writes cannot share an id.
            recent = recent_capture_path(root, memory_id)
            if recent is not None and not _same_file(recent, target):
                recent_rel = recent.relative_to(root).as_posix()
                if (recent_rel, True) not in collisions:
                    collisions.append((recent_rel, True))
            return collisions
        except sqlite3.DatabaseError:
            pass

    collisions = []
    if not root.is_dir():
        return collisions
    for path in _eligible_markdown(root):
        if _same_file(path.resolve(), target):
            continue
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        metadata, _, error = parse_markdown(raw)
        if error is None and str(metadata.get("memory_id") or "") == memory_id:
            collisions.append((path.relative_to(root).as_posix(), True))
    return collisions


def _validate_collection_path(path: str, metadata: dict[str, Any]) -> None:
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[0] != "Collections" or parts[2] != "Records":
        return
    expected = parts[1]
    if str(metadata.get("collection") or "") != expected:
        raise ValueError(
            f"A record under Collections/{expected}/Records must use "
            f"collection: {expected}."
        )


def _replace_file(source: Path, target: Path) -> None:
    def stamp() -> tuple[int, int] | None:
        try:
            stat = target.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    before = stamp()
    for attempt in range(12):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 11 or stamp() != before:
                raise
            # A sync client can hold the target after close. Retry the same
            # atomic publication so readers never see partial Markdown.
            time.sleep(min(0.05 * (2**attempt), 1.0))


def capture_lock(root: Path, timeout_seconds: float = 30.0):
    """Return the vault capture lock. The lock is not reentrant."""
    return file_lock(root.resolve() / ".ai-memory" / "capture.lock", timeout_seconds)


def upsert_memory(
    root: Path,
    *,
    relative_path: str,
    markdown: str,
    expected_sha256: str | None = None,
    lock_timeout_seconds: float = 30.0,
    state_dir: Path | None = None,
    primary_source_id: str = "core",
) -> dict[str, Any]:
    from .note_store import write_note_locked

    # The lock covers identity discovery, compare-and-swap, and publication.
    # Separate MCP server processes can otherwise pass the same stale digest.
    with capture_lock(root, lock_timeout_seconds):
        result = write_note_locked(
            root,
            relative_path=relative_path,
            new_bytes=markdown.encode("utf-8"),
            expected_sha256=expected_sha256,
            action="upsert",
            state_dir=state_dir,
            primary_source_id=primary_source_id,
        )
    # The tool response has a fixed set of fields.
    return {key: value for key, value in result.items() if not key.startswith("history_")}
