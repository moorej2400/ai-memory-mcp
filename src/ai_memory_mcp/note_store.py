"""The one write step for vault notes, and the version history of each note.

Every tool change of a note goes through `write_note_locked` or `archive_note`:
the exact old bytes are saved and synced in `.history/` before the note changes.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .capture import (
    _canonical_existing_path,
    _existing_identity_paths,
    _record_pending_id,
    _replace_file,
    _validate_collection_path,
    safe_memory_path,
)
from .frontmatter import plain_lines, split_frontmatter
from .intake import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    parse_markdown,
    validate_existing_markdown,
    validate_new_markdown,
)

BOM = b"\xef\xbb\xbf"
HISTORY_DIR_NAME = ".history"
HISTORY_LOG_NAME = "history.jsonl"
# <UTC time>-<first 12 characters of the sha256 of the bytes>.md
_VERSION_FILE_RE = re.compile(r"(\d{8}T\d{12}Z)-([0-9a-f]{12})\.md")
# One entry of the `.history/<id>.md` files that earlier releases wrote.
_LEGACY_ENTRY_RE = re.compile(
    r"^## (?P<time>\S+) (?P<action>\S+) (?P<section>.+)\n(?P<fields>(?:\n|- .*\n)*)"
    r"(?P<fence>~{4,})markdown\n(?P<text>[\s\S]*?)\n(?P=fence)$",
    re.MULTILINE,
)
_NO_CHECK: Any = object()
_NOT_A_SUMMARY_RE = re.compile(r"\s*(?:updated:|%% slice:|$)")


def note_digest(data: bytes) -> str:
    """Return the `doc_sha256` of a note: the digest of its bytes without a BOM."""
    return hashlib.sha256(data.removeprefix(BOM)).hexdigest()


def _safe_name(memory_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", memory_id).strip(".-") or "memory"


def note_history_folder_name(memory_id: str) -> str:
    """Return a folder name that no other memory ID gets."""
    suffix = hashlib.sha256(memory_id.encode("utf-8")).hexdigest()[:12]
    return f"{_safe_name(memory_id)[:80]}--{suffix}"


def note_history_dir(root: Path, memory_id: str) -> Path:
    return root.resolve() / HISTORY_DIR_NAME / note_history_folder_name(memory_id)


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # Windows cannot open a directory.
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(target: Path, data: bytes, before: bytes | None = _NO_CHECK) -> None:
    """Replace `target` with `data`.

    With `before`, refuse when the file no longer has these bytes (None: no
    file). An editor does not take the capture lock, so this comparison is the
    last action before the replace.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".pending", dir=target.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if before is not _NO_CHECK:
            _require_unchanged(target, before)
        _replace_file(temporary, target)
        _fsync_dir(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _require_unchanged(target: Path, before: bytes | None) -> None:
    if before is None:
        changed = os.path.lexists(target)  # Also true for a link without a target.
    else:
        changed = not target.exists() or target.read_bytes() != before
    if changed:
        raise ValueError(
            f"The note {target.name} changed during this update. Nothing was written. "
            "Read the note again with memory_read, then decide whether to write."
        )


def _summary(old: bytes, new: bytes) -> str:
    """Return the first new line, or else the first removed line, without dates."""

    def body_first(data: bytes) -> list[str]:
        header, body = split_frontmatter(data.decode("utf-8-sig", errors="replace"))
        return [*plain_lines(body), *plain_lines(header or "")]

    old_lines, new_lines = body_first(old), body_first(new)
    for lines, other in ((new_lines, set(old_lines)), (old_lines, set(new_lines))):
        for line in lines:
            if line not in other and not _NOT_A_SUMMARY_RE.match(line):
                return line.strip()[:120]
    return ""


def _append_log(folder: Path, record: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / HISTORY_LOG_NAME).open("ab+") as stream:
        if stream.seek(0, os.SEEK_END):
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":  # A crash cut the last line.
                stream.write(b"\n")
        stream.write(json.dumps(record, sort_keys=True).encode("utf-8") + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_dir(folder)
    _fsync_dir(folder.parent)


def _save_history_snapshot(root: Path, memory_id: str, old: bytes) -> Path:
    """Save the old bytes of a note as a version file, and sync it to the disk."""
    folder = note_history_dir(root, memory_id)
    folder.mkdir(parents=True, exist_ok=True)
    newest = max(filter(_VERSION_FILE_RE.fullmatch, os.listdir(folder)), default="")
    snapshot = folder / newest
    # The same text is not stored two times in a row.
    if not newest or snapshot.read_bytes() != old:
        digest = hashlib.sha256(old).hexdigest()
        snapshot = folder / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{digest[:12]}.md"
        atomic_write_bytes(snapshot, old)
    for directory in (folder, folder.parent, folder.parent.parent):
        _fsync_dir(directory)
    return snapshot


def _log_change(
    snapshot: Path, old: bytes, new: bytes, *, new_folder: Path, old_id: str, **fields: Any
) -> None:
    """Add the details of a published change to its version file.

    The version files are the authority, so a missing record hides no version
    and a full disk does not fail a write that is already published.
    """
    from .feedback import text_digests

    try:
        _append_log(
            snapshot.parent,
            {
                "file": snapshot.name,
                "time": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S.%fZ}",
                "before_sha256": hashlib.sha256(old).hexdigest(),
                "after_sha256": hashlib.sha256(new).hexdigest(),
                "summary": _summary(old, new),
                "digests": [value[:12] for value in text_digests(old)],
                **fields,
            },
        )
        if new_folder != snapshot.parent:
            _append_log(new_folder, {"previous_id": old_id})
    except OSError:
        pass


def note_versions(root: Path, memory_id: str) -> list[dict[str, Any]]:
    """Return the saved old versions of one note, newest first.

    `source` holds the version file, or the text of an entry from an earlier
    release. Read it with `version_bytes`.
    """
    versions: list[dict[str, Any]] = []
    owners = [memory_id]
    for index, owner in enumerate(owners):  # Grows when the note had an earlier ID.
        folder = note_history_dir(root, owner)
        log: dict[str, dict[str, Any]] = {}
        try:
            lines = (folder / HISTORY_LOG_NAME).read_bytes().split(b"\n")
        except OSError:
            lines = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            log[str(record.get("file"))] = record
            previous = record.get("previous_id")
            if isinstance(previous, str) and previous not in owners:
                owners.append(previous)
        for name in os.listdir(folder) if folder.is_dir() else ():
            if match := _VERSION_FILE_RE.fullmatch(name):
                t = match[1]
                record = log.get(name, {})
                versions.append(
                    {
                        "version": name.removesuffix(".md"),
                        "time": f"{t[:4]}-{t[4:6]}-{t[6:11]}:{t[11:13]}:{t[13:15]}.{t[15:]}",
                        "action": record.get("action") or "unknown",
                        "section": record.get("section_id"),
                        "summary": record.get("summary") or "",
                        "before_sha256": record.get("before_sha256"),
                        "after_sha256": record.get("after_sha256"),
                        "path": record.get("path"),
                        "legacy": False,
                        "digests": record.get("digests"),
                        "source": folder / name,
                    }
                )
        versions.extend(_legacy_versions(root, owner, f"legacy-{index}-" if index else "legacy-"))
    return sorted(versions, key=lambda item: (item["time"], item["version"]), reverse=True)


def _legacy_versions(root: Path, memory_id: str, prefix: str) -> list[dict[str, Any]]:
    """Read the entries of `.history/<id>.md`. Each one holds the text of one section."""
    name = _safe_name(memory_id)
    try:
        text = (root / HISTORY_DIR_NAME / f"{name}.md").read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    versions = []
    for number, match in enumerate(_LEGACY_ENTRY_RE.finditer(text), start=1):
        owner = match["section"].rpartition("#")[0] or match["section"]
        if owner != memory_id and _safe_name(owner) == name:
            continue  # IDs such as `a b` and `a-b` had one file. This is the other note.
        fields = dict(re.findall(r"^- (\w+): (.*)$", match["fields"], re.MULTILINE))
        versions.append(
            {
                "version": f"{prefix}{number}",
                "time": match["time"],
                "action": match["action"],
                "section": match["section"],
                "summary": next(filter(None, map(str.strip, plain_lines(match["text"]))), "")[:120],
                "before_sha256": fields.get("old_sha256"),
                "after_sha256": fields.get("new_sha256"),
                "path": fields.get("note"),
                "legacy": True,
                "digests": None,
                "source": match["text"],
            }
        )
    return versions


def version_bytes(version: dict[str, Any]) -> bytes:
    source = version["source"]
    return source.encode("utf-8") if isinstance(source, str) else source.read_bytes()


def find_version(versions: list[dict[str, Any]], version: str) -> dict[str, Any]:
    for item in versions:
        if item["version"] == version.strip():
            return item
    raise FileNotFoundError(
        f"History version {version!r} was not found for this note. "
        "Call memory_read with history=true to get the version IDs."
    )


def note_id_of(data: bytes, relative_path: str, primary_source_id: str) -> str:
    """Return the memory ID that the reader gives to a note with these bytes."""
    metadata, _, _ = parse_markdown(data.decode("utf-8-sig", errors="replace"))
    path_id = f"path:{primary_source_id}/{relative_path}".casefold()
    return str(metadata.get("memory_id") or path_id)


def _require_free_id(
    root: Path, memory_id: str, target: Path, state_dir: Path | None, primary_source_id: str
) -> None:
    collisions = _existing_identity_paths(
        root, memory_id, target, state_dir=state_dir, primary_source_id=primary_source_id
    )
    if not collisions:
        return
    primary_path = next((path for path, is_primary in collisions if is_primary), None)
    if primary_path:
        raise ValueError(
            f"The memory_id {memory_id!r} already exists at {primary_path}. "
            "Write to that note with memory_upsert, or use a different topic or memory_id."
        )
    raise ValueError(
        f"The memory_id {memory_id!r} already exists in another source. "
        "Use a different topic or memory_id."
    )


def write_note_locked(
    root: Path,
    *,
    relative_path: str,
    new_bytes: bytes,
    action: str,
    expected_sha256: str | None = None,
    section_id: str | None = None,
    state_dir: Path | None = None,
    primary_source_id: str = "core",
    validate: bool = True,
) -> dict[str, Any]:
    """Create or change one note. The caller holds `capture_lock(root)`.

    `expected_sha256` is the `note_digest` of the text that the caller read. The
    order is: read, compare, validate, save the old bytes, publish, log. A
    failure before the publish leaves the note as it was.
    """
    root = root.resolve()
    target = _canonical_existing_path(
        root, safe_memory_path(root, relative_path, primary_source_id=primary_source_id)
    )
    path = target.relative_to(root).as_posix()
    old = target.read_bytes() if target.is_file() else None
    old_digest = note_digest(old) if old is not None else None
    changed = note_digest(new_bytes) != old_digest
    if old is None and expected_sha256 is not None:
        raise ValueError("The memory record does not exist for the expected_sha256 value.")
    if old is not None and changed and expected_sha256 != old_digest:
        problem = (
            "The existing memory record changed before this update."
            if expected_sha256
            else "expected_sha256 is required to update an existing record."
        )
        raise ValueError(
            f"{problem} Nothing was written. Read the note with memory_read first, "
            f"then decide whether to write. The current doc_sha256 is {old_digest}."
        )

    memory_id = note_id_of(new_bytes, path, primary_source_id)
    if validate:
        new_text = new_bytes.decode("utf-8-sig")
        if old is None:
            metadata = validate_new_markdown(new_text, path=path)
        else:
            metadata = validate_existing_markdown(
                new_text, path=path, existing_raw=old.decode("utf-8-sig")
            )
        if old is None or metadata.get("schema_version") == CURRENT_MEMORY_SCHEMA_VERSION:
            _validate_collection_path(path, metadata)
        _require_free_id(root, memory_id, target, state_dir, primary_source_id)

    result: dict[str, Any] = {
        "path": path,
        "memory_id": memory_id,
        "sha256": note_digest(new_bytes),
        "created": old is None,
        "changed": changed,
        "indexed": False,
    }
    if not changed:
        return result
    if old is None:
        atomic_write_bytes(target, new_bytes, None)
    else:
        old_id = note_id_of(old, path, primary_source_id)
        snapshot = _save_history_snapshot(root, old_id, old)
        atomic_write_bytes(target, new_bytes, old)
        _log_change(
            snapshot,
            old,
            new_bytes,
            new_folder=note_history_dir(root, memory_id),
            old_id=old_id,
            action=action,
            section_id=section_id,
            path=path,
        )
        result["history_version"] = snapshot.stem
        result["history_path"] = snapshot.relative_to(root).as_posix()
    if validate:
        try:
            _record_pending_id(root, memory_id, path)
        except OSError:
            # The note is already published. A missing hint only weakens the
            # pre-sync duplicate check, so it must not fail the write.
            pass
    return result


def move_file(source: Path, destination: Path, data: bytes) -> None:
    """Move a file that has the bytes `data`. The caller holds `capture_lock`.

    On a different volume a rename is not possible. The function then copies,
    syncs, and verifies the file before it removes the original.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():  # A crash can leave a complete copy.
        _require_unchanged(destination, data)
    _require_unchanged(source, data)
    try:
        _replace_file(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        atomic_write_bytes(destination, data)
        _require_unchanged(destination, data)
        _require_unchanged(source, data)
        source.unlink()
    _fsync_dir(destination.parent)
    _fsync_dir(source.parent)


def archive_note(
    root: Path,
    relative_path: str,
    destination: Path,
    data: bytes,
    *,
    action: str,
    primary_source_id: str = "core",
) -> None:
    """Save the text `data` of a note in the history and move the note out of its place."""
    root = root.resolve()
    source = safe_memory_path(root, relative_path, primary_source_id=primary_source_id)
    memory_id = note_id_of(data, relative_path, primary_source_id)
    snapshot = _save_history_snapshot(root, memory_id, data)
    move_file(source, destination, data)
    _log_change(
        snapshot,
        data,
        b"",
        new_folder=snapshot.parent,
        old_id=memory_id,
        action=action,
        path=relative_path,
    )
