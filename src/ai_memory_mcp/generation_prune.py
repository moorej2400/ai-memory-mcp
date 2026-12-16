"""Reclaim retired derived generations only when the user asks for it.

Automatic sync never deletes a file. It moves superseded derived files to
``retired-generations``. This module finds retired items that are older than
the retention age, and a legacy index folder inside the vault. A dry run is the
default. ``apply`` moves each candidate to the user trash. Only ``permanent``
deletes a candidate.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import constants, platform_paths
from .audit import file_lock
from .config import Settings
from .generation import (
    RETIREMENT_LEDGER,
    GenerationValidationError,
    _generation_manifests,
    _protected_state_files,
    retired_generations_dir,
)

SECONDS_PER_DAY = 86_400.0
# Files that describe the archive. They are not retired generation data.
_ARCHIVE_METADATA = {RETIREMENT_LEDGER, "segment-bindings.json"}


class PruneAborted(RuntimeError):
    """The prune command stopped before it changed a file."""


@dataclass(frozen=True, slots=True)
class PruneItem:
    path: Path
    kind: str
    bytes: int
    age_days: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "kind": self.kind,
            "bytes": self.bytes,
            "age_days": round(self.age_days, 2),
        }


def _retirement_times(archive: Path) -> dict[str, float]:
    times: dict[str, float] = {}
    try:
        lines = (archive / RETIREMENT_LEDGER).read_text(encoding="utf-8").splitlines()
    except OSError:
        return times
    for line in lines:
        try:
            record = json.loads(line)
            times[str(record["name"])] = float(record["retired_at"])
        except (KeyError, TypeError, ValueError):
            continue
    return times


def _fallback_retired_at(status: os.stat_result) -> float:
    # A rename changes st_ctime on POSIX, so it approximates the retirement
    # time of a file that predates the ledger. Windows st_ctime is creation.
    if os.name == "nt":
        return status.st_mtime
    return max(status.st_mtime, status.st_ctime)


def _tree_bytes_and_newest(root: Path) -> tuple[int, float]:
    status = root.lstat()
    total = 0
    newest = status.st_mtime
    if not stat.S_ISDIR(status.st_mode):
        return status.st_size, newest
    for directory, directories, files in os.walk(root, followlinks=False):
        for name in [*directories, *files]:
            try:
                child = (Path(directory) / name).lstat()
            except FileNotFoundError:
                continue
            newest = max(newest, child.st_mtime)
            if not stat.S_ISDIR(child.st_mode):
                total += child.st_size
    return total, newest


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def legacy_index_dir(settings: Settings) -> Path | None:
    """Return the legacy ``<vault>/.ai-memory/indexes`` folder when it is unused."""
    legacy = settings.memory_root / ".ai-memory" / "indexes"
    if not legacy.is_dir() or legacy.is_symlink():
        return None
    if platform_paths.path_key(legacy) == platform_paths.path_key(settings.state_dir):
        return None
    configured = (
        settings.state_dir,
        settings.artifact_db,
        settings.artifact_objects_dir,
        settings.artifact_backup_dir,
        settings.resolved_log_dir,
        settings.provider_state_dir,
        settings.migration_dir,
    )
    # A configured path inside the folder means that the folder is in use.
    if any(_is_within(path, legacy) or _is_within(legacy, path) for path in configured):
        return None
    return legacy


def _protected_names(settings: Settings) -> set[str]:
    from .artifacts.vector_index import (
        artifact_segment_names,
        current_artifact_index_path,
    )
    from .index import current_index_path

    legacy_keep = {
        path
        for path in (current_index_path(settings), current_artifact_index_path(settings))
        if path is not None
    }
    try:
        keep, summary = _protected_state_files(
            settings,
            legacy_keep=legacy_keep,
            remove_stale_leases=False,
        )
    except GenerationValidationError as exc:
        raise PruneAborted(
            f"A generation check failed. No file was changed. {exc}"
        ) from exc
    except RuntimeError as exc:
        raise PruneAborted(
            f"The current generation is not valid. No file was changed. {exc}"
        ) from exc
    names = {path.name for path in keep}
    if summary["last_good_available"]:
        return names
    # An earlier release could retire the last good generation. Keep the
    # newest retired generation as the rollback point.
    archive = retired_generations_dir(settings)
    try:
        retired = _generation_manifests(archive) if archive.is_dir() else []
    except GenerationValidationError as exc:
        raise PruneAborted(
            f"A retired generation check failed. No file was changed. {exc}"
        ) from exc
    if not retired:
        return names
    _, manifest_path, manifest = retired[0]
    names.add(manifest_path.name)
    for key in ("markdown_snapshot", "artifact_snapshot", "graph_snapshot"):
        value = manifest.get(key)
        if isinstance(value, str) and Path(value).name == value:
            names.add(value)
    artifact = manifest.get("artifact_snapshot")
    if isinstance(artifact, str) and (archive / artifact).is_file():
        try:
            names.update(artifact_segment_names(archive / artifact))
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise PruneAborted(
                "The segment list of the retired rollback generation could not "
                f"be read. No file was changed. {type(exc).__name__}"
            ) from exc
    return names


def plan_prune(
    settings: Settings,
    *,
    min_age_days: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Find prune candidates. This function changes no file."""
    age_limit = constants.GENERATION_RETENTION_DAYS if min_age_days is None else min_age_days
    if age_limit < 0:
        raise PruneAborted("The minimum age must be zero or more days.")
    moment = time.time() if now is None else now
    protected_names = _protected_names(settings)
    archive = retired_generations_dir(settings)
    times = _retirement_times(archive)
    candidates: list[PruneItem] = []
    recent: list[PruneItem] = []
    protected: list[PruneItem] = []
    entries = sorted(archive.iterdir(), key=lambda item: item.name) if archive.is_dir() else []
    for entry in entries:
        if entry.name in _ARCHIVE_METADATA:
            continue
        try:
            byte_count, newest = _tree_bytes_and_newest(entry)
            if entry.is_dir() and not entry.is_symlink():
                retired_at = times.get(entry.name, newest)
            else:
                retired_at = times.get(entry.name, _fallback_retired_at(entry.lstat()))
        except FileNotFoundError:
            continue
        item = PruneItem(
            path=entry,
            kind="retired",
            bytes=byte_count,
            age_days=max(0.0, (moment - retired_at) / SECONDS_PER_DAY),
        )
        if entry.name in protected_names:
            protected.append(item)
        elif item.age_days < age_limit:
            recent.append(item)
        else:
            candidates.append(item)
    legacy = legacy_index_dir(settings)
    if legacy is not None:
        byte_count, newest = _tree_bytes_and_newest(legacy)
        item = PruneItem(
            path=legacy,
            kind="legacy-index-folder",
            bytes=byte_count,
            age_days=max(0.0, (moment - newest) / SECONDS_PER_DAY),
        )
        # A recent change shows that a process can still use the folder.
        (recent if item.age_days < age_limit else candidates).append(item)
    return {
        "min_age_days": age_limit,
        "candidates": candidates,
        "recent": recent,
        "protected": protected,
        "total_bytes": sum(item.bytes for item in candidates),
    }


def _delete_permanently(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def prune_generations(
    settings: Settings,
    *,
    apply: bool = False,
    permanent: bool = False,
    min_age_days: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Report, or reclaim, retired generations and the legacy index folder."""
    mode = "dry-run"
    if apply:
        mode = "permanent" if permanent else "trash"
        if not permanent and platform_paths.trash_directory() is None:
            raise PruneAborted(
                "This platform has no supported Trash location. "
                "Add --permanent to delete the candidates permanently."
            )
    if not apply:
        plan = plan_prune(settings, min_age_days=min_age_days, now=now)
        return _report(plan, mode=mode, results=[])

    settings.state_dir.mkdir(parents=True, exist_ok=True)
    # Hold the publication lock so that sync cannot retire files while this
    # command works. The retention lock guards the lease and plan snapshot.
    with file_lock(
        settings.state_dir / "generation.lock",
        settings.index_lock_timeout_seconds,
    ):
        with file_lock(
            settings.state_dir / "generation-retention.lock",
            settings.index_lock_timeout_seconds,
        ):
            plan = plan_prune(settings, min_age_days=min_age_days, now=now)
        results: list[dict[str, Any]] = []
        for item in plan["candidates"]:
            result = item.as_dict()
            try:
                if permanent:
                    _delete_permanently(item.path)
                    result["action"] = "deleted"
                else:
                    destination = platform_paths.move_to_trash(item.path)
                    result["action"] = "moved-to-trash"
                    result["destination"] = str(destination)
            except OSError as exc:
                result["action"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
    return _report(plan, mode=mode, results=results)


def _report(plan: dict[str, Any], *, mode: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = results or [item.as_dict() for item in plan["candidates"]]
    return {
        "mode": mode,
        "min_age_days": plan["min_age_days"],
        "candidates": candidates,
        "candidate_count": len(candidates),
        "total_bytes": plan["total_bytes"],
        "kept_recent": [item.as_dict() for item in plan["recent"]],
        "kept_protected": [item.as_dict() for item in plan["protected"]],
        "failed": sum(1 for item in results if item.get("action") == "failed"),
    }
