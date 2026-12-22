"""Run derived-generation retention on demand.

Automatic sync runs the same retention plan after each publication. This module
runs that plan on demand. A dry run is the default. ``apply`` deletes each
candidate permanently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import file_lock
from .config import Settings
from .generation import (
    GenerationValidationError,
    _cleanup_empty_retired_dir,
    plan_generation_retention,
    retired_generations_dir,
)


class PruneAborted(RuntimeError):
    """The prune command stopped before it changed a file."""


@dataclass(frozen=True, slots=True)
class PruneItem:
    path: Path
    kind: str
    bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "kind": self.kind,
            "bytes": self.bytes,
        }


def _legacy_keep_paths(settings: Settings) -> set[Path]:
    from .artifacts.vector_index import current_artifact_index_path
    from .index import current_index_path

    return {
        path
        for path in (current_index_path(settings), current_artifact_index_path(settings))
        if path is not None
    }


def plan_prune(
    settings: Settings,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Find prune candidates using the retention rule. This function changes no file."""
    try:
        retention = plan_generation_retention(
            settings,
            legacy_keep=_legacy_keep_paths(settings),
            remove_stale_leases=False,
            now=now,
        )
    except GenerationValidationError as exc:
        raise PruneAborted(
            f"A generation check failed. No file was changed. {exc}"
        ) from exc
    except RuntimeError as exc:
        raise PruneAborted(
            f"The current generation is not valid. No file was changed. {exc}"
        ) from exc

    candidates: list[PruneItem] = []
    for path, kind in retention["candidates"]:
        try:
            byte_count = path.stat().st_size
        except FileNotFoundError:
            continue
        candidates.append(PruneItem(path=path, kind=kind, bytes=byte_count))

    protected: list[PruneItem] = []
    for path in sorted(retention["keep"], key=lambda item: str(item)):
        try:
            byte_count = path.stat().st_size
        except FileNotFoundError:
            continue
        protected.append(PruneItem(path=path, kind="protected", bytes=byte_count))

    return {
        "candidates": candidates,
        "protected": protected,
        "total_bytes": sum(item.bytes for item in candidates),
        "unknown_files": retention["unknown_files"],
        "verified_generations": retention["verified_generations"],
    }


def prune_generations(
    settings: Settings,
    *,
    apply: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Report or permanently delete obsolete derived index files."""
    mode = "apply" if apply else "dry-run"
    if not apply:
        plan = plan_prune(settings, now=now)
        return _report(plan, mode=mode, results=[])

    settings.state_dir.mkdir(parents=True, exist_ok=True)
    # Hold the publication lock so that sync cannot publish while this
    # command works. Validation runs outside generation-retention.lock.
    with file_lock(
        settings.state_dir / "generation.lock",
        settings.index_lock_timeout_seconds,
    ):
        plan = plan_prune(settings, now=now)
        results: list[dict[str, Any]] = []
        for item in plan["candidates"]:
            result = item.as_dict()
            try:
                item.path.unlink()
                result["action"] = "deleted"
            except FileNotFoundError:
                result["action"] = "deleted"
            except OSError as exc:
                result["action"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
        _cleanup_empty_retired_dir(retired_generations_dir(settings))
    return _report(plan, mode=mode, results=results)


def _report(plan: dict[str, Any], *, mode: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = results or [item.as_dict() for item in plan["candidates"]]
    return {
        "mode": mode,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "total_bytes": plan["total_bytes"],
        "kept_protected": [item.as_dict() for item in plan["protected"]],
        "unknown_files": plan["unknown_files"],
        "verified_generations": plan["verified_generations"],
        "failed": sum(1 for item in results if item.get("action") == "failed"),
    }
