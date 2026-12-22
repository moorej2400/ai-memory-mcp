from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from .artifacts.schema import ClosingSQLiteConnection, connect_artifact_db
from .audit import append_event, file_lock
from . import constants, platform_paths
from .config import Settings

GENERATION_SCHEMA = "ai-memory/generation@1"
GENERATION_POINTER_SCHEMA = "ai-memory/generation-pointer@1"
_PROCESS_LEASE_LOCK = threading.RLock()
_PROCESS_LEASES: dict[str, tuple[Path, int]] = {}
POINTER_REPLACE_RETRY_SECONDS = 2.0
POINTER_REPLACE_RETRY_INTERVAL_SECONDS = 0.05
RETIRED_GENERATIONS_DIR = "retired-generations"
RETIREMENT_LEDGER = "retirement-ledger.jsonl"
SECONDS_PER_DAY = 86_400.0
# Window rules: (min_age_days, max_age_days, pick).
# Each bounded window keeps its oldest valid copy so it hands a copy to the
# next window; the unbounded >=30 day window keeps the newest valid copy.
RETENTION_WINDOWS: tuple[tuple[float, float, str], ...] = (
    (0.0, 1.0, "oldest"),
    (1.0, 7.0, "oldest"),
    (7.0, 30.0, "oldest"),
    (30.0, float("inf"), "newest"),
)
# Strict patterns for derived files that this product creates.
_DERIVED_STATE_FILE_RE = re.compile(
    r"^(?:"
    r"(?:generation|graph)-\d{8}T\d{12}Z-\d+(?:\.retired-\d+)?\.json"
    r"|(?:index|artifact-index|artifact-segment)-\d{8}T\d{12}Z-\d+(?:\.retired-\d+)?\.sqlite(?:-wal|-shm|-journal)?"
    r"|artifact-segment-compact-\d+(?:\.retired-\d+)?\.sqlite(?:-wal|-shm|-journal)?"
    r")$"
)
_KNOWN_STATE_NON_DERIVED_FILES = {
    "current-generation.json",
    "generation-health.json",
    "current-index.json",
    "current-artifact-index.json",
    "artifact-compaction.json",
    "artifact-compaction-health.json",
    "markdown-freshness.json",
    "segment-bindings.json",
    "sync-jobs.jsonl",
    "feedback.sqlite3",
    "feedback.sqlite3-wal",
    "feedback.sqlite3-shm",
    "feedback.sqlite3-journal",
    "feedback.jsonl",
    "dream-transcript-watermarks.json",
    "dream-runs",
    "model-host",
    "leases",
    "retired-generation-leases",
}
_KNOWN_RETIRED_METADATA_FILES = {
    RETIREMENT_LEDGER,
    "retirement-ledger.json",
    "segment-bindings.json",
}
# These SQLite messages describe a busy or unreadable file, not bad content.
_TRANSIENT_SQLITE_MESSAGES = (
    "locked",
    "busy",
    "unable to open",
    "disk i/o",
    "readonly",
)


class GenerationValidationError(RuntimeError):
    """A generation could not be checked. Its validity is unknown."""


@dataclass(frozen=True, slots=True)
class RetentionCandidate:
    """One valid generation eligible for retention selection."""

    generation_id: str
    published_at: float
    manifest_path: Path | None = None


def select_retained_generations(
    candidates: Sequence[RetentionCandidate],
    now: float,
    *,
    latest_count: int = constants.GENERATION_RETENTION_COUNT,
) -> list[RetentionCandidate]:
    """Select which valid generations to keep under the tiered retention rule.

    Keeps the newest ``latest_count`` valid generations (default 2), plus:
    - the oldest valid generation in ``[0, 1)`` days,
    - the oldest valid generation in ``[1, 7)`` days,
    - the oldest valid generation in ``[7, 30)`` days,
    - the newest valid generation in ``[30, inf)`` days.

    A future-dated generation (``published_at > now``) cannot push a real
    generation (``published_at <= now``) out of the latest slots.
    """
    if not candidates:
        return []
    real = sorted(
        (item for item in candidates if item.published_at <= now),
        key=lambda item: (item.published_at, item.generation_id),
        reverse=True,
    )
    future = sorted(
        (item for item in candidates if item.published_at > now),
        key=lambda item: (item.published_at, item.generation_id),
        reverse=True,
    )
    ordered = [*real, *future]
    selected: dict[tuple[str, Path | None], RetentionCandidate] = {}

    def _key(item: RetentionCandidate) -> tuple[str, Path | None]:
        return (item.generation_id, item.manifest_path)

    for item in ordered[: max(0, latest_count)]:
        selected[_key(item)] = item
    for low_days, high_days, pick in RETENTION_WINDOWS:
        in_window = [
            item
            for item in ordered
            if low_days <= max(0.0, (now - item.published_at) / SECONDS_PER_DAY) < high_days
        ]
        if not in_window:
            continue
        if pick == "oldest":
            chosen = min(in_window, key=lambda item: (item.published_at, item.generation_id))
        else:
            chosen = max(in_window, key=lambda item: (item.published_at, item.generation_id))
        selected[_key(chosen)] = chosen
    return sorted(
        selected.values(),
        key=lambda item: (item.published_at, item.generation_id),
        reverse=True,
    )


def _manifest_published_timestamp(manifest: dict[str, Any], path: Path) -> float:
    raw = manifest.get("published_at")
    if isinstance(raw, str) and raw:
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _is_known_non_derived_state_entry(entry: Path) -> bool:
    name = entry.name
    return (
        name in _KNOWN_STATE_NON_DERIVED_FILES
        or name == RETIRED_GENERATIONS_DIR
        or name.endswith((".lock", ".tmp"))
        or name.startswith(".generation-lease-")
        or (name.startswith(".generation-") and name.endswith(".partial"))
        or (name.startswith("sync-job-") and name.endswith(".json"))
        or (name.startswith("markdown-freshness-") and name.endswith(".json"))
    )


def _directory_storage_bytes(root: Path) -> int:
    total = 0
    try:
        for path in root.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
    except FileNotFoundError:
        pass
    return total


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_json_checked(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, but raise a read error that does not prove damage.

    A missing file or invalid content returns None. Any other OSError (for
    example a transient PermissionError from a lock) propagates, so that a
    validation caller can tell "unreadable now" from "confirmed invalid".
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        return None
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _child_in_directory(directory: Path, name: object) -> Path | None:
    if not isinstance(name, str) or not name or Path(name).name != name:
        return None
    candidate = directory / name
    if candidate.is_symlink():
        return None
    try:
        if candidate.resolve().parent != directory.resolve():
            return None
    except OSError:
        return None
    return candidate


def _state_child(settings: Settings, name: object) -> Path | None:
    return _child_in_directory(settings.state_dir, name)


def load_current_generation(settings: Settings) -> dict[str, Any] | None:
    pointer = _read_json(settings.generation_pointer_path)
    if not pointer or pointer.get("schema") != GENERATION_POINTER_SCHEMA:
        return None
    manifest_path = _state_child(settings, pointer.get("manifest"))
    if manifest_path is None or not manifest_path.is_file():
        return None
    manifest = _read_json(manifest_path)
    if not manifest or manifest.get("schema") != GENERATION_SCHEMA:
        return None
    if manifest.get("generation_id") != pointer.get("generation_id"):
        return None
    return {**manifest, "manifest_path": str(manifest_path)}


def generation_component_path(
    settings: Settings,
    component: str,
) -> Path | None:
    generation = load_current_generation(settings)
    if generation is None:
        return None
    candidate = _state_child(settings, generation.get(component))
    return candidate if candidate is not None and candidate.is_file() else None


def manifest_component_path(
    settings: Settings,
    generation: dict[str, Any],
    component: str,
) -> Path | None:
    """Resolve one component from an already pinned generation manifest."""
    candidate = _state_child(settings, generation.get(component))
    return candidate if candidate is not None and candidate.is_file() else None


def current_graph_path(settings: Settings) -> Path:
    return generation_component_path(settings, "graph_snapshot") or settings.graph_path


GRAPH_LAYER = "graph"
# Generations published before the Graphify removal name the graph layer
# `graphify`. Their manifests are immutable, so readers accept both names.
LEGACY_GRAPH_LAYER = "graphify"


def graph_layer(layers: object) -> dict[str, Any] | None:
    """Return the graph metrics from a manifest or health `layers` object."""
    if not isinstance(layers, dict):
        return None
    for name in (GRAPH_LAYER, LEGACY_GRAPH_LAYER):
        value = layers.get(name)
        if isinstance(value, dict):
            return value
    return None


def generation_health(settings: Settings) -> dict[str, Any]:
    return _read_json(settings.generation_health_path) or {}


def _publish_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(
        f".{path.name}.partial-{os.getpid()}-{time.time_ns()}"
    )
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if os.name != "nt":
            temporary.chmod(0o600)
        deadline = time.monotonic() + POINTER_REPLACE_RETRY_SECONDS
        while True:
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # OneDrive and Windows scanners can briefly lock a JSON pointer.
                # Retrying the atomic replace preserves the validated generation.
                if time.monotonic() >= deadline:
                    raise
                time.sleep(POINTER_REPLACE_RETRY_INTERVAL_SECONDS)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _publish_json_no_overwrite(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(
        f".{path.name}.partial-{os.getpid()}-{time.time_ns()}"
    )
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != "nt":
            temporary.chmod(0o600)
        _publish_file_no_overwrite(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _pid_is_running(pid: int) -> bool:
    # Never call os.kill(pid, 0) here. On Windows it terminates the process.
    return platform_paths.pid_is_running(pid)


def _active_generation_leases(
    settings: Settings,
    *,
    remove_stale: bool = True,
) -> set[str]:
    active: set[str] = set()
    now = time.time()
    for path in settings.state_dir.glob(".generation-lease-*.json"):
        payload = _read_json(path)
        generation_id = payload.get("generation_id") if payload else None
        pid = payload.get("pid") if payload else None
        try:
            age_seconds = max(0.0, now - path.stat().st_mtime)
        except OSError:
            continue
        live_process = isinstance(pid, int) and _pid_is_running(pid)
        within_ttl = age_seconds <= constants.GENERATION_LEASE_TTL_SECONDS
        lease_valid = (
            (live_process and within_ttl) if isinstance(pid, int) else within_ttl
        )
        if isinstance(generation_id, str) and generation_id and lease_valid:
            active.add(generation_id)
            continue
        # A crashed process can leave a lease. A bounded stale lease must not
        # retain derived snapshots forever.
        if not remove_stale:
            continue
        try:
            path.unlink()
        except OSError:
            pass
    return active


@contextmanager
def lease_current_generation(
    settings: Settings,
) -> Iterator[dict[str, Any] | None]:
    """Pin a manifest before retention can retire its derived components."""
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    lease_path: Path | None = None
    leased_generation_id: str | None = None
    generation: dict[str, Any] | None = None
    with _PROCESS_LEASE_LOCK:
        generation = load_current_generation(settings)
        if generation is not None:
            generation_id = str(generation["generation_id"])
            existing = _PROCESS_LEASES.get(generation_id)
            if existing is not None:
                lease_path, count = existing
                _PROCESS_LEASES[generation_id] = (lease_path, count + 1)
                leased_generation_id = generation_id
            else:
                # Only the first in-process reader needs the cross-process lock.
                # Later concurrent recalls share its durable lease file.
                with file_lock(
                    settings.state_dir / "generation-retention.lock",
                    settings.index_lock_timeout_seconds,
                ):
                    generation = load_current_generation(settings)
                    if generation is None:
                        lease_path = None
                    else:
                        generation_id = str(generation["generation_id"])
                        leased_generation_id = generation_id
                        existing = _PROCESS_LEASES.get(generation_id)
                        if existing is not None:
                            lease_path, count = existing
                            _PROCESS_LEASES[generation_id] = (
                                lease_path,
                                count + 1,
                            )
                        else:
                            lease_path = settings.state_dir / (
                                f".generation-lease-{generation_id}-{os.getpid()}-"
                                f"{uuid.uuid4().hex}.json"
                            )
                            with lease_path.open(
                                "x",
                                encoding="utf-8",
                                newline="\n",
                            ) as stream:
                                json.dump(
                                    {
                                        "generation_id": generation_id,
                                        "pid": os.getpid(),
                                        "created_at": _utc_now(),
                                    },
                                    stream,
                                    sort_keys=True,
                                )
                                stream.write("\n")
                                stream.flush()
                            _PROCESS_LEASES[generation_id] = (lease_path, 1)
    try:
        yield generation
    finally:
        if lease_path is not None and leased_generation_id is not None:
            with _PROCESS_LEASE_LOCK:
                existing = _PROCESS_LEASES.get(leased_generation_id)
                if existing is not None and existing[1] > 1:
                    _, count = existing
                    _PROCESS_LEASES[leased_generation_id] = (
                        lease_path,
                        count - 1,
                    )
                elif existing is not None:
                    _PROCESS_LEASES.pop(leased_generation_id, None)
                    try:
                        lease_path.unlink()
                    except FileNotFoundError:
                        pass


def _sqlite_metrics(path: Path, count_sql: str) -> dict[str, Any]:
    with sqlite3.connect(
        f"file:{path.resolve().as_posix()}?mode=ro",
        uri=True,
        factory=ClosingSQLiteConnection,
    ) as connection:
        integrity = str(connection.execute("PRAGMA quick_check").fetchone()[0])
        if integrity != "ok":
            raise RuntimeError(f"Derived SQLite integrity check failed: {path.name}")
        corpus_size = int(connection.execute(count_sql).fetchone()[0])
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "corpus_size": corpus_size,
    }


def _artifact_metrics(
    path: Path,
    search_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Verify an artifact snapshot and its referenced segments."""
    from .artifacts.vector_index import (
        MAX_SEGMENT_FANOUT,
        _manifest_segment_bindings,
        _verify_segment,
    )

    dirs = list(search_dirs) if search_dirs is not None else [path.parent]
    with sqlite3.connect(
        f"file:{path.resolve().as_posix()}?mode=ro",
        uri=True,
        factory=ClosingSQLiteConnection,
    ) as connection:
        has_segments = bool(
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'vector_segments'"
            ).fetchone()
        )
        if not has_segments:
            return _sqlite_metrics(path, "SELECT count(*) FROM bursts")
        names = [
            str(row[0])
            for row in connection.execute(
                "SELECT path FROM vector_segments ORDER BY ordinal"
            )
        ]
        bindings = _manifest_segment_bindings(connection)
    if len(names) > MAX_SEGMENT_FANOUT or any(
        Path(name).name != name or not name.startswith("artifact-segment-")
        for name in names
    ):
        raise ValueError("The vector segment references are not valid.")
    by_name: dict[str, Path] = {}
    for name in names:
        found = _find_in_dirs(dirs, name)
        if found is None:
            raise FileNotFoundError(name)
        by_name[name] = found
    for binding in bindings:
        seg_path = by_name.get(binding.name) or _find_in_dirs(dirs, binding.name)
        if seg_path is None or not _verify_segment(seg_path, binding):
            raise ValueError("The vector segment integrity check failed.")
    # Segment contents were checked when built. Rechecking the entire immutable
    # corpus here would make every delta publication proportional to corpus size.
    metrics = _sqlite_metrics(path, "SELECT value FROM metadata WHERE key = 'bursts'")
    metrics["bytes"] += sum(segment.stat().st_size for segment in by_name.values())
    metrics["segment_fanout"] = len(names)
    return metrics


def _graph_metrics(path: Path, markdown_snapshot: str) -> dict[str, Any]:
    from .memory_graph import GraphSnapshotError, parse_graph_snapshot

    # A transient read error propagates as OSError. Only content that was
    # read and found invalid is a definite defect of the generation.
    payload = _read_json_checked(path)
    if payload is None:
        raise RuntimeError("The generated graph is not valid JSON.")
    try:
        metadata, nodes, links = parse_graph_snapshot(payload)
    except GraphSnapshotError as exc:
        raise RuntimeError(f"The generated graph has an invalid structure: {exc}") from exc
    if metadata.get("index_snapshot") != markdown_snapshot:
        raise RuntimeError("The graph does not identify the Markdown snapshot.")
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
        "corpus_size": len(nodes),
        "edges": len(links),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_counter(settings: Settings) -> int:
    from .artifacts.schema import connect_artifact_db

    with connect_artifact_db(settings.artifact_db, read_only=True) as connection:
        row = connection.execute(
            "SELECT value FROM artifact_metadata WHERE key = 'change_counter'"
        ).fetchone()
    if row is None:
        raise RuntimeError("The artifact database has no change counter.")
    return int(row[0])


def _publish_file_no_overwrite(source: Path, destination: Path) -> None:
    # A unique generation name must never replace a prior recovery point.
    os.link(source, destination)
    source.unlink()


def _record_failure(
    settings: Settings,
    health: dict[str, Any],
    *,
    layer: str,
    started_at: str,
    exc: BaseException,
) -> None:
    failure = {
        "at": _utc_now(),
        "started_at": started_at,
        "layer": layer,
        "error_type": type(exc).__name__,
        "error_sha256": hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
    }
    layers = dict(health.get("layers", {}))
    layer_health = dict(layers.get(layer, {}))
    layer_health["last_failure"] = failure
    layers[layer] = layer_health
    _publish_json(
        settings.generation_health_path,
        {**health, "last_failure": failure, "layers": layers},
    )
    append_event(
        settings,
        "generation",
        "generation_failed",
        failure,
    )


def _transient_validation_error(exc: BaseException) -> bool:
    if isinstance(exc, FileNotFoundError):
        # A missing component is a definite defect of that generation.
        return False
    if isinstance(exc, (OSError, TimeoutError)):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        message = str(exc).casefold()
        return any(marker in message for marker in _TRANSIENT_SQLITE_MESSAGES)
    return False


def _component_search_dirs(
    settings: Settings,
    *,
    manifest_dir: Path | None = None,
) -> list[Path]:
    dirs: list[Path] = []
    for directory in (manifest_dir, settings.state_dir, retired_generations_dir(settings)):
        if directory is not None and directory not in dirs and directory.is_dir() and not directory.is_symlink():
            dirs.append(directory)
    return dirs


def _find_in_dirs(search_dirs: Sequence[Path], name: object) -> Path | None:
    for directory in search_dirs:
        candidate = _child_in_directory(directory, name)
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def _resolve_manifest_component(
    settings: Settings,
    name: object,
    *,
    manifest_dir: Path | None = None,
) -> Path | None:
    """Resolve a component file across manifest_dir, state_dir, and retired-generations."""
    return _find_in_dirs(
        _component_search_dirs(settings, manifest_dir=manifest_dir),
        name,
    )


def _valid_generation_components(
    settings: Settings,
    manifest: dict[str, Any],
    *,
    manifest_dir: Path | None = None,
) -> bool:
    """Return whether every component of one manifest is present and intact.

    A read error does not prove that a generation is damaged. Such an error
    raises GenerationValidationError, so a caller never retires or prunes a
    possibly good rollback generation because of a transient lock.
    """
    markdown = _resolve_manifest_component(
        settings, manifest.get("markdown_snapshot"), manifest_dir=manifest_dir
    )
    artifact = _resolve_manifest_component(
        settings, manifest.get("artifact_snapshot"), manifest_dir=manifest_dir
    )
    graph = _resolve_manifest_component(
        settings, manifest.get("graph_snapshot"), manifest_dir=manifest_dir
    )
    if not markdown or not artifact or not graph:
        return False
    try:
        if not markdown.is_file() or not artifact.is_file() or not graph.is_file():
            return False
        _sqlite_metrics(markdown, "SELECT count(*) FROM chunks")
        search_dirs = _component_search_dirs(
            settings,
            manifest_dir=manifest_dir or artifact.parent,
        )
        _artifact_metrics(artifact, search_dirs)
        graph_metrics = _graph_metrics(graph, markdown.name)
        expected_graph = graph_layer(manifest.get("layers"))
        if not isinstance(expected_graph, dict):
            return False
        with sqlite3.connect(
            f"file:{artifact.resolve().as_posix()}?mode=ro",
            uri=True,
            factory=ClosingSQLiteConnection,
        ) as connection:
            row = connection.execute(
                "SELECT value FROM metadata "
                "WHERE key = 'artifact_change_counter'"
            ).fetchone()
        return bool(
            graph_metrics["path"] == graph.name
            and graph_metrics["bytes"] == int(expected_graph.get("bytes", -1))
            and graph_metrics["corpus_size"]
            == int(expected_graph.get("corpus_size", -1))
            and graph_metrics["edges"] == int(expected_graph.get("edges", -1))
            and graph_metrics["sha256"] == expected_graph.get("sha256")
            and row is not None
            and int(row[0]) == int(manifest["artifact_change_counter"])
        )
    except (
        KeyError,
        OSError,
        RuntimeError,
        TimeoutError,
        sqlite3.DatabaseError,
        ValueError,
    ) as exc:
        if _transient_validation_error(exc):
            raise GenerationValidationError(
                f"Generation {manifest.get('generation_id')} could not be "
                f"validated: {type(exc).__name__}: {exc}"
            ) from exc
        return False


def _generation_manifests(directory: Path) -> list[tuple[str, Path, dict[str, Any]]]:
    """Return the generation manifests in a directory, newest first.

    A manifest that cannot be read now (for example a locked file) raises
    GenerationValidationError. Silently skipping it could hide the last good
    rollback generation from retention and pruning.
    """
    manifests: list[tuple[str, Path, dict[str, Any]]] = []
    for path in directory.glob("generation-*.json"):
        if path.is_symlink() or path.name == "generation-health.json":
            continue
        try:
            payload = _read_json_checked(path)
        except OSError as exc:
            raise GenerationValidationError(
                f"The generation manifest {path.name} could not be read: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if payload and payload.get("schema") == GENERATION_SCHEMA:
            manifests.append((str(payload.get("published_at") or ""), path, payload))
    manifests.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    return manifests


def _latest_redaction_revision(settings: Settings) -> int:
    """Return the highest artifact change_counter containing a redact operation."""
    if not settings.artifact_db.is_file():
        return 0
    try:
        with connect_artifact_db(settings.artifact_db, read_only=True) as connection:
            row = connection.execute(
                "SELECT max(revision) FROM artifact_change_journal "
                "WHERE operation = 'redact'"
            ).fetchone()
            return int(row[0]) if row is not None and row[0] is not None else 0
    except (OSError, sqlite3.DatabaseError, TypeError, ValueError) as exc:
        raise GenerationValidationError(
            f"The artifact redaction revision could not be read: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _select_valid_retained_paths(
    settings: Settings,
    eligible: list[RetentionCandidate],
    manifest_by_path: dict[Path, tuple[str, Path, dict[str, Any]]],
    current_resolved: Path,
    moment: float,
) -> set[Path]:
    """Select retained generations by date first and validate only chosen copies."""
    validated: dict[Path, bool] = {current_resolved: True}
    pool = list(eligible)
    while pool:
        chosen = select_retained_generations(pool, moment, latest_count=settings.generation_retention_count)
        invalid: set[Path] = set()
        for item in chosen:
            path = item.manifest_path
            if path is None or path in validated:
                continue
            _, manifest_path, manifest = manifest_by_path[path]
            validated[path] = _valid_generation_components(settings, manifest, manifest_dir=manifest_path.parent)
            if not validated[path]:
                invalid.add(path)
        if not invalid:
            return {current_resolved, *(item.manifest_path for item in chosen if item.manifest_path is not None)}
        pool = [item for item in pool if item.manifest_path not in invalid]
    return {current_resolved}


def _manifest_component_paths(
    settings: Settings,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> set[Path]:
    paths = {manifest_path.resolve()}
    for key in ("markdown_snapshot", "artifact_snapshot", "graph_snapshot"):
        component = _resolve_manifest_component(settings, manifest.get(key), manifest_dir=manifest_path.parent)
        if component is not None:
            paths.add(component.resolve())
    return paths


def _protected_paths_for_manifests(
    settings: Settings,
    manifests: Sequence[tuple[str, Path, dict[str, Any]]],
) -> set[Path]:
    from .artifacts.vector_index import artifact_segment_names

    keep: set[Path] = set()
    for _, manifest_path, manifest in manifests:
        keep.update(_manifest_component_paths(settings, manifest_path, manifest))
    for component in list(keep):
        if component.name.startswith("artifact-index-"):
            try:
                names = artifact_segment_names(component)
            except (OSError, sqlite3.DatabaseError, ValueError) as exc:
                # Without the segment list, no segment is safe to delete.
                raise GenerationValidationError(
                    f"The segment list of {component.name} could not be read: {type(exc).__name__}"
                ) from exc
            for name in names:
                seg = _resolve_manifest_component(settings, name, manifest_dir=component.parent)
                keep.add((seg or settings.state_dir / name).resolve())
    return keep


def _all_generation_manifests(settings: Settings) -> list[tuple[str, Path, dict[str, Any]]]:
    """Return manifests from state_dir and retired-generations, deduplicated by id."""
    manifests = _generation_manifests(settings.state_dir)
    seen_ids = {str(item[2].get("generation_id")) for item in manifests}
    archive = retired_generations_dir(settings)
    if archive.is_dir() and not archive.is_symlink():
        for item in _generation_manifests(archive):
            gid = str(item[2].get("generation_id"))
            if gid not in seen_ids:
                manifests.append(item)
                seen_ids.add(gid)
    return manifests


def _retention_snapshot(
    settings: Settings,
    *,
    remove_stale_leases: bool,
) -> tuple[dict[str, Any] | None, set[str], dict[str, Any] | None]:
    """Read pointer, active leases, and compaction record under generation-retention.lock."""
    with file_lock(
        settings.state_dir / "generation-retention.lock",
        settings.index_lock_timeout_seconds,
    ):
        return (
            load_current_generation(settings),
            _active_generation_leases(settings, remove_stale=remove_stale_leases),
            _read_json(settings.state_dir / "artifact-compaction.json"),
        )


def _protected_compaction_segment(
    settings: Settings,
    current_manifest: dict[str, Any] | None,
    compacted: dict[str, Any] | None,
) -> Path | None:
    """Protect a compacted segment only if its source_segments belong to current."""
    if not compacted or current_manifest is None:
        return None
    source_segments = compacted.get("source_segments")
    if not isinstance(source_segments, list) or not source_segments:
        return None
    artifact = _resolve_manifest_component(settings, current_manifest.get("artifact_snapshot"), manifest_dir=settings.state_dir)
    if artifact is None:
        return None
    from .artifacts.vector_index import artifact_segment_names

    try:
        current_segments = set(artifact_segment_names(artifact))
    except (OSError, sqlite3.DatabaseError, ValueError):
        return None
    if not all(isinstance(name, str) and name in current_segments for name in source_segments):
        return None
    return _state_child(settings, compacted.get("compacted_segment"))


def _protected_state_files(
    settings: Settings,
    *,
    legacy_keep: set[Path],
    remove_stale_leases: bool = True,
    now: float | None = None,
) -> tuple[set[Path], dict[str, Any]]:
    """Return the state files that retention and pruning must keep."""
    current, leased_ids, compacted = _retention_snapshot(settings, remove_stale_leases=remove_stale_leases)
    if current is None:
        raise RuntimeError("Retention requires a valid current generation.")
    moment = time.time() if now is None else float(now)
    all_manifests = _all_generation_manifests(settings)
    current_id = str(current["generation_id"])
    current_entry = next(
        (item for item in all_manifests if item[1].parent == settings.state_dir and str(item[2].get("generation_id")) == current_id),
        None,
    )
    if current_entry is None or not _valid_generation_components(settings, current_entry[2], manifest_dir=settings.state_dir):
        raise RuntimeError("The active generation failed retention validation.")

    redaction_floor = _latest_redaction_revision(settings)
    current_resolved = current_entry[1].resolve()
    manifest_by_path: dict[Path, tuple[str, Path, dict[str, Any]]] = {current_resolved: current_entry}
    eligible = [RetentionCandidate(current_id, _manifest_published_timestamp(current_entry[2], current_entry[1]), current_resolved)]
    for item in all_manifests:
        if item[1] == current_entry[1]:
            continue
        # Never keep a pre-redaction generation at any age: its immutable
        # artifact segments may still contain redacted text.
        if redaction_floor > 0:
            try:
                item_counter = int(item[2].get("artifact_change_counter"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                item_counter = -1
            if item_counter < redaction_floor:
                continue
        resolved = item[1].resolve()
        manifest_by_path[resolved] = item
        eligible.append(RetentionCandidate(str(item[2].get("generation_id") or item[1].name), _manifest_published_timestamp(item[2], item[1]), resolved))

    retained_paths = _select_valid_retained_paths(settings, eligible, manifest_by_path, current_resolved, moment)
    keep = {path.resolve() for path in legacy_keep if path.is_file() and not path.is_symlink()}
    kept_manifests: list[tuple[str, Path, dict[str, Any]]] = []
    for item in all_manifests:
        if item[1].resolve() in retained_paths or str(item[2].get("generation_id")) in leased_ids:
            kept_manifests.append(item)
    keep.update(_protected_paths_for_manifests(settings, kept_manifests))
    compacted_path = _protected_compaction_segment(settings, current_entry[2], compacted)
    if compacted_path is not None:
        keep.add(compacted_path.resolve())
    return keep, {
        "manifests": all_manifests,
        "retained_manifest_paths": retained_paths,
        "verified_generations": len(retained_paths),
        "last_good_available": len(retained_paths) >= min(settings.generation_retention_count, 2),
    }


def retired_generations_dir(settings: Settings) -> Path:
    return settings.state_dir / RETIRED_GENERATIONS_DIR


def _is_safe_derived_target(path: Path, allowed_parent: Path) -> bool:
    """Verify path is a regular non-symlink file strictly inside allowed_parent."""
    if path.is_symlink():
        return False
    try:
        return path.is_file() and path.resolve().parent == allowed_parent.resolve()
    except OSError:
        return False


def plan_generation_retention(
    settings: Settings,
    *,
    legacy_keep: set[Path],
    remove_stale_leases: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute the retention plan without changing any file.

    Returns the files to delete permanently, protected files, and the count of
    unknown or symlinked entries that retention will leave untouched.
    """
    # List the files first. A compaction that publishes later is not in the list, and
    # one that published earlier has its record in the snapshot below.
    archive = retired_generations_dir(settings)
    listed = {
        root: sorted(root.iterdir(), key=lambda item: item.name)
        for root in (settings.state_dir, archive)
        if root.is_dir() and not root.is_symlink()
    }
    keep, summary = _protected_state_files(
        settings,
        legacy_keep=legacy_keep,
        remove_stale_leases=remove_stale_leases,
        now=now,
    )
    candidates: dict[Path, str] = {}
    unknown_files = 0
    state_root = settings.state_dir

    # Scan state_dir for obsolete derived files and count unknown/symlink entries.
    if state_root.is_dir():
        for entry in listed.get(state_root, ()):
            if entry.is_symlink():
                unknown_files += 1
                continue
            if _DERIVED_STATE_FILE_RE.match(entry.name):
                if _is_safe_derived_target(entry, state_root):
                    if entry.resolve() not in keep:
                        candidates[entry] = "derived"
                else:
                    unknown_files += 1
            elif not _is_known_non_derived_state_entry(entry):
                unknown_files += 1

    # Scan retired-generations/ from older versions through the same rule.
    if archive.is_symlink():
        unknown_files += 1
    elif archive.is_dir():
        for entry in listed.get(archive, ()):
            if entry.is_symlink():
                unknown_files += 1
                continue
            if entry.name in _KNOWN_RETIRED_METADATA_FILES:
                continue
            if _is_safe_derived_target(entry, archive):
                resolved = entry.resolve()
                if _DERIVED_STATE_FILE_RE.match(entry.name):
                    if resolved not in keep:
                        candidates[entry] = "retired"
                elif resolved not in keep:
                    unknown_files += 1
            else:
                unknown_files += 1

    # Delete obsolete manifests first so a crash mid-deletion leaves remaining
    # unreferenced snapshots cleanly removable on the next pass.
    ordered = sorted(
        candidates.items(),
        key=lambda item: (
            0 if item[0].name.startswith("generation-") else 1,
            str(item[0]),
        ),
    )
    return {
        "keep": keep,
        "candidates": ordered,
        "unknown_files": unknown_files,
        "verified_generations": summary["verified_generations"],
        "last_good_available": summary["last_good_available"],
        "retained_manifest_paths": summary["retained_manifest_paths"],
    }


def _cleanup_empty_retired_dir(archive: Path) -> None:
    """Remove retirement metadata and retired-generations dir when no retired files remain."""
    if not archive.is_dir() or archive.is_symlink():
        return
    try:
        entries = list(archive.iterdir())
    except OSError:
        return
    if any(entry.name not in _KNOWN_RETIRED_METADATA_FILES for entry in entries):
        return
    for entry in entries:
        if not entry.is_symlink() and entry.is_file():
            try:
                entry.unlink()
            except OSError:
                return
    try:
        archive.rmdir()
    except OSError:
        pass


def _directory_file_totals(directory: Path) -> tuple[int, int]:
    files = 0
    total = 0
    if not directory.is_dir() or directory.is_symlink():
        return files, total
    for item in directory.iterdir():
        try:
            if (
                not item.is_symlink()
                and item.is_file()
                and item.name not in _KNOWN_RETIRED_METADATA_FILES
            ):
                files += 1
                total += item.stat().st_size
        except FileNotFoundError:
            continue
    return files, total


def _deferred_retention_record(
    archive: Path,
    reason: str,
    *,
    removal_errors: int = 0,
    unknown_files: int = 0,
    verified_generations: int = 0,
    last_good_available: bool = False,
) -> dict[str, Any]:
    retired_files, retired_bytes = _directory_file_totals(archive)
    return {
        "removed_files": 0,
        "removed_bytes": 0,
        "removal_errors": removal_errors,
        "unknown_files": unknown_files,
        "deferred": True,
        "deferred_reason": reason,
        "verified_generations": verified_generations,
        "last_good_available": last_good_available,
        "retired_files": retired_files,
        "retired_bytes": retired_bytes,
    }


def _execute_retention_plan(
    settings: Settings,
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Permanently delete obsolete derived files listed in a retention plan."""
    archive = retired_generations_dir(settings)
    removed = 0
    removed_bytes = 0
    removal_errors = 0
    for path, _kind in plan["candidates"]:
        allowed_parent = archive if path.parent == archive else settings.state_dir
        if not _is_safe_derived_target(path, allowed_parent):
            continue
        try:
            byte_count = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            removal_errors += 1
            continue
        removed_bytes += byte_count
        removed += 1
    _cleanup_empty_retired_dir(archive)
    retired_files, retired_bytes = _directory_file_totals(archive)
    return {
        "removed_files": removed,
        "removed_bytes": removed_bytes,
        "removal_errors": removal_errors,
        "unknown_files": int(plan["unknown_files"]),
        "deferred": False,
        "verified_generations": plan["verified_generations"],
        "last_good_available": plan["last_good_available"],
        "retired_files": retired_files,
        "retired_bytes": retired_bytes,
    }


def _retire_old_generations(
    settings: Settings,
    *,
    legacy_keep: set[Path],
    now: float | None = None,
) -> dict[str, Any]:
    """Permanently delete obsolete derived index files under the retention rule.

    Never touches canonical notes, raw artifact databases, attachments, logs,
    leases, metadata, symlinks, or unknown files.
    """
    archive = retired_generations_dir(settings)
    try:
        plan = plan_generation_retention(
            settings,
            legacy_keep=legacy_keep,
            now=now,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        # A transient read error can hide a good rollback generation. Keep
        # every file for this pass and try again at the next publication.
        return _deferred_retention_record(archive, str(exc))
    try:
        return _execute_retention_plan(settings, plan)
    except OSError as exc:
        return _deferred_retention_record(
            archive,
            str(exc),
            removal_errors=1,
            unknown_files=int(plan["unknown_files"]),
            verified_generations=plan["verified_generations"],
            last_good_available=plan["last_good_available"],
        )


def _cleanup_failed_generation(
    owned_paths: set[Path],
) -> None:
    for path in sorted(owned_paths, key=lambda item: len(item.parts), reverse=True):
        try:
            if path.is_dir():
                for child in path.iterdir():
                    if child.is_file():
                        child.unlink()
                path.rmdir()
            elif path.is_file():
                path.unlink()
        except OSError:
            pass


def refresh_generation(settings: Settings) -> dict[str, Any]:
    """Build and atomically publish one consistent retrieval generation."""
    from .artifacts.vector_index import (
        acknowledge_artifact_vector_changes,
        build_artifact_vector_index,
    )
    from .artifacts.schema import require_current_artifact_schema
    from .index import build_index, current_index_path
    from .graph_builder import build_memory_graph

    settings.state_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    started = time.perf_counter()
    health = generation_health(settings)
    layer = "artifact-schema"
    published = False
    publication_final = False
    owned_paths: set[Path] = set()
    with file_lock(
        settings.state_dir / "generation.lock",
        settings.index_lock_timeout_seconds,
    ) as lock_wait_ms:
        from .artifacts.vector_index import current_artifact_index_path

        # Capture rollback state only after this refresh owns the publication lock.
        # Otherwise a concurrent refresh can publish between the read and this lock.
        pointer_before = _read_json(settings.generation_pointer_path)

        prior_artifact = current_artifact_index_path(settings)
        if prior_artifact is not None:
            try:
                if _latest_redaction_revision(settings) > 0:
                    prior_artifact = None
            except GenerationValidationError:
                prior_artifact = None
        legacy_keep = {
            path
            for path in (
                current_index_path(settings),
                prior_artifact,
            )
            if path is not None
        }
        try:
            # Fail before the expensive Markdown build when an application upgrade
            # requires an explicit canonical artifact-database migration.
            require_current_artifact_schema(settings)
            layer = "markdown"
            markdown_started = time.perf_counter()
            markdown = build_index(
                settings,
                force=False,
                publish_pointer=False,
            )
            markdown_path = Path(str(markdown["snapshot"]))
            if markdown_path != current_index_path(settings):
                owned_paths.add(markdown_path)
            if markdown.get("_blocking_errors"):
                errors = markdown.get("parse_errors") or markdown["_blocking_errors"]
                named = [f"{e['source_id']}/{e['path']}: {e['error']}" for e in errors[:5]]
                more = [f"{len(errors) - 5} more files"] if len(errors) > 5 else []
                raise RuntimeError(
                    "The index was not changed, because it cannot use these files. "
                    "Correct or move each file, then sync again. "
                    + "; ".join(named + more)
                )
            markdown.pop("_blocking_errors", None)
            markdown_metrics = _sqlite_metrics(
                markdown_path,
                "SELECT count(*) FROM chunks",
            )
            markdown_metrics["latency_ms"] = round(
                (time.perf_counter() - markdown_started) * 1000,
                3,
            )

            layer = "artifact-vector"
            if not settings.artifact_db.is_file():
                raise FileNotFoundError("Artifact database is not available.")
            artifact_started = time.perf_counter()
            artifact = build_artifact_vector_index(
                settings,
                force=False,
                publish_pointer=False,
            )
            artifact_path = Path(artifact.snapshot)
            if artifact_path != current_artifact_index_path(settings):
                owned_paths.add(artifact_path)
            artifact_metrics = _artifact_metrics(artifact_path)
            artifact_metrics.update(
                {
                    "latency_ms": round(
                        (time.perf_counter() - artifact_started) * 1000,
                        3,
                    ),
                    "change_counter": artifact.change_counter,
                    "embedded_bursts": artifact.embedded_bursts,
                    "embedded_updates": artifact.embedded_updates,
                    "reused_bursts": artifact.reused_bursts,
                    "removed_bursts": artifact.removed_bursts,
                    "ann_backend": artifact.ann_backend,
                }
            )

            layer = GRAPH_LAYER
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            generation_id = f"{stamp}-{os.getpid()}"
            temporary_dir = settings.state_dir / f".generation-{generation_id}.partial"
            temporary_dir.mkdir()
            owned_paths.add(temporary_dir)
            graph_started = time.perf_counter()
            build_memory_graph(
                settings,
                temporary_dir,
                index_path=markdown_path,
            )
            graph_path = settings.state_dir / f"graph-{generation_id}.json"
            _publish_file_no_overwrite(temporary_dir / "graph.json", graph_path)
            owned_paths.add(graph_path)
            manifest_sidecar = temporary_dir / "manifest.json"
            if manifest_sidecar.exists():
                manifest_sidecar.unlink()
            temporary_dir.rmdir()
            graph_metrics = _graph_metrics(graph_path, markdown_path.name)
            graph_metrics["latency_ms"] = round(
                (time.perf_counter() - graph_started) * 1000,
                3,
            )

            layer = "publication"
            if _artifact_counter(settings) != artifact.change_counter:
                raise RuntimeError(
                    "The artifact database changed during generation publication."
                )
            manifest = {
                "schema": GENERATION_SCHEMA,
                "generation_id": generation_id,
                "published_at": _utc_now(),
                "markdown_snapshot": markdown_path.name,
                "artifact_snapshot": artifact_path.name,
                "artifact_change_counter": artifact.change_counter,
                "graph_snapshot": graph_path.name,
                "layers": {
                    "markdown": markdown_metrics,
                    "artifact_vector": artifact_metrics,
                    GRAPH_LAYER: graph_metrics,
                },
            }
            manifest_path = settings.state_dir / f"generation-{generation_id}.json"
            owned_paths.add(manifest_path)
            with file_lock(
                settings.state_dir / "generation-retention.lock",
                settings.index_lock_timeout_seconds,
            ):
                _publish_json_no_overwrite(manifest_path, manifest)
                _publish_json(
                    settings.generation_pointer_path,
                    {
                        "schema": GENERATION_POINTER_SCHEMA,
                        "generation_id": generation_id,
                        "manifest": manifest_path.name,
                        "published_at": manifest["published_at"],
                    },
                )
                published = True
                acknowledge_artifact_vector_changes(
                    settings,
                    artifact.change_counter,
                )
            # Publication is now final: never roll back the pointer or delete
            # the newly published files if retention or health logging fails.
            publication_final = True
            owned_paths.clear()
            retention = _retire_old_generations(
                settings,
                legacy_keep=legacy_keep,
            )
            completed = {
                "generation_id": generation_id,
                "at": manifest["published_at"],
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "lock_wait_ms": lock_wait_ms,
                "layers": manifest["layers"],
                "retention": retention,
                "storage_bytes": _directory_storage_bytes(settings.state_dir),
            }
            previous_storage = int(
                health.get("last_success", {}).get("storage_bytes", 0)
            )
            completed["storage_growth_bytes"] = (
                int(completed["storage_bytes"]) - previous_storage
            )
            prior_layer_health = dict(health.get("layers", {}))
            if LEGACY_GRAPH_LAYER in prior_layer_health:
                # Carry the graph history to the new layer name once. The next
                # health file then holds only the layers this release writes.
                legacy = prior_layer_health.pop(LEGACY_GRAPH_LAYER)
                prior_layer_health.setdefault(GRAPH_LAYER, legacy)
            next_layer_health: dict[str, Any] = {}
            for layer_name, metrics in manifest["layers"].items():
                previous_layer = dict(prior_layer_health.get(layer_name, {}))
                previous_success = dict(previous_layer.get("last_success", {}))
                layer_success = {
                    "at": manifest["published_at"],
                    **metrics,
                    "storage_growth_bytes": int(metrics.get("bytes", 0))
                    - int(previous_success.get("bytes", 0)),
                }
                next_layer_health[layer_name] = {
                    **previous_layer,
                    "last_success": layer_success,
                }
            _publish_json(
                settings.generation_health_path,
                {
                    **health,
                    "last_success": completed,
                    "layers": next_layer_health,
                },
            )
            append_event(
                settings,
                "generation",
                "generation_completed",
                completed,
            )
            return {
                **manifest,
                "retention": retention,
                "_index_result": markdown,
                "_artifact_result": artifact,
            }
        except BaseException as exc:
            if published and not publication_final:
                if pointer_before is None:
                    try:
                        settings.generation_pointer_path.unlink()
                    except FileNotFoundError:
                        pass
                else:
                    _publish_json(settings.generation_pointer_path, pointer_before)
                published = False
            if not publication_final:
                _cleanup_failed_generation(owned_paths)
            try:
                _record_failure(
                    settings,
                    health,
                    layer=layer,
                    started_at=started_at,
                    exc=exc,
                )
            except OSError:
                pass
            raise
