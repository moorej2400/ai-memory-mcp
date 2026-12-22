from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import constants
from .platform_paths import path_key

_GLOB_CHARS = frozenset("*?[]")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_home() -> Path:
    return Path.home()


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if not name or not name.replace("_", "").isalnum():
            continue
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {'"', "'"}
        ):
            value = value[1:-1]
        # Explicit process variables win so launchers can override one setting
        # without editing the repository-local configuration.
        os.environ.setdefault(name, value)


def _configured_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    path = Path(os.path.expandvars(value)).expanduser() if value else default
    return Path(os.path.abspath(path))


def resolve_local_model(value: str) -> str:
    """Return a model ID unchanged, or an existing local path as absolute."""
    value = value.strip()
    if not value:
        return value
    candidate = Path(os.path.expandvars(value)).expanduser()
    try:
        if candidate.exists():
            return str(candidate.resolve())
    except OSError:
        pass
    return value


SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,62}$")


@dataclass(frozen=True, slots=True)
class MemorySource:
    source_id: str
    root: Path
    writable: bool = False


def _source_id(value: str) -> str:
    normalized = value.strip().casefold()
    if not SOURCE_ID_PATTERN.fullmatch(normalized):
        raise ValueError(
            "Memory source IDs must start with a letter and contain only "
            "lowercase letters, numbers, or hyphens."
        )
    return normalized


def _retrieval_sources() -> tuple[MemorySource, ...]:
    raw = os.getenv("AI_MEMORY_RETRIEVAL_SOURCES", "").strip()
    configured: dict[str, str] = {}
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "AI_MEMORY_RETRIEVAL_SOURCES must be a JSON object."
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                "AI_MEMORY_RETRIEVAL_SOURCES must map source IDs to directories."
            )
        configured = {str(key): str(value) for key, value in payload.items()}

    sources: list[MemorySource] = []
    for name, value in configured.items():
        source_id = _source_id(name)
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                f"Memory retrieval source '{source_id}' has no directory."
            )
        sources.append(
            MemorySource(
                source_id=source_id,
                root=Path(os.path.abspath(Path(os.path.expandvars(cleaned)).expanduser())),
            )
        )
    return tuple(sorted(sources, key=lambda source: source.source_id))


def hidden_file_ids(hidden_paths: Iterable[Path]) -> frozenset[tuple[int, int]]:
    """Return ``(st_dev, st_ino)`` identities for existing hidden paths."""
    ids: set[tuple[int, int]] = set()
    for position, entry in enumerate(hidden_paths, start=1):
        try:
            st = entry.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            raise OSError(
                exc.errno,
                f"Cannot verify hidden path entry #{position}: {exc.strerror or type(exc).__name__}",
            ) from None
        ids.add((st.st_dev, st.st_ino))
    return frozenset(ids)


class HiddenPathMatcher:
    """Precomputed matcher for hidden paths using path_key identity."""

    __slots__ = ("_keys",)

    def __init__(self, hidden_paths: Iterable[Path]) -> None:
        self._keys = frozenset(path_key(entry) for entry in hidden_paths)

    def matches(self, path: Path) -> bool:
        cur = path.resolve()
        return bool(self._keys) and any(path_key(p) in self._keys for p in (cur, *cur.parents))


def is_path_hidden(path: Path, hidden_paths: Iterable[Path]) -> bool:
    """Return True when path, any ancestor, or a symlink target is hidden."""
    return HiddenPathMatcher(hidden_paths).matches(path)


def is_within_root(child: Path, parent: Path) -> bool:
    """Return True when child is equal to or inside parent."""
    return is_path_hidden(child, (parent,))


def _parse_hidden_paths() -> tuple[Path, ...]:
    raw = os.getenv("AI_MEMORY_HIDDEN_PATHS", "").strip()
    if not raw:
        return ()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("AI_MEMORY_HIDDEN_PATHS must be a JSON array of absolute paths.") from exc
    if not isinstance(payload, list):
        raise ValueError("AI_MEMORY_HIDDEN_PATHS must be a JSON array of absolute paths.")
    parsed: list[Path] = []
    for item in payload:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each entry in AI_MEMORY_HIDDEN_PATHS must be a non-empty path string.")
        cleaned = item.strip()
        expanded = Path(os.path.expandvars(cleaned)).expanduser()
        if not expanded.is_absolute():
            raise ValueError(f"AI_MEMORY_HIDDEN_PATHS entry must be an absolute path: {cleaned!r}.")
        normalized = Path(os.path.abspath(expanded))
        if any(ch in cleaned for ch in _GLOB_CHARS) and not normalized.exists():
            raise ValueError(
                f"AI_MEMORY_HIDDEN_PATHS does not accept wildcard patterns: {cleaned!r}. "
                "Use exact folder or file paths."
            )
        parsed.append(normalized)
    return tuple(parsed)


def validate_hidden_paths(
    hidden_paths: tuple[Path, ...],
    *,
    memory_root: Path,
    retrieval_sources: tuple[MemorySource, ...],
    warn_missing: bool = False,
) -> None:
    """Require each hidden path to stay inside a read-only retrieval source."""
    if not hidden_paths:
        return
    read_only_roots = tuple(source.root for source in retrieval_sources)
    for index, hidden in enumerate(hidden_paths, start=1):
        if is_within_root(hidden, memory_root):
            raise ValueError(
                f"AI_MEMORY_HIDDEN_PATHS entry ({hidden}) is inside the writable vault ({memory_root}). "
                "Hidden paths apply only to read-only AI_MEMORY_RETRIEVAL_SOURCES."
            )
        if any(is_within_root(hidden, root) for root in read_only_roots):
            if warn_missing and not hidden.exists():
                print(
                    f"warning: AI_MEMORY_HIDDEN_PATHS entry #{index} does not exist on disk.",
                    file=sys.stderr,
                )
            continue
        raise ValueError(
            f"AI_MEMORY_HIDDEN_PATHS entry ({hidden}) is not inside any configured "
            "read-only AI_MEMORY_RETRIEVAL_SOURCES directory."
        )


_KNOWN_SETTINGS = frozenset({
    "AI_MEMORY_WORK_DIR", "AI_MEMORY_RETRIEVAL_SOURCES", "AI_MEMORY_DATA_DIR",
    "AI_MEMORY_HIDDEN_PATHS",
    "AI_MEMORY_PRIVATE_REPOSITORY_TERMS", "AI_MEMORY_RETRIEVAL_EVAL_CASES",
    "AI_MEMORY_ARTIFACT_COMMAND", "AI_MEMORY_ARTIFACT_TIMEOUT_MS",
})
_DATA_PATHS: dict[str, tuple[str, ...]] = {
    "AI_MEMORY_MCP_STATE_DIR": ("indexes",),
    "AI_MEMORY_LOG_DIR": ("logs",),
    "AI_MEMORY_ARTIFACT_DB": ("raw", "artifacts.sqlite3"),
    "AI_MEMORY_ARTIFACT_OBJECTS_DIR": ("raw", "objects"),
    "AI_MEMORY_ARTIFACT_BACKUP_DIR": ("backups",),
}
_GUARDED_SETTINGS = frozenset({
    *_DATA_PATHS,
    "AI_MEMORY_DIR",
    "AI_MEMORY_PERSONAL_DIR",
    "AI_MEMORY_PRIMARY_SOURCE_ID",
    "AI_MEMORY_ARCHIVE_SOURCES",
})


def _validate_data_root(
    data_root: Path,
    source_roots: tuple[Path, ...],
) -> None:
    """Reject a data directory equal to or visibly inside any notes folder."""
    resolved_data = data_root.resolve()
    for source_root in source_roots:
        resolved_source = source_root.resolve()
        if path_key(data_root) == path_key(source_root):
            raise ValueError(
                f"AI_MEMORY_DATA_DIR ({data_root}) must not equal a notes folder ({source_root})."
            )
        try:
            rel = resolved_data.relative_to(resolved_source)
        except ValueError:
            continue
        if not any(part.startswith(".") for part in rel.parts):
            raise ValueError(
                f"AI_MEMORY_DATA_DIR ({data_root}) must not sit inside a notes folder ({source_root}) "
                "without a hidden (dot) folder between them."
            )


def _check_removed_settings(
    *, root: Path, data_root: Path, retrieval_sources: tuple[MemorySource, ...],
) -> None:
    """Stop on removed settings that risk opening the wrong data; warn on unknown AI_MEMORY_* names."""
    problems: list[str] = []
    expected = {name: data_root.joinpath(*parts) for name, parts in _DATA_PATHS.items()}
    expected["AI_MEMORY_DIR"] = root
    for name, target in expected.items():
        raw = os.getenv(name, "").strip()
        if raw and path_key(Path(os.path.expandvars(raw)).expanduser()) != path_key(target):
            problems.append(f"{name}={raw}")
    personal = os.getenv("AI_MEMORY_PERSONAL_DIR", "").strip()
    if personal and path_key(Path(os.path.expandvars(personal)).expanduser()) not in {
        path_key(source.root) for source in retrieval_sources
    }:
        problems.append(f"AI_MEMORY_PERSONAL_DIR={personal} (add to AI_MEMORY_RETRIEVAL_SOURCES)")
    primary_id = os.getenv("AI_MEMORY_PRIMARY_SOURCE_ID", "").strip()
    if primary_id and primary_id.casefold() != constants.PRIMARY_SOURCE_ID:
        problems.append(f"AI_MEMORY_PRIMARY_SOURCE_ID={primary_id} (edit PRIMARY_SOURCE_ID in constants.py)")
    archives = os.getenv("AI_MEMORY_ARCHIVE_SOURCES", "").strip()
    if archives:
        problems.append(
            f"AI_MEMORY_ARCHIVE_SOURCES={archives} (remove that folder from AI_MEMORY_RETRIEVAL_SOURCES)"
        )
    if problems:
        raise ValueError(
            "Removed AI Memory settings do not match the current layout: "
            + "; ".join(problems)
            + ". Set AI_MEMORY_DATA_DIR to the folder that holds indexes, logs, raw, and backups; "
            "the database must be raw/artifacts.sqlite3, so stop the server, back it up, and rename it if needed "
            "(first move an existing file with that name aside, never overwrite it); "
            "then remove the old names; see the upgrade section of docs/configuration.md."
        )
    unknown = sorted(
        name for name, val in os.environ.items()
        if name.startswith("AI_MEMORY_") and val.strip()
        and name not in _KNOWN_SETTINGS and name not in _GUARDED_SETTINGS
    )
    if unknown:
        print(
            "warning: unknown or removed AI Memory settings have no effect and can be removed: "
            + ", ".join(unknown),
            file=sys.stderr,
        )


@dataclass(frozen=True, slots=True)
class Settings:
    memory_root: Path
    state_dir: Path
    # Read only when no coordinated generation exists. Releases before the
    # Graphify removal published the graph at this path.
    graph_path: Path
    primary_source_id: str = constants.PRIMARY_SOURCE_ID
    retrieval_sources: tuple[MemorySource, ...] = ()
    hidden_paths: tuple[Path, ...] = ()
    host: str = constants.MCP_HOST
    port: int = constants.MCP_PORT
    semantic_dimensions: int = constants.HASHED_SEMANTIC_DIMENSIONS
    log_dir: Path | None = None
    data_dir: Path | None = None
    audit_logging_enabled: bool = constants.AUDIT_LOGGING_ENABLED
    query_log_content: bool = constants.QUERY_LOG_CONTENT
    audit_log_max_bytes: int = constants.AUDIT_LOG_MAX_BYTES
    audit_lock_timeout_seconds: float = constants.AUDIT_LOCK_TIMEOUT_SECONDS
    index_lock_timeout_seconds: float = constants.INDEX_LOCK_TIMEOUT_SECONDS
    recall_timeout_seconds: float = constants.RECALL_TIMEOUT_SECONDS
    recall_worker_count: int = constants.RECALL_WORKERS
    recall_queue_capacity: int = constants.RECALL_QUEUE_CAPACITY
    recall_worker_max_requests: int = constants.RECALL_WORKER_MAX_REQUESTS
    vector_max_vectors: int = constants.VECTOR_MAX_VECTORS
    vector_max_seconds: float = constants.VECTOR_MAX_SECONDS
    archive_source_ids: tuple[str, ...] = ()
    embedding_provider: str = constants.EMBEDDING_PROVIDER
    embedding_model: str = ""
    artifact_db: Path = Path.home() / ".ai-memory" / "artifacts.sqlite3"
    artifact_objects_dir: Path = Path.home() / ".ai-memory" / "objects"
    artifact_backup_dir: Path = Path.home() / ".ai-memory" / "backups"
    generation_retention_count: int = constants.GENERATION_RETENTION_COUNT
    self_echo_authors: tuple[str, ...] = constants.SELF_ECHO_AUTHORS
    # Internal override for tests and evaluation tools. Settings.from_env()
    # always enables "gte" with the shared model host; a Settings built in
    # code defaults to "none" and model_host="off" so tests never load a real
    # model by accident.
    reranker: str = "none"
    reranker_model: str = ""
    rerank_depth: int = constants.RERANK_DEPTH
    model_host: str = "off"
    model_host_idle_seconds: float = constants.MODEL_HOST_IDLE_SECONDS
    model_host_timeout_seconds: float = constants.MODEL_HOST_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        validate_hidden_paths(
            self.hidden_paths,
            memory_root=self.memory_root,
            retrieval_sources=self.retrieval_sources,
            warn_missing=False,
        )

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(project_root() / ".env")
        home = _default_home()
        root = _configured_path("AI_MEMORY_WORK_DIR", home / "AI-Memory")
        data_root = _configured_path("AI_MEMORY_DATA_DIR", root / ".ai-memory")
        retrieval_sources = _retrieval_sources()
        hidden_paths = _parse_hidden_paths()
        validate_hidden_paths(
            hidden_paths,
            memory_root=root,
            retrieval_sources=retrieval_sources,
            warn_missing=True,
        )
        _validate_data_root(
            data_root, (root, *(source.root for source in retrieval_sources))
        )
        _check_removed_settings(
            root=root,
            data_root=data_root,
            retrieval_sources=retrieval_sources,
        )
        state = data_root / "indexes"
        # The legacy state directory keeps an upgraded installation readable
        # until its first memory_sync publishes a native generation.
        graph = (
            data_root
            / "provider-state"
            / "graphify"
            / "corpora"
            / "ai-memory"
            / "graphify-out"
            / "graph.json"
        )
        return cls(
            memory_root=root,
            state_dir=state,
            graph_path=graph,
            retrieval_sources=retrieval_sources,
            hidden_paths=hidden_paths,
            log_dir=data_root / "logs",
            data_dir=data_root,
            artifact_db=data_root / "raw" / "artifacts.sqlite3",
            artifact_objects_dir=data_root / "raw" / "objects",
            artifact_backup_dir=data_root / "backups",
            reranker=constants.DEFAULT_RERANKER,
            model_host=constants.MODEL_HOST_MODE,
        )

    @property
    def pointer_path(self) -> Path:
        return self.state_dir / "current-index.json"

    @property
    def artifact_pointer_path(self) -> Path:
        return self.state_dir / "current-artifact-index.json"

    @property
    def generation_pointer_path(self) -> Path:
        return self.state_dir / "current-generation.json"

    @property
    def generation_health_path(self) -> Path:
        return self.state_dir / "generation-health.json"

    @property
    def resolved_log_dir(self) -> Path:
        return self.log_dir or self.state_dir / "logs"

    @property
    def data_root(self) -> Path:
        return self.data_dir or (self.memory_root / ".ai-memory")

    @property
    def migration_dir(self) -> Path:
        return self.data_root / "migration"

    @property
    def provider_state_dir(self) -> Path:
        return self.data_root / "provider-state"

    @property
    def memory_sources(self) -> tuple[MemorySource, ...]:
        primary = MemorySource(
            source_id=self.primary_source_id,
            root=self.memory_root,
            writable=True,
        )
        sources = (primary, *self.retrieval_sources)
        seen_ids: set[str] = set()
        seen_roots: set[str] = set()
        for source in sources:
            # Case folding is correct on Windows and macOS but would wrongly
            # merge two distinct directories on case-sensitive filesystems.
            resolved = path_key(source.root)
            if source.source_id in seen_ids:
                raise ValueError(
                    f"Duplicate memory source ID: {source.source_id}"
                )
            if resolved in seen_roots:
                raise ValueError(
                    f"Duplicate memory source directory: {source.root}"
                )
            seen_ids.add(source.source_id)
            seen_roots.add(resolved)
        return sources


def initialize_data_layout(settings: Settings) -> None:
    """Create private implementation directories without creating note folders."""
    directories = {
        settings.data_root,
        settings.artifact_db.parent,
        settings.artifact_objects_dir,
        settings.artifact_backup_dir,
        settings.migration_dir,
        settings.provider_state_dir,
        settings.state_dir,
        settings.resolved_log_dir,
    }
    for directory in sorted(directories, key=lambda path: len(path.parts)):
        directory.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            # The hidden data tree can contain raw external content and logs.
            directory.chmod(0o700)
