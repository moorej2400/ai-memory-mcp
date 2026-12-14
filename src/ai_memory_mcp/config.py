from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .platform_paths import path_key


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
    value = os.getenv(name)
    if not value:
        return default
    return Path(os.path.expandvars(value)).expanduser()


def _configured_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")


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

    personal = os.getenv("AI_MEMORY_PERSONAL_DIR", "").strip()
    if personal:
        configured.setdefault("personal", personal)

    sources: list[MemorySource] = []
    for name, value in configured.items():
        source_id = _source_id(name)
        if not value.strip():
            raise ValueError(
                f"Memory retrieval source '{source_id}' has no directory."
            )
        sources.append(
            MemorySource(
                source_id=source_id,
                root=Path(os.path.expandvars(value)).expanduser(),
            )
        )
    return tuple(sorted(sources, key=lambda source: source.source_id))


@dataclass(frozen=True, slots=True)
class Settings:
    memory_root: Path
    state_dir: Path
    # Read only when no coordinated generation exists. Releases before the
    # Graphify removal published the graph at this path.
    graph_path: Path
    primary_source_id: str = "core"
    retrieval_sources: tuple[MemorySource, ...] = ()
    host: str = "127.0.0.1"
    port: int = 4334
    result_limit: int = 8
    semantic_dimensions: int = 1024
    rrf_k: int = 60
    graph_depth: int = 2
    log_dir: Path | None = None
    audit_logging_enabled: bool = True
    query_log_content: bool = False
    audit_log_max_bytes: int = 25_000_000
    audit_lock_timeout_seconds: float = 10.0
    index_lock_timeout_seconds: float = 300.0
    recall_timeout_seconds: float = 30.0
    recall_worker_count: int = 2
    recall_queue_capacity: int = 8
    recall_worker_max_requests: int = 500
    vector_block_size: int = 1024
    vector_max_vectors: int = 200_000
    vector_max_seconds: float = 8.0
    ann_candidate_limit: int = 500
    context_max_characters: int = 1500
    archive_source_ids: tuple[str, ...] = ()
    embedding_provider: str = "auto"
    embedding_model: str = ""
    artifact_db: Path = Path.home() / ".ai-memory" / "artifacts.sqlite3"
    artifact_objects_dir: Path = Path.home() / ".ai-memory" / "objects"
    artifact_backup_dir: Path = Path.home() / ".ai-memory" / "backups"
    artifact_batch_max_bytes: int = 268_435_456
    generation_retention_count: int = 2
    generation_lease_ttl_seconds: int = 86_400
    # Feedback is always recorded. It changes ranking only after a benchmark
    # gate passes and an operator turns this flag on.
    feedback_ranking_enabled: bool = False
    # Raw artifact authors that are this server's own echoes. Recall drops
    # them unless the query asks for them or matches them exactly.
    self_echo_authors: tuple[str, ...] = ("ai-memory", "ai-memory-bot")
    # Retired derived files stay recoverable for at least this many days.
    # Only the user-invoked prune command reclaims them.
    generation_retention_days: float = 7.0
    # Optional second-stage reranker of the unified recall list. "none"
    # keeps the first-stage order. "gte" needs the optional rerank extra.
    # "qwen" needs the optional rerank-mlx extra and Apple Silicon.
    reranker: str = "none"
    reranker_model: str = ""
    # Metal memory limit in MiB for the qwen reranker on MLX. It also sets the
    # MLX buffer cache and wired memory limits.
    reranker_mlx_memory_limit_mb: int = 4096
    rerank_depth: int = 20
    # Answer threshold in log-odds for the reranker probability of the first
    # result. None uses the calibrated threshold of the default model. A
    # custom reranker model without this setting uses the first-stage answer
    # status. The name does not start with "reranker_", so a change does not
    # restart the model host.
    rerank_answer_threshold: float | None = None
    # The shared local model host. "auto" serves a configured reranker from
    # one sidecar process for all recall workers. "off" loads the model in
    # each process. A Settings object made in code keeps the in-process
    # behavior; Settings.from_env() reads AI_MEMORY_MODEL_HOST (default auto).
    model_host: str = "off"
    model_host_idle_seconds: float = 900.0
    model_host_timeout_seconds: float = 20.0

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(project_root() / ".env")
        home = _default_home()
        root = _configured_path("AI_MEMORY_WORK_DIR", home / "AI-Memory")
        data_root = root / ".ai-memory"
        # Child processes such as the model host start in another working
        # directory, so a relative state directory must become absolute.
        state = Path(
            os.path.abspath(
                _configured_path("AI_MEMORY_MCP_STATE_DIR", data_root / "indexes")
            )
        )
        # The legacy state directory keeps an upgraded installation readable
        # until its first memory_sync publishes a native generation.
        legacy_graph_state = _configured_path(
            "AI_MEMORY_GRAPHIFY_STATE_DIR",
            data_root / "provider-state" / "graphify",
        )
        graph = _configured_path(
            "AI_MEMORY_GRAPH_PATH",
            legacy_graph_state
            / "corpora"
            / "ai-memory"
            / "graphify-out"
            / "graph.json",
        )
        artifact_batch_max_bytes = int(
            os.getenv("AI_MEMORY_ARTIFACT_BATCH_MAX_BYTES", "268435456")
        )
        if artifact_batch_max_bytes <= 0:
            raise ValueError(
                "AI_MEMORY_ARTIFACT_BATCH_MAX_BYTES must be positive."
            )
        recall_timeout_seconds = float(
            os.getenv("AI_MEMORY_MCP_RECALL_TIMEOUT_SECONDS", "30")
        )
        if recall_timeout_seconds <= 0:
            raise ValueError(
                "AI_MEMORY_MCP_RECALL_TIMEOUT_SECONDS must be positive."
            )
        recall_worker_count = int(os.getenv("AI_MEMORY_RECALL_WORKERS", "2"))
        recall_queue_capacity = int(os.getenv("AI_MEMORY_RECALL_QUEUE_CAPACITY", "8"))
        recall_worker_max_requests = int(
            os.getenv("AI_MEMORY_RECALL_WORKER_MAX_REQUESTS", "500")
        )
        vector_block_size = int(os.getenv("AI_MEMORY_VECTOR_BLOCK_SIZE", "1024"))
        vector_max_vectors = int(os.getenv("AI_MEMORY_VECTOR_MAX_VECTORS", "200000"))
        vector_max_seconds = float(os.getenv("AI_MEMORY_VECTOR_MAX_SECONDS", "8"))
        ann_candidate_limit = int(os.getenv("AI_MEMORY_ANN_CANDIDATE_LIMIT", "500"))
        context_max_characters = int(
            os.getenv("AI_MEMORY_CONTEXT_MAX_CHARACTERS", "1500")
        )
        raw_archives = os.getenv("AI_MEMORY_ARCHIVE_SOURCES", "")
        archive_source_ids = tuple(
            sorted(
                {
                    _source_id(item)
                    for item in raw_archives.split(",")
                    if item.strip()
                }
            )
        )
        if not 1 <= recall_worker_count <= 16:
            raise ValueError("AI_MEMORY_RECALL_WORKERS must be from 1 through 16.")
        if not 0 <= recall_queue_capacity <= 1000:
            raise ValueError(
                "AI_MEMORY_RECALL_QUEUE_CAPACITY must be from 0 through 1000."
            )
        if not 1 <= recall_worker_max_requests <= 100000:
            raise ValueError(
                "AI_MEMORY_RECALL_WORKER_MAX_REQUESTS must be from 1 through 100000."
            )
        if not 64 <= vector_block_size <= 16384:
            raise ValueError("AI_MEMORY_VECTOR_BLOCK_SIZE must be from 64 through 16384.")
        if not 1000 <= vector_max_vectors <= 5_000_000:
            raise ValueError(
                "AI_MEMORY_VECTOR_MAX_VECTORS must be from 1000 through 5000000."
            )
        if not 0.1 <= vector_max_seconds <= 120.0:
            raise ValueError("AI_MEMORY_VECTOR_MAX_SECONDS must be from 0.1 through 120.")
        if not 100 <= ann_candidate_limit <= 100000:
            raise ValueError(
                "AI_MEMORY_ANN_CANDIDATE_LIMIT must be from 100 through 100000."
            )
        raw_self_echo = os.getenv("AI_MEMORY_SELF_ECHO_AUTHORS")
        self_echo_authors = (
            ("ai-memory", "ai-memory-bot")
            if raw_self_echo is None
            else tuple(
                dict.fromkeys(
                    item.strip().casefold()
                    for item in raw_self_echo.split(",")
                    if item.strip()
                )
            )
        )
        generation_retention_days = float(
            os.getenv("AI_MEMORY_GENERATION_RETENTION_DAYS", "7")
        )
        if not 0 <= generation_retention_days <= 3650:
            raise ValueError(
                "AI_MEMORY_GENERATION_RETENTION_DAYS must be from 0 through 3650."
            )
        if not 500 <= context_max_characters <= 50000:
            raise ValueError(
                "AI_MEMORY_CONTEXT_MAX_CHARACTERS must be from 500 through 50000."
            )
        reranker = os.getenv("AI_MEMORY_RERANKER", "none").strip().casefold() or "none"
        if reranker not in {"none", "gte", "qwen"}:
            raise ValueError("AI_MEMORY_RERANKER must be none, gte, or qwen.")
        reranker_mlx_memory_limit_mb = int(
            os.getenv("AI_MEMORY_MLX_MEMORY_LIMIT_MB", "4096").strip() or "4096"
        )
        if not 512 <= reranker_mlx_memory_limit_mb <= 65536:
            raise ValueError(
                "AI_MEMORY_MLX_MEMORY_LIMIT_MB must be from 512 through 65536."
            )
        rerank_depth = int(os.getenv("AI_MEMORY_RERANK_DEPTH", "20"))
        if not 2 <= rerank_depth <= 25:
            raise ValueError("AI_MEMORY_RERANK_DEPTH must be from 2 through 25.")
        rerank_answer_threshold_value = os.getenv(
            "AI_MEMORY_RERANK_ANSWER_THRESHOLD", ""
        ).strip()
        rerank_answer_threshold: float | None = None
        if rerank_answer_threshold_value:
            try:
                rerank_answer_threshold = float(rerank_answer_threshold_value)
            except ValueError:
                rerank_answer_threshold = math.nan
            if not -50.0 <= rerank_answer_threshold <= 50.0:
                raise ValueError(
                    "AI_MEMORY_RERANK_ANSWER_THRESHOLD must be a number "
                    "from -50 through 50."
                )
        model_host = (
            os.getenv("AI_MEMORY_MODEL_HOST", "auto").strip().casefold() or "auto"
        )
        if model_host not in {"auto", "off"}:
            raise ValueError("AI_MEMORY_MODEL_HOST must be auto or off.")
        model_host_idle_seconds = float(
            os.getenv("AI_MEMORY_MODEL_HOST_IDLE_SECONDS", "900")
        )
        if not 10 <= model_host_idle_seconds <= 86400:
            raise ValueError(
                "AI_MEMORY_MODEL_HOST_IDLE_SECONDS must be from 10 through 86400."
            )
        model_host_timeout_seconds = float(
            os.getenv("AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS", "20")
        )
        if not 1 <= model_host_timeout_seconds <= 300:
            raise ValueError(
                "AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS must be from 1 through 300."
            )
        return cls(
            memory_root=root,
            state_dir=state,
            graph_path=graph,
            primary_source_id=_source_id(
                os.getenv("AI_MEMORY_PRIMARY_SOURCE_ID", "core")
            ),
            retrieval_sources=_retrieval_sources(),
            host=os.getenv("AI_MEMORY_MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("AI_MEMORY_MCP_PORT", "4334")),
            result_limit=int(os.getenv("AI_MEMORY_MCP_RESULT_LIMIT", "8")),
            semantic_dimensions=int(
                os.getenv("AI_MEMORY_MCP_SEMANTIC_DIMENSIONS", "1024")
            ),
            rrf_k=int(os.getenv("AI_MEMORY_MCP_RRF_K", "60")),
            graph_depth=int(os.getenv("AI_MEMORY_MCP_GRAPH_DEPTH", "2")),
            log_dir=_configured_path(
                "AI_MEMORY_LOG_DIR",
                data_root / "logs",
            ),
            audit_logging_enabled=_configured_bool(
                "AI_MEMORY_AUDIT_LOGGING",
                True,
            ),
            query_log_content=_configured_bool("AI_MEMORY_QUERY_LOG_CONTENT", False),
            audit_log_max_bytes=int(
                os.getenv("AI_MEMORY_AUDIT_LOG_MAX_BYTES", "25000000")
            ),
            audit_lock_timeout_seconds=float(
                os.getenv("AI_MEMORY_AUDIT_LOCK_TIMEOUT_SECONDS", "10")
            ),
            index_lock_timeout_seconds=float(
                os.getenv("AI_MEMORY_INDEX_LOCK_TIMEOUT_SECONDS", "300")
            ),
            recall_timeout_seconds=recall_timeout_seconds,
            recall_worker_count=recall_worker_count,
            recall_queue_capacity=recall_queue_capacity,
            recall_worker_max_requests=recall_worker_max_requests,
            vector_block_size=vector_block_size,
            vector_max_vectors=vector_max_vectors,
            vector_max_seconds=vector_max_seconds,
            ann_candidate_limit=ann_candidate_limit,
            context_max_characters=context_max_characters,
            archive_source_ids=archive_source_ids,
            embedding_provider=os.getenv(
                "AI_MEMORY_MCP_EMBEDDING_PROVIDER", "auto"
            ),
            embedding_model=os.getenv("AI_MEMORY_MCP_EMBEDDING_MODEL", ""),
            artifact_db=_configured_path(
                "AI_MEMORY_ARTIFACT_DB",
                data_root / "raw" / "artifacts.sqlite3",
            ),
            artifact_objects_dir=_configured_path(
                "AI_MEMORY_ARTIFACT_OBJECTS_DIR",
                data_root / "raw" / "objects",
            ),
            artifact_backup_dir=_configured_path(
                "AI_MEMORY_ARTIFACT_BACKUP_DIR",
                data_root / "backups",
            ),
            artifact_batch_max_bytes=artifact_batch_max_bytes,
            generation_retention_count=max(
                2,
                int(os.getenv("AI_MEMORY_GENERATION_RETENTION_COUNT", "2")),
            ),
            generation_lease_ttl_seconds=max(
                300,
                int(
                    os.getenv(
                        "AI_MEMORY_GENERATION_LEASE_TTL_SECONDS",
                        "86400",
                    )
                ),
            ),
            feedback_ranking_enabled=_configured_bool(
                "AI_MEMORY_FEEDBACK_RANKING_ENABLED",
                False,
            ),
            self_echo_authors=self_echo_authors,
            generation_retention_days=generation_retention_days,
            reranker=reranker,
            reranker_model=resolve_local_model(os.getenv("AI_MEMORY_RERANKER_MODEL", "")),
            reranker_mlx_memory_limit_mb=reranker_mlx_memory_limit_mb,
            rerank_depth=rerank_depth,
            rerank_answer_threshold=rerank_answer_threshold,
            model_host=model_host,
            model_host_idle_seconds=model_host_idle_seconds,
            model_host_timeout_seconds=model_host_timeout_seconds,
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
        return self.memory_root / ".ai-memory"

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
