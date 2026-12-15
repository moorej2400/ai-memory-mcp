from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, RootModel


@dataclass(slots=True)
class MemoryDocument:
    memory_id: str
    source_id: str
    path: str
    title: str
    body: str
    status: str = "active"
    root_scope: str = "general"
    schema_version: int = 1
    record_type: str = "note"
    collection: str = ""
    scope_kind: str = "reference"
    scope_id: str = ""
    updated: str = ""
    review_after: str = ""
    related: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    identifiers: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    repos: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    content_hash: str = ""
    mtime_ns: int = 0
    artifact_references: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    superseded_by: str = ""
    # File lines before `body` (frontmatter and stripped blank lines).
    body_line_offset: int = 0
    # Values of the frontmatter `identifiers` field and `primary_scope.id`.
    declared_identifiers: list[str] = field(default_factory=list)


@dataclass(slots=True)
class MemoryChunk:
    chunk_id: str
    memory_id: str
    source_id: str
    path: str
    title: str
    heading: str
    ordinal: int
    text: str
    vector: dict[int, float]
    slice_id: str = ""
    slice_kind: str = "fact"
    slice_status: str = "active"
    slice_sha256: str = ""
    line_start: int = 0
    line_end: int = 0


@dataclass(slots=True)
class ScopeFilter:
    source_id: str | None = None
    root_scope: str | None = None
    record_type: str | None = None
    collection: str | None = None
    scope_kind: str | None = None
    scope_id: str | None = None
    repository: str | None = None
    project: str | None = None
    ticket: str | None = None
    status: str = "active"
    path_prefix: str | None = None


@dataclass(slots=True)
class SearchHit:
    memory_id: str
    source_id: str
    path: str
    title: str
    heading: str
    text: str
    score: float
    updated: str = ""
    review_after: str = ""
    ranks: dict[str, int] = field(default_factory=dict)
    signals: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    graph_neighbors: list[str] = field(default_factory=list)
    evidence_class: Literal["distilled", "raw", "burst"] = "distilled"
    artifact_uri: str | None = None
    source_label: str | None = None
    source_instance: str | None = None
    author_name: str = ""
    parent_artifact_uri: str | None = None
    occurred_at: str | None = None
    artifact_kind: str | None = None
    external_id: str | None = None
    # A provider alias of a raw artifact that the identity lookup matched.
    matched_identity: str = ""
    segment_id: str | None = None
    segment_start: int | None = None
    segment_end: int | None = None
    meeting_artifact_uri: str | None = None
    continuation: bool = False
    slice_id: str = ""
    slice_kind: str = "fact"
    slice_status: str = "active"
    slice_sha256: str = ""
    line_start: int = 0
    line_end: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvidencePacket:
    query: str
    answer_status: str
    results: list[SearchHit]
    plan: dict[str, Any]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer_status": self.answer_status,
            "results": [result.to_dict() for result in self.results],
            "plan": self.plan,
            "diagnostics": self.diagnostics,
        }


class StrictOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecallEvidence(StrictOutput):
    memory_id: str
    source_id: str
    heading: str
    text: str
    score: float = Field(ge=0.0)
    reasons: list[str] = Field(default_factory=list)
    evidence_class: Literal["distilled", "raw", "burst"] = "distilled"
    artifact_uri: str | None = None
    source_label: str | None = None
    source_instance: str | None = None
    author_name: str = ""
    parent_artifact_uri: str | None = None
    occurred_at: str | None = None
    segment_id: str | None = None
    segment_start: int | None = Field(default=None, ge=0)
    segment_end: int | None = Field(default=None, ge=0)
    meeting_artifact_uri: str | None = None
    continuation: bool = False
    slice_id: str = ""
    slice_kind: str = "fact"
    slice_status: str = "active"
    slice_sha256: str = ""
    line_start: int = 0
    line_end: int = 0
    supporting_artifact_uris: list[str] = Field(default_factory=list)


class RecallCitation(StrictOutput):
    memory_id: str
    source_id: str
    path: str
    title: str
    evidence_class: Literal["distilled", "raw", "burst"] = "distilled"
    artifact_uri: str | None = None
    source_label: str | None = None
    source_instance: str | None = None
    author_name: str = ""
    parent_artifact_uri: str | None = None
    occurred_at: str | None = None
    segment_id: str | None = None
    segment_start: int | None = Field(default=None, ge=0)
    segment_end: int | None = Field(default=None, ge=0)
    meeting_artifact_uri: str | None = None
    continuation: bool = False
    slice_id: str = ""
    slice_kind: str = "fact"
    slice_status: str = "active"
    slice_sha256: str = ""
    line_start: int = 0
    line_end: int = 0
    supporting_artifact_uris: list[str] = Field(default_factory=list)


class RecallRelationship(StrictOutput):
    source_memory_id: str | None = None
    source_path: str | None = None
    source_label: str | None = None
    relation: str | None = None
    target_memory_id: str | None = None
    target_path: str | None = None
    target_label: str | None = None
    confidence: str | None = None
    distance: int | None = Field(default=None, ge=1, le=6)


class RecallCoverage(StrictOutput):
    markdown_available: bool = False
    artifact_lexical_available: bool = False
    artifact_semantic_available: bool = False
    artifact_semantic_lag: int = Field(default=0, ge=0)
    observed_from: str | None = None
    observed_to: str | None = None
    history_complete: bool | None = None
    eligible_artifacts: int = Field(default=0, ge=0)
    indexed_artifacts: int = Field(default=0, ge=0)
    excluded_artifacts: int = Field(default=0, ge=0)
    empty_artifacts: int = Field(default=0, ge=0)
    failed_artifacts: int = Field(default=0, ge=0)
    missing_absolute_time: int = Field(default=0, ge=0)


class RecallExecutionState(StrictOutput):
    execution: Literal["complete", "partial", "failed"] = "complete"
    completed_providers: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    coverage: RecallCoverage = Field(default_factory=RecallCoverage)


class RecallResponse(StrictOutput):
    # This state travels in the private worker envelope, not the V1 wire schema.
    _execution_state: RecallExecutionState = PrivateAttr(default_factory=RecallExecutionState)
    _diagnostics: dict[str, Any] = PrivateAttr(default_factory=dict)
    status: Literal["answered", "no_answer"]
    intent: Literal["exact", "relationship", "search"]
    query: str
    evidence: list[RecallEvidence] = Field(default_factory=list)
    citations: list[RecallCitation] = Field(default_factory=list)
    relationships: list[RecallRelationship] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RecallResponseV2(StrictOutput):
    response_version: Literal["2"] = "2"
    execution: Literal["complete", "partial", "failed"]
    result_kind: Literal["exact", "ranked", "empty"]
    # The answer status of the first result, and the rule that set it. Both
    # are null when the recall failed. The decision is also null on a route
    # that does not use the answer rules.
    status: Literal["answered", "no_answer"] | None = None
    decision: str | None = None
    intent: Literal["exact", "relationship", "search"]
    query: str
    evidence: list[RecallEvidence] = Field(default_factory=list)
    citations: list[RecallCitation] = Field(default_factory=list)
    relationships: list[RecallRelationship] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    coverage: RecallCoverage = Field(default_factory=RecallCoverage)
    warnings: list[str] = Field(default_factory=list)


class RecallToolResponse(RootModel[RecallResponse | RecallResponseV2]):
    """Validate either flat wire contract without a framework result wrapper."""
    model_config = ConfigDict(json_schema_extra={"type": "object"})


class IndexParseError(StrictOutput):
    source_id: str
    path: str
    error: str


class SyncIndexResult(StrictOutput):
    snapshot: str
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    added: int = Field(ge=0)
    changed: int = Field(ge=0)
    unchanged: int = Field(ge=0)
    removed: int = Field(ge=0)
    parse_errors: list[IndexParseError] = Field(default_factory=list)
    elapsed_ms: float = Field(ge=0.0)


class ArtifactIndexResult(StrictOutput):
    snapshot: str
    change_counter: int = Field(ge=0)
    bursts: int = Field(ge=0)
    embedded_bursts: int = Field(ge=0)
    embedding_provider: str
    embedding_model: str
    embedding_fingerprint: str
    unchanged: bool = False
    embedded_updates: int = Field(default=0, ge=0)
    reused_bursts: int = Field(default=0, ge=0)
    removed_bursts: int = Field(default=0, ge=0)
    eligible_artifacts: int = Field(default=0, ge=0)
    indexed_artifacts: int = Field(default=0, ge=0)
    excluded_artifacts: int = Field(default=0, ge=0)
    empty_artifacts: int = Field(default=0, ge=0)
    failed_artifacts: int = Field(default=0, ge=0)
    missing_absolute_time: int = Field(default=0, ge=0)
    ann_backend: str = "exact"
    elapsed_ms: float = Field(ge=0.0)


class SyncResponse(StrictOutput):
    ok: bool
    generation_id: str | None = None
    graph_snapshot: str | None = None
    index: SyncIndexResult | None = None
    artifact_index: ArtifactIndexResult | None = None
    retention_removed_files: int = Field(
        default=0, ge=0,
        description="Derived files moved to retired-generations, not deleted memory.",
    )
    retention_removed_bytes: int = Field(default=0, ge=0)
    errors: list[str] = Field(default_factory=list)


class SyncJobResponse(StrictOutput):
    job_id: str
    state: Literal["queued", "running", "completed", "failed"]
    stage: str
    queued_at: str
    started_at: str | None = None
    finished_at: str | None = None
    deadline_at: str
    coalesced: bool = False
    pending_refresh: bool = False
    result: SyncResponse | None = None
    error: str | None = None


class MemoryUpsertResponse(StrictOutput):
    path: str
    memory_id: str
    sha256: str
    created: bool
    changed: bool
    indexed: bool = False


class CanonicalMemoryStatus(StrictOutput):
    source_id: str
    path: str
    available: bool
    writable: bool
    authority: Literal["canonical-markdown"]


class IndexStatus(StrictOutput):
    available: bool
    stale: bool = False
    reconciled_at: str | None = None
    generation_id: str | None = None
    path: str | None = None
    schema_version: int | None = None
    built_at: str | None = None
    memory_root: str | None = None
    memory_sources: list[str] = Field(default_factory=list)
    semantic_dimensions: int | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    ann_backend: str | None = None
    documents: int | None = Field(default=None, ge=0)
    chunks: int | None = Field(default=None, ge=0)
    byte_count: int = Field(default=0, ge=0)
    age_seconds: float | None = Field(default=None, ge=0.0)
    last_success_at: str | None = None
    last_failure_at: str | None = None


class ArtifactDatabaseStatus(StrictOutput):
    available: bool
    path: str
    schema_version: int | None = None
    integrity: str | None = None
    artifacts: int = Field(default=0, ge=0)
    active_artifacts: int = Field(default=0, ge=0)
    batches: int = Field(default=0, ge=0)
    fts_available: bool = False
    pending_distillations: int = Field(default=0, ge=0)
    change_counter: int = Field(default=0, ge=0)
    byte_count: int = Field(default=0, ge=0)
    last_success_at: str | None = None
    last_failure_at: str | None = None


class ArtifactVectorStatus(StrictOutput):
    available: bool
    stale: bool
    generation_id: str | None = None
    path: str | None = None
    change_counter: int | None = Field(default=None, ge=0)
    bursts: int = Field(default=0, ge=0)
    embedded_bursts: int = Field(default=0, ge=0)
    eligible_artifacts: int = Field(default=0, ge=0)
    indexed_artifacts: int = Field(default=0, ge=0)
    excluded_artifacts: int = Field(default=0, ge=0)
    empty_artifacts: int = Field(default=0, ge=0)
    failed_artifacts: int = Field(default=0, ge=0)
    missing_absolute_time: int = Field(default=0, ge=0)
    observed_from: str | None = None
    observed_to: str | None = None
    embedding_provider: str | None = None
    ann_backend: str | None = None
    byte_count: int = Field(default=0, ge=0)
    age_seconds: float | None = Field(default=None, ge=0.0)
    last_success_at: str | None = None
    last_failure_at: str | None = None


class GraphStatus(StrictOutput):
    """Health of the native note graph in the active generation."""

    available: bool
    stale: bool
    path: str
    nodes: int = Field(ge=0)
    edges: int = Field(ge=0)
    modified_ns: int | None = None
    age_seconds: float | None = Field(default=None, ge=0.0)
    build_mode: str | None = None
    index_snapshot: str | None = None
    generation_id: str | None = None
    last_success_at: str | None = None
    last_failure_at: str | None = None
    error: str | None = None
    provider_role: Literal["internal-graph-signal"]


class LogStreamStatus(StrictOutput):
    path: str
    exists: bool
    bytes: int = Field(ge=0)


class QueryLoggingStatus(StrictOutput):
    content_enabled: bool
    directory: str
    pending_events: int = Field(ge=0)
    pending_bytes: int = Field(ge=0)
    failed_events: int = Field(ge=0)
    last_error: str | None = None
    worker_failed_events: int = Field(default=0, ge=0)
    last_worker_error: str | None = None


class LoggingStatus(StrictOutput):
    enabled: bool
    directory: str
    writable: bool
    streams: dict[str, LogStreamStatus] = Field(default_factory=dict)
    last_error: str | None = None
    query_log: QueryLoggingStatus | None = None


class RuntimeStatus(StrictOutput):
    python: str
    mcp: str
    mcp_supported: bool


class MemoryQualityStatus(StrictOutput):
    available: bool
    notes: int = Field(default=0, ge=0)
    current_schema_notes: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    issue_counts: dict[str, int] = Field(default_factory=dict)


class GenerationStatus(StrictOutput):
    available: bool
    consistent: bool
    generation_id: str | None = None
    published_at: str | None = None
    manifest_path: str | None = None
    age_seconds: float | None = Field(default=None, ge=0.0)
    last_success_at: str | None = None
    last_failure_at: str | None = None
    last_failure_layer: str | None = None
    storage_bytes: int = Field(default=0, ge=0)
    storage_growth_bytes: int = 0
    verified_generations: int = Field(default=0, ge=0)
    last_good_available: bool = False


class StatusResponse(StrictOutput):
    ok: bool
    canonical_memory_root: CanonicalMemoryStatus
    retrieval_sources: list[CanonicalMemoryStatus] = Field(default_factory=list)
    index: IndexStatus
    artifact_database: ArtifactDatabaseStatus
    artifact_vector: ArtifactVectorStatus
    graph: GraphStatus
    generation: GenerationStatus
    logging: LoggingStatus
    runtime: RuntimeStatus
    memory_quality: MemoryQualityStatus = Field(
        default_factory=lambda: MemoryQualityStatus(available=False)
    )
    checked_at: str
    sync_job: SyncJobResponse | None = None
