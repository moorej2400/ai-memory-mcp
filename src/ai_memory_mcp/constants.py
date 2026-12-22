"""Standard committed defaults and limits for AI Memory MCP."""

from __future__ import annotations

# --- Identity & server ---
PRIMARY_SOURCE_ID = "core"
MCP_HOST = "127.0.0.1"
MCP_PORT = 4334
DEFAULT_RESULT_LIMIT = 8
MAX_RESULT_LIMIT = 20
EXACT_NOTE_MAX_CHARS = 20_000
# Minimum trailing characters after an exact-note match before shifting the window.
EXACT_NOTE_MATCH_MARGIN_CHARS = 200
ENDPOINT_MAX_CHARS = 2_000

# --- Models & second-stage reranker ---
EMBEDDING_PROVIDER = "auto"
EMBEDDING_MODEL = "minishlab/potion-base-8M"
HASHED_SEMANTIC_DIMENSIONS = 1024
DEFAULT_RERANKER = "gte"
GTE_RERANKER_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
RERANK_DEPTH = 20
RERANK_MAX_DEPTH = 25
# Truncated at RERANK_MODEL_MAX_TOKENS by the tokenizer; ~4 chars per token.
RERANK_DOCUMENT_MAX_CHARS = 2000
RERANK_MODEL_MAX_TOKENS = 512
# Pair special tokens reserved by ModernBERT/CrossEncoder ([CLS], [SEP], [SEP] + margin).
RERANK_PAIR_SPECIAL_TOKENS = 4
MODEL_HOST_MODE = "auto"
MODEL_HOST_IDLE_SECONDS = 900.0
MODEL_HOST_TIMEOUT_SECONDS = 20.0

# --- Retrieval & ranking ---
RRF_K = 60
GRAPH_DEPTH = 2
CONTEXT_MAX_CHARS = 1500
# Overlap between consecutive chunks of one long Markdown block.
CHUNK_OVERLAP_CHARS = 140
CANDIDATE_MULTIPLIER = 8
CANDIDATE_MIN = 40
# Minimum raw FTS candidates checked on exact identifier lookups.
EXACT_ARTIFACT_SEARCH_MIN = 10
# Candidate multiplier for targeted raw artifact search on exact identifier lookups.
EXACT_ARTIFACT_SEARCH_MULTIPLIER = 2
# Maximum gap (seconds) for deduplicating identical raw messages by the same author.
RAW_DEDUP_WINDOW_SECONDS = 300.0
FUSION_SCORE_BLEND = 0.5
HASHED_SEMANTIC_WEIGHT = 0.5
# Share of the candidate window protected for each retrieval channel's top notes.
CHANNEL_QUOTA_SHARES = {"lexical": 0.4, "semantic": 0.4}
# A reranker corrects a weak semantic note, but it cannot find a note that is not in
# its window. Without a reranker, the window is the result list.
RERANK_QUOTA_SHARES = {"lexical": 0.2, "semantic": 0.7}
BM25_NOTE_WEIGHTS = (0.0, 4.0, 2.0, 1.0, 7.0)
BM25_ARTIFACT_WEIGHTS = (2.0, 1.0, 5.0, 1.0)
MAX_SLICES_PER_DOC = 3
STRONG_HIT_MIN_SCORE = 0.45
SEMANTIC_COVERAGE_MIN = 0.20
SEMANTIC_MARGIN_MIN = 0.35
FRESHNESS_CAP = 0.025
FRESHNESS_HALF_LIFE_DAYS = 180.0
REVIEW_OVERDUE_PENALTY = 0.03
RAW_LEAD_MIN_COVERAGE = 0.5
RAW_FRESHNESS_CAP = 0.03
RAW_CHAT_HALF_LIFE_DAYS = 30.0
RAW_MEETING_HALF_LIFE_DAYS = 90.0
SELF_ECHO_AUTHORS = ("ai-memory", "ai-memory-bot")
SELF_ECHO_TEXT_PREFIX = "[ai-memory-bot]"
# Bounded non-exact raw candidates appended alongside the full note window for reranking.
RERANK_EXTRA_RAW_MAX = DEFAULT_RESULT_LIMIT
# Thread excerpt window around a matched message or transcript cue (4 before, 8 after, 2h max gap).
EXCERPT_WINDOW_BEFORE = 4
EXCERPT_WINDOW_AFTER = 8
EXCERPT_MAX_GAP_SECONDS = 7200
# Anchors fetched per SQLite CTE batch when building artifact excerpts.
EXCERPT_ANCHOR_BATCH_SIZE = 100

# --- Workers, vector search, storage & logs ---
RECALL_TIMEOUT_SECONDS = 30.0
SYNC_TIMEOUT_SECONDS = 1800.0
RECALL_WORKERS = 2
RECALL_QUEUE_CAPACITY = 8
RECALL_WORKER_MAX_REQUESTS = 500
VECTOR_BLOCK_SIZE = 1024
VECTOR_MAX_VECTORS = 200_000
VECTOR_MAX_SECONDS = 8.0
ANN_CANDIDATE_LIMIT = 500
ARTIFACT_BATCH_MAX_BYTES = 256 * 1024 * 1024
GENERATION_RETENTION_COUNT = 2
GENERATION_LEASE_TTL_SECONDS = 86_400
INDEX_LOCK_TIMEOUT_SECONDS = 300.0
AUDIT_LOGGING_ENABLED = True
QUERY_LOG_CONTENT = False
AUDIT_LOG_MAX_BYTES = 25_000_000
AUDIT_LOCK_TIMEOUT_SECONDS = 10.0
