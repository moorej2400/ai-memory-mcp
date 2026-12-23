"""The names and the cache keys that the check runner, the quick program, and the hook share."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

# The benchmarks remove names that start with AI_MEMORY_ from the environment of child processes.
PREFIX = "CHECK_RUNNER_"
LANE = PREFIX + "LANE_ID"
LOCK_FILE = PREFIX + "MODEL_LOCK_PATH"
STATS_DIR = PREFIX + "STATS_DIR"
PID_DIR = PREFIX + "PID_DIR"
SABOTAGE = PREFIX + "SABOTAGE"
# The score cache is on only when a process has the database and the fingerprint.
CACHE_DB = PREFIX + "SCORE_CACHE_DB"
CACHE_FINGERPRINT = PREFIX + "SCORE_CACHE_FP"
CACHE_HIT_LOG_DIR = PREFIX + "SCORE_CACHE_LOG_DIR"

_PACKAGES = ("torch", "transformers", "tokenizers", "sentence-transformers")


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_fingerprint() -> str:
    """Hash the model files, the reranker code, the package versions, the device, and the machine."""
    from ai_memory_mcp import rerank

    model_dir = Path(rerank._resolve_cached_model_path(rerank.DEFAULT_GTE_MODEL))
    model_files = sorted(path for path in model_dir.rglob("*") if path.is_file() and "onnx" not in path.parts)
    device, model_options = rerank._selected_device_and_kwargs(None)
    return _hash_json([
        [(str(path.relative_to(model_dir)), _hash_file(path)) for path in model_files],
        _hash_file(Path(rerank.__file__)),
        [(name, importlib.metadata.version(name)) for name in _PACKAGES],
        [device, str(model_options), platform.machine(), platform.processor(), platform.platform()],
    ])


def score_key(fingerprint: str, reranker: Any, query: str, documents: list[str]) -> str:
    """Hash all inputs of one score call. So the database never holds text."""
    model = [reranker.model_name, reranker.max_length, reranker.device]
    return _hash_json([fingerprint, model, query, documents])
