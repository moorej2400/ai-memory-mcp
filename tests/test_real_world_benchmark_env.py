"""The MCP benchmark server gets its model selection from the benchmark settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.config import Settings
from ai_memory_mcp.real_world_benchmark import _mcp_environment


def _settings(root: Path, **overrides) -> Settings:
    values = dict(
        memory_root=root / "vault",
        state_dir=root / "state",
        graph_path=root / "graph.json",
        artifact_db=root / "artifacts.sqlite3",
        artifact_objects_dir=root / "objects",
        artifact_backup_dir=root / "backups",
    )
    values.update(overrides)
    return Settings(**values)


def test_ambient_reranker_and_model_host_do_not_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AI_MEMORY_RERANKER", "qwen")
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", "org/ambient-model")
    monkeypatch.setenv("AI_MEMORY_RERANK_DEPTH", "7")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST", "auto")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST_IDLE_SECONDS", "11")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS", "2")
    environment = _mcp_environment(_settings(tmp_path))
    assert environment["AI_MEMORY_RERANKER"] == "none"
    assert environment["AI_MEMORY_RERANKER_MODEL"] == ""
    assert environment["AI_MEMORY_RERANK_DEPTH"] == "20"
    assert environment["AI_MEMORY_MODEL_HOST"] == "off"
    assert float(environment["AI_MEMORY_MODEL_HOST_IDLE_SECONDS"]) == 900.0
    assert float(environment["AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS"]) == 20.0


def test_configured_reranker_reaches_the_server(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        reranker="gte",
        reranker_model="org/benchmark-model",
        rerank_depth=12,
        model_host="auto",
        model_host_idle_seconds=60.0,
        model_host_timeout_seconds=5.0,
    )
    environment = _mcp_environment(settings)
    assert environment["AI_MEMORY_RERANKER"] == "gte"
    assert environment["AI_MEMORY_RERANKER_MODEL"] == "org/benchmark-model"
    assert environment["AI_MEMORY_RERANK_DEPTH"] == "12"
    assert environment["AI_MEMORY_MODEL_HOST"] == "auto"


def test_environment_round_trips_through_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, reranker="gte", rerank_depth=12, model_host="auto")
    for name, value in _mcp_environment(settings).items():
        if name.startswith("AI_MEMORY_"):
            monkeypatch.setenv(name, value)
    loaded = Settings.from_env()
    assert (loaded.reranker, loaded.rerank_depth, loaded.model_host) == ("gte", 12, "auto")
    assert loaded.model_host_idle_seconds == settings.model_host_idle_seconds
    assert loaded.model_host_timeout_seconds == settings.model_host_timeout_seconds
