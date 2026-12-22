"""The MCP benchmark server gets its model selection from the benchmark settings."""

from __future__ import annotations

from pathlib import Path

import pytest

import json

from ai_memory_mcp.config import Settings
from ai_memory_mcp.real_world_benchmark import _mcp_server_parameters
from ai_memory_mcp.recall_worker import _deserialize_settings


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
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "other"))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(tmp_path / "other-data"))
    params = _mcp_server_parameters(_settings(tmp_path))
    assert not any(key.startswith("AI_MEMORY_") for key in params.env or {})
    assert "--settings-json" in params.args
    config_path = Path(params.args[params.args.index("--settings-json") + 1])
    loaded = _deserialize_settings(json.loads(config_path.read_text(encoding="utf-8")))
    assert loaded.reranker == "none"
    assert loaded.reranker_model == ""
    assert loaded.rerank_depth == 20
    assert loaded.model_host == "off"
    assert loaded.model_host_idle_seconds == 900.0
    assert loaded.model_host_timeout_seconds == 20.0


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
    params = _mcp_server_parameters(settings)
    config_path = Path(params.args[params.args.index("--settings-json") + 1])
    loaded = _deserialize_settings(json.loads(config_path.read_text(encoding="utf-8")))
    assert loaded.reranker == "gte"
    assert loaded.reranker_model == "org/benchmark-model"
    assert loaded.rerank_depth == 12
    assert loaded.model_host == "auto"


def test_environment_round_trips_through_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, reranker="gte", rerank_depth=12, model_host="auto")
    params = _mcp_server_parameters(settings)
    config_path = Path(params.args[params.args.index("--settings-json") + 1])
    loaded = _deserialize_settings(json.loads(config_path.read_text(encoding="utf-8")))
    assert (loaded.reranker, loaded.rerank_depth, loaded.model_host) == ("gte", 12, "auto")
    assert loaded.model_host_idle_seconds == settings.model_host_idle_seconds
    assert loaded.model_host_timeout_seconds == settings.model_host_timeout_seconds
