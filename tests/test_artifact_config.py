from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp import constants
from ai_memory_mcp.config import Settings


def test_internal_paths_follow_the_memory_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    settings = Settings.from_env()
    data_root = root / ".ai-memory"
    assert settings.data_root == data_root
    assert settings.state_dir == data_root / "indexes"
    assert settings.resolved_log_dir == data_root / "logs"
    assert settings.artifact_db == data_root / "raw" / "artifacts.sqlite3"
    assert settings.artifact_objects_dir == data_root / "raw" / "objects"
    assert settings.artifact_backup_dir == data_root / "backups"
    assert settings.migration_dir == data_root / "migration"
    assert settings.provider_state_dir == data_root / "provider-state"
    assert settings.graph_path == (
        data_root
        / "provider-state"
        / "graphify"
        / "corpora"
        / "ai-memory"
        / "graphify-out"
        / "graph.json"
    )
    assert settings.reranker == constants.DEFAULT_RERANKER == "gte"
    assert settings.model_host == constants.MODEL_HOST_MODE == "auto"
    assert constants.ARTIFACT_BATCH_MAX_BYTES == 268_435_456


def test_data_dir_relocates_all_internal_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    data = tmp_path / "external-data"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(data))
    settings = Settings.from_env()
    assert settings.data_root == data
    assert settings.state_dir == data / "indexes"
    assert settings.resolved_log_dir == data / "logs"
    assert settings.artifact_db == data / "raw" / "artifacts.sqlite3"
    assert settings.artifact_objects_dir == data / "raw" / "objects"
    assert settings.artifact_backup_dir == data / "backups"
    assert settings.migration_dir == data / "migration"
    assert settings.provider_state_dir == data / "provider-state"


@pytest.mark.parametrize(
    "name",
    [
        "AI_MEMORY_MCP_STATE_DIR",
        "AI_MEMORY_LOG_DIR",
        "AI_MEMORY_ARTIFACT_DB",
        "AI_MEMORY_ARTIFACT_OBJECTS_DIR",
        "AI_MEMORY_ARTIFACT_BACKUP_DIR",
        "AI_MEMORY_DIR",
    ],
)
def test_removed_path_setting_stops_when_different_from_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    root = tmp_path / "vault"
    other = tmp_path / "custom-location" / "custom-artifacts.sqlite3"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv(name, str(other))
    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()
    message = str(exc_info.value)
    assert name in message
    assert str(other) in message
    assert "AI_MEMORY_DATA_DIR" in message
    assert "raw/artifacts.sqlite3" in message
    assert "docs/configuration.md" in message


def test_legacy_graph_paths_warn_and_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_GRAPHIFY_STATE_DIR", str(tmp_path / "old-graphify"))
    monkeypatch.setenv("AI_MEMORY_GRAPH_PATH", str(tmp_path / "old-graph.json"))
    settings = Settings.from_env()
    assert settings.data_root == root / ".ai-memory"
    stderr_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    assert "AI_MEMORY_GRAPHIFY_STATE_DIR" in stderr_lines[0]
    assert "AI_MEMORY_GRAPH_PATH" in stderr_lines[0]
    assert "no effect" in stderr_lines[0]


def test_primary_source_id_stops_when_not_core_and_continues_when_core(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_PRIMARY_SOURCE_ID", "notes")
    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()
    message = str(exc_info.value)
    assert "AI_MEMORY_PRIMARY_SOURCE_ID" in message
    assert "PRIMARY_SOURCE_ID" in message
    assert "constants.py" in message

    monkeypatch.setenv("AI_MEMORY_PRIMARY_SOURCE_ID", "core")
    settings = Settings.from_env()
    assert settings.primary_source_id == "core"
    assert capsys.readouterr().err == ""


def test_multiple_removed_settings_report_all_in_one_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    external = tmp_path / "shared-data"
    personal = tmp_path / "personal"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", "{}")
    monkeypatch.setenv("AI_MEMORY_MCP_STATE_DIR", str(external / "indexes"))
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_DB", str(external / "raw" / "legacy.sqlite3"))
    monkeypatch.setenv("AI_MEMORY_PERSONAL_DIR", str(personal))
    monkeypatch.setenv("AI_MEMORY_PRIMARY_SOURCE_ID", "custom")
    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()
    message = str(exc_info.value)
    for name in (
        "AI_MEMORY_MCP_STATE_DIR",
        "AI_MEMORY_ARTIFACT_DB",
        "AI_MEMORY_PERSONAL_DIR",
        "AI_MEMORY_PRIMARY_SOURCE_ID",
    ):
        assert name in message
    assert "AI_MEMORY_DATA_DIR" in message
    assert "raw/artifacts.sqlite3" in message
    assert "stop the server" in message
    assert "back it up" in message
    assert "docs/configuration.md" in message


def test_archive_sources_stops_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_ARCHIVE_SOURCES", "legacy-archive")
    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()
    message = str(exc_info.value)
    assert "AI_MEMORY_ARCHIVE_SOURCES" in message
    assert "AI_MEMORY_RETRIEVAL_SOURCES" in message


def test_data_dir_rejects_equal_or_visible_subdir_of_source_but_allows_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    extra = tmp_path / "extra"
    root.mkdir()
    extra.mkdir()
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", f'{{"extra": "{extra.as_posix()}"}}')

    for bad in (root, root / "data", extra, extra / "data"):
        monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(bad))
        with pytest.raises(ValueError, match="AI_MEMORY_DATA_DIR"):
            Settings.from_env()

    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(root / ".hidden" / "data"))
    settings = Settings.from_env()
    assert settings.data_root == root / ".hidden" / "data"


def test_relative_and_whitespace_paths_are_normalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", "  vault  ")
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", "   ")
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", '{"extra": "  extra-notes  "}')
    settings = Settings.from_env()
    assert settings.memory_root == tmp_path / "vault"
    assert settings.data_root == tmp_path / "vault" / ".ai-memory"
    assert settings.retrieval_sources[0].root == tmp_path / "extra-notes"
    assert settings.artifact_db.is_absolute()
    assert settings.resolved_log_dir.is_absolute()


def test_unknown_and_misspelled_settings_warn_once_and_known_vars_do_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_PRIVATE_REPOSITORY_TERMS", "acme")
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_EVAL_CASES", "[]")
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_COMMAND", "ai-memory-artifact")
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_TIMEOUT_MS", "120000")
    monkeypatch.setenv("AI_MEMORY_WORK_DR", str(root))
    Settings.from_env()
    stderr_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    assert "AI_MEMORY_WORK_DR" in stderr_lines[0]
    assert "no effect" in stderr_lines[0]
    assert "can be removed" in stderr_lines[0]
    for known in (
        "AI_MEMORY_PRIVATE_REPOSITORY_TERMS",
        "AI_MEMORY_RETRIEVAL_EVAL_CASES",
        "AI_MEMORY_ARTIFACT_COMMAND",
        "AI_MEMORY_ARTIFACT_TIMEOUT_MS",
    ):
        assert known not in stderr_lines[0]


def test_removed_path_setting_continues_when_matching_new_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    data = tmp_path / "data"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.setenv("AI_MEMORY_DATA_DIR", str(data))
    monkeypatch.setenv("AI_MEMORY_MCP_STATE_DIR", str(data / "indexes"))
    monkeypatch.setenv("AI_MEMORY_LOG_DIR", str(data / "logs"))
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_DB", str(data / "raw" / "artifacts.sqlite3"))
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_OBJECTS_DIR", str(data / "raw" / "objects"))
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_BACKUP_DIR", str(data / "backups"))
    monkeypatch.setenv("AI_MEMORY_DIR", str(root))
    settings = Settings.from_env()
    assert settings.data_root == data
    assert settings.artifact_db == data / "raw" / "artifacts.sqlite3"


def test_removed_personal_dir_stops_unless_already_in_retrieval_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "vault"
    personal = tmp_path / "personal"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.setenv("AI_MEMORY_RETRIEVAL_SOURCES", "{}")
    monkeypatch.setenv("AI_MEMORY_PERSONAL_DIR", str(personal))
    with pytest.raises(ValueError, match="AI_MEMORY_PERSONAL_DIR"):
        Settings.from_env()
    monkeypatch.setenv(
        "AI_MEMORY_RETRIEVAL_SOURCES",
        f'{{"personal": "{personal.as_posix()}"}}',
    )
    settings = Settings.from_env()
    assert [source.root for source in settings.retrieval_sources] == [personal]


def test_removed_tuning_settings_emit_one_warning_and_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "vault"
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(root))
    monkeypatch.delenv("AI_MEMORY_DATA_DIR", raising=False)
    monkeypatch.setenv("AI_MEMORY_RERANKER", "none")
    monkeypatch.setenv("AI_MEMORY_RERANK_DEPTH", "7")
    monkeypatch.setenv("AI_MEMORY_ARTIFACT_BATCH_MAX_BYTES", "1024")
    settings = Settings.from_env()
    # Removed tuning settings do not take effect.
    assert settings.reranker == "gte"
    assert settings.rerank_depth == constants.RERANK_DEPTH
    stderr_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    assert "AI_MEMORY_ARTIFACT_BATCH_MAX_BYTES" in stderr_lines[0]
    assert "AI_MEMORY_RERANKER" in stderr_lines[0]
    assert "AI_MEMORY_RERANK_DEPTH" in stderr_lines[0]
    assert "no effect" in stderr_lines[0]
    assert "can be removed" in stderr_lines[0]
