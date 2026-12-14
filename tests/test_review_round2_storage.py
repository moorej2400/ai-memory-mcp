"""Regression tests for the second review: storage, service, and CLI findings."""

from __future__ import annotations

import ctypes
import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

import ai_memory_mcp.generation as generation_module
import ai_memory_mcp.platform_paths as platform_paths
import ai_memory_mcp.service as service_module
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.cli import _format_bytes
from ai_memory_mcp.config import Settings
from ai_memory_mcp.generation import GenerationValidationError, load_current_generation
from ai_memory_mcp.recall_worker import _deserialize_settings, _serialize_settings
from ai_memory_mcp.service import MemoryService

DAY = 86_400.0


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Record.md").write_text(
        "---\nmemory_id: mem-round2-record\ntitle: Round two record\n"
        "status: active\n---\n\n# Round two record\n\nThe preface text.\n\n"
        "## Rotation Schedule\n\nThe rotation schedule runs every quarter.\n",
        encoding="utf-8",
    )
    settings = Settings(
        memory_root=vault,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "legacy-graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "raw" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "raw" / "objects",
        artifact_backup_dir=tmp_path / "backups",
        log_dir=tmp_path / "logs",
        **overrides,  # type: ignore[arg-type]
    )
    migrate_artifact_db(settings)
    return settings


def _publish(settings: Settings, count: int) -> list[str]:
    service = MemoryService(settings)
    published = []
    note = settings.memory_root / "Record.md"
    for index in range(count):
        note.write_text(
            note.read_text(encoding="utf-8") + f"\nGeneration {index}.\n",
            encoding="utf-8",
        )
        result = service.sync()
        assert result.ok is True, result.errors
        published.append(str(result.generation_id))
    return published


@pytest.fixture()
def fake_trash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    trash = tmp_path / "fake-trash"
    monkeypatch.setattr(platform_paths, "trash_directory", lambda: trash)
    monkeypatch.setattr(platform_paths, "MACOS", False)
    monkeypatch.setattr(platform_paths, "WINDOWS", False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "share"))
    return trash


def _all_files(root: Path) -> set[str]:
    return {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not path.name.startswith(".generation-lease-")
    }


def _deny_reads(monkeypatch: pytest.MonkeyPatch, predicate) -> None:
    original = Path.read_text

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        if predicate(self):
            raise PermissionError("synthetic sharing violation")
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", read_text)


# --------------------------------------------------------------------------
# Finding 8: a transient read error on a graph or a manifest aborts the prune.


def test_locked_graph_raises_validation_error_instead_of_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    generation = load_current_generation(settings)
    assert generation is not None
    _deny_reads(monkeypatch, lambda path: path.name.startswith("graph-"))

    with pytest.raises(GenerationValidationError):
        generation_module._valid_generation_components(settings, generation)


def test_corrupt_graph_content_is_still_a_definite_defect(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    generation = load_current_generation(settings)
    assert generation is not None
    graph = settings.state_dir / generation["graph_snapshot"]
    graph.write_text("{not json", encoding="utf-8")

    assert generation_module._valid_generation_components(settings, generation) is False


def test_prune_aborts_when_a_graph_read_is_denied(
    tmp_path: Path,
    fake_trash: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import PruneAborted, prune_generations

    settings = _settings(tmp_path)
    published = _publish(settings, 3)
    before = _all_files(settings.state_dir)
    last_good = json.loads(
        (settings.state_dir / f"generation-{published[1]}.json").read_text(
            encoding="utf-8"
        )
    )
    _deny_reads(monkeypatch, lambda path: path.name == last_good["graph_snapshot"])

    with pytest.raises(PruneAborted):
        prune_generations(settings, apply=True, now=time.time() + 30 * DAY)
    assert _all_files(settings.state_dir) == before
    assert not fake_trash.exists()


def test_prune_aborts_when_a_manifest_read_is_denied(
    tmp_path: Path,
    fake_trash: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai_memory_mcp.generation_prune import PruneAborted, prune_generations

    settings = _settings(tmp_path)
    published = _publish(settings, 3)
    before = _all_files(settings.state_dir)
    locked = f"generation-{published[1]}.json"
    _deny_reads(monkeypatch, lambda path: path.name == locked)

    with pytest.raises(PruneAborted):
        prune_generations(settings, apply=True, now=time.time() + 30 * DAY)
    assert _all_files(settings.state_dir) == before
    assert not fake_trash.exists()


def test_retention_defers_when_a_manifest_read_is_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    published = _publish(settings, 2)
    locked = f"generation-{published[0]}.json"
    _deny_reads(monkeypatch, lambda path: path.name == locked)

    result = generation_module._retire_old_generations(
        settings, legacy_keep=set(), legacy_candidates=set()
    )
    assert result["deferred"] is True
    assert result["removed_files"] == 0


# --------------------------------------------------------------------------
# Finding 9: recall evidence and citations carry the slice fields.


def test_recall_response_copies_slice_fields_from_the_search_hit(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    service = MemoryService(settings)

    response = service.recall("rotation schedule every quarter")

    assert response.evidence and response.citations
    hits = {
        (hit.memory_id, hit.slice_id): hit
        for hit in service.engine.search(
            "rotation schedule every quarter", limit=20
        ).results
    }
    target = next(
        item for item in response.evidence if item.heading == "Rotation Schedule"
    )
    assert target.slice_id
    assert target.slice_sha256
    assert target.line_start > 0
    assert target.line_end >= target.line_start
    source = hits[(target.memory_id, target.slice_id)]
    for name in service_module._SLICE_FIELDS:
        assert getattr(target, name) == getattr(source, name)
    citation = response.citations[response.evidence.index(target)]
    for name in service_module._SLICE_FIELDS:
        assert getattr(citation, name) == getattr(target, name)


# --------------------------------------------------------------------------
# Finding 14: only confirmed schema results are cached.


def test_transient_schema_check_error_is_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    _publish(settings, 1)
    generation = load_current_generation(settings)
    assert generation is not None
    markdown = settings.state_dir / generation["markdown_snapshot"]
    service = MemoryService(settings)
    real_connect = sqlite3.connect
    calls = {"locked": True}

    def flaky_connect(target: object, *args: object, **kwargs: object):
        if calls["locked"] and markdown.name in str(target):
            raise sqlite3.OperationalError("database is locked")
        return real_connect(target, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite3, "connect", flaky_connect)
    assert service._markdown_schema_current(markdown) is False
    assert markdown not in service._markdown_schema_checks

    calls["locked"] = False
    assert service._markdown_schema_current(markdown) is True
    assert service._markdown_schema_checks[markdown] is True


def test_confirmed_schema_mismatch_is_cached(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    old = tmp_path / "index-old.sqlite"
    with sqlite3.connect(old) as connection:
        connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        connection.execute("INSERT INTO metadata VALUES ('schema_version', '11')")
    connection.close()
    service = MemoryService(settings)

    assert service._markdown_schema_current(old) is False
    assert service._markdown_schema_checks[old] is False


# --------------------------------------------------------------------------
# Nit 22: byte formatting and worker settings types.


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "0 B"),
        (500, "500 B"),
        (1023, "1023 B"),
        (1024, "1.00 KiB"),
        (1536, "1.50 KiB"),
        (5 * 1024 * 1024, "5.00 MiB"),
    ],
)
def test_format_bytes_prints_small_counts_in_bytes(count: int, expected: str) -> None:
    assert _format_bytes(count) == expected


def test_worker_settings_keep_self_echo_authors_as_a_tuple(tmp_path: Path) -> None:
    settings = _settings(tmp_path, self_echo_authors=("bot-one", "bot-two"))
    payload = json.loads(json.dumps(_serialize_settings(settings)))

    restored = _deserialize_settings(payload)

    assert restored.self_echo_authors == ("bot-one", "bot-two")
    assert isinstance(restored.self_echo_authors, tuple)
    assert restored == settings


# --------------------------------------------------------------------------
# Nit 23: Windows access denied means that the process exists.


class _FakeKernel32:
    def __init__(self, *, handle: int, exit_code: int = 259) -> None:
        self.handle = handle
        self.exit_code = exit_code
        self.closed: list[int] = []

    def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:  # noqa: N802
        return self.handle

    def GetExitCodeProcess(self, handle: int, reference: object) -> int:  # noqa: N802
        target = reference._obj  # type: ignore[attr-defined]
        assert isinstance(target, ctypes.c_ulong)
        target.value = self.exit_code
        return 1

    def CloseHandle(self, handle: int) -> int:  # noqa: N802
        self.closed.append(handle)
        return 1


@pytest.mark.parametrize(
    ("last_error", "expected"),
    [
        (5, True),  # ERROR_ACCESS_DENIED: the process runs as another user.
        (87, False),  # ERROR_INVALID_PARAMETER: no such process.
        (0, False),
    ],
)
def test_windows_open_process_access_denied_means_running(
    monkeypatch: pytest.MonkeyPatch,
    last_error: int,
    expected: bool,
) -> None:
    kernel32 = _FakeKernel32(handle=0)
    monkeypatch.setattr(platform_paths, "WINDOWS", True)
    monkeypatch.setattr(platform_paths, "_kernel32", lambda: kernel32)
    monkeypatch.setattr(platform_paths, "_windows_last_error", lambda: last_error)
    monkeypatch.setattr(os, "kill", lambda *_args: pytest.fail("os.kill called"))

    assert platform_paths.pid_is_running(4321) is expected
    assert kernel32.closed == []
