from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ai_memory_mcp.config import Settings
from ai_memory_mcp.models import RecallCitation, RecallEvidence
from ai_memory_mcp.recall_worker import (
    RESPONSE_SCHEMA_VERSION,
    WorkerDeadlineExceeded,
    WorkerCancelled,
    WorkerQueueFull,
    _WarmWorker,
    _archive_worker_generation_leases,
    _close_pools,
    _pool_for,
    _serialize_settings,
    recall_in_worker,
)
from ai_memory_mcp.server import create_server
from ai_memory_mcp.service import MemoryService


def _process_exists(process_id: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {process_id}", "/FO", "CSV", "/NH"],
            check=False,
            capture_output=True,
            text=True,
        )
        return f'"{process_id}"' in result.stdout
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    return True


def test_public_tool_surface_is_small_and_stable(
    benchmark_settings: Settings,
) -> None:
    server = create_server(benchmark_settings)
    tools = {
        tool.name: tool for tool in server._tool_manager.list_tools()
    }
    assert set(tools) == {
        "memory_recall",
        "memory_read",
        "memory_remember",
        "memory_feedback",
        "memory_briefing",
        "memory_artifact_read",
        "memory_upsert",
        "memory_sync",
        "memory_sync_status",
        "memory_status",
    }
    assert tools["memory_recall"].annotations.readOnlyHint is True
    assert tools["memory_read"].annotations.readOnlyHint is True
    assert tools["memory_briefing"].annotations.readOnlyHint is True
    assert tools["memory_remember"].annotations.readOnlyHint is False
    assert tools["memory_feedback"].annotations.readOnlyHint is False
    assert tools["memory_artifact_read"].annotations.readOnlyHint is True
    assert tools["memory_artifact_read"].annotations.idempotentHint is True
    assert tools["memory_upsert"].annotations.readOnlyHint is False
    assert tools["memory_upsert"].annotations.destructiveHint is False
    assert tools["memory_upsert"].annotations.idempotentHint is True
    assert tools["memory_status"].annotations.readOnlyHint is True
    assert tools["memory_sync"].annotations.readOnlyHint is False
    output_schema = tools["memory_recall"].output_schema
    assert output_schema["properties"]["response_version"]["const"] == "3"
    assert not {"result", "status", "decision"} & set(output_schema["properties"])
    assert tools["memory_recall"].parameters["properties"]["limit"]["maximum"] == 20
    assert "response_version" not in tools["memory_recall"].parameters["properties"]
    assert {
        "source_label",
        "source_instance",
        "artifact_kind",
        "author_name",
        "conversation",
        "date_from",
        "date_to",
    } <= set(tools["memory_recall"].parameters["properties"])
    assert (
        tools["memory_artifact_read"].parameters["properties"]["limit"]["maximum"]
        == 200
    )
    assert set(tools["memory_sync"].parameters["properties"]) == {"wait_seconds"}
    assert "compact" in tools["memory_status"].parameters["properties"]
    assert "artifact_uri" in tools["memory_artifact_read"].parameters["properties"]
    assert "derived indexes" in tools["memory_sync"].description
    assert "artifact data changes" in tools["memory_sync"].description
    assert "artifact data changes" in server.instructions
    assert "memory_upsert" in server.instructions


def test_warm_worker_pool_reuses_process(
    benchmark_settings: Settings,
) -> None:
    pool = _pool_for(benchmark_settings)
    before = [worker.process.pid for worker in list(pool.available.queue)]
    try:
        for _ in range(2):
            response = recall_in_worker(
                benchmark_settings,
                {"query": "ALPHA-142", "limit": 1},
            )
            assert response.evidence
        after_workers = list(pool.available.queue)
        assert [worker.process.pid for worker in after_workers] == before
        assert sum(worker.request_count for worker in after_workers) >= 2
    finally:
        _close_pools()


@pytest.mark.parametrize("replace_exited_child", [False, True])
def test_the_worker_returns_the_full_response(benchmark_settings, replace_exited_child):
    request = {
        "settings": _serialize_settings(benchmark_settings),
        "arguments": {"query": "ALPHA-142", "limit": 1},
        "request_id": "worker-response",
        "response_schema_version": RESPONSE_SCHEMA_VERSION,
    }
    try:
        pool = _pool_for(benchmark_settings)
        if replace_exited_child:
            for worker in list(pool.available.queue):
                worker.process.terminate()
                worker.process.wait(timeout=5)
        output = pool.request(
            json.dumps(request).encode(), benchmark_settings.recall_timeout_seconds,
        )
    finally:
        _close_pools()
    payload = json.loads(output)
    assert payload["status"] == "ok"
    assert payload["request_id"] == request["request_id"]
    RecallEvidence.model_validate(payload["result"]["evidence"][0])
    RecallCitation.model_validate(payload["result"]["citations"][0])


@pytest.mark.parametrize("version", (None, 2))
def test_a_server_from_an_earlier_version_gets_a_restart_message(benchmark_settings, version):
    # The server process keeps its old code after an update. Its request names
    # an earlier response schema, or none.
    request = {
        "settings": _serialize_settings(benchmark_settings),
        "arguments": {"query": "ALPHA-142", "limit": 1},
    }
    if version is not None:
        request["response_schema_version"] = version
    try:
        output = _pool_for(benchmark_settings).request(
            json.dumps(request).encode(), benchmark_settings.recall_timeout_seconds,
        )
    finally:
        _close_pools()
    payload = json.loads(output)
    assert payload["status"] == "error"
    assert "Restart the MCP server" in payload["message"]


def test_worker_pool_reports_cold_and_warm_timing(
    benchmark_settings: Settings,
) -> None:
    settings = replace(benchmark_settings, recall_worker_count=1)
    pool = _pool_for(settings)
    first: dict[str, object] = {}
    second: dict[str, object] = {}
    try:
        recall_in_worker(
            settings,
            {"query": "ALPHA-142", "limit": 1},
            timing=first,
        )
        recall_in_worker(
            settings,
            {"query": "ALPHA-142", "limit": 1},
            timing=second,
        )
    finally:
        _close_pools()

    assert first["outcome"] == second["outcome"] == "complete"
    assert first["cold"] is True
    assert second["cold"] is False
    assert float(first["queue_ms"]) >= 0
    assert float(first["worker_ms"]) > 0
    assert float(first["total_ms"]) >= float(first["worker_ms"])


def test_worker_pool_rejects_work_beyond_queue_capacity(
    benchmark_settings: Settings,
) -> None:
    settings = replace(
        benchmark_settings,
        recall_worker_count=1,
        recall_queue_capacity=0,
    )
    pool = _pool_for(settings)
    timing: dict[str, object] = {}
    assert pool.capacity.acquire(blocking=False)
    try:
        with pytest.raises(WorkerQueueFull):
            pool.request(b"{}", 1.0, timing=timing)
    finally:
        pool.capacity.release()
        _close_pools()
    assert timing["outcome"] == "queue_full"


def test_cancellation_replaces_the_assigned_worker(
    benchmark_settings: Settings,
) -> None:
    settings = replace(
        benchmark_settings,
        recall_worker_count=1,
        recall_queue_capacity=1,
    )
    pool = _pool_for(settings)
    original = pool.available.get_nowait()
    original.process.terminate()
    original.process.wait(timeout=2)
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    pool.available.put(_WarmWorker(process=sleeper))
    cancelled = threading.Event()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(pool.request, b"{}", 10.0, cancelled)
            time.sleep(0.05)
            cancelled.set()
            with pytest.raises(WorkerCancelled):
                future.result(timeout=2)
        assert not _process_exists(sleeper.pid)
        replacement = pool.available.get_nowait()
        assert replacement.process.poll() is None
        pool.available.put(replacement)
    finally:
        _close_pools()


def test_serialized_stdio_request_uses_real_server_process(
    benchmark_settings: Settings,
) -> None:
    environment = dict(os.environ)
    environment.update(
        {
            "AI_MEMORY_WORK_DIR": str(benchmark_settings.memory_root),
            "AI_MEMORY_MCP_STATE_DIR": str(benchmark_settings.state_dir),
            "AI_MEMORY_GRAPH_PATH": str(benchmark_settings.graph_path),
            "AI_MEMORY_MCP_EMBEDDING_PROVIDER": "hashed",
            "AI_MEMORY_ARTIFACT_DB": str(benchmark_settings.artifact_db),
            "AI_MEMORY_ARTIFACT_OBJECTS_DIR": str(
                benchmark_settings.artifact_objects_dir
            ),
            "AI_MEMORY_ARTIFACT_BACKUP_DIR": str(
                benchmark_settings.artifact_backup_dir
            ),
            "AI_MEMORY_AUDIT_LOGGING": "false",
        }
    )

    async def call() -> None:
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "ai_memory_mcp.server", "--transport", "stdio"],
            env=environment,
        )
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool(
                    "memory_recall",
                    {"query": "ALPHA-142", "limit": 1},
                )
        assert result.isError is False
        assert result.structuredContent is not None
        assert result.structuredContent["response_version"] == "3"

    asyncio.run(call())


def test_tool_call_runs_full_retrieval_internally(
    benchmark_settings: Settings,
) -> None:
    server = create_server(benchmark_settings)

    async def call() -> dict:
        return await server._tool_manager.call_tool(
            "memory_recall",
            {
                "query": "What is the transient authentication retry policy "
                "for ALPHA-142?",
                "limit": 1,
            },
        )

    result = asyncio.run(call())
    assert result.response_version == "3"
    assert result.execution in {"complete", "partial"}
    assert result.result_kind == "ranked"
    assert result.evidence[0].memory_id == "mem-alpha-retry"
    assert result.citations[0].path.endswith("Retry Decision.md")
    assert result.intent == "search"


def test_the_response_holds_no_empty_optional_field(benchmark_settings: Settings) -> None:
    assert MemoryService(benchmark_settings).sync().ok
    manager = create_server(benchmark_settings)._tool_manager
    for query in ("ALPHA-142", "authentication retry policy"):
        result = asyncio.run(manager.call_tool("memory_recall", {"query": query}))
        payload = result.model_dump(mode="json")
        assert len(payload["evidence"]) == len(payload["citations"]) > 0
        for evidence, citation in zip(payload["evidence"], payload["citations"]):
            # A citation holds the source and the IDs that join it to its evidence.
            assert set(citation) <= {"memory_id", "slice_id", "path", "title"}
            assert all(citation.values())
            assert citation["memory_id"] == evidence["memory_id"]
            assert citation.get("slice_id") == evidence.get("slice_id")
            assert {"source_id", "heading", "text", "score"} <= set(evidence)
            zero = {"heading", "score", "segment_start"}
            assert all(value for name, value in evidence.items() if name not in zero)
        assert all(value for item in payload["relationships"] for value in item.values())


def test_a_position_of_zero_stays_in_the_response() -> None:
    evidence = RecallEvidence(
        memory_id="note", source_id="core", heading="", text="Text.", score=0.0, segment_start=0
    )
    payload = evidence.model_dump(mode="json")
    assert (payload["segment_start"], payload["heading"], payload["score"]) == (0, "", 0.0)
    assert "author_name" not in payload and "artifact_uri" not in payload
    # The omitted fields get their defaults when the server reads the worker result.
    assert RecallEvidence.model_validate(payload) == evidence


def test_memory_recall_returns_a_bounded_result_when_retrieval_stalls(
    benchmark_settings: Settings,
) -> None:
    server = create_server(
        replace(benchmark_settings, recall_timeout_seconds=0.01)
    )

    async def call() -> tuple[object, float]:
        started = time.perf_counter()
        result = await server._tool_manager.call_tool(
            "memory_recall",
            {"query": "bounded recall"},
        )
        elapsed = time.perf_counter() - started
        return result, elapsed

    result, elapsed = asyncio.run(call())

    assert elapsed < 2.0
    assert result.execution == "failed"
    assert result.result_kind == "empty"
    assert result.reason_codes == ["deadline_exceeded"]
    assert any("time limit" in warning for warning in result.warnings)


def test_date_arguments_cross_the_worker_json_boundary(
    benchmark_settings: Settings,
) -> None:
    server = create_server(benchmark_settings)

    async def call() -> object:
        return await server._tool_manager.call_tool(
            "memory_recall",
            {
                "query": "meeting notes",
                "date_from": "2026-01-01T12:00:00-05:00",
                "date_to": "2026-01-02T17:00:00Z",
            },
        )

    result = asyncio.run(call())
    assert result.response_version == "3"
    assert "deadline_exceeded" not in result.reason_codes


def test_artifact_only_recall_does_not_load_the_markdown_engine(
    benchmark_settings: Settings,
    monkeypatch,
) -> None:
    service = MemoryService(benchmark_settings)

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("Artifact-only recall must skip the Markdown engine.")

    monkeypatch.setattr(service, "_engine_for_generation", fail_if_loaded)

    with service._pin_recall_generation(artifact_only=True) as pinned:
        assert pinned.engine is None






def test_timeout_archives_the_dead_worker_generation_lease(tmp_path: Path) -> None:
    settings = Settings(
        memory_root=tmp_path / "vault",
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
    )
    settings.state_dir.mkdir(parents=True)
    lease = settings.state_dir / ".generation-lease-example-321-deadbeef.json"
    lease.write_text("{}\n", encoding="utf-8")

    moved = _archive_worker_generation_leases(settings, 321)

    assert moved == 1
    assert not lease.exists()
    assert (
        settings.state_dir / "retired-generation-leases" / lease.name
    ).is_file()




def test_sync_updates_only_the_derived_index(
    benchmark_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = replace(benchmark_settings, state_dir=tmp_path / "sync-state")
    from ai_memory_mcp import sync_worker

    class Child:
        pid = os.getpid()

    class SyncWorkerSubprocess:
        # Replace Popen only for the sync launcher. Patching the global
        # subprocess.Popen also breaks unrelated subprocess.run calls, such as
        # the mount table probe that memory_status runs when its cache expires.
        Popen = staticmethod(lambda *args, **kwargs: Child())

        def __getattr__(self, name: str) -> object:
            return getattr(subprocess, name)

    monkeypatch.setattr(sync_worker, "subprocess", SyncWorkerSubprocess())
    server = create_server(settings)

    async def call() -> object:
        return await server._tool_manager.call_tool("memory_sync", {})

    result = asyncio.run(call())
    assert result.state == "queued"
    assert result.result is None
    assert result.pending_refresh is False
    # Force the mount table probe so the status call always runs a real
    # subprocess while the sync launcher stays patched.
    from ai_memory_mcp.artifacts import schema as artifact_schema

    artifact_schema._mounted_filesystems_for_epoch.cache_clear()

    async def status_call() -> object:
        return await server._tool_manager.call_tool("memory_status", {})
    status = asyncio.run(status_call())
    assert status.sync_job.job_id == result.job_id
    assert status.sync_job.state == "queued"


def test_read_tools_do_not_build_a_missing_index(
    benchmark_settings: Settings,
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "missing-index"
    server = create_server(
        replace(benchmark_settings, state_dir=state_dir)
    )

    async def call(name: str, arguments: dict) -> object:
        return await server._tool_manager.call_tool(name, arguments)

    status = asyncio.run(call("memory_status", {}))
    recall = asyncio.run(call("memory_recall", {"query": "ALPHA-142"}))

    assert status.index.available is False
    assert status.index.stale is False
    assert recall.execution == "partial"
    assert recall.result_kind == "empty"
    assert any(
        "Artifact semantic index is not available" in warning
        for warning in recall.warnings
    )
    assert not list(state_dir.glob("index-*.sqlite"))
    assert not (state_dir / "current-index.json").exists()
    assert (state_dir / "logs" / "retrieval.jsonl").is_file()


def test_server_rejects_non_loopback_host(
    benchmark_settings: Settings,
) -> None:
    with pytest.raises(ValueError, match="requires a loopback host"):
        create_server(replace(benchmark_settings, host="0.0.0.0"))
