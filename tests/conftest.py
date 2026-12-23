from __future__ import annotations

import atexit
import copy
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

# A test that sets no artifact path must not open the data of the person who
# runs the tests. The defaults of Settings come from the home folder at import.
_FAKE_HOME = Path(tempfile.mkdtemp(prefix="ai-memory-tests-"))
atexit.register(shutil.rmtree, _FAKE_HOME, True)
with patch.object(Path, "home", return_value=_FAKE_HOME):
    from ai_memory_mcp.config import Settings
from ai_memory_mcp.audit import file_lock
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.config import MemorySource
from ai_memory_mcp.index import build_index
from ai_memory_mcp.recall_worker import _close_pools


def _shared_cache_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Return a per-session cache directory shared across xdist workers."""
    base = tmp_path_factory.getbasetemp()
    is_xdist_worker = "PYTEST_XDIST_WORKER" in os.environ
    root_tmp = base.parent if is_xdist_worker else base
    cache_dir = root_tmp / "ai-memory-shared-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _cached_json_result(
    tmp_path_factory: pytest.TempPathFactory,
    key: str,
    producer: Callable[[], dict[str, Any]],
    lock_timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """Compute an expensive JSON-serializable result once across xdist workers."""
    cache_dir = _shared_cache_dir(tmp_path_factory)
    data_path = cache_dir / f"{key}.json"
    lock_path = cache_dir / f"{key}.lock"
    with file_lock(lock_path, lock_timeout_seconds):
        if data_path.is_file():
            return json.loads(data_path.read_text(encoding="utf-8"))
        result = producer()
        tmp_file = cache_dir / f"{key}.{os.getpid()}.tmp"
        tmp_file.write_text(json.dumps(result), encoding="utf-8")
        os.replace(tmp_file, data_path)
        return copy.deepcopy(result)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def benchmark_settings(
    project_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Settings:
    benchmark = project_root / "benchmarks"
    run_dir = tmp_path_factory.mktemp("benchmark-settings")
    settings = Settings(
        memory_root=benchmark / "fixtures" / "vault",
        state_dir=run_dir / "state",
        graph_path=benchmark / "fixtures" / "graph.json",
        embedding_provider="hashed",
        artifact_db=run_dir / "artifacts.sqlite3",
        artifact_objects_dir=run_dir / "objects",
        artifact_backup_dir=run_dir / "backups",
    )
    migrate_artifact_db(settings)
    build_index(settings, force=True)
    # Publish a complete generation, with the note graph of the fixture
    # vault. The checked-in graph.json is older than the vault. Without this
    # sync, a test sees that old graph unless an earlier test in the session
    # synced the shared state, so the result depends on the test order.
    from ai_memory_mcp.service import MemoryService

    assert MemoryService(settings).sync().ok
    yield settings
    _close_pools()
    shutil.rmtree(run_dir, ignore_errors=True)


@pytest.fixture
def artifact_settings(tmp_path: Path) -> Settings:
    memory_root = tmp_path / "vault"
    memory_root.mkdir()
    return Settings(
        memory_root=memory_root,
        state_dir=tmp_path / "state",
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        artifact_db=tmp_path / "artifact-state" / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "artifact-state" / "objects",
        artifact_backup_dir=tmp_path / "artifact-state" / "backups",
    )


@pytest.fixture(scope="session")
def shared_e2e_quick_full(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Run S01-S14 via e2e_benchmark.main --quick once across xdist workers."""
    import io
    from contextlib import redirect_stdout
    from ai_memory_mcp import e2e_benchmark

    def _produce() -> dict[str, Any]:
        workdir = tmp_path_factory.mktemp("e2e-quick-full")
        output_path = workdir / "e2e-report.json"
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                exit_code = e2e_benchmark.main(["--quick", "--output", str(output_path)])
            output_exists = output_path.is_file()
            report = json.loads(output_path.read_text(encoding="utf-8"))
            return {
                "exit_code": exit_code,
                "output_path": str(output_path),
                "output_exists": output_exists,
                "stdout": buffer.getvalue(),
                "report": report,
            }
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return _cached_json_result(tmp_path_factory, "e2e-quick-full", _produce)


@pytest.fixture(scope="session")
def shared_retrieval_eval_fixture_report(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Run retrieval_eval fixture evaluation (hashed + none) once across xdist workers."""
    from ai_memory_mcp import retrieval_eval as E

    def _produce() -> dict[str, Any]:
        root = E.eval_root()
        return E.run_evaluation(
            cases_path=root / "cases.json",
            vault=root / "fixtures" / "vault",
            artifacts_json=root / "fixtures" / "artifacts.json",
            contract_sha256=E.verify_contract(root),
            label="pytest",
        )

    return _cached_json_result(
        tmp_path_factory, "retrieval-eval-fixture-hashed", _produce
    )


@pytest.fixture(scope="session")
def shared_rwb_smoke_hashed(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Run real_world_benchmark smoke profile (hashed + none, repeats=1) once across workers."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from ai_memory_mcp.real_world_benchmark import run_benchmark

    def _produce() -> dict[str, Any]:
        workdir = tmp_path_factory.mktemp("rwb-smoke-hashed")
        try:
            # The benchmark limits the memory of its process. A new process does not
            # hold memory from the tests that ran before this one.
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                return pool.submit(
                    run_benchmark,
                    workdir / "run",
                    profile_name="smoke",
                    embedding_provider="hashed",
                    reranker="none",
                    model_host="off",
                    repeats=1,
                ).result()
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return _cached_json_result(tmp_path_factory, "rwb-smoke-hashed", _produce)


@pytest.fixture(scope="session")
def _eval_world_template(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Build the realistic eval world once across xdist workers as a read-only template."""
    from ai_memory_mcp.eval_framework import build_realistic_eval_world

    cache_dir = _shared_cache_dir(tmp_path_factory)
    template_dir = cache_dir / "realistic-eval-world-hashed"
    ready_marker = template_dir / ".ready"
    lock_path = cache_dir / "realistic-eval-world-hashed.lock"
    with file_lock(lock_path, 300.0):
        if not ready_marker.is_file():
            staging = cache_dir / f"realistic-eval-world-staging-{os.getpid()}"
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True)
            build_realistic_eval_world(staging, embedding_provider="hashed")
            shutil.rmtree(template_dir, ignore_errors=True)
            os.replace(staging, template_dir)
            ready_marker.write_text("ok", encoding="utf-8")
    return template_dir


@pytest.fixture
def eval_world_copy(_eval_world_template: Path, tmp_path: Path) -> Settings:
    """Return a fresh writable copy of the realistic eval world."""
    root = tmp_path / "eval-world"
    shutil.copytree(_eval_world_template, root)
    core_dir = root / "vault-core"
    legacy_a_dir = root / "vault-legacy-a"
    legacy_b_dir = root / "vault-legacy-b"
    state_dir = root / "state"
    return Settings(
        memory_root=core_dir,
        state_dir=state_dir,
        graph_path=state_dir / "graph.json",
        retrieval_sources=(
            MemorySource(source_id="legacy-a", root=legacy_a_dir),
            MemorySource(source_id="legacy-b", root=legacy_b_dir),
        ),
        archive_source_ids=("legacy-a",),
        embedding_provider="hashed",
        artifact_db=state_dir / "artifacts.sqlite3",
        artifact_objects_dir=state_dir / "artifact-objects",
        artifact_backup_dir=state_dir / "artifact-backups",
    )
