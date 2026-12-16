from __future__ import annotations

from datetime import datetime, timezone
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# A test that sets no artifact path must not open the data of the person who
# runs the tests. The defaults of Settings come from the home folder at import.
with patch.object(Path, "home", return_value=Path(tempfile.mkdtemp(prefix="ai-memory-tests-"))):
    from ai_memory_mcp.config import Settings
from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.index import build_index


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def benchmark_settings(project_root: Path) -> Settings:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    benchmark = project_root / "benchmarks"
    settings = Settings(
        memory_root=benchmark / "fixtures" / "vault",
        state_dir=benchmark / "runs" / f"pytest-state-{stamp}",
        graph_path=benchmark / "fixtures" / "graph.json",
        embedding_provider="hashed",
        artifact_db=(
            benchmark / "runs" / f"pytest-artifacts-{stamp}.sqlite3"
        ),
        artifact_objects_dir=(
            benchmark / "runs" / f"pytest-objects-{stamp}"
        ),
        artifact_backup_dir=(
            benchmark / "runs" / f"pytest-backups-{stamp}"
        ),
    )
    migrate_artifact_db(settings)
    build_index(settings, force=True)
    # Publish a complete generation, with the note graph of the fixture
    # vault. The checked-in graph.json is older than the vault. Without this
    # sync, a test sees that old graph unless an earlier test in the session
    # synced the shared state, so the result depends on the test order.
    from ai_memory_mcp.service import MemoryService

    assert MemoryService(settings).sync().ok
    return settings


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
