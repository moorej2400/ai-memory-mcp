"""A run of `pytest .` does not collect the archived tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_pytest_does_not_collect_the_archive(project_root: Path) -> None:
    assert list((project_root / "archive").rglob("test_*.py"))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "."],
        cwd=project_root, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert "tests/test_archive_collection.py" in result.stdout
    assert "archive/" not in result.stdout
