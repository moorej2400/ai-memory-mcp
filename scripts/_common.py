"""Shared helpers for the cross-platform maintenance scripts.

These scripts run before ``ai_memory_mcp`` is installed, so this module must
stay importable with only the standard library and must not import the package.
"""

from __future__ import annotations

import json
import os
import re
import sys
import importlib.util
from dataclasses import dataclass
from pathlib import Path

WINDOWS = os.name == "nt"
MACOS = sys.platform == "darwin"

EXECUTABLE_SUFFIX = ".exe" if WINDOWS else ""

SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,62}$")


class ScriptError(RuntimeError):
    """A failure that should be reported without a traceback."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_constants():
    """Load ``ai_memory_mcp/constants.py`` directly with the standard library."""
    constants_path = repository_root() / "src" / "ai_memory_mcp" / "constants.py"
    spec = importlib.util.spec_from_file_location("_ai_memory_constants", constants_path)
    if spec is None or spec.loader is None:
        raise ScriptError(f"Constants file is missing: {constants_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONSTANTS = _load_constants()


def venv_bin_dir(venv_root: Path) -> Path:
    return venv_root / ("Scripts" if WINDOWS else "bin")


def venv_python(venv_root: Path) -> Path:
    bin_dir = venv_bin_dir(venv_root)
    if WINDOWS:
        return bin_dir / "python.exe"
    interpreter = bin_dir / "python"
    return interpreter if interpreter.exists() else bin_dir / "python3"


def venv_executable(venv_root: Path, name: str) -> Path:
    return venv_bin_dir(venv_root) / f"{name}{EXECUTABLE_SUFFIX}"


def app_python(root: Path | None = None) -> Path:
    return venv_python((root or repository_root()) / ".venv")


def graphify_runtime_root(root: Path | None = None) -> Path:
    """Return the optional pinned runtime that Graphify Codebase can use.

    AI Memory does not use this runtime.
    """
    return (root or repository_root()) / ".graphify-runtime"


def load_environment(root: Path | None = None) -> None:
    """Load repository ``.env`` values without overriding explicit variables.

    Launch-time environment variables are intentional overrides, so an existing
    value always wins over the file.
    """
    env_path = (root or repository_root()) / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if not name or not name.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(name, value)


def expand_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def path_key(path: Path) -> str:
    """Return a key that is equal for two paths naming the same directory.

    Mirrors ``ai_memory_mcp.platform_paths.path_key``. Case sensitivity belongs
    to the volume rather than the operating system — macOS can be formatted
    case-sensitive — so an existing path is identified by its filesystem
    identity, and only a path that does not exist falls back to the host's
    usual convention.
    """
    resolved = path.resolve()
    try:
        status = resolved.stat()
    except OSError:
        text = str(resolved)
        return text.casefold() if (WINDOWS or MACOS) else text
    return f"id:{status.st_dev}:{status.st_ino}"


@dataclass(frozen=True)
class MemorySource:
    source_id: str
    root: Path
    writable: bool


def memory_sources() -> list[MemorySource]:
    """Resolve every configured memory source, mirroring ``config.Settings``."""
    primary_root = os.environ.get("AI_MEMORY_WORK_DIR", "").strip()
    if not primary_root:
        raise ScriptError("AI_MEMORY_WORK_DIR is not set.")

    primary_id = CONSTANTS.PRIMARY_SOURCE_ID
    configured: dict[str, str] = {primary_id: primary_root}

    raw = os.environ.get("AI_MEMORY_RETRIEVAL_SOURCES", "").strip()
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ScriptError(
                "AI_MEMORY_RETRIEVAL_SOURCES must be a JSON object."
            ) from exc
        if not isinstance(payload, dict):
            raise ScriptError(
                "AI_MEMORY_RETRIEVAL_SOURCES must map source IDs to directories."
            )
        for key, value in payload.items():
            source_id = str(key).strip().casefold()
            if source_id in configured:
                raise ScriptError(f"Duplicate memory source ID: {source_id}")
            configured[source_id] = str(value)

    sources: list[MemorySource] = []
    seen_roots: dict[str, str] = {}
    for source_id, value in configured.items():
        if not SOURCE_ID_PATTERN.fullmatch(source_id):
            raise ScriptError(f"Invalid memory source ID: {source_id}")
        if not value.strip():
            raise ScriptError(f"Memory source '{source_id}' has no directory.")
        root = expand_path(value)
        if not root.is_dir():
            raise ScriptError(f"Memory source directory is missing: {root}")
        key = path_key(root)
        if key in seen_roots:
            raise ScriptError(f"Duplicate memory source directory: {root}")
        seen_roots[key] = source_id
        sources.append(
            MemorySource(
                source_id=source_id,
                root=root.resolve(),
                writable=source_id == primary_id,
            )
        )
    return sources


def info(message: str) -> None:
    print(message, flush=True)


def run_main(entry) -> None:
    """Run one script entry point, reporting expected failures without a trace."""
    try:
        entry()
    except ScriptError as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
