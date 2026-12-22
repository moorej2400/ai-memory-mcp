#!/usr/bin/env python3
"""Provision AI Memory MCP on Windows, macOS, or Linux."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    CONSTANTS,
    ScriptError,
    app_python,
    graphify_runtime_root,
    info,
    repository_root,
    run_main,
    venv_python,
)

MINIMUM_PYTHON = (3, 11)

ENV_TEMPLATE = """AI_MEMORY_WORK_DIR="{memory_root}"
"""


def _run(command: list[str], failure: str) -> None:
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise ScriptError(failure)


def _bootstrap_interpreter() -> list[str]:
    """Return the interpreter used to create the virtual environments.

    The running interpreter is preferred because it is already known to satisfy
    the version floor and matches the environment the user invoked.
    """
    if sys.version_info >= MINIMUM_PYTHON:
        return [sys.executable]
    raise ScriptError(
        "Python "
        f"{MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]} or newer is required; "
        f"found {sys.version.split()[0]} at {sys.executable}."
    )


def _ensure_venv(venv_root: Path, bootstrap: list[str], label: str) -> Path:
    python = venv_python(venv_root)
    if not python.is_file():
        _run(
            [*bootstrap, "-m", "venv", str(venv_root)],
            f"Failed to create the {label} virtual environment.",
        )
        python = venv_python(venv_root)
    if not python.is_file():
        raise ScriptError(f"The {label} environment has no interpreter: {python}")
    return python


def _entry_point(application_python: Path, root: Path, name: str) -> Path:
    # Use the installed entry point so setup verifies the same command that
    # operators and automation use after provisioning.
    executable_suffix = ".exe" if application_python.suffix.casefold() == ".exe" else ""
    scripts_directory = (
        "Scripts"
        if application_python.parent.name.casefold() == "scripts"
        else "bin"
    )
    return root / ".venv" / scripts_directory / f"{name}{executable_suffix}"


def _initialize_artifact_store(application_python: Path, root: Path) -> None:
    _run(
        [str(_entry_point(application_python, root, "ai-memory-artifact")), "init"],
        "Failed to initialize the artifact database.",
    )


def _publish_first_generation(application_python: Path, root: Path) -> None:
    # One generation holds the Markdown index, the artifact index, and the
    # native note graph, so recall has graph relationships after setup.
    _run(
        [str(_entry_point(application_python, root, "ai-memory-sync"))],
        "The initial AI Memory generation failed.",
    )


def _download_models(application_python: Path) -> None:
    """Download the embedding and reranker models into the local cache."""
    embedding_model = CONSTANTS.EMBEDDING_MODEL
    reranker_model = CONSTANTS.GTE_RERANKER_MODEL
    info(f"Downloading the embedding model ({embedding_model})...")
    _run(
        [
            str(application_python),
            "-c",
            (
                "from ai_memory_mcp.embedding import download_embedding_model, resolve_provider; "
                "download_embedding_model(); "
                "print('Embedding model ready:', resolve_provider('model2vec').model)"
            ),
        ],
        (
            f"Failed to download the embedding model ({embedding_model}). "
            "Check your network connection and run setup again."
        ),
    )
    info(f"Downloading the reranker model ({reranker_model})...")
    _run(
        [
            str(application_python),
            "-c",
            (
                "from ai_memory_mcp.rerank import DEFAULT_GTE_MODEL, download_reranker_model; "
                "path = download_reranker_model(DEFAULT_GTE_MODEL); "
                "print('Reranker model ready:', DEFAULT_GTE_MODEL, 'at', path)"
            ),
        ],
        (
            f"Failed to download the reranker model ({reranker_model}). "
            "Check your network connection and run setup again."
        ),
    )


def _install_graphify_codebase_runtime(root: Path, bootstrap: list[str]) -> None:
    """Install the optional pinned runtime for the Graphify Codebase skill."""
    interpreter = _ensure_venv(graphify_runtime_root(root), bootstrap, "Graphify")
    _run(
        [str(interpreter), "-m", "pip", "install", "--upgrade", "pip"],
        "Failed to update pip in the Graphify environment.",
    )
    _run(
        [
            str(interpreter),
            "-m",
            "pip",
            "install",
            "-r",
            str(root / "requirements-graphify.txt"),
        ],
        "Failed to install the pinned Graphify runtime.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Provision AI Memory MCP for this machine."
    )
    parser.add_argument(
        "--memory-root",
        required=True,
        type=Path,
        help="Directory holding the canonical memory notes.",
    )
    parser.add_argument("--install-codex", action="store_true")
    parser.add_argument("--install-clients", action="store_true")
    parser.add_argument(
        "--with-graphify-codebase",
        action="store_true",
        help="Also install the pinned runtime for the Graphify Codebase skill.",
    )
    # AI Memory no longer installs Graphify, so this earlier flag has no
    # effect. It stays accepted so existing automation keeps working.
    parser.add_argument(
        "--skip-graphify-runtime",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    root = repository_root()
    memory_root = args.memory_root.expanduser()
    if not memory_root.is_dir():
        raise ScriptError(f"Memory root directory is missing: {memory_root}")
    memory_root = memory_root.resolve()

    bootstrap = _bootstrap_interpreter()

    application_python = _ensure_venv(root / ".venv", bootstrap, "application")
    _run(
        [str(application_python), "-m", "pip", "install", "--upgrade", "pip"],
        "Failed to update pip in the application environment.",
    )
    _run(
        [
            str(application_python),
            "-m",
            "pip",
            "install",
            "-e",
            f"{root}[dev]",
        ],
        "Failed to install AI Memory MCP.",
    )
    _download_models(application_python)

    if args.with_graphify_codebase:
        _install_graphify_codebase_runtime(root, bootstrap)

    env_path = root / ".env"
    if env_path.is_file():
        info(f"Kept existing local configuration: {env_path}")
    else:
        # Forward slashes stay valid on every platform and avoid escaping rules
        # differing between the shells that read this file.
        env_path.write_text(
            ENV_TEMPLATE.format(
                memory_root=memory_root.as_posix(),
            ),
            encoding="utf-8",
            newline="\n",
        )
        info(f"Created local configuration: {env_path}")

    _initialize_artifact_store(application_python, root)
    _publish_first_generation(application_python, root)

    scripts_dir = Path(__file__).resolve().parent
    if args.install_clients:
        _run(
            [str(app_python(root)), str(scripts_dir / "install_clients.py")],
            "Failed to install AI Memory client configurations.",
        )
    elif args.install_codex:
        _run(
            [str(app_python(root)), str(scripts_dir / "install_codex.py")],
            "Failed to install the Codex configuration.",
        )

    info(f"AI Memory MCP is ready at {root}")


if __name__ == "__main__":
    run_main(main)
