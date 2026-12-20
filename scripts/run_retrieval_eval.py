"""Run a bounded gate through the public AI Memory recall pipeline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_memory_mcp.config import Settings  # noqa: E402
from ai_memory_mcp.evidence_check import (  # noqa: E402
    contains_whole_value,
    has_affirmative_value,
    response_execution_ok,
    strip_headings,
)
from ai_memory_mcp.service import MemoryService  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_environment, repository_root  # noqa: E402

CASES_VARIABLE = "AI_MEMORY_RETRIEVAL_EVAL_CASES"
# Installations configured before the Graphify removal use this name.
LEGACY_CASES_VARIABLE = "GRAPHIFY_MEMORY_RETRIEVAL_EVAL_CASES"


def retrieval_cases() -> tuple[tuple[str, str], ...]:
    raw = (
        os.getenv(CASES_VARIABLE, "").strip()
        or os.getenv(LEGACY_CASES_VARIABLE, "").strip()
    )
    if not raw:
        return ()
    configured = json.loads(raw)
    if not isinstance(configured, list):
        raise ValueError("Retrieval evaluation cases must be a JSON list.")
    cases: list[tuple[str, str]] = []
    for item in configured:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not all(isinstance(value, str) and value for value in item)
        ):
            raise ValueError(
                "Each retrieval evaluation case must contain two strings."
            )
        cases.append((item[0], item[1]))
    return tuple(cases)


def response_matches_marker(response: object, expected: str) -> tuple[bool, str]:
    """Verify execution, non-empty citations, and whole-value affirmative evidence text."""
    exec_ok, exec_detail = response_execution_ok(response)
    if not exec_ok:
        return False, exec_detail or "execution incomplete"
    citations = list(getattr(response, "citations", ()) or ())
    if not citations:
        return False, "missing citations"
    cited_ids = {
        str(getattr(citation, "memory_id", "") or "")
        for citation in citations
        if getattr(citation, "memory_id", None)
    }
    if not cited_ids:
        return False, "citations missing memory_id"
    evidence = list(getattr(response, "evidence", ()) or ())
    for item in evidence:
        body = strip_headings(str(getattr(item, "text", "") or ""))
        if not body:
            continue
        memory_id = str(getattr(item, "memory_id", "") or "")
        if not memory_id or memory_id not in cited_ids:
            continue
        if has_affirmative_value(body, expected) and contains_whole_value(body, expected):
            return True, ""
    return False, "marker missing from cited affirmative evidence body"


def main() -> int:
    load_environment(repository_root())
    settings = Settings.from_env()
    service = MemoryService(settings)
    cases = retrieval_cases()
    if not cases:
        raise ValueError(
            f"Set {CASES_VARIABLE} to real questions and expected evidence "
            "markers."
        )
    failures: list[str] = []
    for index, (question, expected) in enumerate(cases, start=1):
        response = service.recall(question, limit=5)
        matched, detail = response_matches_marker(response, expected)
        if not matched:
            failures.append(
                f"Retrieval case {index} did not return its marker ({detail})."
            )

    status = service.status()
    summary = {
        "cases": len(cases),
        "passed": len(cases) - len(failures),
        "pipeline": "memory_recall",
        "graphAvailable": status.graph.available,
        "generationId": status.generation.generation_id,
        "generationConsistent": status.generation.consistent,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
