from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .index import build_index


def index_main() -> None:
    parser = argparse.ArgumentParser(description="Build the derived AI-memory index")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_index(Settings.from_env(), force=args.force)
    print(json.dumps(result, indent=2))
    if result["parse_errors"]:
        raise SystemExit(1)


def sync_main() -> None:
    """Publish one retrieval generation, which includes the note graph."""
    argparse.ArgumentParser(
        description=(
            "Build and publish the Markdown index, the artifact index, and the "
            "note graph as one retrieval generation."
        )
    ).parse_args()
    from .service import MemoryService

    result = MemoryService(Settings.from_env()).sync(synchronous_compaction=True)
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    if not result.ok:
        # Setup and schedulers rely on the exit status; the previous
        # generation stays active after a failed publication.
        sys.exit(1)


def pin_main() -> None:
    """Pin or unpin a memory. Only a user at the command line can do this."""
    parser = argparse.ArgumentParser(
        prog="ai-memory-pin",
        description=(
            "Pin or unpin a memory as the user. The memory_feedback MCP tool "
            "cannot pin, because an agent controls its arguments."
        ),
    )
    parser.add_argument("memory_id", help="Target memory identifier.")
    parser.add_argument("--slice-id", default=None, help="Optional slice identifier.")
    parser.add_argument(
        "--unpin", action="store_true", help="Remove the pin instead of adding it."
    )
    parser.add_argument("--reason", default=None, help="Optional short reason.")
    args = parser.parse_args()
    from .feedback import canonicalize_slice_id, record_feedback

    settings = Settings.from_env()
    resolved_slice_id = (
        canonicalize_slice_id(settings, args.memory_id, args.slice_id)
        if args.slice_id
        else None
    )
    rollup = record_feedback(
        settings,
        target_id=args.memory_id,
        outcome="unpin" if args.unpin else "pin",
        slice_id=resolved_slice_id,
        evidence=args.reason,
        reason=args.reason,
        actor="user",
    )
    payload: dict[str, object] = {
        "memory_id": rollup.target_id,
        "pinned": rollup.pinned,
    }
    if rollup.slice_id:
        payload["slice_id"] = rollup.slice_id
    print(json.dumps(payload, indent=2))


def _format_bytes(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    value = float(count)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024
        if value < 1024 or unit == "TiB":
            break
    return f"{value:.2f} {unit}"


def prune_generations_main(argv: list[str] | None = None) -> None:
    """Report or reclaim retired derived generations."""
    parser = argparse.ArgumentParser(
        prog="ai-memory-prune-generations",
        description=(
            "Find retired derived generations and the legacy index folder in the "
            "vault. By default, the command only reports the candidates."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move each candidate to the Trash. Without this flag, no file changes.",
    )
    parser.add_argument(
        "--permanent",
        action="store_true",
        help="With --apply, delete each candidate permanently instead of moving it to the Trash.",
    )
    parser.add_argument(
        "--min-age-days",
        type=float,
        default=None,
        help="Keep retired items newer than this age. The default is 7 days.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON.",
    )
    args = parser.parse_args(argv)
    from .generation_prune import PruneAborted, prune_generations

    try:
        report = prune_generations(
            Settings.from_env(),
            apply=args.apply,
            permanent=args.permanent,
            min_age_days=args.min_age_days,
        )
    except (PruneAborted, TimeoutError) as exc:
        print(f"Prune stopped: {exc}", file=sys.stderr)
        sys.exit(2)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        actions = {
            "dry-run": "Dry run. No file was changed.",
            "trash": "The command moved the candidates to the Trash.",
            "permanent": "The command deleted the candidates permanently.",
        }
        print(actions[report["mode"]])
        print(f"Minimum age: {report['min_age_days']} days.")
        for item in report["candidates"]:
            action = item.get("action", "candidate")
            print(
                f"{action}\t{_format_bytes(int(item['bytes']))}\t"
                f"{item['age_days']} days\t{item['kind']}\t{item['path']}"
            )
            if item.get("error"):
                print(f"\terror: {item['error']}")
        print(
            f"Total: {report['candidate_count']} candidates, "
            f"{_format_bytes(int(report['total_bytes']))} ({report['total_bytes']} bytes)."
        )
        print(
            f"Kept: {len(report['kept_recent'])} recent items, "
            f"{len(report['kept_protected'])} protected items."
        )
        if report["mode"] == "dry-run" and report["candidate_count"]:
            print("To move the candidates to the Trash, run the command again with --apply.")
    if report["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    index_main()
