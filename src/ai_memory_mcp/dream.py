"""Six-stage offline maintenance engine (`ai-memory-dream`).

Stages:
  Stage 0: Deterministic hygiene (zero model cost) — watermarks, zero-use
           exposure scan, placeholder/duplicate detection, feedback summary.
  Stage 1: Error checking against in-place coding transcripts (never copied
           into artifacts.sqlite3) and updated chat/transcript artifacts.
  Stage 2: Entity-page folding, harness memory harvesting, and marking empty
           pending chat/meeting artifacts `no-durable-memory` in SQLite.
  Stage 3: Promote pinned/validated slices to bounded `MEMORY.md` and move
           zero-use placeholder/stale notes non-destructively to `Archive/Demoted/`.
  Stage 4: Generate scoped `Briefings/<scope>.md`.
  Stage 5: Copy-on-write staging, validation of every staged file before any
           vault write, unified diff, compare-and-swap apply, checksum-guarded
           rollback, and one coordinated `ai-memory-sync`.

Safety model for `--apply`:
  * Every output is first written to `<state>/dream-runs/<run_id>/staging/`.
  * `diff.patch` compares the staged files with the vault.
  * Each staged file must parse and pass `inspect_markdown()` before apply.
  * Each target records its sha256 when dream reads it. Apply aborts with no
    further writes if a target changed after that read.
  * Each file write uses a temporary file and `os.replace()`.
  * SQLite `no-durable-memory` marks run only after the vault apply succeeds.
  * Rollback restores a file only if it still has the sha256 that dream wrote.
    A file that changed after the run is a reported conflict and stays as is.
  * Dream never deletes a file. Rollback moves created files to
    `<state>/dream-runs/<run_id>/rolled-back/`.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .artifacts.context import active_context_rows
from .artifacts.distillation import (
    list_pending_distillations,
    mark_no_durable_memory,
)
from .artifacts.schema import connect_artifact_db
from .briefing import (
    generate_global_memory_index,
    generate_scoped_briefing,
    read_generated_file,
    scope_slug,
)
from .capture import capture_lock
from .config import Settings
from .feedback import (
    FeedbackRollup,
    current_content_hash,
    is_contradiction_active,
    load_feedback_rollups,
    offline_exposure_counts_from_audit,
)
from .frontmatter import split_frontmatter
from .index import primary_notes
from .intake import inspect_markdown, inspect_vault
from .note_store import atomic_write_bytes, archive_note, move_file, write_note_locked
from .service import MemoryService
from .text import parse_document

_PLACEHOLDER_MARKERS = (
    "no transcript or durable memory was available",
    "no durable memory",
    "migrated work records associated with ticket $ticket",
)
_MAX_PLACEHOLDER_BODY_CHARS = 300
_RUN_ID_RE = re.compile(r"^dream-[0-9TZ]+$")
_TRANSCRIPT_SAMPLE_MAX_LINES = 200
_TRANSCRIPT_SAMPLE_MAX_LINE_BYTES = 32 * 1024
_NO_DURABLE_MEMORY_REASON = (
    "Automated dream hygiene: no substantive transcript or message content."
)
_DISTILLATION_STATE_COLUMNS = (
    "status",
    "distilled_through_event_id",
    "distilled_source_digest",
    "memory_id",
    "memory_source_id",
    "memory_path",
    "outcome_reason",
    "updated_at",
)


@dataclass(slots=True)
class DreamRunReport:
    run_id: str
    dry_run: bool
    stage0_placeholder_candidates: list[str] = field(default_factory=list)
    stage0_zero_use_notes: int = 0
    stage1_transcripts_scanned: int = 0
    stage1_substantive_turns: int = 0
    stage1_contradicted_targets: list[str] = field(default_factory=list)
    stage2_empty_artifacts_marked: int = 0
    stage2_harness_memory_files: int = 0
    stage3_demoted_files: list[str] = field(default_factory=list)
    stage3_memory_index_lines: int = 0
    stage4_briefings_written: list[str] = field(default_factory=list)
    stage5_diff_path: str | None = None
    stage5_staging_dir: str | None = None
    stage5_backup_dir: str | None = None
    stage5_applied: bool = False
    stage5_conflicts: list[str] = field(default_factory=list)
    stage5_synced: bool = False
    ok: bool = True
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _dream_runs_root(settings: Settings) -> Path:
    return settings.state_dir / "dream-runs"


def _transcript_watermark_path(settings: Settings) -> Path:
    return settings.state_dir / "dream-transcript-watermarks.json"


def _load_transcript_watermarks(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, int):
            result[key] = value
    return result


def _extract_turn_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, list):
        parts: list[str] = []
        for item in payload:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return " ".join(parts).strip()
    if isinstance(payload, dict):
        text = payload.get("text") or payload.get("content")
        if isinstance(text, str):
            return text.strip()
    return ""


def _count_substantive_turns_in_place(
    path: Path,
    *,
    max_lines: int = _TRANSCRIPT_SAMPLE_MAX_LINES,
    max_line_bytes: int = _TRANSCRIPT_SAMPLE_MAX_LINE_BYTES,
) -> int:
    """Count substantive user/assistant turns in a bounded in-place sample without DB writes."""
    turns = 0
    try:
        with path.open("rb") as stream:
            for _ in range(max_lines):
                raw_line = stream.readline(max_line_bytes + 1)
                if not raw_line:
                    break
                if len(raw_line) > max_line_bytes:
                    # Skip overly long binary/blob lines safely.
                    continue
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(record, dict):
                    continue
                role = str(record.get("role") or "").strip().casefold()
                content = record.get("content")
                if not role and isinstance(record.get("message"), dict):
                    msg = record["message"]
                    role = str(msg.get("role") or "").strip().casefold()
                    content = msg.get("content")
                if not role:
                    rec_type = str(record.get("type") or "").strip().casefold()
                    if rec_type in {"user", "assistant"}:
                        role = rec_type
                        content = record.get("content") or record.get("text")
                if role in {"user", "assistant"}:
                    if content is None:
                        content = record.get("text")
                    if _extract_turn_text(content):
                        turns += 1
    except OSError:
        return 0
    return turns


def _scan_in_place_transcripts(
    transcript_dirs: Sequence[Path],
    *,
    watermark_path: Path | None = None,
    max_sessions: int = 100,
    update_watermark: bool = False,
    selected_out: list[tuple[int, Path]] | None = None,
) -> tuple[int, int]:
    """Read-only watermark scan of local coding session logs in place (zero DB copying).

    `selected_out` receives the scanned `(mtime_ns, path)` pairs so that the
    caller can commit the watermarks later with `_commit_transcript_watermarks`.
    """
    watermarks = (
        _load_transcript_watermarks(watermark_path)
        if watermark_path is not None
        else {}
    )
    candidates: list[tuple[int, Path]] = []
    for base in transcript_dirs:
        if not base.is_dir():
            continue
        for path in base.rglob("*.jsonl"):
            if not path.is_file():
                continue
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                continue
            key = str(path.resolve())
            if mtime_ns > watermarks.get(key, -1):
                candidates.append((mtime_ns, path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_sessions]
    substantive_turns = sum(
        _count_substantive_turns_in_place(path) for _, path in selected
    )
    if selected_out is not None:
        selected_out.extend(selected)
    if update_watermark and watermark_path is not None:
        _commit_transcript_watermarks(watermark_path, selected)
    return len(selected), substantive_turns


def _commit_transcript_watermarks(
    watermark_path: Path,
    selected: Sequence[tuple[int, Path]],
) -> None:
    if not selected:
        return
    watermarks = _load_transcript_watermarks(watermark_path)
    for mtime_ns, path in selected:
        watermarks[str(path.resolve())] = mtime_ns
    watermark_path.parent.mkdir(parents=True, exist_ok=True)
    watermark_path.write_text(
        json.dumps(watermarks, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _count_harness_memory_files(
    harness_memory_paths: Sequence[Path],
    *,
    max_files: int = 500,
) -> int:
    """Read-only count of existing harness memory files (never mutates or copies to SQLite)."""
    seen: set[Path] = set()
    for target in harness_memory_paths:
        if len(seen) >= max_files:
            break
        try:
            if target.is_file():
                if target.stat().st_size > 0:
                    seen.add(target.resolve())
            elif target.is_dir():
                for path in sorted(target.rglob("*.md")):
                    if len(seen) >= max_files:
                        break
                    if path.is_file() and path.stat().st_size > 0:
                        seen.add(path.resolve())
        except OSError:
            continue
    return len(seen)


def _is_protected_by_feedback(
    memory_id: str,
    rollups: dict[tuple[str, str], FeedbackRollup],
) -> bool:
    for (target_id, _slice_id), rollup in rollups.items():
        if target_id != memory_id:
            continue
        # An edit can bring back a text that was validated before.
        validated = any(count for _, count in (rollup.hash_states or {}).values())
        if rollup.pinned or rollup.validated_episodes or validated or rollup.status == "confirmed":
            return True
    return False


def _artifact_has_substantive_text(
    settings: Settings,
    artifact_id: str,
    entity: str,
) -> bool:
    if not settings.artifact_db.is_file():
        return False
    with connect_artifact_db(settings.artifact_db, read_only=True) as connection:
        root_row = connection.execute(
            "SELECT text_content FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        if root_row is not None and str(root_row["text_content"] or "").strip():
            return True
        for row in active_context_rows(connection, artifact_id, entity):
            if str(row["text_content"] or "").strip():
                return True
            if entity == "meeting" and str(row["entity"] or "") in {
                "recording",
                "attachment",
            }:
                return True
    return False


def _find_empty_pending_artifacts(
    settings: Settings,
    *,
    limit: int = 200,
) -> list[Any]:
    """Return empty pending chat/meeting artifacts. This function does not write."""
    if not settings.artifact_db.is_file():
        return []
    return [
        candidate
        for candidate in list_pending_distillations(settings, limit=limit)
        if not _artifact_has_substantive_text(
            settings,
            candidate.artifact_id,
            candidate.entity,
        )
    ]


def _distillation_snapshot(settings: Settings, artifact_id: str) -> dict[str, Any]:
    """Record the distillation row and targets so that rollback can restore them."""
    with connect_artifact_db(settings.artifact_db, read_only=True) as connection:
        row = connection.execute(
            "SELECT " + ", ".join(_DISTILLATION_STATE_COLUMNS)
            + " FROM distillation_state WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        targets = connection.execute(
            "SELECT memory_source_id, memory_id, memory_path, created_at "
            "FROM distillation_targets WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchall()
    return {
        "state": (
            {column: row[column] for column in _DISTILLATION_STATE_COLUMNS}
            if row is not None
            else None
        ),
        "targets": [dict(target) for target in targets],
    }


def _undo_no_durable_memory_mark(
    settings: Settings,
    item: dict[str, Any],
) -> tuple[str, str]:
    """Restore one artifact distillation row only if dream's mark is still current."""
    artifact_id = str(item.get("artifact_id") or "")
    prior = item.get("prior") or {}
    prior_state = prior.get("state")
    if not artifact_id or not isinstance(prior_state, dict):
        return "conflict", f"artifact:{artifact_id}: no prior state recorded"
    if not settings.artifact_db.is_file():
        return "conflict", f"artifact:{artifact_id}: artifact database is missing"
    with connect_artifact_db(settings.artifact_db) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            current = connection.execute(
                "SELECT status, distilled_through_event_id, distilled_source_digest, "
                "outcome_reason FROM distillation_state WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if current is None:
                connection.rollback()
                return "conflict", f"artifact:{artifact_id}: distillation row is missing"
            if str(current["status"]) == str(prior_state.get("status")) and (
                current["distilled_through_event_id"]
                == prior_state.get("distilled_through_event_id")
            ):
                connection.rollback()
                return "skipped", f"artifact:{artifact_id}: already restored"
            if (
                current["status"] != "no-durable-memory"
                or current["distilled_through_event_id"] != item.get("event_id")
                or current["distilled_source_digest"] != item.get("source_digest")
                or current["outcome_reason"] != _NO_DURABLE_MEMORY_REASON
            ):
                connection.rollback()
                return (
                    "conflict",
                    f"artifact:{artifact_id}: distillation state changed after the dream run",
                )
            assignments = ", ".join(f"{column} = ?" for column in _DISTILLATION_STATE_COLUMNS)
            connection.execute(
                f"UPDATE distillation_state SET {assignments} WHERE artifact_id = ?",
                (
                    *(prior_state.get(column) for column in _DISTILLATION_STATE_COLUMNS),
                    artifact_id,
                ),
            )
            for target in prior.get("targets") or []:
                connection.execute(
                    "INSERT OR IGNORE INTO distillation_targets(artifact_id, "
                    "memory_source_id, memory_id, memory_path, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        artifact_id,
                        target.get("memory_source_id"),
                        target.get("memory_id"),
                        target.get("memory_path"),
                        target.get("created_at"),
                    ),
                )
        except BaseException:
            connection.rollback()
            raise
        else:
            connection.commit()
    return "restored", f"artifact:{artifact_id}"


def _deduplicate_scopes(scopes: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    seen_slugs: set[str] = set()
    for raw in scopes:
        cleaned = raw.strip()
        if not cleaned:
            continue
        slug = scope_slug(cleaned)
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        deduped.append(cleaned)
    return deduped


def _unique_demoted_destination(demoted_root: Path, rel: str, run_id: str) -> Path:
    dst = demoted_root / rel
    if not dst.exists():
        return dst
    stem = dst.stem
    suffix = dst.suffix
    candidate = dst.with_name(f"{stem}-{run_id}{suffix}")
    counter = 2
    while candidate.exists():
        candidate = dst.with_name(f"{stem}-{run_id}-{counter}{suffix}")
        counter += 1
    return candidate


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    """Return the sha256 of a regular file, or None when the file is absent."""
    try:
        if not path.is_file():
            return None
        return _sha256_bytes(path.read_bytes())
    except OSError:
        return None


def _archive_destination(run_dir: Path, rel: str) -> Path:
    base = run_dir / "rolled-back" / rel
    if not base.exists():
        return base
    counter = 2
    while True:
        candidate = base.with_name(f"{base.stem}-{counter}{base.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _mark_markdown_archived(raw_bytes: bytes) -> bytes:
    """Set frontmatter `status: archived` on a demoted Markdown note."""
    text = raw_bytes.decode("utf-8-sig")
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    header, body = split_frontmatter(text)
    if header is not None:
        lines = header.splitlines()
        replaced = False
        for idx, line in enumerate(lines):
            if re.match(r"^status\s*:", line):
                lines[idx] = "status: archived"
                replaced = True
                break
        if not replaced:
            lines.append("status: archived")
        updated_text = "---\n" + "\n".join(lines) + "\n---\n\n" + body
    else:
        updated_text = "---\nstatus: archived\n---\n\n" + text
    encoded = updated_text.encode("utf-8")
    return (b"\xef\xbb\xbf" + encoded) if has_bom else encoded


def _format_contradicted_target(rollup: FeedbackRollup) -> str:
    if not rollup.slice_id:
        return rollup.target_id
    if "#" in rollup.slice_id:
        return rollup.slice_id
    return f"{rollup.target_id}#{rollup.slice_id}"


def _active_contradicted_targets(
    settings: Settings,
    rollups: dict[tuple[str, str], FeedbackRollup],
) -> list[str]:
    """Return sorted target labels whose contradictions are still active on disk."""
    marked: dict[str, list[FeedbackRollup]] = {}
    for rollup in rollups.values():
        if rollup.contradicted_count or rollup.status == "contradicted":
            marked.setdefault(rollup.target_id, []).append(rollup)
    active_targets: set[str] = set()
    notes = primary_notes(settings) if marked and settings.memory_root.is_dir() else ()
    for _, doc in notes:
        for rollup in marked.get(doc.memory_id, ()):
            current_hash = current_content_hash(doc, rollup.slice_id)
            if current_hash and is_contradiction_active(rollup, current_hash):
                active_targets.add(_format_contradicted_target(rollup))
    return sorted(active_targets)


class _DreamConflict(RuntimeError):
    """A vault target changed after dream read it."""


@dataclass(slots=True)
class _PlannedWrite:
    rel: str
    content: bytes
    before_sha256: str | None


@dataclass(slots=True)
class _PlannedDemotion:
    rel: str
    demoted_rel: str
    before_sha256: str
    archived_content: bytes


def _rollback_file_entry(
    settings: Settings,
    run_dir: Path,
    backup_dir: Path,
    item: dict[str, Any],
) -> tuple[str, str]:
    """Undo one file entry only when the vault still holds what dream wrote.

    Return `(outcome, detail)` where outcome is restored, skipped, or conflict.
    The caller holds `capture_lock(root)`.
    """
    root, source_id = settings.memory_root, settings.primary_source_id
    action = str(item.get("action") or "")
    rel = str(item.get("original") or "")
    dream_sha = item.get("dream_sha256")
    before_sha = item.get("before_sha256")
    if not rel or not dream_sha:
        return "conflict", f"{rel or '?'}: no checksum recorded; restore it manually"
    orig = root / rel
    if action == "modified":
        current = _sha256_file(orig)
        if current == before_sha:
            return "skipped", rel
        if current != dream_sha:
            return "conflict", f"{rel}: changed after the dream run"
        bkp = backup_dir / str(item.get("backup") or rel)
        if _sha256_file(bkp) != before_sha:
            return "conflict", f"{rel}: backup copy is missing or damaged"
        atomic_write_bytes(orig, bkp.read_bytes(), orig.read_bytes())
        return "restored", rel
    if action == "created":
        current = _sha256_file(orig)
        if current is None:
            return "skipped", rel
        if current != dream_sha:
            return "conflict", f"{rel}: changed after the dream run"
        move_file(orig, _archive_destination(run_dir, rel), orig.read_bytes())
        return "restored", rel
    if action == "demoted":
        demoted_rel = str(item.get("demoted") or "")
        demoted = root / demoted_rel
        orig_sha = _sha256_file(orig)
        demoted_sha = _sha256_file(demoted)
        if orig_sha == before_sha and demoted_sha is None:
            return "skipped", rel
        if orig_sha not in {None, before_sha}:
            return "conflict", f"{rel}: a file exists at the original path"
        # A crash can leave the original next to its complete demoted copy.
        if demoted_sha not in {dream_sha, before_sha}:
            return "conflict", f"{rel}: demoted copy is missing or changed"
        if orig_sha is None:
            bkp = backup_dir / str(item.get("backup") or rel)
            if _sha256_file(bkp) != before_sha:
                return "conflict", f"{rel}: backup copy is missing or damaged"
            write_note_locked(
                root,
                relative_path=rel,
                new_bytes=bkp.read_bytes(),
                action="dream-rollback",
                primary_source_id=source_id,
                validate=False,
            )
        archived = _archive_destination(run_dir, demoted_rel)
        archive_note(
            root,
            demoted_rel,
            archived,
            demoted.read_bytes(),
            action="dream-rollback",
            primary_source_id=source_id,
        )
        return "restored", rel
    return "conflict", f"{rel}: unknown manifest action {action!r}"


def _rollback_entries_locked(
    settings: Settings,
    run_dir: Path,
    manifest: Sequence[dict[str, Any]],
) -> tuple[int, list[str]]:
    restored = 0
    conflicts: list[str] = []
    backup_dir = run_dir / "backup"
    for item in reversed(list(manifest)):
        try:
            if item.get("action") == "artifact-no-durable-memory":
                outcome, detail = _undo_no_durable_memory_mark(settings, item)
            else:
                outcome, detail = _rollback_file_entry(
                    settings, run_dir, backup_dir, item
                )
        except Exception as exc:  # report and continue with other entries
            outcome, detail = "conflict", f"{item.get('original') or item.get('artifact_id')}: {exc}"
        if outcome == "restored":
            restored += 1
        elif outcome == "conflict":
            conflicts.append(detail)
    return restored, conflicts


def _rollback_entries(
    settings: Settings,
    run_dir: Path,
    manifest: Sequence[dict[str, Any]],
) -> tuple[int, list[str]]:
    with capture_lock(settings.memory_root):
        return _rollback_entries_locked(settings, run_dir, manifest)


def _validate_staged_file(
    staging_root: Path,
    rel: str,
    settings: Settings,
    known_ids: dict[str, str],
) -> list[str]:
    errors: list[str] = []
    staged = staging_root / rel
    try:
        text = staged.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"staged:{rel}: unreadable: {exc}"]
    inspected = inspect_markdown(text, path=rel)
    for issue in inspected.issues:
        if issue.severity == "error":
            errors.append(f"staged:{rel}:{issue.rule}: {issue.message}")
    try:
        doc = parse_document(staged, staging_root, source_id=settings.primary_source_id)
    except Exception as exc:
        errors.append(f"staged:{rel}: parse failed: {exc}")
        return errors
    owner = known_ids.get(doc.memory_id)
    if owner is not None and owner != rel:
        errors.append(
            f"staged:{rel}: memory_id {doc.memory_id!r} is already used by {owner}"
        )
    return errors


def _unified_diff(rel: str, before: bytes | None, after: bytes) -> list[str]:
    before_text = (before or b"").decode("utf-8", errors="replace")
    return list(
        difflib.unified_diff(
            before_text.splitlines(keepends=True),
            after.decode("utf-8").splitlines(keepends=True),
            fromfile=f"a/{rel}" if before is not None else "/dev/null",
            tofile=f"b/{rel}",
        )
    )


def run_dream(
    settings: Settings,
    *,
    dry_run: bool = True,
    apply_demotions: bool = False,
    scopes: Sequence[str] = (),
    transcript_dirs: Sequence[Path] = (),
    harness_memory_paths: Sequence[Path] = (),
) -> DreamRunReport:
    """Execute the deterministic six-stage offline maintenance pipeline.

    No stage calls a paid model, so the pipeline has no spend budget.
    """
    run_id = datetime.now(timezone.utc).strftime("dream-%Y%m%dT%H%M%S%fZ")
    report = DreamRunReport(run_id=run_id, dry_run=dry_run)
    root = settings.memory_root
    run_dir = _dream_runs_root(settings) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rollups = load_feedback_rollups(settings)

    def _save_report() -> DreamRunReport:
        (run_dir / "report.json").write_text(
            json.dumps(asdict(report), indent=2), encoding="utf-8"
        )
        return report

    # --- Stage 0: Deterministic hygiene ($0) ---
    known_ids: dict[str, str] = {}
    placeholder_paths: list[Path] = []
    if root.is_dir():
        for path, doc in primary_notes(settings):
            rel = path.relative_to(root).as_posix()
            if (
                rel.startswith(".")
                or "/." in rel
                or rel.startswith("Archive/")
                or rel.startswith("Briefings/")
                or rel == "MEMORY.md"
            ):
                continue
            known_ids.setdefault(doc.memory_id, rel)
            body_stripped = doc.body.strip()
            lowered_body = body_stripped.casefold()
            if (
                len(body_stripped) <= _MAX_PLACEHOLDER_BODY_CHARS
                and any(marker in lowered_body for marker in _PLACEHOLDER_MARKERS)
                and not _is_protected_by_feedback(doc.memory_id, rollups)
            ):
                placeholder_paths.append(path)
                report.stage0_placeholder_candidates.append(rel)

    exposures = offline_exposure_counts_from_audit(settings, list(known_ids))
    report.stage0_zero_use_notes = sum(1 for count in exposures.values() if count == 0)

    # --- Stage 1 & 2 (read-only planning): transcripts, feedback, empty artifacts ---
    scanned_transcripts: list[tuple[int, Path]] = []
    scanned_count, substantive_turns = _scan_in_place_transcripts(
        transcript_dirs,
        watermark_path=_transcript_watermark_path(settings),
        update_watermark=False,
        selected_out=scanned_transcripts,
    )
    report.stage1_transcripts_scanned = scanned_count
    report.stage1_substantive_turns = substantive_turns
    report.stage1_contradicted_targets = _active_contradicted_targets(
        settings,
        rollups,
    )
    empty_artifacts = _find_empty_pending_artifacts(settings)
    report.stage2_empty_artifacts_marked = len(empty_artifacts)
    report.stage2_harness_memory_files = _count_harness_memory_files(
        harness_memory_paths
    )

    # --- Stage 3 & 4: compute every output in memory (no vault writes) ---
    writes: list[_PlannedWrite] = []
    hand_written: set[str] = set()
    demotions: list[_PlannedDemotion] = []
    try:
        outputs = {"MEMORY.md": generate_global_memory_index(settings, write=False)}
        report.stage3_memory_index_lines = int(outputs["MEMORY.md"]["lines"])
        for scope in _deduplicate_scopes(scopes):
            outputs[f"Briefings/{scope_slug(scope)}.md"] = generate_scoped_briefing(
                settings, scope, write=False
            )
        for rel, briefing in outputs.items():
            before, warning = read_generated_file(settings, root / rel)
            if warning:
                report.warnings.append(warning)
                hand_written.add(rel)
                continue
            # The apply step writes only when the file still has this checked digest.
            writes.append(
                _PlannedWrite(
                    rel,
                    str(briefing["content"]).encode("utf-8"),
                    _sha256_bytes(before) if before is not None else None,
                )
            )
            if rel != "MEMORY.md":
                report.stage4_briefings_written.append(str(root / rel))
        if apply_demotions:
            demoted_root = root / "Archive" / "Demoted"
            reserved: set[str] = set()
            for src in placeholder_paths:
                rel = src.relative_to(root).as_posix()
                try:
                    raw_bytes = src.read_bytes()
                except OSError:
                    continue
                src_sha = _sha256_bytes(raw_bytes)
                dst = _unique_demoted_destination(demoted_root, rel, run_id)
                dst_rel = dst.relative_to(root).as_posix()
                if dst_rel in reserved:
                    report.errors.append(f"plan:{rel}: demotion target collides")
                    continue
                reserved.add(dst_rel)
                archived_bytes = _mark_markdown_archived(raw_bytes)
                demotions.append(
                    _PlannedDemotion(rel, dst_rel, src_sha, archived_bytes)
                )
                report.stage3_demoted_files.append(rel)
    except Exception as exc:
        report.ok = False
        report.errors.append(f"Planning failed: {exc}")
        return _save_report()

    # Drop no-op writes so that unchanged files are not rewritten.
    writes = [
        w for w in writes if w.before_sha256 != _sha256_bytes(w.content)
    ]

    # --- Stage 5a: copy-on-write staging, diff, and validation ---
    staging_root = run_dir / "staging"
    diff_lines: list[str] = []
    staging_errors: list[str] = []
    for write in writes:
        staged = staging_root / write.rel
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(write.content)
        target = root / write.rel
        before = target.read_bytes() if target.is_file() else None
        diff_lines.extend(_unified_diff(write.rel, before, write.content))
        staging_errors.extend(
            _validate_staged_file(staging_root, write.rel, settings, known_ids)
        )
    for demotion in demotions:
        diff_lines.extend(
            [
                f"rename from {demotion.rel}\n",
                f"rename to {demotion.demoted_rel}\n",
            ]
        )
    diff_path = run_dir / "diff.patch"
    diff_path.write_text("".join(diff_lines), encoding="utf-8")
    report.stage5_diff_path = str(diff_path)
    if writes:
        report.stage5_staging_dir = str(staging_root)

    # Dream replaces or moves these paths, so their current vault copies are
    # not part of the result. The staged copies were validated above. A
    # hand-written file has a warning already and does not stop the run.
    # A disk can ignore the case of a file name.
    planned = {w.rel for w in writes} | {d.rel for d in demotions} | hand_written
    skipped_paths = {rel.casefold() for rel in planned}
    if root.is_dir():
        report_check = inspect_vault(root)
        for issue in report_check.get("issues", []):
            if str(issue.get("path")).casefold() in skipped_paths:
                continue
            if issue.get("severity") == "error":
                report.errors.append(
                    f"vault-check:{issue.get('path')}:{issue.get('rule')}: {issue.get('message')}"
                )
    report.errors.extend(staging_errors)
    if report.errors:
        report.ok = False

    if dry_run:
        return _save_report()
    if staging_errors:
        report.errors.append("Apply refused: staged files failed validation.")
        return _save_report()
    if report.errors:
        report.errors.append("Apply refused: dream checks found errors.")
        return _save_report()

    # --- Stage 5b: locked compare-and-swap apply ---
    backup_dir = run_dir / "backup"
    manifest_path = run_dir / "rollback-manifest.json"
    manifest: list[dict[str, Any]] = []

    def _persist_manifest() -> None:
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, manifest_path)

    def _precheck() -> list[str]:
        conflicts: list[str] = []
        for write in writes:
            if _sha256_file(root / write.rel) != write.before_sha256:
                conflicts.append(f"{write.rel}: changed after dream read it")
        for demotion in demotions:
            if _sha256_file(root / demotion.rel) != demotion.before_sha256:
                conflicts.append(f"{demotion.rel}: changed after dream read it")
            if (root / demotion.demoted_rel).exists():
                conflicts.append(f"{demotion.demoted_rel}: demotion target exists")
        return conflicts

    with capture_lock(root):
        _persist_manifest()
        conflicts = _precheck()
        if conflicts:
            report.ok = False
            report.stage5_conflicts.extend(conflicts)
            report.errors.append("Apply aborted: vault files changed after dream read them.")
            return _save_report()

        try:
            for write in writes:
                target = root / write.rel
                before = target.read_bytes() if target.is_file() else None
                if (_sha256_bytes(before) if before is not None else None) != write.before_sha256:
                    raise _DreamConflict(f"{write.rel}: changed after dream read it")
                entry: dict[str, Any] = {
                    "action": "modified" if write.before_sha256 else "created",
                    "original": write.rel,
                    "before_sha256": write.before_sha256,
                    "dream_sha256": _sha256_bytes(write.content),
                }
                if before is not None:
                    bkp = backup_dir / write.rel
                    bkp.parent.mkdir(parents=True, exist_ok=True)
                    bkp.write_bytes(before)
                    entry["backup"] = write.rel
                    report.stage5_backup_dir = str(backup_dir)
                manifest.append(entry)
                _persist_manifest()
                # MEMORY.md and the briefings are generated files without a history.
                atomic_write_bytes(target, write.content, before)
            for demotion in demotions:
                src = root / demotion.rel
                dst = root / demotion.demoted_rel
                before = src.read_bytes() if src.is_file() else b""
                if _sha256_bytes(before) != demotion.before_sha256:
                    raise _DreamConflict(f"{demotion.rel}: changed after dream read it")
                if dst.exists():
                    raise _DreamConflict(f"{demotion.demoted_rel}: demotion target exists")
                bkp = backup_dir / demotion.rel
                bkp.parent.mkdir(parents=True, exist_ok=True)
                bkp.write_bytes(before)
                report.stage5_backup_dir = str(backup_dir)
                dream_sha = _sha256_bytes(demotion.archived_content)
                manifest.append(
                    {
                        "action": "demoted",
                        "original": demotion.rel,
                        "demoted": demotion.demoted_rel,
                        "backup": demotion.rel,
                        "before_sha256": demotion.before_sha256,
                        "dream_sha256": dream_sha,
                    }
                )
                _persist_manifest()
                write_note_locked(
                    root,
                    relative_path=demotion.demoted_rel,
                    new_bytes=demotion.archived_content,
                    action="dream-archive",
                    primary_source_id=settings.primary_source_id,
                    validate=False,
                )
                removed = _archive_destination(run_dir, f"demoted-source/{demotion.rel}")
                archive_note(
                    root,
                    demotion.rel,
                    removed,
                    before,
                    action="dream-archive",
                    primary_source_id=settings.primary_source_id,
                )
        except Exception as exc:
            report.ok = False
            if isinstance(exc, _DreamConflict):
                report.stage5_conflicts.append(str(exc))
                report.errors.append("Apply aborted: a vault file changed during apply.")
            else:
                report.errors.append(f"Mid-run vault mutation failed: {exc}")
            try:
                _, rb_conflicts = _rollback_entries_locked(settings, run_dir, manifest)
                for detail in rb_conflicts:
                    report.errors.append(f"Auto-rollback conflict: {detail}")
            except Exception as rb_exc:
                report.errors.append(f"Auto-rollback failed: {rb_exc}")
            return _save_report()
    report.stage5_applied = True

    # --- Stage 2 commit: SQLite marks only after the vault apply succeeds ---
    marked = 0
    for candidate in empty_artifacts:
        try:
            prior = _distillation_snapshot(settings, candidate.artifact_id)
            mark_no_durable_memory(
                settings,
                candidate.artifact_uri,
                candidate.latest_event_id,
                candidate.source_digest,
                reason=_NO_DURABLE_MEMORY_REASON,
            )
        except Exception as exc:
            report.errors.append(
                f"stage2:{candidate.artifact_uri}: mark skipped: {exc}"
            )
            continue
        manifest.append(
            {
                "action": "artifact-no-durable-memory",
                "artifact_id": candidate.artifact_id,
                "artifact_uri": candidate.artifact_uri,
                "event_id": candidate.latest_event_id,
                "source_digest": candidate.source_digest,
                "prior": prior,
            }
        )
        _persist_manifest()
        marked += 1
    report.stage2_empty_artifacts_marked = marked
    _commit_transcript_watermarks(_transcript_watermark_path(settings), scanned_transcripts)

    # --- Stage 5c: single coordinated sync ---
    sync_res = MemoryService(settings).sync()
    report.stage5_synced = bool(sync_res.ok)
    if not sync_res.ok:
        report.ok = False
        report.errors.extend(sync_res.errors)
    if report.errors:
        report.ok = False
    return _save_report()


def rollback_dream(settings: Settings, run_id: str) -> dict[str, Any]:
    """Undo a previous dream run without overwriting later user edits.

    A file is restored only if its sha256 still equals the sha256 that dream
    wrote. Other files are reported as conflicts and stay unchanged.
    """
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            f"Invalid dream run_id {run_id!r}; expected format 'dream-<timestamp>'."
        )
    runs_root = _dream_runs_root(settings).resolve()
    run_dir = (runs_root / run_id).resolve()
    if run_dir.parent != runs_root:
        raise ValueError(f"Dream run_id escapes dream runs directory: {run_id!r}.")
    manifest_path = run_dir / "rollback-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No rollback manifest found for dream run '{run_id}'.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored, conflicts = _rollback_entries(settings, run_dir, manifest)
    sync_res = MemoryService(settings).sync()
    return {
        "run_id": run_id,
        "restored_files": restored,
        "conflicts": conflicts,
        "synced": bool(sync_res.ok),
        "ok": bool(sync_res.ok) and not conflicts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-memory-dream",
        description="Run six-stage offline AI Memory maintenance.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run offline maintenance.")
    run_p.add_argument(
        "--apply",
        action="store_true",
        help="Apply the staged changes after validation and checksum checks.",
    )
    run_p.add_argument(
        "--demote-placeholders",
        action="store_true",
        help="Move verified placeholder notes to Archive/Demoted/.",
    )
    run_p.add_argument("--scope", action="append", default=[])
    run_p.add_argument("--transcript-dir", action="append", default=[])

    rb_p = sub.add_parser(
        "rollback",
        help="Undo a previous dream run. Files changed after the run stay unchanged.",
    )
    rb_p.add_argument("run_id")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.command == "run":
        result = run_dream(
            settings,
            dry_run=not args.apply,
            apply_demotions=bool(args.demote_placeholders),
            scopes=args.scope,
            transcript_dirs=[Path(p) for p in args.transcript_dir],
        )
        print(json.dumps(asdict(result), indent=2))
        return 0 if result.ok else 1
    result = rollback_dream(settings, args.run_id)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1
