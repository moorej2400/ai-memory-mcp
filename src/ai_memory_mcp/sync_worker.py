"""Durable, cross-process MCP sync scheduling; the CLI service stays synchronous.

The append-only journal and its lock are in the configured index directory. The
worker is a separate interpreter so a blocked native index build cannot hold an
MCP request open. No job file is removed by this module.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .audit import file_lock
from .config import Settings
from .constants import SYNC_TIMEOUT_SECONDS as _DEFAULT_DEADLINE_SECONDS
from .models import SyncJobResponse
from .platform_paths import pid_is_running, subprocess_python
from .recall_worker import _deserialize_settings, _serialize_settings
from .service import MemoryService

_SCHEMA = "ai-memory/sync-job@1"
_LOCK_SECONDS = 5.0
_STDIN_ENVELOPE = "-"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _paths(settings: Settings) -> tuple[Path, Path]:
    return settings.state_dir / "sync-job.lock", settings.state_dir / "sync-jobs.jsonl"


def _parse_record(raw_line: bytes) -> dict:
    record = json.loads(raw_line)
    if not isinstance(record, dict) or record.get("schema") != _SCHEMA:
        raise ValueError("Unknown sync job schema")
    SyncJobResponse.model_validate(record["job"])
    return record


def _read(journal: Path) -> dict | None:
    if not journal.exists():
        return None
    with journal.open("rb") as handle:
        lines = handle.readlines()
    if not lines:
        return None
    # Drop an incomplete trailing line caused by a crash mid-append.
    if not lines[-1].endswith(b"\n"):
        lines = lines[:-1]
    else:
        try:
            return _parse_record(lines[-1])
        except (UnicodeDecodeError, json.JSONDecodeError):
            # Also tolerate a truncated tail even if a newline followed it.
            lines = lines[:-1]
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError("The sync job journal is invalid.") from exc
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if not lines:
        return None
    try:
        return _parse_record(lines[-1])
    except (UnicodeDecodeError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError("The sync job journal is invalid.") from exc


def _append(journal: Path, record: dict) -> None:
    journal.parent.mkdir(parents=True, exist_ok=True)
    prefix = b""
    if journal.exists() and journal.stat().st_size > 0:
        with journal.open("rb") as check:
            check.seek(-1, os.SEEK_END)
            if check.read(1) != b"\n":
                # Separate a new complete record from a torn trailing fragment.
                prefix = b"\n"
    with journal.open("ab") as handle:
        handle.write(prefix + (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _alive(pid: int) -> bool:
    # The shared probe never sends a signal on Windows, where os.kill stops
    # the target process.
    return pid_is_running(pid)


def _reconcile(journal: Path, record: dict | None) -> dict | None:
    if record is None:
        return None
    job = record["job"]
    if job["state"] not in ("queued", "running"):
        return record
    expired = time.time() >= record["deadline_epoch"]
    # A queued job can briefly have no PID while the launcher starts it.
    pid = record.get("pid", 0)
    # A child can mark itself running before the launcher records its PID.
    # Give that narrow handoff time to finish before treating PID 0 as dead.
    abandoned = (bool(pid) or time.time() - record["queued_epoch"] > 5) and not _alive(pid)
    # Do not admit a replacement while the old worker can still publish data.
    if (expired and _alive(record.get("pid", 0))) or (not expired and not abandoned):
        return record
    failed = {**record, "job": {**job, "state": "failed", "stage": "deadline" if expired else "worker-exited", "finished_at": _now(), "error": "The sync worker did not report a result. Publication is unknown. Check generation status."}}
    _append(journal, failed)
    return failed


def sync_job_status(settings: Settings, job_id: str | None = None) -> SyncJobResponse | None:
    lock, journal = _paths(settings)
    with file_lock(lock, _LOCK_SECONDS):
        record = _reconcile(journal, _read(journal))
        if job_id is not None and record is not None and record["job"]["job_id"] != job_id:
            with journal.open("rb") as handle:
                raw_lines = handle.readlines()
            if raw_lines and not raw_lines[-1].endswith(b"\n"):
                raw_lines = raw_lines[:-1]
            for raw_line in raw_lines:
                if not raw_line.strip():
                    continue
                try:
                    candidate = _parse_record(raw_line)
                except (KeyError, ValueError, TypeError):
                    continue
                if candidate["job"]["job_id"] == job_id:
                        record = candidate
            if record["job"]["job_id"] != job_id:
                return None
        return SyncJobResponse.model_validate(record["job"]) if record else None


def enqueue_sync(settings: Settings) -> SyncJobResponse:
    lock, journal = _paths(settings)
    with file_lock(lock, _LOCK_SECONDS):
        record = _reconcile(journal, _read(journal))
        if record and record["job"]["state"] in ("queued", "running"):
            if record["job"]["state"] == "running" and not record["job"]["pending_refresh"]:
                record = {**record, "job": {**record["job"], "pending_refresh": True}}
                _append(journal, record)
            return SyncJobResponse.model_validate({**record["job"], "coalesced": True})
        seconds = _DEFAULT_DEADLINE_SECONDS
        job_id = uuid.uuid4().hex
        deadline = time.time() + seconds
        job = SyncJobResponse(job_id=job_id, state="queued", stage="waiting-for-worker", queued_at=_now(), deadline_at=datetime.fromtimestamp(deadline, timezone.utc).isoformat())
        record = {"schema": _SCHEMA, "job": job.model_dump(mode="json"), "queued_epoch": time.time(), "deadline_epoch": deadline, "pid": 0}
        # Store the exact settings at admission. A later server process can have
        # different environment variables, so the child must not reload .env.
        serialized_settings = json.dumps(
            _serialize_settings(settings),
            separators=(",", ":"),
        ).encode("utf-8")
        _append(journal, record)
        python, environment = subprocess_python()
        command = [python, "-m", "ai_memory_mcp.sync_worker", _STDIN_ENVELOPE, job_id]
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if os.name == "nt" else {"start_new_session": True})
        try:
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment, close_fds=True, **options)
            stdin = getattr(child, "stdin", None)
            if stdin is not None:
                try:
                    stdin.write(serialized_settings)
                    stdin.flush()
                finally:
                    stdin.close()
        except OSError as exc:
            failed = {**record, "job": {**record["job"], "state": "failed", "stage": "launch", "finished_at": _now(), "error": f"The sync worker did not start: {type(exc).__name__}."}}
            _append(journal, failed)
            return SyncJobResponse.model_validate(failed["job"])
        current = _read(journal)
        if current and current["job"]["job_id"] == job_id and current["job"]["state"] in ("queued", "running"):
            # The child can enter running before Popen returns. Never replace its
            # newer state with the original queued record.
            _append(journal, {**current, "pid": child.pid})
        return job


def _transition(settings: Settings, job_id: str, **changes: object) -> bool:
    lock, journal = _paths(settings)
    with file_lock(lock, _LOCK_SECONDS):
        record = _read(journal)
        if record is None or record["job"]["job_id"] != job_id or record["job"]["state"] not in ("queued", "running"):
            return False
        if time.time() >= record["deadline_epoch"]:
            _reconcile(journal, record)
            return False
        _append(journal, {**record, "job": {**record["job"], **changes}})
        return True


def _run(envelope: Path | Settings | str, job_id: str) -> None:
    if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise ValueError("Invalid sync job identifier")
    if isinstance(envelope, Settings):
        settings = envelope
    elif str(envelope) == _STDIN_ENVELOPE:
        settings = _deserialize_settings(json.loads(sys.stdin.read()))
    else:
        settings = _deserialize_settings(json.loads(Path(envelope).read_text(encoding="utf-8")))
    lock, journal = _paths(settings)
    with file_lock(lock, _LOCK_SECONDS):
        record = _read(journal)
        if record is None or record["job"]["job_id"] != job_id or record["job"]["state"] != "queued":
            return
        deadline = record["deadline_epoch"]
    if not _transition(settings, job_id, state="running", stage="building-generation", started_at=_now()):
        return

    finished = threading.Event()

    def enforce_deadline() -> None:
        if finished.wait(max(0.0, deadline - time.time())):
            return
        # Exit the interpreter, not a Python thread blocked in native embedding code.
        os._exit(124)

    threading.Thread(target=enforce_deadline, daemon=True, name="sync-deadline").start()
    try:
        while True:
            service = MemoryService(settings)
            try:
                result = service.sync(synchronous_compaction=True)
            except TypeError:
                result = service.sync()
            lock, journal = _paths(settings)
            with file_lock(lock, _LOCK_SECONDS):
                latest = _read(journal)
                if latest is None or latest["job"]["job_id"] != job_id or latest["job"]["state"] != "running":
                    return
                if time.time() >= latest["deadline_epoch"]:
                    return
                if result.ok and latest["job"]["pending_refresh"]:
                    # Keep the same job nonterminal until the pass requested by
                    # a concurrent caller publishes. This transition is atomic
                    # with the pending flag, so no follow-up can be lost.
                    _append(journal, {**latest, "job": {**latest["job"], "stage": "building-followup", "pending_refresh": False}})
                    continue
                _append(journal, {**latest, "job": {**latest["job"], "state": "completed" if result.ok else "failed", "stage": "finished", "finished_at": _now(), "result": result.model_dump(mode="json"), "error": None if result.ok else "The generation build failed."}})
                return
    except BaseException as exc:
        _transition(settings, job_id, state="failed", stage="worker-error", finished_at=_now(), error=f"The sync worker failed: {type(exc).__name__}.")
    finally:
        finished.set()


def main() -> None:
    _run(Path(sys.argv[1]), sys.argv[2])


if __name__ == "__main__":
    main()
