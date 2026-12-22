"""Publish shared Markdown reconciliation state outside the recall path."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .audit import file_lock
from .config import Settings
from .generation import _publish_json
from .index import MemoryIndex, current_index_path, index_schema_matches

RECONCILIATION_INTERVAL_SECONDS = 2.0
_FRESHNESS_MAX_AGE_SECONDS = 30.0
_RECONCILE_LOCK_TIMEOUT_SECONDS = 5.0
_MAX_FRESHNESS_MARKERS = 8


def _config_hash(settings: Settings) -> str:
    payload = {
        "sources": [(s.source_id, os.path.normcase(str(s.root.resolve()))) for s in settings.memory_sources],
        "hidden_paths": sorted(os.path.normcase(str(p.resolve())) for p in settings.hidden_paths),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _marker_path(settings: Settings, config_hash: str | None = None) -> Path:
    return settings.state_dir / f"markdown-freshness-{config_hash or _config_hash(settings)}.json"


def _prune_old_markers(state_dir: Path, keep_name: str) -> None:
    try:
        markers = [
            e for e in state_dir.iterdir()
            if e.is_file() and not e.is_symlink() and e.name != keep_name
            and e.name.startswith("markdown-freshness-") and e.name.endswith(".json")
        ]
        if len(markers) < _MAX_FRESHNESS_MARKERS:
            return
        markers.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for stale_marker in markers[_MAX_FRESHNESS_MARKERS - 1:]:
            stale_marker.unlink(missing_ok=True)
    except OSError:
        pass


def publish_markdown_freshness(settings: Settings, snapshot: Path, stale: bool) -> dict[str, Any]:
    config_hash = _config_hash(settings)
    state = {
        "snapshot": snapshot.name,
        "config_hash": config_hash,
        "stale": stale,
        "reconciled_at": datetime.now(timezone.utc).isoformat(),
        "checked_at": time.time(),
    }
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    marker = _marker_path(settings, config_hash)
    _publish_json(marker, state)
    _publish_json(settings.state_dir / "markdown-freshness.json", state)
    _prune_old_markers(settings.state_dir, marker.name)
    return state


def _read_freshness_state(settings: Settings, snapshot: Path, *, max_age: float) -> dict[str, Any] | None:
    config_hash = _config_hash(settings)
    try:
        state = json.loads(_marker_path(settings, config_hash).read_text(encoding="utf-8"))
        age = time.time() - float(state["checked_at"])
        if (
            not isinstance(state, dict)
            or state.get("snapshot") != snapshot.name
            or state.get("config_hash") != config_hash
            or not isinstance(state.get("stale"), bool)
            or not (math.isfinite(age) and 0 <= age <= max_age)
        ):
            return None
        return state
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _scan_and_publish(settings: Settings, snapshot: Path) -> dict[str, Any]:
    try:
        stale = (
            not index_schema_matches(snapshot)
            or MemoryIndex(settings, path=snapshot).canonical_stale()
        )
    except (OSError, ValueError, sqlite3.DatabaseError):
        stale = True
    return publish_markdown_freshness(settings, snapshot, stale)


def reconcile_markdown(settings: Settings, *, min_interval: float | None = None) -> dict[str, Any] | None:
    snapshot = current_index_path(settings, any_schema=True)
    if snapshot is None:
        return None
    if min_interval is not None and min_interval > 0:
        cached = _read_freshness_state(settings, snapshot, max_age=min_interval)
        if cached is not None:
            return cached
        try:
            with file_lock(
                settings.state_dir / f"markdown-freshness-{_config_hash(settings)}.lock",
                _RECONCILE_LOCK_TIMEOUT_SECONDS,
            ):
                cached = _read_freshness_state(settings, snapshot, max_age=min_interval)
                if cached is not None:
                    return cached
                return _scan_and_publish(settings, snapshot)
        except TimeoutError:
            cached = _read_freshness_state(settings, snapshot, max_age=_FRESHNESS_MAX_AGE_SECONDS)
            if cached is not None:
                return cached
    return _scan_and_publish(settings, snapshot)


def markdown_freshness(settings: Settings, snapshot: Path) -> dict[str, Any] | None:
    # A marker for another generation, another config, or a stopped reconciler
    # cannot certify the freshness of the worker's pinned snapshot.
    return _read_freshness_state(settings, snapshot, max_age=_FRESHNESS_MAX_AGE_SECONDS)
