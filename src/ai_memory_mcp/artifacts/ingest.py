from __future__ import annotations

import hashlib
import json
from typing import Any, BinaryIO

from pydantic import ValidationError

from ai_memory_mcp.config import Settings

from .models import (
    ArtifactBatchManifest,
    ArtifactEvent,
    ArtifactIngestReceipt,
    ParsedArtifactBatch,
)


def _replace_surrogates(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        return value
    if isinstance(value, list):
        return [_replace_surrogates(item) for item in value]
    if isinstance(value, dict):
        return {
            _replace_surrogates(key): _replace_surrogates(item)
            for key, item in value.items()
        }
    return value


def _validation_fields(exc: ValidationError, *, operation: Any = None) -> str:
    expected_payload = (
        "ArtifactPayload"
        if operation == "upsert"
        else "RedactionPayload"
        if operation == "redact"
        else None
    )
    fields: list[str] = []
    for error in exc.errors():
        loc = tuple(error.get("loc") or ())
        if (
            expected_payload is not None
            and len(loc) >= 2
            and loc[0] == "payload"
            and loc[1] in {"ArtifactPayload", "RedactionPayload"}
        ):
            if loc[1] != expected_payload:
                continue
            loc = ("payload", *loc[2:])
        path = ".".join(str(part) for part in loc)
        if path and path not in fields:
            fields.append(path)
    return ", ".join(fields)


def read_artifact_batch(
    stream: BinaryIO,
    *,
    max_bytes: int | None = None,
) -> ParsedArtifactBatch:
    """Parse and validate a complete artifact JSONL batch before storage."""
    if max_bytes is not None:
        if max_bytes <= 0:
            raise ValueError("The artifact batch size limit must be positive.")
        raw_bytes = stream.read(max_bytes + 1)
    else:
        raw_bytes = stream.read()
    if not isinstance(raw_bytes, bytes):
        raise TypeError("Artifact batch input must be a binary stream.")
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        raise ValueError("The artifact batch exceeds the configured size limit.")
    try:
        raw = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("The artifact batch must use UTF-8 encoding.") from exc

    records: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(raw.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Artifact batch line {line_number} contains invalid JSON."
            ) from exc
        if not isinstance(value, dict):
            raise ValueError(
                f"Artifact batch line {line_number} must contain a JSON object."
            )
        records.append((line_number, _replace_surrogates(value)))

    if not records:
        raise ValueError("Artifact batch input does not contain a manifest.")
    first_line, first = records[0]
    if first.get("record") != "batch":
        raise ValueError(f"Artifact batch line {first_line} must contain the manifest.")
    try:
        manifest = ArtifactBatchManifest.model_validate(first)
    except ValidationError as exc:
        fields = _validation_fields(exc)
        detail = f" (fields: {fields})" if fields else ""
        raise ValueError(f"Artifact batch manifest is invalid{detail}.") from exc

    events: list[ArtifactEvent] = []
    for line_number, value in records[1:]:
        if value.get("record") == "batch":
            raise ValueError(
                f"Artifact batch line {line_number} contains another manifest."
            )
        if value.get("record") != "event":
            raise ValueError(
                f"Artifact batch line {line_number} must contain an event."
            )
        try:
            events.append(ArtifactEvent.model_validate(value))
        except ValidationError as exc:
            fields = _validation_fields(exc, operation=value.get("operation"))
            detail = f" (fields: {fields})" if fields else ""
            raise ValueError(
                f"Artifact event on line {line_number} is invalid{detail}."
            ) from exc

    if len(events) != manifest.event_count:
        raise ValueError("Artifact batch event count does not match the manifest.")
    return ParsedArtifactBatch(
        manifest=manifest,
        events=events,
        input_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def ingest_artifact_batch(
    settings: Settings,
    batch: ParsedArtifactBatch,
) -> ArtifactIngestReceipt:
    """Store one fully parsed artifact batch."""
    from .store import ArtifactStore

    return ArtifactStore(settings).apply_batch(batch)
