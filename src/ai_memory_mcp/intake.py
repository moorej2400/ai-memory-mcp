from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .frontmatter import plain_lines, split_frontmatter
from .text import ALLOWED_STATUS_LIST, is_allowed_write_status, load_yaml_frontmatter
from .wikilinks import (
    identity_keys,
    related_values,
    resolve_link,
    wikilink_targets,
)


CURRENT_MEMORY_SCHEMA_VERSION = 2
H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class IntakeIssue:
    path: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class InspectedNote:
    path: str
    metadata: dict[str, Any]
    body: str
    issues: tuple[IntakeIssue, ...]


def parse_markdown(raw: str) -> tuple[dict[str, Any], str, str | None]:
    if not raw.startswith("---"):
        return {}, raw, "The note has no YAML frontmatter."
    header, body = split_frontmatter(raw)
    if header is None:
        return {}, raw, "The YAML frontmatter is incomplete."
    try:
        metadata = load_yaml_frontmatter(header) or {}
    except yaml.YAMLError as exc:
        return {}, body, f"The YAML frontmatter is invalid: {exc}"
    if not isinstance(metadata, dict):
        return {}, body, "The YAML frontmatter must be a mapping."
    return metadata, body, None


def is_iso_date(value: Any) -> bool:
    if type(value) is date:
        return True
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _issue(path: str, rule: str, message: str, severity: str = "error") -> IntakeIssue:
    return IntakeIssue(path=path, rule=rule, severity=severity, message=message)


def inspect_markdown(
    raw: str,
    *,
    path: str,
    require_current: bool = False,
) -> InspectedNote:
    metadata, body, frontmatter_error = parse_markdown(raw)
    issues: list[IntakeIssue] = []
    if frontmatter_error:
        issues.append(_issue(path, "frontmatter", frontmatter_error))
        return InspectedNote(path, metadata, body, tuple(issues))

    schema_version = metadata.get("schema_version")
    if schema_version != CURRENT_MEMORY_SCHEMA_VERSION:
        issues.append(
            _issue(
                path,
                "schema-version",
                f"The note uses schema version {schema_version!r}; version 2 is current.",
                "error" if require_current else "warning",
            )
        )

    required = ["memory_id", "title", "type", "status", "created", "updated"]
    if schema_version == CURRENT_MEMORY_SCHEMA_VERSION or require_current:
        required.extend(("domain", "record_type", "provenance"))
    for field in required:
        value = metadata.get(field)
        if value is None or value == "" or value == []:
            issues.append(_issue(path, "required-field", f"The {field} field is required."))

    for field in ("created", "updated", "review_after"):
        value = metadata.get(field)
        if value not in (None, "") and not is_iso_date(value):
            issues.append(_issue(path, "date-format", f"The {field} field must use YYYY-MM-DD."))

    status_value = metadata.get("status")
    if status_value not in (None, "") and not is_allowed_write_status(status_value):
        issues.append(
            _issue(
                path,
                "status-value",
                f"Unknown status {str(status_value).strip()!r}. Allowed values: {ALLOWED_STATUS_LIST}.",
                "error" if require_current else "warning",
            )
        )

    title = metadata.get("title")
    h1 = H1_RE.search(body)
    if isinstance(title, str) and title.strip():
        if h1 is None or h1.group(1).strip() != title.strip():
            issues.append(_issue(path, "title-h1", "The title and H1 must match."))

    for field in ("related", "aliases", "provenance"):
        value = metadata.get(field)
        if value is not None and not isinstance(value, list):
            issues.append(_issue(path, "field-type", f"The {field} field must be a list."))

    scope_kind = metadata.get("scope_kind")
    scope_id = metadata.get("scope_id")
    if bool(scope_kind) != bool(scope_id):
        issues.append(
            _issue(path, "scope-pair", "The scope_kind and scope_id fields must occur together.")
        )
    return InspectedNote(path, metadata, body, tuple(issues))


def inspect_vault(root: Path, *, require_current: bool = False) -> dict[str, Any]:
    from .index import _eligible_markdown

    notes: list[InspectedNote] = []
    issues: list[IntakeIssue] = []
    for note_path in _eligible_markdown(root, strict=True):
        relative = note_path.relative_to(root).as_posix()
        try:
            raw = note_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            issues.append(_issue(relative, "unreadable", f"The server cannot read the note: {exc}"))
            continue
        inspected = inspect_markdown(raw, path=relative, require_current=require_current)
        notes.append(inspected)
        issues.extend(inspected.issues)

    ids = Counter(
        str(note.metadata.get("memory_id"))
        for note in notes
        if note.metadata.get("memory_id")
    )
    for note in notes:
        memory_id = str(note.metadata.get("memory_id") or "")
        if memory_id and ids[memory_id] > 1:
            issues.append(_issue(note.path, "memory-id-unique", f"The memory_id {memory_id!r} is not unique."))

    candidates: dict[str, set[str]] = defaultdict(set)
    for note in notes:
        metadata = note.metadata
        memory_id = str(metadata.get("memory_id") or f"path:{note.path.casefold()}")
        identifiers = metadata.get("identifiers") if isinstance(metadata.get("identifiers"), list) else []
        aliases = metadata.get("aliases") if isinstance(metadata.get("aliases"), list) else []
        for key in identity_keys(
            memory_id=memory_id,
            title=str(metadata.get("title") or Path(note.path).stem),
            path=note.path,
            identifiers=identifiers,
            aliases=aliases,
        ):
            candidates[key].add(memory_id)

    for note in notes:
        values: list[str] = [note.body]
        values.extend(related_values(note.metadata.get("related")))
        for target in dict.fromkeys(wikilink_targets(values)):
            _, state = resolve_link(target, candidates)
            if state not in {"resolved", "ignored"}:
                issues.append(
                    _issue(
                        note.path,
                        f"link-{state}",
                        f"The link target {target!r} is {state}.",
                        "warning",
                    )
                )

    counts = Counter(issue.rule for issue in issues)
    severity_counts = Counter(issue.severity for issue in issues)
    return {
        "root": str(root),
        "notes": len(notes),
        "current_schema_notes": sum(
            note.metadata.get("schema_version") == CURRENT_MEMORY_SCHEMA_VERSION
            for note in notes
        ),
        "issues": [issue.to_dict() for issue in issues],
        "issue_counts": dict(sorted(counts.items())),
        "error_count": severity_counts["error"],
        "warning_count": severity_counts["warning"],
    }


def _slice_comment_status_issues(body: str) -> set[tuple[str, str]]:
    """Return ``{(slice_id, raw_status)}`` for unknown statuses in slice comments."""
    from .slices import parse_slice_comment
    from .text import iter_fence_lines

    bad: set[tuple[str, str]] = set()
    for line, in_fence in iter_fence_lines(plain_lines(body)):
        if in_fence:
            continue
        meta = parse_slice_comment(line)
        if meta and "status" in meta and not is_allowed_write_status(meta["status"]):
            bad.add((meta.get("id", ""), meta["status"]))
    return bad


def _check_added_body_problems(new_body: str, old_body: str | None) -> None:
    """Refuse unclosed code fences or unknown slice statuses introduced by this write."""
    from .text import unclosed_fence_marker

    new_fence = unclosed_fence_marker(new_body)
    if new_fence is not None and (old_body is None or unclosed_fence_marker(old_body) is None):
        raise ValueError(
            f"Unclosed code fence ({new_fence}). Close every fenced code block before saving."
        )
    new_bad = _slice_comment_status_issues(new_body)
    old_bad = _slice_comment_status_issues(old_body) if old_body is not None else set()
    added_bad = sorted(new_bad - old_bad)
    if added_bad:
        raise ValueError(
            f"Unknown slice status {added_bad[0][1]!r}. Allowed values: {ALLOWED_STATUS_LIST}."
        )


def validate_new_markdown(raw: str, *, path: str) -> dict[str, Any]:
    inspected = inspect_markdown(raw, path=path, require_current=True)
    errors = [issue for issue in inspected.issues if issue.severity == "error"]
    if errors:
        details = "; ".join(f"{issue.rule}: {issue.message}" for issue in errors)
        raise ValueError(f"The memory record is invalid: {details}")
    _check_added_body_problems(inspected.body, None)
    return inspected.metadata


def validate_existing_markdown(
    raw: str,
    *,
    path: str,
    existing_raw: str,
) -> dict[str, Any]:
    """Validate an update to an already-existing note.

    Refuses empty content, changed/removed memory_id, and any inspection issue
    introduced by this write. Upgrading a note to schema version 2 requires full
    version-2 validation.
    """
    if not raw.strip():
        raise ValueError("The memory record is invalid: empty content is not allowed.")
    old = inspect_markdown(existing_raw, path=path, require_current=True)
    new = inspect_markdown(raw, path=path, require_current=True)
    upgraded_to_v2 = (
        old.metadata.get("schema_version") != CURRENT_MEMORY_SCHEMA_VERSION
        and new.metadata.get("schema_version") == CURRENT_MEMORY_SCHEMA_VERSION
    )
    old_errors = set() if upgraded_to_v2 else {
        (i.rule, i.message) for i in old.issues if i.severity == "error"
    }
    old_frontmatter_unparsed = any(i.rule == "frontmatter" for i in old.issues)
    added = [
        i for i in new.issues
        if i.severity == "error" and (i.rule, i.message) not in old_errors
        and not (
            old_frontmatter_unparsed
            and not upgraded_to_v2
            and i.rule in {"schema-version", "required-field"}
        )
    ]
    if added:
        details = "; ".join(f"{i.rule}: {i.message}" for i in added)
        raise ValueError(f"The memory record is invalid: {details}")
    old_id = str(old.metadata.get("memory_id") or "")
    new_id = str(new.metadata.get("memory_id") or "")
    if old_id and new_id != old_id:
        raise ValueError(f"The memory_id cannot change from {old_id!r} to {new_id!r}.")
    _check_added_body_problems(new.body, old.body)
    return new.metadata
