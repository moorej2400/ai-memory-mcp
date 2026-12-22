"""Faults that returned, hid, or changed the wrong text without a warning."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.artifacts.models import ParsedArtifactBatch
from ai_memory_mcp.artifacts.store import ArtifactStore
from ai_memory_mcp.briefing import read_briefing
from ai_memory_mcp.capture import safe_memory_path
from ai_memory_mcp.config import Settings
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import read_memory_note, remember_slice

TOKEN = "ghp_" + "a1b2c3d4" * 5


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    state = tmp_path / "state"
    result = Settings(
        memory_root=tmp_path / "vault",
        state_dir=state,
        graph_path=state / "graph.json",
        artifact_db=state / "artifacts.sqlite3",
        artifact_objects_dir=state / "objects",
        artifact_backup_dir=state / "backups",
        log_dir=tmp_path / "logs",
        embedding_provider="hashed",
        audit_logging_enabled=False,
    )
    result.memory_root.mkdir()
    ArtifactStore(result)
    return result


def note(settings: Settings, path: str, memory_id: str, title: str, body: str) -> Path:
    target = settings.memory_root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"---\nschema_version: 2\nmemory_id: {memory_id}\ntitle: {title}\ntype: memory\n"
        "record_type: note\ndomain: work\nstatus: active\ncreated: 2026-05-01\n"
        "updated: 2026-05-01\nprovenance:\n  - source: test\n    reference: synthetic\n"
        f"---\n\n# {title}\n\n{body}\n",
        encoding="utf-8",
    )
    return target


def messages(settings: Settings, *events: tuple[str, str, str, str | None]) -> None:
    """Store (entity, external ID, text, parent external ID) records."""
    rows = [
        {
            "schema": "ai-memory/artifact-event@1",
            "record": "event",
            "entity": entity,
            "operation": "upsert",
            "external_id": external_id,
            "source_updated_at": f"2026-05-01T10:00:{index:02d}Z",
            "payload": {
                "text": text,
                "title": text[:30],
                "occurred_at": f"2026-05-01T10:00:{index:02d}Z",
            },
            **({"parent": {"entity": "conversation", "external_id": parent}} if parent else {}),
        }
        for index, (entity, external_id, text, parent) in enumerate(events)
    ]
    ArtifactStore(settings).apply_batch(
        ParsedArtifactBatch.model_validate(
            {
                "manifest": {
                    "schema": "ai-memory/artifact-batch@1",
                    "record": "batch",
                    "batch_id": "b1",
                    "source": "chat",
                    "source_instance": "default",
                    "observed_at": "2026-05-01T12:00:00Z",
                    "event_count": len(rows),
                },
                "events": rows,
                "input_sha256": hashlib.sha256(b"b1").hexdigest(),
            }
        )
    )


# A slice ID selects the note that owns it.


@pytest.mark.parametrize("synced", [True, False])
def test_a_correction_goes_to_the_note_that_owns_the_slice(
    settings: Settings, synced: bool
) -> None:
    billing = note(
        settings, "Projects/Billing.md", "mem-2024-billing", "Billing service",
        "Intro.\n\n## Port\n\nThe service listens on port 8081.",
    )
    if synced:
        assert MemoryService(settings).sync().ok
    slice_id = "mem-2024-billing#port"
    current = read_memory_note(settings, memory_id="mem-2024-billing", slice_id=slice_id)
    result = remember_slice(
        settings, claim="The service listens on port 8090.", topic="Billing service",
        slice_id=slice_id, expected_sha256=current["slice_sha256"],
    )
    assert (result["applied"], result["mode"]) == (True, "replace")
    assert "8090" in billing.read_text() and "8081" not in billing.read_text()
    assert not (settings.memory_root / "Notes").exists()


def test_supersede_goes_to_the_note_that_owns_the_slice(settings: Settings) -> None:
    queue = note(settings, "Projects/Queue.md", "mem-queue-2024", "Queue",
                 "Intro.\n\n## Broker\n\nWe use Kafka.")
    decoy = note(settings, "Notes/Queue.md", "mem-queue", "Queue decoy",
                 "Intro.\n\n## Broker\n\nAnother broker.")
    before = decoy.read_text()
    remember_slice(settings, claim="We use NATS.", topic="Queue", heading="New broker",
                   supersedes_slice_id="mem-queue-2024#broker")
    assert "NATS" in queue.read_text() and "status=superseded" in queue.read_text()
    assert decoy.read_text() == before


def test_a_slice_of_no_known_note_writes_nothing(settings: Settings) -> None:
    existing = note(settings, "Notes/Cache.md", "mem-cache", "Cache", "## Size\n\nTen.")
    before = existing.read_text()
    for topic in ("Cache", "New topic"):
        with pytest.raises(ValueError, match="does not belong to the note"):
            remember_slice(settings, claim="Eleven.", topic=topic, slice_id="mem-gone#size")
    with pytest.raises(ValueError, match="does not belong to the note"):
        remember_slice(settings, claim="Eleven.", topic="Cache", slice_id="mem-gone#size",
                       relative_path="Notes/Cache.md")
    assert existing.read_text() == before
    assert len(list(settings.memory_root.rglob("*.md"))) == 1


# Recall shows the complete matching section.


def test_recall_never_cuts_the_matching_section(settings: Settings) -> None:
    steps = "\n".join(
        f"{n}. Open the failover console, choose replica group {n}, and confirm that the "
        "lag counter is below the agreed limit."
        for n in range(1, 14)
    )
    note(settings, "Ops/Failover.md", "mem-failover", "Database failover",
         f"## Failover steps\n\n{steps}\n\nIf it stalls, page the storage team on extension 4471.")
    service = MemoryService(settings)
    assert service.sync().ok
    top = service.recall("Which extension do I page if the failover stalls?").evidence[0]
    from ai_memory_mcp import constants
    assert len(top.text) > constants.CONTEXT_MAX_CHARS
    assert top.text.endswith("extension 4471.")


# A sync error names each file that it cannot use.


def test_a_sync_error_names_each_file(settings: Settings) -> None:
    note(settings, "Notes/One.md", "mem-one", "One", "First.")
    note(settings, "Notes/Copy of one.md", "mem-one", "One", "Second.")
    (settings.memory_root / "Notes/Broken.md").write_bytes(b"---\nmemory_id: mem-b\n---\n\xff\xfe")
    result = MemoryService(settings).sync()
    assert not result.ok
    error = " ".join(result.errors)
    assert "Notes/Broken.md" in error
    assert "Notes/One.md" in error and "Notes/Copy of one.md" in error


# A raw message keeps its secret until the caller asks for it.


def test_artifact_read_masks_secrets_by_default(settings: Settings) -> None:
    messages(settings,
             ("conversation", "conv-1", "Ops chat", None),
             ("message", "msg-1", "Here are the steps.", "conv-1"),
             ("message", "msg-2", f"api_token: {TOKEN}", "conv-1"))
    service = MemoryService(settings)
    for name in ("msg-1", "msg-2"):
        uri = artifact_uri("message", artifact_id("chat", "default", "message", name))
        for payload in (False, True):
            masked = service.artifact_read(uri, include_payload=payload).model_dump_json()
            assert TOKEN not in masked
    assert TOKEN in service.artifact_read(uri, include_secrets=True).model_dump_json()
    assert "steps" in service.artifact_read(uri).model_dump_json()


# A message ID does not hide a note that has the same name.


@pytest.mark.parametrize("query", ["PROJ-123", "get PROJ-123", "deploy"])
def test_an_exact_message_id_does_not_hide_the_note(settings: Settings, query: str) -> None:
    note(settings, "Projects/PROJ-123.md", "mem-proj", "PROJ-123", "PROJ-123 ships on Friday.")
    note(settings, "Projects/Deploy.md", "mem-deploy", "Deploy", "Use the blue slot.")
    messages(settings, ("conversation", "channel:PROJ-123", "Old thread.", None),
             ("conversation", "channel:deploy", "Old talk.", None))
    service = MemoryService(settings)
    assert service.sync().ok
    evidence = service.recall(query).evidence
    wanted = "mem-deploy" if query == "deploy" else "mem-proj"
    assert wanted in [item.memory_id for item in evidence[:2]]
    assert "raw" in [item.evidence_class for item in evidence[:2]]


def test_a_direct_artifact_reference_returns_only_that_artifact(settings: Settings) -> None:
    note(settings, "Projects/Deploy.md", "mem-deploy", "Deploy", "Use the blue slot.")
    messages(settings, ("conversation", "channel:deploy", "Old talk.", None))
    service = MemoryService(settings)
    assert service.sync().ok
    uri = artifact_uri("conversation", artifact_id("chat", "default", "conversation", "channel:deploy"))
    assert [item.artifact_uri for item in service.recall(uri).evidence] == [uri]


# A symbolic link does not open a hidden file or a file outside the vault.


def test_links_do_not_open_hidden_or_outside_files(settings: Settings, tmp_path: Path) -> None:
    from dataclasses import replace
    from ai_memory_mcp.config import MemorySource
    from ai_memory_mcp.slices import read_memory_note

    private_root = tmp_path / "private-source"
    hidden_dir = private_root / "Journal"
    hidden_dir.mkdir(parents=True)
    secret_file = hidden_dir / "Secret.md"
    secret_file.write_text(
        "---\nmemory_id: mem-secret\ntitle: Harbor secret\nstatus: active\n---\n\n"
        "# Harbor secret\n\nHIDDEN_CANARY_99\n",
        encoding="utf-8",
    )
    settings = replace(
        settings,
        retrieval_sources=(MemorySource(source_id="private", root=private_root),),
        hidden_paths=(hidden_dir,),
    )
    note(settings, "Notes/Plain.md", "mem-plain", "Plain", "Harbor CANARY text.")
    outside = tmp_path / "outside.md"
    outside.write_text(
        secret_file.read_text(encoding="utf-8")
        .replace("mem-secret", "mem-outside")
        .replace("HIDDEN", "OUTSIDE"),
        encoding="utf-8",
    )
    notes = settings.memory_root / "Notes"
    (notes / "in.md").symlink_to(secret_file)
    (notes / "out.md").symlink_to(outside)
    (private_root / "VisibleLink.md").symlink_to(secret_file)
    service = MemoryService(settings)
    assert service.sync().ok
    shown = "".join(
        service.recall(query).model_dump_json(exclude={"query"})
        for query in ("HIDDEN_CANARY_99", "OUTSIDE_CANARY_99", "harbor secret")
    ) + read_briefing(settings, scope="Harbor")["content"] + read_briefing(settings)["content"]
    assert "CANARY_99" not in shown
    for path in ("Notes/in.md", "Notes/out.md"):
        with pytest.raises(ValueError):
            safe_memory_path(settings.memory_root, path)
    with pytest.raises(FileNotFoundError):
        read_memory_note(settings, path="private/VisibleLink.md")
