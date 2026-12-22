"""A claim is in one section only, so a superseded claim leaves no active copy."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory_mcp.artifacts.schema import migrate_artifact_db
from ai_memory_mcp.briefing import generate_global_memory_index, generate_scoped_briefing
from ai_memory_mcp.config import Settings
from ai_memory_mcp.feedback import record_feedback
from ai_memory_mcp.service import MemoryService
from ai_memory_mcp.slices import remember_slice

TOPIC, OLD, NEW = "Queue choice", "The relay uses Alder for the queue.", "The relay uses Birch for the queue."


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(
        memory_root=vault, state_dir=tmp_path / "state", graph_path=tmp_path / "graph.json",
        embedding_provider="hashed", artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects", artifact_backup_dir=tmp_path / "backups",
    )
    migrate_artifact_db(settings)
    return settings


@pytest.mark.parametrize("earlier_note", (False, True))
def test_a_superseded_claim_is_inactive_on_every_route(
    settings: Settings, earlier_note: bool
) -> None:
    first = remember_slice(settings, topic=TOPIC, claim=OLD, kind="decision")
    path = settings.memory_root / first["path"]
    assert path.read_text(encoding="utf-8").count(OLD) == 1
    if earlier_note:
        # Earlier releases also wrote the first claim line under the title.
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(f"# {TOPIC}\n", f"# {TOPIC}\n\n{OLD}\n", 1), encoding="utf-8")
    remember_slice(
        settings, topic=TOPIC, claim=NEW, kind="decision", supersedes_slice_id=first["slice_id"]
    )
    service = MemoryService(settings)
    assert service.sync().ok
    for query in ("Which queue does the relay use?", first["memory_id"]):
        evidence = service.recall(query).evidence
        assert NEW in evidence[0].text
        assert all(OLD not in item.text for item in evidence)
    record_feedback(settings, target_id=first["memory_id"], outcome="pin", actor="user")
    for briefing in (
        generate_global_memory_index(settings, write=False),
        generate_scoped_briefing(settings, "queue", write=False),
    ):
        assert NEW in briefing["content"]
        assert OLD not in briefing["content"]


def test_a_summary_that_is_not_a_copy_stays(settings: Settings) -> None:
    first = remember_slice(settings, topic=TOPIC, claim=OLD)
    path = settings.memory_root / first["path"]
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(f"# {TOPIC}\n", f"# {TOPIC}\n\nAll queue notes.\n", 1), encoding="utf-8")
    remember_slice(settings, topic=TOPIC, claim=NEW, supersedes_slice_id=first["slice_id"])
    service = MemoryService(settings)
    assert service.sync().ok
    text = service.recall(first["memory_id"]).evidence[0].text
    assert "All queue notes." in text and NEW in text and OLD not in text


@pytest.mark.parametrize(("summary", "stays"), ((OLD, False), ("All queue notes.", True)))
def test_a_replace_removes_the_copy_of_the_old_claim(
    settings: Settings, summary: str, stays: bool
) -> None:
    first = remember_slice(settings, topic=TOPIC, claim=OLD, kind="state")
    path = settings.memory_root / first["path"]
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(f"# {TOPIC}\n", f"# {TOPIC}\n\n{summary}\n", 1), encoding="utf-8")
    rejected = remember_slice(settings, topic=TOPIC, claim=NEW, kind="state")
    assert remember_slice(
        settings, topic=TOPIC, claim=NEW, kind="state",
        expected_sha256=rejected["current_slice_sha256"],
    )["applied"]
    text = path.read_text(encoding="utf-8")
    assert OLD not in text and text.count(NEW) == 1
    assert (summary in text) is stays
    briefing = generate_scoped_briefing(settings, "queue", write=False)["content"]
    assert (summary if stays else NEW) in briefing
