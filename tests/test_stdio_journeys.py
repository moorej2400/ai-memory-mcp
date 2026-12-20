"""Complete user journeys through a real server process.

These tests use only the MCP tools, as a client model does. They find faults
between two tools that a test of one function cannot find.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ai_memory_mcp.artifacts.identity import artifact_id, artifact_uri
from ai_memory_mcp.config import Settings
from ai_memory_mcp.real_world_benchmark import _mcp_server_parameters
from test_wrong_note_and_hidden_text import TOKEN, messages, note, settings  # noqa: F401

Call = Callable[..., Awaitable[dict[str, Any]]]


def journey(settings: Settings, steps: Callable[[Call], Awaitable[None]]) -> None:
    async def run() -> None:
        server = _mcp_server_parameters(settings)
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()

            async def call(tool: str, **arguments: Any) -> dict[str, Any]:
                result = await session.call_tool(tool, arguments)
                if result.isError:
                    return {"error": result.content[0].text}
                if result.structuredContent is not None:
                    data = result.structuredContent
                elif result.content:
                    data = json.loads(result.content[0].text)
                else:
                    data = {}
                return data["result"] if set(data) == {"result"} else data

            await steps(call)

    asyncio.run(asyncio.wait_for(run(), timeout=90))


def texts(packet: dict[str, Any]) -> str:
    return "\n".join(item["text"] for item in packet["evidence"])


def test_remember_find_correct_and_find_again(settings: Settings) -> None:
    async def steps(call: Call) -> None:
        saved = await call(
            "memory_remember", claim="The relay waits forty seconds.", topic="Relay timing",
            evidence="synthetic:test",
        )
        assert "error" not in saved, saved
        assert (await call("memory_sync", wait_seconds=30))["state"] == "completed"
        found = await call("memory_recall", query="How long does the relay wait?")
        assert "forty seconds" in texts(found)

        memory_id = found["evidence"][0]["memory_id"]
        current = await call("memory_read", identity=memory_id)
        path = current["relative_path"]
        changed = await call(
            "memory_upsert", path=path, expected_sha256=current["doc_sha256"],
            markdown=current["content"].replace("forty", "ninety"),
        )
        assert "error" not in changed, changed
        assert (await call("memory_sync", wait_seconds=30))["state"] == "completed"
        again = await call("memory_recall", query="How long does the relay wait?")
        assert "ninety seconds" in texts(again)
        assert "forty seconds" not in texts(again)

        stale = await call(
            "memory_upsert", path=path, expected_sha256=current["doc_sha256"],
            markdown=current["content"],
        )
        assert "error" in stale

    journey(settings, steps)


def test_a_secret_stays_hidden_in_each_reading_tool(settings: Settings) -> None:
    note(settings, "Ops/Deploy.md", "mem-deploy", "Deploy token", f"The deploy token is {TOKEN}.")
    messages(settings, ("message", "m1", f"The chat deploy token is {TOKEN}.", None))
    uri = artifact_uri("message", artifact_id("chat", "default", "message", "m1"))

    async def steps(call: Call) -> None:
        assert (await call("memory_sync", wait_seconds=30))["state"] == "completed"
        query = "What is the deploy token?"
        assert TOKEN not in str(await call("memory_recall", query=query))
        assert TOKEN not in str(await call("memory_artifact_read", reference=uri))
        assert TOKEN in str(await call("memory_recall", query=query, include_secrets=True))
        shown = await call("memory_artifact_read", reference=uri, include_secrets=True)
        assert TOKEN in str(shown)

    journey(settings, steps)


def test_one_bad_file_is_named_and_the_old_notes_still_answer(settings: Settings) -> None:
    note(settings, "Ops/Good.md", "mem-good", "Harbor crane", "The harbor crane lifts nine tons.")

    async def steps(call: Call) -> None:
        assert (await call("memory_sync", wait_seconds=30))["state"] == "completed"
        (settings.memory_root / "Ops" / "Broken.md").write_bytes(b"---\ntitle: \xff\xfe\n---\n")
        failed = await call("memory_sync", wait_seconds=30)
        assert "Broken.md" in str(failed)
        found = await call("memory_recall", query="How much does the harbor crane lift?")
        assert "nine tons" in texts(found)

    journey(settings, steps)
