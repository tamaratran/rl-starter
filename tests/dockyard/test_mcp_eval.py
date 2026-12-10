"""Exercise the same stdio and image result types used by the agent harnesses."""

import asyncio
import base64
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from truckpark.grade import grade


def test_agent_tools_images_budget_and_trace(tmp_path):
    async def run():
        task = json.loads(
            (Path(__file__).parents[2] / "evals/dockyard/visual.json").read_text()
        )
        task["max_drives"] = 1
        task_path = tmp_path / "task.json"
        task_path.write_text(json.dumps(task))
        output = tmp_path / "attempt.json"
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "truckpark.mcp_eval",
                "--task",
                str(task_path),
                "--output",
                str(output),
                "--agent",
                "test harness",
                "--model",
                "test policy",
            ],
        )
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            assert {tool.name for tool in (await client.list_tools()).tools} == set(
                task["tools"]
            )
            initial = (await client.call_tool("observe", {})).content
            assert len(initial) == 1 and initial[0].mimeType == "image/png"
            assert base64.b64decode(initial[0].data).startswith(b"\x89PNG")
            action = {"steer_deg": 0, "speed_mps": -1, "seconds": 2}
            assert (
                await client.call_tool("drive", {**action, "speed_mps": -20})
            ).isError
            moved = await client.call_tool("drive", action)
            assert not moved.isError
            assert moved.content[0].data != initial[0].data
            assert moved.content[1].text == "Episode ended. Stop driving."
            assert (await client.call_tool("drive", action)).isError
            assert (await client.call_tool("observe", {})).content == moved.content
        attempt = json.loads(output.read_text())
        assert attempt["actions"] == [action] and attempt["reason"] == "call limit"
        assert attempt["task"] == task and grade(attempt)["score"] == 0
        assert grade(attempt)["reason"] == "call limit"

    asyncio.run(run())
