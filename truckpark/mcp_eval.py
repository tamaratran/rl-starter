"""One stdio MCP process owns one episode and a host-side action record."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel, ConfigDict, Field

from .env import DockyardEnv
from .tool import DRIVE_TOOL, image_url


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    prompt: str
    case: Literal["straight", "angle", "pullup"]
    seed: int = Field(ge=0)
    max_drives: int = Field(gt=0)
    tools: list[str]
    claude_code_builtin_tools: list[str]

    @classmethod
    def load(cls, path):
        task = cls.model_validate_json(Path(path).read_bytes())
        if set(task.tools) != {"observe", "drive"}:
            raise ValueError("The visual driving eval requires observe and drive")
        return task


def create_server(task, output, agent, model):
    env = DockyardEnv()
    first, _ = env.reset(seed=task.seed, options={"case": task.case})
    record = {
        "task": task.model_dump(),
        "case": task.case,
        "seed": task.seed,
        "agent": agent,
        "model": model,
        "actions": [],
        "reason": "incomplete",
    }
    # Refuse to reuse a trace, including when a harness reconnects its MCP server.
    with output.open("x") as file:
        json.dump(record, file, indent=2)
    server = FastMCP("dockyard", instructions=task.prompt)
    frame = first

    def observation():
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        if env.done or len(record["actions"]) >= task.max_drives:
            content.append(
                TextContent(type="text", text="Episode ended. Stop driving.")
            )
        return content

    @server.tool(structured_output=False)
    def observe():
        """Return the current overhead image. The truck stays still between drive calls."""
        return observation()

    def bounded_number(name):
        bounds = DRIVE_TOOL["parameters"]["properties"][name]
        return Field(ge=bounds["minimum"], le=bounds["maximum"], allow_inf_nan=False)

    @server.tool(description=DRIVE_TOOL["description"], structured_output=False)
    def drive(
        steer_deg: Annotated[float, bounded_number("steer_deg")],
        speed_mps: Annotated[float, bounded_number("speed_mps")],
        seconds: Annotated[float, bounded_number("seconds")],
    ):
        nonlocal frame
        if env.done or len(record["actions"]) >= task.max_drives:
            raise ValueError("Episode ended. Stop driving.")
        frame, _, _, _, info = env.step([steer_deg, speed_mps, seconds])
        record["actions"].append(
            {"steer_deg": steer_deg, "speed_mps": speed_mps, "seconds": seconds}
        )
        record["reason"] = (
            info["reason"]
            if env.done
            else (
                "call limit"
                if len(record["actions"]) >= task.max_drives
                else "incomplete"
            )
        )
        with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as tmp:
            json.dump(record, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(output)
        return observation()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    create_server(Task.load(args.task), args.output, args.agent, args.model).run()
