"""One grocery checkout decision per MCP connection."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel, ConfigDict, Field

from truckpark.tool import image_url

from . import LANES, GroceryCheckout, selection


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    prompt: str
    case: Literal["cash-cart", "card-basket"]
    seed: int = Field(ge=0)
    tools: tuple[Literal["observe"], Literal["checkout"]]
    claude_code_builtin_tools: list[str]

    @classmethod
    def load(cls, path):
        return cls.model_validate_json(Path(path).read_bytes())


def replay(trace):
    env = GroceryCheckout()
    frame, _ = env.reset(seed=trace["seed"], options={"case": trace["case"]})
    if not trace["actions"]:
        return frame, {"score": 0, "reason": "incomplete", "calls": 0}
    if len(trace["actions"]) != 1:
        raise ValueError("A checkout attempt has one submission")
    frame, reward, _, _, info = env.step(selection(**trace["actions"][0]))
    return frame, {**info, "score": int(reward), "calls": 1}


def create_server(task, output, agent, model):
    env = GroceryCheckout()
    frame, _ = env.reset(seed=task.seed, options={"case": task.case})
    trace = {
        "agent": agent,
        "model": model,
        "task": task.model_dump(),
        "seed": task.seed,
        "case": task.case,
        "actions": [],
    }
    with output.open("x") as f:
        json.dump(trace, f, indent=2)
    server = FastMCP("grocery", instructions=task.prompt)

    @server.tool(structured_output=False)
    def observe():
        """See your basket and the five posted lane signs."""
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        if env.joined is not None:
            content.append(
                TextContent(type="text", text="Checkout submitted. Episode ended.")
            )
        return content

    @server.tool(structured_output=False)
    def checkout(
        eligible_lanes: list[Annotated[int, Field(ge=1, le=LANES, strict=True)]],
        join_lane: Annotated[int, Field(ge=1, le=LANES, strict=True)],
    ):
        """Submit all eligible lane numbers and join one lane. This ends the attempt."""
        nonlocal frame
        frame, _, _, _, _ = env.step(selection(eligible_lanes, join_lane))
        trace["actions"].append(
            {"eligible_lanes": eligible_lanes, "join_lane": join_lane}
        )
        with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as tmp:
            json.dump(trace, tmp, indent=2)
        Path(tmp.name).replace(output)
        return observe()

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    create_server(Task.load(args.task), args.output, args.agent, args.model).run()


if __name__ == "__main__":
    main()
