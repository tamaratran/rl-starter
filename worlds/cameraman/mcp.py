"""Image-only tools for inspecting a reference shot and operating its camera."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from truckpark.tool import image_url

from . import Cameraman
from .scene import CUTS, SHOTS, original

Pan = Annotated[float, Field(ge=-0.75, le=5.75, allow_inf_nan=False)]
Tilt = Annotated[float, Field(ge=-0.35, le=0.35, allow_inf_nan=False)]
Zoom = Annotated[float, Field(ge=0.55, le=1.65, allow_inf_nan=False)]


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    prompt: str
    case: Literal["studio", "reverse-marks"]
    seed: int = Field(ge=0)
    tool_turns: int = Field(ge=SHOTS)
    tools: tuple[Literal["observe", "reference", "viewfinder", "record"], ...]
    claude_code_builtin_tools: list[str]

    @classmethod
    def load(cls, path):
        return cls.model_validate_json(Path(path).read_bytes())


def picture(frame):
    return ImageContent(
        type="image", mimeType="image/png", data=image_url(frame).split(",", 1)[1]
    )


def create_server(task, output, agent, model):
    env = Cameraman()
    env.reset(seed=task.seed, options={"case": task.case})
    server = FastMCP("cameraman", instructions=task.prompt)
    trace = {
        "agent": agent,
        "model": model,
        "case": task.case,
        "seed": task.seed,
        "task": task.model_dump(),
        "actions": [],
    }
    with output.open("x") as dest:
        json.dump(trace, dest)

    @server.tool(structured_output=False)
    def observe():
        """See the current reference frame (left) and live camera (right)."""
        label = (
            "Take complete."
            if env.shot == SHOTS
            else f"Shot {env.shot + 1} of {SHOTS}."
        )
        return [picture(env.render()), TextContent(type="text", text=label)]

    @server.tool(structured_output=False)
    def reference(shot: Annotated[int, Field(ge=1, le=SHOTS)]):
        """Inspect all sampled original frames from a shot, left to right, then down."""
        start, end = CUTS[shot - 1 : shot + 1]
        board = Image.new("RGB", (6 * 96, ((end - start + 5) // 6) * 164))
        for idx, frame in enumerate(range(start, end)):
            board.paste(
                original(frame).resize((96, 164)), ((idx % 6) * 96, (idx // 6) * 164)
            )
        return [picture(np.asarray(board))]

    @server.tool(structured_output=False)
    def viewfinder(pan: Pan, tilt: Tilt, zoom: Zoom):
        """Preview a framing without advancing time. Pan grows right and tilt grows down."""
        if env.shot == SHOTS:
            raise ValueError("Take complete")
        env.camera = np.array([pan, tilt, zoom])
        return observe()

    @server.tool(structured_output=False)
    def record(pan: Pan, tilt: Tilt, zoom: Zoom):
        """Film the entire next shot at this framing and advance to the next cut."""
        env.step([pan, tilt, zoom])
        trace["actions"].append({"pan": pan, "tilt": tilt, "zoom": zoom})
        with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as dest:
            json.dump(trace, dest)
        Path(dest.name).replace(output)
        return observe()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    create_server(Task.load(args.task), args.output, args.agent, args.model).run()
