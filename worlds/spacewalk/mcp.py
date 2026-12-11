"""Image-returning EVA controls over MCP stdio."""

import argparse
from threading import Lock
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from truckpark.tool import image_url

from . import ACTIONS, GOAL, Spacewalk


def create_server(seed):
    env = Spacewalk()
    frame, info = env.reset(seed=seed)
    server = FastMCP("spacewalk", instructions=GOAL)
    lock = Lock()

    def observation():
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        if info["reason"] != "on EVA":
            content.append(
                TextContent(
                    type="text", text=f"{info['reason']}. Score {info['score']}/1."
                )
            )
        return content

    @server.tool(structured_output=False)
    def observe():
        """See the suit display. The amber square is the active worksite."""
        with lock:
            return observation()

    @server.tool(structured_output=False)
    def maneuver(
        control: Literal["coast", "left", "right", "up", "down", "brake", "latch"],
    ):
        """Apply one control for one tick and return the new navigation display."""
        nonlocal frame, info
        with lock:
            frame, _, _, _, info = env.step(ACTIONS.index(control))
            return observation()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    create_server(parser.parse_args().seed).run()
