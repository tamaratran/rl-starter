"""Image-only concert navigation over MCP standard I/O."""

import argparse
import threading
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from truckpark.tool import image_url

from . import MOVES, Concert


def create_server(seed):
    env = Concert()
    frame, info = env.reset(seed=seed)
    server = FastMCP(
        "concert",
        instructions="A camera above a concert floor. You wear the teal hoodie. The message at the top says what your friend is wearing; reach her before the set starts. Walk past people and hurry through gaps.",
    )
    lock = threading.Lock()

    def observation():
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        if info["reason"] != "walking":
            content.append(
                TextContent(type="text", text=info["reason"] + ". Episode ended.")
            )
        return content

    @server.tool(structured_output=False)
    def observe():
        """See the crowd, your friend and the clock."""
        with lock:
            return observation()

    @server.tool(structured_output=False)
    def move(
        direction: Literal["up", "right", "down", "left"],
        pace: Literal["walk", "hurry"],
    ):
        """Move one tile at the chosen pace and see the resulting floor."""
        nonlocal frame, info
        with lock:
            frame, _, _, _, info = env.step(MOVES.index((direction, pace)))
            return observation()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=42, type=int)
    create_server(parser.parse_args().seed).run()
