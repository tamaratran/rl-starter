"""Image-only Pocket Cube tools over MCP stdio."""

import argparse
from threading import Lock
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from truckpark.tool import image_url

from . import DEFAULT_DEPTH, LIMIT, MAX_DEPTH, PocketCube
from .geometry import MOVES


def create_server(seed, depth):
    env = PocketCube()
    frame, info = env.reset(seed=seed, options={"depth": depth})
    server = FastMCP(
        "pocket-cube",
        instructions=f"Match each face to its label and return the star to the lower right of U within {LIMIT} turns. U, R and F turn clockwise looking at that face. A prime reverses a turn.",
    )
    lock = Lock()

    def observation():
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        content.append(
            TextContent(
                type="text", text=f"{info['turns']}/{LIMIT} turns. {info['reason']}."
            )
        )
        return content

    @server.tool(structured_output=False)
    def observe():
        """View the cube and turn count."""
        with lock:
            return observation()

    @server.tool(structured_output=False)
    def turn(move: Literal["U", "U'", "R", "R'", "F", "F'"]):
        """Rotate the selected layer by a quarter-turn."""
        nonlocal frame, info
        with lock:
            frame, _, _, _, info = env.step(MOVES.index(move))
            return observation()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=200000, type=int)
    parser.add_argument(
        "--depth",
        default=DEFAULT_DEPTH,
        type=int,
        choices=tuple(range(1, MAX_DEPTH + 1)),
    )
    args = parser.parse_args()
    create_server(args.seed, args.depth).run()
