"""Image-only Pyraminx tools over MCP stdio."""

import argparse
from threading import Lock

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from truckpark.tool import image_url

from . import DEFAULT_DEPTH, GOAL, LIMIT, MAX_DEPTH, Pyraminx
from .geometry import MOVES, Move


def create_server(seed, depth):
    env = Pyraminx()
    frame, info = env.reset(seed=seed, options={"depth": depth})
    server = FastMCP("pyraminx", instructions=GOAL)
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
        """View the unfolded Pyraminx and turn count."""
        with lock:
            return observation()

    @server.tool(structured_output=False)
    def turn(move: Move):
        """Twist a vertex layer or its tip by 120 degrees."""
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
