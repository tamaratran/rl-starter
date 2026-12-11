"""Hotel checkout over MCP stdio."""

import argparse
from threading import Lock
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from truckpark.tool import image_url

from . import ACTIONS, GOAL, HotelCheckout


def create_server(seed):
    env = HotelCheckout()
    frame, info = env.reset(seed=seed)
    server = FastMCP("hotel-checkout", instructions=GOAL)
    lock = Lock()

    def observation():
        content = [
            ImageContent(
                type="image",
                mimeType="image/png",
                data=image_url(frame).split(",", 1)[1],
            )
        ]
        if "score" in info:
            content.append(
                TextContent(
                    type="text", text=f"Checkout complete. Score {info['score']}/1."
                )
            )
        return content

    @server.tool(structured_output=False)
    def observe():
        """View the current item and this stay's departure card."""
        with lock:
            return observation()

    @server.tool(structured_output=False)
    def decide(choice: Literal["pack", "leave"]):
        """Pack or leave the pictured item and see what comes next."""
        nonlocal frame, info
        with lock:
            frame, _, _, _, info = env.step(ACTIONS.index(choice))
            return observation()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    create_server(parser.parse_args().seed).run()
